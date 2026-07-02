#!/usr/bin/env python
"""MLX trace runner: runs dspark_metal generation over the golden prompt set.

Counterpart of harness/golden_trace.py. Runs in the MAIN (mlx) venv from the
repo root. Consumes the exact templated ``input_ids`` from
harness/traces/prompts.json (produced by golden_trace.py) so tokenizer drift is
impossible, drives ``dspark_generate`` in full verify mode with a
``trace_hook``, and writes the same JSONL trace schema to
harness/traces/mlx/<job>-<dtype>/<prompt_id>.jsonl.

Dtype: ``--dtype float32`` casts both target and draft parameters to fp32
after load (the Tier 2 greedy-exactness configuration, matching the fp32 CPU
reference); ``--dtype bfloat16`` keeps the shipped bf16 weights (informational
divergence-count runs).

Usage:

    HF_HUB_OFFLINE=1 uv run python harness/mlx_trace.py \
        --dtype float32 --job light:0.0:0.0:64:5

Job format: name:temperature:confidence_threshold:max_new_tokens:num_prompts.
Completed prompt files are skipped on re-run.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download

from dspark_metal.adapters import load_target_model
from dspark_metal.draft import load_draft_model
from dspark_metal.runtime import dspark_generate

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_REPO = "Qwen/Qwen3-4B"  # same HF checkpoint the reference loads
DRAFT_PATH = REPO_ROOT / "models" / "dspark_qwen3_4b_block7-mlx"
BASE_SEED = 1234
TOP_K = 4

DTYPES = {"float32": mx.float32, "bfloat16": mx.bfloat16}


@dataclass
class Job:
    name: str
    temperature: float
    confidence_threshold: float
    max_new_tokens: int
    num_prompts: int

    @classmethod
    def parse(cls, spec: str) -> "Job":
        name, temp, thresh, max_new, num = spec.split(":")
        return cls(name, float(temp), float(thresh), int(max_new), int(num))


def prefill_topk(target, input_ids: list[int], layer_ids: list[int]):
    """Standalone prefill to record top-k logits at the last prompt position."""
    cache = target.make_cache()
    norm_hidden, _ = target.forward_verifier_states(
        mx.array(input_ids, dtype=mx.uint32)[None], cache, layer_ids
    )
    logits = target.lm_head_logits(norm_hidden[:, -1:, :])[0].astype(mx.float32)
    top_k = min(TOP_K, int(logits.shape[-1]))
    part_ids = mx.argpartition(-logits, kth=top_k - 1, axis=-1)[:, :top_k]
    part_vals = mx.take_along_axis(logits, part_ids, axis=-1)
    order = mx.argsort(-part_vals, axis=-1)
    top_ids = mx.take_along_axis(part_ids, order, axis=-1)
    top_vals = mx.take_along_axis(part_vals, order, axis=-1)
    mx.eval(top_ids, top_vals)
    return top_ids.tolist(), top_vals.tolist()


def run_job(job: Job, manifest: dict, target, draft, dtype_name: str, out_root: Path) -> None:
    run_dir = out_root / "mlx" / f"{job.name}-{dtype_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    stop_token_ids = set(int(t) for t in manifest["stop_token_ids"])
    prompts = manifest["prompts"][: job.num_prompts]
    layer_ids = draft.target_layer_ids

    job_start = time.perf_counter()
    for prompt_idx, prompt in enumerate(prompts):
        trace_path = run_dir / f"{prompt['id']}.jsonl"
        if trace_path.exists():
            print(f"[{job.name}-{dtype_name}] {prompt['id']}: exists, skipping")
            continue

        seed = BASE_SEED + prompt_idx
        rounds: list[dict] = []

        def trace_hook(record: dict) -> None:
            rounds.append({"type": "round", **record})

        prefill_top_ids, prefill_top_logits = prefill_topk(
            target, prompt["input_ids"], layer_ids
        )
        start_time = time.perf_counter()
        output_tokens, metrics = dspark_generate(
            target=target,
            draft=draft,
            prompt_tokens=mx.array(prompt["input_ids"], dtype=mx.uint32),
            max_new_tokens=job.max_new_tokens,
            temperature=job.temperature,
            stop_token_ids=stop_token_ids,
            layer_ids=layer_ids,
            confidence_threshold=job.confidence_threshold,
            verify_mode="full",
            seed=seed,
            trace_hook=trace_hook,
        )
        elapsed = time.perf_counter() - start_time

        generated = output_tokens[prompt["num_input_tokens"] :]
        meta = {
            "type": "meta",
            "prompt_id": prompt["id"],
            "dataset": prompt["dataset"],
            "side": "mlx",
            "dtype": dtype_name,
            "device": "gpu",
            "verify_mode": "full",
            "temperature": job.temperature,
            "confidence_threshold": job.confidence_threshold,
            "max_new_tokens": job.max_new_tokens,
            "seed": seed,
            "num_input_tokens": prompt["num_input_tokens"],
            "input_ids": prompt["input_ids"],
            "stop_token_ids": sorted(stop_token_ids),
            "prefill_top_ids": prefill_top_ids,
            "prefill_top_logits": prefill_top_logits,
        }
        summary = {
            "type": "summary",
            "prompt_id": prompt["id"],
            "generated_ids": generated,
            "num_generated": len(generated),
            "first_token": generated[0] if generated else None,
            "acceptance_lengths": metrics["acceptance_lengths"],
            "proposal_lengths": metrics["proposal_lengths"],
            "accepted_draft_lengths": metrics["accepted_draft_lengths"],
            "verify_count": len(metrics["acceptance_lengths"]),
            "avg_acceptance_length": metrics["avg_acceptance_length"],
            "wall_time_s": elapsed,
        }
        with trace_path.open("w") as handle:
            handle.write(json.dumps(meta) + "\n")
            for round_record in rounds:
                handle.write(json.dumps(round_record) + "\n")
            handle.write(json.dumps(summary) + "\n")

        print(
            f"[{job.name}-{dtype_name}] {prompt['id']}: {len(generated)} tok in "
            f"{elapsed:.1f}s ({len(generated) / max(elapsed, 1e-9):.1f} tok/s), "
            f"rounds={summary['verify_count']}, "
            f"tau={metrics['avg_acceptance_length']:.2f}",
            flush=True,
        )

    run_manifest = {
        "job": vars(job),
        "target_repo": TARGET_REPO,
        "draft_path": str(DRAFT_PATH),
        "dtype": dtype_name,
        "device": "gpu",
        "verify_mode": "full",
        "prompt_ids": [p["id"] for p in prompts],
        "wall_time_s": time.perf_counter() - job_start,
    }
    (run_dir / "run.json").write_text(json.dumps(run_manifest, indent=2) + "\n")
    print(
        f"[{job.name}-{dtype_name}] done in {run_manifest['wall_time_s']:.0f}s -> {run_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--job", action="append", required=True)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float32")
    parser.add_argument(
        "--out-root", type=Path, default=REPO_ROOT / "harness" / "traces"
    )
    args = parser.parse_args()
    jobs = [Job.parse(spec) for spec in args.job]

    manifest_path = args.out_root / "prompts.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"{manifest_path} not found — run harness/golden_trace.py first "
            "(it builds the templated prompt manifest)."
        )
    manifest = json.loads(manifest_path.read_text())

    dtype = DTYPES[args.dtype]
    print(f"loading target {TARGET_REPO} ({args.dtype}) ...", flush=True)
    target = load_target_model(snapshot_download(TARGET_REPO))
    target.model.set_dtype(dtype)
    print(f"loading draft {DRAFT_PATH} ({args.dtype}) ...", flush=True)
    draft, _ = load_draft_model(str(DRAFT_PATH))
    draft.set_dtype(dtype)
    mx.eval(target.model.parameters(), draft.parameters())

    for job in jobs:
        run_job(job, manifest, target, draft, args.dtype, args.out_root)


if __name__ == "__main__":
    main()
