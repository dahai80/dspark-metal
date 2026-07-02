#!/usr/bin/env python
"""Golden-trace runner: DeepSpec PyTorch reference on CPU fp32.

Bypasses DeepSpec's ``BaseEvaluator``/``eval.py`` entirely (they assume CUDA +
torch.distributed). Instead this drives ``generate_decoding_sample`` directly
with reimplementations of the three ``Qwen3DSparkEvaluator`` closures
(``_init_context`` / ``_propose`` / ``_update``) — zero dist dependency — and
uses the ``post_verify`` hook to record one JSONL trace line per decode round.

Deviations from the reference evaluator (deliberate, for determinism):
- models load **fp32 on CPU** (the evaluator hardcodes bf16); tau measured here
  is therefore not directly comparable to DeepSpec's published bf16 numbers.
- attn_implementation stays "sdpa" (the evaluator's EVAL_ATTN_IMPLEMENTATION).

Prompt set: sampled deterministically (seed 0) from refs/deepspec/eval_datasets
(*.jsonl), templated exactly like the reference eval (``encode_chat_messages``
with add_generation_prompt=True, enable_thinking=False) and the resulting
input_ids dumped into harness/traces/prompts.json so the MLX runner consumes
identical token ids (no tokenizer drift possible).

Usage (inside the harness venv; models come from the local HF cache):

    cd harness && HF_HUB_OFFLINE=1 uv run python golden_trace.py \
        --job light:0.0:0.0:64:5
    cd harness && HF_HUB_OFFLINE=1 uv run python golden_trace.py \
        --job tier2:0.0:0.0:512:20 --job tier3:1.0:0.0:512:20 \
        --job sweep-th00:1.0:0.0:256:5 --job sweep-th03:1.0:0.3:256:5 \
        --job sweep-th05:1.0:0.5:256:5

Job format: name:temperature:confidence_threshold:max_new_tokens:num_prompts.
Traces land in harness/traces/ref/<job-name>/<prompt_id>.jsonl (gitignored);
completed prompt files are skipped on re-run, so interrupted jobs resume.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "refs" / "deepspec"))

from deepspec.data.parser import encode_chat_messages  # noqa: E402
from deepspec.eval.base_evaluator import (  # noqa: E402
    DraftProposal,
    VerificationResult,
    generate_decoding_sample,
    load_and_process_dataset,
)
from deepspec.eval.dspark.draft_ops import (  # noqa: E402
    build_dspark_proposal,
    forward_dspark_draft_block,
)
from deepspec.modeling.dspark.common import extract_context_feature  # noqa: E402
from deepspec.modeling.dspark.qwen3.modeling import Qwen3DSparkModel  # noqa: E402
from deepspec.utils.sampling import gather_token_probs  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    GenerationConfig,
)

TARGET_REPO = "Qwen/Qwen3-4B"
DRAFT_REPO = "deepseek-ai/dspark_qwen3_4b_block7"
DATASET_ROOT = REPO_ROOT / "refs" / "deepspec" / "eval_datasets"

# 5 benchmarks x 4 prompts = 20 prompts, mixed domains (chat, math, code).
DATASETS = ("alpaca", "gsm8k", "humaneval", "math500", "mt-bench")
PROMPTS_PER_DATASET = 4
PROMPT_SELECTION_SEED = 0
MAX_PROMPT_TOKENS = 400  # keep CPU fp32 prefill affordable
BASE_SEED = 1234
TOP_K = 4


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


def seed_all(seed: int) -> None:
    """Reference ``deepspec.utils.seed_all`` minus the CUDA call."""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def build_prompts_manifest(manifest_path: Path) -> dict:
    """Deterministic prompt sample + reference chat templating -> input_ids."""
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())

    tokenizer = AutoTokenizer.from_pretrained(TARGET_REPO)
    generation_config = GenerationConfig.from_pretrained(TARGET_REPO)
    eos = generation_config.eos_token_id
    if isinstance(eos, int):
        eos = [eos]
    stop_token_ids = []
    for token_id in eos:
        if int(token_id) not in stop_token_ids:
            stop_token_ids.append(int(token_id))

    rng = random.Random(PROMPT_SELECTION_SEED)
    prompts = []
    for dataset_name in DATASETS:
        rows = load_and_process_dataset(dataset_name, dataset_root=str(DATASET_ROOT))
        order = list(range(len(rows)))
        rng.shuffle(order)
        picked = 0
        for row_index in order:
            turn = rows[row_index]["turns"][0]
            input_ids = encode_chat_messages(
                tokenizer,
                [{"role": "user", "content": turn}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if input_ids.shape[1] > MAX_PROMPT_TOKENS:
                continue
            prompts.append(
                {
                    "id": f"{dataset_name}-{row_index}",
                    "dataset": dataset_name,
                    "row_index": row_index,
                    "num_input_tokens": int(input_ids.shape[1]),
                    "input_ids": input_ids[0].tolist(),
                }
            )
            picked += 1
            if picked == PROMPTS_PER_DATASET:
                break
        assert picked == PROMPTS_PER_DATASET, (
            f"{dataset_name}: only {picked} prompts <= {MAX_PROMPT_TOKENS} tokens"
        )

    manifest = {
        "target_repo": TARGET_REPO,
        "draft_repo": DRAFT_REPO,
        "selection_seed": PROMPT_SELECTION_SEED,
        "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "base_seed": BASE_SEED,
        "chat_template": "apply_chat_template(add_generation_prompt=True, enable_thinking=False), add_special_tokens=False",
        "stop_token_ids": stop_token_ids,
        "prompts": prompts,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {manifest_path} ({len(prompts)} prompts)")
    return manifest


def topk_logits(logits: torch.Tensor) -> tuple[list[list[int]], list[list[float]]]:
    """Top-k target logits per verify position ([L+1, V] fp32)."""
    values, ids = torch.topk(logits[0].float(), k=TOP_K, dim=-1)
    return ids.tolist(), values.tolist()


class ReferenceRunner:
    """Reimplemented Qwen3DSparkEvaluator closures + per-round trace recorder."""

    def __init__(self, target_model, draft_model, temperature: float, threshold: float):
        self.target_model = target_model
        self.draft_model = draft_model
        self.temperature = float(temperature)
        self.threshold = float(threshold)
        self.max_proposal_tokens = int(draft_model.block_size)
        self.rounds: list[dict] = []
        self.prefill_top: tuple[list[list[int]], list[list[float]]] | None = None

    # --- evaluator._init_context ---
    def init_context(self, *, initial_output, **kwargs) -> SimpleNamespace:
        self.prefill_top = topk_logits(initial_output.logits)
        return SimpleNamespace(
            past_key_values_draft=DynamicCache(),
            target_hidden_states=extract_context_feature(
                initial_output.hidden_states,
                self.draft_model.target_layer_ids,
            ),
        )

    # --- evaluator._propose ---
    def propose(
        self,
        *,
        context: SimpleNamespace,
        output_ids: torch.Tensor,
        position_ids: torch.Tensor,
        start: int,
        stop_token_ids: list[int] | None = None,
    ) -> DraftProposal:
        model = self.draft_model
        draft_input_ids = torch.full(
            (output_ids.size(0), self.max_proposal_tokens),
            int(model.mask_token_id),
            dtype=torch.long,
            device=output_ids.device,
        )
        draft_input_ids[:, 0] = output_ids[:, start]
        block_hidden = forward_dspark_draft_block(
            model,
            draft_input_ids=draft_input_ids,
            position_ids=position_ids,
            past_key_values_draft=context.past_key_values_draft,
            target_hidden_states=context.target_hidden_states,
            start=start,
            block_size=self.max_proposal_tokens,
        )
        return build_dspark_proposal(
            model=model,
            draft_input_ids=draft_input_ids,
            block_hidden=block_hidden,
            block_size=self.max_proposal_tokens,
            temperature=self.temperature,
            confidence_threshold=self.threshold,
        )

    # --- evaluator._update ---
    def update(self, context: SimpleNamespace, verification: VerificationResult) -> None:
        verified_target_hidden = extract_context_feature(
            verification.target_output.hidden_states,
            self.draft_model.target_layer_ids,
        )
        context.target_hidden_states = verified_target_hidden[
            :, : verification.accepted_draft_tokens + 1, :
        ]

    # --- trace recorder (post_verify hook) ---
    def post_verify(self, proposal: DraftProposal, verification: VerificationResult) -> None:
        proposal_len = int(proposal.draft_token_count)
        drafted = proposal.verify_input_ids[0, 1:].tolist()
        anchor = int(proposal.verify_input_ids[0, 0])

        draft_probs_at: list[float] = []
        target_probs_at: list[float] = []
        if proposal_len > 0:
            token_arr = proposal.verify_input_ids[:, 1:]
            draft_probs_at = gather_token_probs(proposal.draft_probs, token_arr)[0].tolist()
            target_probs_at = gather_token_probs(
                verification.target_probs[:, :-1, :], token_arr
            )[0].tolist()

        confidence_logits = getattr(proposal, "confidence_logits", None)
        accepted = int(verification.accepted_draft_tokens)
        terminated = bool(verification.terminated_by_stop_token)
        bonus = None if terminated else int(verification.next_token[0])
        committed = drafted[:accepted] + ([] if terminated else [bonus])
        top_ids, top_logits = topk_logits(verification.target_output.logits)

        self.rounds.append(
            {
                "type": "round",
                "round": len(self.rounds),
                "anchor_token": anchor,
                "draft_tokens": drafted,
                "proposal_len": proposal_len,
                "effective_proposal_len": int(verification.effective_proposal_length),
                "draft_probs_at_tokens": draft_probs_at,
                "target_probs_at_tokens": target_probs_at,
                "confidence_logits": (
                    confidence_logits[0].tolist() if confidence_logits is not None else None
                ),
                "accepted_draft_tokens": accepted,
                "bonus_token": bonus,
                "committed_tokens": committed,
                "terminated_by_stop_token": terminated,
                "verify_top_ids": top_ids,
                "verify_top_logits": top_logits,
            }
        )


def run_job(
    job: Job,
    manifest: dict,
    target_model,
    draft_model,
    out_root: Path,
) -> None:
    run_dir = out_root / "ref" / job.name
    run_dir.mkdir(parents=True, exist_ok=True)
    stop_token_ids = list(manifest["stop_token_ids"])
    prompts = manifest["prompts"][: job.num_prompts]

    job_start = time.perf_counter()
    for prompt_idx, prompt in enumerate(prompts):
        trace_path = run_dir / f"{prompt['id']}.jsonl"
        if trace_path.exists():
            print(f"[{job.name}] {prompt['id']}: exists, skipping")
            continue

        seed = BASE_SEED + prompt_idx
        seed_all(seed)
        runner = ReferenceRunner(
            target_model, draft_model, job.temperature, job.confidence_threshold
        )
        input_ids = torch.tensor([prompt["input_ids"]], dtype=torch.long)

        start_time = time.perf_counter()
        result = generate_decoding_sample(
            target_model=target_model,
            input_ids=input_ids,
            max_new_tokens=job.max_new_tokens,
            max_proposal_tokens=runner.max_proposal_tokens,
            temperature=job.temperature,
            stop_token_ids=stop_token_ids,
            init_context=runner.init_context,
            propose=runner.propose,
            update=runner.update,
            post_verify=runner.post_verify,
        )
        elapsed = time.perf_counter() - start_time

        generated = result.output_ids[0, result.num_input_tokens :].tolist()
        prefill_top_ids, prefill_top_logits = runner.prefill_top or ([], [])
        meta = {
            "type": "meta",
            "prompt_id": prompt["id"],
            "dataset": prompt["dataset"],
            "side": "ref",
            "dtype": "float32",
            "device": "cpu",
            "attn_implementation": "sdpa",
            "temperature": job.temperature,
            "confidence_threshold": job.confidence_threshold,
            "max_new_tokens": job.max_new_tokens,
            "seed": seed,
            "num_input_tokens": prompt["num_input_tokens"],
            "input_ids": prompt["input_ids"],
            "stop_token_ids": stop_token_ids,
            "prefill_top_ids": prefill_top_ids,
            "prefill_top_logits": prefill_top_logits,
        }
        summary = {
            "type": "summary",
            "prompt_id": prompt["id"],
            "generated_ids": generated,
            "num_generated": len(generated),
            "first_token": generated[0] if generated else None,
            "acceptance_lengths": [int(v) for v in result.acceptance_lengths],
            "proposal_lengths": [int(v) for v in result.proposal_lengths],
            "accepted_draft_lengths": [int(v) for v in result.accepted_draft_lengths],
            "verify_count": int(result.verify_count),
            "wall_time_s": elapsed,
        }
        with trace_path.open("w") as handle:
            handle.write(json.dumps(meta) + "\n")
            for round_record in runner.rounds:
                handle.write(json.dumps(round_record) + "\n")
            handle.write(json.dumps(summary) + "\n")

        tau = (
            sum(summary["acceptance_lengths"]) / max(len(summary["acceptance_lengths"]), 1)
        )
        print(
            f"[{job.name}] {prompt['id']}: {len(generated)} tok in {elapsed:.1f}s "
            f"({len(generated) / max(elapsed, 1e-9):.2f} tok/s), "
            f"rounds={summary['verify_count']}, tau={tau:.2f}",
            flush=True,
        )

    run_manifest = {
        "job": vars(job),
        "target_repo": TARGET_REPO,
        "draft_repo": DRAFT_REPO,
        "dtype": "float32",
        "device": "cpu",
        "attn_implementation": "sdpa",
        "prompt_ids": [p["id"] for p in prompts],
        "wall_time_s": time.perf_counter() - job_start,
    }
    (run_dir / "run.json").write_text(json.dumps(run_manifest, indent=2) + "\n")
    print(f"[{job.name}] done in {run_manifest['wall_time_s']:.0f}s -> {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--job",
        action="append",
        required=True,
        help="name:temperature:threshold:max_new_tokens:num_prompts (repeatable)",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path(__file__).resolve().parent / "traces",
    )
    args = parser.parse_args()
    jobs = [Job.parse(spec) for spec in args.job]

    manifest = build_prompts_manifest(args.out_root / "prompts.json")

    print(f"loading target {TARGET_REPO} (fp32, cpu, sdpa) ...", flush=True)
    target_model = (
        AutoModelForCausalLM.from_pretrained(
            TARGET_REPO, dtype=torch.float32, attn_implementation="sdpa"
        )
        .cpu()
        .eval()
    )
    print(f"loading draft {DRAFT_REPO} (fp32, cpu, sdpa) ...", flush=True)
    draft_model = (
        Qwen3DSparkModel.from_pretrained(
            DRAFT_REPO, dtype=torch.float32, attn_implementation="sdpa"
        )
        .cpu()
        .eval()
    )

    for job in jobs:
        run_job(job, manifest, target_model, draft_model, args.out_root)


if __name__ == "__main__":
    main()
