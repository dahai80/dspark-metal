#!/usr/bin/env python
"""STS calibration pipeline for a converted DSpark draft model (U6).

End to end:
1. Sample a held-out prompt set from refs/deepspec/eval_datasets/*.jsonl —
   selection seed 1, 8 prompts per dataset (40 total), explicitly DISJOINT
   from the U5 harness prompts (harness/traces/prompts.json: seed 0, 4 per
   dataset), excluded by (dataset, row_index) and by prompt text. Prompts are
   chat-templated exactly like the harness / reference eval
   (``apply_chat_template(add_generation_prompt=True, enable_thinking=False)``,
   ``add_special_tokens=False`` — see ``Qwen3TargetAdapter.build_prompt``).
2. Collect per-round (confidence logits, acceptance outcome) pairs via the
   runtime ``trace_hook`` at **confidence_threshold=0.0** (a nonzero
   threshold censors acceptance labels past the prune point), temperature
   1.0, bf16, seeded. Rounds are cached to a JSONL and reused on re-run
   unless ``--recollect``.
3. Split rounds 50/50 into fit/eval **by prompt** (alternating within each
   dataset), fit STS temperatures on the fit split (paper §3.2.1), and
   report before/after ECE (per-position on the cumulative survival product
   + pooled), AUROC, and Brier on the held-out eval split.
4. Write the temperatures into the draft model dir's config.json
   (``dspark_config.sts_temperatures``) and emit
   benchmarks/calibration-report.md + benchmarks/calibration/summary.json.

Usage (repo root, main venv; models must be cached/converted already):

    uv run python scripts/calibrate.py
    uv run python scripts/calibrate.py --recollect --num-prompts 40
    uv run python scripts/calibrate.py --fit-only          # reuse cached JSONL
    uv run python scripts/calibrate.py --no-write-config   # dry run
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from dspark_metal.sts import (  # noqa: E402
    DEFAULT_GRID,
    fit_sts,
    per_position_metrics,
    pooled_cumulative_metrics,
    save_sts_temperatures,
    summarize_metrics,
)

DATASET_ROOT = REPO_ROOT / "refs" / "deepspec" / "eval_datasets"
HARNESS_MANIFEST = REPO_ROOT / "harness" / "traces" / "prompts.json"

# Same 5 mixed-domain benchmarks as the U5 harness, different selection seed.
DATASETS = ("alpaca", "gsm8k", "humaneval", "math500", "mt-bench")
PROMPT_SELECTION_SEED = 1  # harness used seed 0 — must stay different
PROMPTS_PER_DATASET = 8  # 40 prompts total
MAX_PROMPT_TOKENS = 400  # matches the harness prompt-length cap
BASE_SEED = 20260701

DEFAULT_TARGET = "mlx-community/Qwen3-4B-bf16"
DEFAULT_DRAFT = str(REPO_ROOT / "models" / "dspark_qwen3_4b_block7-mlx")
DEFAULT_COLLECTION = REPO_ROOT / "benchmarks" / "calibration" / "collection.jsonl"
DEFAULT_SUMMARY = REPO_ROOT / "benchmarks" / "calibration" / "summary.json"
DEFAULT_REPORT = REPO_ROOT / "benchmarks" / "calibration-report.md"


# ---------------------------------------------------------------------------
# Prompt selection
# ---------------------------------------------------------------------------


def load_dataset_rows(dataset_name: str) -> list[dict]:
    """Reference ``load_and_process_dataset``: JSONL rows with `turns`,
    truncated to the first turn. Row order (hence row_index) is file order."""
    rows = []
    path = DATASET_ROOT / f"{dataset_name}.jsonl"
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            turns = row["turns"]
            assert isinstance(turns, list) and turns and isinstance(turns[0], str)
            row["turns"] = turns[:1]
            rows.append(row)
    return rows


def harness_exclusions() -> tuple[set[tuple[str, int]], set[str], str]:
    """(dataset, row_index) pairs + prompt texts the U5 harness already used."""
    if not HARNESS_MANIFEST.exists():
        raise SystemExit(
            f"{HARNESS_MANIFEST} not found — it defines the harness prompt set "
            "this calibration run must stay disjoint from. Run "
            "harness/golden_trace.py once (it only builds the manifest before "
            "any model work) or restore the committed manifest."
        )
    manifest = json.loads(HARNESS_MANIFEST.read_text())
    pairs: set[tuple[str, int]] = set()
    texts: set[str] = set()
    rows_by_dataset = {name: load_dataset_rows(name) for name in DATASETS}
    for prompt in manifest["prompts"]:
        dataset = prompt["dataset"]
        row_index = int(prompt["row_index"])
        pairs.add((dataset, row_index))
        texts.add(rows_by_dataset[dataset][row_index]["turns"][0])
    return pairs, texts, str(manifest.get("selection_seed"))


def build_prompt_manifest(manifest_path: Path, generator, num_prompts: int) -> dict:
    """Deterministic held-out sample, templated through the target adapter."""
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if len(manifest["prompts"]) >= num_prompts:
            return manifest

    excluded_pairs, excluded_texts, harness_seed = harness_exclusions()
    assert str(PROMPT_SELECTION_SEED) != harness_seed, (
        "calibration selection seed collides with the harness seed"
    )
    per_dataset = -(-num_prompts // len(DATASETS))  # ceil
    rng = random.Random(PROMPT_SELECTION_SEED)
    prompts = []
    for dataset_name in DATASETS:
        rows = load_dataset_rows(dataset_name)
        order = list(range(len(rows)))
        rng.shuffle(order)
        picked = 0
        for row_index in order:
            if (dataset_name, row_index) in excluded_pairs:
                continue
            text = rows[row_index]["turns"][0]
            if text in excluded_texts:
                continue
            input_ids = generator.encode_prompt(text).tolist()
            if len(input_ids) > MAX_PROMPT_TOKENS:
                continue
            prompts.append(
                {
                    "id": f"{dataset_name}-{row_index}",
                    "dataset": dataset_name,
                    "row_index": row_index,
                    # Alternate fit/eval within each dataset so both splits
                    # cover all domains.
                    "split": "fit" if picked % 2 == 0 else "eval",
                    "num_input_tokens": len(input_ids),
                    "input_ids": input_ids,
                }
            )
            picked += 1
            if picked == per_dataset:
                break
        assert picked == per_dataset, (
            f"{dataset_name}: only found {picked} usable held-out prompts"
        )
    prompts = prompts[:num_prompts]

    manifest = {
        "selection_seed": PROMPT_SELECTION_SEED,
        "prompts_per_dataset": per_dataset,
        "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "excluded_harness_prompts": sorted(f"{d}-{i}" for d, i in excluded_pairs),
        "chat_template": (
            "apply_chat_template(add_generation_prompt=True, "
            "enable_thinking=False), add_special_tokens=False"
        ),
        "prompts": prompts,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {manifest_path} ({len(prompts)} prompts)")
    return manifest


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------


def collect_rounds(
    generator,
    manifest: dict,
    collection_path: Path,
    max_new_tokens: int,
    temperature: float,
) -> None:
    import mlx.core as mx

    collection_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if collection_path.exists():
        with collection_path.open() as handle:
            for line in handle:
                record = json.loads(line)
                if record.get("type") == "prompt_done":
                    done.add(record["prompt_id"])

    prompts = manifest["prompts"]
    todo = [p for p in prompts if p["id"] not in done]
    if not todo:
        print(f"collection already complete ({len(done)} prompts) -> {collection_path}")
        return

    block_size = generator.draft.block_size
    with collection_path.open("a") as handle:
        if not done:
            handle.write(
                json.dumps(
                    {
                        "type": "meta",
                        "target_model": generator.requested_target_model,
                        "draft_model": generator.requested_draft_model,
                        "dtype": "bfloat16",
                        "block_size": block_size,
                        "temperature": temperature,
                        "confidence_threshold": 0.0,
                        "max_new_tokens": max_new_tokens,
                        "base_seed": BASE_SEED,
                    }
                )
                + "\n"
            )
        for prompt_idx, prompt in enumerate(prompts):
            if prompt["id"] in done:
                continue
            rounds: list[dict] = []

            def trace_hook(record: dict) -> None:
                rounds.append(record)

            start_time = time.perf_counter()
            result = generator.generate_from_tokens(
                prompt_tokens=mx.array(prompt["input_ids"], dtype=mx.uint32),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                confidence_threshold=0.0,  # labels must not be censored
                seed=BASE_SEED + prompt_idx,
                trace_hook=trace_hook,
            )
            elapsed = time.perf_counter() - start_time
            for record in rounds:
                handle.write(
                    json.dumps(
                        {
                            "type": "round",
                            "prompt_id": prompt["id"],
                            "dataset": prompt["dataset"],
                            "split": prompt["split"],
                            "round": record["round"],
                            "confidence_logits": record["confidence_logits"],
                            "proposal_len": record["proposal_len"],
                            "accepted_draft_tokens": record["accepted_draft_tokens"],
                            "terminated_by_stop_token": record[
                                "terminated_by_stop_token"
                            ],
                        }
                    )
                    + "\n"
                )
            handle.write(
                json.dumps({"type": "prompt_done", "prompt_id": prompt["id"]}) + "\n"
            )
            handle.flush()
            metrics = result.metrics
            print(
                f"[{prompt['split']}] {prompt['id']}: "
                f"{metrics['num_output_tokens']} tok in {elapsed:.1f}s "
                f"({metrics['generation_tps']:.1f} tok/s), "
                f"rounds={len(rounds)}, tau={metrics['avg_acceptance_length']:.2f}",
                flush=True,
            )


def load_rounds(collection_path: Path) -> tuple[dict, list[dict]]:
    meta: dict = {}
    rounds: list[dict] = []
    with collection_path.open() as handle:
        for line in handle:
            record = json.loads(line)
            if record["type"] == "meta":
                meta = record
            elif record["type"] == "round":
                rounds.append(record)
    return meta, rounds


def rounds_to_arrays(rounds: list[dict]) -> tuple[list[list[float]], list[list[int]]]:
    """(confidence logits, cumulative prefix labels) per round, truncated to
    the round's effective length.

    Label semantics mirror reference ``verify_draft_tokens``: label[k] = 1 iff
    the first k+1 drafted tokens were all accepted. On stop-token termination
    the effective length is the accepted count (positions past an accepted
    EOS have no defined label — reference ``effective_proposal_length``).
    """
    logits_rows: list[list[float]] = []
    label_rows: list[list[int]] = []
    for record in rounds:
        confidence_logits = record["confidence_logits"]
        if confidence_logits is None:
            continue
        accepted = int(record["accepted_draft_tokens"])
        if record["terminated_by_stop_token"]:
            valid_len = accepted
        else:
            valid_len = int(record["proposal_len"])
        valid_len = min(valid_len, len(confidence_logits))
        if valid_len <= 0:
            continue
        logits_rows.append([float(v) for v in confidence_logits[:valid_len]])
        label_rows.append(
            [1 if k < accepted else 0 for k in range(valid_len)]
        )
    return logits_rows, label_rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def fmt(value: float, digits: int = 4) -> str:
    return "nan" if np.isnan(value) else f"{value:.{digits}f}"


def position_table(raw_rows: list[dict], cal_rows: list[dict]) -> list[str]:
    lines = [
        "| position | count | accept rate | ECE raw | ECE cal | AUROC raw | AUROC cal | Brier raw | Brier cal |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for raw, cal in zip(raw_rows, cal_rows):
        lines.append(
            f"| {int(raw['position']) + 1} | {int(raw['count'])} "
            f"| {fmt(raw['target_mean'])} "
            f"| {fmt(raw['ece'])} | {fmt(cal['ece'])} "
            f"| {fmt(raw['auroc'])} | {fmt(cal['auroc'])} "
            f"| {fmt(raw['brier'])} | {fmt(cal['brier'])} |"
        )
    raw_mean = summarize_metrics(raw_rows)
    cal_mean = summarize_metrics(cal_rows)
    lines.append(
        f"| **weighted mean** | | {fmt(raw_mean['target_mean'])} "
        f"| **{fmt(raw_mean['ece'])}** | **{fmt(cal_mean['ece'])}** "
        f"| {fmt(raw_mean['auroc'])} | {fmt(cal_mean['auroc'])} "
        f"| {fmt(raw_mean['brier'])} | {fmt(cal_mean['brier'])} |"
    )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--draft", default=DEFAULT_DRAFT)
    parser.add_argument("--num-prompts", type=int, default=40)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--collection", type=Path, default=DEFAULT_COLLECTION)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument(
        "--recollect",
        action="store_true",
        help="delete the cached collection JSONL and re-run generation",
    )
    parser.add_argument(
        "--fit-only",
        action="store_true",
        help="skip model loading/generation; fit + report from the cached JSONL",
    )
    parser.add_argument(
        "--no-write-config",
        action="store_true",
        help="do not write sts_temperatures into the draft model config.json",
    )
    args = parser.parse_args()

    manifest_path = args.collection.parent / "prompts.json"

    if args.recollect and args.collection.exists():
        args.collection.unlink()

    if args.fit_only:
        if not args.collection.exists():
            raise SystemExit(f"--fit-only but {args.collection} does not exist")
        manifest = json.loads(manifest_path.read_text())
        block_size = json.loads(
            (Path(args.draft) / "config.json").read_text()
        )["dspark_config"]["block_size"]
    else:
        from dspark_metal.api import DSparkGenerator

        print(f"loading target {args.target} + draft {args.draft} (bf16) ...", flush=True)
        generator = DSparkGenerator(target_model=args.target, draft_model=args.draft)
        block_size = generator.draft.block_size
        manifest = build_prompt_manifest(manifest_path, generator, args.num_prompts)
        collect_rounds(
            generator,
            manifest,
            args.collection,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )

    meta, rounds = load_rounds(args.collection)
    block_size = int(meta.get("block_size", block_size))
    split_of = {p["id"]: p["split"] for p in manifest["prompts"]}
    fit_rounds = [r for r in rounds if split_of.get(r["prompt_id"]) == "fit"]
    eval_rounds = [r for r in rounds if split_of.get(r["prompt_id"]) == "eval"]
    fit_logits, fit_labels = rounds_to_arrays(fit_rounds)
    eval_logits, eval_labels = rounds_to_arrays(eval_rounds)
    print(
        f"collection: {len(rounds)} rounds "
        f"({len(fit_logits)} fit / {len(eval_logits)} eval usable)"
    )

    print("fitting STS temperatures (left-to-right grid search) ...", flush=True)
    temps = fit_sts(fit_logits, fit_labels, block_size)
    print("fitted temperatures:", [round(t, 4) for t in temps])

    results = {}
    for split_name, split_logits, split_labels in (
        ("fit", fit_logits, fit_labels),
        ("eval", eval_logits, eval_labels),
    ):
        raw_rows = per_position_metrics(split_logits, split_labels, block_size)
        cal_rows = per_position_metrics(split_logits, split_labels, block_size, temps)
        results[split_name] = {
            "raw_rows": raw_rows,
            "cal_rows": cal_rows,
            "raw_mean": summarize_metrics(raw_rows),
            "cal_mean": summarize_metrics(cal_rows),
            "raw_pooled": pooled_cumulative_metrics(split_logits, split_labels, block_size),
            "cal_pooled": pooled_cumulative_metrics(
                split_logits, split_labels, block_size, temps
            ),
        }

    # Acceptance stats over the whole collection.
    accepted = np.array([int(r["accepted_draft_tokens"]) for r in rounds], dtype=np.float64)
    proposal = np.array([int(r["proposal_len"]) for r in rounds], dtype=np.float64)
    acceptance_stats = {
        "num_prompts": len(manifest["prompts"]),
        "num_rounds": len(rounds),
        "mean_accepted_drafts_per_round": float(accepted.mean()),
        "mean_proposal_len": float(proposal.mean()),
        "draft_acceptance_rate": float(accepted.sum() / proposal.sum()),
        "tau_mean_committed_per_round": float(accepted.mean() + 1.0),
    }

    metadata = {
        "fitted_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "target_model": meta.get("target_model", args.target),
        "dtype": meta.get("dtype", "bfloat16"),
        "temperature": meta.get("temperature", args.temperature),
        "confidence_threshold": 0.0,
        "prompt_selection_seed": PROMPT_SELECTION_SEED,
        "num_fit_rounds": len(fit_logits),
        "num_eval_rounds": len(eval_logits),
        "grid": {
            "min": float(min(DEFAULT_GRID)),
            "max": float(max(DEFAULT_GRID)),
            "size": len(DEFAULT_GRID),
            "spacing": "log",
        },
        "eval_ece_raw": results["eval"]["raw_mean"]["ece"],
        "eval_ece_calibrated": results["eval"]["cal_mean"]["ece"],
    }
    if args.no_write_config:
        print("--no-write-config: NOT writing temps into the model config")
    else:
        config_path = save_sts_temperatures(args.draft, temps, metadata)
        print(f"wrote sts_temperatures into {config_path}")

    # --- summary.json (machine-readable, consumed by tests/test_sts.py) ----
    summary = {
        "temps": temps,
        "block_size": block_size,
        "acceptance": acceptance_stats,
        "metadata": metadata,
        "eval": {
            "raw_mean": results["eval"]["raw_mean"],
            "cal_mean": results["eval"]["cal_mean"],
            "raw_pooled": results["eval"]["raw_pooled"],
            "cal_pooled": results["eval"]["cal_pooled"],
        },
        "fit": {
            "raw_mean": results["fit"]["raw_mean"],
            "cal_mean": results["fit"]["cal_mean"],
        },
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")

    # --- markdown report --------------------------------------------------
    lines = [
        "# STS calibration report — dspark_qwen3_4b_block7 (U6)",
        "",
        f"Generated by `scripts/calibrate.py` on {metadata['fitted_at']}.",
        "",
        "Sequential Temperature Scaling (paper §3.2.1): per-position 1-D grid",
        "search over confidence temperatures, left to right, minimizing the ECE",
        "of the cumulative survival product with earlier positions frozen.",
        "Metric definitions (equal-width-bin ECE, histogram AUROC, Brier) mirror",
        "`refs/deepspec/deepspec/eval/dspark/confidence_head.py` (20 coarse /",
        "1000 fine bins); all metrics below are computed on the cumulative",
        "survival product `a_k = prod_{i<=k} c_i` against the prefix-acceptance",
        "label (1 iff the first k drafted tokens were all accepted).",
        "",
        "## Configuration",
        "",
        f"- target: `{metadata['target_model']}` (bf16, production numerics)",
        f"- draft: `{Path(args.draft).name}` (block_size={block_size})",
        f"- collection: {acceptance_stats['num_prompts']} held-out prompts "
        f"(selection seed {PROMPT_SELECTION_SEED}, 8/dataset from "
        f"{', '.join(DATASETS)}; disjoint from the U5 harness prompt set), "
        f"temperature {metadata['temperature']}, confidence_threshold 0.0, "
        f"{meta.get('max_new_tokens', args.max_new_tokens)} new tokens per prompt, "
        f"seeded (base {meta.get('base_seed', BASE_SEED)})",
        f"- split: 50/50 fit/eval by prompt (alternating within dataset); "
        f"{metadata['num_fit_rounds']} fit rounds / "
        f"{metadata['num_eval_rounds']} eval rounds",
        f"- grid: {metadata['grid']['size']} log-spaced temperatures in "
        f"[{metadata['grid']['min']:.2f}, {metadata['grid']['max']:.2f}]",
        "",
        "## Collection stats",
        "",
        f"- rounds: {acceptance_stats['num_rounds']}",
        f"- mean accepted drafts/round: "
        f"{acceptance_stats['mean_accepted_drafts_per_round']:.3f} "
        f"of {acceptance_stats['mean_proposal_len']:.1f} proposed "
        f"(acceptance rate {acceptance_stats['draft_acceptance_rate']:.3f})",
        f"- tau (mean committed tokens/round incl. bonus): "
        f"{acceptance_stats['tau_mean_committed_per_round']:.3f}",
        "",
        "## Fitted temperatures",
        "",
        "| position | " + " | ".join(str(i + 1) for i in range(block_size)) + " |",
        "|---|" + "---|" * block_size,
        "| temperature | " + " | ".join(f"{t:.3f}" for t in temps) + " |",
        "",
        "Temperatures > 1 soften an overconfident position; 1.0 = identity.",
        "",
        "## Eval split (held-out prompts)",
        "",
        *position_table(results["eval"]["raw_rows"], results["eval"]["cal_rows"]),
        "",
        "Pooled over all positions (every (a_k, label) pair):",
        "",
        "| | count | ECE | AUROC | Brier |",
        "|---|---:|---:|---:|---:|",
        f"| raw | {results['eval']['raw_pooled']['count']} "
        f"| {fmt(results['eval']['raw_pooled']['ece'])} "
        f"| {fmt(results['eval']['raw_pooled']['auroc'])} "
        f"| {fmt(results['eval']['raw_pooled']['brier'])} |",
        f"| calibrated | {results['eval']['cal_pooled']['count']} "
        f"| {fmt(results['eval']['cal_pooled']['ece'])} "
        f"| {fmt(results['eval']['cal_pooled']['auroc'])} "
        f"| {fmt(results['eval']['cal_pooled']['brier'])} |",
        "",
        "## Fit split (sanity: in-sample)",
        "",
        *position_table(results["fit"]["raw_rows"], results["fit"]["cal_rows"]),
        "",
        "## Verdict",
        "",
        f"- eval weighted-mean ECE: {fmt(results['eval']['raw_mean']['ece'])} -> "
        f"{fmt(results['eval']['cal_mean']['ece'])}",
        f"- eval pooled ECE: {fmt(results['eval']['raw_pooled']['ece'])} -> "
        f"{fmt(results['eval']['cal_pooled']['ece'])}",
        "- AUROC is unchanged by construction (temperature scaling is",
        "  order-preserving within each position; tiny pooled-AUROC shifts come",
        "  only from cross-position re-ranking of the cumulative products).",
        "",
    ]
    improved = (
        results["eval"]["cal_mean"]["ece"] <= results["eval"]["raw_mean"]["ece"]
    )
    lines.append(
        "**VERDICT: PASS — calibration improves held-out ECE**"
        if improved
        else "**VERDICT: FAIL — calibrated ECE did not improve on the eval split**"
    )
    lines.append("")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines))
    print(f"wrote {args.report}")
    print(f"wrote {args.summary}")
    print(
        f"eval ECE (weighted mean): {results['eval']['raw_mean']['ece']:.4f} -> "
        f"{results['eval']['cal_mean']['ece']:.4f}"
    )


if __name__ == "__main__":
    main()
