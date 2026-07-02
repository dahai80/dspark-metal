#!/usr/bin/env python
"""Tiered correctness gates over golden traces (reference vs MLX).

Consumes the JSONL traces written by harness/golden_trace.py (PyTorch
reference, CPU fp32) and harness/mlx_trace.py (dspark_metal), computes the U5
acceptance gates, and emits benchmarks/correctness-report.md plus an exit
code (0 = all gates pass).

Gates:
- Tier 2 (R3): greedy fp32 token-exact — MLX fp32 committed token streams must
  match the reference token-for-token over 512 tokens x 20 prompts. Divergences
  are reported with position and the top-logit gap at the divergence point on
  both sides; per plan R3 a divergence may only be excluded when it is a
  near-tie (gap < NEAR_TIE_GAP), i.e. a numerics tie-flip, not a real bug.
- Tier 3 (R4): mean acceptance length tau at temperature 1.0 within 5% of the
  reference (each side uses its own seeded RNG stream; statistics compared,
  not per-token decisions), plus per-position acceptance-rate curves.
- Threshold sweep: tau must shift in the same direction with comparable
  magnitude on both sides for confidence thresholds {0, 0.3, 0.5}.

Pure stdlib; runs in either venv:

    uv run python harness/compare.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

NEAR_TIE_GAP = 1e-3  # logit gap below which a greedy divergence is a tie-flip
TAU_REL_TOL = 0.05  # Tier 3: 5% (plan R4)
# Sweep "comparable magnitude": per-threshold tau delta (vs threshold 0) must
# match the reference's direction, and its size within 30% relative or 0.15
# absolute, whichever is looser.
SWEEP_REL_TOL = 0.30
SWEEP_ABS_TOL = 0.15


# ---------------------------------------------------------------------------
# Trace loading
# ---------------------------------------------------------------------------


def load_run(run_dir: Path) -> dict | None:
    """{prompt_id: {'meta':..., 'rounds':[...], 'summary':...}, '_run': run.json}"""
    if not (run_dir / "run.json").exists():
        return None
    run = {"_run": json.loads((run_dir / "run.json").read_text())}
    for trace_path in sorted(run_dir.glob("*.jsonl")):
        lines = [json.loads(line) for line in trace_path.read_text().splitlines()]
        meta = lines[0]
        assert meta["type"] == "meta", trace_path
        summary = lines[-1]
        assert summary["type"] == "summary", trace_path
        run[meta["prompt_id"]] = {
            "meta": meta,
            "rounds": [line for line in lines[1:-1] if line["type"] == "round"],
            "summary": summary,
        }
    return run


def prompt_ids(run: dict) -> list[str]:
    return list(run["_run"]["prompt_ids"])


def trim_at_stop(tokens: list[int], stop_token_ids: list[int]) -> list[int]:
    stops = set(stop_token_ids)
    for idx, token in enumerate(tokens):
        if token in stops:
            return tokens[: idx + 1]
    return tokens


# ---------------------------------------------------------------------------
# Tier 2: greedy token-exact
# ---------------------------------------------------------------------------


def locate_round(rounds: list[dict], gen_pos: int) -> tuple[dict, int] | None:
    """Map generated-stream position (0 = prefill token) to (round, offset)."""
    if gen_pos == 0:
        return None  # prefill token, not produced by a verify round
    offset = gen_pos - 1
    for record in rounds:
        committed = record["committed_tokens"]
        if offset < len(committed):
            return record, offset
        offset -= len(committed)
    return None


def top_logit_gap(
    top_ids: list[list[int]],
    top_logits: list[list[float]],
    pos: int,
    other_token: int,
) -> tuple[float, bool]:
    """Gap between this side's top-1 logit and the other side's token logit
    at verify position ``pos``. Returns (gap, exact) — exact=False means the
    other token fell outside the recorded top-k, so gap is a lower bound."""
    ids = top_ids[pos]
    logits = top_logits[pos]
    if other_token in ids:
        return logits[0] - logits[ids.index(other_token)], True
    return logits[0] - logits[-1], False


def analyze_divergence(ref: dict, mlx: dict, pos: int) -> dict:
    ref_gen = ref["summary"]["generated_ids"]
    mlx_gen = mlx["summary"]["generated_ids"]
    ref_token, mlx_token = ref_gen[pos], mlx_gen[pos]
    result = {
        "position": pos,
        "ref_token": ref_token,
        "mlx_token": mlx_token,
        "mlx_gap": None,
        "mlx_gap_exact": None,
        "ref_gap": None,
        "ref_gap_exact": None,
    }
    if pos == 0:
        m = mlx["meta"]
        result["mlx_gap"], result["mlx_gap_exact"] = top_logit_gap(
            m["prefill_top_ids"], m["prefill_top_logits"], 0, ref_token
        )
        r = ref["meta"]
        result["ref_gap"], result["ref_gap_exact"] = top_logit_gap(
            r["prefill_top_ids"], r["prefill_top_logits"], 0, mlx_token
        )
        return result

    located = locate_round(mlx["rounds"], pos)
    if located is not None:
        record, offset = located
        result["mlx_gap"], result["mlx_gap_exact"] = top_logit_gap(
            record["verify_top_ids"], record["verify_top_logits"], offset, ref_token
        )
    located = locate_round(ref["rounds"], pos)
    if located is not None:
        record, offset = located
        result["ref_gap"], result["ref_gap_exact"] = top_logit_gap(
            record["verify_top_ids"], record["verify_top_logits"], offset, mlx_token
        )
    return result


def compare_greedy(ref_run: dict, mlx_run: dict) -> dict:
    """Token-exact comparison over all shared prompts."""
    per_prompt = []
    for prompt_id in prompt_ids(ref_run):
        ref = ref_run[prompt_id]
        mlx = mlx_run[prompt_id]
        stops = ref["meta"]["stop_token_ids"]
        ref_gen = trim_at_stop(ref["summary"]["generated_ids"], stops)
        mlx_gen = trim_at_stop(mlx["summary"]["generated_ids"], stops)
        common = min(len(ref_gen), len(mlx_gen))
        first_div = None
        for idx in range(common):
            if ref_gen[idx] != mlx_gen[idx]:
                first_div = idx
                break
        mismatched_tail = 0
        if first_div is not None:
            mismatched_tail = sum(
                1 for i in range(first_div, common) if ref_gen[i] != mlx_gen[i]
            )
        entry = {
            "prompt_id": prompt_id,
            "ref_len": len(ref_gen),
            "mlx_len": len(mlx_gen),
            "compared": common,
            "first_divergence": first_div,
            "mismatched_from_divergence": mismatched_tail,
            "length_mismatch_without_divergence": (
                first_div is None and len(ref_gen) != len(mlx_gen)
            ),
            "analysis": None,
        }
        if first_div is not None:
            entry["analysis"] = analyze_divergence(ref, mlx, first_div)
        per_prompt.append(entry)

    divergent = [p for p in per_prompt if p["first_divergence"] is not None]
    length_odd = [p for p in per_prompt if p["length_mismatch_without_divergence"]]
    all_near_tie = all(
        p["analysis"]["mlx_gap"] is not None
        and p["analysis"]["mlx_gap_exact"]
        and abs(p["analysis"]["mlx_gap"]) < NEAR_TIE_GAP
        for p in divergent
    )
    total_tokens = sum(p["compared"] for p in per_prompt)
    return {
        "per_prompt": per_prompt,
        "num_prompts": len(per_prompt),
        "total_tokens_compared": total_tokens,
        "num_divergent_prompts": len(divergent),
        "num_length_mismatch": len(length_odd),
        "all_divergences_near_tie": all_near_tie,
        "exact": not divergent and not length_odd,
        "passed": (not length_odd) and (not divergent or all_near_tie),
    }


# ---------------------------------------------------------------------------
# Tier 3: tau + per-position acceptance rates
# ---------------------------------------------------------------------------


def tau_stats(run: dict, block_size: int = 7) -> dict:
    acceptance_sum = 0
    proposal_sum = 0
    rounds = 0
    proposals_at = [0] * block_size
    accepted_at = [0] * block_size
    for prompt_id in prompt_ids(run):
        summary = run[prompt_id]["summary"]
        acc = summary["acceptance_lengths"]
        prop = summary["proposal_lengths"]
        adl = summary["accepted_draft_lengths"]
        assert len(acc) == len(prop) == len(adl)
        rounds += len(acc)
        acceptance_sum += sum(acc)
        proposal_sum += sum(prop)
        for p_len, a_len in zip(prop, adl):
            for pos in range(block_size):
                if p_len > pos:
                    proposals_at[pos] += 1
                if a_len > pos:
                    accepted_at[pos] += 1
    tau = acceptance_sum / max(rounds, 1)
    return {
        "rounds": rounds,
        "tau": tau,
        "draft_tokens_per_proposal": proposal_sum / max(rounds, 1),
        "verify_rate": acceptance_sum / max(proposal_sum + rounds, 1),
        "accept_rate_by_position": [
            (accepted_at[i] / proposals_at[i]) if proposals_at[i] else None
            for i in range(block_size)
        ],
        "generated_tokens": sum(
            run[p]["summary"]["num_generated"] for p in prompt_ids(run)
        ),
    }


def compare_tau(ref_run: dict, mlx_run: dict) -> dict:
    ref_stats = tau_stats(ref_run)
    mlx_stats = tau_stats(mlx_run)
    rel = abs(mlx_stats["tau"] - ref_stats["tau"]) / max(ref_stats["tau"], 1e-9)
    return {
        "ref": ref_stats,
        "mlx": mlx_stats,
        "tau_rel_diff": rel,
        "passed": rel <= TAU_REL_TOL,
    }


# ---------------------------------------------------------------------------
# Threshold sweep
# ---------------------------------------------------------------------------


def compare_sweep(pairs: dict[str, tuple[dict, dict]]) -> dict:
    """pairs: {threshold_label: (ref_run, mlx_run)} — threshold 0 is baseline."""
    rows = {}
    for label, (ref_run, mlx_run) in pairs.items():
        rows[label] = {"ref": tau_stats(ref_run), "mlx": tau_stats(mlx_run)}
    labels = sorted(rows, key=float)
    base = labels[0]
    checks = []
    for label in labels[1:]:
        ref_delta = rows[label]["ref"]["tau"] - rows[base]["ref"]["tau"]
        mlx_delta = rows[label]["mlx"]["tau"] - rows[base]["mlx"]["tau"]
        same_direction = (
            ref_delta == mlx_delta == 0.0
            or (ref_delta > 0) == (mlx_delta > 0)
        )
        comparable = abs(mlx_delta - ref_delta) <= max(
            SWEEP_REL_TOL * abs(ref_delta), SWEEP_ABS_TOL
        )
        checks.append(
            {
                "threshold": label,
                "ref_delta": ref_delta,
                "mlx_delta": mlx_delta,
                "same_direction": same_direction,
                "comparable_magnitude": comparable,
                "passed": same_direction and comparable,
            }
        )
    first_ref = pairs[base][0]
    return {"rows": rows, "labels": labels, "checks": checks,
            "num_prompts": len(prompt_ids(first_ref)),
            "max_new_tokens": first_ref["_run"]["job"]["max_new_tokens"],
            "passed": all(c["passed"] for c in checks)}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def fmt(value, digits=4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def greedy_section(title: str, result: dict | None, gate: bool) -> list[str]:
    lines = [f"### {title}", ""]
    if result is None:
        lines += ["_Not run._", ""]
        return lines
    lines += [
        f"- Prompts: {result['num_prompts']}, tokens compared: "
        f"{result['total_tokens_compared']}",
        f"- Divergent prompts: {result['num_divergent_prompts']}"
        + (
            "" if result["exact"] else
            f" (all near-tie: {result['all_divergences_near_tie']})"
        ),
        f"- **Result: {'EXACT' if result['exact'] else ('PASS (near-tie only)' if result['passed'] else 'FAIL')}**"
        if gate
        else f"- Result: {'exact' if result['exact'] else str(result['num_divergent_prompts']) + ' divergent prompts'} (informational)",
        "",
        "| prompt | tokens | first divergence | ref tok | mlx tok | mlx top1-gap to ref tok | ref top1-gap to mlx tok |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in result["per_prompt"]:
        a = p["analysis"]
        lines.append(
            f"| {p['prompt_id']} | {p['compared']} | "
            f"{fmt(p['first_divergence'])} | "
            + (
                f"{a['ref_token']} | {a['mlx_token']} | "
                f"{fmt(a['mlx_gap'], 6)}{'' if a['mlx_gap_exact'] else ' (>=, outside top-4)'} | "
                f"{fmt(a['ref_gap'], 6)}{'' if a['ref_gap_exact'] else ' (>=, outside top-4)'} |"
                if a
                else "- | - | - | - |"
            )
        )
    lines.append("")
    return lines


def position_table(ref_stats: dict, mlx_stats: dict) -> list[str]:
    lines = [
        "| position | ref accept rate | mlx accept rate | abs diff |",
        "|---|---|---|---|",
    ]
    for pos, (r, m) in enumerate(
        zip(ref_stats["accept_rate_by_position"], mlx_stats["accept_rate_by_position"])
    ):
        diff = None if (r is None or m is None) else abs(r - m)
        lines.append(f"| {pos} | {fmt(r)} | {fmt(m)} | {fmt(diff)} |")
    lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--traces", type=Path, default=REPO_ROOT / "harness" / "traces"
    )
    parser.add_argument(
        "--report", type=Path, default=REPO_ROOT / "benchmarks" / "correctness-report.md"
    )
    args = parser.parse_args()
    traces = args.traces

    ref = lambda name: load_run(traces / "ref" / name)  # noqa: E731
    mlx = lambda name: load_run(traces / "mlx" / name)  # noqa: E731

    # --- pipeline validation (light stage) ---
    light = None
    if ref("light") and mlx("light-float32"):
        light = compare_greedy(ref("light"), mlx("light-float32"))

    # --- gates ---
    gates: dict[str, bool] = {}

    tier2 = None
    ref_tier2, mlx_tier2 = ref("tier2"), mlx("tier2-float32")
    if ref_tier2 and mlx_tier2:
        tier2 = compare_greedy(ref_tier2, mlx_tier2)
        gates["Tier 2 greedy token-exact (fp32, R3)"] = tier2["passed"]

    tier2_bf16 = None
    mlx_tier2_bf16 = mlx("tier2-bfloat16")
    if ref_tier2 and mlx_tier2_bf16:
        tier2_bf16 = compare_greedy(ref_tier2, mlx_tier2_bf16)

    tier3 = None
    ref_tier3, mlx_tier3 = ref("tier3"), mlx("tier3-float32")
    if ref_tier3 and mlx_tier3:
        tier3 = compare_tau(ref_tier3, mlx_tier3)
        gates["Tier 3 tau within 5% (temp 1.0, R4)"] = tier3["passed"]

    tier3_bf16 = None
    mlx_tier3_bf16 = mlx("tier3-bfloat16")
    if ref_tier3 and mlx_tier3_bf16:
        tier3_bf16 = compare_tau(ref_tier3, mlx_tier3_bf16)

    sweep = None
    sweep_pairs = {}
    for label, name in (("0.0", "sweep-th00"), ("0.3", "sweep-th03"), ("0.5", "sweep-th05")):
        ref_s, mlx_s = ref(name), mlx(f"{name}-float32")
        if ref_s and mlx_s:
            sweep_pairs[label] = (ref_s, mlx_s)
    if len(sweep_pairs) == 3:
        sweep = compare_sweep(sweep_pairs)
        gates["Threshold sweep tau shift (0/0.3/0.5)"] = sweep["passed"]

    required = [
        "Tier 2 greedy token-exact (fp32, R3)",
        "Tier 3 tau within 5% (temp 1.0, R4)",
        "Threshold sweep tau shift (0/0.3/0.5)",
    ]
    missing = [g for g in required if g not in gates]
    verdict = "PASS" if not missing and all(gates.values()) else "FAIL"

    # --- report ---
    lines = [
        "# dspark-metal correctness report (U5 golden-trace gates)",
        "",
        f"Date: {date.today().isoformat()}",
        "",
        "Reference: DeepSpec PyTorch (refs/deepspec) driven via "
        "`generate_decoding_sample` with reimplemented evaluator closures — "
        "CPU, **float32** (the reference evaluator hardcodes bf16; fp32 chosen "
        "for determinism, so tau here is not directly comparable to DeepSpec's "
        "published bf16 numbers), attn=sdpa, `Qwen/Qwen3-4B` + "
        "`deepseek-ai/dspark_qwen3_4b_block7`.",
        "",
        "MLX side: `dspark_metal` full verify mode on the identical templated "
        "`input_ids` (dumped to harness/traces/prompts.json — no tokenizer "
        "drift possible), same stop tokens, Metal GPU. Tier 2/Tier 3 gate runs "
        "cast both models to fp32; bf16 runs are informational.",
        "",
        "Prompt set: 20 prompts, 4 each from alpaca / gsm8k / humaneval / "
        "math500 / mt-bench, sampled deterministically (seed 0, prompt length "
        "<= 400 tokens); see harness/traces/prompts.json.",
        "",
        "## Gate summary",
        "",
        "| gate | result |",
        "|---|---|",
    ]
    for gate_name in required:
        if gate_name in gates:
            lines.append(f"| {gate_name} | {'PASS' if gates[gate_name] else 'FAIL'} |")
        else:
            lines.append(f"| {gate_name} | MISSING (traces not found) |")
    lines += ["", f"**VERDICT: {verdict}**", ""]

    lines += ["## Pipeline validation (64 tokens x 5 prompts, greedy)", ""]
    if light:
        lines += [
            f"- {light['num_prompts']} prompts, {light['total_tokens_compared']} "
            f"tokens: {'token-exact' if light['exact'] else 'DIVERGED'}",
            "",
        ]
    else:
        lines += ["_Not run._", ""]

    lines += ["## Tier 2 — greedy token-exact (512 tokens x 20 prompts)", ""]
    lines += greedy_section("fp32 MLX vs fp32 reference (the R3 gate)", tier2, gate=True)
    if tier2 and not tier2["exact"]:
        lines += [
            f"Divergences with an MLX top-logit gap < {NEAR_TIE_GAP} are greedy "
            "tie-flips from platform numerics (documented and excluded per plan "
            "R3); any larger gap is treated as a real bug and fails the gate.",
            "",
        ]
    lines += greedy_section(
        "bf16 MLX vs fp32 reference (informational)", tier2_bf16, gate=False
    )

    lines += ["## Tier 3 — tau parity at temperature 1.0 (512 tokens x 20 prompts)", ""]
    if tier3:
        r, m = tier3["ref"], tier3["mlx"]
        lines += [
            "Each side samples with its own seeded RNG stream (RNG streams differ "
            "across frameworks by design); statistics are compared, not tokens.",
            "",
            "| metric | reference (fp32 CPU) | MLX (fp32 Metal) | rel diff |",
            "|---|---|---|---|",
            f"| tau (mean accepted length) | {fmt(r['tau'])} | {fmt(m['tau'])} | "
            f"{fmt(tier3['tau_rel_diff'] * 100, 2)}% |",
            f"| verify rounds | {r['rounds']} | {m['rounds']} | |",
            f"| generated tokens | {r['generated_tokens']} | {m['generated_tokens']} | |",
            f"| draft tokens / proposal | {fmt(r['draft_tokens_per_proposal'], 2)} | "
            f"{fmt(m['draft_tokens_per_proposal'], 2)} | |",
            f"| verify rate | {fmt(r['verify_rate'])} | {fmt(m['verify_rate'])} | |",
            "",
            f"**Gate (<= {TAU_REL_TOL:.0%} rel diff): "
            f"{'PASS' if tier3['passed'] else 'FAIL'}**",
            "",
            "Acceptance rate by draft position:",
            "",
        ]
        lines += position_table(r, m)
    else:
        lines += ["_Not run._", ""]
    if tier3_bf16:
        rb, mb = tier3_bf16["ref"], tier3_bf16["mlx"]
        lines += [
            "bf16 MLX (informational): tau = "
            f"{fmt(mb['tau'])} vs reference {fmt(rb['tau'])} "
            f"({fmt(tier3_bf16['tau_rel_diff'] * 100, 2)}% rel diff)",
            "",
        ]

    if sweep:
        lines += [
            f"## Threshold sweep (temp 1.0, {sweep['max_new_tokens']} tokens x "
            f"{sweep['num_prompts']} prompts)",
            "",
        ]
    else:
        lines += ["## Threshold sweep (temp 1.0)", ""]
    if sweep:
        lines += [
            "| threshold | ref tau | mlx tau | ref draft/prop | mlx draft/prop |",
            "|---|---|---|---|---|",
        ]
        for label in sweep["labels"]:
            row = sweep["rows"][label]
            lines.append(
                f"| {label} | {fmt(row['ref']['tau'])} | {fmt(row['mlx']['tau'])} | "
                f"{fmt(row['ref']['draft_tokens_per_proposal'], 2)} | "
                f"{fmt(row['mlx']['draft_tokens_per_proposal'], 2)} |"
            )
        lines += [
            "",
            "| threshold | ref delta-tau vs 0 | mlx delta-tau vs 0 | same direction | comparable magnitude |",
            "|---|---|---|---|---|",
        ]
        for check in sweep["checks"]:
            lines.append(
                f"| {check['threshold']} | {fmt(check['ref_delta'])} | "
                f"{fmt(check['mlx_delta'])} | {check['same_direction']} | "
                f"{check['comparable_magnitude']} |"
            )
        lines += [
            "",
            f"Comparable-magnitude criterion: |mlx delta - ref delta| <= "
            f"max({SWEEP_REL_TOL:.0%} x |ref delta|, {SWEEP_ABS_TOL}). "
            f"**{'PASS' if sweep['passed'] else 'FAIL'}**",
            "",
            "Note: at temperature 1.0 each side drafts different tokens (own RNG), "
            "so per-threshold tau deltas carry sampling noise; the sweep was run "
            "on 10 prompts (extended from an initial 5, where the reference's own "
            "delta-tau ordering was non-monotone at a noise scale comparable to "
            "the tolerance).",
            "",
        ]
    else:
        lines += ["_Not run._", ""]

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.report}")
    print(f"VERDICT: {verdict}")
    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
