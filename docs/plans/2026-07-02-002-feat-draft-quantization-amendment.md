---
title: "feat: Whole-draft quantization (q8/q4) + verified-defaults release posture"
type: feat-amendment
date: 2026-07-02
amends: 2026-07-01-001-feat-dspark-mlx-port-plan.md
---

# Amendment: draft quantization (U6b) and the verified-defaults claim structure

## Why this amendment exists

Competitive analysis (`docs/2026-07-02-ecosystem-analysis.md`) surfaced popfido's finding that
8-bit-quantizing the **whole draft** (embedding + backbone + lm_head + Markov head) is
acceptance-lossless (his τ 6.12 → 6.11) and the single largest speed lever on Metal
(Qwen3-14B 2.07x → 2.36x; 4B 1.26x → 1.67x). His profiling shows the bf16 draft, not the
verify, is the single-stream bottleneck. Our own 4B numbers (1.38x, τ 4.03) project the 8B bf16
gate at ~1.9-2.0x — marginal. A q8 draft projects ~2.3-2.5x.

Two claims must never be conflated, and the whole proof strategy hangs on the distinction:

- **Output losslessness** is a property of the *verify step*, not the draft. A quantized (even
  garbage) draft cannot change what tokens are emitted — greedy verify emits exactly the target
  argmax stream; temp>0 rejection sampling emits an exact sample from the target distribution.
  Draft quality only moves τ (speed). This is why "free" is even possible.
- **Acceptance-neutrality** ("free") is an *empirical* claim about τ at a given precision, and
  must be shown with equivalence statistics, not a single point estimate.

## New requirements

- **R15 (whole-draft quantization).** `--quant-draft {bf16,8,4}` quantizes the draft backbone
  Linears, `fc`, `lm_head` copy, `embed_tokens` (QuantizedEmbedding), and the Markov head
  (`markov_w1` as QuantizedEmbedding, `markov_w2` rank→vocab Linear — the big per-block matmul).
  Confidence head `proj` stays fp (out_features=1; negligible). Partial quantization
  (Linears-only, shared bf16 embed) is explicitly rejected — popfido measured it worse on all
  axes; our converter audit records which variant a converted model uses.
- **R16 (acceptance-neutrality evidence).** For each quant level: paired per-prompt Δτ vs the
  bf16 draft on the 5-domain eval set (alpaca/gsm8k/humaneval/math500/mt-bench), N ≥ 50 prompts,
  seeded, report mean Δτ with 95% CI. "Free" may be claimed for a level only if the CI lies
  within ±2% relative (TOST-style equivalence). Expected: q8 passes, q4 lands −3..−7% and is
  labeled "smaller, slightly slower to accept" — reported honestly, never called free.
- **R17 (verified defaults).** The shipped default config is chosen by measurement, not vibes,
  and every default is traceable to a committed report: draft quant default = q8 *iff* R16
  passes; `confidence_threshold` default 0.0 (our sweep + popfido's finding #2 concur: gating
  hurts on memory-bound Metal); thinking-mode guidance documented (halves acceptance on Qwen3).
  A `PROOF.md` maps every README claim → evidence artifact → one-command reproduction.

## New unit U6b: whole-draft quantization

- **Goal:** `--quant-draft` end to end (convert-time or load-time), with parity/neutrality tests.
- **Requirements:** R15, R16
- **Dependencies:** U2 (converter + audit), U3 (draft modules), U4 (runtime); runs BEFORE the
  U7 gate (U7 now consumes it).
- **Files:** `dspark_mlx/quant.py` (new), `convert.py` (flag + audit fields), `runtime.py`
  (no change expected — quantized modules are drop-in), `tests/test_quant.py`,
  `benchmarks/quant-neutrality-report.md`
- **Approach:** load-time `nn.quantize(draft, group_size=64, bits={8,4}, class_predicate=...)`
  quantizing Linears + both Embeddings; skip `confidence_head.proj` and all norms. Persisted
  quantized export optional (smaller disk, faster load) — audit block records
  `draft_quant: {bits, group_size, scope: whole}` so benchmark reports are self-describing.
  Interaction with the R10 weight-sharing audit: when target is bf16 and embed/lm_head are
  identical, sharing saved memory; a q8 draft takes its own quantized copies instead (+0.5x the
  bf16 copy size but faster draft lm_head matmul) — popfido's data says whole-quant wins on all
  three axes anyway; our report re-verifies on our stack.
- **Test scenarios:** quantized 4B draft runs a forward with no NaN and shapes preserved;
  greedy stream with q8 draft is token-identical to the *target-only* vanilla stream on ≥10
  prompts × 512 tokens (losslessness is draft-independent — the strongest cheap user-visible
  proof); τ with q8 within equivalence bound per R16 (model-gated integration run); q4 report
  generated with its measured degradation; audit block round-trips.
- **Verification:** `benchmarks/quant-neutrality-report.md` committed with Δτ CIs for q8/q4 on
  4B; q8 default enabled only on a PASS.

## U7 amendments (benchmark matrix + gate config)

- Matrix becomes **target precision × draft precision**: {bf16, 8-bit, 4-bit target} ×
  {bf16, q8 draft} (+ q4 draft memory row). Thinking pinned off for Qwen3 rows (or dual-row).
- **Gate change:** R5's ≥2x on Qwen3-8B is evaluated on the *shipped default config*
  (q8 draft if R16 passed), with the bf16/bf16 row reported alongside. Rationale: the promise
  made to users is about the config they get by default; the bf16 row remains for
  apples-to-apples with the paper and competitors.
- Add per-window curve rows for the q8 config to the 32k curve (draft-KV growth interacts with
  long context; profile before attributing decay to τ).

## U8 amendments (how the proof is shown)

- **`PROOF.md`** (or README section "Every claim, verified"): a table of claim → evidence →
  repro command. Example rows: "output identical to vanilla greedy" → runtime stub test +
  10×512 token-identity run → `uv run pytest -m integration tests/test_quant.py -k identity`;
  "matches DeepSeek's reference" → U5 golden-trace report → harness README; "q8 is free" →
  quant-neutrality report (Δτ CI) → `dspark-mlx-bench quant-sweep`; "2x+ on 8B" →
  results-qwen3.md curve + raw JSONL → `dspark-mlx-bench repro --section 8b`.
- **Defaults table** in README: model → recommended draft + quant + threshold + expected
  speedup *range* (not a single number) per Apple Silicon tier, each cell footnoted to a report.
- **Honest-scope box:** works only for targets with published DSpark drafts (Qwen3-4B/8B/14B,
  Gemma4-12B-it when U-Gemma lands); instruct models only; thinking mode halves acceptance;
  speedup is prompt- and hardware-dependent (quote median + range).
- **Side-by-side demo GIF** (vanilla vs dspark, same seed, tok/s counter) — the visceral proof;
  ARahim's demo.gif shows the format works.
- Publish raw bench JSONL; CI smoke re-checks report tables were generated from the committed
  raw files (no hand-edited numbers).

## Is it worth it (decision record)

Yes, and it is cheap: 1-2 sessions of mechanical MLX work against an existing harness that can
*verify* rather than assert every property. It is the difference between "we hit ~1.95x,
gate marginal" and "~2.3-2.5x, gate cleared with margin" on the 8B target, plus roughly half
the draft memory. The feature is not novel (popfido shipped `--quant-draft`); the novelty we
add is the equivalence-tested neutrality claim, measured defaults, and the claim→proof→repro
chain — which is the project's identity anyway.
