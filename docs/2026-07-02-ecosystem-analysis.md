# DSpark-on-MLX ecosystem analysis: dspark-mlx (this repo) vs mlx-vlm PR #1465 and friends

Date: 2026-07-02. Written against: local repo at U6-complete (U1-U6 committed, U7 benchmarks started), mlx-vlm PR #1465 (open, un-merged), popfido/dspark-mlx v0.1.0 (PyPI, 2026-06-29), ARahim3/mlx-dspark (PyPI).

> **Naming note (post-analysis):** this repo was subsequently renamed to **dspark-metal** (§4.5 / E3 executed). Every "dspark-mlx (this repo)" reference below predates the rename; unqualified `dspark-mlx` in ecosystem context means popfido's PyPI package.

---

## 1. The landscape has three competitors, not one

The mlx-vlm PR turned out to be the tip of an iceberg. There are three public DSpark-on-Apple-Silicon efforts, all appearing within 72 hours of the DeepSpec release:

| project | scope | verify semantics | validation depth | benchmarks | status |
|---|---|---|---|---|---|
| **mlx-vlm PR #1465** (popfido) | Gemma 4 drafter inside mlx-vlm; reuses its propose→verify→walk→rollback machinery; continuous-batching path | greedy exact-match (inherits mlx-vlm's spec path); confidence gating single-sequence only | 14 unit tests, toy-target losslessness, real-checkpoint key parity (74 keys) | none in-PR; cites popfido's own repo numbers | open; maintainer (Blaizzy): "quite a bit here that needs to be reverted and redesigned" |
| **popfido/dspark-mlx** (PyPI `dspark-mlx` 0.1.0, Apache-2.0) | target-agnostic package: Qwen3, Gemma 4, DeepSeek-V4 (theoretical) backbones; hosts for mlx-lm and mlx-vlm; draft quantization (`--quant-draft`); rich BENCHMARK.md | `greedy_accept` wired in the eager loop; Leviathan/Chen `speculative_sample_accept` exists in verify.py but the generate loop is greedy-only today | parity on tiny random weights + lossless-vs-toy-bases; **no validation against the DeepSpec PyTorch reference with real checkpoints** | extensive, short-generation GSM8K-style: 4B 1.26x, 14B 2.07x, Gemma4 1.71x bf16; q8 draft lifts to 1.67x / 2.36x / 1.87x | active; author says Qwen3 "fully tested", DeepSeek-V4 untestable locally |
| **ARahim3/mlx-dspark** (PyPI `mlx-dspark`, MIT) | DSpark + DFlash under one verify loop; presets for Gemma4-12B-8bit / Qwen3-4B-8bit; 4-bit draft by default; temp>0 rejection sampling wired | greedy + temp>0 speculative sampling in the loop | self-consistency only | DSpark ~1.6x / ~1.4x; DFlash up to ~2.1x on code/math (8-bit targets) | active, 3 stars, demo GIF, polished README |

**Naming collision (act on this):** `dspark-mlx` is taken on PyPI (popfido, uploaded 2026-06-29 11:21 UTC — two days before U1 was committed) and `github.com/popfido/dspark-mlx` exists. `mlx-dspark` is also taken (ARahim3). This repo cannot ship under its current name. The PR body even calls itself a "companion to the `dspark-mlx` package," so in public discourse that name now means popfido's project.

## 2. Overlap: what this repo built that already exists publicly

Being precise about true duplication — all verified against their actual source, not READMEs:

- **Qwen3 DSpark drafter in MLX** (backbone + Markov head + confidence head). popfido has all three architectures behind a registry; his Qwen3 path is claimed "fully tested by myself" (his tests: tiny-weight parity + toy-base losslessness + real-checkpoint load-and-run). ARahim has Qwen3-4B as a preset.
- **Checkpoint conversion / loading** of `dspark_qwen3_*_block7`. Both competitors load HF checkpoints directly (popfido via key_map per arch).
- **Confidence-threshold pruning of the draft block** (`sigmoid(conf) < threshold` prefix cut). All three have it; popfido defaults it OFF with a measured justification (see §4).
- **Greedy lossless decode loop with KV rollback, one target forward per round.** popfido's "eager loop" finding #1 (one base forward/cycle instead of two, anchor-hidden/RoPE-shift fix) is the same design this repo's runtime already has (verify forward yields both logits and next-round taps).
- **GSM8K-style short-generation benchmarks.** popfido's BENCHMARK.md is genuinely strong: base-precision × draft-precision matrix, cross-domain acceptance, DFlash and first-party Gemma MTP-assistant head-to-heads, honest "speedup is hardware-bound, τ is the comparable metric" framing.

So: as *a package that makes Qwen3 faster on a Mac with DSpark*, this repo is third to market, and the second-mover has a wider architecture matrix plus a draft-quantization feature this repo lacks.

## 3. Differentiation: what this repo has that nobody else has

These are verified absent from both competitor codebases:

1. **Reference-grade correctness harness with real checkpoints.** U5's golden-trace gates — fp32 token-exact over 6,614 tokens × 20 prompts vs the actual DeepSpec PyTorch code, τ parity 0.82%, per-position acceptance-rate curves, threshold-sweep direction/magnitude parity — is a tier of evidence *neither* competitor has. popfido validates against tiny random weights and toy bases (self-consistency); ARahim against itself. Nobody else can currently prove their acceptance behavior matches DeepSeek's. Notably, the three public projects' numbers already disagree (ARahim: Gemma4 DSpark ~1.6x; popfido: 2.06x on the same target; τ claims scattered), and mlx-vlm's maintainer is redesigning the only in-tree PR — the ecosystem visibly lacks a trust anchor.
2. **Temperature>0 losslessness, wired and tested.** This repo's rejection sampling (min(1, p/q), clamped residual, bonus fallback) is in the main loop with analytic distribution tests (toy 5-token vocab) and τ-parity evidence at temp 1.0. popfido wrote `speculative_sample_accept` but his eager loop calls `greedy_accept` only; his benchmarks are all greedy. ARahim wires temp>0 but has no reference comparison.
3. **Sequential Temperature Scaling (U6).** Implemented from paper §3.2.1 — absent from the DeepSpec OSS release itself and from both competitors. This is the only faithful public implementation of the paper's calibration procedure, with before/after ECE/AUROC on real collections.
4. **A planned long-context speedup curve (32k + YaRN 50k).** Nobody — including the paper — has published τ or tokens/sec vs generation length. The draft was trained at max_length 4096; whether τ collapses past 4-8k is an open empirical question with real consequences for the actual local-Mac workload (long agentic generations). Competitor benchmarks are all sub-1k-token generations.
5. **Benchmark hygiene.** Thermal cooldowns, per-window curves, deliberate mis-set-threshold no-speedup detection, memory-bandwidth-ceiling sanity checks. The 4B sanity numbers already beat popfido's comparable row (1.38x vs his 1.26x on Qwen3-4B bf16/bf16 — different prompts/hardware, so treat as indicative only).

## 4. Gaps in this repo's plan, exposed by their work

1. **Draft quantization is missing from the plan — and it is probably the difference between passing and failing the ≥2x gate.** popfido's central finding: quantizing the *whole draft* to 8-bit (embedding + Markov rank→vocab projection included) is acceptance-lossless (τ 6.12→6.11), halves draft size, and is the single biggest speed lever — Qwen3-14B 2.07x→2.36x, 4B 1.26x→1.67x. His profiling shows the bf16 *draft*, not the verify, is the bottleneck; a custom verify GEMM kernel would not help (verify is already memory-bound-efficient at M=8). The plan's R6 quantizes the *target* but never the draft.

   Back-of-envelope on the 8B bf16 gate: per round, time ≈ 1.15×T_target (verify forward over 8 positions, memory-bound) + T_draft, yielding τ per round. From the 4B numbers (1.38x at τ 4.03), the implied draft-side overhead is large; doubling the target cost (8B) while draft stays constant projects to roughly **~1.9-2.0x — right at the gate, no margin**. A q8 draft roughly halves the draft term and projects **~2.3-2.5x**. Conclusion: implement `--quant-draft` before running the 8B gate, and report bf16/q8 side by side.
2. **Thinking mode halves acceptance.** popfido finding #6: Qwen3 `<think>` traces take GSM8K τ from 6.27 to 3.85. The U7 protocol should pin thinking off (or report both) or the curve will mix two regimes.
3. **Confidence gating is inert-to-harmful on Metal single-stream** — this repo's own threshold sweep found it (0.0 wins; 0.5 loses τ for no verify savings), and popfido's finding #2 independently corroborates with the mechanism (memory-bound verify ⇒ shorter drafts save nothing). Consequence: STS's *practical* value on-device is calibration quality and batched/compute-bound settings, not single-stream speed. Frame it that way in the README; don't oversell.
4. **Draft KV growth at long context.** popfido finding #3: draft KV O(ctx)→O(1) is marginal at short context but matters at long range. The 32k curve will stress exactly this; budget a profiling pass on the draft context path before blaming τ decay for any slowdown.
5. **The name.** Rename before any public artifact. Available-flavored candidates: `deepspec-mlx`, `dspark-metal`, `specdec-mlx`, or pivot the name to the differentiator (e.g., `spec-harness` / `dspark-verified`).

## 5. How this can meaningfully add value to the open-source MLX community

The community does not need a third package that makes Qwen3-4B ~1.3x faster. It needs the things all three projects are missing:

1. **A trust anchor: the correctness harness as a public, reusable artifact.** Three implementations, zero reference validation, visibly disagreeing numbers, and a maintainer redesigning the only in-tree PR. Publishing the golden-trace harness + validation reports — including runs *against popfido's and ARahim's loops*, not just this repo's — would make this project the certification authority for speculative decoding on MLX. That role compounds: DFlash, EAGLE3, MTP, and every future drafter needs the same evidence. Nobody else is positioned to do this because nobody else built the PyTorch-reference seam.
2. **The missing home: upstream Qwen3 DSpark into mlx-lm.** The PR thread itself establishes the gap: mlx-vlm deliberately defers dense text models to mlx-lm ("Port a dense Qwen3 target into mlx-vlm... duplicates what mlx-lm already owns"), and mlx-lm has no DSpark — its MTP PR (#990) has been stalled since April. A clean, reference-validated, temp>0-lossless DSpark contribution to mlx-lm (or an mlx-lm-blessed companion package) fills the hole every party has acknowledged and would ship to a much larger user base than any standalone repo.
3. **New knowledge, not just new code: the long-context curve.** τ/speedup vs generation length to 32k (+ YaRN 50k) is data no one has, directly relevant to the dominant local use case (long agentic runs), and publishable as a finding regardless of whether the news is good ("τ holds to 32k" or "τ collapses past 8k because the draft saw max 4096 — here's the curve"). Pair it with the draft-KV profiling and it becomes the definitive "should you use spec decode for long generations on a Mac" document.
4. **STS as the calibration reference.** The only faithful implementation of paper §3.2.1, with honest framing: on Metal single-stream it buys calibration quality (and makes thresholds meaningful at high temperature / hard domains), and it is the prerequisite for the paper's hardware-aware batch scheduler if/when MLX serving gets there. Contributing calibrated-temperature sidecars for the released checkpoints (a tiny JSON per model) is a community good nobody else will produce.
5. **Complementarity over competition.** popfido's PR comment thread shows a collaborative ecosystem forming. Two of this repo's crown jewels (harness validation, STS) are directly PR-able *into* popfido's package and mlx-vlm's redesigned implementation. Certifying competitors instead of racing them converts a crowded field into an ecosystem role.

## 6. Required extensions, and feasibility with Claude Code (Fable 5)

Ordered by value-per-effort:

| # | extension | why | size | Fable 5 feasibility |
|---|---|---|---|---|
| E1 | **`--quant-draft {8,4}`**: quantize whole draft (embed + Markov projection included) in convert/load; bench rows | likely decisive for the ≥2x 8B gate; popfido proved acceptance-lossless at q8 | small (1-2 sessions) | **High.** Mechanical MLX `nn.quantize` work + converter flag + τ-parity re-run in the existing harness. The harness makes "acceptance-lossless" verifiable rather than asserted. |
| E2 | **Finish U7 with the expanded matrix** (8B bf16 gate, q8-draft column, thinking pinned off, 4-bit target, 14B, 32k curves) | the repo's headline claim | medium; mostly wall-clock (hours of runs) | **High.** Bench CLI exists; Fable orchestrates runs/cooldowns and writes the report. Risk is physics, not capability: if 8B bf16 misses 2x, the honest-gap analysis path in the plan already covers it. |
| E3 | **Rename + release (U8)** | PyPI/GitHub collision is total | small | **High** for execution (packaging, CI, README). The *name choice* is a human call. |
| E4 | **Validation reports for popfido's and ARahim's loops** run through the U5 harness; publish as `docs/validation/` and file issues/PRs with findings | converts the harness into the ecosystem trust anchor (§5.1) | medium | **High.** Their loops are pip-installable; the harness already speaks golden-trace JSONL. Main work is adapters from their event streams to the trace schema. Diplomacy of the write-up: human review recommended. |
| E5 | **mlx-lm host adapter, then upstream PR** (Qwen3 DSpark for mlx-lm proper) | biggest distribution; acknowledged gap (§5.2) | medium-large | **Medium-high.** Code and tests are squarely in Fable's range (popfido's `hosts/mlx_lm.py` proves the seam exists). The gating factor is maintainer bandwidth (MTP PR stalled since April) — expect a long review cycle; a standalone companion package de-risks it. |
| E6 | **Gemma4-12B backbone** (checkpoint exists) | closes the matrix vs popfido; second e2e-verifiable pair | medium | **Medium-high.** Known pitfalls are documented by popfido (√hidden embed scaling — 1%→21% acceptance bug, K=V sharing, sandwich norms, softcap, partial RoPE); the parity-harness pattern transfers. 24GB target fits the 128GB Studio easily. |
| E7 | **Draft-KV long-context profiling + O(1) context handling** if the 32k curve exposes it | protects the long-context story | small-medium | **High** (profiling + targeted cache change, verified by the existing runtime tests). |
| E8 | **Batched serving + hardware-aware scheduler (paper Algorithm 1)** | the paper's headline production feature; where STS actually pays for speed | large | **Medium-low.** Needs serving infrastructure MLX-side that doesn't exist in mlx-lm's spec path (continuous batching, SPS profiling). Fable can build it, but it's a multi-week project with design decisions that deserve human checkpoints — and its audience (Mac batch serving) is niche today. Defer. |
| E9 | Tree drafting; custom Metal kernels | — | large | **Skip.** popfido's profiling shows verify is memory-bound at M=8 and MLX's `quantized_matmul` inherits M5/NAX gains for free; kernels are DFlash's problem, not DSpark's. Tree drafting is research-grade with no checkpoint support. |

**Overall feasibility verdict:** U1-U6 — the correctness harness, rejection sampling, STS, converter — were built autonomously in roughly a day and pass reference-grade gates, which is direct evidence that E1-E4, E6, E7 are comfortably within Claude Code Fable 5's capability envelope, working in this codebase with the harness as its safety net. The two things Fable cannot supply: the renaming/positioning decision (yours), and other maintainers' review bandwidth (E5's real bottleneck). The one open technical risk no amount of capability removes: whether 8B bf16 physically clears 2x on M4 Max — E1 (q8 draft) is the insurance policy, and the honest-curve fallback is already in the plan.

## 7. Recommended sequence

1. E1 (quant-draft) → then run E2's 8B gate with bf16 + q8 columns.
2. E3 rename decision + release v0.1.0 under the new name (correctness story front and center; 4B/8B/14B table; "only reference-validated implementation" as the headline).
3. E4 validation reports (the ecosystem-role move) + share results in the mlx-vlm PR thread and popfido's repo.
4. E6 Gemma4, E5 mlx-lm upstream, in either order.
5. E7 as the 32k curve demands; E8 only if batched Mac serving becomes real.
