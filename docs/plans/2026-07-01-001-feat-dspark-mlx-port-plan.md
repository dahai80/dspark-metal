---
title: "feat: Port DSpark confidence-scheduled speculative decoding to MLX"
type: feat
date: 2026-07-01
---

# feat: Port DSpark confidence-scheduled speculative decoding to MLX

## Summary

Build `dspark-mlx`: an MLX implementation of DeepSeek's DSpark speculative decoding (semi-autoregressive block drafter + Markov head + calibrated confidence head with confidence-scheduled verification) for Qwen3 targets on Apple Silicon. Skeleton imported from Aryagm/dflash-mlx (MIT); correctness proven against DeepSeek's PyTorch reference via CPU-fp32 golden traces before speed work; acceptance bar is ≥2x tokens/sec over vanilla mlx-lm decoding on Qwen3-8B for long generations, with the curve measured to 32k tokens (Qwen3's validated position range) and a YaRN-extended 50k run reported as exploratory, on an M4 Max / 128GB Mac Studio. Trajectory: production-ready open-source release within a few iterations.

---

## Problem Frame

DSpark (released 2026-06-27 in deepseek-ai/DeepSpec, MIT) is DeepSeek's newest lossless speculative decoding technique: a 5-layer parallel block drafter conditioned on target hidden states, a low-rank Markov head that restores sequential coherence inside the drafted block, and a confidence head that predicts per-position acceptance so the verifier only checks tokens likely to be accepted. Reference code is PyTorch/CUDA-oriented (harness-level, not kernel-level); no Apple Silicon implementation exists, and demand is visible (open issue on antirez/ds4 requesting DSpark support). mlx-lm upstream is not absorbing advanced speculative decoding (MTP PR #990 stalled since April), so a standalone repo is the right vehicle.

Speculative decoding bugs are silent — output stays plausible while speedup quietly disappears — so the port is correctness-first: a harness comparing acceptance behavior against the reference precedes any performance tuning.

---

## Requirements

**Correctness**
- R1. The verify step implements distribution-preserving speculative sampling per the reference: accept token k with probability `min(1, p_target/p_draft)`, residual-sample the bonus token on rejection, target-sample when all accepted. Losslessness holds at temperature > 0 (the dflash-mlx skeleton's greedy exact-match acceptance is replaced, not reused).
- R2. Draft backbone, Markov head, and confidence head outputs match the PyTorch reference (same weights, fp32, CPU) within tolerance (target: max abs diff < 1e-4 fp32, relative tolerance documented per module).
- R3. Greedy (temp=0) generation matches CPU-fp32 golden traces token-for-token over ≥512 generated tokens on Qwen3-4B for a fixed prompt set; any divergence is root-caused (tie-flips from bf16 dispatch divergence are documented and excluded only with evidence).
- R4. Mean accepted length τ on the reference eval prompts is within 5% of the PyTorch reference run at matched settings (block 7, temp 1.0, same threshold).

**Performance**
- R5. ≥2x decode tokens/sec vs vanilla mlx-lm `generate` on Qwen3-8B bf16, same prompts, measured as a curve over generation length out to 32k tokens — Qwen3's validated position range (`max_position_embeddings` 40960, 32k native; stock mlx-lm configs don't enable YaRN, and the draft was trained at max_length 4096). τ vs generation length is reported as a measured curve (the paper documents nothing at long range). A YaRN-extended 50k run is reported as exploratory, not the acceptance gate.
- R6. 4-bit-quantized target + bf16 draft variant benchmarked and reported (the realistic local configuration).
- R7. Qwen3-14B bf16 benchmarked on the same protocol; 4B used for development iteration.

**Features**
- R8. Confidence head inference + static-threshold pruning matching the OSS reference (`--confidence-threshold` semantics: verify prefix up to first position with sigmoid(conf) < threshold).
- R9. Sequential Temperature Scaling implemented from the paper (absent from the OSS repo): offline per-position temperature fitting on a held-out set, minimizing cumulative-product ECE left-to-right; reliability metrics (ECE, AUROC) reported before/after.
- R10. Checkpoint converter ingests the released HF checkpoints (`deepseek-ai/dspark_qwen3_{4b,8b,14b}_block7`) into MLX weights, verifying the frozen embed/lm_head copies against the target model (reuse target weights when identical to save ~1.5GB).
- R11. Python API (`generate`/`stream`) and CLI (`dspark-mlx`, `dspark-mlx-bench`) preserved from the skeleton's shape.

**Open-source release**
- R12. MIT license with NOTICE attributing Aryagm/dflash-mlx and deepseek-ai/DeepSpec; no Apache-2.0 code copied from bstnxbt/dflash-mlx in v1.
- R13. `uv`-managed package, pip-installable; smoke tests run without model downloads; model-gated integration tests behind a marker.
- R14. README with install, usage, measured benchmarks, and honest numerics notes (what "lossless" means across platforms).

---

## Key Technical Decisions

- **Import Aryagm/dflash-mlx as skeleton, renamed `dspark_mlx`, squashed with NOTICE attribution** — it already solves hidden-state extraction, per-layer KV rewind (`KVCache.trim`), adapter pattern, streaming/CLI/bench plumbing, and is MIT + Qwen3-native. bstnxbt/dflash-mlx (independent project, Apache-2.0) is a read-only reference for future Metal kernels, not a code source in v1.
- **Rejection sampling is new code** — the skeleton accepts by greedy exact-match only, which is not lossless at temp>0 and cannot reproduce reference τ. The verify step follows `deepspec/eval/base_evaluator.py:verify_draft_tokens` semantics.
- **Golden traces from PyTorch CPU fp32, not MPS, not CUDA rental** — deterministic, full op coverage, numerics-neutral; DeepSpec's decode path is plain sdpa + DynamicCache and needs only a distributed-init shim. Pin `torch==2.9.1`, `transformers==5.10.2` in a separate harness venv. GPU rental only if CPU traces prove insufficient.
- **Parity metric is tiered, not bit-exact cross-platform** — MLX bf16 on Metal diverges from batched-vs-incremental and from CUDA (mlx-lm #259; bstnxbt "dispatch divergence" notes). Tier 1: fp32 module-level tensor parity. Tier 2: greedy token-exact vs CPU traces. Tier 3: τ/acceptance-rate parity at temp 1.0. R5 speed claims only after Tiers pass.
- **v1 is composed MLX ops; no custom Metal kernels; no mx.compile dependence** — accepted-length dynamism makes shapeless compile risky (mlx-lm #250); the fixed-shape draft block pass is the one optional compile candidate. Copy the skeleton's lazy-eval discipline (eval sampled tokens, keep hidden states lazy so rejected suffixes are never materialized).
- **STS from the paper; static threshold pruning in v1** — matches what the OSS reference actually runs (so the harness can compare like-for-like); the paper's hardware-aware batch scheduler (Algorithm 1) targets batched serving and is deferred.
- **Draft cache semantics follow the reference** — draft KV cropped to committed length each round; target-context features re-projected from verify-pass hidden states of accepted+1 positions; target cache cropped to committed length after each verify.
- **Development ladder: Qwen3-4B → 8B → 14B; short generations before 50k runs** — every harness/benchmark stage runs at the smallest scale that can falsify the claim first.

---

## High-Level Technical Design

Component topology (target model is stock mlx-lm; everything DSpark-specific lives in the draft side and the runtime loop):

```mermaid
flowchart TB
  subgraph target["Target (stock mlx-lm Qwen3)"]
    TE[embed_tokens] --> TL["decoder layers<br/>hidden states tapped at 5 target_layer_ids"]
    TL --> TH[lm_head]
  end
  subgraph draft["DSpark draft (new)"]
    FC["fc: Linear(5d→d) + RMSNorm<br/>context projection"] --> DB["5-layer Qwen3-style backbone<br/>ctx KV prepended per layer,<br/>bidirectional within block"]
    DB --> MH["Markov head: logits += W2·W1[x_prev]<br/>(r=256, serial over block)"]
    DB --> CH["confidence head:<br/>sigmoid(Linear([h_k ; W1[x_prev]]))"]
  end
  TL -- "concat hidden states<br/>(accepted+1 positions)" --> FC
  MH -- "block of γ=7 draft tokens" --> V["verify: one target forward<br/>rejection sampling, bonus token"]
  CH -- "STS-calibrated confidences<br/>static threshold → verify length ℓ" --> V
  V -- "commit n+1 tokens; KVCache.trim rollback" --> TL
```

Decode round (chain drafting, batch=1): draft one parallel pass over `[anchor, MASK×6]` with projected target context → serial Markov sampling (7 tiny matmuls) → confidence scores → prune to ℓ → one target forward over ℓ+1 tokens → rejection-sample acceptance → commit, trim both caches, slice hidden states for next round. Directional guidance; the reference pseudocode in `refs/` is authoritative for details.

## Output Structure

```
dspark-mlx/
├── dspark_mlx/            # package (renamed from dflash_mlx)
│   ├── adapters.py        # target adapters (Qwen3 kept; hidden-state taps)
│   ├── draft.py           # DSpark draft: backbone + ctx injection (replaces DFlash drafter)
│   ├── heads.py           # Markov head + confidence head
│   ├── sampling.py        # rejection sampling / residual sampling (new)
│   ├── runtime.py         # draft/verify loop, threshold pruning, rollback
│   ├── sts.py             # Sequential Temperature Scaling fit + apply
│   ├── convert.py         # HF DSpark checkpoint → MLX converter
│   ├── api.py, cli.py, benchmark_cli.py
├── harness/               # correctness harness (separate torch venv)
│   ├── golden_trace.py    # runs DeepSpec reference on CPU fp32, dumps traces
│   ├── compare.py         # tiered parity checks (tensor / greedy / τ)
├── scripts/calibrate.py   # STS calibration runner
├── tests/                 # smoke (no models) + model-gated integration
├── benchmarks/            # protocols + result markdown
├── docs/plans/
└── refs/                  # gitignored reference clones (deepspec, dflash-mlx, bstnxbt, paper text)
```

---

## Implementation Units

### U1. Scaffold: import skeleton, rename, packaging

- **Goal:** Working `dspark_mlx` package from the dflash-mlx skeleton with licensing and tooling in place.
- **Requirements:** R11, R12 (initial setup), R13 (initial setup)
- **Dependencies:** none
- **Files:** `pyproject.toml`, `dspark_mlx/` (renamed import of `refs/dflash-mlx/dflash_mlx/`), `LICENSE`, `NOTICE`, `.gitignore`, `tests/test_smoke.py`
- **Approach:** Copy skeleton source, rename package and CLI entry points, strip Qwen3.5/GDN-specific machinery to keep v1 surface Qwen3-only — this is surgery, not deletion: `custom_qwen35_model.py` and the linear-cache tape go, but `adapters.py` imports `qwen3_5` and `mlx_lm.models.gated_delta` at module top and builds a Metal kernel at import time (`GATED_DELTA_STATE_KERNEL`), all of which must be excised; prune the six pyproject entry points referencing dropped modules (keep generate/bench/chat); keep the adapter contract, streaming, CLI, bench scaffolding. `uv` for env; pin `mlx>=0.31`, `mlx-lm>=0.31.3`. NOTICE credits dflash-mlx (MIT) and DeepSpec (MIT).
- **Patterns to follow:** skeleton's own pyproject/entry-point layout; `ADDING_MODELS.md` adapter contract.
- **Test scenarios:** package imports without models; CLI `--help` runs for all entry points; smoke test passes in a fresh `uv sync` env.
- **Verification:** `uv run pytest tests/test_smoke.py` green in a clean checkout.

### U2. Checkpoint converter and weight audit

- **Goal:** Released DSpark HF checkpoints load as MLX weights with verified mapping.
- **Requirements:** R10
- **Dependencies:** U1
- **Files:** `dspark_mlx/convert.py`, `tests/test_convert.py`
- **Approach:** Download `dspark_qwen3_4b_block7` (2.8GB — smallest first). Map safetensors names → MLX module tree (backbone layers, `fc`, Markov `W1`/`W2`, confidence linear, embed/lm_head copies). Read and propagate the full source config field set — `block_size`, `target_layer_ids` (differs per model; never hardcode), `markov_rank`, `markov_head_type`, `mask_token_id`, `enable_confidence_head`, `confidence_head_with_markov` (changes confidence input dim to `hidden+rank`), `num_anchors`, `num_target_layers`, and nested `rope_parameters.rope_theta` (transformers 5.x nests rope config; top-level reads get nothing). Hard-fail with a clear message on `markov_head_type != "vanilla"` (gated/rnn have different weight sets). Checksum embed/lm_head against the target checkpoint: reuse target weights only when identical **and** the runtime target dtype matches the draft's bf16 expectation — when the target is 4-bit quantized (R6 config), always materialize bf16 copies for the draft (reusing quantized embed/lm_head silently changes draft logits vs reference).
- **Test scenarios:** converted parameter count/shapes match source config exactly; embed/lm_head identity check produces documented result; converter hard-fails on a config stub with `markov_head_type: "rnn"`; quantized-target path materializes bf16 draft copies; converter round-trip loads in MLX and runs one forward without NaN; 8B/14B conversions gated behind integration marker (verify 14B `target_layer_ids` [1,10,19,28,37] propagates).
- **Verification:** converted 4B draft runs a forward pass; audit report (identical vs fine-tuned embed/lm_head) recorded in the converter output.

### U3. DSpark draft model in MLX

- **Goal:** Draft backbone + Markov head + confidence head in MLX with module-level parity against the PyTorch reference.
- **Requirements:** R2
- **Dependencies:** U1, U2
- **Files:** `dspark_mlx/draft.py`, `dspark_mlx/heads.py`, `tests/test_draft_parity.py`, `harness/pyproject.toml` (torch venv setup), `harness/dump_golden_tensors.py` (module-level golden dumper)
- **Execution note:** characterization-first — write the parity test harness against the PyTorch modules before/alongside the MLX implementation. The harness venv is created here (U3), not in U5; U5 adds the end-to-end trace tooling on top.
- **Approach:** Backbone = 5 Qwen3-style decoder layers (GQA + q/k-norm, SiLU MLP, RMSNorm) with target-context KV injection: `k = [k_ctx; k_block]` per layer from `RMSNorm(fc(concat(target_hidden)))`, bidirectional attention within the block, positions offset by committed length. Markov head: serial loop adding `W2(W1[x_prev])` bias per position. Confidence head: `sigmoid(Linear([h_k; W1[x_prev]]))`. Three replication-critical conventions pinned here: (1) hidden-state tap is `hidden_states[layer_id + 1]` = the *output* of decoder layer `layer_id`, with `-1` meaning embeddings (`extract_context_feature`); (2) the reference RoPE slices cos/sin to the last `q_len` positions for q but applies full length to k; (3) `k_norm` is applied *after* concatenating ctx and block keys. Reference: `refs/deepspec/deepspec/modeling/dspark/qwen3/modeling.py`, `refs/deepspec/deepspec/modeling/dspark/markov_head.py`, `refs/deepspec/deepspec/modeling/dspark/common.py`.
- **Test scenarios (fp32, fixed seed, same weights both sides):** backbone hidden states for a fixed `[anchor, MASK×6]` block + synthetic context within tolerance; Markov bias output equals reference for sampled token sequences; confidence logits within tolerance; ctx-KV prepending verified against reference attention output for a 2-layer truncated config (fast); mask_token embedding path exercised.
- **Verification:** `tests/test_draft_parity.py` green vs golden tensors dumped from the reference (harness venv), tolerances recorded.

### U4. Decode loop: lossless verify, pruning, rollback

- **Goal:** Full DSpark generation loop in MLX: draft → confidence-pruned verify → rejection sampling → KV rollback.
- **Requirements:** R1, R8
- **Dependencies:** U3
- **Files:** `dspark_mlx/runtime.py`, `dspark_mlx/sampling.py`, `tests/test_runtime.py`
- **Approach:** Rework the skeleton's `dflash_generate_stream`: replace greedy-match with rejection sampling (`min(1, p_t/p_d)` acceptance, clamped-residual bonus sampling with fallback to `p_t` when residual mass ≤ 1e-8); add static-threshold pruning of the drafted block before verify; target cache rollback via per-layer `KVCache.trim`; draft cache cropped to committed length each round; next-round context from verify-pass hidden states sliced to accepted+1. Keep the skeleton's lazy-eval discipline and greedy mode (as a fast path and a harness aid). Draft probabilities for the acceptance ratio must be the sampled distribution (post-Markov-bias, post-temperature), matching reference.
- **Test scenarios:** with threshold=0 and a stub draft that copies target logits, all tokens accept and output equals vanilla decode (greedy + temp 1.0, fixed seed); with an adversarial stub draft, acceptance probability math matches hand-computed values; rejection at position k trims exactly `ℓ−k` cache entries (offset checks per layer); threshold prunes at first sub-threshold position; **empty proposal (ℓ=0)**: first drafted position below threshold degenerates to a single-token vanilla decode step — one target forward, one committed token, correct cache offsets, defined draft-probs shape contract (reference emits `draft_token_count=0`); stop-token inside an accepted block truncates correctly; 512-token 4B generation produces no NaN and streams correct counts; bonus-token residual sampling distribution validated on a toy 5-token vocab against analytic values.
- **Verification:** `tests/test_runtime.py` green; a 4B end-to-end generation runs with plausible τ (>2 at threshold 0).

### U5. Correctness harness: golden traces and tiered comparison

- **Goal:** Automated evidence that the MLX port reproduces the reference's acceptance behavior.
- **Requirements:** R3, R4
- **Dependencies:** U2, U3, U4
- **Files:** `harness/golden_trace.py`, `harness/compare.py`, `harness/README.md` (venv created in U3: `torch==2.9.1`, `transformers==5.10.2`, `numpy`, `PyYAML`, `typing_extensions` — never `pip install -r` DeepSpec's requirements.txt; its `triton==3.5.1` pin has no macOS wheels; DeepSpec has no pyproject, so `sys.path` insert for `refs/deepspec`)
- **Approach:** Bypass `BaseEvaluator` entirely — `eval.py` spawns `nprocs=cuda.device_count()`=0 and the evaluator class calls `dist.all_reduce`; the workable seam is driving `generate_decoding_sample` directly with reimplemented `_init_context`/`_propose`/`_update` closures (~50 lines, zero dist dependency) and a `post_verify` hook recorder, loading models fp32 ourselves (the reference evaluator hardcodes bf16 — note this when comparing τ against published numbers). Run on Qwen3-4B fp32 over a fixed prompt set (~20 prompts from `refs/deepspec/eval_datasets/`), dumping per-round traces: draft tokens, draft/target probs at drafted positions, acceptance decisions, committed tokens, confidences. Compare: (Tier 2) greedy token-exact ≥512 tokens; (Tier 3) τ mean/distribution at temp 1.0 within 5% — temp>0 compares statistics, not per-token RNG-coupled decisions (RNG streams differ across frameworks by design).
- **Test scenarios:** golden-trace runner produces schema-stable JSONL; Tier 2 exact match on ≥512 tokens × N prompts (divergences reported with position + logit gap of the tie); Tier 3 τ within 5% and acceptance-rate-per-position curves overlaid in the report; threshold sweep (0, 0.3, 0.5) shifts τ in the same direction/magnitude both sides; light-first: 64-token traces validate the pipeline before 512-token runs.
- **Verification:** `harness/compare.py` emits a pass/fail report committed under `benchmarks/`; R3/R4 gates pass on 4B before any 8B work.

### U6. Sequential Temperature Scaling calibration

- **Goal:** STS implemented from the paper with demonstrated calibration improvement.
- **Requirements:** R9
- **Dependencies:** U4, U5
- **Files:** `dspark_mlx/sts.py`, `scripts/calibrate.py`, `tests/test_sts.py`
- **Approach:** Collect (confidence, accepted) pairs per position from generation runs on a held-out prompt set — collection runs at threshold=0 (a nonzero threshold censors acceptance labels past the prune point; the reference gates collection the same way); fit γ temperature scalars left-to-right by 1-D grid search minimizing ECE of the cumulative survival product, earlier positions frozen (paper §3.2.1); store temps in model config; apply at inference before thresholding. Report ECE/AUROC/Brier before/after (reference metrics code: `refs/deepspec/deepspec/eval/dspark/confidence_head.py`).
- **Test scenarios:** on synthetic miscalibrated data with known optimal temperature, fit recovers it within grid resolution; monotone order-preservation holds (calibration never reorders a position's confidence ranking); ECE strictly improves on real 4B collection; config round-trip (save/load temps) exercised.
- **Verification:** calibration report (before/after ECE) generated for 4B; temps ship in converted model config.

### U7. Benchmark suite and acceptance run

- **Goal:** The R5–R7 numbers, honestly measured.
- **Requirements:** R5, R6, R7
- **Dependencies:** U4, U6 (STS temps applied in benchmark runs)
- **Files:** `dspark_mlx/benchmark_cli.py`, `benchmarks/protocol.md`, `benchmarks/results-qwen3.md`
- **Approach:** Extend the skeleton's bench CLI: warmup separated from measurement, `wired_limit` around generation, `mx.eval`/`mx.synchronize` bracketing, peak-memory capture, tokens/sec sampled per 1k-token window to build the curve to 32k (plus one exploratory YaRN-enabled 50k run, reported separately). Baseline = mlx-lm `stream_generate` (no draft) same model/dtype/prompts. Ladder: 4B short runs to tune threshold → 8B bf16 full protocol → 8B 4-bit target + bf16 draft → 14B bf16. Report τ alongside tokens/sec (τ explains speedup).
- **Test scenarios:** bench CLI smoke (tiny run) asserts metrics schema; baseline-vs-dspark ratio computed from the same prompt set and window; thermal note: runs separated by cooldown; a deliberately mis-set threshold (1.0 → verify 1 token) shows near-1x ratio, validating the harness can detect no-speedup.
- **Verification:** `benchmarks/results-qwen3.md` contains the curve tables + ratio ≥2x on 8B bf16 over the first 32k, or an honest analysis of the gap with profiled bottlenecks.

### U8. Open-source release readiness

- **Goal:** Repo a stranger can install, run, and trust.
- **Requirements:** R14; release verification of R12, R13 (set up in U1)
- **Dependencies:** U1–U7
- **Files:** `README.md`, `CHANGELOG.md`, `docs/` (usage, numerics notes, harness how-to), `examples/`, packaging metadata, GitHub Actions smoke workflow (`.github/workflows/ci.yml`)
- **Approach:** README with install (`uv`/pip), quickstart, measured benchmark table, checkpoint links, numerics/losslessness caveats (Metal vs CUDA), attribution section; CI runs smoke tests only (no model downloads); version 0.1.0 tagged when R1–R14 hold.
- **Test scenarios:** fresh-machine install path exercised in CI (uv sync + smoke); README commands copy-paste-run; `Test expectation: none` for prose docs beyond link/command checks.
- **Verification:** clean-clone install + smoke pass in CI; benchmark table in README matches `benchmarks/results-qwen3.md`.

---

## Scope Boundaries

**In scope:** Qwen3-4B/8B/14B targets, chain drafting, batch=1 generation, static-threshold confidence pruning, STS, bf16 + 4-bit-target benchmarks, CLI/API/bench, OSS packaging.

### Deferred to Follow-Up Work
- Hardware-aware batch scheduler (paper Algorithm 1) and batched serving — needs SPS profiling infra; v1 is single-stream.
- Custom Metal kernels (bstnxbt-style verify qmm, fixed-shape draft-pass `mx.compile`) — only if profiling shows the composed-ops loop misses R5.
- Gemma4-12B support (checkpoint exists; adapter work only).
- Tree drafting, OpenAI-compatible server hardening, prefix caching.
- Cumulative-product pruning variant (OSS reference thresholds per-step conditionals; keep parity first).

### Outside this project's identity
- Training or distilling draft models (DeepSpec training stack stays in PyTorch).
- DeepSeek-V4 targets (proprietary serving context).

---

## Risks & Dependencies

- **MLX bf16 dispatch divergence flips greedy ties (R3 risk).** Mitigation: Tier 1 fp32 module parity isolates real bugs from tie-flips; divergences must show a near-tie logit gap to be excluded; Tier 3 τ parity is the cross-platform gate.
- **2x bar misses on composed ops.** τ ≈ 3.7–6.2 reported for Qwen3-8B implies headroom, but draft overhead (5 layers + serial Markov loop + hidden-state concat) on Metal is unproven. Mitigation: lazy-logits verify mode from the skeleton; profile before optimizing; Metal kernels are the deferred escape hatch; 4-bit target benchmark may clear 2x even if bf16 is marginal.
- **Golden-trace runs on CPU are slow.** Qwen3-4B fp32 CPU decode is minutes-per-prompt at trace lengths; keep traces short (64 → 512 tokens) and prompt sets small (~20).
- **Checkpoint embed/lm_head may be fine-tuned copies, not identical** — converter audits rather than assumes; memory saving is conditional.
- **Upstream skeleton dormant since April** — we own the imported code; no dependency on upstream fixes.
- **transformers 5.10.2 API pinning** — harness venv isolated from the MLX env; version drift cannot break the port itself.

---

## Sources & Research

- DSpark paper (PDF, in-repo): `refs/deepspec/DSpark_paper.pdf`; extracted text `refs/dspark_paper.txt`. Repo: https://github.com/deepseek-ai/DeepSpec (MIT), local `refs/deepspec/`.
- Reference algorithm files: `refs/deepspec/deepspec/modeling/dspark/qwen3/modeling.py`, `.../markov_head.py`, `.../common.py`, `refs/deepspec/deepspec/eval/base_evaluator.py`, `.../eval/dspark/draft_ops.py`.
- Skeleton: https://github.com/Aryagm/dflash-mlx (MIT, 379★, dormant since 2026-04-20), local `refs/dflash-mlx/`; loop in `dflash_mlx/runtime.py`, adapters in `adapters.py`.
- Metal-kernel reference (read-only, Apache-2.0): https://github.com/bstnxbt/dflash-mlx, local `refs/dflash-mlx-bstnxbt/`.
- Checkpoints: `deepseek-ai/dspark_qwen3_{4b,8b,14b}_block7` (2.79/4.74/6.83 GB, bf16 safetensors; no HF-side license metadata — GitHub repo MIT governs code; note in README).
- mlx-lm 0.31.3 cache APIs (`KVCache.trim`, `make_prompt_cache`), `speculative_generate_step` (vanilla two-model reference), stalled MTP PR #990; MLX numerics: mlx-lm issues #250, #259.
- Demand signal: https://github.com/antirez/ds4/issues/468.
