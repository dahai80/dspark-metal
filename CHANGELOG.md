# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-07-02

First release. DeepSeek's DSpark speculative decoding on Apple Silicon via
MLX, validated token-exactly against the DeepSpec PyTorch reference.

### Added

- **Thinking-mode control** (`--think` on `dspark-metal` and
  `dspark-metal-chat`; `enable_thinking=` in the Python API). Off by default
  on purpose: the released drafts were trained non-thinking and `<think>`
  traces roughly halve acceptance (measured, 8B + q8 draft, same prompt:
  τ 6.41 → 3.93, 83.8 → 50.8 tok/s).
- `dspark-metal-chat` supports `--draft-quant-bits` /
  `--draft-quant-group-size` (the recommended q8 draft was previously
  single-shot-CLI only).
- **PROOF.md**: every headline claim mapped to committed evidence and a
  reproduction command; explicit "what is NOT claimed" section.
- README: "Which config for your Mac" memory-fit table, thinking-mode
  section with measured numbers, side-by-side demo GIF.
- **DSpark draft model in MLX** (`dspark_metal.draft`): 5-layer
  context-injected block drafter (block size 7) with Markov head and
  confidence head; fp32 module parity against the DeepSpec reference.
- **Lossless decode loop** (`dspark_metal.runtime`): propose→verify→commit
  with distribution-preserving rejection sampling at temperature > 0
  (`min(1, p/q)` accept, clamped residual resample, bonus-token fallback),
  greedy exactness at temperature 0, KV-cache trim/rewind, `full` and
  `lazy-logits` (chunked early-exit) verify modes, static
  confidence-threshold pruning, per-round trace hook.
- **Checkpoint converter** (`dspark-metal-convert`): converts
  `deepseek-ai/dspark_qwen3_*_block7` HF checkpoints to MLX-ready
  directories, auditing draft embed/lm_head byte-identity against the target
  (`audit.json`) with optional `--reuse-target-embeddings` dedup.
- **Load-time draft quantization** (`--draft-quant-bits {4,8}`, group size
  configurable): whole-draft q8 incl. quantized embedding/lm_head; measured
  acceptance-lossless (greedy streams byte-identical, τ within 1.5%);
  `--draft-reuse-target-embeddings` runtime rebind (q8 backbone + shared bf16
  embeddings, audit-gated).
- **Sequential Temperature Scaling** (`dspark_metal.sts`,
  `scripts/calibrate.py`): the paper's §3.2.1 per-position confidence
  calibration (absent from the DeepSpec OSS release), with reference-matching
  ECE/AUROC/Brier metrics; fitted temperatures ship in
  `dspark_config.sts_temperatures` and apply automatically. Held-out pooled
  ECE 0.079→0.022 (4B), 0.108→0.023 (8B).
- **CLIs**: `dspark-metal` (single-shot generation, streaming, JSON output,
  warmup, run-history CSV), `dspark-metal-chat` (multi-turn chat),
  `dspark-metal-bench` (benchmark suite: windowed curves, warmup/cooldown,
  ignore-EOS long runs, YaRN rope-scaling override, markdown report
  renderer).
- **Python API** (`dspark_metal.DSparkGenerator`): `generate`/`stream` (+
  `_from_tokens` variants) with metrics (tok/s, τ, acceptance lengths, peak
  memory, optional phase profile).
- **Correctness harness** (`harness/`): two-venv golden-trace comparison
  against the actual DeepSpec PyTorch code — greedy token-exact gate (fp32:
  0 divergences / 6,614 tokens × 20 prompts), τ parity at temp 1.0 (0.82%
  rel diff), threshold-sweep direction/magnitude parity.
- **Benchmarks** (`benchmarks/`): degeneration-aware 32k protocol; full
  Qwen3 ladder (4B/8B/14B bf16, 8B 4-bit, q8-draft columns, YaRN 50k) with
  raw JSONL run records and honest dual-metric reporting.
- Packaging: `uv`-managed, pip-installable, smoke tests run without model
  downloads, model-gated tests behind the `integration` marker; CI smoke
  workflow; MIT license with NOTICE (DeepSpec, dflash-mlx attribution).

### Known limitations

- Speculative decoding does not pay on 4-bit 8B targets at this draft size
  (0.84x non-degenerate); use bf16 targets.
- Single-stream (batch = 1) only; the paper's hardware-aware batch scheduler
  is future work.
- Qwen3 targets only (Gemma4 planned); 14B ships without fitted STS
  temperatures.

[0.1.0]: https://github.com/stefanopineda/dspark-metal/releases/tag/v0.1.0
