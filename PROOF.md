# Every claim, verified

Each headline claim this project makes, the committed evidence behind it, and
the command that regenerates that evidence. If a claim isn't in this table,
treat it as opinion.

Conventions: commands run from the repo root on Apple Silicon with `uv sync`
done. Integration-marked commands need the converted checkpoints under
`models/` (one-time `dspark-metal-convert`, see README) and the target models
in your Hugging Face cache. Harness commands additionally need the isolated
PyTorch venv (`harness/README.md`, step 0).

| # | claim | evidence | reproduce |
|---|---|---|---|
| 1 | Output matches DeepSeek's reference implementation token-for-token: **0 divergences over 6,614 greedy tokens** (20 prompts × 512, fp32) | [benchmarks/correctness-report.md](benchmarks/correctness-report.md) — Tier 2 | `harness/README.md` two-step flow: dump golden traces (torch venv), then `uv run python harness/compare.py --tier 2` |
| 2 | Acceptance behavior matches the reference: **τ 4.67 vs 4.71 (0.82%)** at temp 1.0, per-position acceptance rates within 0.01 | [benchmarks/correctness-report.md](benchmarks/correctness-report.md) — Tier 3 | `uv run python harness/compare.py --tier 3` |
| 3 | Sampling at temperature > 0 is **distribution-preserving** (rejection sampling: min(1, p/q) accept, clamped residual, bonus fallback) | analytic unit tests on a toy vocab + stub-draft equivalence | `uv run pytest tests/test_runtime.py -q` |
| 4 | **q8 draft quantization is acceptance-lossless**: greedy streams byte-identical 10/10 prompts, τ within 1.5% at temp 1 | [benchmarks/results-qwen3.md](benchmarks/results-qwen3.md) §E1 | `uv run pytest -m integration tests/ -q -k quant` |
| 5 | **1.4–1.7x on Qwen3-8B bf16 (q8 draft) on real, non-degenerate text**; 2.20–2.55x on the pre-registered 32k ignore-EOS protocol metric | [benchmarks/results-qwen3.md](benchmarks/results-qwen3.md) + [benchmarks/protocol.md](benchmarks/protocol.md); raw JSONL regenerates every table | `uv run dspark-metal-bench report --runs benchmarks/raw/<file>.jsonl` (or re-run the ladder per protocol.md) |
| 6 | **32k ignore-EOS benchmarks inflate speculative speedups** (degeneration: loops are trivially draftable, τ→8); both metrics reported side by side | per-window τ + distinct-4-gram tracking in [benchmarks/results-qwen3.md](benchmarks/results-qwen3.md) | same as #5 — the per-window tables are in the report output |
| 7 | **Speculative decoding does not pay on 4-bit targets at this draft size**: 0.84x non-degenerate on Qwen3-8B 4-bit | [benchmarks/results-qwen3.md](benchmarks/results-qwen3.md) §4-bit | re-run the 4-bit row per protocol.md |
| 8 | **Thinking mode roughly halves acceptance** (τ 6.41 → 3.93, 84 → 51 tok/s, same prompt, 8B + q8) — hence thinking-off default | README "Thinking mode" table | `uv run dspark-metal --draft-quant-bits 8 --prompt "<math prompt>" --max-new-tokens 512 --json` with and without `--think` |
| 9 | **STS calibration improves confidence quality**: pooled ECE 0.079→0.022 (4B), 0.108→0.023 (8B), AUROC unchanged | [benchmarks/calibration-report.md](benchmarks/calibration-report.md), [-8b](benchmarks/calibration-report-8b.md) | `uv run python scripts/calibrate.py --draft models/dspark_qwen3_4b_block7-mlx --target mlx-community/Qwen3-4B-bf16` |
| 10 | **τ holds far past the draft's 4096-token training length**: gentle decline 1k→8k; YaRN 50k run completes with τ 6.2–6.3 at 45–50k positions | [benchmarks/results-qwen3.md](benchmarks/results-qwen3.md) §YaRN | 50k row per protocol.md (long; ~1h wall-clock) |
| 11 | The benchmark harness **can detect "no speedup"** (deliberately mis-set threshold 1.0 → 0.61x, flagged) | [benchmarks/results-qwen3.md](benchmarks/results-qwen3.md) threshold sweep | sweep row per protocol.md |
| 12 | Unit/smoke suite passes without any model downloads | CI (`.github/workflows/ci.yml`, macos-14) | `uv run pytest tests/ -q -m "not integration"` |

## What is deliberately NOT claimed

- **Not ≥2x on realistic text yet.** The honest non-degenerate number is
  1.4–1.7x on 8B bf16; the profiled path to ~2.6x (fixed per-round overhead,
  ~30 ms of an ~83 ms round) is the roadmap's first item.
- **Not bit-identical across platforms.** Lossless means
  distribution-preserving on the same hardware/precision; MLX bf16 on Metal
  flips near-tie argmaxes vs PyTorch CPU/CUDA. See
  [docs/numerics.md](docs/numerics.md).
- **Not faster on 4-bit targets** (claim #7 is a negative result).
- **No speed benefit from STS at threshold 0** on single-stream Metal — its
  value is calibration quality and future batched scheduling.
