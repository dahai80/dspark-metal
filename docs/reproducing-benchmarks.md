# Reproducing the benchmarks

Every published number regenerates from raw run records; nothing in the
reports is hand-computed. This page is a map — the normative documents are
the protocol and the harness README.

## Speed numbers (`benchmarks/results-qwen3.md`)

- **Protocol (read first):**
  [benchmarks/protocol.md](../benchmarks/protocol.md) — hardware, measurement
  rules (windowed cumulative tok/s, warmup, cooldowns, interference QA),
  fixed prompt set, seeds, threshold selection, the model ladder, and the
  exact `dspark-metal-bench run` argv for every published run ("Run
  inventory" + "E1 addendum" sections).
- **Runner:** `dspark-metal-bench run` (one JSONL record per measured
  generation; the record embeds its full config). Baselines are stock
  mlx-lm `stream_generate` under the same windowed clock.
- **Tables:** `dspark-metal-bench report --runs benchmarks/raw/<file>.jsonl`
  re-renders every table in the results file. The raw JSONL records are
  gitignored (they are large); regenerate them with the run inventory argv.

Practical notes baked into the protocol:

- Run legs sequentially with cooldowns; check per-window curves for
  interference (macOS `photoanalysisd`/`mediaanalysisd` corrupted two legs
  during the published campaign and were caught this way).
- Long ignore-EOS runs need the default `--cache-limit-gb 8` to avoid Metal
  OOM (see [numerics.md](numerics.md)).
- Judge long-curve numbers with the degeneration caveat: past ~8k tokens,
  ignore-EOS continuations loop, and loops inflate τ. The results file
  reports the full-curve protocol metric and the non-degenerate 0–8k steady
  state side by side; quote both.

## Correctness gates (`benchmarks/correctness-report.md`)

- **How-to:** [harness/README.md](../harness/README.md) — two isolated
  venvs (PyTorch reference in `harness/.venv`, MLX in the repo root), the
  golden-trace flow (`golden_trace.py` → `mlx_trace.py` → `compare.py`), and
  the gate definitions.
- The reference side drives DeepSeek's actual DeepSpec code (a clone of
  [deepseek-ai/DeepSpec](https://github.com/deepseek-ai/DeepSpec) at
  `refs/deepspec`, gitignored — clone it before running); prompts are
  pre-tokenized into `harness/traces/prompts.json` so tokenizer drift is
  impossible.
- `harness/compare.py` recomputes the gates and rewrites
  `benchmarks/correctness-report.md`.

## Calibration reports (`benchmarks/calibration-report*.md`)

- `uv run python scripts/calibrate.py --target <target> --draft <draft-dir>`
  collects acceptance traces (threshold 0, temp 1), fits STS, writes the
  temperatures into the draft config, and emits the report. The published
  collections used 40 held-out prompts (selection seed 1, disjoint from the
  harness prompt set), 50/50 fit/eval split by prompt.

## Hardware disclosure

Published numbers: Mac Studio, Apple M4 Max, 128 GB, macOS 26.3, mlx 0.31.2,
mlx-lm 0.31.3. Speedup ratios are hardware-bound (memory bandwidth and
kernel mix); τ is the transferable metric across machines.
