# dspark-metal

DeepSeek's **DSpark** speculative decoding, ported to **Apple Silicon** via
[MLX](https://github.com/ml-explore/mlx) — a 5-layer context-injected block
drafter with a Markov head and a calibrated confidence head, driving a
**lossless** propose→verify→commit loop (distribution-preserving rejection
sampling) against Qwen3 targets.

DSpark comes from DeepSeek's [DeepSpec](https://github.com/deepseek-ai/DeepSpec)
release: instead of a standalone small model, the drafter reads hidden states
tapped from the target's own layers and proposes a whole block (7 tokens) per
round; the target verifies the block in a single forward pass and every
accepted token is guaranteed to follow the target's distribution.

![baseline vs dspark side-by-side demo](docs/assets/demo.gif)

*Qwen3-8B bf16 on an M4 Max, greedy, same prompt: stock mlx-lm (left) vs
dspark with a q8 draft (right) — 2.46x on this math prompt (τ 6.4);
long-form prose runs 1.4–1.7x. Regenerate with
`uv run --with pillow python scripts/make_demo_gif.py`.*

## Why this port

Several MLX ports of DSpark appeared within days of the DeepSpec release. This
one is built around evidence rather than speed claims alone — every headline
claim maps to a committed report and a reproduction command in
[PROOF.md](PROOF.md):

- **Token-exact validation against DeepSeek's reference implementation.** A
  golden-trace harness drives the actual DeepSpec PyTorch code and this MLX
  runtime over the same tokenized prompts: **0 divergences over 6,614 greedy
  tokens** (20 prompts × 512 tokens, fp32), τ parity within 0.82% at
  temperature 1.0, and matching per-position acceptance-rate curves. See
  [benchmarks/correctness-report.md](benchmarks/correctness-report.md).
- **Distribution-preserving sampling at temperature > 0.** Full rejection
  sampling (`min(1, p/q)` accept, clamped residual resample, bonus-token
  fallback) is wired into the main loop and covered by analytic distribution
  tests — not a greedy-only accept rule.
- **Sequential Temperature Scaling (STS)** from the paper (§3.2.1), absent
  from the DeepSpec OSS release itself: per-position confidence-temperature
  calibration with held-out ECE/AUROC reporting, shipped as sidecar values in
  the converted checkpoint config.
- **Honest long-form benchmarks with a degeneration-aware protocol.** 32k
  ignore-EOS curves inevitably enter repetition loops that inflate speculative
  speedups; the protocol makes the regime visible (per-window τ and
  distinct-4-gram tracking) and both the protocol metric and the
  non-degenerate steady state are reported side by side.

## Install

Requires macOS on Apple Silicon and Python ≥ 3.10.

```bash
# with uv
uv add dspark-metal

# or pip
pip install dspark-metal

# from source
git clone https://github.com/stefanopineda/dspark-metal && cd dspark-metal
uv sync
```

### Which config for your Mac

Peak RAM is measured on the benchmark runs (32k-token contexts unless noted);
smaller contexts use less. Speedups are the non-degenerate steady state — see
the benchmark caveat below.

| unified memory | recommended config | peak RAM | expected speedup |
|---|---|---:|---|
| 16 GB | Qwen3-4B bf16 + q8 draft | ~11 GB (est., ≤4k ctx) | ~1.3–1.4x |
| 32 GB | Qwen3-8B bf16 + q8 draft | 19–21 GB (27 GB at 32k) | 1.4–1.7x |
| 48–64 GB+ | Qwen3-14B bf16 + q8 draft | 36–43 GB | ~1.5x |
| any | 4-bit targets | — | **don't** — measured 0.84x, see below |

### Models

Targets are standard MLX checkpoints from Hugging Face (e.g.
[`mlx-community/Qwen3-8B-bf16`](https://huggingface.co/mlx-community/Qwen3-8B-bf16));
drafts are DeepSeek's released DSpark checkpoints
([`deepseek-ai/dspark_qwen3_4b_block7`](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7),
`dspark_qwen3_8b_block7`, `dspark_qwen3_14b_block7`), converted once with the
bundled converter (which also audits the draft's embed/lm_head against the
target's):

```bash
uv run dspark-metal-convert deepseek-ai/dspark_qwen3_8b_block7 \
    --target mlx-community/Qwen3-8B-bf16
# -> models/dspark_qwen3_8b_block7-mlx (+ audit.json)
```

## Quickstart

CLI (`--draft-quant-bits 8` is the recommended default — measured
acceptance-lossless, +5–9% throughput, less memory):

```bash
uv run dspark-metal \
    --target-model mlx-community/Qwen3-8B-bf16 \
    --draft-model models/dspark_qwen3_8b_block7-mlx \
    --draft-quant-bits 8 \
    --prompt "Explain speculative decoding in two paragraphs." \
    --max-new-tokens 512 --stream
```

Python API:

```python
from dspark_metal import DSparkGenerator

gen = DSparkGenerator(
    target_model="mlx-community/Qwen3-8B-bf16",
    draft_model="models/dspark_qwen3_8b_block7-mlx",
    draft_quant_bits=8,  # recommended: acceptance-lossless q8 draft
)
result = gen.generate("Explain speculative decoding.", max_new_tokens=512,
                      temperature=0.7)
print(result.text)
print(result.metrics["generation_tps"], result.metrics["avg_acceptance_length"])

# streaming
for event in gen.stream("Write a haiku about memory bandwidth."):
    print(event.delta, end="", flush=True)
```

Also included: `dspark-metal-chat` (interactive multi-turn chat) and
`dspark-metal-bench` (the benchmark suite behind the numbers below). Full
flag reference: [docs/usage.md](docs/usage.md).

### Thinking mode (Qwen3): off by default, on purpose

DeepSeek trained the released drafts on **non-thinking** data, so `<think>`
traces are hard to draft and acceptance craters. Measured on this repo
(Qwen3-8B bf16 + q8 draft, same math prompt, 512 tokens, temp 0):

| chat template | τ (accepted length) | tokens/sec |
|---|---:|---:|
| non-thinking (default) | **6.41** | **83.8** |
| thinking (`--think`) | 3.93 | 50.8 |

`dspark-metal` therefore renders Qwen3's chat template with thinking
disabled by default. Pass `--think` (CLI/chat) or `enable_thinking=True`
(Python API) if you need reasoning traces and accept the slower drafting.
DeepSeek's own guidance agrees: for thinking-mode targets, fine-tune the
draft on thinking data (a planned follow-up; see the DeepSpec README note).

## Benchmarks

Mac Studio, Apple M4 Max 128 GB, mlx 0.31.2 / mlx-lm 0.31.3, temperature 0,
confidence threshold 0.0, seed 0. Full methodology in
[benchmarks/protocol.md](benchmarks/protocol.md); all numbers regenerate from
the raw run records via `dspark-metal-bench report`. Two metrics are reported
deliberately — see the caveat below the table.

| config (target / draft) | protocol metric (full 32k ignore-EOS curve) | non-degenerate steady state (0–8k) | τ (steady state) |
|---|---:|---:|---:|
| Qwen3-8B bf16 + bf16 draft | **2.20x / 2.55x** (two prompts), 2.05x @ temp 1 | 1.59x | 4.1 |
| Qwen3-8B bf16 + **q8 draft** | — | **1.69x** (1.4–1.7x across prompts/temps) | 4.1 |
| Qwen3-14B bf16 + q8 draft | 1.88x (bf16 draft) | **1.52x** (0–6k matched windows) | 4.0 |
| Qwen3-8B 4-bit + q8 draft | 1.16x (bf16 draft) | **0.84x** | 3.9 |
| Qwen3-4B bf16 (dev model, 2k) | — | 1.38x | 4.0 |
| Qwen3-8B bf16 + YaRN, 50k tokens | 49,799 tokens clean, τ holds 6.2–6.3 at 45–50k positions | — | — |

**Read both columns.** The protocol metric (fixed before the runs) is the
cumulative dspark÷baseline tokens/sec over a full ~32k `--ignore-eos`
generation — but no 8B/14B model sustains 32k tokens of novel temp-0 text:
past ~8k the continuation loops, loops are trivially draftable (τ → 8), and
the ratio inflates. The non-degenerate steady state — the first 4–8k tokens,
before degeneration — is the number that predicts realistic long-form use:
**1.4–1.7x on 8B bf16 with a q8 draft, not ≥2x.** Both numbers are real; they
answer different questions.

**4-bit targets: speculative decoding does not pay.** On a 4-bit 8B target
the baseline forward is so cheap (~11 ms/token) that draft cost plus fixed
per-round overhead outweigh it: 0.84x non-degenerate — a slowdown. At this
draft size, use DSpark for bf16 targets.

τ (mean committed tokens per round, block 7 + bonus): 3.9–4.1 on
non-degenerate text at temp 0, declining only gently with context length
(3.97 → 3.57 over 1k→8k at temp 1) — the hidden-state-conditioned drafter
holds far past its 4096-token training length, and the YaRN run shows no
positional breakdown out to 50k.

Full tables, per-window curves, interference QA, and honest notes:
[benchmarks/results-qwen3.md](benchmarks/results-qwen3.md).

## Correctness

The `harness/` directory contains a two-venv golden-trace harness: a PyTorch
side that drives DeepSeek's actual DeepSpec reference code (CPU, fp32) and an
MLX side that runs this package's generation loop with a trace hook, over
identical pre-tokenized prompts (no tokenizer drift possible). Gates:

- **Tier 2 — greedy token-exact (fp32):** 20 prompts × 512 tokens, 6,614
  tokens compared, **0 divergences**.
- **Tier 3 — τ parity at temperature 1.0:** 4.71 (reference) vs 4.67 (MLX),
  0.82% relative difference (gate ≤ 5%), with per-position acceptance rates
  matching within 0.01.
- **Threshold sweep:** confidence-pruning τ shifts match the reference in
  direction and magnitude at thresholds 0 / 0.3 / 0.5.

Reproduce with the two-step flow in [harness/README.md](harness/README.md)
(reference venv is isolated so its pinned `transformers`/`torch` can never
leak into the MLX runtime). Report:
[benchmarks/correctness-report.md](benchmarks/correctness-report.md).

## Calibration (STS)

`scripts/calibrate.py` implements the paper's Sequential Temperature Scaling:
per-position 1-D grid search minimizing the ECE of the cumulative acceptance
survival product, fitted on held-out prompt collections. Measured (held-out
eval split):

| checkpoint | pooled ECE raw → cal | weighted-mean ECE raw → cal | AUROC |
|---|---:|---:|---|
| dspark_qwen3_4b_block7 | 0.079 → **0.022** | 0.082 → **0.043** | unchanged (~0.90) |
| dspark_qwen3_8b_block7 | 0.108 → **0.023** | 0.109 → **0.044** | unchanged |

Fitted temperatures ship in the converted checkpoint's
`config.json → dspark_config.sts_temperatures` and are applied automatically.
Honest framing: at threshold 0.0 (the throughput winner in every sweep on
single-stream Metal) STS does not change any speed number — its value is
calibration quality, meaningful thresholds at high temperature, and the
paper's batched hardware-aware scheduling if/when MLX serving gets there.
Reports: [benchmarks/calibration-report.md](benchmarks/calibration-report.md),
[benchmarks/calibration-report-8b.md](benchmarks/calibration-report-8b.md).

## Numerics: what "lossless" means here

- **Lossless = distribution-preserving, not bit-identical across platforms.**
  At temperature 0 the committed token always equals the target model's
  argmax *as computed by this MLX target on Metal*; at temperature > 0 the
  rejection-sampling math guarantees the output distribution equals the
  target's. Speculation never changes what the target would say — on the same
  hardware/precision.
- **MLX bf16 on Metal diverges from PyTorch bf16 on CPU/CUDA at near-ties.**
  Different kernel dispatch/reduction orders flip greedy argmax at near-tie
  logits (measured top-1 gaps ~0.003–0.25 in bf16); that is why the
  token-exact gate runs both sides at fp32 (where it is exact) and bf16
  parity is statistical (τ within 2.4%). This is a property of bf16 on
  different backends, not of speculative decoding.
- **q8 draft quantization is acceptance-lossless by construction:** it
  perturbs draft *proposal* probabilities only; the accept/residual math
  keeps the output distribution governed by the target. Measured: greedy
  streams byte-identical on 10/10 prompts, τ within 1.5% at temp 1.

The full story: [docs/numerics.md](docs/numerics.md).

## Roadmap

- **Fixed-overhead reduction (Metal kernels / fixed-shape `mx.compile`).**
  Profiling shows ~30 ms of the ~83 ms round is per-round overhead (logit
  materialization, sync points, KV trims, Python loop); removing it at
  measured τ projects **~2.6x** on 8B bf16 non-degenerate — the honest path
  to ≥2x on real content.
- Hardware-aware batch scheduler (paper Algorithm 1) for batched serving,
  where STS-calibrated confidences actually buy speed.
- Tree drafting.
- Gemma4 targets (checkpoint exists; adapter work).

## Attribution

- **[DeepSpec / DSpark](https://github.com/deepseek-ai/DeepSpec)** (MIT,
  DeepSeek) — the algorithm, the released draft checkpoints, and the PyTorch
  reference this port is validated against.
- **[dflash-mlx](https://github.com/Aryagm/dflash-mlx)** (MIT, Arya
  Manjaramkar) — the package skeleton this project started from (adapter
  pattern, KV rewind, generation/streaming scaffolding).
- **[popfido/dspark-mlx](https://github.com/popfido/dspark-mlx)** — an
  independent, earlier DSpark-on-MLX port (Apache-2.0) with a wider
  architecture matrix; its q8-draft finding motivated this repo's draft
  quantization. No code is shared; acknowledged as prior art in the space.

See [NOTICE](NOTICE) for the full third-party notices.

## License

[MIT](LICENSE).
