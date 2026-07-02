# Benchmark protocol — DSpark vs vanilla mlx-lm decode (U7)

This document pins the exact methodology behind `benchmarks/results-qwen3.md`.
Every number in that report was produced by `dspark-metal-bench run` (see
`dspark_metal/benchmark_cli.py`); raw per-run JSONL records live under
`benchmarks/raw/` (gitignored — regenerate with the commands below).

## Hardware / software

- Mac Studio, Apple M4 Max, 128 GB unified memory, macOS 26.3.
- `mlx 0.31.2`, `mlx-lm 0.31.3`, Python 3.14.6 (`uv run`, main project venv).
- Nothing else GPU-heavy runs concurrently; runs are strictly sequential with
  a 60 s cooldown between heavy (multi-minute) runs and 15 s between short
  ones, to keep thermal state comparable.
- Exact machine/version/git metadata is embedded in every JSONL run record.

## Modes

- **baseline** — vanilla `mlx_lm.generate.stream_generate` with **no draft
  model** (the plan's R5 baseline), same checkpoint, dtype, prompt, chat
  template, sampler settings, and seed as the paired dspark run.
  `stream_generate` applies `wired_limit` internally.
- **dspark** — `dspark_metal.runtime.dspark_generate_stream` (draft block 7,
  Markov head, confidence head, lossless rejection-sampling verify), wrapped
  in `mlx_lm.generate.wired_limit`, `verify_mode=full`.

Both modes are measured at the token-stream level. Text detokenization
overhead is negligible in both (Qwen3 uses mlx-lm's incremental BPE
streaming detokenizer; per-token cost is microseconds against ≥10 ms/token
decode steps).

## Measurement rules

- **Warmup:** every run first generates 128 tokens (from a fixed, separate
  warmup prompt, same mode/settings) that are excluded from all statistics;
  `mx.clear_cache()` runs between warmup and measurement.
- **Peak memory:** `mx.reset_peak_memory()` immediately before the measured
  generation; `mx.get_peak_memory()` sampled at every window boundary and at
  the end.
- **Clock:** the first generated token comes out of the prompt prefill
  forward, so the steady-state decode clock starts when that token arrives
  (identical rule in both modes); the curve therefore measures tokens 2..N.
  Prefill time is recorded separately.
- **Windows:** throughput is sampled per 1024 generated tokens.
  `mx.synchronize()` brackets every window boundary, so window wall times
  cover only retired GPU work. DSpark commits up to 8 tokens per verify
  round, so a window can overshoot its boundary by a few tokens; recorded
  token counts are always the actual counts, and boundaries re-anchor to
  absolute multiples of 1024 (no drift). Each dspark window also records
  tau = committed tokens / verify rounds (accepted drafts + bonus).
- **Cumulative ratio at checkpoint C** (the acceptance metric): cumulative
  dspark tokens/sec ÷ cumulative baseline tokens/sec, each computed as
  (actual tokens generated) / (summed window wall time) over all windows up
  to the first window reaching C. Checkpoints: 1k/2k/4k/8k/16k, plus a
  "full" row over the entire run. A 32k run generates 31,999 measured tokens
  (32,000 requested minus the excluded prefill token; the position guard
  caps prompt + generation at 32,768), so the "32k" acceptance number is the
  full-run row. **The R5 acceptance number is the full-curve (~32k)
  cumulative ratio at temperature 0 on Qwen3-8B bf16** — fixed here before
  the gate runs executed.
- **Allocator cache cap:** every run sets `mx.set_cache_limit(8 GB)` (CLI
  `--cache-limit-gb`, applied identically in both modes). MLX's buffer cache
  recycles freed buffers by size; a decode loop whose attention buffers grow
  a few tokens per round allocates a *new* size every round, so the cache
  grows quadratically with generation length (measured ~11 GB by 5.6k tokens
  on 8B, at both temp 0 and temp 1) and 32k dspark runs died with Metal
  "Insufficient Memory" command-buffer aborts before the cap was added. A
  capped-vs-uncapped spot-check showed no throughput difference (eviction is
  off the critical path), so runs recorded before the cap existed (4B
  sanity/sweep, 8B temp-0 gate pair) are comparable with later runs.
- **Interference QA:** every curve is inspected for external-process
  contamination — the signature is per-window tok/s collapsing and
  recovering while tau is flat (genuine slowdowns decay monotonically with
  context length or move with tau). Two interferers hit this session: macOS
  `photoanalysisd`/`mediaanalysisd` woke overnight (corrupted the first 8B
  temp-1 baseline and the first 14B pair), and the aerial video wallpaper
  (`WallpaperAerialsExtension` + `VTDecoderXPCService`, GPU video decode in
  bursts) corrupted the second 14B baseline attempt. Both were suspended
  (SIGSTOP, resumed after the session) and the affected legs rerun until
  their window curves were clean monotone decays. Contaminated records
  remain in the raw JSONL under their original tags (`gate-32k-temp1`,
  `14b-32k`, `14b-32k-r2` baseline); reported runs carry `-r2`/`-r3` tags
  (the clean 14B pair is baseline `14b-32k-r3` + dspark `14b-32k-r2`, whose
  temp-0 generation is deterministic-identical across attempts).

## Prompts, seeds, stopping

- Fixed prompt set (`BENCH_PROMPTS` in `benchmark_cli.py`):
  - `book-systems` — long technical book chapter (distributed KV store);
  - `book-compilers` — long technical book chapter (optimizing compiler);
  - `mtbench-travel` — mt-bench row 0 (travel blog), taken from the DeepSpec
    reference eval set (`refs/deepspec/eval_datasets/mt-bench.jsonl`).
- Prompts are chat-templated exactly like the runtime
  (`apply_chat_template(add_generation_prompt=True, enable_thinking=False)`,
  `add_special_tokens=False`).
- **ignore-EOS:** long-curve runs pass `--ignore-eos` (EOS can be generated
  and committed but is never treated as a stop), standard practice for
  length-controlled throughput benchmarks — no natural completion reaches
  32k. Caveat noted in the results: post-EOS text can become repetitive,
  which tends to *raise* tau; the per-window tau curve and a distinct-4-gram
  ratio are reported so this is visible, and both modes decode the same kind
  of continuation.
- Seed 0 everywhere unless stated. Temperature 0 (greedy) is the headline
  speedup configuration (standard for speculative-decoding reporting);
  temperature 1.0 is additionally recorded on the gate model.
- At temperature 0 both modes decode greedily but are **not** guaranteed the
  same token sequence past the first bf16 near-tie (dispatch divergence,
  documented in `benchmarks/correctness-report.md`); throughput comparability
  is unaffected.

## Threshold selection

Confidence threshold for the ladder is picked by a mini-sweep on Qwen3-4B:
thresholds {0.0, 0.3, 0.5} × 1k tokens, temperature 0, STS-calibrated
confidences (`sts_temperatures` fitted by `scripts/calibrate.py` at
threshold 0, temperature 1.0, held-out prompts). The best-throughput
threshold is used for every ladder config. A deliberately mis-set threshold
of 1.0 (every proposal pruned to length 0, i.e. single-token verify rounds)
is included as a harness check — it must show a ratio below 1x.

Outcome (see results §1): 0.0 won (0.3 produced a byte-identical generation —
calibrated confidences never fell below 0.3 on this workload at temp 0; 0.5
lost throughput; 1.0 showed 0.61x, validating the harness). The whole ladder
therefore runs at threshold 0.0.

## Position-range guard

Runs are refused when prompt + max-new-tokens exceeds
min(32768, target `max_position_embeddings`) unless `--allow-beyond-rope`
is passed. Qwen3's validated range: `max_position_embeddings` 40960, 32k
native positions; stock mlx-community configs do not enable YaRN, and the
DSpark draft was trained at max_length 4096 — so 32k total tokens is the
supported ceiling and anything past it is exploratory (see the YaRN section
of the results).

## Model ladder

| stage | target | draft | STS temps |
|---|---|---|---|
| sanity + sweep | `mlx-community/Qwen3-4B-bf16` | `models/dspark_qwen3_4b_block7-mlx` | fitted (calibration-report.md) |
| **gate (R5)** | `mlx-community/Qwen3-8B-bf16` | `models/dspark_qwen3_8b_block7-mlx` | fitted per-model |
| 4-bit target (R6) | `mlx-community/Qwen3-8B-4bit` | same 8B bf16 draft | 8B temps (fitted on bf16 target) |
| 14B (R7) | `mlx-community/Qwen3-14B-bf16` | `models/dspark_qwen3_14b_block7-mlx` | **not fitted** (see below) |

STS calibration was run for 4B (`benchmarks/calibration-report.md`) and 8B
(`benchmarks/calibration-report-8b.md`, ECE 0.109 → 0.044 on held-out
prompts). 14B calibration was skipped: the sweep picked threshold 0.0, at
which STS temperatures have no effect on generation (no pruning happens), so
fitting them would have spent ~15 GPU-minutes without changing any reported
number. The 14B draft ships with raw confidences; fit before using nonzero
thresholds on it. Prompt-count trim: the 4-bit and 14B stages run one prompt
per curve (`book-systems`) instead of two — the two 8B gate prompts bounded
the prompt-to-prompt spread and total GPU time was already over budget after
the interference reruns.

Draft checkpoints are converted with `dspark-metal-convert
deepseek-ai/dspark_qwen3_{4b,8b,14b}_block7 --target <mlx target> -o
models/...`. The converter always materializes the draft's own bf16
embed/lm_head copies (never `--reuse-target-embeddings`), so the same
converted draft directory serves both the bf16 and the 4-bit-quantized
target — the draft's logit path is bit-identical across the two (R6 audit
note in the results).

## Run inventory (reproduction)

```sh
# sanity + threshold sweep (4B): see benchmarks/raw/sanity-4b.jsonl records
# for the exact argv of every run (2k pairs + 1k sweep, tags sanity-2k/sweep-1k)

# gate example (one curve leg):
uv run dspark-metal-bench run --mode baseline --target mlx-community/Qwen3-8B-bf16 \
  --prompt-id book-systems --max-new-tokens 32000 --temperature 0.0 \
  --ignore-eos --window-size 1024 --out benchmarks/raw/qwen3-8b-bf16.jsonl --tag gate-32k
uv run dspark-metal-bench run --mode dspark --target mlx-community/Qwen3-8B-bf16 \
  --draft models/dspark_qwen3_8b_block7-mlx --threshold 0.0 \
  --prompt-id book-systems --max-new-tokens 32000 --temperature 0.0 \
  --ignore-eos --window-size 1024 --out benchmarks/raw/qwen3-8b-bf16.jsonl --tag gate-32k
# tables
uv run dspark-metal-bench report --runs benchmarks/raw/*.jsonl
```

`--max-new-tokens 32000` + prompt (~30–200 tokens) keeps every gate run
under the 32,768-position guard while covering the full curve (31 boundary
windows + a final partial window; the acceptance number accumulates all of
them).

## E1 addendum — draft quantization runs

E1 (results §8) measures load-time q8 draft quantization
(`--draft-quant-bits 8`, group size 64, whole draft including
embed_tokens/lm_head via `nn.QuantizedEmbedding`/`nn.QuantizedLinear`) and a
variant that quantizes only backbone+heads while rebinding the draft's bf16
embed/lm_head to the target's audit-verified identical tensors
(`--draft-reuse-target-embeddings`). Protocol deltas vs U7:

- **Window: 0–8k, not 32k.** Per U7's honest-notes finding, the 0–8k range is
  the non-degenerate regime (before ignore-EOS repetition inflates tau);
  it is also 4x cheaper. E1 dspark runs use `--max-new-tokens 8200` (8,199
  measured tokens ≥ the 8,192 cumulative checkpoint).
- **Baselines and bf16-draft comparators are NOT re-run.** They are the 0–8k
  cumulative stats recomputed from the stored per-window records of the U7
  32k runs (same prompt sha, temp 0, seed 0, ignore-eos — verified
  comparable): tags `gate-32k` (8B bf16), `4bit-32k` (8B 4-bit),
  `14b-32k-r3`/`14b-32k-r2` (14B). New q8 runs live in
  `benchmarks/raw/e1-q8.jsonl` (tags `e1-8b-q8`, `e1-8b-q8-reuse`,
  `e1-4bit-q8`, `e1-14b-q8`).
- **Interference control:** `WallpaperAerialsExtension` + `VTDecoderXPCService`
  were actively decoding at session start and were SIGSTOPped (with
  `photoanalysisd`/`mediaanalysisd`) for the whole measurement session,
  SIGCONTed after.
- **Acceptance-losslessness check** (before any benchmark): Qwen3-4B,
  10 prompts x 256 tokens, threshold 0. Greedy (temp 0) token streams
  bf16-draft vs q8-draft, pooled tau at temp 0 and temp 1.0 (fixed seeds),
  and distinct-4-gram. Quantization shifts draft proposal probabilities, but
  the rejection-sampling accept/residual math guarantees the *output*
  distribution follows the target regardless of draft quality — tau is the
  only thing allowed to move, and it moved <2%.
