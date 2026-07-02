# Usage reference

Everything installable exposes four CLIs (`dspark-metal`,
`dspark-metal-bench`, `dspark-metal-chat`, `dspark-metal-convert`) and one
Python entry point (`dspark_metal.DSparkGenerator`). Prefix commands with
`uv run` when working from a source checkout.

## Model setup

1. Pick a target: any MLX Qwen3 checkpoint, e.g. `mlx-community/Qwen3-8B-bf16`
   (downloaded automatically from Hugging Face on first use).
2. Convert the matching DeepSeek draft checkpoint once:

```bash
dspark-metal-convert deepseek-ai/dspark_qwen3_8b_block7 \
    --target mlx-community/Qwen3-8B-bf16
```

### `dspark-metal-convert`

```
dspark-metal-convert SOURCE --target TARGET [-o DIR] [--reuse-target-embeddings]
```

| flag | default | meaning |
|---|---|---|
| `SOURCE` (positional) | — | DSpark draft checkpoint (HF repo id or local path) |
| `--target` | required | runtime target model; used to audit the draft's `embed_tokens`/`lm_head` against the target's |
| `-o, --output-dir` | `models/<source-name>-mlx` | output directory |
| `--reuse-target-embeddings` | off | omit `embed_tokens`/`lm_head` from the converted weights when the audit proves them byte-identical to the (non-quantized) target's |

The converter writes `audit.json` alongside the weights; the runtime's
`draft_reuse_target_embeddings` option refuses drafts without a passing
audit.

## `dspark-metal` — single-shot generation

```bash
dspark-metal --target-model mlx-community/Qwen3-8B-bf16 \
    --draft-model models/dspark_qwen3_8b_block7-mlx \
    --draft-quant-bits 8 --prompt "..." --max-new-tokens 512 --stream
```

| flag | default | meaning |
|---|---|---|
| `--target-model` | `mlx-community/Qwen3-4B-bf16` | MLX target repo or local path |
| `--draft-model` | `models/dspark_qwen3_4b_block7-mlx` | converted DSpark draft dir |
| `--prompt` / `--prompt-file` | built-in math prompt | prompt text / file (mutually exclusive) |
| `--max-new-tokens` | 256 | generation budget |
| `--temperature` | 0.0 | 0 = greedy; > 0 uses lossless rejection sampling |
| `--seed` | 0 | RNG seed (sampling + acceptance) |
| `--speculative-tokens` | draft block size (7) | draft tokens per round, clamped to block size |
| `--confidence-threshold` | 0.0 | prune the drafted block at the first position with calibrated `sigmoid(confidence) < threshold`; 0.0 verifies the full block (the measured throughput winner) |
| `--verify-mode` | `full` | `full` or `lazy-logits`; both exact. `lazy-logits` computes verifier logits in chunks with early exit past the first rejection |
| `--verify-chunk-size` | 4 | chunk size for `lazy-logits` |
| `--draft-quant-bits` | off | quantize the draft at load time (8 recommended; 4 supported) |
| `--draft-quant-group-size` | 64 | quantization group size |
| `--think` | off | enable Qwen3 thinking mode in the chat template. Off by default: the released drafts were trained non-thinking, and `<think>` traces roughly halve τ (measured 6.41 → 3.93, 84 → 51 tok/s on 8B + q8; see README "Thinking mode") |
| `--draft-attention-mask` | `auto` | accepted for compatibility; DSpark draft attention is always bidirectional |
| `--warmup-runs` / `--warmup-max-new-tokens` | 0 / `--max-new-tokens` | warm kernels before the measured run |
| `--stream` | off | print text as verified tokens commit |
| `--json` | off | single JSON result object, progress logs suppressed |
| `--print-output` | off | print the final text (non-stream mode) |
| `--profile` | off | coarse decode-phase timings in metrics |
| `--history` / `--history-file` / `--no-history` / `--experiment-tag` | no history | append run metrics to a CSV |

Output metrics include `generation_tps`, `avg_acceptance_length` (τ),
`acceptance_lengths` histogram, prefill/decode/total time, and
`peak_memory_gb`.

## `dspark-metal-chat` — interactive chat

```bash
dspark-metal-chat --target-model ... --draft-model ... --stream --show-stats
```

Flags: `--target-model`, `--draft-model`, `--max-new-tokens`,
`--temperature`, `--seed`, `--speculative-tokens`, `--confidence-threshold`,
`--verify-mode`, `--verify-chunk-size`, `--draft-quant-bits`,
`--draft-quant-group-size`, `--think` (same semantics as above), plus
`--max-turns` (history window, default 6), `--stream`, and `--show-stats`
(per-reply tok/s and τ).

## `dspark-metal-bench` — benchmark suite

Two subcommands: `run` (one measured generation, appended as a JSONL record)
and `report` (markdown tables from JSONL records). This is the tool behind
every number in `benchmarks/results-qwen3.md`.

```bash
# paired runs
dspark-metal-bench run --mode baseline --target mlx-community/Qwen3-8B-bf16 \
    --prompt-id book-systems --max-new-tokens 2048 --out runs.jsonl
dspark-metal-bench run --mode dspark --target mlx-community/Qwen3-8B-bf16 \
    --draft models/dspark_qwen3_8b_block7-mlx --draft-quant-bits 8 \
    --prompt-id book-systems --max-new-tokens 2048 --out runs.jsonl

# render
dspark-metal-bench report --runs runs.jsonl
```

`run` flags:

| flag | default | meaning |
|---|---|---|
| `--mode` | required | `dspark` or `baseline` (stock mlx-lm `stream_generate`) |
| `--target` | required | target model repo/path |
| `--draft` | 4B default dir | converted draft dir (dspark mode) |
| `--prompt-id` / `--prompt` | `book-systems` | fixed benchmark prompt id or custom text |
| `--max-new-tokens` | 2048 | generation budget |
| `--temperature`, `--seed` | 0.0, 0 | as above |
| `--threshold` | 0.0 | confidence threshold (dspark mode) |
| `--verify-mode`, `--verify-chunk-size` | `full`, 4 | as above |
| `--draft-quant-bits`, `--draft-quant-group-size` | off, 64 | load-time draft quantization |
| `--draft-reuse-target-embeddings` | off | rebind draft embed/lm_head to the target's audited bf16 tensors; with `--draft-quant-bits`, quantizes backbone+heads only |
| `--window-size` | 1024 | per-window curve granularity |
| `--warmup-tokens` | protocol default | warmup generation length (0 disables) |
| `--ignore-eos` | off | never stop at EOS (long-curve runs) |
| `--rope-scaling-json` | off | target `rope_scaling` override, e.g. `'{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}'` |
| `--allow-beyond-rope` | off | override the max-position guard (exploratory) |
| `--cache-limit-gb` | 8 | MLX buffer-cache cap (prevents Metal OOM on 32k runs; 0 disables) |
| `--out`, `--tag` | default JSONL, "" | output record file and grouping tag |

`report` flags: `--runs <files...>` (required), `--checkpoints` (cumulative
checkpoints for the curve tables), `--tag` (filter).

## Python API

```python
from dspark_metal import DSparkGenerator

gen = DSparkGenerator(
    target_model="mlx-community/Qwen3-8B-bf16",
    draft_model="models/dspark_qwen3_8b_block7-mlx",
    draft_quant_bits=8,                    # None | 4 | 8
    draft_quant_group_size=64,
    draft_reuse_target_embeddings=False,   # audit-gated embedding dedup
    seed=0,
    target_model_config=None,              # e.g. {"rope_scaling": {...}}
)
```

Generation (blocking):

```python
result = gen.generate(
    "prompt text",
    max_new_tokens=256,
    temperature=0.0,
    confidence_threshold=0.0,
    speculative_tokens=None,   # None -> draft block size
    verify_mode="full",        # or "lazy-logits"
    verify_chunk_size=4,
    seed=None,                 # None -> generator seed state
    profile=False,
    enable_thinking=False,     # Qwen3 thinking mode; halves tau (README "Thinking mode")
)
result.text              # decoded generation
result.generated_tokens  # token ids (generation only)
result.metrics           # tps, tau, acceptance histogram, memory, timings
```

Streaming:

```python
for event in gen.stream("prompt text", max_new_tokens=256):
    print(event.delta, end="", flush=True)
    if event.finished:
        stats = event.metrics
```

`generate_from_tokens` / `stream_from_tokens` accept pre-encoded
`mx.array` prompts (see `gen.encode_prompt`, which applies the target's chat
template). Both accept a `trace_hook` receiving per-round verification
events — that hook is how the correctness harness records golden traces.

Lower-level pieces are exported from the package root: `dspark_generate`,
`dspark_generate_stream`, `speculative_accept`, `load_draft_model`,
`load_target_model`, and the STS helpers (`fit_sts`, `apply_sts`,
`load_sts_temperatures`, `save_sts_temperatures`).

## STS calibration

Fitted temperatures for the 4B and 8B drafts ship inside the converted
checkpoint config (`dspark_config.sts_temperatures`) and apply automatically
whenever `confidence_threshold > 0`. To (re)fit on your own prompt mix:

```bash
uv run python scripts/calibrate.py \
    --target mlx-community/Qwen3-8B-bf16 \
    --draft models/dspark_qwen3_8b_block7-mlx \
    --num-prompts 40 --max-new-tokens 256 --temperature 1.0
```

The script collects acceptance traces at threshold 0, fits per-position
temperatures (paper §3.2.1), writes them into the draft's `config.json`, and
emits a markdown calibration report (see
`benchmarks/calibration-report*.md`). Note: at threshold 0.0 STS does not
change throughput — it makes nonzero thresholds meaningful.
