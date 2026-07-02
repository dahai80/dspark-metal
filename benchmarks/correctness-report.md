# dspark-metal correctness report (U5 golden-trace gates)

Date: 2026-07-01

Reference: DeepSpec PyTorch (refs/deepspec) driven via `generate_decoding_sample` with reimplemented evaluator closures — CPU, **float32** (the reference evaluator hardcodes bf16; fp32 chosen for determinism, so tau here is not directly comparable to DeepSpec's published bf16 numbers), attn=sdpa, `Qwen/Qwen3-4B` + `deepseek-ai/dspark_qwen3_4b_block7`.

MLX side: `dspark_metal` full verify mode on the identical templated `input_ids` (dumped to harness/traces/prompts.json — no tokenizer drift possible), same stop tokens, Metal GPU. Tier 2/Tier 3 gate runs cast both models to fp32; bf16 runs are informational.

Prompt set: 20 prompts, 4 each from alpaca / gsm8k / humaneval / math500 / mt-bench, sampled deterministically (seed 0, prompt length <= 400 tokens); see harness/traces/prompts.json.

## Gate summary

| gate | result |
|---|---|
| Tier 2 greedy token-exact (fp32, R3) | PASS |
| Tier 3 tau within 5% (temp 1.0, R4) | PASS |
| Threshold sweep tau shift (0/0.3/0.5) | PASS |

**VERDICT: PASS**

## Pipeline validation (64 tokens x 5 prompts, greedy)

- 5 prompts, 256 tokens: token-exact

## Tier 2 — greedy token-exact (512 tokens x 20 prompts)

### fp32 MLX vs fp32 reference (the R3 gate)

- Prompts: 20, tokens compared: 6614
- Divergent prompts: 0
- **Result: EXACT**

| prompt | tokens | first divergence | ref tok | mlx tok | mlx top1-gap to ref tok | ref top1-gap to mlx tok |
|---|---|---|---|---|---|---|
| alpaca-34051 | 245 | - | - | - | - | - |
| alpaca-26774 | 419 | - | - | - | - | - |
| alpaca-34659 | 33 | - | - | - | - | - |
| alpaca-25861 | 31 | - | - | - | - | - |
| gsm8k-711 | 345 | - | - | - | - | - |
| gsm8k-1119 | 334 | - | - | - | - | - |
| gsm8k-275 | 354 | - | - | - | - | - |
| gsm8k-1109 | 242 | - | - | - | - | - |
| humaneval-42 | 216 | - | - | - | - | - |
| humaneval-124 | 512 | - | - | - | - | - |
| humaneval-109 | 512 | - | - | - | - | - |
| humaneval-62 | 512 | - | - | - | - | - |
| math500-327 | 512 | - | - | - | - | - |
| math500-362 | 385 | - | - | - | - | - |
| math500-363 | 148 | - | - | - | - | - |
| math500-384 | 156 | - | - | - | - | - |
| mt-bench-46 | 512 | - | - | - | - | - |
| mt-bench-71 | 512 | - | - | - | - | - |
| mt-bench-7 | 122 | - | - | - | - | - |
| mt-bench-64 | 512 | - | - | - | - | - |

### bf16 MLX vs fp32 reference (informational)

- Prompts: 20, tokens compared: 6294
- Divergent prompts: 14 (all near-tie: False)
- Result: 14 divergent prompts (informational)

| prompt | tokens | first divergence | ref tok | mlx tok | mlx top1-gap to ref tok | ref top1-gap to mlx tok |
|---|---|---|---|---|---|---|
| alpaca-34051 | 243 | 202 | 21006 | 11457 | 0.000000 | 0.027027 |
| alpaca-26774 | 419 | 72 | 66963 | 323 | 0.250000 | 0.061661 |
| alpaca-34659 | 33 | - | - | - | - | - |
| alpaca-25861 | 31 | - | - | - | - | - |
| gsm8k-711 | 345 | 61 | 3695 | 3070 | 0.000000 | 0.074802 |
| gsm8k-1119 | 334 | 95 | 29901 | 4120 | 0.000000 | 0.003290 |
| gsm8k-275 | 354 | 109 | 11397 | 198 | 0.000000 | 0.090094 |
| gsm8k-1109 | 242 | - | - | - | - | - |
| humaneval-42 | 216 | - | - | - | - | - |
| humaneval-124 | 512 | - | - | - | - | - |
| humaneval-109 | 508 | 297 | 16 | 12 | 0.000000 | 0.123196 |
| humaneval-62 | 406 | 11 | 3383 | 729 | 0.000000 | 0.044357 |
| math500-327 | 512 | 371 | 2661 | 2097 | 0.000000 | 0.005692 |
| math500-362 | 385 | 95 | 323 | 11 | 0.000000 | 0.152569 |
| math500-363 | 118 | 32 | 9645 | 93210 | 0.250000 | 0.038090 |
| math500-384 | 156 | - | - | - | - | - |
| mt-bench-46 | 342 | 34 | 3070 | 803 | 0.000000 | 0.215069 |
| mt-bench-71 | 512 | 58 | 1493 | 1447 | 0.000000 | 0.022781 |
| mt-bench-7 | 114 | 43 | 99032 | 44035 | 0.000000 | 0.061102 |
| mt-bench-64 | 512 | 31 | 32295 | 8 | 0.000000 | 0.015053 |

## Tier 3 — tau parity at temperature 1.0 (512 tokens x 20 prompts)

Each side samples with its own seeded RNG stream (RNG streams differ across frameworks by design); statistics are compared, not tokens.

| metric | reference (fp32 CPU) | MLX (fp32 Metal) | rel diff |
|---|---|---|---|
| tau (mean accepted length) | 4.7123 | 4.6737 | 0.82% |
| verify rounds | 1345 | 1382 | |
| generated tokens | 6354 | 6456 | |
| draft tokens / proposal | 6.96 | 6.97 | |
| verify rate | 0.5917 | 0.5866 | |

**Gate (<= 5% rel diff): PASS**

Acceptance rate by draft position:

| position | ref accept rate | mlx accept rate | abs diff |
|---|---|---|---|
| 0 | 0.8446 | 0.8538 | 0.0092 |
| 1 | 0.7163 | 0.7070 | 0.0093 |
| 2 | 0.6007 | 0.5969 | 0.0038 |
| 3 | 0.4944 | 0.4851 | 0.0093 |
| 4 | 0.4207 | 0.4108 | 0.0099 |
| 5 | 0.3591 | 0.3499 | 0.0092 |
| 6 | 0.3035 | 0.2949 | 0.0086 |

bf16 MLX (informational): tau = 4.5979 vs reference 4.7123 (2.43% rel diff)

## Threshold sweep (temp 1.0, 256 tokens x 10 prompts)

| threshold | ref tau | mlx tau | ref draft/prop | mlx draft/prop |
|---|---|---|---|---|
| 0.0 | 5.0000 | 4.9249 | 6.98 | 6.96 |
| 0.3 | 4.7431 | 4.7277 | 6.66 | 6.76 |
| 0.5 | 4.7225 | 4.5366 | 6.01 | 5.85 |

| threshold | ref delta-tau vs 0 | mlx delta-tau vs 0 | same direction | comparable magnitude |
|---|---|---|---|---|
| 0.3 | -0.2569 | -0.1972 | True | True |
| 0.5 | -0.2775 | -0.3884 | True | True |

Comparable-magnitude criterion: |mlx delta - ref delta| <= max(30% x |ref delta|, 0.15). **PASS**

Note: at temperature 1.0 each side drafts different tokens (own RNG), so per-threshold tau deltas carry sampling noise; the sweep was run on 10 prompts (extended from an initial 5, where the reference's own delta-tau ordering was non-monotone at a noise scale comparable to the tolerance).

