# Correctness harness (PyTorch reference vs dspark-metal)

Automated evidence that the MLX port reproduces the DeepSpec reference's
acceptance behavior (plan U5; requirements R2–R4). Two venvs are involved:

- **harness venv** (`harness/.venv`, `cd harness && uv run …`): torch 2.9.1 +
  transformers 5.10.2, CPU only. Runs the DeepSpec reference code from
  `refs/deepspec` via `sys.path` insert (DeepSpec ships no pyproject — and
  never `pip install -r refs/deepspec/requirements.txt`: its `triton` pin has
  no macOS wheels).
- **main venv** (repo root, `uv run …`): mlx + mlx-lm. Runs the `dspark_metal`
  side.

## Files

| file | venv | purpose |
|---|---|---|
| `dump_golden_tensors.py` | harness | U3 module-level golden tensors (`goldens/*.npz`) for `tests/test_draft_parity.py` |
| `golden_trace.py` | harness | end-to-end reference traces: drives `generate_decoding_sample` directly with reimplemented `Qwen3DSparkEvaluator` closures (bypasses `BaseEvaluator`/`eval.py`, which assume CUDA + torch.distributed), records one JSONL line per decode round via the `post_verify` hook |
| `mlx_trace.py` | main | same trace schema from `dspark_metal` generation (full verify mode, `trace_hook`) |
| `compare.py` | either (stdlib only) | tiered gates over the traces; emits `benchmarks/correctness-report.md` + exit code |

## Design notes

- **fp32, not bf16.** The reference evaluator hardcodes bf16; both sides load
  fp32 here so greedy decoding is deterministic and comparable token-for-token.
  τ measured here is therefore not directly comparable to DeepSpec's published
  bf16 numbers. Informational bf16 MLX runs quantify the production-dtype
  drift.
- **No tokenizer drift.** `golden_trace.py` applies the reference chat
  templating (`encode_chat_messages`, `add_generation_prompt=True`,
  `enable_thinking=False`) once and dumps the token ids into
  `harness/traces/prompts.json`; `mlx_trace.py` consumes those ids directly.
- **Prompt set:** 20 prompts — 4 each from alpaca, gsm8k, humaneval, math500,
  mt-bench (`refs/deepspec/eval_datasets`), sampled with `random.Random(0)`,
  capped at 400 prompt tokens to keep CPU fp32 prefill affordable.
- **Trace schema** (JSONL per prompt: `meta` line, `round` lines, `summary`
  line): draft tokens, proposal length, p_draft/p_target at drafted positions,
  confidence logits, accepted length, bonus token, committed tokens, top-4
  target logits per verify position (for divergence gap analysis), generated
  ids, per-round acceptance/proposal lengths.
- **Seeding:** per-prompt `seed = 1234 + prompt_index` on both sides. At
  temperature 1.0 the two RNG streams are unrelated by design — Tier 3
  compares statistics (τ, per-position acceptance rates), never tokens.

## Reproducing the committed report

```bash
# 1. Light stage (validates the whole pipeline, ~1 min):
cd harness && HF_HUB_OFFLINE=1 uv run python golden_trace.py --job light:0.0:0.0:64:5
cd .. && HF_HUB_OFFLINE=1 uv run python harness/mlx_trace.py --dtype float32 --job light:0.0:0.0:64:5

# 2. Full reference traces (CPU fp32, ~30–45 min total on an M4 Max):
cd harness && HF_HUB_OFFLINE=1 uv run python golden_trace.py \
    --job tier2:0.0:0.0:512:20 --job tier3:1.0:0.0:512:20 \
    --job sweep-th00:1.0:0.0:256:10 --job sweep-th03:1.0:0.3:256:10 \
    --job sweep-th05:1.0:0.5:256:10

# 3. Full MLX traces (minutes):
HF_HUB_OFFLINE=1 uv run python harness/mlx_trace.py --dtype float32 \
    --job tier2:0.0:0.0:512:20 --job tier3:1.0:0.0:512:20 \
    --job sweep-th00:1.0:0.0:256:10 --job sweep-th03:1.0:0.3:256:10 \
    --job sweep-th05:1.0:0.5:256:10
HF_HUB_OFFLINE=1 uv run python harness/mlx_trace.py --dtype bfloat16 \
    --job tier2:0.0:0.0:512:20 --job tier3:1.0:0.0:512:20

# 4. Gates + report:
uv run python harness/compare.py   # writes benchmarks/correctness-report.md
```

Job spec: `name:temperature:confidence_threshold:max_new_tokens:num_prompts`.
Completed per-prompt trace files are skipped on re-run (delete
`harness/traces/<side>/<run>/` to force a re-run). Traces are gitignored; the
report under `benchmarks/` is committed, and
`tests/test_harness_gates.py` (marker `integration`) asserts its verdict.

## Gates

- **Tier 2 (R3):** greedy fp32 token-exact over 512 tokens × 20 prompts.
  Divergences are reported with position and the top-logit gap on both sides;
  only near-ties (gap < 1e-3 — platform tie-flips) may be excluded, with the
  evidence in the report. Larger gaps fail the gate.
- **Tier 3 (R4):** mean accepted length τ at temperature 1.0 within 5% of the
  reference, plus per-position acceptance-rate curves.
- **Threshold sweep:** τ at confidence thresholds {0, 0.3, 0.5} must shift in
  the same direction with comparable magnitude on both sides.
