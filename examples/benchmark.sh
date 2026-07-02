#!/usr/bin/env bash
# Minimal paired benchmark: baseline vs DSpark on the same prompt/budget,
# then a rendered comparison table. ~2k tokens per leg on Qwen3-4B.
#
# Prerequisite (one-time draft conversion):
#   dspark-metal-convert deepseek-ai/dspark_qwen3_4b_block7 \
#       --target mlx-community/Qwen3-4B-bf16
set -euo pipefail

TARGET="${TARGET:-mlx-community/Qwen3-4B-bf16}"
DRAFT="${DRAFT:-models/dspark_qwen3_4b_block7-mlx}"
OUT="${OUT:-benchmarks/raw/example.jsonl}"
TOKENS="${TOKENS:-2048}"

run() { uv run dspark-metal-bench run --target "$TARGET" --prompt-id book-systems \
        --max-new-tokens "$TOKENS" --temperature 0.0 --seed 0 --out "$OUT" \
        --tag example "$@"; }

run --mode baseline
sleep 30  # cooldown between legs (see benchmarks/protocol.md)
run --mode dspark --draft "$DRAFT" --draft-quant-bits 8

uv run dspark-metal-bench report --runs "$OUT" --tag example
