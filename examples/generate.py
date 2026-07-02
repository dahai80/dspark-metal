#!/usr/bin/env python3
"""Minimal dspark-metal example: stream a generation and print stats.

Prerequisite (one-time draft conversion):
    dspark-metal-convert deepseek-ai/dspark_qwen3_4b_block7 \
        --target mlx-community/Qwen3-4B-bf16

Run:
    uv run python examples/generate.py [prompt]
"""

import sys

from dspark_metal import DSparkGenerator

TARGET = "mlx-community/Qwen3-4B-bf16"
DRAFT = "models/dspark_qwen3_4b_block7-mlx"

prompt = sys.argv[1] if len(sys.argv) > 1 else (
    "Explain, in two short paragraphs, why speculative decoding can speed up "
    "LLM inference without changing the output distribution."
)

gen = DSparkGenerator(
    target_model=TARGET,
    draft_model=DRAFT,
    draft_quant_bits=8,  # recommended: acceptance-lossless, faster, smaller
)

final = None
for event in gen.stream(prompt, max_new_tokens=512, temperature=0.7):
    print(event.delta, end="", flush=True)
    if event.finished:
        final = event
print()

if final and final.metrics:
    m = final.metrics
    print(
        f"\n--- {m['num_output_tokens']} tokens · "
        f"{m['generation_tps']:.1f} tok/s · "
        f"tau {m['avg_acceptance_length']:.2f} · "
        f"peak {m['peak_memory_gb']:.1f} GB"
    )
