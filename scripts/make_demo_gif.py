#!/usr/bin/env python3
"""Generate docs/assets/demo.gif: baseline vs dspark side by side, real timing.

Captures two greedy generations of the same prompt on the same target —
stock mlx-lm stream_generate (left) and dspark-metal (right) — recording
wall-clock timestamps per text delta, then replays both side by side as an
animated GIF. Output is lossless in the distribution-preserving sense
(docs/numerics.md); vs stock mlx-lm on bf16 the batched verify can flip
near-tie argmaxes, so the GIF deliberately does not claim byte-identity.

Run (Pillow is a render-only dependency, not a package dependency):
    uv run --with pillow python scripts/make_demo_gif.py \
        --target mlx-community/Qwen3-8B-bf16 \
        --draft models/dspark_qwen3_8b_block7-mlx
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

# Math prompt: the standard speculative-decoding demo workload (high tau).
# Long-form prose runs lower (1.4-1.7x steady state) - the GIF labels this.
DEFAULT_PROMPT = (
    "A train leaves station A at 60 mph and another leaves station B, 210 "
    "miles away, at 45 mph toward each other. When and where do they meet? "
    "Explain step by step."
)


def capture(target: str, draft: str, prompt: str, max_new_tokens: int):
    import mlx.core as mx
    from mlx_lm.generate import stream_generate

    from dspark_metal import DSparkGenerator

    runner = DSparkGenerator(
        target_model=target, draft_model=draft, draft_quant_bits=8
    )
    prompt_tokens = runner.encode_prompt(prompt)

    def run_dspark():
        events = []
        t0 = time.perf_counter()
        final = None
        for ev in runner.stream_from_tokens(
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            skip_special_tokens=True,
        ):
            events.append((time.perf_counter() - t0, ev.text))
            if ev.finished:
                final = ev
        tau = final.metrics["avg_acceptance_length"] if final else 0.0
        return events, tau

    def run_baseline():
        events = []
        t0 = time.perf_counter()
        text = ""
        for resp in stream_generate(
            runner.target.model,
            runner.target.tokenizer,
            prompt=prompt_tokens,
            max_tokens=max_new_tokens,
        ):
            text += resp.text
            events.append((time.perf_counter() - t0, text))
        return events

    # Warm both paths (kernel compilation), then measure.
    for ev in runner.stream_from_tokens(
        prompt_tokens=prompt_tokens, max_new_tokens=32, skip_special_tokens=True
    ):
        pass
    for resp in stream_generate(
        runner.target.model, runner.target.tokenizer, prompt=prompt_tokens, max_tokens=32
    ):
        pass
    mx.clear_cache()

    baseline = run_baseline()
    mx.clear_cache()
    dspark, tau = run_dspark()

    if baseline[-1][1].strip() != dspark[-1][1].strip():
        # Expected on bf16: the batched verify vs incremental decode flips
        # near-tie argmaxes (docs/numerics.md; mlx-lm #259). Lossless means
        # distribution-preserving, not bit-identical to a different compute
        # path - which is why the GIF does not claim "identical output".
        print("[note] texts differ at a near-tie (bf16 batched-vs-incremental; see docs/numerics.md)")
    return baseline, dspark, tau


def wrap(text: str, width: int) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        while len(para) > width:
            cut = para.rfind(" ", 0, width)
            cut = cut if cut > 0 else width
            lines.append(para[:cut])
            para = para[cut:].lstrip()
        lines.append(para)
    return lines


def render(baseline, dspark, tau, out_path: Path, fps: int = 10):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 13)
    font_bold = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 15, index=1)
    W, H, COL_W, PAD, TOP = 1080, 660, 500, 26, 64
    CHARS, MAX_LINES = 58, 30
    BG, FG, DIM, ACCENT, GREEN = (
        (13, 17, 23), (201, 209, 217), (110, 118, 129), (88, 166, 255), (63, 185, 80)
    )

    t_end = max(baseline[-1][0], dspark[-1][0])
    n_frames = int(t_end * fps) + 1
    hold_frames = int(2.5 * fps)

    def state_at(events, t):
        text, done = "", False
        for et, etext in events:
            if et <= t:
                text = etext
            else:
                break
        if t >= events[-1][0]:
            text, done = events[-1][1], True
        n_words = len(text.split())
        return text, done, n_words

    base_tokens = len(baseline)  # one event per generated token
    base_tps = base_tokens / baseline[-1][0]
    ds_final_t = dspark[-1][0]
    speedup = baseline[-1][0] / ds_final_t

    frames = []
    for i in range(n_frames + hold_frames):
        t = min(i / fps, t_end)
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((PAD, 18), "dspark-metal", font=font_bold, fill=ACCENT)
        d.text(
            (PAD + 150, 20),
            "· Qwen3-8B bf16 · M4 Max · greedy · same prompt · lossless verify",
            font=font,
            fill=DIM,
        )
        for col, (label, events) in enumerate(
            [("baseline (stock mlx-lm)", baseline), ("dspark (q8 draft)", dspark)]
        ):
            x = PAD + col * (COL_W + 2 * PAD)
            text, done, _ = state_at(events, t)
            elapsed = min(t, events[-1][0])
            header = f"{label}   {elapsed:5.1f}s"
            d.text((x, TOP - 26), header, font=font, fill=ACCENT if col else DIM)
            lines = wrap(text, CHARS)[-MAX_LINES:]
            for j, line in enumerate(lines):
                d.text((x, TOP + j * 16), line, font=font, fill=FG)
            if done:
                stats = (
                    f"done · {base_tps:.0f} tok/s"
                    if col == 0
                    else f"done · {base_tps * speedup:.0f} tok/s · τ={tau:.1f}"
                )
                d.text((x, H - 76), stats, font=font_bold, fill=GREEN)
        if t >= t_end:
            d.text(
                (W // 2 - 230, H - 48),
                f"lossless speculative decoding · {speedup:.2f}x faster (this prompt)",
                font=font_bold,
                fill=GREEN,
            )
            d.text(
                (W // 2 - 230, H - 26),
                "long-form prose: 1.4-1.7x steady state — benchmarks in repo",
                font=font,
                fill=DIM,
            )
        frames.append(img)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    print(f"[demo-gif] wrote {out_path} ({len(frames)} frames, {speedup:.2f}x)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="mlx-community/Qwen3-8B-bf16")
    ap.add_argument("--draft", default="models/dspark_qwen3_8b_block7-mlx")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--out", type=Path, default=Path("docs/assets/demo.gif"))
    args = ap.parse_args()
    baseline, dspark, tau = capture(
        args.target, args.draft, args.prompt, args.max_new_tokens
    )
    render(baseline, dspark, tau, args.out)


if __name__ == "__main__":
    main()
