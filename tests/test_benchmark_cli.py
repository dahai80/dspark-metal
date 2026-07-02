"""Benchmark CLI tests (U7).

Unit tests exercise the window/ratio bookkeeping and markdown emitters on
synthetic timings — no models, no GPU. The metrics-schema smoke test runs a
tiny real 64-token benchmark on the converted 4B checkpoint and is
``integration``-marked.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from dspark_metal.benchmark_cli import (
    BENCH_PROMPTS,
    WindowTracker,
    cumulative_stats_at,
    distinct_ngram_ratio,
    enforce_rope_guard,
    format_pair_cumulative_table,
    format_pair_curve_table,
    format_runs_summary_table,
    main,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONVERTED_4B = REPO_ROOT / "models" / "dspark_qwen3_4b_block7-mlx"
TARGET_4B = "mlx-community/Qwen3-4B-bf16"


# ---------------------------------------------------------------------------
# WindowTracker bookkeeping (synthetic timings)
# ---------------------------------------------------------------------------


def test_window_tracker_exact_boundaries_baseline_style():
    tracker = WindowTracker(window_size=4)
    tracker.begin(10.0)
    # 8 single-token events (baseline: one token per step, rounds=0).
    boundary_hits = []
    times = iter([12.0, 13.0])
    for _ in range(8):
        if tracker.add(1, rounds=0):
            tracker.mark(next(times), peak_memory_gb=1.5)
            boundary_hits.append(tracker.total_tokens)
    assert boundary_hits == [4, 8]
    assert tracker.finalize(99.0) is None  # nothing pending

    first, second = tracker.windows
    assert (first.start_token, first.end_token, first.tokens) == (0, 4, 4)
    assert first.wall_s == pytest.approx(2.0)
    assert first.tps == pytest.approx(2.0)
    assert first.tau is None and first.rounds == 0
    assert first.peak_memory_gb == 1.5
    assert (second.start_token, second.end_token) == (4, 8)
    assert second.wall_s == pytest.approx(1.0)
    assert second.tps == pytest.approx(4.0)
    assert tracker.total_tokens == 8
    assert tracker.measured_wall_s == pytest.approx(3.0)
    assert tracker.cumulative_tps == pytest.approx(8.0 / 3.0)


def test_window_tracker_overshoot_and_reanchored_boundaries():
    # dspark-style: 3 tokens per round against a window of 4. Windows may
    # overshoot the boundary but the next boundary re-anchors to multiples.
    tracker = WindowTracker(window_size=4)
    tracker.begin(0.0)
    assert not tracker.add(3, rounds=1)
    assert tracker.add(3, rounds=1)  # 6 >= 4
    window = tracker.mark(2.0)
    assert (window.start_token, window.end_token, window.tokens) == (0, 6, 6)
    assert window.rounds == 2
    assert window.tau == pytest.approx(3.0)
    assert window.tps == pytest.approx(3.0)

    # Next boundary is 8 (multiple of 4), not 6 + 4.
    assert tracker.add(3, rounds=1)  # 9 >= 8
    window = tracker.mark(3.0)
    assert (window.start_token, window.end_token, window.tokens) == (6, 9, 3)

    # Partial window closed by finalize.
    assert not tracker.add(2, rounds=1)
    window = tracker.finalize(4.0, peak_memory_gb=2.0)
    assert window is not None
    assert (window.start_token, window.end_token, window.tokens) == (9, 11, 2)
    assert tracker.total_tokens == 11
    assert tracker.total_rounds == 4


def test_window_tracker_guards():
    with pytest.raises(ValueError):
        WindowTracker(0)
    tracker = WindowTracker(4)
    with pytest.raises(RuntimeError):
        tracker.add(1)
    with pytest.raises(RuntimeError):
        tracker.mark(0.0)
    tracker.begin(0.0)
    with pytest.raises(RuntimeError):
        tracker.begin(1.0)


# ---------------------------------------------------------------------------
# Cumulative checkpoint / ratio math
# ---------------------------------------------------------------------------


def _make_windows(tps: float, n_windows: int, window: int = 1024, tau: float | None = None):
    windows = []
    for idx in range(n_windows):
        tokens = window
        rounds = int(round(tokens / tau)) if tau else 0
        windows.append(
            {
                "index": idx,
                "start_token": idx * window,
                "end_token": (idx + 1) * window,
                "tokens": tokens,
                "wall_s": tokens / tps,
                "tps": tps,
                "rounds": rounds,
                "tau": tau,
                "peak_memory_gb": 10.0,
            }
        )
    return windows


def _make_run(mode: str, tps: float, n_windows: int = 4, tau: float | None = None, **config):
    base_config = {
        "target": "mlx-community/Qwen3-8B-bf16",
        "draft": "models/x" if mode == "dspark" else None,
        "prompt_id": "book-systems",
        "prompt_sha256": "0" * 64,
        "prompt_tokens": 100,
        "max_new_tokens": n_windows * 1024,
        "temperature": 0.0,
        "confidence_threshold": 0.3 if mode == "dspark" else None,
        "verify_mode": "full" if mode == "dspark" else None,
        "ignore_eos": True,
        "window_size": 1024,
    }
    base_config.update(config)
    return {
        "schema_version": 1,
        "kind": "benchmark_run",
        "mode": mode,
        "tag": "unit",
        "config": base_config,
        "windows": _make_windows(tps, n_windows, tau=tau),
        "summary": {
            "measured_tokens": n_windows * 1024,
            "cumulative_tps": tps,
            "tau_overall": tau,
            "peak_memory_gb": 10.0,
            "distinct_4gram_ratio": 0.9,
            "finish_reason": "length",
        },
    }


def test_cumulative_stats_at_checkpoints():
    windows = _make_windows(tps=100.0, n_windows=4, tau=4.0)
    stats = cumulative_stats_at(windows, 2048)
    assert stats is not None
    assert stats["tokens"] == 2048
    assert stats["wall_s"] == pytest.approx(2048 / 100.0)
    assert stats["tps"] == pytest.approx(100.0)
    assert stats["tau"] == pytest.approx(4.0)
    # Checkpoint beyond the run -> None.
    assert cumulative_stats_at(windows, 8192) is None


def test_cumulative_stats_uses_actual_overshoot_tokens():
    # A dspark window that overshoots the 1024 boundary to 1030 tokens.
    windows = [
        {
            "index": 0,
            "start_token": 0,
            "end_token": 1030,
            "tokens": 1030,
            "wall_s": 10.3,
            "tps": 100.0,
            "rounds": 206,
            "tau": 5.0,
            "peak_memory_gb": None,
        }
    ]
    stats = cumulative_stats_at(windows, 1024)
    assert stats is not None
    assert stats["tokens"] == 1030
    assert stats["tps"] == pytest.approx(100.0)
    assert stats["tau"] == pytest.approx(5.0)


def test_pair_cumulative_table_reports_2x_ratio():
    dspark_run = _make_run("dspark", tps=80.0, tau=4.0)
    baseline_run = _make_run("baseline", tps=40.0)
    table = format_pair_cumulative_table(
        dspark_run, baseline_run, checkpoints=(1024, 2048, 4096)
    )
    rows = table.splitlines()
    assert rows[0].startswith("| tokens ")
    for row in rows[2:]:
        assert "| 2.00 |" in row  # cumulative ratio column
        assert "4.000" in row  # cumulative tau column
    # Final row accumulates the full run (headline number for ~32k runs).
    assert rows[-1].startswith("| full (4096/4096) ")
    # Unreached checkpoints render as missing, never fabricated.
    table_far = format_pair_cumulative_table(
        dspark_run, baseline_run, checkpoints=(32768,)
    )
    checkpoint_row = table_far.splitlines()[2]
    assert "—" in checkpoint_row


def test_pair_table_detects_no_speedup():
    # Harness sanity: equal throughput must read ~1.00, not >1.
    dspark_run = _make_run("dspark", tps=40.0, tau=1.0)
    baseline_run = _make_run("baseline", tps=40.0)
    table = format_pair_cumulative_table(dspark_run, baseline_run, checkpoints=(2048,))
    assert "| 1.00 |" in table.splitlines()[-1]


def test_curve_and_summary_tables_render():
    dspark_run = _make_run("dspark", tps=90.0, tau=4.0)
    baseline_run = _make_run("baseline", tps=45.0)
    curve = format_pair_curve_table(dspark_run, baseline_run)
    assert "0–1024" in curve
    assert "| 2.00 |" in curve
    summary = format_runs_summary_table([dspark_run, baseline_run])
    assert "dspark" in summary and "baseline" in summary
    assert "90.00" in summary and "45.00" in summary


# ---------------------------------------------------------------------------
# Guards and helpers
# ---------------------------------------------------------------------------


def test_rope_guard_semantics():
    # Within range: fine.
    enforce_rope_guard(32768, 40960, allow_beyond_rope=False)
    # Beyond the 32k safe cap even though max_position_embeddings allows it.
    with pytest.raises(SystemExit):
        enforce_rope_guard(32769, 40960, allow_beyond_rope=False)
    # Beyond a smaller max_position_embeddings.
    with pytest.raises(SystemExit):
        enforce_rope_guard(9000, 8192, allow_beyond_rope=False)
    # Override allows the exploratory run.
    enforce_rope_guard(50000, 40960, allow_beyond_rope=True)


def test_distinct_ngram_ratio():
    assert distinct_ngram_ratio(list(range(100))) == 1.0
    assert distinct_ngram_ratio([7] * 100) < 0.05
    assert distinct_ngram_ratio([1, 2], n=4) == 1.0


def test_bench_prompts_fixed_set():
    assert set(BENCH_PROMPTS) == {"book-systems", "book-compilers", "mtbench-travel"}
    for text in BENCH_PROMPTS.values():
        assert isinstance(text, str) and len(text) > 50


def test_warmup_floor_enforced(tmp_path):
    with pytest.raises(SystemExit):
        main(
            [
                "run",
                "--mode",
                "baseline",
                "--target",
                "unused",
                "--warmup-tokens",
                "8",
                "--out",
                str(tmp_path / "x.jsonl"),
            ]
        )


# ---------------------------------------------------------------------------
# Integration: tiny real run on the converted 4B checkpoint
# ---------------------------------------------------------------------------


REQUIRED_SUMMARY_KEYS = {
    "generated_tokens",
    "measured_tokens",
    "measured_wall_s",
    "cumulative_tps",
    "prefill_s",
    "total_wall_s",
    "tau_overall",
    "rounds",
    "peak_memory_gb",
    "finish_reason",
    "distinct_4gram_ratio",
    "text_excerpt",
}

REQUIRED_WINDOW_KEYS = {
    "index",
    "start_token",
    "end_token",
    "tokens",
    "wall_s",
    "tps",
    "rounds",
    "tau",
    "peak_memory_gb",
}


@pytest.mark.integration
def test_smoke_metrics_schema_4b(tmp_path, capsys):
    if not CONVERTED_4B.exists():
        pytest.skip(f"converted checkpoint missing at {CONVERTED_4B}")
    out = tmp_path / "runs.jsonl"
    common = [
        "--target",
        TARGET_4B,
        "--prompt-id",
        "mtbench-travel",
        "--max-new-tokens",
        "64",
        "--window-size",
        "16",
        "--warmup-tokens",
        "64",
        "--ignore-eos",
        "--seed",
        "0",
        "--out",
        str(out),
        "--tag",
        "smoke",
    ]
    main(["run", "--mode", "dspark", "--draft", str(CONVERTED_4B), *common])
    main(["run", "--mode", "baseline", *common])

    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert [record["mode"] for record in records] == ["dspark", "baseline"]
    for record in records:
        assert record["schema_version"] == 1
        assert record["kind"] == "benchmark_run"
        assert record["machine"]["mlx_version"]
        config = record["config"]
        assert config["target"] == TARGET_4B
        assert config["max_new_tokens"] == 64
        assert config["ignore_eos"] is True
        assert record["warmup"]["tokens"] >= 64
        assert REQUIRED_SUMMARY_KEYS.issubset(record["summary"])
        assert record["windows"], "no measurement windows recorded"
        for window in record["windows"]:
            assert REQUIRED_WINDOW_KEYS.issubset(window)
            assert window["tokens"] > 0
            assert window["tps"] > 0
        summary = record["summary"]
        # 64 requested; first (prefill) token is excluded from windows.
        assert summary["generated_tokens"] == 64
        assert summary["measured_tokens"] == 63
        assert summary["cumulative_tps"] > 0
        assert summary["finish_reason"] == "length"

    dspark_record, baseline_record = records
    assert dspark_record["summary"]["tau_overall"] > 1.0
    assert dspark_record["summary"]["rounds"] > 0
    assert dspark_record["summary"]["profile"] is not None
    assert baseline_record["summary"]["tau_overall"] is None
    for window in dspark_record["windows"]:
        assert window["rounds"] > 0 and window["tau"] > 1.0
        assert math.isfinite(window["tau"])

    # The report command renders tables from the same JSONL.
    capsys.readouterr()
    main(["report", "--runs", str(out), "--checkpoints", "16,32,63"])
    rendered = capsys.readouterr().out
    assert "## All runs" in rendered
    assert "cumulative ratio" in rendered
