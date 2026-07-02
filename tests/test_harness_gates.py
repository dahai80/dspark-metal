"""U5 gate check: the committed correctness report exists and passed.

The heavy golden-trace pipeline (harness/golden_trace.py + harness/mlx_trace.py
+ harness/compare.py) is NOT re-run here — it takes ~an hour of CPU fp32
reference decoding. This test only asserts that the committed report under
benchmarks/ is present and its verdict line says PASS, so a regression that
lands without re-running the harness is at least forced to ship a report
saying so. Marked ``integration`` alongside the other real-checkpoint tests.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPORT = Path(__file__).resolve().parents[1] / "benchmarks" / "correctness-report.md"


@pytest.mark.integration
def test_correctness_report_exists_and_passes():
    assert REPORT.exists(), (
        f"{REPORT} missing — run the U5 harness (see harness/README.md) and "
        "commit the report."
    )
    text = REPORT.read_text()
    assert "**VERDICT: PASS**" in text, (
        "correctness report exists but does not record a passing verdict; "
        "re-run harness/compare.py and investigate failing gates."
    )
    # The three required gates must all be present in the summary table.
    for gate in ("Tier 2 greedy token-exact", "Tier 3 tau within 5%", "Threshold sweep"):
        assert gate in text, f"gate {gate!r} missing from report"
    assert "MISSING" not in text, "a required gate has no traces backing it"
