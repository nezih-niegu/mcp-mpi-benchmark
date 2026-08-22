"""Analysis: warm-up exclusion, self-test exclusion, CSV shape, figures."""
import subprocess
import sys
from pathlib import Path

from mcp_mpi_benchmark.analysis import (  # noqa: E402
    E2E_METRICS,
    measured,
    values,
    write_query_results,
    write_summary,
)

REPO = Path(__file__).resolve().parents[1]


def rows():
    return [
        {"system": "mpi_ollama", "phase": "warmup", "success": True, "total_ms": 999.0,
         "tool_call_attempts": 1, "valid_tool_call": True},
        {"system": "mpi_ollama", "phase": "measured", "success": True, "total_ms": 10.0,
         "tool_call_attempts": 1, "valid_tool_call": True},
        {"system": "mpi_ollama", "phase": "measured", "success": True, "total_ms": 20.0,
         "tool_call_attempts": 1, "valid_tool_call": True},
        {"system": "mpi_ollama", "phase": "measured", "success": False, "total_ms": 5.0,
         "tool_call_attempts": 1, "valid_tool_call": False},
        {"system": "mpi_selftest", "phase": "measured", "success": True, "total_ms": 1.0,
         "tool_call_attempts": 1, "valid_tool_call": True},
    ]


def test_warmup_rows_are_excluded():
    kept = measured(rows())
    assert all(r["phase"] != "warmup" for r in kept)
    assert 999.0 not in [r["total_ms"] for r in kept]


def test_selftest_rows_are_excluded_from_analysis():
    assert all(r["system"] != "mpi_selftest" for r in measured(rows()))


def test_failed_executions_excluded_from_latency_stats():
    kept = measured(rows())
    assert values(kept, "total_ms") == [10.0, 20.0]
    assert values(kept, "total_ms", successful_only=False) == [10.0, 20.0, 5.0]


def test_summary_csv_shape(tmp_path):
    out = tmp_path / "summary.csv"
    n = write_summary({"mpi_ollama": measured(rows())}, E2E_METRICS, out)
    assert n >= 1
    header = out.read_text().splitlines()[0].split(",")
    for column in ("system", "metric", "n", "mean", "median", "std", "p50",
                   "p90", "p95", "p99", "min", "max"):
        assert column in header


def test_query_results_csv_has_one_row_per_execution(tmp_path):
    out = tmp_path / "query_results.csv"
    kept = measured(rows())
    write_query_results(kept, out)
    assert len(out.read_text().strip().splitlines()) == len(kept) + 1


def test_analysis_runs_on_empty_results_without_inventing_data(tmp_path):
    (tmp_path / "figures").mkdir()
    proc = subprocess.run(
        [sys.executable, "-m", "mcp_mpi_benchmark", "analyze",
         "--results-dir", str(tmp_path)],
        cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0
    assert "NO DATA" in proc.stdout
    summary = (tmp_path / "summary.csv").read_text().strip().splitlines()
    assert len(summary) == 1          # header only, no fabricated rows
