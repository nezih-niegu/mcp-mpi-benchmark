"""Timing derivation, cross-clock guard, statistics, speedup."""
import pytest

from mcp_mpi_benchmark.common.metrics import (
    Timeline,
    describe,
    percentile,
    speedup,
    tokens_per_second,
)


def build_timeline():
    """Synthetic timeline (labelled synthetic; used only to test arithmetic)."""
    tl = Timeline()
    base = 1_000_000_000
    marks = {
        "T0": 0, "T1": 200_000, "T2": 300_000,          # rank 0, +0.0/0.2/0.3 ms
        "T3": 1_000_000, "T4": 51_000_000,              # rank 1
        "T5": 51_200_000,
        "T6": 52_000_000, "T7": 52_100_000,             # rank 2
        "T8": 82_100_000, "T9": 82_200_000,
        "T10": 83_000_000, "T11": 120_000_000,          # rank 1
        "T12": 620_000_000,
    }
    owners = {"T0": 0, "T1": 0, "T2": 0, "T3": 1, "T4": 1, "T5": 1,
              "T6": 2, "T7": 2, "T8": 2, "T9": 2, "T10": 1, "T11": 1, "T12": 1}
    for name, offset in marks.items():
        tl.mark(name, owners[name], base + offset)
    return tl


def test_derived_latencies():
    s = build_timeline().summary(single_node=True)
    assert s["total_ms"] == pytest.approx(620.0)
    assert s["tool_latency_ms"] == pytest.approx(30.0)
    assert s["tool_roundtrip_ms"] == pytest.approx(31.8)
    assert s["ttft_ms"] == pytest.approx(120.0)
    assert s["post_tool_ttft_ms"] == pytest.approx(37.0)
    assert s["generation_ms"] == pytest.approx(500.0)


def test_multi_node_refuses_cross_rank_subtraction():
    s = build_timeline().summary(single_node=False)
    # T0 (rank 0) and T12 (rank 1) live on different clocks
    assert s["total_ms"] is None
    assert s["ttft_ms"] is None
    # same-rank durations remain valid
    assert s["tool_latency_ms"] == pytest.approx(30.0)
    assert s["tool_roundtrip_ms"] == pytest.approx(31.8)


def test_missing_mark_yields_none():
    tl = Timeline()
    tl.mark("T0", 0, 1000)
    assert tl.delta_ms("T0", "T12") is None


def test_accumulators_and_merge():
    tl = Timeline()
    tl.add_serialization(500_000)
    tl.add_communication(250_000)
    remote = Timeline()
    remote.mark("T7", 2, 10)
    remote.add_serialization(100_000)
    tl.merge(remote.to_dict())
    assert tl.serialization_ns == 600_000
    assert tl.marks["T7"] == 10
    assert tl.owners["T7"] == 2
    assert tl.summary()["serialization_ms"] == pytest.approx(0.6)


def test_tokens_per_second():
    assert tokens_per_second(200, 1000.0) == pytest.approx(200.0)
    assert tokens_per_second(0, 1000.0) is None
    assert tokens_per_second(200, 0) is None
    assert tokens_per_second(None, 500.0) is None


def test_percentiles_match_known_values():
    data = list(range(1, 101))
    assert percentile(data, 50) == pytest.approx(50.5)
    assert percentile(data, 90) == pytest.approx(90.1)
    assert percentile(data, 99) == pytest.approx(99.01)
    assert percentile(data, 0) == 1
    assert percentile(data, 100) == 100


def test_percentile_single_value_and_empty():
    assert percentile([7.0], 95) == 7.0
    with pytest.raises(ValueError):
        percentile([], 50)


def test_describe_full_shape():
    s = describe([1.0, 2.0, 3.0, 4.0, 5.0])
    assert s["n"] == 5
    assert s["mean"] == pytest.approx(3.0)
    assert s["median"] == s["p50"] == pytest.approx(3.0)
    assert s["min"] == 1.0 and s["max"] == 5.0
    assert s["std"] == pytest.approx(1.5811, rel=1e-3)
    assert s["ci95_low"] < s["mean"] < s["ci95_high"]
    for key in ("p90", "p95", "p99"):
        assert s[key] is not None


def test_describe_ignores_none_and_nan():
    s = describe([1.0, None, 3.0, float("nan")])
    assert s["n"] == 2


def test_describe_empty_returns_zero_n():
    s = describe([])
    assert s["n"] == 0 and s["median"] is None


def test_describe_single_sample_has_zero_std():
    s = describe([42.0])
    assert s["n"] == 1 and s["std"] == 0.0
    assert s["ci95_low"] == s["ci95_high"] == 42.0


def test_speedup_semantics():
    assert speedup(100.0, 100.0) == pytest.approx(1.0)
    assert speedup(100.0, 50.0) == pytest.approx(2.0)
    assert speedup(90.0, 60.0) == pytest.approx(1.5)
    assert speedup(None, 50.0) is None
    assert speedup(100.0, 0.0) is None
