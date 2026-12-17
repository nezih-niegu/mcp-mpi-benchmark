"""Timing instrumentation (T0..T12) and descriptive statistics.

Two independent concerns live here:

1. :class:`Timeline` -- records ``time.perf_counter_ns()`` marks and derives
   the latency metrics required by section 9.
2. :func:`describe` -- the p50/p90/p95/p99 + CI summary required by
   section 13.

Clock discipline (section 10): a :class:`Timeline` belongs to exactly one
rank.  Cross-rank quantities (tool round trip, communication overhead) are
always derived from two marks taken on the *same* rank, never by subtracting
marks captured in different processes.
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

NS_PER_MS = 1_000_000.0

# Canonical instrumentation points from section 9 of the specification.
MARKS = (
    "T0",   # user prompt accepted            (coordinator)
    "T1",   # serialization completed         (coordinator)
    "T2",   # message sent                    (coordinator)
    "T3",   # agent receives message          (agent)
    "T4",   # tool call generated             (agent)
    "T5",   # tool request leaves agent       (agent)
    "T6",   # tool worker receives request    (tool worker)
    "T7",   # tool execution starts           (tool worker)
    "T8",   # tool execution ends             (tool worker)
    "T9",   # result leaves tool worker       (tool worker)
    "T10",  # agent receives result           (agent)
    "T11",  # first output token              (agent)
    "T12",  # generation finished             (agent)
)

MARK_OWNER = {
    "T0": 0, "T1": 0, "T2": 0,
    "T3": 1, "T4": 1, "T5": 1,
    "T6": 2, "T7": 2, "T8": 2, "T9": 2,
    "T10": 1, "T11": 1, "T12": 1,
}


@dataclass
class Timeline:
    """Ordered collection of nanosecond marks plus accumulators."""

    marks: Dict[str, int] = field(default_factory=dict)
    #: rank that produced each mark, for the cross-clock guard
    owners: Dict[str, int] = field(default_factory=dict)
    #: summed serialization (encode+decode) nanoseconds across all hops
    serialization_ns: int = 0
    #: summed pure-transport nanoseconds (send/recv minus serialization)
    communication_ns: int = 0

    def mark(self, name: str, rank: int, value_ns: Optional[int] = None) -> int:
        """Record a mark taken on ``rank``.  Returns the recorded value."""
        value = time.perf_counter_ns() if value_ns is None else value_ns
        self.marks[name] = value
        self.owners[name] = rank
        return value

    def add_serialization(self, ns: int) -> None:
        self.serialization_ns += int(ns)

    def add_communication(self, ns: int) -> None:
        self.communication_ns += int(ns)

    def merge(self, other: Mapping[str, object]) -> None:
        """Fold a remote rank's timeline fragment (dict form) into this one."""
        for name, value in (other.get("marks") or {}).items():  # type: ignore[union-attr]
            self.marks[name] = int(value)
        for name, value in (other.get("owners") or {}).items():  # type: ignore[union-attr]
            self.owners[name] = int(value)
        self.serialization_ns += int(other.get("serialization_ns", 0) or 0)
        self.communication_ns += int(other.get("communication_ns", 0) or 0)

    def to_dict(self) -> Dict[str, object]:
        return {
            "marks": dict(self.marks),
            "owners": dict(self.owners),
            "serialization_ns": self.serialization_ns,
            "communication_ns": self.communication_ns,
        }

    # -- derived quantities ------------------------------------------------
    def delta_ms(self, start: str, end: str, *,
                 same_clock_only: bool = True) -> Optional[float]:
        """``end - start`` in milliseconds, or ``None`` if a mark is absent.

        With ``same_clock_only`` (the default) the subtraction is refused when
        the two marks were taken on different ranks, because ``perf_counter_ns``
        has no common epoch across processes on different hosts.
        """
        if start not in self.marks or end not in self.marks:
            return None
        if same_clock_only:
            a, b = self.owners.get(start), self.owners.get(end)
            if a is not None and b is not None and a != b:
                return None
        return (self.marks[end] - self.marks[start]) / NS_PER_MS

    def summary(self, *, single_node: bool = True) -> Dict[str, Optional[float]]:
        """Derive the metrics of section 9.

        On a single node all ranks share one monotonic clock domain, so
        ``single_node=True`` permits cross-rank subtraction for diagnostics.
        Round-trip metrics (T10-T5) never need that permission.
        """
        cross = not single_node

        def d(a: str, b: str, force: bool = False) -> Optional[float]:
            return self.delta_ms(a, b, same_clock_only=force or cross)

        return {
            # T0 and T12 live on different ranks; on a single node this is the
            # true user-visible latency.  Multi-node runs fall back to the
            # coordinator-side round trip recorded as T0/T12_coord.
            "total_ms": d("T0", "T12") if "T12" in self.marks else None,
            "coordinator_total_ms": self.delta_ms("T0", "T12_coord", same_clock_only=True),
            "tool_latency_ms": self.delta_ms("T7", "T8", same_clock_only=True),
            "tool_roundtrip_ms": self.delta_ms("T5", "T10", same_clock_only=True),
            "ttft_ms": d("T0", "T11"),
            "post_tool_ttft_ms": self.delta_ms("T10", "T11", same_clock_only=True),
            "generation_ms": self.delta_ms("T11", "T12", same_clock_only=True),
            "agent_decision_ms": self.delta_ms("T3", "T4", same_clock_only=True),
            "serialization_ms": self.serialization_ns / NS_PER_MS,
            "communication_ms": self.communication_ns / NS_PER_MS,
        }


def tokens_per_second(generated_tokens: Optional[int],
                      generation_ms: Optional[float]) -> Optional[float]:
    """Generation throughput; ``None`` when either input is missing/zero."""
    if not generated_tokens or not generation_ms or generation_ms <= 0:
        return None
    return generated_tokens / (generation_ms / 1000.0)


_SUMMARY_KEYS = ("mean", "median", "std", "p50", "p90", "p95", "p99",
                 "min", "max", "ci95_low", "ci95_high")


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile (``q`` in [0, 100])."""
    if not values:
        raise ValueError("percentile of empty sequence")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (q / 100.0)
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(ordered[int(pos)])
    return float(ordered[low] + (ordered[high] - ordered[low]) * (pos - low))


def describe(values: Iterable[float]) -> Dict[str, Optional[float]]:
    """Full descriptive summary required by section 13."""
    data: List[float] = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    n = len(data)
    if n == 0:
        return dict.fromkeys(_SUMMARY_KEYS) | {"n": 0}

    mean = statistics.fmean(data)
    median = statistics.median(data)
    std = statistics.stdev(data) if n > 1 else 0.0
    # Normal-approximation CI; with n>=10 measured repetitions this is the
    # convention used in the systems literature.  Reported alongside median
    # and p95 because latency distributions are right-skewed.
    half = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "median": median,
        "std": std,
        "p50": percentile(data, 50),
        "p90": percentile(data, 90),
        "p95": percentile(data, 95),
        "p99": percentile(data, 99),
        "min": min(data),
        "max": max(data),
        "ci95_low": mean - half,
        "ci95_high": mean + half,
    }


def speedup(baseline: Optional[float], candidate: Optional[float]) -> Optional[float]:
    """``baseline / candidate``; ``None`` if either side is missing or zero.

    1.0x = same speed, 2.0x = candidate takes half the baseline time.
    """
    if not baseline or not candidate or candidate <= 0:
        return None
    return baseline / candidate
