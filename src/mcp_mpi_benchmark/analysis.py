"""Statistics, CSV summaries and figures.

Reads whatever raw observations exist and reports on them.  Missing systems
are reported as missing; a figure that has no data is skipped with a note
rather than drawn from nothing.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .common.config import Config  # noqa: E402
from .common.metrics import describe, speedup  # noqa: E402

#: metrics summarised for end-to-end runs
E2E_METRICS = [
    "total_ms", "ttft_ms", "post_tool_ttft_ms", "tool_latency_ms",
    "tool_roundtrip_ms", "interconnect_ms", "serialization_ms",
    "communication_ms", "generation_ms", "tokens_per_second",
]
TRANSPORT_METRICS = ["roundtrip_ms", "communication_ms", "serialization_ms",
                     "encode_ms", "decode_ms"]

#: records with these system names are diagnostics, never benchmark data
EXCLUDED_SYSTEMS = {"mpi_selftest"}

STYLE = {
    "nvidia_mcp": "#76b900",     # NVIDIA green
    "mpi_ollama": "#1f77b4",
    "transport_mpi": "#1f77b4",
    "transport_http": "#d62728",
}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def measured(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop warm-up observations and self-test diagnostics."""
    return [r for r in rows
            if r.get("phase", "measured") != "warmup"
            and r.get("system") not in EXCLUDED_SYSTEMS]


def values(rows: Iterable[Dict[str, Any]], key: str,
           successful_only: bool = True) -> List[float]:
    out = []
    for r in rows:
        if successful_only and not r.get("success", True):
            continue
        v = r.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(float(v))
    return out


# --------------------------------------------------------------------------
# CSV output
# --------------------------------------------------------------------------
SUMMARY_FIELDS = ["system", "metric", "n", "mean", "median", "std", "p50",
                  "p90", "p95", "p99", "min", "max", "ci95_low", "ci95_high"]


def write_summary(rows_by_system: Dict[str, List[Dict[str, Any]]],
                  metrics: List[str], path: Path, extra_rows=None) -> int:
    written = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for system, rows in sorted(rows_by_system.items()):
            for metric in metrics:
                vals = values(rows, metric)
                if not vals:
                    continue
                stats = describe(vals)
                writer.writerow({"system": system, "metric": metric,
                                 **{k: _round(stats.get(k)) for k in SUMMARY_FIELDS[2:]}})
                written += 1
        for row in extra_rows or []:
            writer.writerow(row)
            written += 1
    return written


QUERY_FIELDS = ["system", "experiment", "query_id", "category", "difficulty",
                "iteration", "phase", "model", "agent_backend", "tool_backend",
                "success", "valid_tool_call", "native_tool_call",
                "tool_call_attempts", "tool_errors", "json_parse_errors",
                "timeouts", "final_answer_generated", "total_ms", "ttft_ms",
                "post_tool_ttft_ms", "tool_latency_ms", "tool_roundtrip_ms",
                "interconnect_ms", "serialization_ms", "communication_ms",
                "generation_ms", "generated_tokens", "token_counts_exact",
                "tokens_per_second", "error"]


def write_query_results(rows: List[Dict[str, Any]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=QUERY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _round(row.get(k)) for k in QUERY_FIELDS})
    return len(rows)


TRANSPORT_FIELDS = ["transport", "payload_bytes", "metric", "n", "mean", "median",
                    "std", "p50", "p90", "p95", "p99", "min", "max",
                    "ci95_low", "ci95_high"]


def write_transport_summary(rows: List[Dict[str, Any]], path: Path) -> int:
    grouped: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r.get("transport"), r.get("payload_bytes"))].append(r)
    written = 0
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=TRANSPORT_FIELDS)
        writer.writeheader()
        ordered = sorted(grouped.items(),
                         key=lambda kv: (kv[0][1] or 0, kv[0][0] or ""))
        for (transport, size), group in ordered:
            for metric in TRANSPORT_METRICS:
                vals = values(group, metric)
                if not vals:
                    continue
                stats = describe(vals)
                writer.writerow({"transport": transport, "payload_bytes": size,
                                 "metric": metric,
                                 **{k: _round(stats.get(k)) for k in TRANSPORT_FIELDS[3:]}})
                written += 1
    return written


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    return value


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _save(fig, figures_dir: Path, name: str, created: List[str]) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = figures_dir / f"{name}.{ext}"
        fig.savefig(out, dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    created.append(f"{name}.png/.pdf")


def boxplot(rows_by_system: Dict[str, List[Dict[str, Any]]], metric: str,
            title: str, ylabel: str, figures_dir: Path, name: str,
            created: List[str], skipped: List[str], log: bool = False) -> None:
    data, labels, colors = [], [], []
    for system, rows in sorted(rows_by_system.items()):
        vals = values(rows, metric)
        if vals:
            data.append(vals)
            labels.append(f"{system}\n(n={len(vals)})")
            colors.append(STYLE.get(system, "#7f7f7f"))
    if not data:
        skipped.append(f"{name}: no observations for {metric}")
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bp = ax.boxplot(data, patch_artist=True, showfliers=True, widths=0.5,
                    medianprops={"color": "black", "linewidth": 1.6},
                    flierprops={"marker": ".", "markersize": 3, "alpha": 0.4})
    for patch, color in zip(bp["boxes"], colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    ax.set_axisbelow(True)
    _save(fig, figures_dir, name, created)


def success_rate_figure(rows_by_system: Dict[str, List[Dict[str, Any]]],
                        figures_dir: Path, created: List[str],
                        skipped: List[str]) -> None:
    systems, task_rates, tool_rates = [], [], []
    for system, rows in sorted(rows_by_system.items()):
        if not rows:
            continue
        systems.append(system)
        task_rates.append(100.0 * sum(1 for r in rows if r.get("success")) / len(rows))
        attempts = sum(r.get("tool_call_attempts", 0) or 0 for r in rows)
        valid = sum(1 for r in rows if r.get("valid_tool_call"))
        tool_rates.append(100.0 * valid / attempts if attempts else 0.0)
    if not systems:
        skipped.append("success_rate: no end-to-end observations")
        return

    x = range(len(systems))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([i - width / 2 for i in x], task_rates, width, label="Task success rate",
           color="#1f77b4", alpha=0.85)
    ax.bar([i + width / 2 for i in x], tool_rates, width, label="Tool call success rate",
           color="#76b900", alpha=0.85)
    for i, (t, c) in enumerate(zip(task_rates, tool_rates, strict=True)):
        ax.text(i - width / 2, t + 1, f"{t:.1f}%", ha="center", fontsize=9)
        ax.text(i + width / 2, c + 1, f"{c:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(systems)
    ax.set_ylim(0, 108)
    ax.set_ylabel("percent")
    ax.set_title("Reliability by system (measured executions only)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    ax.set_axisbelow(True)
    _save(fig, figures_dir, "success_rate", created)


def payload_scaling_figure(rows: List[Dict[str, Any]], figures_dir: Path,
                           created: List[str], skipped: List[str]) -> None:
    if not rows:
        skipped.append("payload_scaling: no transport observations")
        return
    grouped: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[r["transport"]][int(r["payload_bytes"])].append(float(r["roundtrip_ms"]))

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for transport, by_size in sorted(grouped.items()):
        sizes = sorted(by_size)
        medians = [describe(by_size[s])["median"] for s in sizes]
        p95s = [describe(by_size[s])["p95"] for s in sizes]
        color = STYLE.get(f"transport_{transport}", None)
        ax.plot(sizes, medians, marker="o", label=f"{transport} (median)", color=color)
        ax.fill_between(sizes, medians, p95s, alpha=0.15, color=color,
                        label=f"{transport} (median..p95)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1024, 10240, 102400, 1048576])
    ax.set_xticklabels(["1 KiB", "10 KiB", "100 KiB", "1 MiB"])
    ax.set_xlabel("payload size")
    ax.set_ylabel("round-trip latency (ms)")
    ax.set_title("Transport microbenchmark: payload size vs round-trip latency")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, linestyle=":", which="both")
    ax.set_axisbelow(True)
    _save(fig, figures_dir, "payload_scaling", created)


def latency_breakdown_figure(rows_by_system: Dict[str, List[Dict[str, Any]]],
                             transport_rows: List[Dict[str, Any]],
                             figures_dir: Path, created: List[str],
                             skipped: List[str]) -> None:
    """Stacked composition of median latency.

    Uses end-to-end data when present; otherwise falls back to the transport
    experiment so the figure still describes real measurements.
    """
    components = [("serialization_ms", "JSON serialization", "#ff7f0e"),
                  ("communication_ms", "transport", "#1f77b4"),
                  ("tool_latency_ms", "tool execution", "#76b900"),
                  ("generation_ms", "model generation", "#9467bd")]
    labels, stacks, title = [], [], "Median latency breakdown (end-to-end)"

    for system, rows in sorted(rows_by_system.items()):
        if not rows:
            continue
        parts = []
        for key, _, _ in components:
            vals = values(rows, key)
            parts.append(describe(vals)["median"] if vals else 0.0)
        if any(parts):
            labels.append(system)
            stacks.append(parts)

    if not stacks and transport_rows:
        title = "Median latency breakdown (transport microbenchmark)"
        components = [("serialization_ms", "JSON serialization", "#ff7f0e"),
                      ("communication_ms", "transport", "#1f77b4")]
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in transport_rows:
            grouped[f"{r['transport']} {_human(int(r['payload_bytes']))}"].append(r)
        for label, group in sorted(grouped.items(),
                                   key=lambda kv: (int(kv[1][0]["payload_bytes"]), kv[0])):
            parts = [describe(values(group, key))["median"] or 0.0
                     for key, _, _ in components]
            labels.append(label)
            stacks.append(parts)

    if not stacks:
        skipped.append("latency_breakdown: no observations")
        return

    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.1), 5))
    bottoms = [0.0] * len(labels)
    for idx, (_, name, color) in enumerate(components):
        heights = [s[idx] for s in stacks]
        ax.bar(labels, heights, bottom=bottoms, label=name, color=color, alpha=0.9)
        bottoms = [b + h for b, h in zip(bottoms, heights, strict=True)]
    ax.set_ylabel("median latency (ms)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    ax.set_axisbelow(True)
    if len(labels) > 4:
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    _save(fig, figures_dir, "latency_breakdown", created)


def transport_boxplot(rows: List[Dict[str, Any]], figures_dir: Path,
                      created: List[str], skipped: List[str]) -> None:
    if not rows:
        skipped.append("interconnect_latency_boxplot: no transport observations")
        return
    grouped: Dict[tuple, List[float]] = defaultdict(list)
    for r in rows:
        grouped[(int(r["payload_bytes"]), r["transport"])].append(float(r["communication_ms"]))
    keys = sorted(grouped)
    fig, ax = plt.subplots(figsize=(max(7, len(keys) * 0.9), 4.8))
    bp = ax.boxplot([grouped[k] for k in keys], patch_artist=True, widths=0.55,
                    medianprops={"color": "black", "linewidth": 1.4},
                    flierprops={"marker": ".", "markersize": 2, "alpha": 0.3})
    for patch, (_, transport) in zip(bp["boxes"], keys, strict=True):
        patch.set_facecolor(STYLE.get(f"transport_{transport}", "#7f7f7f"))
        patch.set_alpha(0.65)
    ax.set_xticklabels([f"{_human(s)}\n{t}" for s, t in keys], fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("wire latency (ms, log scale)")
    ax.set_title("Interconnect latency: MPI vs local HTTP, JSON payloads")
    ax.grid(axis="y", alpha=0.3, linestyle=":", which="both")
    ax.set_axisbelow(True)
    _save(fig, figures_dir, "interconnect_latency_boxplot", created)


def _human(n: int) -> str:
    if n >= 1048576:
        return f"{n // 1048576} MiB"
    if n >= 1024:
        return f"{n // 1024} KiB"
    return f"{n} B"


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def build_report(e2e_by_system, transport_rows, created, skipped, paths) -> str:
    lines = ["", "=" * 72, "BENCHMARK ANALYSIS", "=" * 72]

    if e2e_by_system:
        lines.append("\n-- Experiment A: end-to-end systems --")
        for system, rows in sorted(e2e_by_system.items()):
            n_ok = sum(1 for r in rows if r.get("success"))
            attempts = sum(r.get("tool_call_attempts", 0) or 0 for r in rows)
            valid = sum(1 for r in rows if r.get("valid_tool_call"))
            lines.append(f"\n  {system}: n={len(rows)}  "
                         f"task_success={100.0 * n_ok / len(rows):.1f}%  "
                         f"tool_call_success="
                         f"{(100.0 * valid / attempts) if attempts else float('nan'):.1f}%")
            for metric in E2E_METRICS:
                vals = values(rows, metric)
                if not vals:
                    continue
                s = describe(vals)
                lines.append(f"    {metric:<20} n={s['n']:<5} median={s['median']:.3f} "
                             f"p95={s['p95']:.3f} p99={s['p99']:.3f} "
                             f"mean={s['mean']:.3f} (95% CI "
                             f"{s['ci95_low']:.3f}..{s['ci95_high']:.3f})")
        if len(e2e_by_system) >= 2 and "nvidia_mcp" in e2e_by_system \
                and "mpi_ollama" in e2e_by_system:
            lines.append("\n  Speedup (nvidia_mcp / mpi_ollama), successful runs only:")
            for metric in ("total_ms", "ttft_ms", "tool_latency_ms"):
                base = describe(values(e2e_by_system["nvidia_mcp"], metric))["median"]
                cand = describe(values(e2e_by_system["mpi_ollama"], metric))["median"]
                sp = speedup(base, cand)
                if sp:
                    lines.append(f"    {metric:<20} {sp:.2f}x")
    else:
        lines.append("\n-- Experiment A: end-to-end systems --\n  NO DATA. "
                     "Neither pipeline has produced measured results yet.")

    if transport_rows:
        lines.append("\n-- Experiment B: transport microbenchmark --")
        env = transport_rows[0].get("env", {})
        lines.append(f"  host={env.get('host')} cpus={env.get('cpu_count')} "
                     f"ranks={env.get('n_ranks')} "
                     f"oversubscribed={env.get('oversubscribed')}")
        lines.append(f"  {'payload':>9} {'transport':>10} {'n':>5} {'p50 ms':>9} "
                     f"{'p95 ms':>9} {'p99 ms':>9}")
        grouped: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
        for r in transport_rows:
            grouped[(int(r["payload_bytes"]), r["transport"])].append(r)
        for (size, transport), group in sorted(grouped.items()):
            s = describe(values(group, "roundtrip_ms"))
            lines.append(f"  {_human(size):>9} {transport:>10} {s['n']:>5} "
                         f"{s['median']:>9.4f} {s['p95']:>9.4f} {s['p99']:>9.4f}")
        lines.append("\n  Speedup (HTTP round trip / MPI round trip), by payload:")
        sizes = sorted({int(r["payload_bytes"]) for r in transport_rows})
        for size in sizes:
            http = describe(values(grouped.get((size, "http"), []), "roundtrip_ms"))["median"]
            mpi = describe(values(grouped.get((size, "mpi"), []), "roundtrip_ms"))["median"]
            sp = speedup(http, mpi)
            if sp:
                lines.append(f"    {_human(size):>9}  {sp:.2f}x")
        if env.get("oversubscribed"):
            lines.append("\n  CAVEAT: this host ran more MPI ranks than CPU cores, so "
                         "\n  MPI round trips include context-switch time. Re-run on a "
                         "\n  node with >= 3 cores before quoting these numbers.")
    else:
        lines.append("\n-- Experiment B: transport microbenchmark --\n  NO DATA.")

    lines.append("\n-- Outputs --")
    for label, path in paths.items():
        lines.append(f"  {label:<22} {path}")
    if created:
        lines.append(f"  figures written        {len(created)}: {', '.join(created)}")
    for note in skipped:
        lines.append(f"  SKIPPED                {note}")
    lines.append("")
    return "\n".join(lines)


def run_analysis(config: Config, results_dir: Optional[Path] = None) -> str:
    """Produce every CSV and figure, return the printable report."""
    results_dir = Path(results_dir) if results_dir else \
        config.resolve_path("benchmark.results_dir")
    figures_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)

    e2e_rows = measured(read_jsonl(results_dir / "raw_results.jsonl"))
    transport_rows = measured(read_jsonl(results_dir / "transport_results.jsonl"))

    e2e_by_system: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in e2e_rows:
        e2e_by_system[row.get("system", "unknown")].append(row)

    created: List[str] = []
    skipped: List[str] = []

    boxplot(e2e_by_system, "total_ms", "End-to-end latency", "ms",
            figures_dir, "total_latency_boxplot", created, skipped)
    boxplot(e2e_by_system, "ttft_ms", "Time to first token", "ms",
            figures_dir, "ttft_boxplot", created, skipped)
    boxplot(e2e_by_system, "tool_latency_ms", "Tool execution latency", "ms",
            figures_dir, "tool_latency_boxplot", created, skipped)
    boxplot(e2e_by_system, "tokens_per_second", "Generation throughput",
            "tokens/s", figures_dir, "tokens_per_second_boxplot", created, skipped)
    success_rate_figure(e2e_by_system, figures_dir, created, skipped)
    transport_boxplot(transport_rows, figures_dir, created, skipped)
    payload_scaling_figure(transport_rows, figures_dir, created, skipped)
    latency_breakdown_figure(e2e_by_system, transport_rows, figures_dir,
                             created, skipped)

    summary_path = results_dir / "summary.csv"
    query_path = results_dir / "query_results.csv"
    transport_summary_path = results_dir / "transport_summary.csv"

    write_summary(e2e_by_system, E2E_METRICS, summary_path)
    write_query_results(e2e_rows, query_path)
    write_transport_summary(transport_rows, transport_summary_path)

    paths = {
        "summary.csv": summary_path,
        "query_results.csv": query_path,
        "transport_summary.csv": transport_summary_path,
        "figures/": figures_dir,
    }
    report = build_report(e2e_by_system, transport_rows, created, skipped, paths)
    (results_dir / "analysis_report.txt").write_text(report, encoding="utf-8")
    return report
