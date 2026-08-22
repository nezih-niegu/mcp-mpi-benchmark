"""Command line interface.

One design decision deserves explanation. The MPI half of this benchmark has
to run under ``mpiexec``, but ``mpiexec -n 3 uv run ...`` starts three
independent uv processes that each try to resolve and sync the environment,
which races on the lock and is slow. So the ``mpi``, ``transport`` and
``selftest`` commands detect that they are *not* already inside an MPI job and
re-exec themselves through ``mpiexec`` using the interpreter uv already
selected (``sys.executable``). The user types one command; the launcher detail
stays here.

``--no-launch`` opts out, for anyone who wants to drive ``mpiexec`` themselves
(a scheduler, a multi-node host file, a debugger).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import typer

from .common.config import Config, load_config

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Benchmark MPI as middleware for MCP-like agent/tool communication.",
)

#: set on the re-exec'd children so they know not to launch again
_INSIDE_MPI_ENV = "MCP_MPI_BENCH_LAUNCHED"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _config(config_path: Optional[Path], **overrides) -> Config:
    cfg = load_config(config_path)
    for dotted, value in overrides.items():
        cfg.override(dotted.replace("__", "."), value)
    return cfg


def _in_mpi_job() -> bool:
    """True when this process was started by an MPI launcher."""
    if os.environ.get(_INSIDE_MPI_ENV):
        return True
    markers = ("PMI_RANK", "PMI_SIZE", "OMPI_COMM_WORLD_RANK",
               "PMIX_RANK", "MPI_LOCALRANKID", "SLURM_PROCID")
    return any(m in os.environ for m in markers)


def _relaunch_under_mpiexec(nranks: int, argv: List[str]) -> int:
    """Re-exec this command under ``mpiexec`` with uv's interpreter."""
    mpiexec = os.environ.get("MPIEXEC") or shutil.which("mpiexec") or \
        shutil.which("mpirun")
    if not mpiexec:
        typer.secho(
            "No MPI launcher found on PATH.\n"
            "  uv add mpich          # PyPI wheel, provides libmpi + mpiexec\n"
            "  # or: apt install mpich / brew install mpich",
            fg=typer.colors.RED, err=True)
        raise typer.Exit(2)

    env = dict(os.environ, **{_INSIDE_MPI_ENV: "1"})
    cmd = [mpiexec, "-n", str(nranks), sys.executable, "-m",
           "mcp_mpi_benchmark", *argv, "--no-launch"]
    return subprocess.call(cmd, env=env)


def _warn_oversubscribed(nranks: int) -> None:
    cpus = os.cpu_count() or 1
    if nranks > cpus:
        typer.secho(
            f"WARNING: {nranks} MPI ranks on {cpus} CPU core(s). Small-message "
            f"MPI latency will be bounded by the scheduler, not the "
            f"interconnect. See the README caveats before quoting results.",
            fg=typer.colors.YELLOW, err=True)


def _report(payload: dict) -> None:
    typer.echo(json.dumps(payload, indent=2, default=str))


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
@app.command()
def check(
    config: Optional[Path] = typer.Option(None, "--config", help="benchmark.yaml"),
    nranks: int = typer.Option(3, "--nranks", "-n", help="MPI ranks to verify"),
    model: Optional[str] = typer.Option(None, "--model", help="override ollama.model"),
    no_launch: bool = typer.Option(False, "--no-launch", hidden=True),
) -> None:
    """Verify every external dependency. Runs no benchmark, writes no results."""
    cfg = _config(config, ollama__model=model)

    typer.secho("== NVIDIA CUDA MCP ==", bold=True)
    from .mcp_baseline.runner import check_environment as mcp_check
    mcp_report = mcp_check(cfg)
    _report(mcp_report)

    typer.secho("\n== MPI + Ollama ==", bold=True)
    if not _in_mpi_job() and not no_launch:
        code = _relaunch_under_mpiexec(nranks, ["check"])
        raise typer.Exit(0 if (code == 0 and mcp_report["ok"]) else 1)

    from mpi4py import MPI

    from .mpi_ollama.runner import check_environment as mpi_check

    ok = True
    if MPI.COMM_WORLD.Get_rank() == 0:
        mpi_report = mpi_check(cfg, agent_backend="ollama",
                               tool_backend=cfg.get("tools.backend", "local"))
        _report(mpi_report)
        ok = bool(mpi_report["ok"])
    # Every rank reaches the barrier, including on the failure path: an early
    # exit on rank 0 would leave the workers blocked until the launcher kills
    # them, which reads as a crash rather than a missing dependency.
    ok = MPI.COMM_WORLD.bcast(ok, root=0)
    MPI.COMM_WORLD.Barrier()
    if not (ok and mcp_report["ok"]):
        typer.secho("\nDependency check FAILED. Nothing was run and no numbers "
                    "were produced.", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)


@app.command()
def mcp(
    warmup: int = typer.Option(2, "--warmup"),
    repetitions: int = typer.Option(10, "--repetitions"),
    seed: int = typer.Option(42, "--seed"),
    config: Optional[Path] = typer.Option(None, "--config"),
    url: Optional[str] = typer.Option(None, "--url", help="override the MCP endpoint"),
    tool: Optional[str] = typer.Option(None, "--tool", help="force an MCP tool name"),
    generate: bool = typer.Option(
        False, "--generate",
        help="feed MCP results to the local Ollama model so this pipeline also "
             "ends in generation (fairer Experiment A)"),
    results: Optional[Path] = typer.Option(None, "--results"),
) -> None:
    """Experiment A, baseline half: the hosted NVIDIA CUDA MCP pipeline."""
    cfg = _config(config, nvidia_mcp__url=url, benchmark__warmup=warmup,
                  benchmark__repetitions=repetitions, benchmark__seed=seed)
    from .mcp_baseline.client import MCPError
    from .mcp_baseline.runner import run_benchmark

    try:
        summary = run_benchmark(cfg, warmup=warmup, repetitions=repetitions,
                                seed=seed, generate=generate,
                                results_path=results, tool_name=tool)
    except MCPError as exc:
        typer.secho(f"\nMCP baseline aborted: {exc}", fg=typer.colors.RED, err=True)
        if exc.hint:
            typer.secho(f"hint: {exc.hint}", fg=typer.colors.YELLOW, err=True)
        typer.secho("No results were written; nothing was fabricated.", err=True)
        raise typer.Exit(1) from exc

    typer.echo("\n=== nvidia_mcp run complete ===")
    _report(summary)


@app.command()
def mpi(
    warmup: int = typer.Option(2, "--warmup"),
    repetitions: int = typer.Option(10, "--repetitions"),
    seed: int = typer.Option(42, "--seed"),
    nranks: int = typer.Option(3, "--nranks", "-n"),
    config: Optional[Path] = typer.Option(None, "--config"),
    model: Optional[str] = typer.Option(None, "--model"),
    tool_backend: Optional[str] = typer.Option(
        None, "--tool-backend", help="local | nvidia_mcp"),
    self_test: bool = typer.Option(
        False, "--self-test",
        help="run the pipeline with an inference-free agent (no Ollama needed)"),
    results: Optional[Path] = typer.Option(None, "--results"),
    no_launch: bool = typer.Option(
        False, "--no-launch",
        help="assume mpiexec already started this process"),
) -> None:
    """Experiment A, MPI half: coordinator + Ollama agent + CUDA tool worker."""
    if not _in_mpi_job() and not no_launch:
        _warn_oversubscribed(nranks)
        argv = ["mpi", "--warmup", str(warmup), "--repetitions", str(repetitions),
                "--seed", str(seed)]
        if config:
            argv += ["--config", str(config)]
        if model:
            argv += ["--model", model]
        if tool_backend:
            argv += ["--tool-backend", tool_backend]
        if self_test:
            argv += ["--self-test"]
        if results:
            argv += ["--results", str(results)]
        raise typer.Exit(_relaunch_under_mpiexec(nranks, argv))

    cfg = _config(config, ollama__model=model, tools__backend=tool_backend,
                  benchmark__warmup=warmup, benchmark__repetitions=repetitions,
                  benchmark__seed=seed)
    from .mpi_ollama.runner import main as run_main

    raise typer.Exit(run_main(
        cfg, warmup=warmup, repetitions=repetitions, seed=seed,
        agent_backend="echo" if self_test else "ollama",
        tool_backend=cfg.get("tools.backend", "local"),
        results_path=results,
    ))


@app.command()
def transport(
    repetitions: Optional[int] = typer.Option(None, "--repetitions"),
    warmup: Optional[int] = typer.Option(None, "--warmup"),
    nranks: int = typer.Option(3, "--nranks", "-n"),
    sizes: Optional[List[int]] = typer.Option(
        None, "--size", help="payload size in bytes; repeat for several"),
    config: Optional[Path] = typer.Option(None, "--config"),
    results: Optional[Path] = typer.Option(None, "--results"),
    no_launch: bool = typer.Option(False, "--no-launch"),
) -> None:
    """Experiment B: transport microbenchmark, MPI vs local HTTP/JSON-RPC."""
    if not _in_mpi_job() and not no_launch:
        _warn_oversubscribed(nranks)
        argv = ["transport"]
        for flag, value in (("--repetitions", repetitions), ("--warmup", warmup),
                            ("--config", config), ("--results", results)):
            if value is not None:
                argv += [flag, str(value)]
        for size in sizes or []:
            argv += ["--size", str(size)]
        raise typer.Exit(_relaunch_under_mpiexec(nranks, argv))

    cfg = _config(config)
    from mpi4py import MPI

    from .transport_benchmark.benchmark import run

    summary = run(cfg, repetitions=repetitions, warmup=warmup,
                  results_path=results, sizes=list(sizes) if sizes else None)

    if MPI.COMM_WORLD.Get_rank() != int(cfg.get("mpi.coordinator_rank", 0)):
        return
    env = summary["env"]
    typer.echo("\n=== transport microbenchmark complete ===")
    typer.echo(f"host={env['host']} cpus={env['cpu_count']} "
               f"ranks={env['n_ranks']} oversubscribed={env['oversubscribed']}")
    typer.echo(f"{env['mpi_library']}\n")
    typer.echo(f"{'payload':>10} {'MPI p50':>11} {'MPI p95':>11} "
               f"{'HTTP p50':>11} {'HTTP p95':>11} {'speedup':>9}")
    for size, stats in summary["sizes"].items():
        typer.echo(f"{_human(int(size)):>10} {stats['mpi']['median']:>9.4f}ms "
                   f"{stats['mpi']['p95']:>9.4f}ms {stats['http']['median']:>9.4f}ms "
                   f"{stats['http']['p95']:>9.4f}ms "
                   f"{(stats['speedup_median'] or 0):>8.2f}x")
    typer.echo(f"\nraw: {summary['results_path']}")
    if env["oversubscribed"]:
        typer.secho(
            "\nWARNING: more MPI ranks than CPU cores. Round-trip latency here "
            "includes context-switch time and is a lower bound on achievable "
            "performance, not a hardware measurement.",
            fg=typer.colors.YELLOW, err=True)


@app.command()
def selftest(
    nranks: int = typer.Option(3, "--nranks", "-n"),
    repetitions: int = typer.Option(1, "--repetitions"),
    config: Optional[Path] = typer.Option(None, "--config"),
    results: Optional[Path] = typer.Option(None, "--results"),
    no_launch: bool = typer.Option(False, "--no-launch"),
) -> None:
    """Exercise the three-rank message flow without Ollama."""
    ctx_argv = ["mpi", "--self-test", "--warmup", "0",
                "--repetitions", str(repetitions)]
    if not _in_mpi_job() and not no_launch:
        if config:
            ctx_argv += ["--config", str(config)]
        if results:
            ctx_argv += ["--results", str(results)]
        raise typer.Exit(_relaunch_under_mpiexec(nranks, ctx_argv))
    mpi(warmup=0, repetitions=repetitions, seed=42, nranks=nranks, config=config,
        model=None, tool_backend=None, self_test=True, results=results,
        no_launch=True)


@app.command()
def analyze(
    config: Optional[Path] = typer.Option(None, "--config"),
    results_dir: Optional[Path] = typer.Option(None, "--results-dir"),
) -> None:
    """Statistics, CSV summaries and publication figures."""
    from .analysis import run_analysis

    typer.echo(run_analysis(_config(config), results_dir))


@app.command()
def benchmark(
    warmup: int = typer.Option(2, "--warmup"),
    repetitions: int = typer.Option(10, "--repetitions"),
    nranks: int = typer.Option(3, "--nranks", "-n"),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Run the complete experiment: A, B, then analysis.

    A missing external service is reported and the run continues, so
    Experiment B still produces results on a machine with no network.
    """
    base = [sys.executable, "-m", "mcp_mpi_benchmark"]
    common = ["--config", str(config)] if config else []

    for label, argv in (
        ("Experiment B (transport)", ["transport", "--nranks", str(nranks)]),
        ("Experiment A (NVIDIA MCP)", ["mcp", "--warmup", str(warmup),
                                       "--repetitions", str(repetitions)]),
        ("Experiment A (MPI + Ollama)", ["mpi", "--nranks", str(nranks),
                                         "--warmup", str(warmup),
                                         "--repetitions", str(repetitions)]),
    ):
        typer.secho(f"\n### {label}", bold=True)
        code = subprocess.call(base + argv + common)
        if code != 0:
            typer.secho(f"  {label} did not complete (exit {code}); continuing.",
                        fg=typer.colors.YELLOW, err=True)

    typer.secho("\n### Analysis", bold=True)
    raise typer.Exit(subprocess.call(base + ["analyze"] + common))


def _human(n: int) -> str:
    if n >= 1048576:
        return f"{n // 1048576}MiB"
    if n >= 1024:
        return f"{n // 1024}KiB"
    return f"{n}B"


def main() -> None:
    """Entry point declared in [project.scripts]."""
    app()


if __name__ == "__main__":
    main()
