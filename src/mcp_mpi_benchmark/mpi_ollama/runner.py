"""Entry point for the MPI + Ollama pipeline.

Rank dispatch, environment preflight, barrier placement, and shutdown live
here.  Barriers appear only *before* and *after* the timed phases, never
inside a request (section 3).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from mpi4py import MPI

from ..common.config import Config
from ..common.logging_utils import get_logger, log_event
from ..common.ollama_client import OllamaClient, OllamaError
from . import agent as agent_module
from . import tool_worker as tool_worker_module
from .coordinator import Coordinator
from .protocol import MPITransport

MIN_RANKS = 3


def load_prompts(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    prompts = data["prompts"] if isinstance(data, dict) else data
    if not prompts:
        raise ValueError(f"no prompts found in {path}")
    return prompts


def check_environment(config: Config, *, agent_backend: str = "ollama",
                      tool_backend: str = "local") -> Dict[str, Any]:
    """Preflight for ``--check``; runs on rank 0 only."""
    report: Dict[str, Any] = {"system": "mpi_ollama", "ok": True, "components": {}}

    comm = MPI.COMM_WORLD
    report["components"]["mpi"] = {
        "ok": comm.Get_size() >= MIN_RANKS,
        "library": MPI.Get_library_version().strip().splitlines()[0],
        "ranks": comm.Get_size(),
        "required_ranks": MIN_RANKS,
        "processor": MPI.Get_processor_name(),
    }
    if comm.Get_size() < MIN_RANKS:
        report["ok"] = False
        report["components"]["mpi"]["error"] = (
            f"need at least {MIN_RANKS} ranks; run "
            f"`mpiexec -n 3 python scripts/run_mpi_benchmark.py`")

    if agent_backend == "ollama":
        client = OllamaClient(config.get("ollama.host"), config.get("ollama.model"))
        try:
            report["components"]["ollama"] = {"ok": True, **client.check()}
            report["components"]["ollama"]["native_tool_calling"] = client.supports_tools()
        except OllamaError as exc:
            report["ok"] = False
            report["components"]["ollama"] = {"ok": False, "error": str(exc)}
        finally:
            client.close()
    else:
        report["components"]["ollama"] = {"ok": True, "skipped": "self-test backend"}

    if tool_backend == "local":
        try:
            registry = tool_worker_module.ToolRegistry(backend="local", config=config)
            report["components"]["tool_backend"] = {
                "ok": True, "backend": "local",
                "documents": len(registry._local.documents),  # noqa: SLF001
                "tools": registry.names(),
            }
        except Exception as exc:  # noqa: BLE001
            report["ok"] = False
            report["components"]["tool_backend"] = {"ok": False, "error": str(exc)}
    else:
        from ..mcp_baseline.runner import check_environment as mcp_check
        mcp_report = mcp_check(config)
        report["components"]["tool_backend"] = mcp_report["components"]["mcp_endpoint"]
        report["ok"] = report["ok"] and mcp_report["ok"]

    prompts_path = config.resolve_data("benchmark.prompts", "prompts.json")
    try:
        prompts = load_prompts(prompts_path)
        report["components"]["prompts"] = {"ok": True, "n": len(prompts),
                                           "path": str(prompts_path)}
    except Exception as exc:  # noqa: BLE001
        report["ok"] = False
        report["components"]["prompts"] = {"ok": False, "error": str(exc)}

    return report


def main(config: Config, *, warmup: int, repetitions: int, seed: int,
         agent_backend: str = "ollama", tool_backend: str = "local",
         results_path: Optional[Path] = None) -> int:
    """Run the MPI benchmark.  Called on every rank."""
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if size < MIN_RANKS:
        if rank == 0:
            sys.stderr.write(
                f"ERROR: this benchmark needs at least {MIN_RANKS} MPI ranks "
                f"(got {size}). Use: mpiexec -n 3 python "
                f"scripts/run_mpi_benchmark.py\n")
        return 2

    transport = MPITransport(comm, default_timeout=float(
        config.get("benchmark.timeout_seconds", 120)))
    logger = get_logger("runner", rank, level=config.get("logging.level", "INFO"),
                        log_dir=config.resolve_path("logging.dir"))

    coordinator_rank = int(config.get("mpi.coordinator_rank", 0))
    agent_rank = int(config.get("mpi.agent_rank", 1))
    tool_rank = int(config.get("mpi.tool_rank", 2))

    system_name = "mpi_ollama" if agent_backend == "ollama" else "mpi_selftest"
    if results_path is None:
        results_dir = config.resolve_path("benchmark.results_dir")
        results_path = (results_dir / "raw_results.jsonl" if agent_backend == "ollama"
                        else results_dir / "selftest_results.jsonl")

    # Preflight on rank 0, then broadcast go/no-go so workers never hang
    # waiting for a coordinator that already aborted.
    proceed = True
    if rank == coordinator_rank:
        report = check_environment(config, agent_backend=agent_backend,
                                   tool_backend=tool_backend)
        proceed = report["ok"]
        if not proceed:
            sys.stderr.write("Preflight failed:\n" +
                             json.dumps(report, indent=2) + "\n")
    proceed = comm.bcast(proceed, root=coordinator_rank)
    if not proceed:
        return 3

    comm.Barrier()  # start line: allowed outside the timed path

    exit_code = 0
    try:
        if rank == coordinator_rank:
            coordinator = Coordinator(transport, config, results_path=results_path,
                                      system_name=system_name,
                                      tool_backend=tool_backend,
                                      agent_backend=agent_backend)
            config.snapshot(Path(results_path).parent / "run_config.json")
            coordinator.discover_tools()
            prompts = load_prompts(config.resolve_data("benchmark.prompts", "prompts.json"))
            log_event(logger, "benchmark_start", n_prompts=len(prompts),
                      warmup=warmup, repetitions=repetitions, seed=seed,
                      system=system_name)
            started = time.perf_counter_ns()
            summary = coordinator.run_benchmark(prompts, warmup=warmup,
                                                repetitions=repetitions, seed=seed)
            elapsed_s = (time.perf_counter_ns() - started) / 1e9
            summary["wall_seconds"] = elapsed_s
            log_event(logger, "benchmark_complete", duration_ms=elapsed_s * 1000,
                      n_measured=summary["n_measured"],
                      task_success_rate=summary["task_success_rate"])
            coordinator.shutdown("benchmark_complete")
            _print_summary(summary, system_name, results_path)
        elif rank == agent_rank:
            agent_module.run(transport, config, backend=agent_backend, seed=seed)
        elif rank == tool_rank:
            tool_worker_module.run(transport, config, backend=tool_backend)
        else:
            # Spare ranks stay idle but reachable, so extra tool/agent ranks
            # can be added later without changing the launch command.
            log_event(logger, "idle_rank")
    except KeyboardInterrupt:
        exit_code = 130
        if rank == coordinator_rank:
            log_event(logger, "interrupted_broadcasting_shutdown")
            transport.broadcast_shutdown(range(size), "keyboard_interrupt")
    except Exception as exc:  # noqa: BLE001
        exit_code = 1
        log_event(logger, "fatal_error", error=f"{type(exc).__name__}: {exc}")
        if rank == coordinator_rank:
            transport.broadcast_shutdown(range(size), "fatal_error")
        else:
            raise
    finally:
        transport.drain(0.2)
        try:
            comm.Barrier()  # finish line
        except Exception:  # noqa: BLE001
            pass

    return exit_code


def _print_summary(summary: Dict[str, Any], system: str, results_path: Path) -> None:
    """Rank-0-only stdout summary (outside any benchmark loop)."""
    lines = [
        "",
        f"=== {system} run complete ===",
        f"measured executions : {summary['n_measured']}",
        f"task success rate   : {_pct(summary.get('task_success_rate'))}",
        f"tool call success   : {_pct(summary.get('tool_call_success_rate'))}",
        f"wall time           : {summary.get('wall_seconds', 0):.1f}s",
        f"raw results         : {results_path}",
    ]
    if summary.get("failures"):
        lines.append(f"failures            : {len(summary['failures'])} "
                     f"(first: {summary['failures'][0]})")
    sys.stdout.write("\n".join(lines) + "\n")


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"
