"""Experiment A, baseline half: the hosted NVIDIA CUDA MCP pipeline.

Connection setup and tool discovery happen once and are recorded as their own
metrics; per-query latency covers only ``tools/call`` (plus optional local
generation).  Nothing here fabricates a measurement: if the endpoint is
unreachable or unauthenticated the run aborts with a dependency report.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..common.config import Config
from ..common.logging_utils import JsonlWriter, get_logger, log_event
from ..common.metrics import NS_PER_MS, tokens_per_second
from ..common.ollama_client import OllamaClient, OllamaError
from .client import MCPError, MCPStreamableHTTPClient

SYSTEM_NAME = "nvidia_mcp"


def load_prompts(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    prompts = data["prompts"] if isinstance(data, dict) else data
    if not prompts:
        raise ValueError(f"no prompts found in {path}")
    return prompts


def build_schedule(prompts: List[Dict[str, Any]], repetitions: int, seed: int
                   ) -> List[List[Dict[str, Any]]]:
    """Deterministically reshuffle query order for every repetition."""
    rng = random.Random(seed)
    schedule = []
    for _ in range(repetitions):
        order = list(prompts)
        rng.shuffle(order)
        schedule.append(order)
    return schedule


def check_environment(config: Config, *, require_generation: bool = False) -> Dict[str, Any]:
    """Preflight for ``--check``.  Returns a report; never raises for a
    missing external service (the caller decides how to present it)."""
    report: Dict[str, Any] = {"system": SYSTEM_NAME, "ok": True, "components": {}}

    url = config.get("nvidia_mcp.url")
    client = MCPStreamableHTTPClient(
        url,
        protocol_version=config.get("nvidia_mcp.protocol_version"),
        timeout=float(config.get("nvidia_mcp.timeout_seconds", 60)),
    )
    try:
        client.connect()
        tools = client.list_tools()
        report["components"]["mcp_endpoint"] = {
            "ok": True,
            "url": url,
            "transport": client.transport,
            "server_info": client.server_info,
            "capabilities": sorted(client.capabilities.keys()),
            "connection_setup_ms": client.connection_setup_ms,
            "tool_discovery_ms": client.tool_discovery_ms,
            "tools": [t.name for t in tools],
        }
    except MCPError as exc:
        report["ok"] = False
        report["components"]["mcp_endpoint"] = {
            "ok": False, "url": url, "error": str(exc),
            "status_code": exc.status_code, "hint": exc.hint,
        }
    finally:
        client.close()

    if require_generation:
        ollama = OllamaClient(config.get("ollama.host"), config.get("ollama.model"))
        try:
            report["components"]["ollama"] = {"ok": True, **ollama.check()}
        except OllamaError as exc:
            report["ok"] = False
            report["components"]["ollama"] = {"ok": False, "error": str(exc)}
        finally:
            ollama.close()

    return report


def run_benchmark(config: Config, *, warmup: int, repetitions: int, seed: int,
                  generate: bool = False, results_path: Optional[Path] = None,
                  tool_name: Optional[str] = None) -> Dict[str, Any]:
    """Execute the MCP baseline over the prompt dataset."""
    logger = get_logger("mcp_baseline", 0, level=config.get("logging.level", "INFO"),
                        log_dir=config.resolve_path("logging.dir"))
    prompts = load_prompts(config.resolve_data("benchmark.prompts", "prompts.json"))
    results_path = results_path or (config.resolve_path("benchmark.results_dir") /
                                    "raw_results.jsonl")

    client = MCPStreamableHTTPClient(
        config.get("nvidia_mcp.url"),
        protocol_version=config.get("nvidia_mcp.protocol_version"),
        timeout=float(config.get("nvidia_mcp.timeout_seconds", 60)),
    )
    client.connect()
    log_event(logger, "mcp_connected", duration_ms=client.connection_setup_ms,
              transport=client.transport,
              server=(client.server_info or {}).get("name"))
    tools = client.list_tools()
    log_event(logger, "mcp_tools_discovered", duration_ms=client.tool_discovery_ms,
              n_tools=len(tools))
    if not tools:
        client.close()
        raise MCPError("server advertised no tools; cannot benchmark tool calls")

    tool = client.pick_search_tool(tool_name)
    arg_name = client.guess_query_argument(tool)
    log_event(logger, "tool_selected", tool=tool.name, argument=arg_name)

    ollama: Optional[OllamaClient] = None
    if generate:
        ollama = OllamaClient(config.get("ollama.host"), config.get("ollama.model"),
                              timeout=float(config.get("benchmark.timeout_seconds", 120)),
                              temperature=float(config.get("ollama.temperature", 0.0)),
                              num_predict=int(config.get("ollama.num_predict", 512)),
                              seed=seed)
        ollama.check()

    setup = {
        "connection_setup_ms": client.connection_setup_ms,
        "tool_discovery_ms": client.tool_discovery_ms,
        "transport": client.transport,
        "tool": tool.name,
        "server_info": client.server_info,
        "n_tools": len(tools),
    }

    records: List[Dict[str, Any]] = []
    schedule = build_schedule(prompts, warmup + repetitions, seed)

    with JsonlWriter(results_path) as sink:
        for iteration, order in enumerate(schedule):
            phase = "warmup" if iteration < warmup else "measured"
            for query in order:
                record = _run_single(client, tool, arg_name, query, ollama, config)
                record.update({
                    "system": SYSTEM_NAME,
                    "experiment": "end_to_end",
                    "iteration": iteration - warmup,
                    "phase": phase,
                    "seed": seed,
                    "wall_clock": time.time(),
                    "connection_setup_ms": client.connection_setup_ms,
                    "tool_discovery_ms": client.tool_discovery_ms,
                    "mcp_tool": tool.name,
                })
                sink.write(record)
                if phase == "measured":
                    records.append(record)
                log_event(logger, "query_complete", query=query["id"],
                          duration_ms=record.get("total_ms"),
                          phase=phase, success=record.get("success"))

    client.close()
    if ollama:
        ollama.close()

    return {"setup": setup, "n_measured": len(records), "results_path": str(results_path)}


def _run_single(client: MCPStreamableHTTPClient, tool, arg_name: str,
                query: Dict[str, Any], ollama: Optional[OllamaClient],
                config: Config) -> Dict[str, Any]:
    """One measured MCP query (tool call, optionally + local generation)."""
    t0 = time.perf_counter_ns()
    call = client.call_tool(tool.name, {arg_name: query["prompt"]})
    t_tool_done = time.perf_counter_ns()

    record: Dict[str, Any] = {
        "query_id": query["id"],
        "category": query.get("category"),
        "difficulty": query.get("difficulty"),
        "model": (ollama.model if ollama else None),
        "tool_backend": "nvidia_mcp",
        "tool_call_attempts": 1,
        "valid_tool_call": bool(call.ok),
        "tool_errors": 0 if call.ok else 1,
        "json_parse_errors": 0,
        "timeouts": 0,
        "tool_latency_ms": call.latency_ms,
        "tool_roundtrip_ms": (t_tool_done - t0) / NS_PER_MS,
        "ttfb_ms": call.ttfb_ms,
        "serialization_ms": None,
        "communication_ms": None,
        "generated_tokens": None,
        "tokens_per_second": None,
        "token_counts_exact": None,
        "final_answer_generated": False,
        "success": False,
        "error": call.error,
    }

    if not call.ok:
        record["total_ms"] = (t_tool_done - t0) / NS_PER_MS
        record["ttft_ms"] = None
        if call.error and "timeout" in call.error.lower():
            record["timeouts"] = 1
        return record

    if ollama is None:
        # Retrieval-only mode: the "answer" is the documentation payload.
        record.update({
            "total_ms": (t_tool_done - t0) / NS_PER_MS,
            "ttft_ms": call.ttfb_ms,
            "post_tool_ttft_ms": None,
            "generation_ms": None,
            "final_answer_generated": bool(call.text),
            "success": bool(call.text),
            "answer_chars": len(call.text),
        })
        return record

    chat = ollama.chat([
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": query["prompt"]},
        {"role": "tool", "content": call.text[:12000]},
    ])
    t_end = time.perf_counter_ns()

    if not chat.ok:
        record.update({"total_ms": (t_end - t0) / NS_PER_MS, "error": chat.error})
        return record

    ttft_ms = ((chat.first_token_ns - t0) / NS_PER_MS) if chat.first_token_ns else None
    post_tool_ttft = ((chat.first_token_ns - t_tool_done) / NS_PER_MS
                      if chat.first_token_ns else None)
    generation_ms = chat.generation_ms
    record.update({
        "total_ms": (t_end - t0) / NS_PER_MS,
        "ttft_ms": ttft_ms,
        "post_tool_ttft_ms": post_tool_ttft,
        "generation_ms": generation_ms,
        "generated_tokens": chat.generated_tokens,
        "token_counts_exact": chat.token_counts_exact,
        "tokens_per_second": tokens_per_second(chat.generated_tokens, generation_ms),
        "final_answer_generated": bool(chat.content.strip()),
        "success": bool(chat.content.strip()),
        "answer_chars": len(chat.content),
    })
    return record


_SYSTEM_PROMPT = (
    "You are a CUDA programming assistant. Answer the user's question using the "
    "documentation excerpt provided in the tool message. Be concise and correct."
)
