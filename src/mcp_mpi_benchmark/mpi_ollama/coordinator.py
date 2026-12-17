"""Rank 0: coordinator / MCP-like host.

Responsibilities (section 1): accept benchmark queries, own the tool registry,
route ``tool_call`` -> tool rank and ``tool_result`` -> agent rank, time
everything, record failures, persist results, and shut the job down cleanly.

The coordinator is deliberately a *router*, not a bottleneck with policy: any
extra tool or agent rank can be registered in ``self.tool_ranks`` without
touching the message loop.
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..common.config import Config
from ..common.logging_utils import JsonlWriter, get_logger, log_event
from ..common.messages import Message, MessageType
from ..common.metrics import NS_PER_MS, Timeline
from .protocol import MPITransport, ProtocolTimeout


class Coordinator:
    """Drives the benchmark from rank 0."""

    def __init__(self, transport: MPITransport, config: Config, *,
                 results_path: Path, system_name: str = "mpi_ollama",
                 tool_backend: str = "local", agent_backend: str = "ollama"):
        self.transport = transport
        self.config = config
        self.results_path = results_path
        self.system_name = system_name
        self.tool_backend = tool_backend
        self.agent_backend = agent_backend

        self.agent_rank = int(config.get("mpi.agent_rank", 1))
        self.tool_ranks: List[int] = [int(config.get("mpi.tool_rank", 2))]
        self.timeout = float(config.get("benchmark.timeout_seconds", 120))

        self.logger = get_logger("coordinator", transport.rank,
                                 level=config.get("logging.level", "INFO"),
                                 log_dir=config.resolve_path("logging.dir"))
        self.registry: List[Dict[str, Any]] = []
        self.failures: List[Dict[str, Any]] = []

    # -- setup -------------------------------------------------------------
    def discover_tools(self) -> List[Dict[str, Any]]:
        """Ask every tool rank for its manifest and merge into the registry."""
        for rank in self.tool_ranks:
            request = Message(message_type=MessageType.DISCOVER_TOOLS,
                              source_rank=self.transport.rank,
                              destination_rank=rank, payload={})
            start = time.perf_counter_ns()
            self.transport.send(request, dest=rank)
            reply, _ = self.transport.recv(source=rank, timeout=self.timeout)
            elapsed = (time.perf_counter_ns() - start) / NS_PER_MS
            tools = reply.payload.get("tools", [])
            for tool in tools:
                tool = dict(tool)
                tool["_rank"] = rank
                self.registry.append(tool)
            log_event(self.logger, "tool_discovery", duration_ms=elapsed,
                      rank_queried=rank, n_tools=len(tools),
                      backend=reply.payload.get("backend"))
        # Push the manifest to the agent once; it is also attached to every
        # prompt so a late-joining agent rank still works.
        self.transport.send(Message(message_type=MessageType.TOOL_MANIFEST,
                                    source_rank=self.transport.rank,
                                    destination_rank=self.agent_rank,
                                    payload={"tools": self.public_manifest()}),
                            dest=self.agent_rank)
        return self.registry

    def public_manifest(self) -> List[Dict[str, Any]]:
        return [{k: v for k, v in tool.items() if not k.startswith("_")}
                for tool in self.registry]

    def rank_for_tool(self, name: str) -> Optional[int]:
        for tool in self.registry:
            if tool["name"] == name:
                return tool["_rank"]
        return None

    # -- one query ---------------------------------------------------------
    def run_query(self, query: Dict[str, Any]) -> Dict[str, Any]:
        """Send a prompt to the agent and route until a final answer arrives."""
        timeline = Timeline()
        rank = self.transport.rank
        timeline.mark("T0", rank)

        prompt_msg = Message(
            message_type=MessageType.USER_PROMPT,
            source_rank=rank, destination_rank=self.agent_rank,
            payload={"query_id": query["id"], "prompt": query["prompt"],
                     "tools": self.public_manifest()},
        )
        send_stats = self.transport.send(prompt_msg, dest=self.agent_rank)
        timeline.mark("T1", rank, timeline.marks["T0"] + send_stats.serialization_ns)
        timeline.mark("T2", rank)
        timeline.add_serialization(send_stats.serialization_ns)
        timeline.add_communication(send_stats.transport_ns)

        routed_calls = 0
        record: Dict[str, Any] = {}
        deadline = time.perf_counter() + self.timeout

        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                timeline.mark("T12_coord", rank)
                return self._failure(query, timeline, "coordinator timeout",
                                     routed_calls, timeout=True)
            try:
                message, stats = self.transport.recv(timeout=remaining)
            except ProtocolTimeout as exc:
                timeline.mark("T12_coord", rank)
                return self._failure(query, timeline, str(exc), routed_calls, timeout=True)

            timeline.add_serialization(stats.deserialization_ns)
            timeline.add_communication(stats.transport_ns)

            if message.message_type is MessageType.TOOL_CALL:
                routed_calls += 1
                dest = self.rank_for_tool(message.payload.get("name", ""))
                if dest is None:
                    err = message.reply(MessageType.TOOL_RESULT, {
                        "query_id": query["id"],
                        "result": {"ok": False,
                                   "error": f"no rank serves tool "
                                            f"{message.payload.get('name')!r}"},
                    }, source_rank=rank)
                    self.transport.send(err, dest=message.source_rank)
                    continue
                forward = Message(message_type=MessageType.TOOL_CALL,
                                  source_rank=rank, destination_rank=dest,
                                  payload=message.payload)
                forward.request_id = message.request_id
                fwd_stats = self.transport.send(forward, dest=dest)
                timeline.add_serialization(fwd_stats.serialization_ns)
                timeline.add_communication(fwd_stats.transport_ns)
                log_event(self.logger, "tool_call_routed", query=query["id"],
                          request_id=message.request_id,
                          tool=message.payload.get("name"), dest_rank=dest)
                continue

            if message.message_type is MessageType.TOOL_RESULT:
                relay = Message(message_type=MessageType.TOOL_RESULT,
                                source_rank=rank, destination_rank=self.agent_rank,
                                payload=message.payload)
                relay.request_id = message.request_id
                relay_stats = self.transport.send(relay, dest=self.agent_rank)
                timeline.add_serialization(relay_stats.serialization_ns)
                timeline.add_communication(relay_stats.transport_ns)
                log_event(self.logger, "tool_result_routed", query=query["id"],
                          request_id=message.request_id)
                continue

            if message.message_type is MessageType.FINAL_ANSWER:
                timeline.mark("T12_coord", rank)
                timeline.merge(message.payload.get("timeline") or {})
                record = self._assemble(query, timeline, message.payload, routed_calls)
                return record

            if message.message_type is MessageType.ERROR:
                timeline.mark("T12_coord", rank)
                return self._failure(query, timeline,
                                     message.payload.get("error", "agent error"),
                                     routed_calls)

    # -- record assembly ---------------------------------------------------
    def _assemble(self, query: Dict[str, Any], timeline: Timeline,
                  payload: Dict[str, Any], routed_calls: int) -> Dict[str, Any]:
        summary = timeline.summary(single_node=True)
        tool_latency = summary.get("tool_latency_ms")
        roundtrip = summary.get("tool_roundtrip_ms")
        interconnect = (roundtrip - tool_latency
                        if roundtrip is not None and tool_latency is not None else None)
        serialization_ms = summary.get("serialization_ms")
        pure_comm = (interconnect - serialization_ms
                     if interconnect is not None and serialization_ms is not None else None)

        record = {
            "system": self.system_name,
            "experiment": "end_to_end",
            "query_id": query["id"],
            "category": query.get("category"),
            "difficulty": query.get("difficulty"),
            "model": payload.get("model"),
            "agent_backend": payload.get("agent_backend", self.agent_backend),
            "tool_backend": payload.get("tool_backend", self.tool_backend),
            "success": bool(payload.get("success")),
            "valid_tool_call": bool(payload.get("valid_tool_call")),
            "native_tool_call": payload.get("native_tool_call"),
            "tool_call_attempts": payload.get("tool_call_attempts", 0),
            "tool_errors": payload.get("tool_errors", 0),
            "json_parse_errors": payload.get("json_parse_errors", 0),
            "timeouts": payload.get("timeouts", 0),
            "final_answer_generated": bool(payload.get("final_answer_generated")),
            "routed_tool_calls": routed_calls,
            "ttft_ms": summary.get("ttft_ms"),
            "post_tool_ttft_ms": summary.get("post_tool_ttft_ms"),
            "tool_latency_ms": tool_latency,
            "tool_roundtrip_ms": roundtrip,
            "interconnect_ms": interconnect,
            "serialization_ms": serialization_ms,
            "communication_ms": pure_comm,
            "generation_ms": summary.get("generation_ms"),
            "agent_decision_ms": summary.get("agent_decision_ms"),
            "total_ms": summary.get("total_ms") or summary.get("coordinator_total_ms"),
            "coordinator_total_ms": summary.get("coordinator_total_ms"),
            "generated_tokens": payload.get("generated_tokens"),
            "token_counts_exact": payload.get("token_counts_exact"),
            "tokens_per_second": payload.get("tokens_per_second"),
            "answer_chars": payload.get("answer_chars"),
            "error": payload.get("error"),
            "timeline_ns": timeline.to_dict()["marks"],
        }
        if not record["success"]:
            self.failures.append({"query_id": query["id"], "error": record["error"]})
        return record

    def _failure(self, query: Dict[str, Any], timeline: Timeline, error: str,
                 routed_calls: int, *, timeout: bool = False) -> Dict[str, Any]:
        self.failures.append({"query_id": query["id"], "error": error})
        return {
            "system": self.system_name,
            "experiment": "end_to_end",
            "query_id": query["id"],
            "category": query.get("category"),
            "difficulty": query.get("difficulty"),
            "success": False,
            "valid_tool_call": False,
            "tool_call_attempts": routed_calls,
            "tool_errors": 0 if timeout else 1,
            "json_parse_errors": 0,
            "timeouts": 1 if timeout else 0,
            "final_answer_generated": False,
            "routed_tool_calls": routed_calls,
            "total_ms": timeline.delta_ms("T0", "T12_coord"),
            "coordinator_total_ms": timeline.delta_ms("T0", "T12_coord"),
            "serialization_ms": timeline.serialization_ns / NS_PER_MS,
            "communication_ms": timeline.communication_ns / NS_PER_MS,
            "error": error,
        }

    # -- benchmark driver --------------------------------------------------
    def run_benchmark(self, prompts: List[Dict[str, Any]], *, warmup: int,
                      repetitions: int, seed: int) -> Dict[str, Any]:
        rng = random.Random(seed)
        measured: List[Dict[str, Any]] = []
        total_iterations = warmup + repetitions

        with JsonlWriter(self.results_path) as sink:
            for iteration in range(total_iterations):
                phase = "warmup" if iteration < warmup else "measured"
                order = list(prompts)
                rng.shuffle(order)
                for query in order:
                    record = self.run_query(query)
                    record.update({
                        "iteration": iteration - warmup,
                        "phase": phase,
                        "seed": seed,
                        "wall_clock": time.time(),
                        "n_ranks": self.transport.size,
                    })
                    sink.write(record)
                    if phase == "measured":
                        measured.append(record)
                    log_event(self.logger, "query_complete", query=query["id"],
                              duration_ms=record.get("total_ms"), phase=phase,
                              success=record.get("success"),
                              tool_ms=record.get("tool_latency_ms"))

        n_success = sum(1 for r in measured if r.get("success"))
        attempts = sum(r.get("tool_call_attempts", 0) for r in measured)
        valid = sum(1 for r in measured if r.get("valid_tool_call"))
        return {
            "n_measured": len(measured),
            "task_success_rate": (n_success / len(measured)) if measured else None,
            "tool_call_success_rate": (valid / attempts) if attempts else None,
            "failures": self.failures,
            "results_path": str(self.results_path),
        }

    def shutdown(self, reason: str = "benchmark_complete") -> None:
        log_event(self.logger, "shutdown_broadcast", reason=reason)
        self.transport.broadcast_shutdown(range(self.transport.size), reason)
