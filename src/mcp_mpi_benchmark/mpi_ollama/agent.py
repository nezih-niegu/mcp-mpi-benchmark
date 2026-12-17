"""Rank 1: the Ollama agent (the "model" half of the MCP-like host).

Flow per query::

    recv user_prompt (+ tool manifest)   -> T3
    inference #1, tool selection         -> T4
    send tool_call to the coordinator    -> T5
    recv tool_result                     -> T10
    inference #2, streamed               -> T11 (first token), T12 (done)
    send final_answer

Two agent backends exist:

``ollama``
    The real thing.  Requires a reachable Ollama server and an installed model.

``echo``
    A **self-test** backend that performs no inference.  It exists only to
    validate the MPI plumbing without Ollama (section 25, step 4).  Records it
    produces are tagged ``system="mpi_selftest"`` and are written to a separate
    file; the analysis script refuses to treat them as benchmark data.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from ..common.config import Config
from ..common.logging_utils import get_logger, log_event
from ..common.messages import TAG_TOOL_RESULT, Message, MessageType
from ..common.metrics import Timeline, tokens_per_second
from ..common.ollama_client import ChatResult, OllamaClient, parse_tool_call
from .protocol import MPITransport, ProtocolTimeout, ShutdownRequested

SYSTEM_PROMPT = (
    "You are a CUDA programming assistant with access to a documentation search "
    "tool. When a question concerns CUDA, call the tool first with a focused "
    "search query, then answer using the returned passages. Be concise, "
    "technically precise, and include a short code example when it helps."
)

FALLBACK_TOOL_INSTRUCTION = (
    "\n\nIf you need the documentation tool, reply with ONLY a JSON object of the "
    'form {"name": "<tool name>", "arguments": {"query": "<search terms>"}} and '
    "nothing else."
)


def _tool_defs_for_ollama(manifest: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": tool.get("inputSchema") or {"type": "object", "properties": {}},
        },
    } for tool in manifest]


class EchoBackend:
    """Inference-free stand-in used by ``--self-test``."""

    model = "echo-selftest"
    token_counts_exact = False

    def select_tool(self, prompt: str, manifest: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {"name": manifest[0]["name"],
                "arguments": {"query": prompt[:120]}, "native": True}

    def answer(self, prompt: str, tool_text: str) -> ChatResult:
        now = time.perf_counter_ns()
        text = f"[selftest] {len(tool_text)} chars of tool output for: {prompt[:60]}"
        return ChatResult(content=text, first_token_ns=now,
                          finished_ns=time.perf_counter_ns(),
                          started_ns=now, eval_count=None,
                          token_counts_exact=False)


def run(transport: MPITransport, config: Config, *, backend: str = "ollama",
        seed: int = 42) -> None:
    """Rank 1 main loop."""
    logger = get_logger("agent", transport.rank, level=config.get("logging.level", "INFO"),
                        log_dir=config.resolve_path("logging.dir"))

    client: Optional[OllamaClient] = None
    echo: Optional[EchoBackend] = None
    native_tools = False
    model_name = "echo-selftest"

    if backend == "ollama":
        client = OllamaClient(
            config.get("ollama.host"), config.get("ollama.model"),
            timeout=float(config.get("benchmark.timeout_seconds", 120)),
            temperature=float(config.get("ollama.temperature", 0.0)),
            num_predict=int(config.get("ollama.num_predict", 512)),
            seed=seed,
        )
        client.check()
        native_tools = client.supports_tools()
        model_name = client.model
        log_event(logger, "agent_ready", backend=backend, model=model_name,
                  native_tool_calling=native_tools)
    else:
        echo = EchoBackend()
        log_event(logger, "agent_ready", backend="echo", model=model_name)

    manifest: List[Dict[str, Any]] = []
    tool_defs: List[Dict[str, Any]] = []

    try:
        while True:
            try:
                message, stats = transport.recv(timeout=3600.0)
            except ProtocolTimeout:
                continue

            if message.message_type is MessageType.TOOL_MANIFEST:
                manifest = message.payload.get("tools", [])
                tool_defs = _tool_defs_for_ollama(manifest)
                log_event(logger, "tool_manifest_received", n_tools=len(manifest))
                continue

            if message.message_type is not MessageType.USER_PROMPT:
                continue

            timeline = Timeline()
            timeline.mark("T3", transport.rank)
            timeline.add_serialization(stats.deserialization_ns)
            timeline.add_communication(stats.transport_ns)

            payload = message.payload
            query_id = payload.get("query_id")
            prompt = payload.get("prompt", "")
            if payload.get("tools"):
                manifest = payload["tools"]
                tool_defs = _tool_defs_for_ollama(manifest)

            outcome = _handle_query(
                transport=transport, logger=logger, message=message,
                timeline=timeline, prompt=prompt, query_id=query_id,
                manifest=manifest, tool_defs=tool_defs, client=client, echo=echo,
                native_tools=native_tools, config=config,
            )
            outcome["model"] = model_name
            outcome["agent_backend"] = backend
            outcome["timeline"] = timeline.to_dict()

            transport.send(message.reply(MessageType.FINAL_ANSWER, outcome,
                                         source_rank=transport.rank),
                           dest=message.source_rank)
            log_event(logger, "final_answer_sent", query=query_id,
                      request_id=message.request_id,
                      success=outcome.get("success"),
                      tokens=outcome.get("generated_tokens"))
    except ShutdownRequested as exc:
        log_event(logger, "shutdown", reason=str(exc))
    except KeyboardInterrupt:
        log_event(logger, "interrupted")
    finally:
        if client:
            client.close()


def _handle_query(*, transport: MPITransport, logger, message: Message,
                  timeline: Timeline, prompt: str, query_id: str,
                  manifest: List[Dict[str, Any]], tool_defs: List[Dict[str, Any]],
                  client: Optional[OllamaClient], echo: Optional[EchoBackend],
                  native_tools: bool, config: Config) -> Dict[str, Any]:
    """Run one query end to end from the agent's point of view."""
    rank = transport.rank
    valid_names = [t["name"] for t in manifest]
    outcome: Dict[str, Any] = {
        "query_id": query_id,
        "success": False,
        "valid_tool_call": False,
        "tool_call_attempts": 0,
        "tool_errors": 0,
        "json_parse_errors": 0,
        "timeouts": 0,
        "final_answer_generated": False,
        "native_tool_call": None,
        "generated_tokens": None,
        "token_counts_exact": None,
        "tokens_per_second": None,
        "error": None,
    }

    # ---- inference #1: does this need a tool, and with which arguments? ---
    if echo is not None:
        call = echo.select_tool(prompt, manifest)
        selection_error = None
    else:
        messages = [{"role": "system",
                     "content": SYSTEM_PROMPT + (
                         "" if native_tools else FALLBACK_TOOL_INSTRUCTION)},
                    {"role": "user", "content": prompt}]
        first = client.chat(messages, tools=tool_defs if native_tools else None,
                            stream=True)
        if not first.ok:
            outcome["error"] = first.error
            outcome["tool_errors"] = 1
            if first.error and "timeout" in first.error.lower():
                outcome["timeouts"] = 1
            timeline.mark("T4", rank)
            return outcome
        call = parse_tool_call(first, valid_names)
        selection_error = None if call else "model did not emit a usable tool call"
        if call is None:
            outcome["json_parse_errors"] = 1

    timeline.mark("T4", rank)
    outcome["tool_call_attempts"] = 1

    if call is None:
        outcome["error"] = selection_error
        log_event(logger, "tool_call_invalid", query=query_id,
                  request_id=message.request_id)
        return outcome

    outcome["valid_tool_call"] = True
    outcome["native_tool_call"] = bool(call.get("native"))
    log_event(logger, "tool_call_created", query=query_id,
              request_id=message.request_id,
              duration_ms=timeline.delta_ms("T3", "T4"), tool=call["name"],
              native=call.get("native"))

    # ---- tool round trip through the coordinator -------------------------
    tool_request = Message(
        message_type=MessageType.TOOL_CALL,
        source_rank=rank,
        destination_rank=message.source_rank,
        payload={"query_id": query_id, "name": call["name"],
                 "arguments": call.get("arguments") or {}},
        request_id=message.request_id,
    )
    timeline.mark("T5", rank)
    send_stats = transport.send(tool_request, dest=message.source_rank)
    timeline.add_serialization(send_stats.serialization_ns)
    timeline.add_communication(send_stats.transport_ns)

    try:
        result_msg, result_stats = transport.recv(
            source=message.source_rank,
            tag=TAG_TOOL_RESULT,
            timeout=float(config.get("benchmark.timeout_seconds", 120)),
        )
    except ProtocolTimeout as exc:
        timeline.mark("T10", rank)
        outcome["timeouts"] = 1
        outcome["error"] = str(exc)
        return outcome

    timeline.mark("T10", rank)
    timeline.add_serialization(result_stats.deserialization_ns)
    timeline.add_communication(result_stats.transport_ns)

    remote_timeline = result_msg.payload.get("timeline") or {}
    timeline.merge(remote_timeline)

    tool_result = result_msg.payload.get("result") or {}
    if not tool_result.get("ok"):
        outcome["tool_errors"] = 1
        outcome["error"] = tool_result.get("error", "tool reported failure")
        return outcome

    tool_text = tool_result.get("text") or json.dumps(tool_result)[:8000]

    # ---- inference #2: final answer, streamed for TTFT -------------------
    if echo is not None:
        second = echo.answer(prompt, tool_text)
    else:
        second = client.chat([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "tool", "content": tool_text[:12000]},
        ], stream=True)

    if not second.ok:
        outcome["error"] = second.error
        if second.error and "timeout" in second.error.lower():
            outcome["timeouts"] = 1
        return outcome

    if second.first_token_ns:
        timeline.mark("T11", rank, second.first_token_ns)
    if second.finished_ns:
        timeline.mark("T12", rank, second.finished_ns)

    generation_ms = second.generation_ms
    outcome.update({
        "success": bool(second.content.strip()),
        "final_answer_generated": bool(second.content.strip()),
        "generated_tokens": second.generated_tokens,
        "token_counts_exact": second.token_counts_exact,
        "tokens_per_second": tokens_per_second(second.generated_tokens, generation_ms),
        "answer_chars": len(second.content),
        "tool_backend": tool_result.get("backend"),
    })
    return outcome
