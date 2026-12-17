"""Rank 2: the CUDA documentation tool worker.

Two interchangeable backends:

``local``
    Searches the offline reference corpus shipped in
    ``data/cuda_reference_corpus.json``.  This is *authored reference
    material*, not a scrape of NVIDIA's site, and every result is labelled
    ``tool_backend="local"`` so no reader can mistake it for the hosted
    service.

``nvidia_mcp``
    Proxies the call to the hosted NVIDIA CUDA MCP server using the real MCP
    client.  This is the configuration that makes Experiment A an
    apples-to-apples comparison of *transport*, since both systems then hit
    the same documentation source.

The worker holds no benchmark logic: it receives a ``tool_call``, executes,
and returns a ``tool_result`` carrying T6..T9.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..common.config import DEFAULT_CORPUS_PATH, Config, resolve_asset
from ..common.logging_utils import get_logger, log_event
from ..common.messages import MessageType
from ..common.metrics import NS_PER_MS, Timeline
from .protocol import MPITransport, ProtocolTimeout, ShutdownRequested

CORPUS_PATH = DEFAULT_CORPUS_PATH
_TOKEN_RE = re.compile(r"[a-z0-9_]+")

TOOL_NAME = "cuda_docs_search"

TOOL_MANIFEST: List[Dict[str, Any]] = [
    {
        "name": TOOL_NAME,
        "description": (
            "Search CUDA programming documentation and return the most relevant "
            "reference passages. Use this for any question about CUDA kernels, "
            "memory model, synchronization, streams, occupancy or profiling."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language CUDA question or keywords.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of passages to return (default 3).",
                },
            },
            "required": ["query"],
        },
    }
]


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class LocalCudaDocs:
    """Deterministic TF-IDF search over the offline reference corpus."""

    def __init__(self, path: Path | None = None):
        path = path or resolve_asset("data/cuda_reference_corpus.json")
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"CUDA reference corpus not found at {self.path}")
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.meta = raw.get("meta", {})
        self.documents: List[Dict[str, Any]] = raw["documents"]
        self._index: List[Counter] = []
        df: Counter = Counter()
        for doc in self.documents:
            tokens = _tokenize(f"{doc['title']} {' '.join(doc.get('keywords', []))} {doc['text']}")
            counts = Counter(tokens)
            self._index.append(counts)
            df.update(set(counts))
        n = len(self.documents)
        self._idf = {term: math.log((n + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        scored = []
        for doc, counts in zip(self.documents, self._index, strict=True):
            length = sum(counts.values()) or 1
            score = 0.0
            for term in q_tokens:
                if term in counts:
                    score += (counts[term] / length) * self._idf.get(term, 1.0)
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
        return [
            {
                "id": doc["id"],
                "title": doc["title"],
                "section": doc.get("section"),
                "reference_url": doc.get("reference_url"),
                "score": round(score, 6),
                "text": doc["text"],
            }
            for score, doc in scored[:top_k]
        ]


class ToolRegistry:
    """Name -> callable, plus the manifest advertised to the agent."""

    def __init__(self, backend: str = "local", config: Optional[Config] = None,
                 top_k: int = 3):
        self.backend = backend
        self.top_k = top_k
        self.config = config
        self._local: Optional[LocalCudaDocs] = None
        self._mcp = None
        self._mcp_tool = None
        self._mcp_arg = "query"
        if backend == "local":
            self._local = LocalCudaDocs()
        elif backend == "nvidia_mcp":
            self._connect_mcp()
        else:
            raise ValueError(f"unknown tool backend: {backend!r}")

    def _connect_mcp(self) -> None:
        from ..mcp_baseline.client import MCPStreamableHTTPClient

        cfg = self.config
        self._mcp = MCPStreamableHTTPClient(
            cfg.get("nvidia_mcp.url"),
            protocol_version=cfg.get("nvidia_mcp.protocol_version"),
            timeout=float(cfg.get("nvidia_mcp.timeout_seconds", 60)),
        )
        self._mcp.connect()
        self._mcp.list_tools()
        self._mcp_tool = self._mcp.pick_search_tool()
        if self._mcp_tool is None:
            raise RuntimeError("NVIDIA MCP server advertised no usable tool")
        self._mcp_arg = self._mcp.guess_query_argument(self._mcp_tool)

    @property
    def manifest(self) -> List[Dict[str, Any]]:
        if self.backend == "nvidia_mcp" and self._mcp_tool is not None:
            return [{
                "name": TOOL_NAME,
                "description": self._mcp_tool.description or TOOL_MANIFEST[0]["description"],
                "inputSchema": TOOL_MANIFEST[0]["inputSchema"],
            }]
        return TOOL_MANIFEST

    def names(self) -> List[str]:
        return [tool["name"] for tool in self.manifest]

    def execute(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Run a tool.  Returns a structured result dict (never raises)."""
        if name not in self.names():
            return {"ok": False, "error": f"unknown tool: {name}",
                    "available": self.names()}
        query = (arguments or {}).get("query") or (arguments or {}).get("q") or ""
        if not isinstance(query, str) or not query.strip():
            return {"ok": False, "error": "missing required argument: query"}
        top_k = int((arguments or {}).get("top_k") or self.top_k)

        if self.backend == "local":
            hits = self._local.search(query, top_k)  # type: ignore[union-attr]
            return {
                "ok": True,
                "backend": "local",
                "corpus": self._local.meta.get("name"),  # type: ignore[union-attr]
                "n_results": len(hits),
                "results": hits,
                "text": _render(hits),
            }

        call = self._mcp.call_tool(self._mcp_tool.name,  # type: ignore[union-attr]
                                   {self._mcp_arg: query})
        return {
            "ok": call.ok,
            "backend": "nvidia_mcp",
            "tool": self._mcp_tool.name,  # type: ignore[union-attr]
            "text": call.text,
            "error": call.error,
            "remote_latency_ms": call.latency_ms,
        }

    def close(self) -> None:
        if self._mcp is not None:
            self._mcp.close()


def _render(hits: List[Dict[str, Any]]) -> str:
    if not hits:
        return "No matching documentation passages were found."
    blocks = []
    for hit in hits:
        blocks.append(f"[{hit['id']}] {hit['title']}\n{hit['text']}\n"
                      f"reference: {hit.get('reference_url', 'n/a')}")
    return "\n\n".join(blocks)


def run(transport: MPITransport, config: Config, *, backend: str = "local") -> None:
    """Rank 2 main loop: serve tool calls until SHUTDOWN."""
    logger = get_logger("tool_worker", transport.rank,
                        level=config.get("logging.level", "INFO"),
                        log_dir=config.resolve_path("logging.dir"))
    registry = ToolRegistry(backend=backend, config=config,
                            top_k=int(config.get("tools.top_k", 3)))
    log_event(logger, "tool_worker_ready", backend=backend,
              tools=",".join(registry.names()))

    coordinator = int(config.get("mpi.coordinator_rank", 0))

    try:
        while True:
            try:
                message, stats = transport.recv(timeout=3600.0)
            except ProtocolTimeout:
                continue

            if message.message_type is MessageType.DISCOVER_TOOLS:
                reply = message.reply(MessageType.TOOL_MANIFEST,
                                      {"tools": registry.manifest,
                                       "backend": registry.backend},
                                      source_rank=transport.rank)
                transport.send(reply, dest=message.source_rank)
                log_event(logger, "tool_manifest_sent", request_id=message.request_id,
                          n_tools=len(registry.manifest))
                continue

            if message.message_type is not MessageType.TOOL_CALL:
                transport.send(message.reply(
                    MessageType.ERROR,
                    {"error": f"unsupported message_type {message.message_type.value}"},
                    source_rank=transport.rank), dest=message.source_rank)
                continue

            timeline = Timeline()
            timeline.mark("T6", transport.rank)
            timeline.add_serialization(stats.deserialization_ns)
            timeline.add_communication(stats.transport_ns)

            payload = message.payload
            query_id = payload.get("query_id")
            tool_name = payload.get("name", TOOL_NAME)
            arguments = payload.get("arguments") or {}

            timeline.mark("T7", transport.rank)
            try:
                result = registry.execute(tool_name, arguments)
            except Exception as exc:  # noqa: BLE001 - a tool must not kill the rank
                result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            timeline.mark("T8", transport.rank)

            reply = message.reply(MessageType.TOOL_RESULT, {
                "query_id": query_id,
                "tool": tool_name,
                "result": result,
                "timeline": timeline.to_dict(),
            }, source_rank=transport.rank)

            timeline.mark("T9", transport.rank)
            reply.payload["timeline"] = timeline.to_dict()
            send_stats = transport.send(reply, dest=message.source_rank)

            log_event(logger, "tool_executed", query=query_id,
                      request_id=message.request_id,
                      duration_ms=(timeline.marks["T8"] - timeline.marks["T7"]) / NS_PER_MS,
                      tool=tool_name, ok=result.get("ok"),
                      bytes_out=send_stats.n_bytes)
    except ShutdownRequested as exc:
        log_event(logger, "shutdown", reason=str(exc))
    except KeyboardInterrupt:
        log_event(logger, "interrupted")
    finally:
        registry.close()
        _ = coordinator
