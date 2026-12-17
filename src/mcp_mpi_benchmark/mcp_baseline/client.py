"""A real MCP client for the NVIDIA CUDA documentation server.

This is not "an arbitrary REST request": it speaks the MCP wire protocol —
JSON-RPC 2.0 framed over the *Streamable HTTP* transport, with the legacy
*HTTP+SSE* transport as a fallback for servers that still use it.

Sequence performed against the endpoint:

    POST  {url}   initialize                -> capabilities + Mcp-Session-Id
    POST  {url}   notifications/initialized -> 202
    POST  {url}   tools/list                -> tool manifest
    POST  {url}   tools/call                -> tool result (JSON or SSE stream)

Timing follows section 5: connection setup and tool discovery are measured
once and are *not* folded into per-query latency.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urljoin

import httpx

from ..common.config import mcp_auth_headers
from ..common.metrics import NS_PER_MS

JSONRPC_VERSION = "2.0"
DEFAULT_PROTOCOL_VERSION = "2025-06-18"

CLIENT_INFO = {"name": "mcp-mpi-benchmark", "version": "1.0.0"}


class MCPError(RuntimeError):
    """Transport-level or protocol-level failure talking to an MCP server."""

    def __init__(self, message: str, *, status_code: Optional[int] = None,
                 code: Optional[int] = None, hint: Optional[str] = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.hint = hint


@dataclass
class ToolDefinition:
    """One entry of the server tool manifest."""

    name: str
    description: str = ""
    input_schema: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ToolDefinition":
        return cls(
            name=raw.get("name", ""),
            description=raw.get("description", "") or "",
            input_schema=raw.get("inputSchema") or raw.get("input_schema") or {},
        )

    def to_ollama_tool(self) -> Dict[str, Any]:
        """Render as an OpenAI/Ollama-style function tool definition."""
        schema = self.input_schema or {"type": "object", "properties": {}}
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description[:1024],
                "parameters": schema,
            },
        }


@dataclass
class CallResult:
    """Outcome of a ``tools/call``."""

    ok: bool
    text: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    ttfb_ms: Optional[float] = None          # first SSE/body byte
    error: Optional[str] = None
    is_error: bool = False


def _extract_text(result: Dict[str, Any]) -> str:
    """Flatten an MCP ``CallToolResult`` content array into plain text."""
    chunks: List[str] = []
    for item in result.get("content", []) or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "text":
            chunks.append(item.get("text", ""))
        elif item.get("type") == "resource":
            resource = item.get("resource") or {}
            chunks.append(resource.get("text") or resource.get("uri") or "")
    if not chunks and "structuredContent" in result:
        chunks.append(json.dumps(result["structuredContent"]))
    return "\n".join(c for c in chunks if c)


def _iter_sse(lines: Iterable[str]) -> Iterable[Tuple[str, str]]:
    """Yield ``(event, data)`` pairs from an SSE byte stream."""
    event = "message"
    data: List[str] = []
    for line in lines:
        line = line.rstrip("\r")
        if line == "":
            if data:
                yield event, "\n".join(data)
            event, data = "message", []
            continue
        if line.startswith(":"):
            continue
        field_name, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field_name == "event":
            event = value
        elif field_name == "data":
            data.append(value)
    if data:
        yield event, "\n".join(data)


class MCPStreamableHTTPClient:
    """Synchronous MCP client (Streamable HTTP, SSE fallback)."""

    def __init__(self, url: str, *, protocol_version: str = DEFAULT_PROTOCOL_VERSION,
                 timeout: float = 60.0, headers: Optional[Dict[str, str]] = None):
        self.url = url
        self.protocol_version = protocol_version
        self.timeout = timeout
        self._id = 0
        self.session_id: Optional[str] = None
        self.server_info: Dict[str, Any] = {}
        self.capabilities: Dict[str, Any] = {}
        self.tools: List[ToolDefinition] = []
        self.transport: str = "streamable-http"
        self._post_url = url                      # rewritten by the SSE fallback

        base_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "mcp-mpi-benchmark/1.0",
        }
        base_headers.update(mcp_auth_headers())
        if headers:
            base_headers.update(headers)
        self._client = httpx.Client(timeout=timeout, headers=base_headers,
                                    follow_redirects=True)

        # measured once, reported separately (section 5)
        self.connection_setup_ms: Optional[float] = None
        self.tool_discovery_ms: Optional[float] = None

    # -- low level ---------------------------------------------------------
    def _next_id(self) -> int:
        self._id += 1
        return self._id

    def _headers(self) -> Dict[str, str]:
        h = {"MCP-Protocol-Version": self.protocol_version}
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        return h

    def _rpc(self, method: str, params: Optional[Dict[str, Any]] = None,
             *, notification: bool = False,
             stream: bool = False) -> Tuple[Dict[str, Any], float, Optional[float]]:
        """Issue one JSON-RPC call.  Returns ``(result, latency_ms, ttfb_ms)``."""
        body: Dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "method": method}
        if params is not None:
            body["params"] = params
        if not notification:
            body["id"] = self._next_id()

        start = time.perf_counter_ns()
        ttfb_ns: Optional[int] = None

        try:
            if stream:
                with self._client.stream("POST", self._post_url, json=body,
                                         headers=self._headers()) as response:
                    self._capture_session(response)
                    if response.status_code >= 400:
                        payload = response.read().decode("utf-8", "replace")
                        raise self._http_error(response.status_code, payload)
                    payload_obj: Optional[Dict[str, Any]] = None
                    if _is_sse(response):
                        buffered: List[str] = []
                        for line in response.iter_lines():
                            if ttfb_ns is None:
                                ttfb_ns = time.perf_counter_ns()
                            buffered.append(line)
                        for _event, data in _iter_sse(buffered):
                            obj = _safe_json(data)
                            if isinstance(obj, dict) and ("result" in obj or "error" in obj):
                                payload_obj = obj
                    else:
                        raw = response.read()
                        ttfb_ns = ttfb_ns or time.perf_counter_ns()
                        payload_obj = _safe_json(raw.decode("utf-8", "replace"))
            else:
                response = self._client.post(self._post_url, json=body,
                                             headers=self._headers())
                ttfb_ns = time.perf_counter_ns()
                self._capture_session(response)
                if response.status_code >= 400:
                    raise self._http_error(response.status_code, response.text)
                if notification or response.status_code == 202 or not response.content:
                    payload_obj = None
                elif _is_sse(response):
                    payload_obj = None
                    for _event, data in _iter_sse(response.text.splitlines()):
                        obj = _safe_json(data)
                        if isinstance(obj, dict) and ("result" in obj or "error" in obj):
                            payload_obj = obj
                else:
                    payload_obj = _safe_json(response.text)
        except httpx.HTTPError as exc:
            raise MCPError(f"{type(exc).__name__}: {exc}",
                           hint="check NVIDIA_CUDA_MCP_URL and outbound network access") from exc

        latency_ms = (time.perf_counter_ns() - start) / NS_PER_MS
        ttfb_ms = (ttfb_ns - start) / NS_PER_MS if ttfb_ns else None

        if notification:
            return {}, latency_ms, ttfb_ms
        if payload_obj is None:
            raise MCPError(f"empty or unparseable response for {method}")
        if "error" in payload_obj:
            err = payload_obj["error"] or {}
            raise MCPError(f"JSON-RPC error for {method}: {err.get('message', err)}",
                           code=err.get("code"))
        return payload_obj.get("result", {}), latency_ms, ttfb_ms

    def _capture_session(self, response: httpx.Response) -> None:
        sid = response.headers.get("mcp-session-id") or response.headers.get("Mcp-Session-Id")
        if sid:
            self.session_id = sid

    @staticmethod
    def _http_error(status: int, body: str) -> MCPError:
        hint = None
        lowered = (body or "").lower()
        # A sandbox/corporate egress proxy also answers 403. Saying
        # "authentication required" in that case sends the reader looking for a
        # credential that would not have helped, so separate the two.
        proxy_markers = ("allowlist", "allow list", "egress", "host_not_allowed",
                         "not in allow", "blocked by proxy", "forbidden by policy")
        if status == 403 and any(m in lowered for m in proxy_markers):
            hint = ("this looks like an outbound network policy denial, not an "
                    "MCP rejection - the request never reached NVIDIA. Allow "
                    "the endpoint host in your egress settings, then re-run "
                    "--check")
        elif status in (401, 403):
            hint = ("the server requires authentication - export "
                    "NVIDIA_CUDA_MCP_TOKEN (or NVIDIA_API_KEY) with a valid "
                    "NVIDIA Developer credential")
        elif status == 404:
            hint = "endpoint not found - the transport path may have moved"
        return MCPError(f"HTTP {status}: {body[:400]}", status_code=status, hint=hint)

    # -- protocol ----------------------------------------------------------
    def connect(self) -> Dict[str, Any]:
        """Run ``initialize`` + ``notifications/initialized``."""
        start = time.perf_counter_ns()
        try:
            result, _, _ = self._rpc("initialize", {
                "protocolVersion": self.protocol_version,
                "capabilities": {"tools": {}},
                "clientInfo": CLIENT_INFO,
            })
        except MCPError as exc:
            if exc.status_code in (404, 405):
                result = self._connect_legacy_sse()
            else:
                raise
        self.server_info = result.get("serverInfo", {}) or {}
        self.capabilities = result.get("capabilities", {}) or {}
        negotiated = result.get("protocolVersion")
        if negotiated:
            self.protocol_version = negotiated
        try:
            self._rpc("notifications/initialized", {}, notification=True)
        except MCPError:
            # Some gateways answer the notification with a non-2xx; the session
            # is still usable, so this is not fatal.
            pass
        self.connection_setup_ms = (time.perf_counter_ns() - start) / NS_PER_MS
        return result

    def _connect_legacy_sse(self) -> Dict[str, Any]:
        """Fallback to the deprecated HTTP+SSE transport (GET /sse)."""
        sse_url = self.url if self.url.rstrip("/").endswith("sse") else urljoin(
            self.url.rstrip("/") + "/", "sse")
        with self._client.stream("GET", sse_url, headers={"Accept": "text/event-stream"}) as r:
            if r.status_code >= 400:
                raise self._http_error(r.status_code, r.read().decode("utf-8", "replace"))
            endpoint = None
            for line in r.iter_lines():
                if line.startswith("data:"):
                    endpoint = line.split(":", 1)[1].strip()
                    break
        if not endpoint:
            raise MCPError("legacy SSE transport did not advertise a POST endpoint")
        self._post_url = urljoin(sse_url, endpoint)
        self.transport = "http+sse"
        result, _, _ = self._rpc("initialize", {
            "protocolVersion": self.protocol_version,
            "capabilities": {"tools": {}},
            "clientInfo": CLIENT_INFO,
        })
        return result

    def list_tools(self) -> List[ToolDefinition]:
        """Run ``tools/list`` (capability discovery)."""
        start = time.perf_counter_ns()
        result, _, _ = self._rpc("tools/list", {})
        self.tools = [ToolDefinition.from_dict(t) for t in result.get("tools", [])]
        self.tool_discovery_ms = (time.perf_counter_ns() - start) / NS_PER_MS
        return self.tools

    def call_tool(self, name: str, arguments: Dict[str, Any], *,
                  stream: bool = True) -> CallResult:
        """Run ``tools/call`` and flatten the result."""
        try:
            result, latency_ms, ttfb_ms = self._rpc(
                "tools/call", {"name": name, "arguments": arguments}, stream=stream)
        except MCPError as exc:
            return CallResult(ok=False, error=str(exc), latency_ms=0.0)
        return CallResult(
            ok=not result.get("isError", False),
            is_error=bool(result.get("isError", False)),
            text=_extract_text(result),
            raw=result,
            latency_ms=latency_ms,
            ttfb_ms=ttfb_ms,
        )

    def pick_search_tool(self, preferred: Optional[str] = None) -> Optional[ToolDefinition]:
        """Choose the documentation-search tool from the manifest."""
        if not self.tools:
            return None
        if preferred:
            for tool in self.tools:
                if tool.name == preferred:
                    return tool
        for keyword in ("search", "query", "docs", "retrieve", "ask"):
            for tool in self.tools:
                if keyword in tool.name.lower():
                    return tool
        return self.tools[0]

    @staticmethod
    def guess_query_argument(tool: ToolDefinition) -> str:
        """Find the free-text argument name in a tool's input schema."""
        props = (tool.input_schema or {}).get("properties") or {}
        for candidate in ("query", "question", "q", "search", "text", "prompt", "input"):
            if candidate in props:
                return candidate
        required = (tool.input_schema or {}).get("required") or []
        if required:
            return required[0]
        return next(iter(props), "query")

    def close(self) -> None:
        if self.session_id:
            try:
                self._client.request("DELETE", self._post_url, headers=self._headers())
            except httpx.HTTPError:
                pass
        self._client.close()

    def __enter__(self) -> "MCPStreamableHTTPClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _is_sse(response: httpx.Response) -> bool:
    return "text/event-stream" in (response.headers.get("content-type") or "")


def _safe_json(text: str) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None
