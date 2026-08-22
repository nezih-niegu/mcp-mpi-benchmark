"""MCP client protocol handling, exercised against a local stub server.

The stub speaks the same JSON-RPC 2.0 / Streamable-HTTP shape as a real MCP
server so initialize, tools/list and tools/call can be verified offline. It is
explicitly a test fixture, never a source of benchmark numbers.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from mcp_mpi_benchmark.mcp_baseline.client import (
    MCPError,
    MCPStreamableHTTPClient,
    ToolDefinition,
    _extract_text,
    _iter_sse,
)

TOOLS = [{
    "name": "cuda_docs_search",
    "description": "Search CUDA documentation",
    "inputSchema": {"type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"]},
}]


class StubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    mode = "json"
    require_auth = False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if type(self).require_auth and "Authorization" not in self.headers:
            self._send(401, b"missing credentials", "text/plain")
            return
        method = body.get("method")
        if method == "initialize":
            result = {"protocolVersion": "2025-06-18",
                      "capabilities": {"tools": {"listChanged": False}},
                      "serverInfo": {"name": "stub-cuda-docs", "version": "0.1"}}
        elif method == "notifications/initialized":
            self._send(202, b"", "text/plain")
            return
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            query = body["params"]["arguments"].get("query", "")
            result = {"content": [{"type": "text", "text": f"docs for: {query}"}],
                      "isError": False}
        else:
            self._send_json({"jsonrpc": "2.0", "id": body.get("id"),
                             "error": {"code": -32601, "message": "method not found"}})
            return

        payload = {"jsonrpc": "2.0", "id": body.get("id"), "result": result}
        if type(self).mode == "sse" and method == "tools/call":
            data = ("event: message\ndata: " + json.dumps(payload) + "\n\n").encode()
            self._send(200, data, "text/event-stream")
        else:
            self._send_json(payload)

    def _send_json(self, obj):
        self._send(200, json.dumps(obj).encode(), "application/json")

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Mcp-Session-Id", "stub-session-123")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def log_message(self, *a):
        return


@pytest.fixture
def stub_server():
    StubHandler.mode = "json"
    StubHandler.require_auth = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01},
                     daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/mcp"
    server.shutdown()
    server.server_close()


def test_initialize_and_discover(stub_server):
    with MCPStreamableHTTPClient(stub_server) as client:
        client.connect()
        assert client.server_info["name"] == "stub-cuda-docs"
        assert "tools" in client.capabilities
        assert client.session_id == "stub-session-123"
        assert client.connection_setup_ms > 0

        tools = client.list_tools()
        assert [t.name for t in tools] == ["cuda_docs_search"]
        assert client.tool_discovery_ms > 0


def test_setup_costs_are_not_folded_into_query_latency(stub_server):
    with MCPStreamableHTTPClient(stub_server) as client:
        client.connect()
        client.list_tools()
        result = client.call_tool("cuda_docs_search", {"query": "warp divergence"})
        assert result.ok
        assert "warp divergence" in result.text
        # per-query latency is measured independently of setup
        assert result.latency_ms > 0
        assert result.latency_ms < client.connection_setup_ms + client.tool_discovery_ms + 1000


def test_sse_framed_tool_call(stub_server):
    StubHandler.mode = "sse"
    with MCPStreamableHTTPClient(stub_server) as client:
        client.connect()
        client.list_tools()
        result = client.call_tool("cuda_docs_search", {"query": "streams"}, stream=True)
        assert result.ok and "streams" in result.text
        assert result.ttfb_ms is not None


def test_auth_failure_is_reported_with_a_hint(stub_server):
    StubHandler.require_auth = True
    client = MCPStreamableHTTPClient(stub_server)
    with pytest.raises(MCPError) as exc:
        client.connect()
    assert exc.value.status_code == 401
    assert "NVIDIA_CUDA_MCP_TOKEN" in (exc.value.hint or "")
    client.close()


def test_unreachable_endpoint_raises_not_fabricates():
    client = MCPStreamableHTTPClient("http://127.0.0.1:9/mcp", timeout=2.0)
    with pytest.raises(MCPError):
        client.connect()
    client.close()


def test_tool_argument_detection():
    t = ToolDefinition.from_dict(TOOLS[0])
    assert MCPStreamableHTTPClient.guess_query_argument(t) == "query"
    alt = ToolDefinition(name="x", input_schema={"type": "object",
                                                "properties": {"question": {}},
                                                "required": ["question"]})
    assert MCPStreamableHTTPClient.guess_query_argument(alt) == "question"


def test_tool_definition_converts_to_ollama_schema():
    tool = ToolDefinition.from_dict(TOOLS[0]).to_ollama_tool()
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "cuda_docs_search"
    assert tool["function"]["parameters"]["required"] == ["query"]


def test_extract_text_handles_mixed_content():
    assert _extract_text({"content": [{"type": "text", "text": "a"},
                                      {"type": "resource",
                                       "resource": {"text": "b"}}]}) == "a\nb"
    assert _extract_text({"structuredContent": {"k": 1}}) == '{"k": 1}'


def test_sse_parser():
    lines = ["event: message", 'data: {"a": 1}', "", ": comment", "data: plain", ""]
    assert list(_iter_sse(lines)) == [("message", '{"a": 1}'), ("message", "plain")]


def test_proxy_denial_is_not_reported_as_an_auth_problem():
    """A 403 from an egress proxy must not send the reader after credentials."""
    from mcp_mpi_benchmark.mcp_baseline.client import MCPStreamableHTTPClient as C
    proxy = C._http_error(403, "Host not in allowlist: example.com. Add this "
                               "host to your network egress settings.")
    assert "network policy" in (proxy.hint or "")
    assert "NVIDIA_CUDA_MCP_TOKEN" not in (proxy.hint or "")

    real = C._http_error(403, "invalid bearer token")
    assert "NVIDIA_CUDA_MCP_TOKEN" in (real.hint or "")


def test_local_mcp_server_speaks_the_real_protocol():
    """The loopback control arm must be a real MCP server, not a mock."""
    from mcp_mpi_benchmark.mcp_baseline.local_server import LocalMCPServer

    with LocalMCPServer() as server:
        with MCPStreamableHTTPClient(server.url) as client:
            init = client.connect()
            assert init["serverInfo"]["name"] == "local-cuda-docs"
            assert "tools" in client.capabilities

            tools = client.list_tools()
            assert [t.name for t in tools] == ["cuda_docs_search"]

            result = client.call_tool(
                "cuda_docs_search",
                {"query": "how do I synchronize threads in a block"})
            assert result.ok and not result.is_error
            assert "doc_syncthreads" in result.text
            assert result.raw["structuredContent"]["results"]

            bad = client.call_tool("cuda_docs_search", {"query": "  "})
            assert bad.is_error


def test_local_mcp_server_has_nagle_disabled():
    """A flat ~40 ms per call from delayed ACK would look like a real result."""
    from mcp_mpi_benchmark.mcp_baseline.local_server import _MCPHandler

    assert _MCPHandler.disable_nagle_algorithm is True

    from mcp_mpi_benchmark.mcp_baseline.local_server import LocalMCPServer

    with LocalMCPServer() as server:
        with MCPStreamableHTTPClient(server.url) as client:
            client.connect()
            client.list_tools()
            latencies = [client.call_tool("cuda_docs_search",
                                          {"query": "warp divergence"}).latency_ms
                         for _ in range(5)]
    # Loopback round trips are sub-millisecond; anything near 40 ms is the
    # delayed-ACK artifact rather than protocol cost.
    assert min(latencies) < 10.0, f"suspiciously slow loopback: {latencies}"
