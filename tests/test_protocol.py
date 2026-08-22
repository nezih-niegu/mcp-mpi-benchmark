"""MPI protocol tests that do not require Ollama.

Two layers:

* a loopback fake communicator, so tag routing, serialization accounting,
  shutdown and timeout behaviour are unit-testable in-process;
* a real ``mpiexec -n 3`` run of the full coordinator/agent/tool-worker
  pipeline, skipped when no MPI launcher is installed.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from mpi4py import MPI

from mcp_mpi_benchmark.common.messages import (
    TAG_SHUTDOWN,
    TAG_TOOL_CALL,
    TAG_TOOL_RESULT,
    Message,
    MessageType,
)
from mcp_mpi_benchmark.mpi_ollama.protocol import (
    MPITransport,
    ProtocolTimeout,
    ShutdownRequested,
    message_type_of,
    tag_of,
)
from mcp_mpi_benchmark.mpi_ollama.tool_worker import TOOL_NAME, ToolRegistry

REPO = Path(__file__).resolve().parents[1]


class FakeRequest:
    def Test(self):
        return True

    def Wait(self):
        return True


class LoopbackComm:
    """In-process stand-in for an MPI communicator (single rank, self-send)."""

    def __init__(self, rank=0, size=3):
        self._rank, self._size = rank, size
        self.queue = []          # list of (source, tag, bytes)

    def Get_rank(self):
        return self._rank

    def Get_size(self):
        return self._size

    def Isend(self, buf, dest, tag):
        payload = bytes(buf[0])
        self.queue.append((dest, tag, payload))
        return FakeRequest()

    def _match(self, source, tag):
        for i, (src, t, _) in enumerate(self.queue):
            if source in (MPI.ANY_SOURCE, src) and tag in (MPI.ANY_TAG, t):
                return i
        return None

    def Iprobe(self, source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=None):
        idx = self._match(source, tag)
        if idx is None:
            return False
        src, t, payload = self.queue[idx]
        if status is not None:
            status.source = src
            status.tag = t
            status.Set_elements(MPI.BYTE, len(payload))
        return True

    def Irecv(self, buf, source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG):
        idx = self._match(source, tag)
        assert idx is not None, "Irecv with nothing pending"
        _, _, payload = self.queue.pop(idx)
        buf[0][:len(payload)] = payload
        return FakeRequest()

    def Recv(self, buf, source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG):
        self.Irecv(buf, source=source, tag=tag)


@pytest.fixture
def transport():
    return MPITransport(LoopbackComm(), default_timeout=1.0)


# -- tag mapping -----------------------------------------------------------
def test_tag_mapping_roundtrip():
    for mt in MessageType:
        assert message_type_of(tag_of(mt)) is mt


def test_tags_are_distinct_per_type():
    tags = [tag_of(mt) for mt in MessageType]
    assert len(set(tags)) == len(tags)


# -- send / receive --------------------------------------------------------
def test_send_then_receive_preserves_payload(transport):
    msg = Message(message_type=MessageType.TOOL_CALL, source_rank=1,
                  destination_rank=2,
                  payload={"name": TOOL_NAME, "arguments": {"query": "warps"}})
    send_stats = transport.send(msg, dest=2)
    assert send_stats.n_bytes > 0
    assert send_stats.serialization_ns > 0

    received, recv_stats = transport.recv(timeout=1.0)
    assert received.request_id == msg.request_id
    assert received.payload["arguments"]["query"] == "warps"
    assert recv_stats.n_bytes == send_stats.n_bytes
    assert recv_stats.deserialization_ns > 0
    assert recv_stats.tag == TAG_TOOL_CALL


def test_receive_filters_by_tag(transport):
    transport.send(Message(message_type=MessageType.TOOL_RESULT, source_rank=2,
                           destination_rank=1, payload={"n": 1}), dest=1)
    transport.send(Message(message_type=MessageType.TOOL_CALL, source_rank=1,
                           destination_rank=2, payload={"n": 2}), dest=2)
    msg, _ = transport.recv(tag=TAG_TOOL_CALL, timeout=1.0)
    assert msg.message_type is MessageType.TOOL_CALL
    assert msg.payload["n"] == 2
    # the tool_result is still queued
    remaining, _ = transport.recv(tag=TAG_TOOL_RESULT, timeout=1.0)
    assert remaining.payload["n"] == 1


def test_timeout_raises_and_is_bounded(transport):
    start = time.perf_counter()
    with pytest.raises(ProtocolTimeout):
        transport.recv(timeout=0.15)
    assert 0.1 < time.perf_counter() - start < 2.0


def test_try_recv_returns_none_when_idle(transport):
    assert transport.try_recv() is None


def test_shutdown_message_raises(transport):
    transport.send(Message(message_type=MessageType.SHUTDOWN, source_rank=0,
                           destination_rank=1, payload={"reason": "done"}), dest=1)
    with pytest.raises(ShutdownRequested):
        transport.recv(timeout=1.0)


def test_broadcast_shutdown_targets_every_other_rank(transport):
    transport.broadcast_shutdown(range(3), "bye")
    dests = {dest for dest, tag, _ in transport.comm.queue}
    tags = {tag for _, tag, _ in transport.comm.queue}
    assert dests == {1, 2}          # rank 0 does not message itself
    assert tags == {TAG_SHUTDOWN}


def test_drain_discards_pending(transport):
    for _ in range(3):
        transport.send(Message(message_type=MessageType.TOOL_CALL, source_rank=1,
                               destination_rank=2, payload={}), dest=2)
    assert transport.drain(0.05) == 3
    assert transport.comm.queue == []


def test_large_payload_survives_the_wire(transport):
    big = "x" * 500_000
    transport.send(Message(message_type=MessageType.TOOL_RESULT, source_rank=2,
                           destination_rank=1, payload={"text": big}), dest=1)
    msg, stats = transport.recv(timeout=2.0)
    assert msg.payload["text"] == big
    assert stats.n_bytes > 500_000


# -- tool registry ---------------------------------------------------------
def test_registry_manifest_and_schema():
    registry = ToolRegistry(backend="local")
    assert TOOL_NAME in registry.names()
    schema = registry.manifest[0]["inputSchema"]
    assert schema["required"] == ["query"]
    assert "query" in schema["properties"]


def test_registry_executes_and_ranks_results():
    registry = ToolRegistry(backend="local", top_k=3)
    out = registry.execute(TOOL_NAME, {"query": "how do I synchronize threads in a block"})
    assert out["ok"] is True
    assert out["backend"] == "local"
    assert 1 <= out["n_results"] <= 3
    assert out["results"][0]["id"] == "doc_syncthreads"
    assert out["text"]


def test_registry_is_deterministic():
    registry = ToolRegistry(backend="local")
    a = registry.execute(TOOL_NAME, {"query": "shared memory bank conflicts"})
    b = registry.execute(TOOL_NAME, {"query": "shared memory bank conflicts"})
    assert [r["id"] for r in a["results"]] == [r["id"] for r in b["results"]]


def test_registry_rejects_unknown_tool_and_missing_args():
    registry = ToolRegistry(backend="local")
    assert registry.execute("no_such_tool", {"query": "x"})["ok"] is False
    assert registry.execute(TOOL_NAME, {})["ok"] is False
    assert registry.execute(TOOL_NAME, {"query": "   "})["ok"] is False


def test_registry_rejects_unknown_backend():
    with pytest.raises(ValueError):
        ToolRegistry(backend="telepathy")


# -- real MPI integration --------------------------------------------------
@pytest.mark.skipif(shutil.which("mpiexec") is None,
                    reason="no MPI launcher installed")
def test_three_rank_pipeline_without_ollama(tmp_path):
    """Full coordinator -> agent -> coordinator -> tool -> agent flow."""
    results = tmp_path / "selftest.jsonl"
    env = dict(os.environ, BENCHMARK_WARMUP="0", BENCHMARK_REPETITIONS="1",
               LOG_LEVEL="WARNING")
    proc = subprocess.run(
        ["mpiexec", "-n", "3", sys.executable, "-m", "mcp_mpi_benchmark",
         "mpi", "--self-test", "--warmup", "0", "--repetitions", "1",
         "--results", str(results), "--no-launch"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert results.exists(), "self-test produced no records"

    import json
    rows = [json.loads(line) for line in results.read_text().splitlines()
            if line.strip()]
    assert rows, "no rows written"
    assert all(r["system"] == "mpi_selftest" for r in rows), \
        "self-test rows must be tagged so analysis excludes them"
    assert all(r["success"] for r in rows)
    assert all(r["valid_tool_call"] for r in rows)
    assert all(r["tool_latency_ms"] is not None and r["tool_latency_ms"] >= 0
               for r in rows)
    assert all(r["tool_roundtrip_ms"] >= r["tool_latency_ms"] for r in rows)
    assert all(r["serialization_ms"] > 0 for r in rows)
