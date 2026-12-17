"""Experiment B: transport-only microbenchmark.

This is the experiment that actually isolates middleware overhead.  Both
transports move the *same* JSON-RPC-shaped payloads and both peers do the
*same* work (decode the request, build a response object, encode it), so the
only difference left is the transport itself:

    JSON + local HTTP/1.1 (MCP Streamable-HTTP shaped)   <->   JSON + MPI

Measurement discipline
----------------------
* Every latency is a **round trip measured on one rank**, so no cross-process
  clock comparison is ever needed (section 10).
* Client-side ``json.dumps``/``json.loads`` is timed separately from the wire.
* Non-blocking ``Isend``/``Irecv`` are used and completed with ``Request.Wait``
  (MPI-internal blocking) rather than a Python poll loop, so the poll interval
  of the pipeline transport does not leak into the transport numbers.
* Barriers only separate payload configurations, never individual messages.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mpi4py import MPI

from ..common.config import Config
from ..common.logging_utils import JsonlWriter, get_logger, log_event
from ..common.metrics import NS_PER_MS, describe
from ..common.serialization import decode, encode, payload_of_size

TAG_ECHO = 77
TAG_DONE = 78

EXPERIMENT = "transport"


# --------------------------------------------------------------------------
# HTTP side: a loopback JSON-RPC echo server shaped like an MCP endpoint
# --------------------------------------------------------------------------
class _EchoHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"          # keep-alive, like a real MCP session

    def setup(self) -> None:  # noqa: D102
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        request = json.loads(body)
        response = json.dumps(
            {"jsonrpc": "2.0", "id": request.get("id"),
             "result": request.get("params", {})},
            separators=(",", ":")).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, *args) -> None:  # silence per-request logging
        return


class LoopbackJSONRPCServer:
    """Threaded HTTP server used as the MCP-style transport reference."""

    def __init__(self, host: str = "127.0.0.1"):
        self.server = ThreadingHTTPServer((host, 0), _EchoHandler)
        self.server.daemon_threads = True
        self.host, self.port = self.server.server_address[:2]
        self._thread = threading.Thread(target=self.server.serve_forever,
                                        kwargs={"poll_interval": 0.01}, daemon=True)

    def start(self) -> "LoopbackJSONRPCServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@dataclass
class Sample:
    serialize_ns: int
    transport_ns: int
    deserialize_ns: int
    wire_bytes: int

    @property
    def roundtrip_ns(self) -> int:
        return self.serialize_ns + self.transport_ns + self.deserialize_ns


def _request_obj(seq: int, size_bytes: int) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": seq, "method": "tools/call",
            "params": payload_of_size(size_bytes)}


# --------------------------------------------------------------------------
# HTTP client path
# --------------------------------------------------------------------------
def http_roundtrip(conn, url_path: str, seq: int, size_bytes: int) -> Sample:

    obj = _request_obj(seq, size_bytes)
    t0 = time.perf_counter_ns()
    blob = encode(obj)
    t1 = time.perf_counter_ns()
    conn.request("POST", url_path, body=blob,
                 headers={"Content-Type": "application/json",
                          "Content-Length": str(len(blob)),
                          "Accept": "application/json, text/event-stream"})
    response = conn.getresponse()
    raw = response.read()
    t2 = time.perf_counter_ns()
    decode(raw)
    t3 = time.perf_counter_ns()
    return Sample(serialize_ns=t1 - t0, transport_ns=t2 - t1,
                  deserialize_ns=t3 - t2, wire_bytes=len(blob))


def run_http_series(size_bytes: int, warmup: int, repetitions: int
                    ) -> Tuple[List[Sample], Dict[str, Any]]:
    import http.client

    server = LoopbackJSONRPCServer().start()
    conn = http.client.HTTPConnection(server.host, server.port, timeout=30)
    conn.connect()
    try:
        conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass

    samples: List[Sample] = []
    try:
        for i in range(warmup):
            http_roundtrip(conn, "/mcp", i, size_bytes)
        for i in range(repetitions):
            samples.append(http_roundtrip(conn, "/mcp", i, size_bytes))
    finally:
        conn.close()
        server.stop()
    return samples, {"endpoint": f"http://{server.host}:{server.port}/mcp",
                     "tcp_nodelay": True, "keep_alive": True}


# --------------------------------------------------------------------------
# MPI client path
# --------------------------------------------------------------------------
def mpi_roundtrip(comm: "MPI.Comm", peer: int, seq: int, size_bytes: int) -> Sample:
    obj = _request_obj(seq, size_bytes)
    t0 = time.perf_counter_ns()
    blob = encode(obj)
    t1 = time.perf_counter_ns()

    comm.Isend([blob, MPI.BYTE], dest=peer, tag=TAG_ECHO).Wait()
    status = MPI.Status()
    comm.Probe(source=peer, tag=TAG_ECHO, status=status)
    count = status.Get_count(MPI.BYTE)
    buf = bytearray(count)
    comm.Irecv([buf, MPI.BYTE], source=peer, tag=TAG_ECHO).Wait()
    t2 = time.perf_counter_ns()

    decode(bytes(buf))
    t3 = time.perf_counter_ns()
    return Sample(serialize_ns=t1 - t0, transport_ns=t2 - t1,
                  deserialize_ns=t3 - t2, wire_bytes=len(blob))


def mpi_echo_worker(comm: "MPI.Comm", driver: int) -> None:
    """Peer side of the ping-pong.

    Performs the *same* decode + re-encode work as the HTTP handler, so the
    comparison measures transports rather than asymmetric server work.
    """
    status = MPI.Status()
    while True:
        comm.Probe(source=driver, tag=MPI.ANY_TAG, status=status)
        tag = status.Get_tag()
        count = status.Get_count(MPI.BYTE)
        buf = bytearray(count)
        comm.Recv([buf, MPI.BYTE], source=driver, tag=tag)
        if tag == TAG_DONE:
            return
        request = decode(bytes(buf))
        response = encode({"jsonrpc": "2.0", "id": request.get("id"),
                           "result": request.get("params", {})})
        comm.Isend([response, MPI.BYTE], dest=driver, tag=TAG_ECHO).Wait()


def idle_worker(comm: "MPI.Comm", driver: int) -> None:
    """Spare ranks sleep instead of spinning, so they do not steal CPU.

    This matters on an oversubscribed node: a rank spinning inside
    ``Barrier`` would contend with the two ranks being measured.
    """
    status = MPI.Status()
    while True:
        if comm.Iprobe(source=driver, tag=TAG_DONE, status=status):
            count = status.Get_count(MPI.BYTE)
            buf = bytearray(count)
            comm.Recv([buf, MPI.BYTE], source=driver, tag=TAG_DONE)
            return
        time.sleep(0.005)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def environment_metadata(comm: "MPI.Comm") -> Dict[str, Any]:
    cpu_count = os.cpu_count() or 1
    return {
        "host": platform.node(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": cpu_count,
        "n_ranks": comm.Get_size(),
        "oversubscribed": comm.Get_size() > cpu_count,
        "mpi_library": MPI.Get_library_version().strip().splitlines()[0],
        "mpi_processor": MPI.Get_processor_name(),
    }


def _write_samples(sink: JsonlWriter, transport: str, size_bytes: int,
                   samples: List[Sample], meta: Dict[str, Any],
                   env: Dict[str, Any]) -> None:
    for i, s in enumerate(samples):
        sink.write({
            "system": f"transport_{transport}",
            "experiment": EXPERIMENT,
            "transport": transport,
            "payload_bytes": size_bytes,
            "wire_bytes": s.wire_bytes,
            "iteration": i,
            "phase": "measured",
            "success": True,
            "serialization_ms": (s.serialize_ns + s.deserialize_ns) / NS_PER_MS,
            "encode_ms": s.serialize_ns / NS_PER_MS,
            "decode_ms": s.deserialize_ns / NS_PER_MS,
            "communication_ms": s.transport_ns / NS_PER_MS,
            "roundtrip_ms": s.roundtrip_ns / NS_PER_MS,
            "total_ms": s.roundtrip_ns / NS_PER_MS,
            "env": env,
            **meta,
        })


def run(config: Config, *, repetitions: Optional[int] = None,
        warmup: Optional[int] = None, results_path: Optional[Path] = None,
        sizes: Optional[List[int]] = None) -> Optional[Dict[str, Any]]:
    """Run the microbenchmark.  Rank 0 drives; rank ``tool_rank`` echoes."""
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    driver = int(config.get("mpi.coordinator_rank", 0))
    peer = int(config.get("mpi.tool_rank", 2))
    if comm.Get_size() <= peer:
        peer = comm.Get_size() - 1
    if peer == driver:
        if rank == driver:
            raise RuntimeError("transport benchmark needs at least 2 MPI ranks")
        return None

    sizes = sizes or list(config.get("transport.payload_sizes"))
    warmup = int(config.get("transport.warmup", 30) if warmup is None else warmup)
    repetitions = int(config.get("transport.repetitions", 200)
                      if repetitions is None else repetitions)
    results_path = results_path or (config.resolve_path("benchmark.results_dir") /
                                    "transport_results.jsonl")

    if rank == peer:
        mpi_echo_worker(comm, driver)
        comm.Barrier()
        return None
    if rank != driver:
        idle_worker(comm, driver)
        comm.Barrier()
        return None

    logger = get_logger("transport", rank, level=config.get("logging.level", "INFO"),
                        log_dir=config.resolve_path("logging.dir"))
    env = environment_metadata(comm)
    if env["oversubscribed"]:
        log_event(logger, "oversubscription_warning",
                  cpu_count=env["cpu_count"], n_ranks=env["n_ranks"],
                  note="MPI latency is scheduler-bound when ranks exceed cores")

    summary: Dict[str, Any] = {"env": env, "sizes": {}}
    with JsonlWriter(results_path) as sink:
        for size_bytes in sizes:
            # --- MPI ------------------------------------------------------
            for i in range(warmup):
                mpi_roundtrip(comm, peer, i, size_bytes)
            mpi_samples = [mpi_roundtrip(comm, peer, i, size_bytes)
                           for i in range(repetitions)]
            _write_samples(sink, "mpi", size_bytes, mpi_samples,
                           {"peer_rank": peer}, env)

            # --- HTTP -----------------------------------------------------
            http_samples, http_meta = run_http_series(size_bytes, warmup, repetitions)
            _write_samples(sink, "http", size_bytes, http_samples, http_meta, env)

            mpi_rt = describe([s.roundtrip_ns / NS_PER_MS for s in mpi_samples])
            http_rt = describe([s.roundtrip_ns / NS_PER_MS for s in http_samples])
            summary["sizes"][size_bytes] = {
                "mpi": mpi_rt, "http": http_rt,
                "speedup_median": (http_rt["median"] / mpi_rt["median"]
                                   if mpi_rt["median"] else None),
            }
            log_event(logger, "payload_complete", payload_bytes=size_bytes,
                      mpi_p50_ms=mpi_rt["median"], http_p50_ms=http_rt["median"],
                      n=repetitions)

    # Release the peer and any idle ranks, then close the phase with a barrier.
    for other in range(comm.Get_size()):
        if other != driver:
            comm.Isend([b"{}", MPI.BYTE], dest=other, tag=TAG_DONE).Wait()
    comm.Barrier()

    summary["results_path"] = str(results_path)
    summary["repetitions"] = repetitions
    summary["warmup"] = warmup
    return summary
