"""MPI transport for the MCP-like message protocol.

Design notes
------------
* Messages are serialized to JSON **bytes** and moved with the MPI buffer API
  (``Isend``/``Irecv`` over ``MPI.BYTE``).  The lowercase ``send``/``recv``
  helpers of mpi4py would pickle Python objects, which would both hide the
  serialization cost the benchmark is trying to measure and violate section 2.
* Sizes are discovered with ``Iprobe`` + ``Get_count`` so no separate length
  message is needed - one message on the wire per logical message.
* No collective call ever appears inside the timed request path.  Barriers are
  used only around whole benchmark phases (section 3).
* Every receive is bounded by a timeout, so a hung rank surfaces as a recorded
  ``timeout`` instead of a deadlocked job.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from mpi4py import MPI

from ..common.messages import (
    MESSAGE_TAGS,
    TAG_TO_MESSAGE_TYPE,
    MalformedMessageError,
    Message,
    MessageType,
)
from ..common.serialization import (
    DeserializationError,
    decode_message,
    encode_message,
)

#: Short spin before yielding.  On an oversubscribed node (more ranks than
#: cores) a pure spin-wait starves the peer that is supposed to reply, so the
#: poll loop degrades to a sleep after the spin budget is exhausted.
SPIN_ITERATIONS = 200
SLEEP_SECONDS = 0.0002


class ProtocolTimeout(TimeoutError):
    """A receive did not complete within its deadline."""


class ShutdownRequested(Exception):
    """A SHUTDOWN message was received; the worker loop should exit."""


@dataclass
class SendStats:
    serialization_ns: int
    transport_ns: int
    n_bytes: int


@dataclass
class RecvStats:
    deserialization_ns: int
    wait_ns: int
    transport_ns: int
    n_bytes: int
    source: int
    tag: int


class MPITransport:
    """Message-oriented wrapper around an MPI communicator."""

    def __init__(self, comm: "MPI.Comm", *, default_timeout: float = 120.0):
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.default_timeout = default_timeout

    # -- send --------------------------------------------------------------
    def send(self, message: Message, dest: Optional[int] = None) -> SendStats:
        """Serialize and dispatch ``message`` with a non-blocking send."""
        destination = message.destination_rank if dest is None else dest
        blob, ser_ns = encode_message(message)
        start = time.perf_counter_ns()
        request = self.comm.Isend([blob, MPI.BYTE], dest=destination, tag=message.tag)
        self._wait(request)
        transport_ns = time.perf_counter_ns() - start
        return SendStats(serialization_ns=ser_ns, transport_ns=transport_ns,
                         n_bytes=len(blob))

    # -- receive -----------------------------------------------------------
    def recv(self, *, source: int = MPI.ANY_SOURCE, tag: int = MPI.ANY_TAG,
             timeout: Optional[float] = None) -> Tuple[Message, RecvStats]:
        """Block (with timeout) until one message arrives.

        ``wait_ns`` measures idle time waiting for the peer and is *not*
        counted as communication overhead; ``transport_ns`` measures the
        actual buffer transfer once the message is known to be pending.
        """
        deadline = time.perf_counter() + (self.default_timeout if timeout is None else timeout)
        status = MPI.Status()
        wait_start = time.perf_counter_ns()
        spins = 0
        while True:
            if self.comm.Iprobe(source=source, tag=tag, status=status):
                break
            if time.perf_counter() > deadline:
                raise ProtocolTimeout(
                    f"rank {self.rank}: no message from source={source} tag={tag} "
                    f"within {self.default_timeout if timeout is None else timeout:.1f}s")
            spins += 1
            if spins > SPIN_ITERATIONS:
                time.sleep(SLEEP_SECONDS)
        wait_ns = time.perf_counter_ns() - wait_start

        count = status.Get_count(MPI.BYTE)
        actual_source = status.Get_source()
        actual_tag = status.Get_tag()

        transport_start = time.perf_counter_ns()
        buf = bytearray(count)
        request = self.comm.Irecv([buf, MPI.BYTE], source=actual_source, tag=actual_tag)
        self._wait(request)
        transport_ns = time.perf_counter_ns() - transport_start

        try:
            message, deser_ns = decode_message(bytes(buf))
        except (DeserializationError, MalformedMessageError):
            raise

        stats = RecvStats(deserialization_ns=deser_ns, wait_ns=wait_ns,
                          transport_ns=transport_ns, n_bytes=count,
                          source=actual_source, tag=actual_tag)
        if message.message_type is MessageType.SHUTDOWN:
            raise ShutdownRequested(message.payload.get("reason", "shutdown"))
        return message, stats

    def try_recv(self, *, source: int = MPI.ANY_SOURCE, tag: int = MPI.ANY_TAG
                 ) -> Optional[Tuple[Message, RecvStats]]:
        """Non-blocking peek; returns ``None`` when nothing is pending."""
        if not self.comm.Iprobe(source=source, tag=tag):
            return None
        return self.recv(source=source, tag=tag, timeout=1.0)

    # -- helpers -----------------------------------------------------------
    def _wait(self, request) -> None:
        """Complete a request, yielding the core while it is outstanding."""
        spins = 0
        while not request.Test():
            spins += 1
            if spins > SPIN_ITERATIONS:
                time.sleep(SLEEP_SECONDS)

    def broadcast_shutdown(self, ranks, reason: str = "benchmark_complete") -> None:
        """Send SHUTDOWN to every persistent worker (section 19)."""
        for dest in ranks:
            if dest == self.rank:
                continue
            try:
                self.send(Message(message_type=MessageType.SHUTDOWN,
                                  source_rank=self.rank, destination_rank=dest,
                                  payload={"reason": reason}), dest=dest)
            except Exception:  # noqa: BLE001 - shutdown must never raise
                pass

    def drain(self, seconds: float = 0.2) -> int:
        """Discard any messages still in flight (used during teardown)."""
        dropped = 0
        deadline = time.perf_counter() + seconds
        status = MPI.Status()
        while time.perf_counter() < deadline:
            if self.comm.Iprobe(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status):
                count = status.Get_count(MPI.BYTE)
                buf = bytearray(count)
                self.comm.Recv([buf, MPI.BYTE], source=status.Get_source(),
                               tag=status.Get_tag())
                dropped += 1
            else:
                time.sleep(0.001)
        return dropped


def tag_of(message_type: MessageType) -> int:
    return MESSAGE_TAGS[message_type]


def message_type_of(tag: int) -> Optional[MessageType]:
    return TAG_TO_MESSAGE_TYPE.get(tag)


def make_message(message_type: MessageType, source: int, dest: int,
                 payload: Optional[Dict[str, Any]] = None,
                 request_id: Optional[str] = None) -> Message:
    msg = Message(message_type=message_type, source_rank=source,
                  destination_rank=dest, payload=payload or {})
    if request_id:
        msg.request_id = request_id
    return msg
