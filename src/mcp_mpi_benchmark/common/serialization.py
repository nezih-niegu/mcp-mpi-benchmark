"""Serialization boundary.

Every message crossing a rank boundary goes through ``json.dumps`` /
``json.loads`` here so that serialization cost is (a) real and (b) separately
measurable.  Nothing in the timed path may send live Python objects.
"""

from __future__ import annotations

import json
import time
from typing import Any, Mapping, Tuple

from .messages import MalformedMessageError, Message

ENCODING = "utf-8"


class DeserializationError(ValueError):
    """Raised when a byte string is not valid JSON."""


def encode(obj: Any) -> bytes:
    """Serialize ``obj`` to UTF-8 encoded JSON bytes."""
    return json.dumps(obj, separators=(",", ":")).encode(ENCODING)


def decode(blob: bytes | str) -> Any:
    """Deserialize UTF-8 JSON bytes back into Python objects."""
    if isinstance(blob, bytes):
        blob = blob.decode(ENCODING)
    try:
        return json.loads(blob)
    except json.JSONDecodeError as exc:
        raise DeserializationError(str(exc)) from exc


def encode_timed(obj: Any) -> Tuple[bytes, int]:
    """Return ``(payload, elapsed_ns)`` for a serialization."""
    start = time.perf_counter_ns()
    blob = encode(obj)
    return blob, time.perf_counter_ns() - start


def decode_timed(blob: bytes | str) -> Tuple[Any, int]:
    """Return ``(obj, elapsed_ns)`` for a deserialization."""
    start = time.perf_counter_ns()
    obj = decode(blob)
    return obj, time.perf_counter_ns() - start


def encode_message(message: Message) -> Tuple[bytes, int]:
    """Serialize a :class:`Message`, returning bytes and elapsed nanoseconds."""
    return encode_timed(message.to_dict())


def decode_message(blob: bytes | str) -> Tuple[Message, int]:
    """Deserialize into a validated :class:`Message`.

    Raises :class:`DeserializationError` for invalid JSON and
    :class:`MalformedMessageError` for JSON that does not match the envelope.
    """
    raw, elapsed = decode_timed(blob)
    if not isinstance(raw, Mapping):
        raise MalformedMessageError("top level JSON value must be an object")
    return Message.from_dict(raw), elapsed


def payload_of_size(n_bytes: int, *, fill: str = "x") -> dict:
    """Build a JSON object whose *serialized* size is exactly ``n_bytes``.

    Used by the transport microbenchmark so that 1 KiB really means 1 KiB on
    the wire rather than 1 KiB of Python object.
    """
    if n_bytes < 32:
        raise ValueError("payload size must be at least 32 bytes")
    envelope = {"seq": 0, "data": ""}
    overhead = len(encode(envelope))
    return {"seq": 0, "data": fill * (n_bytes - overhead)}
