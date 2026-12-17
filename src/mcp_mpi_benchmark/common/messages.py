"""JSON-RPC-inspired message schema shared by every rank.

Every message that crosses a process boundary in the MPI pipeline uses this
envelope.  The envelope is deliberately small: the benchmark measures the
serialization cost of the envelope + payload, so extra bookkeeping fields
would distort the numbers.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Mapping


class MessageType(str, Enum):
    """Supported message types (section 2 of the specification)."""

    DISCOVER_TOOLS = "discover_tools"
    TOOL_MANIFEST = "tool_manifest"
    USER_PROMPT = "user_prompt"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    FINAL_ANSWER = "final_answer"
    ERROR = "error"
    SHUTDOWN = "shutdown"


# --------------------------------------------------------------------------
# Explicit MPI tags.  One tag per message type keeps the receive side able to
# discriminate without unpacking the payload, which matters for the
# non-blocking receive loop in protocol.py.
# --------------------------------------------------------------------------
TAG_DISCOVER_TOOLS = 8
TAG_TOOL_MANIFEST = 9
TAG_PROMPT = 10
TAG_TOOL_CALL = 11
TAG_TOOL_RESULT = 12
TAG_FINAL_RESPONSE = 13
TAG_ERROR = 14
TAG_SHUTDOWN = 99

MESSAGE_TAGS: Dict[MessageType, int] = {
    MessageType.DISCOVER_TOOLS: TAG_DISCOVER_TOOLS,
    MessageType.TOOL_MANIFEST: TAG_TOOL_MANIFEST,
    MessageType.USER_PROMPT: TAG_PROMPT,
    MessageType.TOOL_CALL: TAG_TOOL_CALL,
    MessageType.TOOL_RESULT: TAG_TOOL_RESULT,
    MessageType.FINAL_ANSWER: TAG_FINAL_RESPONSE,
    MessageType.ERROR: TAG_ERROR,
    MessageType.SHUTDOWN: TAG_SHUTDOWN,
}

TAG_TO_MESSAGE_TYPE: Dict[int, MessageType] = {v: k for k, v in MESSAGE_TAGS.items()}

REQUIRED_FIELDS = (
    "request_id",
    "message_type",
    "source_rank",
    "destination_rank",
    "timestamp_ns",
    "payload",
)


class MalformedMessageError(ValueError):
    """Raised when an inbound object does not satisfy the envelope schema."""


def new_request_id() -> str:
    """Return a fresh request id (UUID4 string)."""
    return str(uuid.uuid4())


@dataclass
class Message:
    """The wire envelope.

    ``timestamp_ns`` is a *local* ``time.perf_counter_ns()`` reading taken on
    ``source_rank``.  It is kept for single-node diagnostics only; see
    section 10 of the README for why it must not be subtracted across hosts.
    """

    message_type: MessageType
    source_rank: int
    destination_rank: int
    payload: Dict[str, Any] = field(default_factory=dict)
    request_id: str = field(default_factory=new_request_id)
    timestamp_ns: int = field(default_factory=time.perf_counter_ns)

    # -- conversion --------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "message_type": self.message_type.value,
            "source_rank": self.source_rank,
            "destination_rank": self.destination_rank,
            "timestamp_ns": self.timestamp_ns,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Message":
        if not isinstance(raw, Mapping):
            raise MalformedMessageError(f"message must be a mapping, got {type(raw).__name__}")

        missing = [f for f in REQUIRED_FIELDS if f not in raw]
        if missing:
            raise MalformedMessageError(f"missing required field(s): {', '.join(missing)}")

        try:
            message_type = MessageType(raw["message_type"])
        except ValueError as exc:
            raise MalformedMessageError(f"unknown message_type: {raw['message_type']!r}") from exc

        for int_field in ("source_rank", "destination_rank", "timestamp_ns"):
            value = raw[int_field]
            if isinstance(value, bool) or not isinstance(value, int):
                raise MalformedMessageError(f"{int_field} must be an int, got {value!r}")

        if not isinstance(raw["request_id"], str) or not raw["request_id"]:
            raise MalformedMessageError("request_id must be a non-empty string")

        if not isinstance(raw["payload"], Mapping):
            raise MalformedMessageError("payload must be an object")

        return cls(
            message_type=message_type,
            source_rank=raw["source_rank"],
            destination_rank=raw["destination_rank"],
            payload=dict(raw["payload"]),
            request_id=raw["request_id"],
            timestamp_ns=raw["timestamp_ns"],
        )

    # -- helpers -----------------------------------------------------------
    @property
    def tag(self) -> int:
        return MESSAGE_TAGS[self.message_type]

    def reply(
        self,
        message_type: MessageType,
        payload: Dict[str, Any] | None = None,
        *,
        source_rank: int | None = None,
    ) -> "Message":
        """Build a response that keeps the same ``request_id`` (correlation id)."""
        return Message(
            message_type=message_type,
            source_rank=self.destination_rank if source_rank is None else source_rank,
            destination_rank=self.source_rank,
            payload=payload or {},
            request_id=self.request_id,
        )


def tag_for(message_type: MessageType | str) -> int:
    """Map a message type (or its string value) to its MPI tag."""
    if isinstance(message_type, str):
        message_type = MessageType(message_type)
    return MESSAGE_TAGS[message_type]
