"""Envelope schema, request ids, tag mapping, malformed input."""
import pytest

from mcp_mpi_benchmark.common.messages import (
    MESSAGE_TAGS,
    REQUIRED_FIELDS,
    TAG_SHUTDOWN,
    TAG_TO_MESSAGE_TYPE,
    TAG_TOOL_CALL,
    MalformedMessageError,
    Message,
    MessageType,
    new_request_id,
    tag_for,
)


def make(**kw):
    base = {"message_type": MessageType.TOOL_CALL, "source_rank": 1,
            "destination_rank": 2, "payload": {"name": "cuda_docs_search"}}
    base.update(kw)
    return Message(**base)


def test_envelope_has_every_required_field():
    d = make().to_dict()
    for field in REQUIRED_FIELDS:
        assert field in d


def test_request_ids_are_unique_and_uuid_shaped():
    ids = {new_request_id() for _ in range(1000)}
    assert len(ids) == 1000
    assert all(len(i) == 36 and i.count("-") == 4 for i in ids)


def test_roundtrip_preserves_fields():
    original = make()
    restored = Message.from_dict(original.to_dict())
    assert restored.request_id == original.request_id
    assert restored.message_type is MessageType.TOOL_CALL
    assert restored.payload == original.payload
    assert restored.timestamp_ns == original.timestamp_ns


def test_every_message_type_has_a_unique_tag():
    assert set(MESSAGE_TAGS) == set(MessageType)
    assert len(set(MESSAGE_TAGS.values())) == len(MessageType)
    assert TAG_TO_MESSAGE_TYPE[TAG_TOOL_CALL] is MessageType.TOOL_CALL
    assert MESSAGE_TAGS[MessageType.SHUTDOWN] == TAG_SHUTDOWN


def test_tag_for_accepts_enum_and_string():
    assert tag_for(MessageType.TOOL_RESULT) == tag_for("tool_result")


def test_message_tag_property_matches_mapping():
    for mt in MessageType:
        assert make(message_type=mt).tag == MESSAGE_TAGS[mt]


@pytest.mark.parametrize("missing", list(REQUIRED_FIELDS))
def test_missing_field_rejected(missing):
    raw = make().to_dict()
    raw.pop(missing)
    with pytest.raises(MalformedMessageError):
        Message.from_dict(raw)


@pytest.mark.parametrize("raw", [
    {"request_id": "x", "message_type": "not_a_type", "source_rank": 0,
     "destination_rank": 1, "timestamp_ns": 0, "payload": {}},
    {"request_id": "", "message_type": "tool_call", "source_rank": 0,
     "destination_rank": 1, "timestamp_ns": 0, "payload": {}},
    {"request_id": "x", "message_type": "tool_call", "source_rank": "zero",
     "destination_rank": 1, "timestamp_ns": 0, "payload": {}},
    {"request_id": "x", "message_type": "tool_call", "source_rank": 0,
     "destination_rank": 1, "timestamp_ns": 0, "payload": "not an object"},
])
def test_malformed_messages_rejected(raw):
    with pytest.raises(MalformedMessageError):
        Message.from_dict(raw)


def test_non_mapping_rejected():
    with pytest.raises(MalformedMessageError):
        Message.from_dict(["not", "a", "mapping"])


def test_reply_keeps_correlation_id_and_swaps_ranks():
    request = make()
    reply = request.reply(MessageType.TOOL_RESULT, {"ok": True})
    assert reply.request_id == request.request_id
    assert reply.source_rank == request.destination_rank
    assert reply.destination_rank == request.source_rank
    assert reply.message_type is MessageType.TOOL_RESULT
