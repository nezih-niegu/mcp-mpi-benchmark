"""JSON boundary: encoding, decoding, timing, exact payload sizing."""
import json

import pytest

from mcp_mpi_benchmark.common.messages import MalformedMessageError, Message, MessageType
from mcp_mpi_benchmark.common.serialization import (
    DeserializationError,
    decode,
    decode_message,
    decode_timed,
    encode,
    encode_message,
    encode_timed,
    payload_of_size,
)


def test_encode_produces_bytes_and_decode_inverts():
    obj = {"a": 1, "b": [1, 2, 3], "c": {"nested": True}, "d": None}
    assert decode(encode(obj)) == obj


def test_decode_accepts_str_and_bytes():
    blob = encode({"x": 1})
    assert decode(blob) == decode(blob.decode("utf-8"))


def test_unicode_survives_roundtrip():
    obj = {"text": "warp divergence — ½ occupancy ✓ 変数"}
    assert decode(encode(obj)) == obj


def test_timed_variants_report_positive_elapsed():
    blob, enc_ns = encode_timed({"k": "v" * 10000})
    obj, dec_ns = decode_timed(blob)
    assert enc_ns > 0 and dec_ns > 0
    assert obj["k"] == "v" * 10000


def test_message_roundtrip_through_wire_format():
    msg = Message(message_type=MessageType.USER_PROMPT, source_rank=0,
                  destination_rank=1, payload={"prompt": "How do warps work?"})
    blob, _ = encode_message(msg)
    restored, elapsed = decode_message(blob)
    assert isinstance(blob, bytes)
    assert restored.request_id == msg.request_id
    assert restored.payload["prompt"] == "How do warps work?"
    assert elapsed >= 0


def test_invalid_json_raises_deserialization_error():
    with pytest.raises(DeserializationError):
        decode(b"{not json")


def test_valid_json_but_invalid_envelope_raises_malformed():
    with pytest.raises(MalformedMessageError):
        decode_message(b'{"hello": "world"}')


def test_non_object_json_rejected_as_message():
    with pytest.raises(MalformedMessageError):
        decode_message(b'[1, 2, 3]')


@pytest.mark.parametrize("size", [32, 64, 1024, 10240, 102400, 1048576])
def test_payload_of_size_is_exact_on_the_wire(size):
    assert len(encode(payload_of_size(size))) == size


def test_payload_of_size_rejects_tiny_sizes():
    with pytest.raises(ValueError):
        payload_of_size(8)


def test_encoding_is_compact_no_whitespace():
    assert b", " not in encode({"a": 1, "b": 2})
    assert json.loads(encode({"a": 1, "b": 2})) == {"a": 1, "b": 2}
