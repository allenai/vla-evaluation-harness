"""Tests for protocol message packing and unpacking."""

from __future__ import annotations

import numpy as np
import pytest

from vla_eval.protocol.image_codec import ImageFormat, decode_image, encode_image
from vla_eval import columns
from vla_eval.protocol.messages import Message, MessageType, pack_message, unpack_message
from vla_eval.protocol.numpy_codec import decode_ndarray, get_image_format, set_image_format


def test_pack_unpack_simple():
    msg = Message(type=MessageType.OBSERVATION, payload={"key": "value"}, seq=1)
    data = pack_message(msg)
    restored = unpack_message(data)
    assert restored.type == MessageType.OBSERVATION
    assert restored.payload["key"] == "value"
    assert restored.seq == 1


def test_pack_unpack_numpy():
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    msg = Message(type=MessageType.ACTION, payload={"actions": arr}, seq=5)
    data = pack_message(msg)
    restored = unpack_message(data)
    np.testing.assert_array_equal(restored.payload["actions"], arr)
    assert restored.payload["actions"].dtype == np.float32


def test_numpy_codec_rejects_object_dtype():
    bad = {"__ndarray__": True, "data": b"\x00", "dtype": "O", "shape": [1]}
    with pytest.raises(ValueError, match="Disallowed numpy dtype"):
        decode_ndarray(bad)


def test_numpy_2d_roundtrip():
    arr = np.random.rand(16, 7).astype(np.float32)
    msg = Message(type=MessageType.ACTION, payload={"chunk": arr}, seq=0)
    restored = unpack_message(pack_message(msg))
    np.testing.assert_array_almost_equal(restored.payload["chunk"], arr)


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_png_image_roundtrip(channels):
    arr = np.arange(4 * 5 * channels, dtype=np.uint8).reshape(4, 5, channels)
    np.testing.assert_array_equal(decode_image(encode_image(arr, "png")), arr)


def test_image_format_encodes_single_images_not_stacked_columns():
    """A vector benchmark's ``[N, H, W, C]`` column is no HWC image: it travels raw whatever the format."""
    frame = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    one = {"images": {"head": frame}}
    batch = columns.stack([one, one])  # as a VectorStepBenchmark builds its observations
    assert batch["images"]["head"].shape == (2, 8, 8, 3)

    formats: tuple[ImageFormat, ...] = ("png", "jpeg", "raw")

    def packed(payload: dict, fmt: ImageFormat) -> bytes:
        set_image_format(fmt)
        return pack_message(Message(MessageType.OBSERVATION, payload, seq=1, timestamp=0.0))

    previous = get_image_format()
    try:
        assert len({packed(one, fmt) for fmt in formats}) == 3
        assert len({packed(batch, fmt) for fmt in formats}) == 1
        restored = unpack_message(packed(batch, "jpeg")).payload["images"]["head"]
    finally:
        set_image_format(previous)
    np.testing.assert_array_equal(restored, batch["images"]["head"])
