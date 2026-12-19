"""Tests for protocol message packing and unpacking."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from vla_eval.protocol.image_codec import _PNG_COMPRESS_LEVEL, decode_image, encode_image
from vla_eval.protocol.messages import Message, MessageType, pack_message, unpack_message
from vla_eval.protocol.numpy_codec import decode_ndarray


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


def test_png_compress_level_changes_neither_pixels_nor_what_a_peer_can_read():
    rng = np.random.default_rng(0)
    ramp = np.linspace(0, 240, 64 * 48 * 3).reshape(64, 48, 3)
    arr = (ramp + rng.integers(0, 16, ramp.shape)).astype(np.uint8)  # compressible, not trivially so
    encoded = encode_image(arr, "png")

    def pillow_png(**params) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG", **params)
        return buf.getvalue()

    assert encoded["data"] == pillow_png(compress_level=_PNG_COMPRESS_LEVEL)
    # a peer on Pillow's default level reads this frame (plain PNG reader), and this codec reads that peer's
    np.testing.assert_array_equal(np.array(Image.open(io.BytesIO(encoded["data"]))), arr)
    assert pillow_png() != encoded["data"]
    np.testing.assert_array_equal(decode_image({**encoded, "data": pillow_png()}), arr)
