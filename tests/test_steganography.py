import math
import tracemalloc

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from modules.steganography import lsb_stego


def _reference_mse_psnr(original: np.ndarray, modified: np.ndarray):
    diff = original.astype(np.float64) - modified.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return 0.0, lsb_stego.MAX_PSNR
    psnr = 10.0 * math.log10((255.0 ** 2) / mse)
    return mse, min(psnr, lsb_stego.MAX_PSNR)


@st.composite
def _lsb_image_pairs(draw):
    height = draw(st.integers(min_value=1, max_value=12))
    width = draw(st.integers(min_value=1, max_value=12))
    sample_count = height * width * 3
    samples = draw(
        st.lists(
            st.integers(min_value=0, max_value=255),
            min_size=sample_count,
            max_size=sample_count,
        )
    )
    flips = draw(
        st.lists(
            st.booleans(),
            min_size=sample_count,
            max_size=sample_count,
        )
    )
    original = np.asarray(samples, dtype=np.uint8).reshape(height, width, 3)
    modified = original.copy()
    modified.reshape(-1)[np.asarray(flips, dtype=bool)] ^= np.uint8(1)
    return original, modified


@given(_lsb_image_pairs())
@settings(max_examples=150, deadline=None)
def test_count_based_mse_matches_original_for_lsb_changes(image_pair):
    original, modified = image_pair
    assert lsb_stego._mse_psnr(original, modified) == _reference_mse_psnr(
        original, modified
    )


def test_count_based_mse_peak_extra_memory_under_15_bytes_per_8mp_pixel():
    pixels = 8_000_000
    original = np.zeros((2_000, 4_000, 3), dtype=np.uint8)
    modified = original.copy()
    modified[0, 0, 0] = 1

    tracemalloc.start()
    try:
        lsb_stego._mse_psnr(original, modified)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < pixels * 15


def test_image_size_is_checked_before_decode(monkeypatch):
    class DeferredImage:
        format = "PNG"

        def __init__(self):
            self.size_checked = False

        @property
        def size(self):
            self.size_checked = True
            return 10, 10

        def load(self):
            assert self.size_checked

    image = DeferredImage()
    monkeypatch.setattr(lsb_stego.Image, "open", lambda _: image)

    assert lsb_stego._open_lossless_image(b"synthetic-image") is image


def test_decompression_bomb_error_becomes_value_error(monkeypatch):
    def raise_bomb(_):
        raise lsb_stego.Image.DecompressionBombError("synthetic oversized image")

    monkeypatch.setattr(lsb_stego.Image, "open", raise_bomb)

    with pytest.raises(ValueError, match="الحد الآمن"):
        lsb_stego._open_lossless_image(b"synthetic-image")
