import numpy as np
import pytest

from fractal_flames.render.palette import build_palette
from fractal_flames.render.tone_map import apply_tone_mapping, downsample_2x


@pytest.fixture
def simple_histogram():
    """3x3 histogram with known hit counts."""
    hit_count = np.array(
        [
            [0.0, 100.0, 0.0],
            [50.0, 1000.0, 50.0],
            [0.0, 100.0, 0.0],
        ]
    )
    color_sum = np.array(
        [
            [0.0, 50.0, 0.0],
            [25.0, 500.0, 25.0],
            [0.0, 50.0, 0.0],
        ]
    )
    return hit_count, color_sum


class TestApplyToneMapping:
    def test_output_shape(self, simple_histogram):
        hit_count, color_sum = simple_histogram
        palette = build_palette("default")
        result = apply_tone_mapping(hit_count, color_sum, palette)
        assert result.shape == (3, 3, 3)

    def test_output_dtype(self, simple_histogram):
        hit_count, color_sum = simple_histogram
        palette = build_palette("default")
        result = apply_tone_mapping(hit_count, color_sum, palette)
        assert result.dtype == np.uint8

    def test_zero_hit_bins_are_black(self, simple_histogram):
        hit_count, color_sum = simple_histogram
        palette = build_palette("default")
        result = apply_tone_mapping(hit_count, color_sum, palette)
        # Corners have zero hits — must be black
        assert tuple(result[0, 0]) == (0, 0, 0)
        assert tuple(result[2, 2]) == (0, 0, 0)

    def test_brightest_bin_is_brightest_pixel(self, simple_histogram):
        hit_count, color_sum = simple_histogram
        palette = build_palette("default")
        result = apply_tone_mapping(hit_count, color_sum, palette)
        center_brightness = int(result[1, 1].sum())
        for r in range(3):
            for c in range(3):
                assert int(result[r, c].sum()) <= center_brightness + 1

    def test_all_zero_histogram_produces_black_image(self):
        hit_count = np.zeros((4, 4))
        color_sum = np.zeros((4, 4))
        palette = build_palette("default")
        result = apply_tone_mapping(hit_count, color_sum, palette)
        assert result.sum() == 0

    def test_values_in_valid_range(self, simple_histogram):
        hit_count, color_sum = simple_histogram
        palette = build_palette("monochrome")
        result = apply_tone_mapping(hit_count, color_sum, palette)
        assert result.min() >= 0
        assert result.max() <= 255


class TestDownsample2x:
    def test_shape_halved(self):
        img = np.zeros((64, 128, 3), dtype=np.uint8)
        result = downsample_2x(img)
        assert result.shape == (32, 64, 3)

    def test_dtype_preserved(self):
        img = np.zeros((4, 4, 3), dtype=np.uint8)
        result = downsample_2x(img)
        assert result.dtype == np.uint8

    def test_uniform_image_unchanged(self):
        img = np.full((4, 4, 3), 128, dtype=np.uint8)
        result = downsample_2x(img)
        np.testing.assert_array_equal(result, np.full((2, 2, 3), 128, dtype=np.uint8))

    def test_averaging(self):
        img = np.zeros((2, 2, 3), dtype=np.uint8)
        img[0, 0] = [100, 0, 0]
        img[0, 1] = [100, 0, 0]
        img[1, 0] = [100, 0, 0]
        img[1, 1] = [100, 0, 0]
        result = downsample_2x(img)
        assert result[0, 0, 0] == 100
