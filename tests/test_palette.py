import numpy as np
import pytest

from fractal_flames.render.palette import build_palette, random_palette, shift_palette


class TestBuildPalette:
    def test_shape(self):
        p = build_palette("default")
        assert p.shape == (256, 3)

    def test_dtype(self):
        p = build_palette("default")
        assert p.dtype == np.uint8

    def test_values_in_range(self):
        for name in ("default", "ice", "forest", "sunset", "monochrome"):
            p = build_palette(name)
            assert p.min() >= 0
            assert p.max() <= 255

    def test_all_presets_exist(self):
        for name in ("default", "ice", "forest", "sunset", "monochrome"):
            p = build_palette(name)
            assert p.shape == (256, 3)

    def test_unknown_preset_raises(self):
        with pytest.raises(ValueError):
            build_palette("nonexistent")

    def test_default_is_not_uniform(self):
        p = build_palette("default")
        # A meaningful palette must vary
        assert p.std() > 10


class TestRandomPalette:
    def test_shape(self):
        p = random_palette(seed=0)
        assert p.shape == (256, 3)

    def test_dtype(self):
        p = random_palette(seed=0)
        assert p.dtype == np.uint8

    def test_deterministic_with_seed(self):
        p1 = random_palette(seed=42)
        p2 = random_palette(seed=42)
        np.testing.assert_array_equal(p1, p2)

    def test_different_seeds_differ(self):
        p1 = random_palette(seed=1)
        p2 = random_palette(seed=2)
        assert not np.array_equal(p1, p2)

    def test_no_seed_does_not_raise(self):
        p = random_palette()
        assert p.shape == (256, 3)


class TestShiftPalette:
    def test_shape_preserved(self):
        p = build_palette("default")
        s = shift_palette(p, 10)
        assert s.shape == (256, 3)

    def test_zero_shift_is_identity(self):
        p = build_palette("default")
        np.testing.assert_array_equal(shift_palette(p, 0), p)

    def test_shift_wraps(self):
        p = build_palette("default")
        s = shift_palette(p, 256)
        np.testing.assert_array_equal(s, p)

    def test_partial_shift(self):
        p = build_palette("default")
        s = shift_palette(p, 1)
        np.testing.assert_array_equal(s[0], p[1])
        np.testing.assert_array_equal(s[255], p[0])
