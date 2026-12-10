import math

import numpy as np
import pytest

from fractal_flames.engine.variations import (
    VARIATION_INDEX,
    apply_variation_diamond,
    apply_variation_disc,
    apply_variation_handkerchief,
    apply_variation_heart,
    apply_variation_horseshoe,
    apply_variation_hyperbolic,
    apply_variation_linear,
    apply_variation_polar,
    apply_variation_sinusoidal,
    apply_variation_spherical,
    apply_variation_spiral,
    apply_variation_swirl,
    apply_variations,
)


def approx(x, y=None, rel=1e-6):
    if y is None:
        return pytest.approx(x, rel=rel)
    return pytest.approx((x, y), rel=rel)


class TestLinear:
    def test_identity(self):
        assert apply_variation_linear(1.0, 2.0) == approx(1.0, 2.0)

    def test_negative(self):
        assert apply_variation_linear(-3.0, 4.0) == approx(-3.0, 4.0)


class TestSinusoidal:
    def test_known_values(self):
        x, y = apply_variation_sinusoidal(math.pi / 2, 0.0)
        assert x == pytest.approx(1.0, rel=1e-6)
        assert y == pytest.approx(0.0, abs=1e-6)

    def test_symmetry(self):
        x1, y1 = apply_variation_sinusoidal(1.0, 2.0)
        x2, y2 = apply_variation_sinusoidal(-1.0, -2.0)
        assert x1 == pytest.approx(-x2, rel=1e-6)
        assert y1 == pytest.approx(-y2, rel=1e-6)


class TestSpherical:
    def test_unit_circle_is_identity(self):
        # r^2 = 1, so spherical(x,y) == (x,y)
        x, y = apply_variation_spherical(1.0, 0.0)
        assert x == pytest.approx(1.0, rel=1e-6)
        assert y == pytest.approx(0.0, abs=1e-6)

    def test_inversion(self):
        x, y = apply_variation_spherical(2.0, 0.0)
        assert x == pytest.approx(0.5, rel=1e-6)
        assert y == pytest.approx(0.0, abs=1e-6)

    def test_does_not_blow_up_near_origin(self):
        # Very small r should not raise; result may be large but finite
        x, y = apply_variation_spherical(1e-10, 1e-10)
        assert math.isfinite(x)
        assert math.isfinite(y)


class TestSwirl:
    def test_at_origin(self):
        x, y = apply_variation_swirl(0.0, 0.0)
        assert x == pytest.approx(0.0, abs=1e-9)
        assert y == pytest.approx(0.0, abs=1e-9)

    def test_output_norm_equals_input_norm(self):
        # Swirl is a rotation; it preserves the radius
        px, py = 3.0, 4.0
        x, y = apply_variation_swirl(px, py)
        r_in = math.sqrt(px**2 + py**2)
        r_out = math.sqrt(x**2 + y**2)
        assert r_out == pytest.approx(r_in, rel=1e-6)


class TestHorseshoe:
    def test_on_x_axis(self):
        # horseshoe(r, 0): x = (r^2 - 0) / r = r, y = 0
        x, y = apply_variation_horseshoe(2.0, 0.0)
        assert x == pytest.approx(2.0, rel=1e-6)
        assert y == pytest.approx(0.0, abs=1e-6)


class TestPolar:
    def test_known_angle(self):
        # polar(1, 0): theta/pi = 0, r-1 = 0 => (0, 0)
        x, y = apply_variation_polar(1.0, 0.0)
        assert x == pytest.approx(0.0, abs=1e-6)
        assert y == pytest.approx(0.0, abs=1e-6)

    def test_x_is_normalized_angle(self):
        px, py = 0.0, 1.0  # theta = pi/2
        x, _y = apply_variation_polar(px, py)
        assert x == pytest.approx(0.5, rel=1e-6)


class TestHandkerchief:
    def test_at_unit_x(self):
        # theta = 0, r = 1: x = sin(0+1)=sin(1), y = cos(0-1)=cos(-1)
        x, y = apply_variation_handkerchief(1.0, 0.0)
        r = 1.0
        theta = 0.0
        assert x == pytest.approx(r * math.sin(theta + r), rel=1e-6)
        assert y == pytest.approx(r * math.cos(theta - r), rel=1e-6)


class TestHeart:
    def test_at_origin(self):
        x, y = apply_variation_heart(0.0, 0.0)
        assert x == pytest.approx(0.0, abs=1e-9)
        assert y == pytest.approx(0.0, abs=1e-9)


class TestDisc:
    def test_at_unit_x(self):
        # theta = 0, r = 1: x = (0/pi)*sin(pi) = 0, y = (0/pi)*cos(pi) = 0
        x, y = apply_variation_disc(1.0, 0.0)
        theta = 0.0
        r = 1.0
        expected_x = (theta / math.pi) * math.sin(math.pi * r)
        expected_y = (theta / math.pi) * math.cos(math.pi * r)
        assert x == pytest.approx(expected_x, abs=1e-9)
        assert y == pytest.approx(expected_y, abs=1e-9)


class TestSpiral:
    def test_output_is_finite(self):
        x, y = apply_variation_spiral(1.0, 1.0)
        assert math.isfinite(x)
        assert math.isfinite(y)


class TestHyperbolic:
    def test_on_x_axis(self):
        # hyperbolic(r, 0): x = sin(0)/r = 0, y = cos(0)*r = r
        x, y = apply_variation_hyperbolic(2.0, 0.0)
        assert x == pytest.approx(0.0, abs=1e-6)
        assert y == pytest.approx(2.0, rel=1e-6)


class TestDiamond:
    def test_on_x_axis(self):
        # diamond(r, 0): x = sin(0)*cos(r), y = cos(0)*sin(r)
        x, y = apply_variation_diamond(2.0, 0.0)
        r, theta = 2.0, 0.0
        assert x == pytest.approx(math.sin(theta) * math.cos(r), abs=1e-6)
        assert y == pytest.approx(math.cos(theta) * math.sin(r), rel=1e-6)


class TestApplyVariations:
    def test_single_weight_linear(self):
        weights = np.zeros(12, dtype=np.float64)
        weights[VARIATION_INDEX["linear"]] = 1.0
        x, y = apply_variations(weights, 3.0, 4.0)
        assert x == pytest.approx(3.0, rel=1e-6)
        assert y == pytest.approx(4.0, rel=1e-6)

    def test_single_weight_sinusoidal(self):
        weights = np.zeros(12, dtype=np.float64)
        weights[VARIATION_INDEX["sinusoidal"]] = 1.0
        x, y = apply_variations(weights, 1.0, 2.0)
        assert x == pytest.approx(math.sin(1.0), rel=1e-6)
        assert y == pytest.approx(math.sin(2.0), rel=1e-6)

    def test_weights_sum_linearly(self):
        # 0.5 * linear + 0.5 * sinusoidal
        weights = np.zeros(12, dtype=np.float64)
        weights[VARIATION_INDEX["linear"]] = 0.5
        weights[VARIATION_INDEX["sinusoidal"]] = 0.5
        px, py = 1.0, 2.0
        x, y = apply_variations(weights, px, py)
        expected_x = 0.5 * px + 0.5 * math.sin(px)
        expected_y = 0.5 * py + 0.5 * math.sin(py)
        assert x == pytest.approx(expected_x, rel=1e-6)
        assert y == pytest.approx(expected_y, rel=1e-6)

    def test_zero_weights_returns_zero(self):
        weights = np.zeros(12, dtype=np.float64)
        x, y = apply_variations(weights, 5.0, 7.0)
        assert x == pytest.approx(0.0, abs=1e-9)
        assert y == pytest.approx(0.0, abs=1e-9)
