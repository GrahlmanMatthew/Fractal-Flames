import numpy as np
import pytest
from fractal_flames.engine.camera import compute_bounds
from fractal_flames.engine.transform import random_transforms


def make_transforms(seed: int = 42) -> list:
    rng = np.random.default_rng(seed)
    return random_transforms(rng, 3)


class TestComputeBounds:
    def test_returns_four_floats(self):
        result = compute_bounds(make_transforms(), n_samples=500, seed=0)
        assert len(result) == 4
        xmin, xmax, ymin, ymax = result
        assert all(isinstance(v, float) for v in result)

    def test_xmin_less_than_xmax(self):
        xmin, xmax, ymin, ymax = compute_bounds(make_transforms(), n_samples=500, seed=0)
        assert xmin < xmax

    def test_ymin_less_than_ymax(self):
        xmin, xmax, ymin, ymax = compute_bounds(make_transforms(), n_samples=500, seed=0)
        assert ymin < ymax

    def test_padding_expands_bounds(self):
        transforms = make_transforms()
        b_no_pad = compute_bounds(transforms, n_samples=500, padding=0.0, seed=0)
        b_padded = compute_bounds(transforms, n_samples=500, padding=0.1, seed=0)
        xmin0, xmax0, ymin0, ymax0 = b_no_pad
        xmin1, xmax1, ymin1, ymax1 = b_padded
        assert xmin1 < xmin0
        assert xmax1 > xmax0
        assert ymin1 < ymin0
        assert ymax1 > ymax0

    def test_deterministic_with_same_seed(self):
        transforms = make_transforms()
        b1 = compute_bounds(transforms, n_samples=500, seed=7)
        b2 = compute_bounds(transforms, n_samples=500, seed=7)
        assert b1 == b2

    def test_escaping_points_are_excluded(self):
        # With a well-behaved transform set the bounds should be finite and reasonable
        xmin, xmax, ymin, ymax = compute_bounds(make_transforms(), n_samples=1000, seed=0)
        for v in (xmin, xmax, ymin, ymax):
            assert abs(v) < 1e5
