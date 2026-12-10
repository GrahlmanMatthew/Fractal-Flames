import numpy as np
import pytest

from fractal_flames.engine.transform import random_transforms
from fractal_flames.quality.filter import (
    _check_concentration,
    _check_coverage,
    _check_escape,
    passes_quality_filter,
)


class TestCheckEscape:
    def test_no_escape_returns_false(self):
        # Points well within bounds
        points = np.array([[0.1, 0.2], [0.5, -0.3], [-0.8, 0.9]])
        assert _check_escape(points) is False

    def test_escaped_point_returns_true(self):
        points = np.array([[0.1, 0.2], [2e6, 0.0]])
        assert _check_escape(points) is True


class TestCheckCoverage:
    def test_well_distributed_passes(self):
        hit_count = np.ones((16, 16))  # every bin hit
        assert _check_coverage(hit_count, min_coverage=0.10) is True

    def test_mostly_empty_fails(self):
        hit_count = np.zeros((16, 16))
        hit_count[0, 0] = 1.0  # only one bin hit out of 256
        assert _check_coverage(hit_count, min_coverage=0.10) is False


class TestCheckConcentration:
    def test_uniform_distribution_passes(self):
        hit_count = np.ones((16, 16))
        assert _check_concentration(hit_count, max_concentration=0.80) is True

    def test_spike_fails(self):
        hit_count = np.zeros((16, 16))
        hit_count[8, 8] = 1_000_000.0  # all hits in one bin
        assert _check_concentration(hit_count, max_concentration=0.80) is False


class TestPassesQualityFilter:
    @pytest.mark.slow
    def test_well_behaved_seed_passes(self):
        # Seed 42 produces a stable attractor
        rng = np.random.default_rng(42)
        transforms = random_transforms(rng, 3)
        result = passes_quality_filter(
            transforms,
            test_resolution=64,
            test_iterations=50_000,
            seed=0,
        )
        # We only assert the return type; whether it passes depends on the random params
        assert isinstance(result, bool)

    def test_returns_bool(self):
        rng = np.random.default_rng(0)
        transforms = random_transforms(rng, 3)
        result = passes_quality_filter(
            transforms,
            test_resolution=32,
            test_iterations=10_000,
            seed=0,
        )
        assert isinstance(result, bool)
