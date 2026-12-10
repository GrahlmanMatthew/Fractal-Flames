import numpy as np
import pytest

from fractal_flames.engine.iterator import run_chaos_game
from fractal_flames.engine.transform import pack_transforms, random_transforms


@pytest.fixture
def simple_transforms():
    rng = np.random.default_rng(42)
    return random_transforms(rng, 3)


@pytest.fixture
def packed(simple_transforms):
    return pack_transforms(simple_transforms)


@pytest.mark.slow
class TestRunChaosGame:
    def test_returns_two_arrays(self, packed):
        affines, var_matrix, probs, colors = packed
        result = run_chaos_game(
            affines,
            var_matrix,
            probs,
            colors,
            n_iterations=10_000,
            width=64,
            height=64,
            xmin=-2.0,
            xmax=2.0,
            ymin=-2.0,
            ymax=2.0,
            warmup=20,
            seed=0,
        )
        assert len(result) == 2

    def test_hit_count_shape(self, packed):
        affines, var_matrix, probs, colors = packed
        hit_count, color_sum = run_chaos_game(
            affines,
            var_matrix,
            probs,
            colors,
            n_iterations=10_000,
            width=64,
            height=48,
            xmin=-2.0,
            xmax=2.0,
            ymin=-2.0,
            ymax=2.0,
            warmup=20,
            seed=0,
        )
        assert hit_count.shape == (48, 64)
        assert color_sum.shape == (48, 64)

    def test_hit_count_is_non_negative(self, packed):
        affines, var_matrix, probs, colors = packed
        hit_count, _ = run_chaos_game(
            affines,
            var_matrix,
            probs,
            colors,
            n_iterations=50_000,
            width=64,
            height=64,
            xmin=-2.0,
            xmax=2.0,
            ymin=-2.0,
            ymax=2.0,
            warmup=20,
            seed=0,
        )
        assert (hit_count >= 0).all()

    def test_some_bins_are_hit(self, packed):
        affines, var_matrix, probs, colors = packed
        hit_count, _ = run_chaos_game(
            affines,
            var_matrix,
            probs,
            colors,
            n_iterations=50_000,
            width=64,
            height=64,
            xmin=-2.0,
            xmax=2.0,
            ymin=-2.0,
            ymax=2.0,
            warmup=20,
            seed=0,
        )
        assert hit_count.sum() > 0

    def test_color_sum_bounded(self, packed):
        affines, var_matrix, probs, colors = packed
        hit_count, color_sum = run_chaos_game(
            affines,
            var_matrix,
            probs,
            colors,
            n_iterations=50_000,
            width=64,
            height=64,
            xmin=-2.0,
            xmax=2.0,
            ymin=-2.0,
            ymax=2.0,
            warmup=20,
            seed=0,
        )
        # color values are in [0,1], so color_sum <= hit_count everywhere
        mask = hit_count > 0
        assert (color_sum[mask] >= 0).all()
        assert (color_sum[mask] <= hit_count[mask] + 1e-9).all()

    def test_total_hits_close_to_iterations(self, packed):
        affines, var_matrix, probs, colors = packed
        n_iter = 100_000
        hit_count, _ = run_chaos_game(
            affines,
            var_matrix,
            probs,
            colors,
            n_iterations=n_iter,
            width=256,
            height=256,
            xmin=-3.0,
            xmax=3.0,
            ymin=-3.0,
            ymax=3.0,
            warmup=20,
            seed=0,
        )
        # Some hits fall outside the viewport; total should be <= n_iter
        assert hit_count.sum() <= n_iter

    def test_deterministic_with_same_seed(self, packed):
        affines, var_matrix, probs, colors = packed
        kwargs = dict(
            n_iterations=10_000,
            width=32,
            height=32,
            xmin=-2.0,
            xmax=2.0,
            ymin=-2.0,
            ymax=2.0,
            warmup=20,
        )
        h1, c1 = run_chaos_game(affines, var_matrix, probs, colors, seed=5, **kwargs)
        h2, c2 = run_chaos_game(affines, var_matrix, probs, colors, seed=5, **kwargs)
        np.testing.assert_array_equal(h1, h2)
        np.testing.assert_array_equal(c1, c2)
