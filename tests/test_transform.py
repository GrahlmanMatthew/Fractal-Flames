import numpy as np
import pytest

from fractal_flames.config.constants import NUM_VARIATIONS
from fractal_flames.engine.transform import (
    Transform,
    pack_transforms,
    random_transforms,
    rotate_affine,
)


class TestTransform:
    def test_fields_exist(self):
        affine = np.eye(2, 3)
        weights = np.zeros(NUM_VARIATIONS)
        weights[0] = 1.0
        t = Transform(affine=affine, variation_weights=weights, probability=0.5, color=0.3)
        assert t.probability == 0.5
        assert t.color == 0.3
        assert t.affine.shape == (2, 3)
        assert t.variation_weights.shape == (NUM_VARIATIONS,)


class TestRandomTransforms:
    def test_returns_requested_count(self):
        rng = np.random.default_rng(42)
        transforms = random_transforms(rng, 3)
        assert len(transforms) == 3

    def test_probabilities_sum_to_one(self):
        rng = np.random.default_rng(0)
        transforms = random_transforms(rng, 4)
        total = sum(t.probability for t in transforms)
        assert total == pytest.approx(1.0, rel=1e-9)

    def test_colors_in_range(self):
        rng = np.random.default_rng(7)
        for t in random_transforms(rng, 5):
            assert 0.0 <= t.color <= 1.0

    def test_variation_weights_sum_to_one(self):
        rng = np.random.default_rng(99)
        for t in random_transforms(rng, 3):
            assert t.variation_weights.sum() == pytest.approx(1.0, rel=1e-9)

    def test_affine_shape(self):
        rng = np.random.default_rng(1)
        for t in random_transforms(rng, 2):
            assert t.affine.shape == (2, 3)

    def test_deterministic_with_same_seed(self):
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        t1 = random_transforms(rng1, 3)
        t2 = random_transforms(rng2, 3)
        for a, b in zip(t1, t2, strict=True):
            np.testing.assert_array_equal(a.affine, b.affine)
            assert a.color == b.color

    def test_different_seeds_differ(self):
        rng1 = np.random.default_rng(1)
        rng2 = np.random.default_rng(2)
        t1 = random_transforms(rng1, 3)
        t2 = random_transforms(rng2, 3)
        colors_equal = all(a.color == b.color for a, b in zip(t1, t2, strict=True))
        assert not colors_equal


class TestRotateAffine:
    def test_full_rotation_returns_to_original(self):
        rng = np.random.default_rng(5)
        transforms = random_transforms(rng, 1)
        original = transforms[0]
        rotated = rotate_affine(original, 2 * np.pi)
        np.testing.assert_allclose(rotated.affine[:, :2], original.affine[:, :2], atol=1e-10)

    def test_translation_preserved(self):
        rng = np.random.default_rng(5)
        t = random_transforms(rng, 1)[0]
        rotated = rotate_affine(t, 0.5)
        np.testing.assert_array_equal(rotated.affine[:, 2], t.affine[:, 2])

    def test_non_zero_rotation_changes_linear_part(self):
        rng = np.random.default_rng(10)
        t = random_transforms(rng, 1)[0]
        rotated = rotate_affine(t, np.pi / 4)
        assert not np.allclose(rotated.affine[:, :2], t.affine[:, :2])


class TestPackTransforms:
    def test_output_shapes(self):
        rng = np.random.default_rng(42)
        transforms = random_transforms(rng, 3)
        affines, var_matrix, probs, colors = pack_transforms(transforms)
        assert affines.shape == (3, 2, 3)
        assert var_matrix.shape == (3, NUM_VARIATIONS)
        assert probs.shape == (3,)
        assert colors.shape == (3,)

    def test_probabilities_are_cumulative(self):
        rng = np.random.default_rng(0)
        transforms = random_transforms(rng, 4)
        _, _, probs, _ = pack_transforms(transforms)
        assert probs[-1] == pytest.approx(1.0, rel=1e-9)
        # Must be strictly non-decreasing
        assert all(probs[i] <= probs[i + 1] for i in range(len(probs) - 1))

    def test_colors_match_transforms(self):
        rng = np.random.default_rng(3)
        transforms = random_transforms(rng, 3)
        _, _, _, colors = pack_transforms(transforms)
        for i, t in enumerate(transforms):
            assert colors[i] == pytest.approx(t.color)
