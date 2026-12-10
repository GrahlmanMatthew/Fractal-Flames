from dataclasses import dataclass
import numpy as np
from fractal_flames.config.constants import NUM_VARIATIONS, VARIATION_NAMES


@dataclass
class Transform:
    affine: np.ndarray           # shape (2, 3): rows are [a,b,c] and [d,e,f]
    variation_weights: np.ndarray  # shape (NUM_VARIATIONS,)
    probability: float           # normalized selection weight
    color: float                 # [0, 1] palette position


def random_transforms(rng: np.random.Generator, n_transforms: int) -> list[Transform]:
    transforms = []
    raw_probs = rng.uniform(0.1, 1.0, size=n_transforms)
    normalized_probs = raw_probs / raw_probs.sum()

    for i in range(n_transforms):
        # Affine: moderate values to keep the attractor bounded
        affine = np.zeros((2, 3), dtype=np.float64)
        affine[:, :2] = rng.uniform(-1.0, 1.0, size=(2, 2)) * 0.8
        affine[:, 2] = rng.uniform(-0.5, 0.5, size=2)

        # Pick 1-3 variations and assign weights that sum to 1
        n_active = rng.integers(1, 4)
        indices = rng.choice(NUM_VARIATIONS, size=n_active, replace=False)
        raw_weights = rng.uniform(0.1, 1.0, size=n_active)
        weights = np.zeros(NUM_VARIATIONS, dtype=np.float64)
        weights[indices] = raw_weights / raw_weights.sum()

        transforms.append(Transform(
            affine=affine,
            variation_weights=weights,
            probability=float(normalized_probs[i]),
            color=float(rng.uniform(0.0, 1.0)),
        ))

    return transforms


def rotate_affine(transform: Transform, theta: float) -> Transform:
    """Return a copy of transform with its linear part rotated by theta radians."""
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s], [s, c]], dtype=np.float64)
    new_affine = transform.affine.copy()
    new_affine[:, :2] = rotation @ transform.affine[:, :2]
    return Transform(
        affine=new_affine,
        variation_weights=transform.variation_weights,
        probability=transform.probability,
        color=transform.color,
    )


def pack_transforms(
    transforms: list[Transform],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert transform list to flat NumPy arrays for the Numba-compiled loop."""
    n = len(transforms)
    affines = np.stack([t.affine for t in transforms]).astype(np.float64)
    var_matrix = np.stack([t.variation_weights for t in transforms]).astype(np.float64)
    raw_probs = np.array([t.probability for t in transforms], dtype=np.float64)
    probs_cumulative = np.cumsum(raw_probs)
    colors = np.array([t.color for t in transforms], dtype=np.float64)
    return affines, var_matrix, probs_cumulative, colors
