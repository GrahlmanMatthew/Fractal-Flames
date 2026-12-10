import math
from dataclasses import dataclass

import numpy as np

from fractal_flames.config.constants import NUM_VARIATIONS

_LINEAR_IDX = 0  # index of "linear" in VARIATION_NAMES


@dataclass
class Transform:
    affine: np.ndarray  # shape (2, 3): rows are [a,b,c] and [d,e,f]
    variation_weights: np.ndarray  # shape (NUM_VARIATIONS,)
    probability: float  # normalized selection weight
    color: float  # [0, 1] palette position


def random_transforms(rng: np.random.Generator, n_transforms: int) -> list[Transform]:
    transforms = []
    raw_probs = rng.uniform(0.5, 1.0, size=n_transforms)
    normalized_probs = raw_probs / raw_probs.sum()

    # Distribute translations on a circle so each transform's image occupies a
    # different spatial region. Copies are well-separated → self-similar structure
    # is visually obvious at multiple scales rather than overlapping into a blob.
    t_radius = rng.uniform(0.4, 0.8)
    t_angle_offset = rng.uniform(0.0, 2.0 * math.pi)

    for i in range(n_transforms):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        scale = rng.uniform(0.35, 0.60)  # small enough to show multiple recursion levels
        c, s = math.cos(angle) * scale, math.sin(angle) * scale
        affine = np.zeros((2, 3), dtype=np.float64)
        affine[:, :2] = np.array([[c, -s], [s, c]])
        t_angle = t_angle_offset + 2.0 * math.pi * i / n_transforms
        affine[0, 2] = t_radius * math.cos(t_angle)
        affine[1, 2] = t_radius * math.sin(t_angle)

        weights = np.zeros(NUM_VARIATIONS, dtype=np.float64)
        if i == 0:
            # Pure linear: anchors the IFS self-similar structure.
            weights[_LINEAR_IDX] = 1.0
        else:
            # Blend 60% linear + 40% nonlinear. Linear preserves IFS self-similarity;
            # nonlinear adds organic distortion without destroying the structure.
            # Spherical (circular arcs) heavily weighted, swirl (spirals) secondary,
            # sinusoidal (smooth) for variety. Blended with linear so IFS structure
            # survives — 35% linear keeps copies visible, 65% nonlinear gives the
            # circular flame character.
            _NONLINEAR = [1, 2, 3]  # sinusoidal, spherical, swirl
            _NONLINEAR_W = [1.0, 4.0, 2.0]
            total_w = sum(_NONLINEAR_W)
            r = rng.uniform(0.0, total_w)
            cumulative = 0.0
            nonlinear_idx = _NONLINEAR[0]
            for idx, w in zip(_NONLINEAR, _NONLINEAR_W, strict=False):
                cumulative += w
                if r <= cumulative:
                    nonlinear_idx = idx
                    break
            weights[_LINEAR_IDX] = 0.35
            weights[nonlinear_idx] = 0.65

        # Space colors evenly across [0,1] with small jitter so each transform
        # maps to a distinct palette region — makes recursive levels visually distinct.
        base = i / n_transforms
        jitter = rng.uniform(-0.3 / n_transforms, 0.3 / n_transforms)
        color = float(np.clip(base + jitter, 0.0, 1.0))

        transforms.append(
            Transform(
                affine=affine,
                variation_weights=weights,
                probability=float(normalized_probs[i]),
                color=color,
            )
        )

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


def add_symmetry(transforms: list[Transform], n: int) -> list[Transform]:
    """Add n-fold rotational symmetry by inserting n-1 pure-rotation transforms.

    Each rotation transform uses only the linear variation so it acts as a
    rigid rotation, forcing the whole attractor to have n-fold symmetry.
    """
    if n < 2:
        return transforms

    result = list(transforms)
    for k in range(1, n):
        theta = 2 * math.pi * k / n
        c, s = math.cos(theta), math.sin(theta)
        affine = np.array([[c, -s, 0.0], [s, c, 0.0]], dtype=np.float64)
        weights = np.zeros(NUM_VARIATIONS, dtype=np.float64)
        weights[_LINEAR_IDX] = 1.0
        result.append(
            Transform(
                affine=affine,
                variation_weights=weights,
                probability=1.0,  # renormalized below
                color=float(k) / n,
            )
        )

    # Rotation transforms get half the weight of original transforms so the
    # nonlinear variation character of the original transforms stays visible
    n_orig = len(transforms)
    n_rot = n - 1
    orig_w = 1.0
    rot_w = 0.5
    total_w = n_orig * orig_w + n_rot * rot_w
    return [
        Transform(
            t.affine,
            t.variation_weights,
            (orig_w if i < n_orig else rot_w) / total_w,
            t.color,
        )
        for i, t in enumerate(result)
    ]


def pack_transforms(
    transforms: list[Transform],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert transform list to flat NumPy arrays for the Numba-compiled loop."""
    affines = np.stack([t.affine for t in transforms]).astype(np.float64)
    var_matrix = np.stack([t.variation_weights for t in transforms]).astype(np.float64)
    raw_probs = np.array([t.probability for t in transforms], dtype=np.float64)
    probs_cumulative = np.cumsum(raw_probs)
    colors = np.array([t.color for t in transforms], dtype=np.float64)
    return affines, var_matrix, probs_cumulative, colors
