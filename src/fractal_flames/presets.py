"""
Known-good fractal flame configurations.

Each preset is a list of dicts with keys:
  affine   - [[a,b,c],[d,e,f]]  (2×3 row-major)
  variation - name string from VARIATION_NAMES
  weight   - probability weight (unnormalized)
  color    - float [0, 1]

These produce recognisable fractal flame shapes and are useful both as
examples and as a sanity-check for the rendering pipeline.
"""
from __future__ import annotations

import numpy as np

from fractal_flames.config.constants import NUM_VARIATIONS, VARIATION_NAMES
from fractal_flames.engine.transform import Transform

_VARIATION_INDEX = {name: i for i, name in enumerate(VARIATION_NAMES)}

_RAW: dict[str, list[dict]] = {
    # Trefoil: three sinusoidal copies arranged at 120° produce a three-petal structure.
    "trefoil": [
        {
            "affine": [[0.5, 0.0, 0.0], [0.0, 0.5, 0.5]],
            "variation": "sinusoidal",
            "weight": 1.0,
            "color": 0.0,
        },
        {
            "affine": [[0.5, 0.0, -0.433], [0.0, 0.5, -0.25]],
            "variation": "sinusoidal",
            "weight": 1.0,
            "color": 0.33,
        },
        {
            "affine": [[0.5, 0.0, 0.433], [0.0, 0.5, -0.25]],
            "variation": "sinusoidal",
            "weight": 1.0,
            "color": 0.67,
        },
    ],

    # Spherical-swirl combo: spherical inversion creates circular arcs,
    # swirl rotates them producing overlapping ring structures.
    "rings": [
        {
            "affine": [[0.6, 0.0, 0.0], [0.0, 0.6, 0.0]],
            "variation": "spherical",
            "weight": 1.2,
            "color": 0.0,
        },
        {
            "affine": [[0.4, -0.4, 0.5], [0.4, 0.4, 0.0]],
            "variation": "swirl",
            "weight": 1.0,
            "color": 0.5,
        },
        {
            "affine": [[-0.4, -0.4, -0.5], [0.4, -0.4, 0.0]],
            "variation": "swirl",
            "weight": 1.0,
            "color": 1.0,
        },
    ],

    # Dragon: horseshoe + sinusoidal create serpentine dragon curves.
    "dragon": [
        {
            "affine": [[0.824074, 0.281482, -0.212346], [-0.212346, 0.864198, -0.864198]],
            "variation": "linear",
            "weight": 0.787788,
            "color": 0.0,
        },
        {
            "affine": [[0.088272, 0.520988, -0.463889], [-0.463889, -0.108545, 0.440853]],
            "variation": "linear",
            "weight": 0.212212,
            "color": 1.0,
        },
    ],
}

PRESET_NAMES: list[str] = sorted(_RAW)


def load_preset(name: str) -> list[Transform]:
    if name not in _RAW:
        raise ValueError(f"Unknown preset '{name}'. Choose from: {PRESET_NAMES}")

    raw = _RAW[name]
    total_w = sum(t["weight"] for t in raw)

    transforms = []
    for t in raw:
        affine = np.array(t["affine"], dtype=np.float64)
        weights = np.zeros(NUM_VARIATIONS, dtype=np.float64)
        weights[_VARIATION_INDEX[t["variation"]]] = 1.0
        transforms.append(
            Transform(
                affine=affine,
                variation_weights=weights,
                probability=float(t["weight"]) / total_w,
                color=float(t["color"]),
            )
        )

    return transforms
