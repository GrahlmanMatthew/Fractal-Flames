import math

import numpy as np

from fractal_flames.config.constants import VARIATION_NAMES

VARIATION_INDEX: dict[str, int] = {name: i for i, name in enumerate(VARIATION_NAMES)}


def apply_variation_linear(x: float, y: float) -> tuple[float, float]:
    return x, y


def apply_variation_sinusoidal(x: float, y: float) -> tuple[float, float]:
    return math.sin(x), math.sin(y)


def apply_variation_spherical(x: float, y: float) -> tuple[float, float]:
    r_sq = x * x + y * y + 1e-30
    return x / r_sq, y / r_sq


def apply_variation_swirl(x: float, y: float) -> tuple[float, float]:
    r_sq = x * x + y * y
    s, c = math.sin(r_sq), math.cos(r_sq)
    return x * s - y * c, x * c + y * s


def apply_variation_horseshoe(x: float, y: float) -> tuple[float, float]:
    r = math.sqrt(x * x + y * y) + 1e-30
    return (x - y) * (x + y) / r, 2.0 * x * y / r


def apply_variation_polar(x: float, y: float) -> tuple[float, float]:
    r = math.sqrt(x * x + y * y) + 1e-30
    theta = math.atan2(y, x)
    return theta / math.pi, r - 1.0


def apply_variation_handkerchief(x: float, y: float) -> tuple[float, float]:
    r = math.sqrt(x * x + y * y) + 1e-30
    theta = math.atan2(y, x)
    return r * math.sin(theta + r), r * math.cos(theta - r)


def apply_variation_heart(x: float, y: float) -> tuple[float, float]:
    r = math.sqrt(x * x + y * y) + 1e-30
    theta = math.atan2(y, x)
    return r * math.sin(theta * r), -r * math.cos(theta * r)


def apply_variation_disc(x: float, y: float) -> tuple[float, float]:
    r = math.sqrt(x * x + y * y) + 1e-30
    theta = math.atan2(y, x)
    t = theta / math.pi
    return t * math.sin(math.pi * r), t * math.cos(math.pi * r)


def apply_variation_spiral(x: float, y: float) -> tuple[float, float]:
    r = math.sqrt(x * x + y * y) + 1e-30
    theta = math.atan2(y, x)
    inv_r = 1.0 / r
    return inv_r * (math.cos(theta) + math.sin(r)), inv_r * (math.sin(theta) - math.cos(r))


def apply_variation_hyperbolic(x: float, y: float) -> tuple[float, float]:
    r = math.sqrt(x * x + y * y) + 1e-30
    theta = math.atan2(y, x)
    return math.sin(theta) / r, math.cos(theta) * r


def apply_variation_diamond(x: float, y: float) -> tuple[float, float]:
    r = math.sqrt(x * x + y * y) + 1e-30
    theta = math.atan2(y, x)
    return math.sin(theta) * math.cos(r), math.cos(theta) * math.sin(r)


_VARIATION_FNS = [
    apply_variation_linear,
    apply_variation_sinusoidal,
    apply_variation_spherical,
    apply_variation_swirl,
    apply_variation_horseshoe,
    apply_variation_polar,
    apply_variation_handkerchief,
    apply_variation_heart,
    apply_variation_disc,
    apply_variation_spiral,
    apply_variation_hyperbolic,
    apply_variation_diamond,
]


def apply_variations(weights: np.ndarray, x: float, y: float) -> tuple[float, float]:
    out_x, out_y = 0.0, 0.0
    for i, fn in enumerate(_VARIATION_FNS):
        w = weights[i]
        if w != 0.0:
            vx, vy = fn(x, y)
            out_x += w * vx
            out_y += w * vy
    return out_x, out_y
