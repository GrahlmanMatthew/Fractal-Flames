import math

import numba as nb
import numpy as np

from fractal_flames.config.constants import ESCAPE_THRESHOLD


@nb.njit(cache=True)
def _apply_variation(weights: np.ndarray, x: float, y: float) -> tuple[float, float]:
    out_x, out_y = 0.0, 0.0
    r_sq = x * x + y * y + 1e-30
    r = math.sqrt(r_sq)
    theta = math.atan2(y, x)

    w = weights[0]  # linear
    if w != 0.0:
        out_x += w * x
        out_y += w * y

    w = weights[1]  # sinusoidal
    if w != 0.0:
        out_x += w * math.sin(x)
        out_y += w * math.sin(y)

    w = weights[2]  # spherical
    if w != 0.0:
        out_x += w * x / r_sq
        out_y += w * y / r_sq

    w = weights[3]  # swirl
    if w != 0.0:
        s = math.sin(r_sq)
        c = math.cos(r_sq)
        out_x += w * (x * s - y * c)
        out_y += w * (x * c + y * s)

    w = weights[4]  # horseshoe
    if w != 0.0:
        out_x += w * (x - y) * (x + y) / r
        out_y += w * 2.0 * x * y / r

    w = weights[5]  # polar
    if w != 0.0:
        out_x += w * theta / math.pi
        out_y += w * (r - 1.0)

    w = weights[6]  # handkerchief
    if w != 0.0:
        out_x += w * r * math.sin(theta + r)
        out_y += w * r * math.cos(theta - r)

    w = weights[7]  # heart
    if w != 0.0:
        out_x += w * r * math.sin(theta * r)
        out_y += w * (-r * math.cos(theta * r))

    w = weights[8]  # disc
    if w != 0.0:
        t = theta / math.pi
        out_x += w * t * math.sin(math.pi * r)
        out_y += w * t * math.cos(math.pi * r)

    w = weights[9]  # spiral
    if w != 0.0:
        inv_r = 1.0 / r
        out_x += w * inv_r * (math.cos(theta) + math.sin(r))
        out_y += w * inv_r * (math.sin(theta) - math.cos(r))

    w = weights[10]  # hyperbolic
    if w != 0.0:
        out_x += w * math.sin(theta) / r
        out_y += w * math.cos(theta) * r

    w = weights[11]  # diamond
    if w != 0.0:
        out_x += w * math.sin(theta) * math.cos(r)
        out_y += w * math.cos(theta) * math.sin(r)

    return out_x, out_y


@nb.njit(cache=True)
def run_chaos_game(
    affines: np.ndarray,
    var_matrix: np.ndarray,
    probs: np.ndarray,
    colors: np.ndarray,
    n_iterations: int,
    width: int,
    height: int,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    warmup: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    hit_count = np.zeros((height, width), dtype=np.float64)
    color_sum = np.zeros((height, width), dtype=np.float64)

    # 32-bit LCG — simple and Numba-compatible
    rng_state = (seed + 1) & 0xFFFFFFFF

    def _rand() -> float:
        nonlocal rng_state
        rng_state = (1664525 * rng_state + 1013904223) & 0xFFFFFFFF
        return rng_state / 4294967296.0

    x = _rand() * 2.0 - 1.0
    y = _rand() * 2.0 - 1.0
    color_val = 0.5

    x_range = xmax - xmin
    y_range = ymax - ymin
    n_transforms = len(probs)

    for step in range(n_iterations + warmup):
        u = _rand()
        idx = 0
        for k in range(n_transforms):
            if u <= probs[k]:
                idx = k
                break

        a = affines[idx]
        nx = a[0, 0] * x + a[0, 1] * y + a[0, 2]
        ny = a[1, 0] * x + a[1, 1] * y + a[1, 2]
        nx, ny = _apply_variation(var_matrix[idx], nx, ny)

        if abs(nx) > ESCAPE_THRESHOLD or abs(ny) > ESCAPE_THRESHOLD:
            x = _rand() * 2.0 - 1.0
            y = _rand() * 2.0 - 1.0
            continue

        x, y = nx, ny
        color_val = (color_val + colors[idx]) * 0.5

        if step < warmup:
            continue

        px = int((x - xmin) / x_range * width)
        py = int((y - ymin) / y_range * height)

        if 0 <= px < width and 0 <= py < height:
            hit_count[py, px] += 1.0
            color_sum[py, px] += color_val

    return hit_count, color_sum
