import numpy as np

from fractal_flames.config.constants import ESCAPE_THRESHOLD, WARMUP_ITERATIONS
from fractal_flames.engine.variations import apply_variations


def compute_bounds(
    transforms: list,
    n_samples: int = 5_000,
    padding: float = 0.1,
    seed: int = 0,
) -> tuple[float, float, float, float]:
    from fractal_flames.engine.transform import pack_transforms

    rng = np.random.default_rng(seed)
    affines, var_matrix, probs, _colors = pack_transforms(transforms)

    x, y = rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)
    xs, ys = [], []
    total = n_samples + WARMUP_ITERATIONS

    for i in range(total):
        idx = int(np.searchsorted(probs, rng.uniform()))
        a = affines[idx]
        nx = a[0, 0] * x + a[0, 1] * y + a[0, 2]
        ny = a[1, 0] * x + a[1, 1] * y + a[1, 2]
        nx, ny = apply_variations(var_matrix[idx], nx, ny)

        if abs(nx) > ESCAPE_THRESHOLD or abs(ny) > ESCAPE_THRESHOLD:
            x, y = rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)
            continue

        x, y = nx, ny
        if i >= WARMUP_ITERATIONS:
            xs.append(x)
            ys.append(y)

    if not xs:
        return -1.0, 1.0, -1.0, 1.0

    xs_arr = np.array(xs)
    ys_arr = np.array(ys)
    xmin, xmax = float(xs_arr.min()), float(xs_arr.max())
    ymin, ymax = float(ys_arr.min()), float(ys_arr.max())

    xpad = (xmax - xmin) * padding
    ypad = (ymax - ymin) * padding
    return xmin - xpad, xmax + xpad, ymin - ypad, ymax + ypad
