import numpy as np

from fractal_flames.config.constants import ESCAPE_THRESHOLD, WARMUP_ITERATIONS
from fractal_flames.config.settings import (
    QUALITY_MAX_CONCENTRATION,
    QUALITY_MIN_COVERAGE,
    QUALITY_TEST_ITERATIONS,
    QUALITY_TEST_RESOLUTION,
)
from fractal_flames.engine.variations import apply_variations


def _check_escape(points: np.ndarray) -> bool:
    return bool(np.any(np.abs(points) > ESCAPE_THRESHOLD))


def _check_coverage(hit_count: np.ndarray, min_coverage: float = QUALITY_MIN_COVERAGE) -> bool:
    total_bins = hit_count.size
    hit_bins = int((hit_count > 0).sum())
    return hit_bins / total_bins >= min_coverage


def _check_concentration(
    hit_count: np.ndarray,
    max_concentration: float = QUALITY_MAX_CONCENTRATION,
) -> bool:
    total_hits = hit_count.sum()
    if total_hits == 0:
        return False
    flat = hit_count.flatten()
    flat.sort()
    top_1pct_idx = max(1, int(len(flat) * 0.99))
    top_hits = flat[top_1pct_idx:].sum()
    return bool(top_hits / total_hits <= max_concentration)


def _check_fractal_variance(hit_count: np.ndarray, min_cv: float = 0.5) -> bool:
    """Reject noisy/chaotic attractors by checking coefficient of variation.

    Good IFS fractals have hugely uneven bin counts (some paths visited far
    more than others), so CV >> 1. Noisy attractors spread hits uniformly,
    giving CV close to 1 or below.
    """
    nonzero = hit_count[hit_count > 0].astype(np.float64)
    if len(nonzero) < 50:
        return False
    mean = nonzero.mean()
    if mean == 0:
        return False
    cv = nonzero.std() / mean
    return bool(cv >= min_cv)


def passes_quality_filter(
    transforms: list,
    test_resolution: int = QUALITY_TEST_RESOLUTION,
    test_iterations: int = QUALITY_TEST_ITERATIONS,
    min_coverage: float = QUALITY_MIN_COVERAGE,
    max_concentration: float = QUALITY_MAX_CONCENTRATION,
    seed: int = 0,
) -> bool:
    from fractal_flames.engine.transform import pack_transforms

    rng = np.random.default_rng(seed)
    affines, var_matrix, probs, _colors = pack_transforms(transforms)

    x, y = rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)
    hit_count = np.zeros((test_resolution, test_resolution), dtype=np.float64)
    total = test_iterations + WARMUP_ITERATIONS
    escaped_points = []

    for step in range(total):
        idx = int(np.searchsorted(probs, rng.uniform()))
        a = affines[idx]
        nx = a[0, 0] * x + a[0, 1] * y + a[0, 2]
        ny = a[1, 0] * x + a[1, 1] * y + a[1, 2]
        nx, ny = apply_variations(var_matrix[idx], nx, ny)

        escaped_points.append([nx, ny])
        if abs(nx) > ESCAPE_THRESHOLD or abs(ny) > ESCAPE_THRESHOLD:
            return False

        x, y = nx, ny
        if step < WARMUP_ITERATIONS:
            continue

        # Accumulate in a [-3, 3] x [-3, 3] test viewport
        px = int((x + 3.0) / 6.0 * test_resolution)
        py = int((y + 3.0) / 6.0 * test_resolution)
        if 0 <= px < test_resolution and 0 <= py < test_resolution:
            hit_count[py, px] += 1.0

    if not _check_coverage(hit_count, min_coverage):
        return False

    if not _check_concentration(hit_count, max_concentration):
        return False

    if not _check_fractal_variance(hit_count):
        return False

    return True
