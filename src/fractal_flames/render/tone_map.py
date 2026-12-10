import numpy as np
from scipy.ndimage import gaussian_filter

from fractal_flames.config.constants import PALETTE_SIZE


def apply_density_estimate(
    hit_count: np.ndarray,
    color_sum: np.ndarray,
    min_sigma: float = 0.4,
    max_sigma: float = 4.0,
    curve: float = 0.4,
    n_buckets: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive Gaussian density estimator from the fractal flame algorithm.

    Sparse bins get a wide Gaussian so dark regions glow softly outward.
    Dense bins get a narrow Gaussian so bright filaments stay sharp.
    This is the core rendering technique that gives Apophysis flames their look.

    Formula: sigma = min_sigma × (density/max_density)^(-curve), clamped to max_sigma.
    At norm=1 (densest) → sigma=min_sigma (sharpest).
    As norm→0 (sparsest) → sigma→max_sigma (most glow).
    """
    max_count = float(hit_count.max())
    if max_count == 0:
        return hit_count.astype(np.float64), color_sum.copy()

    hits_f = hit_count.astype(np.float64)
    avg_color = color_sum / np.maximum(hits_f, 1e-10)
    color_weighted = hits_f * avg_color  # count-weighted color for density-correct blending

    # sigma per bin: dense → narrow (sharp filament), sparse → wide (soft glow)
    norm = np.where(hits_f > 0, hits_f / max_count, 0.0)
    sigma_map = np.where(
        hits_f > 0,
        np.minimum(max_sigma, min_sigma * np.power(np.maximum(norm, 1e-10), -curve)),
        max_sigma,
    )
    sigma_map = np.clip(sigma_map, min_sigma, max_sigma)

    # Bucket bins by sigma (geometrically spaced so small sigmas get fine resolution)
    buckets = np.geomspace(0.5, max_sigma, n_buckets)
    assignments = np.clip(np.digitize(sigma_map, buckets) - 1, 0, n_buckets - 1)

    out_hits = np.zeros_like(hits_f)
    out_color_w = np.zeros_like(hits_f)

    for i, sigma in enumerate(buckets):
        mask = assignments == i
        if not mask.any():
            continue
        b_hits = np.where(mask, hits_f, 0.0)
        b_color = np.where(mask, color_weighted, 0.0)
        out_hits += gaussian_filter(b_hits, sigma=sigma)
        out_color_w += gaussian_filter(b_color, sigma=sigma)

    smoothed_avg = np.clip(out_color_w / np.maximum(out_hits, 1e-10), 0.0, 1.0)
    return out_hits, smoothed_avg * out_hits


def apply_tone_mapping(
    hit_count: np.ndarray,
    color_sum: np.ndarray,
    palette: np.ndarray,
    gamma: float = 2.2,
) -> np.ndarray:
    """Log-density tone mapping: gamma correction applied to density only.

    brightness = log_density^(1/gamma); final = palette × brightness.
    Gamma on density (not palette × density) keeps sparse bins dark so the
    fractal filaments read as bright curves against a black background.
    """
    max_hit = hit_count.max()
    if max_hit == 0:
        return np.zeros((*hit_count.shape, 3), dtype=np.uint8)

    log_density = np.log1p(hit_count) / np.log1p(max_hit)  # [0, 1]
    brightness = np.power(log_density, 1.0 / gamma)  # gamma on density only

    hit_safe = np.maximum(hit_count, 1.0)
    avg_color = np.clip(color_sum / hit_safe, 0.0, 1.0)
    palette_indices = (avg_color * (PALETTE_SIZE - 1)).astype(np.int32)

    rgb = palette[palette_indices].astype(np.float64)
    rgb = rgb * brightness[:, :, np.newaxis]
    rgb[hit_count == 0] = 0.0

    return np.clip(rgb, 0, 255).astype(np.uint8)


def downsample_2x(image: np.ndarray) -> np.ndarray:
    return (
        (
            image[0::2, 0::2].astype(np.float32)
            + image[1::2, 0::2].astype(np.float32)
            + image[0::2, 1::2].astype(np.float32)
            + image[1::2, 1::2].astype(np.float32)
        )
        / 4.0
    ).astype(np.uint8)
