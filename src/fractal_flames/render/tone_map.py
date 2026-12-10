import numpy as np

from fractal_flames.config.constants import PALETTE_SIZE


def apply_tone_mapping(
    hit_count: np.ndarray,
    color_sum: np.ndarray,
    palette: np.ndarray,
    gamma: float = 2.2,
) -> np.ndarray:
    max_hit = hit_count.max()
    if max_hit == 0:
        return np.zeros((*hit_count.shape, 3), dtype=np.uint8)

    log_density = np.log1p(hit_count) / np.log1p(max_hit)
    brightness = np.power(log_density, 1.0 / gamma)

    hit_safe = np.maximum(hit_count, 1.0)
    avg_color = color_sum / hit_safe
    avg_color = np.clip(avg_color, 0.0, 1.0)
    palette_indices = (avg_color * (PALETTE_SIZE - 1)).astype(np.int32)

    rgb = palette[palette_indices].astype(np.float64)
    rgb *= brightness[:, :, np.newaxis]

    # Zero out bins with no hits
    mask = hit_count == 0
    rgb[mask] = 0.0

    return np.clip(rgb, 0, 255).astype(np.uint8)


def downsample_2x(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    # Box filter: average each 2×2 block
    return (
        (
            image[0::2, 0::2].astype(np.float32)
            + image[1::2, 0::2].astype(np.float32)
            + image[0::2, 1::2].astype(np.float32)
            + image[1::2, 1::2].astype(np.float32)
        )
        / 4.0
    ).astype(np.uint8)
