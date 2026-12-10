import colorsys

import numpy as np

from fractal_flames.config.constants import PALETTE_SIZE

# Each preset is a list of (position_0_to_1, R, G, B) stops.
# ALL stops use fully bright, saturated colors (high V in HSV).
# Density controls darkness — the palette defines hue and saturation only.
_PRESETS: dict[str, list[tuple[float, int, int, int]]] = {
    "default": [
        (0.00, 0, 60, 255),    # electric blue
        (0.25, 160, 0, 255),   # vivid purple
        (0.50, 255, 0, 160),   # hot pink
        (0.75, 255, 140, 0),   # orange
        (1.00, 255, 240, 0),   # yellow
    ],
    "ice": [
        (0.00, 0, 160, 255),   # sky blue
        (0.40, 0, 255, 220),   # cyan
        (0.75, 100, 220, 255), # light blue
        (1.00, 220, 245, 255), # near-white blue
    ],
    "forest": [
        (0.00, 0, 220, 60),    # vivid green
        (0.33, 80, 255, 0),    # lime
        (0.66, 200, 240, 0),   # yellow-green
        (1.00, 255, 200, 0),   # golden
    ],
    "sunset": [
        (0.00, 180, 0, 255),   # violet
        (0.25, 255, 0, 120),   # magenta
        (0.55, 255, 80, 0),    # red-orange
        (0.80, 255, 180, 0),   # amber
        (1.00, 255, 240, 160), # warm yellow
    ],
    "monochrome": [
        (0.00, 60, 60, 60),
        (0.33, 140, 140, 140),
        (0.66, 210, 210, 210),
        (1.00, 255, 255, 255),
    ],
}


def _interpolate_stops(stops: list[tuple[float, int, int, int]]) -> np.ndarray:
    palette = np.zeros((PALETTE_SIZE, 3), dtype=np.float64)
    positions = np.linspace(0.0, 1.0, PALETTE_SIZE)

    for i, pos in enumerate(positions):
        for j in range(len(stops) - 1):
            p0, r0, g0, b0 = stops[j]
            p1, r1, g1, b1 = stops[j + 1]
            if p0 <= pos <= p1:
                t = (pos - p0) / (p1 - p0) if p1 > p0 else 0.0
                palette[i] = (
                    r0 + t * (r1 - r0),
                    g0 + t * (g1 - g0),
                    b0 + t * (b1 - b0),
                )
                break

    return np.clip(palette, 0, 255).astype(np.uint8)


def build_palette(preset: str = "default") -> np.ndarray:
    if preset not in _PRESETS:
        raise ValueError(f"Unknown palette preset '{preset}'. Choose from: {list(_PRESETS)}")
    return _interpolate_stops(_PRESETS[preset])


def random_palette(seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_stops = int(rng.integers(3, 6))
    hue_start = rng.uniform(0.0, 1.0)
    stops = []
    positions = sorted(rng.uniform(0.0, 1.0, size=n_stops).tolist())
    positions[0] = 0.0
    positions[-1] = 1.0

    for i, pos in enumerate(positions):
        hue = (hue_start + i / n_stops * 0.6) % 1.0
        saturation = rng.uniform(0.8, 1.0)
        value = rng.uniform(0.85, 1.0)  # all stops fully bright; density creates darkness
        r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
        stops.append((pos, int(r * 255), int(g * 255), int(b * 255)))

    return _interpolate_stops(stops)


def shift_palette(palette: np.ndarray, offset: int) -> np.ndarray:
    return np.roll(palette, -offset, axis=0)
