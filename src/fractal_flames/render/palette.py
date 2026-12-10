import colorsys
import numpy as np
from fractal_flames.config.constants import PALETTE_SIZE

# Each preset is a list of (position_0_to_1, R, G, B) stops
_PRESETS: dict[str, list[tuple[float, int, int, int]]] = {
    "default": [
        (0.00, 10,  10,  46),   # midnight blue
        (0.25, 74,   0, 102),   # deep purple
        (0.50, 204,  0,  51),   # crimson
        (0.75, 255, 102,  0),   # flame orange
        (1.00, 255, 238, 68),   # bright yellow
    ],
    "ice": [
        (0.00,  0,   0,  40),
        (0.33,  0,  80, 140),
        (0.66,  0, 180, 210),
        (1.00, 220, 240, 255),
    ],
    "forest": [
        (0.00,  5,  10,   5),
        (0.33,  0,  80,  20),
        (0.66, 100, 130,  0),
        (1.00, 210, 180,  60),
    ],
    "sunset": [
        (0.00,  40,  0,  70),
        (0.25, 180,  0, 120),
        (0.50, 240, 80,  60),
        (0.75, 255, 160,  80),
        (1.00, 255, 230, 180),
    ],
    "monochrome": [
        (0.00,   0,   0,   0),
        (0.33,  60,  60,  60),
        (0.66, 150, 150, 150),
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
        saturation = rng.uniform(0.7, 1.0)
        value = rng.uniform(0.3, 1.0) if i > 0 else rng.uniform(0.0, 0.2)
        r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
        stops.append((pos, int(r * 255), int(g * 255), int(b * 255)))

    return _interpolate_stops(stops)


def shift_palette(palette: np.ndarray, offset: int) -> np.ndarray:
    return np.roll(palette, -offset, axis=0)
