import logging
import math
from pathlib import Path

import imageio
import numpy as np

from fractal_flames.config.constants import SUPERSAMPLE_FACTOR
from fractal_flames.config.settings import (
    ANIMATION_FPS,
    ANIMATION_FRAMES,
    ANIMATION_HEIGHT,
    ANIMATION_ITERATIONS,
    ANIMATION_WIDTH,
)
from fractal_flames.engine.camera import compute_bounds
from fractal_flames.engine.iterator import run_chaos_game
from fractal_flames.engine.transform import pack_transforms, rotate_affine
from fractal_flames.render.palette import shift_palette
from fractal_flames.render.tone_map import apply_tone_mapping, downsample_2x

logger = logging.getLogger(__name__)


def render_animation(
    transforms: list,
    palette: np.ndarray,
    n_frames: int = ANIMATION_FRAMES,
    output_path: Path = Path("output/preview.gif"),
    width: int = ANIMATION_WIDTH,
    height: int = ANIMATION_HEIGHT,
    n_iterations: int = ANIMATION_ITERATIONS,
    fps: int = ANIMATION_FPS,
    palette_shift_per_frame: int = 2,
) -> None:
    ss_w = width * SUPERSAMPLE_FACTOR
    ss_h = height * SUPERSAMPLE_FACTOR

    bounds = compute_bounds(transforms, n_samples=2_000, seed=0)
    xmin, xmax, ymin, ymax = bounds
    logger.info("Rendering %d animation frames at %dx%d", n_frames, width, height)

    frames = []
    for frame_idx in range(n_frames):
        theta = 2.0 * math.pi * frame_idx / n_frames
        rotated = [rotate_affine(t, theta) for t in transforms]
        affines, var_matrix, probs, colors = pack_transforms(rotated)

        hit_count, color_sum = run_chaos_game(
            affines,
            var_matrix,
            probs,
            colors,
            n_iterations=n_iterations,
            width=ss_w,
            height=ss_h,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            warmup=20,
            seed=frame_idx,
        )

        frame_palette = shift_palette(palette, frame_idx * palette_shift_per_frame)
        image_ss = apply_tone_mapping(hit_count, color_sum, frame_palette)
        image = downsample_2x(image_ss)
        frames.append(image)

        if (frame_idx + 1) % 10 == 0:
            logger.info("  frame %d/%d", frame_idx + 1, n_frames)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(1000 / fps)
    imageio.mimsave(str(output_path), frames, format="GIF", duration=duration_ms, loop=0)
    logger.info("Saved animation to %s", output_path)
