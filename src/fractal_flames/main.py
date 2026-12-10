import argparse
import logging
import os
from pathlib import Path

import numpy as np

from fractal_flames.config.constants import MAX_TRANSFORMS, MIN_TRANSFORMS, SUPERSAMPLE_FACTOR
from fractal_flames.config.settings import (
    GAMMA,
    ITERATIONS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
)
from fractal_flames.engine.camera import compute_bounds
from fractal_flames.engine.iterator import run_chaos_game
from fractal_flames.engine.transform import pack_transforms, random_transforms
from fractal_flames.quality.filter import passes_quality_filter
from fractal_flames.render.palette import build_palette, random_palette
from fractal_flames.render.tone_map import apply_tone_mapping, downsample_2x

logging.basicConfig(
    level=logging.DEBUG if os.environ.get("DEBUG") else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

_PALETTE_NAMES = ("default", "ice", "forest", "sunset", "monochrome", "random")
_MAX_ATTEMPTS = 50


def _load_palette(name: str, seed: int) -> np.ndarray:
    if name == "random":
        return random_palette(seed=seed)
    return build_palette(name)


def _find_good_transforms(seed: int, n_transforms: int) -> list:
    for attempt in range(_MAX_ATTEMPTS):
        rng = np.random.default_rng(seed + attempt)
        transforms = random_transforms(rng, n_transforms)
        if passes_quality_filter(transforms, seed=seed):
            if attempt > 0:
                logger.info(
                    "Found good transforms after %d attempts (effective seed offset +%d)",
                    attempt + 1,
                    attempt,
                )
            return transforms
    logger.warning(
        "No good transforms found after %d attempts; using last candidate", _MAX_ATTEMPTS
    )
    rng = np.random.default_rng(seed)
    return random_transforms(rng, n_transforms)


def render_still(
    seed: int,
    palette_name: str,
    width: int,
    height: int,
    n_iterations: int,
    output_dir: Path,
    n_transforms: int = 3,
) -> Path:
    logger.info("Rendering still: seed=%d palette=%s size=%dx%d", seed, palette_name, width, height)

    transforms = _find_good_transforms(seed, n_transforms)
    palette = _load_palette(palette_name, seed)
    bounds = compute_bounds(transforms, seed=seed)
    xmin, xmax, ymin, ymax = bounds

    ss_w = width * SUPERSAMPLE_FACTOR
    ss_h = height * SUPERSAMPLE_FACTOR

    affines, var_matrix, probs, colors = pack_transforms(transforms)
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
        seed=seed,
    )
    logger.info("Chaos game complete; total hits: %d", int(hit_count.sum()))

    image_ss = apply_tone_mapping(hit_count, color_sum, palette, gamma=GAMMA)
    image = downsample_2x(image_ss)

    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"flame_seed{seed}_{palette_name}.png"
    Image.fromarray(image).save(output_path)
    logger.info("Saved still to %s", output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render fractal flames using the chaos game algorithm."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--palette",
        choices=_PALETTE_NAMES,
        default="default",
        help="Color palette (default: default)",
    )
    parser.add_argument("--width", type=int, default=OUTPUT_WIDTH, help="Output width in pixels")
    parser.add_argument("--height", type=int, default=OUTPUT_HEIGHT, help="Output height in pixels")
    parser.add_argument(
        "--iterations", type=int, default=ITERATIONS, help="Chaos game iterations for a still"
    )
    parser.add_argument("--animate", action="store_true", help="Also render a preview GIF")
    parser.add_argument(
        "--output", type=Path, default=Path("output"), help="Output directory (default: output/)"
    )
    parser.add_argument(
        "--transforms",
        type=int,
        default=3,
        choices=range(MIN_TRANSFORMS, MAX_TRANSFORMS + 1),
        metavar=f"[{MIN_TRANSFORMS}-{MAX_TRANSFORMS}]",
        help="Number of transforms (default: 3)",
    )

    args = parser.parse_args()

    logger.info("Starting fractal-flames seed=%d palette=%s", args.seed, args.palette)

    render_still(
        seed=args.seed,
        palette_name=args.palette,
        width=args.width,
        height=args.height,
        n_iterations=args.iterations,
        output_dir=args.output,
        n_transforms=args.transforms,
    )

    if args.animate:
        from fractal_flames.animation.gif import render_animation
        from fractal_flames.engine.transform import random_transforms

        rng = np.random.default_rng(args.seed)
        transforms = random_transforms(rng, args.transforms)
        palette = _load_palette(args.palette, args.seed)
        render_animation(
            transforms=transforms,
            palette=palette,
            output_path=args.output / "preview.gif",
        )

    logger.info("Done.")


if __name__ == "__main__":
    main()
