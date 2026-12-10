import argparse
import logging
import os
from pathlib import Path

import numpy as np

from fractal_flames.config.constants import (
    MAX_TRANSFORMS,
    MIN_TRANSFORMS,
    SUPERSAMPLE_FACTOR,
    WARMUP_ITERATIONS,
)
from fractal_flames.config.settings import (
    GAMMA,
    ITERATIONS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
)
from fractal_flames.engine.camera import compute_bounds
from fractal_flames.engine.iterator import run_chaos_game
from fractal_flames.engine.transform import add_symmetry, pack_transforms, random_transforms
from fractal_flames.presets import PRESET_NAMES, load_preset
from fractal_flames.quality.filter import passes_quality_filter
from fractal_flames.render.palette import build_palette, random_palette
from fractal_flames.render.tone_map import apply_density_estimate, apply_tone_mapping, downsample_2x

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
    zoom: float = 1.0,
    symmetry: int = 1,
    preset: str | None = None,
) -> Path:
    logger.info(
        "Rendering still: seed=%d palette=%s size=%dx%d zoom=%.2f symmetry=%d preset=%s",
        seed,
        palette_name,
        width,
        height,
        zoom,
        symmetry,
        preset,
    )

    if preset is not None:
        transforms = load_preset(preset)
    else:
        transforms = _find_good_transforms(seed, n_transforms)
        # Auto-pick symmetry when not explicitly set: seeded so same seed
        # always gets the same symmetry. Presets keep their own structure.
    if symmetry >= 2:
        transforms = add_symmetry(transforms, symmetry)
    palette = _load_palette(palette_name, seed)
    bounds = compute_bounds(transforms, seed=seed)
    xmin, xmax, ymin, ymax = bounds

    if zoom != 1.0:
        cx = (xmin + xmax) / 2
        cy = (ymin + ymax) / 2
        half_w = (xmax - xmin) / 2 / zoom
        half_h = (ymax - ymin) / 2 / zoom
        xmin, xmax = cx - half_w, cx + half_w
        ymin, ymax = cy - half_h, cy + half_h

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
        warmup=WARMUP_ITERATIONS,
        seed=seed,
    )
    logger.info("Chaos game complete; total hits: %d", int(hit_count.sum()))

    hit_count_de, color_sum_de = apply_density_estimate(
        hit_count, color_sum, min_sigma=0.3, max_sigma=2.0, curve=0.4
    )
    image_ss = apply_tone_mapping(hit_count_de, color_sum_de, palette, gamma=GAMMA)
    image = downsample_2x(image_ss)

    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)
    zoom_tag = f"_z{zoom:.1f}" if zoom != 1.0 else ""
    sym_tag = f"_s{symmetry}" if symmetry >= 2 else ""
    name_tag = preset if preset else f"seed{seed}"
    output_path = output_dir / f"flame_{name_tag}_{palette_name}{zoom_tag}{sym_tag}.png"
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
    parser.add_argument(
        "--zoom",
        type=float,
        default=1.0,
        help="Zoom factor: >1 zooms in, <1 zooms out (default: 1.0)",
    )
    parser.add_argument(
        "--symmetry",
        type=int,
        default=1,
        metavar="N",
        help="N-fold rotational symmetry; 1 = none (default: 1)",
    )
    parser.add_argument(
        "--preset",
        choices=PRESET_NAMES,
        default=None,
        help=f"Use a hand-crafted flame preset instead of random generation: {PRESET_NAMES}",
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
        zoom=args.zoom,
        symmetry=args.symmetry,
        preset=args.preset,
    )

    logger.info("Done.")


if __name__ == "__main__":
    main()
