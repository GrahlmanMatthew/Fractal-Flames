import os

OUTPUT_WIDTH = int(os.environ.get("OUTPUT_WIDTH", 1920))
OUTPUT_HEIGHT = int(os.environ.get("OUTPUT_HEIGHT", 1080))
ITERATIONS = int(os.environ.get("ITERATIONS", 50_000_000))
CAMERA_SAMPLES = int(os.environ.get("CAMERA_SAMPLES", 5_000))
GAMMA = float(os.environ.get("GAMMA", 2.2))


QUALITY_TEST_RESOLUTION = int(os.environ.get("QUALITY_TEST_RESOLUTION", 128))
QUALITY_TEST_ITERATIONS = int(os.environ.get("QUALITY_TEST_ITERATIONS", 100_000))
QUALITY_MIN_COVERAGE = float(os.environ.get("QUALITY_MIN_COVERAGE", 0.10))
QUALITY_MAX_CONCENTRATION = float(os.environ.get("QUALITY_MAX_CONCENTRATION", 0.80))
