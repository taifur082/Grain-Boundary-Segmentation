"""Configuration file for grain boundary segmentation project."""

from pathlib import Path

# Dataset paths
DATASET_BASE_PATH = None  # Will be auto-detected or set manually
KAGGLE_INPUT_PATH = "/kaggle/input"

# Image parameters
IMAGE_SIZE = (400, 300)  # Height, Width
AVG_GRAIN_AREA = 1000  # Average grain area in pixels (μm²)

# Data split parameters
TRAIN_TEST_SPLIT = 0.2  # 20% for test
TRAIN_VAL_SPLIT = 0.15  # 15% for validation
RANDOM_STATE = 42

# Voronoi generation parameters
VORONOI_PLOT_AREA = (0, 800, 0, 800)  # x_min, x_max, y_min, y_max
VORONOI_IMAGE_AREA = (200, 600, 200, 600)  # x_min, x_max, y_min, y_max

# Training set parameters
MAX_IMAGES_PER_SET = 400

# Model parameters
MODEL_BASE_DIR = "./models/sam2"
SAM2_CHECKPOINT_PATH = None  # Path to SAM2 checkpoint

# Evaluation parameters
PIXEL_SIZE_UM = 1.0  # Pixel size in micrometers (adjust based on calibration)
NUM_LINES_FOR_INTERCEPT = 10  # Number of lines for line intercept method

# Output directories
OUTPUT_DIR = Path("./outputs")
VISUALIZATIONS_DIR = OUTPUT_DIR / "visualizations"
RESULTS_DIR = OUTPUT_DIR / "results"
MODELS_DIR = Path("./models")

# Create output directories
OUTPUT_DIR.mkdir(exist_ok=True)
VISUALIZATIONS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

