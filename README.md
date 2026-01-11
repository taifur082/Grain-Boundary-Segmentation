# Grain Boundary Segmentation - Modular Codebase

This is a modular implementation of the grain boundary segmentation project for additively manufactured stainless steel 316L using transformer-based vision models.

## Project Structure

```
.
├── data/                    # Data loading and preprocessing
│   ├── __init__.py
│   ├── dataset.py          # PyTorch Dataset class
│   └── loader.py           # Data loading utilities
├── generation/              # Artificial data generation
│   ├── __init__.py
│   └── voronoi_generator.py # Voronoi-based grain generator
├── segmentation/            # Traditional segmentation methods
│   ├── __init__.py
│   └── traditional_methods.py # Threshold, gradient, HED methods
├── training/                # Training set creation
│   ├── __init__.py
│   └── training_sets.py     # Create 10 training sets
├── evaluation/              # Evaluation metrics
│   ├── __init__.py
│   └── metrics.py          # Dice, IoU, line intercept, planimetric
├── config.py               # Configuration file
├── main.py                 # Main entry point
└── README.md               # This file
```

## Installation

Install required dependencies:

```bash
pip install numpy opencv-python scikit-learn torch scipy matplotlib
```

## Usage

### Basic Data Loading

```python
from data import find_dataset_path, load_dataset, create_data_splits

# Auto-detect dataset path
dataset_path = find_dataset_path()

# Load dataset
image_paths, mask_paths = load_dataset(dataset_path)

# Create splits
split_80_20 = create_data_splits(image_paths, mask_paths, split_type='80_20')
```

### Generate Artificial Data

```python
from generation import VoronoiGrainGenerator

generator = VoronoiGrainGenerator(image_size=(400, 300), avg_grain_area=1000)
image, mask = generator.generate_base_image()
```

### Create Training Sets

```python
from training.training_sets import (
    create_training_sets_corrected,
    generate_preprocessed_images_corrected,
    generate_sufficient_artificial_data
)

# Generate artificial data
artificial_imgs, artificial_masks = generate_sufficient_artificial_data(
    num_needed=804,
    image_size=(400, 300),
    avg_grain_area=1000
)

# Preprocess real images
preprocessed = generate_preprocessed_images_corrected(
    image_paths=split_80_20['train'][0],
    methods=['threshold', 'gradient', 'hed']
)

# Create all 10 training sets
training_sets = create_training_sets_corrected(
    real_images=split_80_20['train'][0],
    real_masks=split_80_20['train'][1],
    artificial_images=artificial_imgs,
    artificial_masks=artificial_masks,
    preprocessed_images=preprocessed,
    split_80_20=split_80_20
)
```

### Evaluate Models

```python
from evaluation.metrics import (
    calculate_dice_score,
    calculate_iou_score,
    calculate_line_intercept_metrics,
    calculate_planimetric_metrics
)

# Calculate metrics
dice = calculate_dice_score(pred_mask, true_mask)
iou = calculate_iou_score(pred_mask, true_mask)
line_intercept = calculate_line_intercept_metrics(pred_mask, true_mask, pixel_size_um=1.0)
planimetric = calculate_planimetric_metrics(pred_mask, true_mask, pixel_size_um=1.0)
```

### Command Line Usage

```bash
# Load dataset and create training sets
python main.py --create-training-sets --generate-artificial

# Just load dataset
python main.py

# Specify dataset path
python main.py --dataset-path /path/to/dataset
```

## Training Sets

The code creates 10 training sets as per the paper methodology:

- **Set 1**: 100% manually segmented real data
- **Set 2**: 75% real + 25% artificial
- **Set 3**: 50% real + 50% artificial
- **Set 4**: 25% real + 75% artificial
- **Set 5**: 100% artificial
- **Set 6**: Real data preprocessed with Manual Threshold
- **Set 7**: Real data preprocessed with HED
- **Set 8**: Real data preprocessed with Gradient method
- **Set 9**: Combination of all 3 preprocessing methods
- **Set 10**: Original real data + all preprocessing methods

## Configuration

Edit `config.py` to adjust:
- Dataset paths
- Image parameters
- Training set parameters
- Model parameters
- Evaluation parameters

## Notes

- The code is designed to work with the ExONE Stainless Steel 316L Grains 500× dataset
- Dataset structure should have `Grains/` and `Segmented/` folders
- All paths are auto-detected for Kaggle environments
- The modular structure allows easy extension and modification

