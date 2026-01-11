"""Data loading and preprocessing utilities."""

import numpy as np
import cv2
from pathlib import Path
from sklearn.model_selection import train_test_split


def find_dataset_path():
    """Find the correct dataset path in Kaggle"""
    # Common Kaggle input paths
    possible_paths = [
        "/kaggle/input/exone-stainless-steel-316l-grains-500x",
        "/kaggle/input/exone-stainless-steel-316l-grains-500x/ExONE Stainless Steel 316L Grains 500×",
        "/kaggle/input/exone-stainless-steel-316l-grains-500x/exone-stainless-steel-316l-grains-500x",
    ]
    
    # Also check all subdirectories in /kaggle/input
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for item in kaggle_input.iterdir():
            if item.is_dir():
                possible_paths.append(str(item))
                # Check subdirectories
                for subitem in item.iterdir():
                    if subitem.is_dir():
                        possible_paths.append(str(subitem))
    
    print("Searching for dataset...")
    for path_str in possible_paths:
        path = Path(path_str)
        if path.exists():
            # Check if it has Grains and Segmented folders
            grains_dir = path / "Grains"
            segmented_dir = path / "Segmented"
            
            # Also check case variations
            if not grains_dir.exists():
                grains_dir = path / "grains"
            if not segmented_dir.exists():
                segmented_dir = path / "segmented"
            
            if grains_dir.exists() and segmented_dir.exists():
                print(f"✓ Found dataset at: {path_str}")
                return path_str
            
            # Check if files are directly in this directory
            image_files = list(path.glob("*.jpg")) + list(path.glob("*.png"))
            if len(image_files) > 0:
                print(f"✓ Found images at: {path_str} ({len(image_files)} files)")
                # Check if there's a corresponding segmented folder
                parent = path.parent
                for seg_path in [parent / "Segmented", parent / "segmented"]:
                    if seg_path.exists():
                        return str(parent)
    
    # If nothing found, list what's available
    print("\nCould not find dataset automatically. Available directories in /kaggle/input:")
    if Path("/kaggle/input").exists():
        for item in Path("/kaggle/input").iterdir():
            if item.is_dir():
                print(f"  - {item}")
                try:
                    contents = list(item.iterdir())
                    print(f"    Contents: {[x.name for x in contents[:5]]}")
                except:
                    pass
    
    return None


def load_dataset(base_path):
    """
    Load dataset from Kaggle directory structure
    
    Args:
        base_path: Path to dataset directory
        
    Returns:
        Tuple: (image_paths, mask_paths)
    """
    base_path = Path(base_path)
    
    # Try different folder name variations
    grains_dir = None
    segmented_dir = None
    
    # Check common folder names
    for grains_name in ["Grains", "grains", "Images", "images"]:
        for seg_name in ["Segmented", "segmented", "Masks", "masks", "Labels", "labels"]:
            g_dir = base_path / grains_name
            s_dir = base_path / seg_name
            if g_dir.exists() and s_dir.exists():
                grains_dir = g_dir
                segmented_dir = s_dir
                break
        if grains_dir:
            break
    
    if grains_dir is None or segmented_dir is None:
        print(f"Error: Could not find Grains and Segmented folders in {base_path}")
        print(f"Available folders: {[x.name for x in base_path.iterdir() if x.is_dir()]}")
        return [], []
    
    print(f"Using folders: {grains_dir.name} and {segmented_dir.name}")
    
    # Get all image files
    image_files = sorted(list(grains_dir.glob("*.jpg")) + 
                        list(grains_dir.glob("*.png")) +
                        list(grains_dir.glob("*.JPG")) +
                        list(grains_dir.glob("*.PNG")))
    
    # Get all mask files
    mask_files = sorted(list(segmented_dir.glob("*.jpg")) + 
                       list(segmented_dir.glob("*.png")) +
                       list(segmented_dir.glob("*.JPG")) +
                       list(segmented_dir.glob("*.PNG")))
    
    print(f"Found {len(image_files)} images and {len(mask_files)} masks")

    # Debug: Sample filenames
    print("\nDebug: Sample filenames")
    print("First 5 image files:", [f.name for f in image_files[:5]])
    print("First 5 mask files:", [f.name for f in mask_files[:5]])
    print("Last 5 image files:", [f.name for f in image_files[-5:]])
    print("Last 5 mask files:", [f.name for f in mask_files[-5:]])
        
    # Create a mapping of mask files
    mask_dict = {}
    for mask_file in mask_files:
        mask_dict[mask_file.name] = mask_file
        mask_dict[mask_file.stem] = mask_file
    
    image_paths = []
    mask_paths = []
    
    # Match images with masks
    for img_path in image_files:
        mask_path = None
        
        # Try multiple matching strategies
        # Strategy 1: Exact name match
        if img_path.name in mask_dict:
            mask_path = mask_dict[img_path.name]
        # Strategy 2: Stem match (filename without extension)
        elif img_path.stem in mask_dict:
            mask_path = mask_dict[img_path.stem]
        # Strategy 3: Try removing prefixes/suffixes
        else:
            stem = img_path.stem
            for test_stem in [stem[1:], stem[:-1], stem[2:], stem[:-2]]:
                if test_stem in mask_dict:
                    mask_path = mask_dict[test_stem]
                    break
        
        # Strategy 4: Try matching by index (if files are in same order)
        if mask_path is None:
            try:
                img_idx = image_files.index(img_path)
                if img_idx < len(mask_files):
                    mask_path = mask_files[img_idx]
            except:
                pass
    
        if mask_path and mask_path.exists():
            image_paths.append(img_path)
            mask_paths.append(mask_path)
        else:
            if len(image_paths) < 5:  # Only print first few warnings
                print(f"Warning: No mask found for {img_path.name}")

    
    print(f"Successfully matched {len(image_paths)} image-mask pairs")
    return image_paths, mask_paths


def preprocess_image(image, brightness_adj=1.0, contrast_adj=1.0, apply_blur=False):
    """
    Preprocess image: adjust brightness, contrast, and optionally apply blur
    
    Args:
        image: Input image (numpy array)
        brightness_adj: Brightness adjustment factor
        contrast_adj: Contrast adjustment factor
        apply_blur: Whether to apply median blur
        
    Returns:
        Preprocessed image
    """
    # Convert to float
    img = image.astype(np.float32)
    
    # Adjust brightness and contrast
    img = img * brightness_adj
    img = (img - 127.5) * contrast_adj + 127.5
    
    # Clip values
    img = np.clip(img, 0, 255).astype(np.uint8)
    
    # Apply median blur to reduce noise if specified
    if apply_blur:
        img = cv2.medianBlur(img, 5)
    
    return img


def create_data_splits(image_paths, mask_paths, split_type='80_20', test_size=0.2, val_size=0.15, random_state=42):
    """
    Create train/test or train/val/test splits
    
    Args:
        image_paths: List of image paths
        mask_paths: List of mask paths
        split_type: '80_20' or '70_15_15'
        test_size: Test set size (for 80_20)
        val_size: Validation set size (for 70_15_15)
        random_state: Random seed
        
    Returns:
        Dictionary with 'train', 'test', and optionally 'val' splits
    """
    if len(image_paths) == 0:
        raise ValueError("No images found! Check dataset path.")
    
    if split_type == '80_20':
        # 80% train, 20% test
        train_img, test_img, train_mask, test_mask = train_test_split(
            image_paths, mask_paths, test_size=test_size, random_state=random_state
        )
        return {
            'train': (train_img, train_mask),
            'test': (test_img, test_mask),
            'val': None
        }
    
    elif split_type == '70_15_15':
        # First split: 70% train, 30% temp
        train_img, temp_img, train_mask, temp_mask = train_test_split(
            image_paths, mask_paths, test_size=0.3, random_state=random_state
        )
        # Second split: 15% val, 15% test from temp
        val_img, test_img, val_mask, test_mask = train_test_split(
            temp_img, temp_mask, test_size=0.5, random_state=random_state
        )
        return {
            'train': (train_img, train_mask),
            'val': (val_img, val_mask),
            'test': (test_img, test_mask)
        }

