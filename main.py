"""Main entry point for grain boundary segmentation project."""

import argparse
from pathlib import Path
import sys

from data import find_dataset_path, load_dataset, create_data_splits
from training.training_sets import (
    create_training_sets_corrected,
    generate_preprocessed_images_corrected,
    generate_sufficient_artificial_data
)
import config


def main():
    """Main function to run the data preparation and training set creation pipeline."""
    parser = argparse.ArgumentParser(description='Grain Boundary Segmentation Pipeline')
    parser.add_argument('--dataset-path', type=str, default=None,
                       help='Path to dataset directory (auto-detected if not provided)')
    parser.add_argument('--create-training-sets', action='store_true',
                       help='Create all 10 training sets')
    parser.add_argument('--generate-artificial', action='store_true',
                       help='Generate artificial data')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("GRAIN BOUNDARY SEGMENTATION - DATA PREPARATION")
    print("=" * 60)
    
    # Step 1: Find and load dataset
    if args.dataset_path:
        dataset_path = args.dataset_path
    else:
        dataset_path = find_dataset_path()
    
    if dataset_path is None:
        print("\n❌ Could not find dataset.")
        print("Please provide dataset path with --dataset-path")
        sys.exit(1)
    
    print(f"\nLoading dataset from: {dataset_path}")
    image_paths, mask_paths = load_dataset(dataset_path)
    
    if len(image_paths) == 0:
        print("\n❌ No images found in dataset!")
        sys.exit(1)
    
    print(f"✓ Loaded {len(image_paths)} image-mask pairs")
    
    # Step 2: Create data splits
    print("\nCreating data splits...")
    split_80_20 = create_data_splits(
        image_paths, mask_paths, 
        split_type='80_20',
        random_state=config.RANDOM_STATE
    )
    
    print(f"  Train: {len(split_80_20['train'][0])} images")
    print(f"  Test: {len(split_80_20['test'][0])} images")
    
    # Step 3: Generate artificial data if requested
    artificial_imgs = None
    artificial_masks = None
    
    if args.generate_artificial or args.create_training_sets:
        print("\n" + "=" * 60)
        print("GENERATING ARTIFICIAL DATA")
        print("=" * 60)
        
        num_real = len(split_80_20['train'][0])
        num_artificial_needed = num_real * 3  # For Set 4
        
        artificial_imgs, artificial_masks = generate_sufficient_artificial_data(
            num_needed=num_artificial_needed,
            image_size=config.IMAGE_SIZE,
            avg_grain_area=config.AVG_GRAIN_AREA
        )
    
    # Step 4: Create training sets if requested
    if args.create_training_sets:
        print("\n" + "=" * 60)
        print("PREPROCESSING TRAINING IMAGES")
        print("=" * 60)
        
        all_train_images = split_80_20['train'][0]
        preprocessed = generate_preprocessed_images_corrected(
            image_paths=all_train_images,
            methods=['threshold', 'gradient', 'hed']
        )
        
        print("\n" + "=" * 60)
        print("CREATING TRAINING SETS")
        print("=" * 60)
        
        training_sets = create_training_sets_corrected(
            real_images=split_80_20['train'][0],
            real_masks=split_80_20['train'][1],
            artificial_images=artificial_imgs,
            artificial_masks=artificial_masks,
            preprocessed_images=preprocessed,
            split_80_20=split_80_20,
            max_images_per_set=config.MAX_IMAGES_PER_SET
        )
        
        print("\n" + "=" * 60)
        print("TRAINING SETS SUMMARY")
        print("=" * 60)
        
        for set_name in sorted(training_sets.keys()):
            train_imgs, train_masks = training_sets[set_name]['train']
            description = training_sets[set_name].get('description', 'N/A')
            print(f"\n{set_name.upper()}:")
            print(f"  Images: {len(train_imgs)}")
            print(f"  Description: {description}")
        
        print("\n" + "=" * 60)
        print("✓ All training sets created successfully!")
        print("=" * 60)
        
        return training_sets, split_80_20
    
    return None, split_80_20


if __name__ == "__main__":
    main()

