"""Training set creation following paper methodology."""

import cv2
from pathlib import Path
from segmentation.traditional_methods import (
    manual_threshold_segmentation,
    gradient_based_segmentation,
    hed_segmentation
)
from generation.voronoi_generator import VoronoiGrainGenerator


def create_training_sets_corrected(real_images, real_masks, artificial_images=None, 
                                   artificial_masks=None, preprocessed_images=None, 
                                   split_80_20=None, max_images_per_set=400):
    """
    Create all 10 training set variations as per paper methodology
    
    Args:
        real_images: List of real image paths or arrays
        real_masks: List of real mask paths or arrays
        artificial_images: List of artificial images (numpy arrays)
        artificial_masks: List of artificial masks (numpy arrays)
        preprocessed_images: Dict with preprocessed images for each method
        split_80_20: Data split dictionary
        max_images_per_set: Maximum images per set (for limiting)
        
    Returns:
        Dictionary with keys 'set1' through 'set10'
    """
    training_sets = {}
    
    # Get real data splits
    if split_80_20:
        train_img, train_mask = split_80_20['train']
        test_img, test_mask = split_80_20['test']
    else:
        train_img, train_mask = real_images, real_masks
        test_img, test_mask = [], []
    
    num_real = len(train_img)
    print(f"Real training images: {num_real}")
    print(f"Maximum images per set: {max_images_per_set}")
    
    # Set 1: 100% manually segmented real data
    training_sets['set1'] = {
        'train': (train_img.copy(), train_mask.copy()),
        'test': (test_img.copy(), test_mask.copy()) if test_img else None,
        'description': '100% manually segmented real data'
    }
    print(f"Set 1: {len(train_img)} images (100% real)")
    
    # Sets 2-5: Real + Artificial combinations
    if artificial_images and artificial_masks:
        num_artificial = len(artificial_images)
        print(f"Available artificial images: {num_artificial}")
        
        # Set 2: 75% real + 25% artificial (3:1 ratio)
        num_art_2 = min(num_real // 3, num_artificial, max_images_per_set - num_real)
        training_sets['set2'] = {
            'train': (
                train_img.copy() + artificial_images[:num_art_2],
                train_mask.copy() + artificial_masks[:num_art_2]
            ),
            'test': (test_img.copy(), test_mask.copy()) if test_img else None,
            'description': f'75% real ({num_real}) + 25% artificial ({num_art_2})'
        }
        print(f"Set 2: {len(train_img) + num_art_2} images (75% real, 25% artificial)")
        
        # Set 3: 50% real + 50% artificial (1:1 ratio)
        num_art_3 = min(num_real, num_artificial, max_images_per_set - num_real)
        training_sets['set3'] = {
            'train': (
                train_img.copy() + artificial_images[:num_art_3],
                train_mask.copy() + artificial_masks[:num_art_3]
            ),
            'test': (test_img.copy(), test_mask.copy()) if test_img else None,
            'description': f'50% real ({num_real}) + 50% artificial ({num_art_3})'
        }
        print(f"Set 3: {len(train_img) + num_art_3} images (50% real, 50% artificial)")
        
        # Set 4: 25% real + 75% artificial (1:3 ratio)
        num_art_4 = min(num_real * 3, num_artificial, max_images_per_set - num_real)
        training_sets['set4'] = {
            'train': (
                train_img.copy() + artificial_images[:num_art_4],
                train_mask.copy() + artificial_masks[:num_art_4]
            ),
            'test': (test_img.copy(), test_mask.copy()) if test_img else None,
            'description': f'25% real ({num_real}) + 75% artificial ({num_art_4})'
        }
        print(f"Set 4: {len(train_img) + num_art_4} images (25% real, 75% artificial)")
        
        # Set 5: 100% artificial
        num_art_5 = min(num_artificial, max_images_per_set)
        training_sets['set5'] = {
            'train': (
                artificial_images[:num_art_5].copy(),
                artificial_masks[:num_art_5].copy()
            ),
            'test': (test_img.copy(), test_mask.copy()) if test_img else None,
            'description': '100% artificial data'
        }
        print(f"Set 5: {num_art_5} images (100% artificial)")
    else:
        print("⚠ No artificial data provided - Sets 2-5 will be skipped")
    
    # Sets 6-10: Preprocessed real data
    if preprocessed_images:
        # Set 6: Real data preprocessed with manual threshold
        if 'threshold' in preprocessed_images:
            training_sets['set6'] = {
                'train': (
                    preprocessed_images['threshold'].copy(),
                    train_mask.copy()
                ),
                'test': (test_img.copy(), test_mask.copy()) if test_img else None,
                'description': 'Real data preprocessed with Manual Threshold method'
            }
            print(f"Set 6: {len(preprocessed_images['threshold'])} images (threshold preprocessed)")
        
        # Set 7: Real data preprocessed with HED
        if 'hed' in preprocessed_images:
            training_sets['set7'] = {
                'train': (
                    preprocessed_images['hed'].copy(),
                    train_mask.copy()
                ),
                'test': (test_img.copy(), test_mask.copy()) if test_img else None,
                'description': 'Real data preprocessed with HED method'
            }
            print(f"Set 7: {len(preprocessed_images['hed'])} images (HED preprocessed)")
        
        # Set 8: Real data preprocessed with gradient
        if 'gradient' in preprocessed_images:
            training_sets['set8'] = {
                'train': (
                    preprocessed_images['gradient'].copy(),
                    train_mask.copy()
                ),
                'test': (test_img.copy(), test_mask.copy()) if test_img else None,
                'description': 'Real data preprocessed with Gradient method'
            }
            print(f"Set 8: {len(preprocessed_images['gradient'])} images (gradient preprocessed)")
        
        # Set 9: Combination of sets 6-8 (all 3 preprocessing methods)
        if all(k in preprocessed_images for k in ['threshold', 'hed', 'gradient']):
            combined_imgs = (preprocessed_images['threshold'].copy() + 
                            preprocessed_images['hed'].copy() + 
                            preprocessed_images['gradient'].copy())
            # Masks repeated 3 times (one for each preprocessing method)
            combined_masks = train_mask.copy() + train_mask.copy() + train_mask.copy()
            
            training_sets['set9'] = {
                'train': (combined_imgs, combined_masks),
                'test': (test_img.copy(), test_mask.copy()) if test_img else None,
                'description': 'Combination of all 3 preprocessing methods (threshold + HED + gradient)'
            }
            print(f"Set 9: {len(combined_imgs)} images (all 3 preprocessing methods combined)")
        
        # Set 10: All preprocessing methods + original real data
        if all(k in preprocessed_images for k in ['threshold', 'hed', 'gradient']):
            if 'set9' in training_sets:
                combined_imgs = training_sets['set9']['train'][0]
                combined_masks = training_sets['set9']['train'][1]
            else:
                combined_imgs = (preprocessed_images['threshold'].copy() + 
                                preprocessed_images['hed'].copy() + 
                                preprocessed_images['gradient'].copy())
                combined_masks = train_mask.copy() + train_mask.copy() + train_mask.copy()
            
            # Original + all preprocessed
            all_imgs = train_img.copy() + combined_imgs
            all_masks = train_mask.copy() + combined_masks
            
            training_sets['set10'] = {
                'train': (all_imgs, all_masks),
                'test': (test_img.copy(), test_mask.copy()) if test_img else None,
                'description': 'Original real data + all preprocessing methods combined'
            }
            print(f"Set 10: {len(all_imgs)} images (original + all 3 preprocessing methods)")
    else:
        print("⚠ No preprocessed images provided - Sets 6-10 will be skipped")
    
    return training_sets


def generate_preprocessed_images_corrected(image_paths, methods=['threshold', 'gradient', 'hed']):
    """
    Generate preprocessed versions of ALL real images using traditional methods
    
    Args:
        image_paths: List of ALL training image paths
        methods: List of preprocessing methods to apply
        
    Returns:
        Dictionary with preprocessed images for each method
    """
    preprocessed = {method: [] for method in methods}
    
    print(f"Generating preprocessed images for {len(image_paths)} images...")
    print(f"Methods: {methods}")
    
    for idx, img_path in enumerate(image_paths):
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  ⚠ Could not load image {idx}: {img_path}")
                continue
                
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            if 'threshold' in methods:
                try:
                    preprocessed['threshold'].append(manual_threshold_segmentation(img))
                except Exception as e:
                    print(f"  ⚠ Error in threshold for image {idx}: {e}")
                    preprocessed['threshold'].append(img)
            
            if 'gradient' in methods:
                try:
                    preprocessed['gradient'].append(gradient_based_segmentation(img))
                except Exception as e:
                    print(f"  ⚠ Error in gradient for image {idx}: {e}")
                    preprocessed['gradient'].append(img)
            
            if 'hed' in methods:
                try:
                    preprocessed['hed'].append(hed_segmentation(img))
                except Exception as e:
                    print(f"  ⚠ Error in HED for image {idx}: {e}")
                    preprocessed['hed'].append(img)
            
            if (idx + 1) % 50 == 0:
                print(f"  Processed {idx + 1}/{len(image_paths)} images")
        
        except Exception as e:
            print(f"  ⚠ Error processing image {idx}: {e}")
            continue
    
    print(f"✓ Preprocessing complete:")
    for method in methods:
        print(f"  {method}: {len(preprocessed[method])} images")
    
    return preprocessed


def generate_sufficient_artificial_data(num_needed, image_size=(400, 300), avg_grain_area=1000):
    """
    Generate sufficient artificial data to meet paper requirements
    
    Args:
        num_needed: Minimum number of artificial images needed
        image_size: Size of generated images (default: 400x300 as per paper)
        avg_grain_area: Average grain area in μm² (default: 1000 as per paper)
    
    Returns:
        Tuple: (artificial_images, artificial_masks)
    """
    print(f"Generating {num_needed} artificial images...")
    print(f"Image size: {image_size}, Avg grain area: {avg_grain_area} μm²")
    
    generator = VoronoiGrainGenerator(
        image_size=image_size, 
        avg_grain_area=avg_grain_area
    )
    
    artificial_imgs = []
    artificial_masks = []
    
    for i in range(num_needed):
        try:
            img, mask = generator.generate_base_image()
            artificial_imgs.append(img)
            artificial_masks.append(mask)
            
            if (i + 1) % 100 == 0:
                print(f"  Generated {i + 1}/{num_needed} images")
        
        except Exception as e:
            print(f"  ⚠ Error generating image {i}: {e}")
            continue
    
    print(f"✓ Generated {len(artificial_imgs)} artificial images")
    return artificial_imgs, artificial_masks

