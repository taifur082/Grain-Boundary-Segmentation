"""Voronoi-based artificial grain generation."""

import numpy as np
import cv2
import random
from scipy.spatial import Voronoi


class VoronoiGrainGenerator:
    """Generate artificial grain images using Voronoi tessellation"""
    
    def __init__(self, image_size=(400, 400), avg_grain_area=1000, seed=42):
        """
        Args:
            image_size: Tuple of (height, width) for generated images
            avg_grain_area: Average grain area in pixels
            seed: Random seed for reproducibility
        """
        self.image_size = image_size
        self.avg_grain_area = avg_grain_area
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)
        
        total_area = image_size[0] * image_size[1]
        num_points = int(total_area / avg_grain_area)
        self.num_points = num_points
        print(f"Voronoi generator: {num_points} points for {image_size} image")
    
    def generate_voronoi_mask(self, points, plot_area, image_area):
        """Create binary mask from Voronoi tessellation"""
        x_min, x_max, y_min, y_max = plot_area
        img_x_min, img_x_max, img_y_min, img_y_max = image_area
        
        vor = Voronoi(points)
        plot_width = int(x_max - x_min)
        plot_height = int(y_max - y_min)
        mask = np.ones((plot_height, plot_width), dtype=np.uint8) * 255
        
        # Draw Voronoi boundaries
        for ridge_vertices in vor.ridge_vertices:
            if -1 not in ridge_vertices:
                v1, v2 = vor.vertices[ridge_vertices]
                x1, y1 = int(v1[0] - x_min), int(v1[1] - y_min)
                x2, y2 = int(v2[0] - x_min), int(v2[1] - y_min)
                cv2.line(mask, (x1, y1), (x2, y2), 0, 2)
        
        # Crop to image area
        img_x_start = int(img_x_min - x_min)
        img_x_end = int(img_x_max - x_min)
        img_y_start = int(img_y_min - y_min)
        img_y_end = int(img_y_max - y_min)
        
        return mask[img_y_start:img_y_end, img_x_start:img_x_end]
    
    def add_pores(self, image, num_pores=None, num_dots=None):
        """Add pores (dots) to the image"""
        h, w = image.shape[:2]
        total_pixels = h * w
        
        if num_pores is None:
            # Scale proportionally based on image size
            scale_factor = total_pixels / (400 * 400)  # Normalize to 400x400
            base_pores = random.randint(1000, 2000)  # Per Table 5
            num_pores = int(base_pores * scale_factor)
        
        if num_dots is None:
            # Scale black pixels proportionally
            scale_factor = total_pixels / (400 * 400)
            base_dots = random.randint(10000, 20000)
            num_dots = int(base_dots * scale_factor)
        
        # Add pores - use smaller radius or make them hollow to reduce coverage
        for _ in range(num_pores):
            x, y = random.randint(0, w-1), random.randint(0, h-1)
            radius = random.randint(3, 15)  # Reduced max radius from 25 to 15
            # Use thickness=1 instead of -1 to make hollow circles
            cv2.circle(image, (x, y), radius, 0, 1)
        
        # Add black dots
        for _ in range(num_dots):
            x, y = random.randint(0, w-1), random.randint(0, h-1)
            image[y, x] = 0
        return image
    
    def add_gaussian_noise(self, image):
        """Add Gaussian noise to simulate grain color"""
        # Only apply to white pixels (grains), not black pixels (boundaries/defects)
        white_mask = image > 200
        noise = np.random.normal(100, 10, image.shape)
        noisy_image = image.copy().astype(np.float32)
        
        # Subtract noise only from white pixels (grains)
        # This should make white (255) become gray (~155), not black
        noisy_image[white_mask] = np.clip(noisy_image[white_mask] - noise[white_mask], 0, 255)
        
        return noisy_image.astype(np.uint8)
    
    def add_polishing_scratches(self, image, num_scratches=None):
        """Add random polishing scratches"""
        if num_scratches is None:
            num_scratches = random.randint(2, 10)
        h, w = image.shape[:2]
        plot_size = 800
        
        for _ in range(num_scratches):
            x1, y1 = random.uniform(0, plot_size), random.uniform(0, plot_size)
            x2, y2 = random.uniform(0, plot_size), random.uniform(0, plot_size)
            # Map from plot coordinates (0-800) to image coordinates (0-400)
            # Image area is (200, 600) in plot space, so subtract 200
            img_x1, img_y1 = int(x1 - 200), int(y1 - 200)
            img_x2, img_y2 = int(x2 - 200), int(y2 - 200)
            if (0 <= img_x1 < w and 0 <= img_y1 < h and 
                0 <= img_x2 < w and 0 <= img_y2 < h):
                cv2.line(image, (img_x1, img_y1), (img_x2, img_y2), 0, 1)
        return image
    
    def generate_base_image(self, plot_area=(0, 800, 0, 800), image_area=(200, 600, 200, 600)):
        """
        Generate base artificial grain image
        
        Args:
            plot_area: Tuple of (x_min, x_max, y_min, y_max) for Voronoi plot area
            image_area: Tuple of (x_min, x_max, y_min, y_max) for image crop area
            
        Returns:
            Tuple: (image, mask)
        """
        x_min, x_max, y_min, y_max = plot_area
        
        # Generate Voronoi points
        points = np.random.uniform(
            low=[x_min, y_min], 
            high=[x_max, y_max], 
            size=(self.num_points, 2)
        )
        
        # Create Voronoi mask
        mask = self.generate_voronoi_mask(points, plot_area, image_area)
        
        # Add noise
        image = mask.copy()
        image = self.add_polishing_scratches(image)
        image = self.add_pores(image)
        image = self.add_gaussian_noise(image)
        
        return image, mask

    def apply_noise_variations(self, base_image, variation_set):
        """
        Apply different noise variations as per Table 6 in the paper
        
        Args:
            base_image: Base image to apply noise to
            variation_set: Integer from 1-8 specifying variation type
            
        Returns:
            Image with noise variation applied
        """
        image = base_image.copy()
        
        variations = {
            1: {'erosion_dilation': True, 'gaussian_blur': False, 'median_blur': True, 'median_iterations': 1},
            2: {'erosion_dilation': True, 'gaussian_blur': False, 'median_blur': True, 'median_iterations': 2},
            3: {'erosion_dilation': True, 'gaussian_blur': True, 'gaussian_iterations': 1, 'median_blur': False},
            4: {'erosion_dilation': True, 'gaussian_blur': True, 'gaussian_iterations': 2, 'median_blur': False},
            5: {'erosion_dilation': False, 'gaussian_blur': False, 'median_blur': True, 'median_iterations': 1},
            6: {'erosion_dilation': False, 'gaussian_blur': False, 'median_blur': True, 'median_iterations': 2},
            7: {'erosion_dilation': False, 'gaussian_blur': True, 'gaussian_iterations': 1, 'median_blur': False},
            8: {'erosion_dilation': False, 'gaussian_blur': True, 'gaussian_iterations': 2, 'median_blur': False},
        }
        
        if variation_set not in variations:
            return image
        
        params = variations[variation_set]
        
        if params.get('erosion_dilation', False):
            thresh = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 15, 2
            )
            image = cv2.bitwise_not(thresh)
        
        if params.get('gaussian_blur', False):
            iterations = params.get('gaussian_iterations', 1)
            for _ in range(iterations):
                image = cv2.GaussianBlur(image, (15, 15), 0)
        
        if params.get('median_blur', False):
            iterations = params.get('median_iterations', 1)
            for _ in range(iterations):
                image = cv2.medianBlur(image, 5)
        
        return image

