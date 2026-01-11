"""Traditional segmentation methods for grain boundary detection."""

import numpy as np
import cv2


def manual_threshold_segmentation(image, threshold_value=130, use_adaptive=False):
    """
    Manual thresholding method (as per paper Section 2.1)
    
    Args:
        image: Input image (RGB or grayscale)
        threshold_value: Threshold value for standard thresholding
        use_adaptive: Whether to use adaptive thresholding
        
    Returns:
        Binary mask (0=boundary, 255=grain)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
    
    if use_adaptive:
        # Adaptive Gaussian threshold
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 55, 2
        )
    else:
        # Standard threshold
        _, thresh = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
    
    # Apply median blur (5x5 twice, then 7x7 twice)
    for _ in range(2):
        thresh = cv2.medianBlur(thresh, 5)
    for _ in range(2):
        thresh = cv2.medianBlur(thresh, 7)
    
    return thresh


def gradient_based_segmentation(image):
    """
    Gradient-based method using Canny edge detection (as per paper Section 2.2)
    
    Args:
        image: Input image (RGB or grayscale)
        
    Returns:
        Binary mask (0=boundary, 255=grain)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
    
    # Canny edge detection
    edges = cv2.Canny(gray, 50, 150)
    
    # Dilate edges to make them thicker
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    
    # Gaussian blur
    for _ in range(2):
        edges = cv2.GaussianBlur(edges, (3, 3), 0)
    
    # Threshold: edges (high values) become boundaries (0), rest becomes grains (255)
    _, thresh = cv2.threshold(edges, 50, 255, cv2.THRESH_BINARY)
    
    # Invert: edges become boundaries (black), rest is grains (white)
    mask = 255 - thresh
    
    # Fill holes to create grain regions
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    return mask


def hed_segmentation(image):
    """
    Holistically Nested Edge Detection (HED) method
    Note: For now, using simplified version. Full HED requires model loading.
    
    Args:
        image: Input image (RGB or grayscale)
        
    Returns:
        Binary mask (0=boundary, 255=grain)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
    
    # Simplified HED: using structured edge detection approximation
    # In practice, you'd load a pre-trained HED model
    # For now, using adaptive threshold as approximation
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 15, 2
    )
    
    # Invert to get grains as white
    mask = 255 - thresh
    
    return mask


def preprocess_with_traditional_method(image, method='threshold'):
    """
    Preprocess image using traditional segmentation method
    Used for training sets 6-10
    
    Args:
        image: Input image
        method: 'threshold', 'gradient', or 'hed'
        
    Returns:
        Preprocessed image
    """
    if method == 'threshold':
        return manual_threshold_segmentation(image, use_adaptive=True)
    elif method == 'gradient':
        return gradient_based_segmentation(image)
    elif method == 'hed':
        return hed_segmentation(image)
    else:
        return image

