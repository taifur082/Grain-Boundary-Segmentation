"""Evaluation metrics for grain boundary segmentation."""

import numpy as np
import cv2


def calculate_dice_score(pred_mask, true_mask):
    """
    Calculate Dice coefficient (F1 score) for binary segmentation
    
    Args:
        pred_mask: Predicted binary mask (0 or 255)
        true_mask: Ground truth binary mask (0 or 255)
        
    Returns:
        Dice score (0-1)
    """
    # Convert to binary (0 or 1)
    pred = (pred_mask > 127).astype(np.float32)
    true = (true_mask > 127).astype(np.float32)
    
    intersection = np.sum(pred * true)
    union = np.sum(pred) + np.sum(true)
    
    if union == 0:
        return 1.0  # Both masks are empty
    
    dice = (2.0 * intersection) / union
    return dice


def calculate_iou_score(pred_mask, true_mask):
    """
    Calculate Intersection over Union (IoU) for binary segmentation
    
    Args:
        pred_mask: Predicted binary mask (0 or 255)
        true_mask: Ground truth binary mask (0 or 255)
        
    Returns:
        IoU score (0-1)
    """
    # Convert to binary (0 or 1)
    pred = (pred_mask > 127).astype(np.float32)
    true = (true_mask > 127).astype(np.float32)
    
    intersection = np.sum(pred * true)
    union = np.sum(pred) + np.sum(true) - intersection
    
    if union == 0:
        return 1.0  # Both masks are empty
    
    iou = intersection / union
    return iou


def calculate_line_intercept_metrics(pred_mask, true_mask, pixel_size_um=1.0, num_lines=10):
    """
    Calculate grain size using line intercept method (ASTM E112)
    
    Args:
        pred_mask: Predicted binary mask (0=boundary, 255=grain)
        true_mask: Ground truth binary mask
        pixel_size_um: Pixel size in micrometers
        num_lines: Number of lines to use for measurement
        
    Returns:
        Dictionary with x and y direction grain sizes
    """
    h, w = pred_mask.shape
    
    # Convert to binary
    pred_binary = (pred_mask > 127).astype(np.uint8)
    true_binary = (true_mask > 127).astype(np.uint8)
    
    # Generate horizontal and vertical lines
    pred_x_intercepts = []
    pred_y_intercepts = []
    true_x_intercepts = []
    true_y_intercepts = []
    
    # Horizontal lines (x-direction)
    y_coords = np.linspace(0, h-1, num_lines, dtype=int)
    for y in y_coords:
        pred_line = pred_binary[y, :]
        true_line = true_binary[y, :]
        
        # Count transitions (boundary crossings)
        pred_transitions = np.sum(np.diff(pred_line) != 0)
        true_transitions = np.sum(np.diff(true_line) != 0)
        
        if pred_transitions > 0:
            pred_x_intercepts.append(pred_transitions)
        if true_transitions > 0:
            true_x_intercepts.append(true_transitions)
    
    # Vertical lines (y-direction)
    x_coords = np.linspace(0, w-1, num_lines, dtype=int)
    for x in x_coords:
        pred_line = pred_binary[:, x]
        true_line = true_binary[:, x]
        
        # Count transitions
        pred_transitions = np.sum(np.diff(pred_line) != 0)
        true_transitions = np.sum(np.diff(true_line) != 0)
        
        if pred_transitions > 0:
            pred_y_intercepts.append(pred_transitions)
        if true_transitions > 0:
            true_y_intercepts.append(true_transitions)
    
    # Calculate average grain size (line length / number of intercepts)
    pred_x_avg = (w * pixel_size_um) / np.mean(pred_x_intercepts) if pred_x_intercepts else 0
    true_x_avg = (w * pixel_size_um) / np.mean(true_x_intercepts) if true_x_intercepts else 0
    pred_y_avg = (h * pixel_size_um) / np.mean(pred_y_intercepts) if pred_y_intercepts else 0
    true_y_avg = (h * pixel_size_um) / np.mean(true_y_intercepts) if true_y_intercepts else 0
    
    return {
        'x_direction': {'predicted': pred_x_avg, 'true': true_x_avg},
        'y_direction': {'predicted': pred_y_avg, 'true': true_y_avg}
    }


def calculate_planimetric_metrics(pred_mask, true_mask, pixel_size_um=1.0):
    """
    Calculate grain metrics using planimetric method (ASTM E112)
    
    Args:
        pred_mask: Predicted binary mask (0=boundary, 255=grain)
        true_mask: Ground truth binary mask
        pixel_size_um: Pixel size in micrometers
        
    Returns:
        Dictionary with grain count, average area, and circularity
    """
    # Convert to binary
    pred_binary = (pred_mask > 127).astype(np.uint8)
    true_binary = (true_mask > 127).astype(np.uint8)
    
    # Find connected components (grains)
    pred_num_labels, pred_labels = cv2.connectedComponents(pred_binary)
    true_num_labels, true_labels = cv2.connectedComponents(true_binary)
    
    # Calculate metrics for predicted
    pred_areas = []
    pred_perimeters = []
    for label_id in range(1, pred_num_labels):
        grain_mask = (pred_labels == label_id).astype(np.uint8)
        area = np.sum(grain_mask) * (pixel_size_um ** 2)  # Convert to μm²
        contours, _ = cv2.findContours(grain_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            perimeter = cv2.arcLength(contours[0], True) * pixel_size_um
            pred_areas.append(area)
            pred_perimeters.append(perimeter)
    
    # Calculate metrics for true
    true_areas = []
    true_perimeters = []
    for label_id in range(1, true_num_labels):
        grain_mask = (true_labels == label_id).astype(np.uint8)
        area = np.sum(grain_mask) * (pixel_size_um ** 2)
        contours, _ = cv2.findContours(grain_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            perimeter = cv2.arcLength(contours[0], True) * pixel_size_um
            true_areas.append(area)
            true_perimeters.append(perimeter)
    
    # Calculate circularity (4π*area/perimeter²)
    pred_circularities = []
    for area, perimeter in zip(pred_areas, pred_perimeters):
        if perimeter > 0:
            circularity = (4 * np.pi * area) / (perimeter ** 2)
            pred_circularities.append(circularity)
    
    true_circularities = []
    for area, perimeter in zip(true_areas, true_perimeters):
        if perimeter > 0:
            circularity = (4 * np.pi * area) / (perimeter ** 2)
            true_circularities.append(circularity)
    
    return {
        'total_grains': {
            'predicted': pred_num_labels - 1,
            'true': true_num_labels - 1
        },
        'avg_grain_area': {
            'predicted': np.mean(pred_areas) if pred_areas else 0,
            'true': np.mean(true_areas) if true_areas else 0
        },
        'circularity': {
            'predicted': np.mean(pred_circularities) if pred_circularities else 0,
            'true': np.mean(true_circularities) if true_circularities else 0
        }
    }


def calculate_error_percent(predicted, true_value):
    """
    Calculate percentage error
    
    Args:
        predicted: Predicted value
        true_value: True value
        
    Returns:
        Percentage error
    """
    if true_value == 0:
        return 0.0 if predicted == 0 else float('inf')
    
    error = abs(predicted - true_value) / true_value * 100
    return error

