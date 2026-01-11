"""Dataset class for grain boundary segmentation."""

import numpy as np
import cv2
from pathlib import Path
import torch
from torch.utils.data import Dataset


class GrainDataset(Dataset):
    """Dataset class for grain boundary segmentation"""
    
    def __init__(self, image_paths, mask_paths, transform=None, preprocessing=None):
        """
        Args:
            image_paths: List of paths to input images
            mask_paths: List of paths to mask images
            transform: Optional transform to apply to images
            preprocessing: Optional preprocessing function to apply
        """
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.preprocessing = preprocessing
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image = cv2.imread(str(self.image_paths[idx]))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load mask
        mask = cv2.imread(str(self.mask_paths[idx]), cv2.IMREAD_GRAYSCALE)
        
        # Apply preprocessing if specified
        if self.preprocessing:
            image = self.preprocessing(image)
        
        # Normalize image
        image = image.astype(np.float32) / 255.0
        
        # Normalize mask to binary (0 or 1)
        mask = (mask > 127).astype(np.float32)
        
        # Convert to tensors
        image = torch.from_numpy(image).permute(2, 0, 1)  # HWC to CHW
        mask = torch.from_numpy(mask).unsqueeze(0)  # Add channel dimension
        
        return image, mask

