# -*- coding: utf-8 -*-
"""
color_masks.py
==============
Color mask generation and classification functions for different color channels.
"""

from typing import Dict
import cv2
import numpy as np

def hsv_conversion(image: np.ndarray) -> np.ndarray:
    """Converts a BGR image to HSV color space.
    
    Args:
        image: The input image in BGR format.
        
    Returns:
        The image in HSV format.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

def get_green_mask(hsv_frame: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Generates a mask for the green color channel.

    Args:
        hsv_frame: The image in HSV format.
        image: The original BGR image.

    Returns:
        The masked image for the green color channel.
    """
    low_green = np.array([50, 25, 25])
    high_green = np.array([70, 255, 255])
    mask = cv2.inRange(hsv_frame, low_green, high_green)
    return cv2.bitwise_and(image, image, mask=mask)

def get_yellow_mask(hsv_frame: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Generates a mask for the yellow color channel.

    Args:
        hsv_frame: The image in HSV format.
        image: The original BGR image.

    Returns:
        The masked image for the yellow color channel.
    """
    low_yellow = np.array([25, 80, 80])
    high_yellow = np.array([40, 255, 255])
    mask = cv2.inRange(hsv_frame, low_yellow, high_yellow)
    return cv2.bitwise_and(image, image, mask=mask)

def get_red_mask(hsv_frame: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Generates a mask for the red color channel.

    Args:
        hsv_frame: The image in HSV format.
        image: The original BGR image.

    Returns:
        The masked image for the red color channel.
    """
    low_red1 = np.array([0, 70, 50])
    high_red1 = np.array([10, 255, 255])
    low_red2 = np.array([170, 70, 50])
    high_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv_frame, low_red1, high_red1)
    mask2 = cv2.inRange(hsv_frame, low_red2, high_red2)
    mask = mask1 | mask2
    return cv2.bitwise_and(image, image, mask=mask)

def get_white_mask(hsv_frame: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Generates a mask for the white color channel.

    Args:
        hsv_frame: The image in HSV format.
        image: The original BGR image.

    Returns:
        The masked image for the white color channel.
    """
    low_white = np.array([0, 0, 168])
    high_white = np.array([172, 111, 255])
    mask = cv2.inRange(hsv_frame, low_white, high_white)
    return cv2.bitwise_and(image, image, mask=mask)

def get_gray_mask(hsv_frame: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Generates a mask for the gray color channel.

    Args:
        hsv_frame: The image in HSV format.
        image: The original BGR image.

    Returns:
        The masked image for the gray color channel.
    """
    low_gray = np.array([0, 0, 108])
    high_gray = np.array([180, 20, 127])
    mask = cv2.inRange(hsv_frame, low_gray, high_gray)
    return cv2.bitwise_and(image, image, mask=mask)

# Channel mask builders mapping. To add a new color channel, define a new mask function and add it here.
# This dictionary is used in build_all_masks to generate masks for active channels.

MASK_BUILDERS = {
    "green": get_green_mask,
    "yellow": get_yellow_mask,
    "red": get_red_mask,
    "white": get_white_mask,
    "gray": get_gray_mask,
}

def build_all_masks(frame: np.ndarray, active_channels: Dict[str, bool]) -> Dict[str, np.ndarray]:
    """Activate color channels and generate their corresponding masks.
    Closed channels are not generated; they are completely excluded from both visualization and OCR input.

    Args:
        frame: Original BGR frame.
        active_channels: {"green": bool, "yellow": bool, "red": bool, "white": bool, "gray": bool}

    Returns:
        A dictionary of active channel masks: {"green": mask, "yellow": mask, ...}
    """
    hsv_frame = hsv_conversion(frame)
    masks = {}
    for name, builder in MASK_BUILDERS.items():
        if active_channels.get(name, True):
            masks[name] = builder(hsv_frame, frame)
    return masks

def build_combined_mask(masks: Dict[str, np.ndarray], frame_shape: tuple) -> np.ndarray:
    """Combines multiple color masks into a single image (bitwise OR).

    This is the main optimization that allows PaddleOCR/RKNN detection to run once
    instead of four times.

    Args:
        masks: Output of build_all_masks (active channels).
        frame_shape: Dimensions of the original frame (h, w, 3); used to create
            an empty image if no channels are active.

    Returns:
        A combined image containing all active color channels.
    """
    if not masks:
        return np.zeros(frame_shape, dtype=np.uint8)

    combined = None
    for masked_image in masks.values():
        combined = masked_image if combined is None else cv2.bitwise_or(combined, masked_image)
    return combined

def classify_channel(masks: Dict[str, np.ndarray], cx: int, cy: int) -> str:
    """Classifies the color channel of a detected text box based on its center pixel.

    Args:
        masks: Output of build_all_masks.
        cx, cy: Coordinates of the detected box's center.

    Returns:
        Channel name ("green", "yellow", "red", "white", "gray") or "unknown" if not found in any active mask.
    """
    for name, masked_image in masks.items():
        h, w = masked_image.shape[:2]
        if 0 <= cy < h and 0 <= cx < w and masked_image[cy, cx].any():
            return name
    return "unknown"