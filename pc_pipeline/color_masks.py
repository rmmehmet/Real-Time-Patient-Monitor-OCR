# -*- coding: utf-8 -*-
"""
color_masks.py
==============
Builds per-channel HSV masks (green/yellow/white/red), combines them into one
image, and classifies a detected box's color by majority vote. HSV bound
arrays are module-level constants (built once, not per frame/channel) and
each mask stays single-channel until the final colorize step - see
README.md's "Performance optimizations" section for the full writeup.
"""

from typing import Dict
import cv2
import numpy as np

# Built once at import time, not per frame/channel. Sampled from real footage
# with hsv-find.py (+/- H:10 S:60 V:60 tolerance); white/red sit near the
# H=0/179 wrap boundary so each needs a two-range OR, green/yellow don't.
GREEN_LOW = np.array([50, 195, 155])
GREEN_HIGH = np.array([70, 255, 255])
YELLOW_LOW = np.array([18, 195, 195])
YELLOW_HIGH = np.array([38, 255, 255])
WHITE_LOW1 = np.array([0, 0, 194])
WHITE_HIGH1 = np.array([10, 60, 255])
WHITE_LOW2 = np.array([170, 0, 194])
WHITE_HIGH2 = np.array([179, 60, 255])
RED_LOW1 = np.array([0, 129, 195])
RED_HIGH1 = np.array([13, 249, 255])
RED_LOW2 = np.array([173, 129, 195])
RED_HIGH2 = np.array([179, 249, 255])

# Frame-to-frame stabilization: a small close (dilate+erode) fills the 1px
# gaps video noise punches into anti-aliased glyph edges, without shrinking a
# stroke. Close-only - a matching open eroded thin strokes (e.g. "HR") to
# unreadable fragments (confirmed on real footage).
_MASK_STABILIZE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def hsv_conversion(image: np.ndarray) -> np.ndarray:
    """Converts a BGR image to HSV color space.

    Args:
        image: The input image in BGR format.

    Returns:
        The image in HSV format.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


def get_green_mask(hsv_frame: np.ndarray) -> np.ndarray:
    """Single-channel binary mask (0/255) for the green color channel."""
    return cv2.inRange(hsv_frame, GREEN_LOW, GREEN_HIGH)


def get_yellow_mask(hsv_frame: np.ndarray) -> np.ndarray:
    """Single-channel binary mask (0/255) for the yellow color channel."""
    return cv2.inRange(hsv_frame, YELLOW_LOW, YELLOW_HIGH)


def get_white_mask(hsv_frame: np.ndarray) -> np.ndarray:
    """Single-channel binary mask (0/255) for the white channel (wraps
    around hue 0, so it's the OR of two ranges)."""
    mask1 = cv2.inRange(hsv_frame, WHITE_LOW1, WHITE_HIGH1)
    mask2 = cv2.inRange(hsv_frame, WHITE_LOW2, WHITE_HIGH2)
    return cv2.bitwise_or(mask1, mask2, dst=mask1)  # dst=mask1: reuse its buffer, it's a throwaway


def get_red_mask(hsv_frame: np.ndarray) -> np.ndarray:
    """Single-channel binary mask (0/255) for the red color channel (wraps
    around hue 0, so it's the OR of two ranges)."""
    mask1 = cv2.inRange(hsv_frame, RED_LOW1, RED_HIGH1)
    mask2 = cv2.inRange(hsv_frame, RED_LOW2, RED_HIGH2)
    return cv2.bitwise_or(mask1, mask2, dst=mask1)


# Maps channel name -> mask builder; add a new channel by adding an entry
# here. Iteration order is also classify_channel's tie-break precedence.
MASK_BUILDERS = {
    "green": get_green_mask,
    "yellow": get_yellow_mask,
    "white": get_white_mask,
    "red": get_red_mask,
}

def build_all_masks(frame: np.ndarray, active_channels: Dict[str, bool]) -> Dict[str, np.ndarray]:
    """Builds a mask for each active channel; inactive channels are skipped entirely.

    Args:
        frame: Original BGR frame.
        active_channels: {"green": bool, "yellow": bool, "white": bool, "red": bool}.

    Returns:
        {channel: mask}, each mask a single-channel uint8 array (0/255).
    """
    hsv_frame = hsv_conversion(frame)
    masks = {}
    for name, builder in MASK_BUILDERS.items():
        if active_channels.get(name, True):
            masks[name] = builder(hsv_frame)
    return masks

def build_combined_mask(frame: np.ndarray, masks: Dict[str, np.ndarray]) -> np.ndarray:
    """OR-combines all active masks into one, then colorizes against `frame`
    exactly once. Mathematically identical to colorizing each channel and
    OR-ing the colored images, but far less memory traffic.

    Args:
        frame: Original BGR frame (shape + source pixels for colorizing).
        masks: Output of build_all_masks.

    Returns:
        A BGR image containing all active color channels, black elsewhere.
    """
    if not masks:
        return np.zeros_like(frame)

    mask_iter = iter(masks.values())
    # .copy(): masks.values() are the same array objects classify_channel/
    # annotate_frame will read afterwards - the OR-accumulation below must not
    # mutate the first channel's own mask in place.
    combined_mask = next(mask_iter).copy()
    for mask in mask_iter:
        cv2.bitwise_or(combined_mask, mask, dst=combined_mask)

    # See _MASK_STABILIZE_KERNEL above: close only, in place (dst=combined_mask -
    # combined_mask is a throwaway intermediate at this point, nothing after this
    # reads the pre-morphology version).
    cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, _MASK_STABILIZE_KERNEL, dst=combined_mask)

    return cv2.bitwise_and(frame, frame, mask=combined_mask)

def classify_channel(masks: Dict[str, np.ndarray], x1: int, y1: int, x2: int, y2: int) -> str:
    """Classifies a box's color by majority vote over its whole region, not
    just its center pixel - a box's center frequently lands in a background
    gap (between letters, or label/value), which single-pixel sampling would
    misclassify as "unknown".

    Args:
        masks: Output of build_all_masks.
        x1, y1, x2, y2: Bounding box of the detected box (inclusive).

    Returns:
        The channel with the most matching pixels in the box, or "unknown"
        if none match.
    """
    if not masks:
        return "unknown"

    # All masks share the frame's shape.
    h, w = next(iter(masks.values())).shape[:2]
    x1c = max(0, min(int(x1), w - 1))
    y1c = max(0, min(int(y1), h - 1))
    x2c = max(0, min(int(x2), w - 1))
    y2c = max(0, min(int(y2), h - 1))
    if x2c < x1c or y2c < y1c:
        return "unknown"

    best_name = "unknown"
    best_count = 0
    for name, mask in masks.items():
        count = int(np.count_nonzero(mask[y1c:y2c + 1, x1c:x2c + 1]))
        if count > best_count:
            best_count = count
            best_name = name
    return best_name
