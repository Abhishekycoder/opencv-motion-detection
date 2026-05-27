"""
utils/motion_utils.py
─────────────────────
Core frame-differencing logic — comparing two frames to find motion.
"""

import cv2
import numpy as np


def compute_diff_mask(
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
    threshold_value: int = 25
) -> np.ndarray:
    """
    Compute a binary mask highlighting pixels that changed between two frames.

    Steps:
        1. cv2.absdiff()   → absolute pixel-by-pixel difference
        2. cv2.threshold() → turn the diff into a black-and-white mask
        3. cv2.dilate()    → expand white regions so small gaps merge

    Args:
        prev_frame       : Previous grayscale frame.
        curr_frame       : Current grayscale frame.
        threshold_value  : Min pixel delta to count as "changed" (0–255).

    Returns:
        Binary mask (uint8): 255 = changed pixel, 0 = unchanged.
    """
    # Step 1 — absolute difference
    diff = cv2.absdiff(prev_frame, curr_frame)

    # Step 2 — threshold to binary mask
    _, thresh = cv2.threshold(diff, threshold_value, 255, cv2.THRESH_BINARY)

    # Step 3 — dilate to fill small holes and connect nearby regions
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=2)

    return dilated


def is_motion_detected(contours: list) -> bool:
    """
    Decide if the contour list represents real motion.

    Args:
        contours : Filtered list of large-enough contours.

    Returns:
        True if at least one contour remains after filtering.
    """
    return len(contours) > 0


def get_motion_stats(contours: list) -> dict:
    """
    Summarise motion statistics for the current frame.

    Args:
        contours : Filtered contour list.

    Returns:
        dict with keys: region_count, total_area, largest_area.
    """
    if not contours:
        return {"region_count": 0, "total_area": 0, "largest_area": 0}

    areas        = [cv2.contourArea(c) for c in contours]
    total_area   = int(sum(areas))
    largest_area = int(max(areas))

    return {
        "region_count": len(contours),
        "total_area"  : total_area,
        "largest_area": largest_area,
    }
