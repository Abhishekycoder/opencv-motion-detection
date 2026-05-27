"""
utils/frame_utils.py
────────────────────
Helper functions for frame pre-processing and visual annotation.
"""

import cv2
import numpy as np


def preprocess_frame(frame: np.ndarray, blur_kernel: tuple = (21, 21)) -> np.ndarray:
    """
    Convert a BGR frame to grayscale and apply Gaussian blur.

    Steps:
        1. cv2.cvtColor()  → remove colour information (luminance only)
        2. cv2.GaussianBlur() → smooth out camera noise

    Args:
        frame       : Raw BGR frame from VideoCapture.
        blur_kernel : Kernel size for Gaussian blur (must be odd numbers).

    Returns:
        Blurred grayscale frame (uint8, single channel).
    """
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, blur_kernel, 0)
    return blurred


def draw_bounding_boxes(
    frame: np.ndarray,
    contours: list,
    motion_detected: bool
) -> np.ndarray:
    """
    Draw green bounding boxes around each detected motion contour.

    Args:
        frame           : Original BGR frame to annotate.
        contours        : List of contours from cv2.findContours().
        motion_detected : Whether motion was detected this frame.

    Returns:
        Annotated BGR frame.
    """
    if not motion_detected or not contours:
        return frame

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 80), 2)
        # Small label above the box
        cv2.putText(frame, "Moving", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 80), 1, cv2.LINE_AA)

    return frame
