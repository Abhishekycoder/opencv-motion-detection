"""
Motion Detection using Frame Differencing
==========================================
Technique : Frame Differencing
Language  : Python
Libraries : OpenCV, NumPy
Input     : Webcam (index 0) — change to video file path if needed
"""

import cv2
import numpy as np
from utils.frame_utils import preprocess_frame, draw_bounding_boxes
from utils.motion_utils import is_motion_detected, compute_diff_mask
import os
import time

# ─── Configuration ────────────────────────────────────────────────────────────
THRESHOLD_VALUE   = 25       # pixel delta to count as "changed"
MIN_CONTOUR_AREA  = 1500     # ignore tiny specks (noise)
BLUR_KERNEL_SIZE  = (21, 21) # Gaussian blur to smooth frame
SAVE_SNAPSHOTS    = True     # save a snapshot when motion is detected
OUTPUT_DIR        = "output" # folder for saved snapshots
# ──────────────────────────────────────────────────────────────────────────────


def run_motion_detection(source=0):
    """
    Main loop — capture frames, compare them, detect motion.

    Args:
        source: Camera index (0 = default webcam) or path to a video file.
    """
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("[ERROR] Cannot open video source:", source)
        print("        → Make sure your webcam is connected, or provide a valid video path.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("[INFO] Starting motion detection. Press 'q' to quit.\n")

    prev_frame  = None
    frame_count = 0
    snapshot_count = 0
    motion_start = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video stream.")
            break

        frame_count += 1
        gray = preprocess_frame(frame, BLUR_KERNEL_SIZE)

        # Skip first frame — nothing to compare against yet
        if prev_frame is None:
            prev_frame = gray
            continue

        # ── Core frame-differencing logic ─────────────────────────────────────
        diff_mask  = compute_diff_mask(prev_frame, gray, THRESHOLD_VALUE)
        contours   = cv2.findContours(diff_mask, cv2.RETR_EXTERNAL,
                                      cv2.CHAIN_APPROX_SIMPLE)[0]
        large_contours = [c for c in contours if cv2.contourArea(c) > MIN_CONTOUR_AREA]
        motion_detected = is_motion_detected(large_contours)
        # ──────────────────────────────────────────────────────────────────────

        # Annotate the live frame
        display = draw_bounding_boxes(frame.copy(), large_contours, motion_detected)

        # Status overlay
        status_text  = "MOTION DETECTED" if motion_detected else "No Motion"
        status_color = (0, 200, 80) if motion_detected else (180, 180, 180)
        cv2.putText(display, status_text, (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2, cv2.LINE_AA)
        cv2.putText(display, f"Frame: {frame_count}", (15, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

        # Console log
        if motion_detected:
            if motion_start is None:
                motion_start = time.time()
                print(f"[MOTION] Detected at frame {frame_count} — {len(large_contours)} region(s)")
            # Save snapshot (once per motion event, throttled to 1/sec)
            if SAVE_SNAPSHOTS and (time.time() - motion_start) < 0.5:
                snapshot_path = os.path.join(OUTPUT_DIR, f"snapshot_{snapshot_count:04d}.jpg")
                cv2.imwrite(snapshot_path, display)
                snapshot_count += 1
                print(f"  └─ Snapshot saved → {snapshot_path}")
        else:
            motion_start = None

        # Show windows
        cv2.imshow("Motion Detection — Live Feed", display)
        cv2.imshow("Difference Mask", diff_mask)

        prev_frame = gray

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("\n[INFO] Quit signal received.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Session ended. Frames processed: {frame_count}  |  Snapshots saved: {snapshot_count}")


if __name__ == "__main__":
    # ── Change source here ───────────────────────────────────────────────────
    # Webcam:     source = 0
    # Video file: source = "videos/sample.mp4"
    run_motion_detection(source=0)
