import os
import time

import cv2
import numpy as np
import pyvirtualcam
from pyvirtualcam import PixelFormat

import tracker

DETECT_INTERVAL_SEC = float(os.environ.get("PROD_INTERVAL_SEC", "30"))

CONFIG = tracker.CONFIG


def main():
    cap = tracker.open_camera()
    if not cap.isOpened():
        raise SystemExit("failed to open camera")
    for _ in range(10):
        ok, frame = cap.read()  # warmup

    if not ok or frame.shape[1] != CONFIG["frame_w"] or frame.shape[0] != CONFIG["frame_h"]:
        raise SystemExit(
            f"camera returned {frame.shape[1]}x{frame.shape[0]}, expected "
            f"{CONFIG['frame_w']}x{CONFIG['frame_h']} (calibrated resolution). "
            "Close other apps that might be using the camera and retry, or re-run calibrate.py."
        )

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out_w, out_h = CONFIG["out_w"], CONFIG["out_h"]

    print(f"starting virtual cam {out_w}x{out_h} @ {fps:.0f}fps, "
          f"re-detecting every {DETECT_INTERVAL_SEC:.0f}s")

    current_crop = (CONFIG["base_crop_x"], CONFIG["base_crop_y"], out_w, out_h)
    last_detect = 0.0

    with pyvirtualcam.Camera(width=out_w, height=out_h, fps=fps, fmt=PixelFormat.BGR) as cam:
        print(f"virtual camera running: {cam.device}")
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            now = time.time()
            if now - last_detect >= DETECT_INTERVAL_SEC:
                result = tracker.detect(frame)
                current_crop = (result["crop_x"], result["crop_y"], result["crop_w"], result["crop_h"])
                last_detect = now
                print(f"[detect] conf={result['confidence']:.3f} "
                      f"offset=({result['offset_x']:+d},{result['offset_y']:+d}) "
                      f"smoothed=({result['smoothed_offset_x']:+.0f},{result['smoothed_offset_y']:+.0f}) "
                      f"crop=({current_crop[0]},{current_crop[1]})")

            x, y, w, h = current_crop
            # column-cropping breaks row-major contiguity; pyvirtualcam's native
            # backend reads the raw buffer, so a strided view here corrupts the frame
            cropped = np.ascontiguousarray(frame[y:y + h, x:x + w])
            cam.send(cropped)
            cam.sleep_until_next_frame()


if __name__ == "__main__":
    main()
