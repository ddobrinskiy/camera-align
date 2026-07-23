import json
import time

import cv2
import numpy as np

with open("config.json") as f:
    CONFIG = json.load(f)


def open_camera():
    """Open the configured camera, pinned to the calibrated resolution.

    Without explicitly setting width/height, AVFoundation can negotiate a
    different (e.g. 720p) mode depending on what else has the camera open,
    which silently breaks template matching (wrong scale) and crop math
    (frame smaller than the calibrated crop).
    """
    cap = cv2.VideoCapture(CONFIG["cam_index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG["frame_w"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["frame_h"])
    return cap

TEMPLATE = cv2.imread("template.png", cv2.IMREAD_COLOR)
TEMPLATE_GRAY = cv2.cvtColor(TEMPLATE, cv2.COLOR_BGR2GRAY)
TW, TH = CONFIG["template_w"], CONFIG["template_h"]

# search only a band around the expected location instead of the whole frame
MARGIN_X = 400
MARGIN_Y = 100

# below this match confidence, distrust the detection and hold the last smoothed position
CONF_THRESHOLD = 0.55
# EMA smoothing factor for the offset used to position the crop (lower = smoother/laggier)
SMOOTHING_ALPHA = 0.15

_smoothed_offset_x = 0.0
_smoothed_offset_y = 0.0
_smoothed_initialized = False


def smooth_offset(offset_x, offset_y, confidence):
    """EMA-smooth the offset, holding the last value when confidence is too low to trust."""
    global _smoothed_offset_x, _smoothed_offset_y, _smoothed_initialized

    if confidence < CONF_THRESHOLD:
        return _smoothed_offset_x, _smoothed_offset_y

    if not _smoothed_initialized:
        _smoothed_offset_x, _smoothed_offset_y = float(offset_x), float(offset_y)
        _smoothed_initialized = True
    else:
        a = SMOOTHING_ALPHA
        _smoothed_offset_x = a * offset_x + (1 - a) * _smoothed_offset_x
        _smoothed_offset_y = a * offset_y + (1 - a) * _smoothed_offset_y

    return _smoothed_offset_x, _smoothed_offset_y


def proposed_crop(frame_w, frame_h, offset_x, offset_y):
    out_w = CONFIG["out_w"]
    out_h = CONFIG["out_h"]
    base_x = CONFIG["base_crop_x"]
    base_y = CONFIG["base_crop_y"]
    # shift the crop the same direction the scene moved, to cancel the drift
    x = base_x - offset_x
    y = base_y - offset_y
    x = int(max(0, min(frame_w - out_w, x)))
    y = int(max(0, min(frame_h - out_h, y)))
    return x, y, out_w, out_h


def search_roi(frame_w, frame_h):
    x0 = max(0, CONFIG["template_x"] - MARGIN_X)
    x1 = min(frame_w, CONFIG["template_x"] + TW + MARGIN_X)
    y0 = max(0, CONFIG["template_y"] - MARGIN_Y)
    y1 = min(frame_h, CONFIG["template_y"] + TH + MARGIN_Y)
    return x0, y0, x1, y1


def detect(frame):
    """Locate TEMPLATE inside frame. Returns dict with match info + annotated frame."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = search_roi(w, h)
    roi = frame[y0:y1, x0:x1]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    t0 = time.time()
    result = cv2.matchTemplate(roi_gray, TEMPLATE_GRAY, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    elapsed = time.time() - t0

    match_x = x0 + max_loc[0]
    match_y = y0 + max_loc[1]

    offset_x = CONFIG["target_x"] - match_x
    offset_y = CONFIG["target_y"] - match_y

    smoothed_x, smoothed_y = smooth_offset(offset_x, offset_y, max_val)

    annotated = frame.copy()
    # search ROI (yellow)
    cv2.rectangle(annotated, (x0, y0), (x1, y1), (0, 255, 255), 1)
    # target position (blue)
    cv2.rectangle(
        annotated,
        (CONFIG["target_x"], CONFIG["target_y"]),
        (CONFIG["target_x"] + TW, CONFIG["target_y"] + TH),
        (255, 0, 0),
        2,
    )
    # detected match position (green)
    cv2.rectangle(annotated, (match_x, match_y), (match_x + TW, match_y + TH), (0, 255, 0), 2)

    # proposed OBS virtual-cam crop window (red) — driven by the smoothed offset
    crop_x, crop_y, crop_w, crop_h = proposed_crop(w, h, smoothed_x, smoothed_y)
    cv2.rectangle(annotated, (crop_x, crop_y), (crop_x + crop_w, crop_y + crop_h), (0, 0, 255), 2)

    text = (
        f"conf={max_val:.3f} raw_offset=({offset_x:+d},{offset_y:+d}) "
        f"smoothed=({smoothed_x:+.0f},{smoothed_y:+.0f}) match_ms={elapsed*1000:.0f}"
    )
    cv2.putText(annotated, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    return {
        "confidence": float(max_val),
        "match_x": match_x,
        "match_y": match_y,
        "offset_x": offset_x,
        "offset_y": offset_y,
        "smoothed_offset_x": smoothed_x,
        "smoothed_offset_y": smoothed_y,
        "crop_x": crop_x,
        "crop_y": crop_y,
        "crop_w": crop_w,
        "crop_h": crop_h,
        "match_ms": elapsed * 1000,
        "annotated": annotated,
    }


if __name__ == "__main__":
    cap = open_camera()
    for _ in range(10):
        cap.read()
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("failed to read frame")

    result = detect(frame)
    cv2.imwrite("detect_test.jpg", result["annotated"])
    print({k: v for k, v in result.items() if k != "annotated"})
