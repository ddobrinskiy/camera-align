import cv2
import json
import sys

CAM_INDEX = 0
# pin an explicit resolution request so it doesn't silently negotiate a
# different mode (e.g. 720p) depending on what else has the camera open
REQUEST_W, REQUEST_H = 1920, 1080

# bbox around the mirror's left edge: x, y, w, h
X, Y, W, H = (int(a) for a in (sys.argv[1:5] if len(sys.argv) > 4 else (1470, 100, 150, 750)))
# where the face currently is (picked by eye), output crop will be centered on this
FACE_CX, FACE_CY = (int(a) for a in (sys.argv[5:7] if len(sys.argv) > 6 else (855, 415)))

# output crop size for the OBS virtual cam (must leave room to shift for drift correction)
OUT_W, OUT_H = (int(a) for a in (sys.argv[7:9] if len(sys.argv) > 8 else (1120, 880)))
# the macOS virtual-cam pixel buffer requires width to be a multiple of 32
# (a CVPixelBuffer/IOSurface row-alignment constraint); otherwise every frame
# is rejected with "Pixel buffer size mismatch". Height has no such constraint.
OUT_W = (OUT_W // 32) * 32

cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUEST_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUEST_H)
if not cap.isOpened():
    print("FAILED to open camera")
    sys.exit(1)

for _ in range(10):
    ok, frame = cap.read()
ok, frame = cap.read()
cap.release()

if not ok:
    print("FAILED to read frame")
    sys.exit(1)

h, w = frame.shape[:2]
template = frame[Y:Y + H, X:X + W].copy()
cv2.imwrite("template.png", template)

base_crop_x = int(max(0, min(w - OUT_W, FACE_CX - OUT_W / 2)))
base_crop_y = int(max(0, min(h - OUT_H, FACE_CY - OUT_H / 2)))

preview = frame.copy()
cv2.rectangle(preview, (X, Y), (X + W, Y + H), (0, 0, 255), 3)
cv2.rectangle(preview, (base_crop_x, base_crop_y), (base_crop_x + OUT_W, base_crop_y + OUT_H), (0, 255, 0), 3)
cv2.drawMarker(preview, (FACE_CX, FACE_CY), (255, 0, 255), cv2.MARKER_CROSS, 30, 3)
cv2.imwrite("calib_preview.jpg", preview)

config = {
    "cam_index": CAM_INDEX,
    "frame_w": w,
    "frame_h": h,
    "template_x": X,
    "template_y": Y,
    "template_w": W,
    "template_h": H,
    # target position = where the template currently sits; this frame IS the "correct" framing
    "target_x": X,
    "target_y": Y,
    "out_w": OUT_W,
    "out_h": OUT_H,
    "base_crop_x": base_crop_x,
    "base_crop_y": base_crop_y,
}
with open("config.json", "w") as f:
    json.dump(config, f, indent=2)

print(f"OK: frame {w}x{h}, template bbox=({X},{Y},{W},{H}), base_crop=({base_crop_x},{base_crop_y},{OUT_W},{OUT_H})")
print("Saved template.png, calib_preview.jpg, config.json")
