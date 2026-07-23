import cv2
import sys

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 2

cap = cv2.VideoCapture(idx)
if not cap.isOpened():
    print(f"FAILED to open camera index {idx}")
    sys.exit(1)

# throw away first few frames (camera warmup / autoexposure)
for _ in range(10):
    ok, frame = cap.read()

ok, frame = cap.read()
cap.release()

if not ok:
    print("FAILED to read frame")
    sys.exit(1)

out_path = f"test_frame_{idx}.jpg"
cv2.imwrite(out_path, frame)
print(f"OK: saved {out_path}, shape={frame.shape}")
