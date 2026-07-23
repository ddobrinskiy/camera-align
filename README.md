# camera-align

Counteracts macOS Center Stage's auto-pan/zoom drift on a webcam feed by tracking a fixed
reference point in the room (e.g. the edge of a mirror/frame) via OpenCV template matching,
then computing a stable crop window centered on your face. Intended to feed an OBS virtual
camera that apps like Zoom can select, so framing stays put instead of drifting as Center
Stage recenters.

## Setup

```bash
uv venv
uv pip install -r requirements.txt
.venv/bin/playwright install chromium
```

## Usage

1. **Calibrate** — with your camera in the desired framing, pick a bounding box around a
   high-contrast fixed edge in the background, and roughly where your face is:

   ```bash
   .venv/bin/python calibrate.py <edge_x> <edge_y> <edge_w> <edge_h> <face_center_x> <face_center_y>
   ```

   This saves `template.png` + `config.json`. Check `calib_preview.jpg` to confirm the boxes
   look right (not committed to git — contains your face).

2. **Debug view** — live detection overlay in a browser (search region, target vs. detected
   edge position, proposed crop):

   ```bash
   INTERVAL_SEC=1 .venv/bin/python app.py
   # open http://127.0.0.1:5055/
   ```

3. **Production** — continuously outputs the corrected feed to an OBS virtual camera, only
   re-running detection every 30s (configurable):

   ```bash
   .venv/bin/python prod.py
   # select "OBS Virtual Camera" in Zoom
   ```

   Requires OBS Studio installed (for its virtual camera driver) — launch OBS once and click
   "Start Virtual Camera" to register the driver with macOS before first use.

## How it works

- `tracker.py` — template matching (`cv2.matchTemplate`) locates the reference edge each
  detection cycle, within a search band (not the whole frame, for speed). The offset from
  its calibrated position is EMA-smoothed and gated on match confidence, so noisy matches
  don't jitter the crop.
- `app.py` — Flask debug server with a live-refreshing annotated frame + JSON stats.
- `prod.py` — captures at full camera framerate, applies the current crop every frame, and
  re-runs detection on a slower interval, streaming to a virtual camera via `pyvirtualcam`.

## Known limitations

- Template matching is scale-sensitive: if Center Stage zooms in/out (not just pans), match
  confidence drops and the crop can degrade. Recalibrating after a zoom change helps; a more
  robust fix would be multi-scale matching.
