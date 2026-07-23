import os
import threading
import time

import cv2
from flask import Flask, Response, jsonify

import tracker

INTERVAL_SEC = float(os.environ.get("INTERVAL_SEC", "1.0"))

app = Flask(__name__)

_lock = threading.Lock()
_latest_jpeg = None
_latest_status = {"ready": False}


def _capture_loop():
    global _latest_jpeg, _latest_status
    cap = cv2.VideoCapture(tracker.CONFIG["cam_index"])
    for _ in range(10):
        cap.read()  # warmup

    while True:
        start = time.time()
        ok, frame = cap.read()
        if ok:
            result = tracker.detect(frame)
            ok2, jpeg = cv2.imencode(".jpg", result["annotated"])
            status = {k: v for k, v in result.items() if k != "annotated"}
            status["ready"] = True
            status["ts"] = time.time()
            with _lock:
                if ok2:
                    _latest_jpeg = jpeg.tobytes()
                _latest_status = status
        elapsed = time.time() - start
        time.sleep(max(0.0, INTERVAL_SEC - elapsed))


@app.route("/")
def index():
    return """
<!doctype html>
<html>
<head>
<title>camera-align debug</title>
<style>
  body { font-family: monospace; background: #111; color: #eee; margin: 0; padding: 16px; }
  img { max-width: 100%; border: 1px solid #444; }
  #status { margin-top: 12px; font-size: 16px; white-space: pre; }
</style>
</head>
<body>
  <h2>camera-align debug</h2>
  <img id="frame" src="/frame.jpg" />
  <div id="status">loading...</div>
<script>
async function refresh() {
  document.getElementById('frame').src = '/frame.jpg?t=' + Date.now();
  const res = await fetch('/status.json');
  const s = await res.json();
  document.getElementById('status').textContent = JSON.stringify(s, null, 2);
}
setInterval(refresh, 1000);
refresh();
</script>
</body>
</html>
"""


@app.route("/frame.jpg")
def frame_jpg():
    with _lock:
        data = _latest_jpeg
    if data is None:
        return "not ready", 503
    return Response(data, mimetype="image/jpeg")


@app.route("/status.json")
def status_json():
    with _lock:
        return jsonify(_latest_status)


if __name__ == "__main__":
    t = threading.Thread(target=_capture_loop, daemon=True)
    t.start()
    app.run(host="127.0.0.1", port=5055, debug=False)
