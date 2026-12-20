import io
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from PIL import Image, ImageDraw
import onnxruntime as ort

MODEL = "yolov8n-seg.onnx"
SHOT_URL = "http://127.0.0.1:8080/shot.jpg"
VIEW_PORT = 8090
INPUT_SIZE = 320
MASK_SIZE = 80
SCALE = MASK_SIZE / INPUT_SIZE
CONF_THRESH = 0.35
IOU_THRESH = 0.45
HEADLESS = "--no-view" in sys.argv

CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

PALETTE = np.array([
    [255, 56, 56], [255, 157, 151], [255, 112, 31], [255, 178, 29],
    [72, 249, 10], [0, 221, 187], [26, 147, 52], [0, 212, 187],
    [44, 153, 168], [0, 194, 255], [52, 69, 147], [100, 115, 255],
], dtype=np.float32)

latest_raw = None
raw_lock = threading.Lock()
raw_ready = threading.Event()
latest_jpeg = None
frame_cond = threading.Condition()

def camera_loop():
    global latest_raw
    while True:
        try:
            with urllib.request.urlopen(SHOT_URL, timeout=3) as resp:
                data = resp.read()
            with raw_lock:
                latest_raw = data
            raw_ready.set()
        except Exception:
            time.sleep(0.05)

HTML = b"""<!doctype html>
<html>
<head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>YOLOv8n-seg Fast</title>
<style>body{margin:0;background:#111;color:#fff;font-family:sans-serif;text-align:center}
img{width:100%;max-width:480px;height:auto}</style></head>
<body>
<p>YOLOv8n-seg Fast Local Stream</p>
<img src="/stream">
</body></html>"""

class StreamHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with frame_cond:
                        frame_cond.wait(timeout=1.0)
                        data = latest_jpeg
                    if data is None:
                        continue
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(data)).encode()
                        + b"\r\n\r\n" + data + b"\r\n"
                    )
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(HTML)))
            self.end_headers()
            self.wfile.write(HTML)

    def log_message(self, *args):
        pass

def nms(boxes, scores, iou_thresh):
    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return keep

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession(MODEL, sess_options=opts, providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name

threading.Thread(target=camera_loop, daemon=True).start()
if not HEADLESS:
    threading.Thread(
        target=lambda: ThreadingHTTPServer(("127.0.0.1", VIEW_PORT), StreamHandler).serve_forever(),
        daemon=True
    ).start()
    print(f"Fast mask stream ready: http://127.0.0.1:{VIEW_PORT}")
else:
    print("Headless segmentation mode (no Chrome stream)")

print("Waiting for first camera frame...")
raw_ready.wait()

try:
    while True:
        t0 = time.perf_counter()
        with raw_lock:
            raw = latest_raw
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.NEAREST)
        canvas = np.asarray(img, dtype=np.float32)
        tensor = np.transpose(canvas / 255.0, (2, 0, 1))[None, ...]
        prep_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        outs = sess.run(None, {inp_name: tensor})
        infer_ms = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        preds = outs[0][0].T
        proto_flat = outs[1][0].reshape(32, -1)

        cls_scores = preds[:, 4:84]
        cls_ids = cls_scores.argmax(axis=1)
        scores = cls_scores[np.arange(len(cls_ids)), cls_ids]
        keep_mask = scores >= CONF_THRESH

        hits = []
        labels = []
        draw_canvas = None if HEADLESS else canvas.copy()

        if np.any(keep_mask):
            boxes = preds[keep_mask, :4]
            scores = scores[keep_mask]
            cls_ids = cls_ids[keep_mask]
            coeffs = preds[keep_mask, 84:]
            keep = nms(boxes, scores, IOU_THRESH)

            for idx in keep:
                logits = (coeffs[idx] @ proto_flat).reshape(MASK_SIZE, MASK_SIZE)
                cx, cy, w, h = boxes[idx]
                mx1 = max(0, int((cx - w / 2) * SCALE))
                my1 = max(0, int((cy - h / 2) * SCALE))
                mx2 = min(MASK_SIZE, int((cx + w / 2) * SCALE) + 1)
                my2 = min(MASK_SIZE, int((cy + h / 2) * SCALE) + 1)

                crop_80 = np.zeros((MASK_SIZE, MASK_SIZE), dtype=bool)
                crop_80[my1:my2, mx1:mx2] = logits[my1:my2, mx1:mx2] > 0.0

                area_px = int(crop_80.sum()) * 16
                name = CLASSES[cls_ids[idx]]
                hits.append(f"{name} ({scores[idx]*100:.0f}%, {area_px}px)")

                if not HEADLESS:
                    m_up = np.asarray(
                        Image.fromarray(crop_80.astype(np.uint8) * 255)
                        .resize((INPUT_SIZE, INPUT_SIZE), Image.NEAREST)
                    ) > 0
                    color = PALETTE[cls_ids[idx] % len(PALETTE)]
                    draw_canvas[m_up] = draw_canvas[m_up] * 0.45 + color * 0.55
                    labels.append((
                        max(0, int(cx - w / 2)),
                        max(0, int(cy - h / 2) - 12),
                        f"{name} {scores[idx]*100:.0f}%",
                        tuple(int(c) for c in color),
                    ))

        if not HEADLESS:
            out_img = Image.fromarray(draw_canvas.clip(0, 255).astype(np.uint8))
            draw = ImageDraw.Draw(out_img)
            for lx, ly, txt, col in labels:
                draw.text((lx, ly), txt, fill=col)
            buf = io.BytesIO()
            out_img.save(buf, format="JPEG", quality=65)
            with frame_cond:
                latest_jpeg = buf.getvalue()
                frame_cond.notify_all()

        mask_ms = (time.perf_counter() - t2) * 1000
        total_ms = prep_ms + infer_ms + mask_ms
        fps = 1000.0 / total_ms if total_ms > 0 else 0.0
        print(f"[prep {prep_ms:3.0f} | inf {infer_ms:5.1f} | mask {mask_ms:4.1f} ms | {fps:.1f} FPS] {', '.join(hits) if hits else 'No objects'}")
except KeyboardInterrupt:
    print("\nStopped.")
