import io
import time
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from PIL import Image, ImageDraw
import onnxruntime as ort

MODEL = "yolov5n-seg.onnx"
CAM_URL = "http://127.0.0.1:8080/shot.jpg"
STREAM_PORT = 8090
IMG_SIZE = 320
CONF_THRESH = 0.35
IOU_THRESH = 0.45

latest_raw = None
latest_jpeg = None
lock_raw = threading.Lock()
lock_jpeg = threading.Lock()
running = True

def nms_numpy(boxes, scores, iou_thresh):
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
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
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return keep

def cam_reader():
    global latest_raw
    while running:
        try:
            with urllib.request.urlopen(CAM_URL, timeout=1.5) as resp:
                data = resp.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            with lock_raw:
                latest_raw = img
        except Exception:
            time.sleep(0.05)

class MJPEGHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        while running:
            with lock_jpeg:
                jpg = latest_jpeg
            if jpg is None:
                time.sleep(0.02)
                continue
            try:
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
                time.sleep(0.03)
            except Exception:
                break

    def log_message(self, format, *args):
        return

def start_server():
    server = ThreadingHTTPServer(("127.0.0.1", STREAM_PORT), MJPEGHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession(MODEL, sess_options=opts, providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name
print(f"Loaded {MODEL} | Streaming on http://127.0.0.1:{STREAM_PORT}")

threading.Thread(target=cam_reader, daemon=True).start()
start_server()

while running:
    with lock_raw:
        img = None if latest_raw is None else latest_raw
    if img is None:
        time.sleep(0.02)
        continue

    t0 = time.perf_counter()
    resized = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.uint8)
    blob = arr.transpose(2, 0, 1)[None].astype(np.float32) * (1.0 / 255.0)

    t1 = time.perf_counter()
    preds, protos = sess.run(None, {in_name: blob})
    t2 = time.perf_counter()

    # YOLOv5-seg output: preds (1, 6300, 117), protos (1, 32, 80, 80)
    det = preds[0]
    proto = protos[0]

    obj_conf = det[:, 4]
    cls_scores = det[:, 5:85]
    cls_ids = np.argmax(cls_scores, axis=1)
    scores = obj_conf * cls_scores[np.arange(len(det)), cls_ids]

    keep = scores >= CONF_THRESH
    det = det[keep]
    scores = scores[keep]
    cls_ids = cls_ids[keep]

    overlay = arr.copy()
    draw_boxes = []
    num_det = 0
    total_area_px = 0

    if len(det) > 0:
        cx, cy, w, h = det[:, 0], det[:, 1], det[:, 2], det[:, 3]
        x1 = np.clip(cx - w * 0.5, 0, IMG_SIZE - 1)
        y1 = np.clip(cy - h * 0.5, 0, IMG_SIZE - 1)
        x2 = np.clip(cx + w * 0.5, 0, IMG_SIZE)
        y2 = np.clip(cy + h * 0.5, 0, IMG_SIZE)
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        idxs = nms_numpy(boxes_xyxy, scores, IOU_THRESH)
        proto_flat = proto.reshape(32, -1)
        num_det = len(idxs)

        for i in idxs:
            bx1, by1, bx2, by2 = boxes_xyxy[i].astype(int)

            # Fast 80x80 mask assembly & crop-and-count (x16 scale)
            mx1, my1 = max(0, bx1 // 4), max(0, by1 // 4)
            mx2, my2 = min(80, (bx2 + 3) // 4), min(80, (by2 + 3) // 4)

            coeff = det[i, 85:117]
            mask_80 = (coeff @ proto_flat).reshape(80, 80)

            crop = np.zeros((80, 80), dtype=np.uint8)
            crop[my1:my2, mx1:mx2] = (mask_80[my1:my2, mx1:mx2] > 0).astype(np.uint8)
            total_area_px += int(crop.sum()) * 16

            # Upsample 80x80 -> 320x320 using fast nearest-neighbor repeat (4x)
            m = np.repeat(np.repeat(crop.astype(bool), 4, axis=0), 4, axis=1)
            overlay[m] = (overlay[m] * 0.5 + np.array([0, 255, 0]) * 0.5).astype(np.uint8)
            draw_boxes.append((bx1, by1, bx2, by2, f"{cls_ids[i]} {scores[i]:.2f}"))

    t3 = time.perf_counter()
    fps = 1.0 / max(t3 - t0, 1e-6)

    out_img = Image.fromarray(overlay)
    draw = ImageDraw.Draw(out_img)
    for bx1, by1, bx2, by2, label in draw_boxes:
        draw.rectangle([bx1, by1, bx2, by2], outline=(0, 255, 0), width=1)
        draw.text((bx1, max(0, by1 - 10)), label, fill=(0, 255, 0))
    draw.text((6, 4), f"v5n-seg {fps:.1f} FPS | inf {(t2-t1)*1000:.0f}ms | post {(t3-t2)*1000:.0f}ms", fill=(255, 255, 0))

    buf = io.BytesIO()
    out_img.save(buf, format="JPEG", quality=70)
    with lock_jpeg:
        latest_jpeg = buf.getvalue()

    print(f"\rFPS: {fps:4.1f} | inf: {(t2-t1)*1000:5.1f} ms | mask/post: {(t3-t2)*1000:4.1f} ms | det: {num_det:2d} | area: {total_area_px:6d} px", end="", flush=True)
