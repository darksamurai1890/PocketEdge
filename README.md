# PocketEdge

> **Turn your smartphone into an edge AI computer.**


**Core Goal:** Turn an old Android phone (**Oppo F17**, Snapdragon 662) into the **compute brain** and an **ESP32** into the **GPIO / actuator controller**—replacing a Raspberry Pi for edge AI and robotics/drone projects without buying extra SBC hardware.

## Architecture (How It Replaces a Raspberry Pi)
| Raspberry Pi Role | Our Setup | Details |
| :--- | :--- | :--- |
| **CPU / Linux OS** | Oppo F17 + **Termux** | Python 3.13, ONNX Runtime (`CPUExecutionProvider`), NumPy, Pillow, guarded by `termux-wake-lock` |
| **Camera Input** | **IP Webcam** loopback | `http://127.0.0.1:8080/shot.jpg` (background reader thread) |
| **Live Display / Debug** | Local MJPEG stream | In-memory server on `http://127.0.0.1:8090` |
| **GPIO / PWM / Actuators** | **ESP32** slave node | WebSocket link (`ws://192.168.1.29:81`) receiving lightweight JSON commands |

> **Why this works:** A Raspberry Pi gives you Linux compute + GPIO pins on one board. Splitting those two jobs lets the phone handle heavy vision/AI inference (using its built-in screen, battery, Wi-Fi, and camera) while the ESP32 handles real-time pin I/O, motors, relays, and sensors.

---

## First Workload: Real-Time Instance Segmentation (`320×320`, FP32, 4 CPU Threads)
Full pixel-level instance segmentation benchmarked on the Oppo F17 CPU (`yolo_seg_bench.py`, 20-second runs):

| Model | Output Shapes | Frames | Throughput | Min / Median | p95 / Max |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`yolov5n-seg.onnx`** | `(1, 6300, 117)`, `(1, 32, 80, 80)` | **170** | **8.50 FPS** | **97.8 / 109.8 ms** | **164.5 / 193.4 ms** |
| `yolov8n-seg.onnx` | `(1, 116, 2100)`, `(1, 32, 80, 80)` | 143 | 7.15 FPS | 127.8 / 131.5 ms | 171.6 / 323.5 ms |
| `yolo11n-seg.onnx` | `(1, 116, 2100)`, `(1, 32, 80, 80)` | 134 | 6.70 FPS | 128.6 / 145.5 ms | 200.3 / 305.6 ms |
| `yolo26n-seg.onnx` | `(1, 116, 2100)`, `(1, 32, 80, 80)` | 48* | 2.40 FPS* | 129.7 / 172.3 ms | 372.9 / 11,489.8 ms* |

*\*`yolo26n-seg.onnx` hit an 11.5s OS stall on frame 37.*

---

## Successes
1. **Working Pi-less compute node:** Ran full Python + ONNX Runtime segmentation pipelines directly on the phone over Termux.
2. **Beat the ~7.15 FPS ceiling with `yolov5n-seg.onnx`:** Reached **8.50 FPS (109.8 ms median)** and broke under 100 ms (`97.8 ms` min) with zero stalls.
3. **Bypassed `termux-api` camera issues:** Used IP Webcam HTTP loopback (`127.0.0.1:8080`) in a background thread.
4. **Zero-OpenCV live pipeline (`yolov5_seg_cam.py`):** Replaced `cv2` with Pillow (`PIL`) + pure NumPy NMS and `np.repeat` upsampling.
5. **Fast mask area math:** Assembled and counted mask pixels at `80×80` inside each box crop (`×16` scale for `320×320`).
6. **Live MJPEG preview:** Streamed annotated frames from memory on `http://127.0.0.1:8090`.

---

## Failures Hit & Fixes
| Issue | Cause | Fix |
| :--- | :--- | :--- |
| `termux-api` camera failure | Android/Termux camera reliability limits | Switched to IP Webcam loopback on `127.0.0.1:8080` |
| `yolo26n-seg` 11.5s spike | ColorOS preemption / background apps | Close Chrome/background apps, cool phone, use `termux-wake-lock` |
| `wget` hung on `yolov5n-seg.pt` | GitHub CDN IP timeout | Retry / use `curl -4 -L --retry 3` |
| `yolov5n-seg.pt.1` created | Earlier partial file existed | `mv -f yolov5n-seg.pt.1 yolov5n-seg.pt` |
| Missing `pandas` / `matplotlib` | Not installed in Ubuntu `yolo_env` | `pip install pandas matplotlib seaborn thop` |
| `NO_SUCHFILE: yolov5n-seg.onnx` | `scp` ran after failed export | Chain with `&&` so `scp` runs only on export success |
| `No command deactivate found` | Ran `deactivate` in Termux instead of Ubuntu | Only run `deactivate` inside the Ubuntu venv |
| `No module named 'cv2'` | OpenCV missing in Termux Python 3.13 | Rewrote `yolov5_seg_cam.py` using Pillow + pure NumPy |
| `yolov5n-seg` shape mismatch | Outputs `(1, 6300, 117)` with objectness at index `4` | Removed transpose; used `obj_conf * max_class_conf` |
| Newer YOLOs slower on CPU | `C3k2`/`C2PSA` overhead hurts ARM CPU cache | Used simpler `C3`-based `yolov5n-seg` |

---

## Limitations
- **Snapdragon 662 CPU ceiling:** FP32 CPU-only inference bottoms out around ~98 ms (`yolov5n-seg`) to ~128 ms (`yolov8n/11n/26n-seg`).
- **No direct GPU acceleration in Termux:** Adreno 610 GPU sits idle under standard ONNX Runtime CPU provider.
- **Thermal / OS throttling:** ColorOS background management, sunlight, or charging during inference trigger spikes.
- **Network hop latency:** Phone-to-ESP32 over Wi-Fi adds slight latency compared to wired Raspberry Pi GPIO pins (USB OTG serial is an option for lower latency).
- **Anchor post-processing load:** `yolov5n-seg` outputs **6,300** candidate rows vs. **2,100** in `yolov8n-seg`.

---

## Next Steps & How to Solve Them
1. **Finish the ESP32 bridge:** Wire live detection/area JSON from `yolov5_seg_cam.py` over WebSocket (`ws://192.168.1.29:81`) to the ESP32 actuator firmware.
2. **Test `yolov8n-seg-256.onnx`** (`256×256`, 36% fewer pixels than `320×320`) and **INT8 quantization**.
3. **Physical cooling:** Remove phone case, use prop wash airflow, shade from sun, attach a stick-on aluminum heatsink, and avoid charging while running.
4. **Custom single-class model:** Strip 80 COCO classes down to 1 target class and shrink channels/prototypes.
5. **Hardware escape hatch:** Move `.onnx` (`opset=12`) to a **4GB Jetson Nano** with TensorRT FP16 (`trtexec --fp16`) in `MAXN` mode + CSI camera if 15–25 FPS is required.
