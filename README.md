# PocketEdge

> **Turn your smartphone into an edge AI computer.**

**Core Goal:** Turn an Android smartphone (**Oppo F17**, Snapdragon 662) into the **compute brain** and an **ESP32** into the **GPIO / actuator controller**—replacing a Raspberry Pi for edge AI, robotics, and drone projects without buying extra SBC hardware.

---

## Architecture (How It Replaces a Raspberry Pi)

| Raspberry Pi Role | PocketEdge Setup | Details |
| :--- | :--- | :--- |
| **CPU / Linux OS** | Android phone + **Termux** | Python 3.13, ONNX Runtime (`CPUExecutionProvider`), NumPy, Pillow, guarded by `termux-wake-lock` |
| **Camera Input** | **IP Webcam** loopback | `http://127.0.0.1:8080/shot.jpg` (background reader thread) |
| **Live Display / Debug** | Local MJPEG stream | In-memory server on `http://127.0.0.1:8090` |
| **GPIO / PWM / Actuators** | **ESP32** slave node | WebSocket link (`ws://192.168.1.29:81`) receiving lightweight JSON commands |

> **Why this works:** A Raspberry Pi gives you Linux compute and GPIO pins on one board. Splitting those two jobs lets the phone handle heavy vision/AI inference (using its built-in screen, battery, Wi-Fi, and camera) while the ESP32 handles real-time pin I/O, motors, relays, and sensors.

## System Architecture & Flow Map

### 1. Runtime Pipeline (Phone = Compute Brain, ESP32 = GPIO)

```mermaid
flowchart TB
    subgraph PHONE["Android Phone (Oppo F17 · Snapdragon 662)"]
        CAM["Phone Camera"] --> IPW["IP Webcam App<br/>[http://127.0.0.1:8080/shot.jpg](http://127.0.0.1:8080/shot.jpg)"]

        subgraph TERMUX["Termux (termux-wake-lock)"]
            READ["Background Reader Thread<br/>(HTTP Loopback → Pillow RGB)"]
            PRE["Preprocess<br/>Resize 320×320 · Normalize [0..1]"]
            ORT["ONNX Runtime (CPU · 4 Threads · FP32)<br/>yolov5n-seg.onnx"]
            DET["Detections<br/>(1, 6300, 117)<br/>obj_conf × class_conf"]
            PROTO["ProtoNet Masks<br/>(1, 32, 80, 80)"]
            POST["NumPy Post-Processing<br/>Pure NumPy NMS + 80×80 Crop & Count (×16)"]
            DRAW["Mask Overlay (np.repeat 4×) + Pillow Draw"]
            MJPEG["In-Memory MJPEG Server<br/>[http://127.0.0.1:8090](http://127.0.0.1:8090)"]
            WS["WebSocket Sender (WIP)<br/>JSON: det, area_px, fps"]
        end

        IPW --> READ --> PRE --> ORT
        ORT --> DET --> POST
        ORT --> PROTO --> POST
        POST --> DRAW --> MJPEG
        POST --> WS
    end

    MJPEG -->|"Local / Wi-Fi"| VIEW["Browser Live Preview<br/>(Masks + FPS / Latency)"]
    WS -.->|"ws://192.168.1.29:81<br/>(Planned / WIP)"| ESP["ESP32 Actuator Slave<br/>GPIO · PWM · Motors · Relays"]
```

### 2. One-Time Model Setup Flow (Laptop → Phone)

```mermaid
flowchart LR
    PC["Ubuntu Laptop<br/>(~/yolo_env)"] --> DL["Download yolov5n-seg.pt<br/>(~4.1 MB)"]
    DL --> EXP["export.py<br/>--imgsz 320 --opset 12"]
    EXP --> ONNX["yolov5n-seg.onnx"]
    ONNX -->|"scp -P 8022 over Wi-Fi"| PH["Phone (Termux)<br/>~/PocketEdge/"]
```

---

## Tested Hardware & Benchmarks (`320×320`, FP32, 4 CPU Threads)

20-second runs using `yolo_seg_bench.py` on the reference **Oppo F17 (Snapdragon 662)** CPU:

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
2. **Beat the ~7.15 FPS ceiling with `yolov5n-seg.onnx`:** Reached **8.50 FPS (109.8 ms median)** and broke under 100 ms (`97.8 ms` min) with zero stalls across 170 frames.
3. **Bypassed `termux-api` camera issues:** Used IP Webcam HTTP loopback (`http://127.0.0.1:8080/shot.jpg`) in a background reader thread.
4. **Zero-OpenCV live pipeline (`yolov5_seg_cam.py`):** Replaced `cv2` with Pillow (`PIL`) + pure NumPy NMS and `np.repeat` nearest-neighbor upsampling so it runs natively inside Termux.
5. **Fast mask area calculation:** Assembled and counted mask pixels at `80×80` inside each bounding-box crop (`×16` scale for `320×320`).
6. **Live MJPEG preview:** Streamed annotated frames straight from memory on `http://127.0.0.1:8090`.

---

## Failures Hit & Fixes

| Issue | Cause | Fix |
| :--- | :--- | :--- |
| `termux-api` camera failure | Android/Termux camera reliability limits | Switched to IP Webcam loopback on `127.0.0.1:8080` |
| `yolo26n-seg` 11.5s spike (frame 37) | ColorOS preemption / background apps | Close Chrome/background apps, cool phone, use `termux-wake-lock` |
| `wget` hung on `yolov5n-seg.pt` | GitHub release CDN IP timeout | Retry on fallback IP or use `curl -4 -L --retry 3` |
| `yolov5n-seg.pt.1` saved instead of `.pt` | Earlier partial file existed in `~/yolov5` | `mv -f yolov5n-seg.pt.1 yolov5n-seg.pt` |
| `ModuleNotFoundError: pandas` / `matplotlib` | Missing packages in Ubuntu `yolo_env` | `pip install pandas matplotlib seaborn thop` |
| `NO_SUCHFILE: yolov5n-seg.onnx` | `scp` ran after a failed export | Chain with `&&` so `scp` runs only on export success |
| `No command deactivate found` | Ran `deactivate` inside Termux instead of Ubuntu | Only run `deactivate` inside the Ubuntu venv |
| `ModuleNotFoundError: No module named 'cv2'` | OpenCV missing in Termux Python 3.13 | Rewrote `yolov5_seg_cam.py` with Pillow + pure NumPy NMS |
| `yolov5n-seg` output mismatch | Outputs `(1, 6300, 117)` (anchor-based + objectness at index `4`) | Removed transpose; computed `obj_conf * max_class_conf` |
| Newer YOLOs slower on CPU | `C3k2`/`C2PSA` overhead hurts ARM CPU cache | Used simpler `C3`-based `yolov5n-seg` |

---

## Limitations

- **Snapdragon 662 CPU ceiling:** FP32 CPU-only inference bottoms out around ~98 ms (`yolov5n-seg`) to ~128 ms (`yolov8n/11n/26n-seg`).
- **No direct GPU acceleration in Termux:** Adreno 610 GPU sits idle under the standard ONNX Runtime CPU provider.
- **Thermal / OS throttling:** ColorOS background management, direct sunlight, or charging during inference trigger spikes.
- **Network hop latency:** Phone-to-ESP32 over Wi-Fi adds slight latency compared to wired Raspberry Pi GPIO pins (USB OTG serial is an option for lower latency).
- **Anchor post-processing load:** `yolov5n-seg` outputs **6,300** candidate rows vs. **2,100** in `yolov8n-seg`.
- **Accuracy vs. speed trade-off:** `yolov5n-seg` has lower default COCO mask mAP than `yolov8n-seg` (though the gap narrows on a single custom class).

---

## Next Steps & How to Solve Them

1. **Finish the ESP32 bridge:** Wire live detection count and pixel-area JSON from `yolov5_seg_cam.py` over WebSocket (`ws://192.168.1.29:81`) to the ESP32 actuator firmware.
2. **Input size reduction & quantization:** Benchmark `yolov8n-seg-256.onnx` (`256×256`, 36% fewer pixels than `320×320`) and **INT8 quantization** to cut CPU memory traffic.
3. **Physical cooling:** Remove phone case, use airflow/prop wash, shade from direct sun, attach a stick-on aluminum heatsink, and avoid charging while running.
4. **Custom single-class model:** Strip 80 COCO classes down to 1 target class and shrink channels/prototypes before fine-tuning.
5. **Hardware escape hatch:** Move the exported `.onnx` (`opset=12`) to a **4GB Jetson Nano** with TensorRT FP16 (`trtexec --fp16`) in `MAXN` mode + CSI camera if higher FPS is needed.

---

## Step-by-Step Installation

This guide sets up **PocketEdge** across two devices:
- **PC/Laptop (Ubuntu/Linux):** Used once to download the model weights and export them to `.onnx`.
- **Android Phone (Termux):** Runs the live camera inference loop and serves the preview stream.

### 1. Install Required Apps on Android
- **Termux** (from F-Droid, not the outdated Play Store build) — gives you a local Linux shell and Python environment on the phone.
- **IP Webcam** — streams your phone camera over a local HTTP loopback URL (`http://127.0.0.1:8080/shot.jpg`) so Python can grab frames without relying on `termux-api`.

### 2. Set Up Termux & Dependencies (On the Phone)
Open Termux and run:

```bash
pkg update && pkg upgrade -y
pkg install python git openssh wget -y
pip install numpy pillow onnxruntime
```
- `pkg update && pkg upgrade -y`: Updates the package index and installed base packages.
- `pkg install python git openssh wget -y`: Installs Python 3, Git (for cloning), OpenSSH (`scp`/`sshd` for copying models from your PC), and `wget`.
- `pip install numpy pillow onnxruntime`: Installs the core runtime stack—NumPy for matrix/NMS math, Pillow (`PIL`) to decode/resize images without OpenCV, and ONNX Runtime to run inference on the phone CPU.

*(Optional)* Start SSH on Termux so your laptop can copy files over Wi-Fi on port `8022`:
```bash
passwd
sshd
whoami
ifconfig
```
- `passwd`: Sets a login password for `scp`.
- `sshd`: Starts the SSH server on Termux's default port `8022`.
- `whoami` & `ifconfig`: Shows your Termux username and the phone's local IP address (e.g., `192.168.1.26`).

> **Want just the copy-paste commands?** See [COMMANDS.md](COMMANDS.md).

### 3. Clone This Repository (On the Phone)
```bash
git clone [https://github.com/darksamurai1890/PocketEdge.git](https://github.com/darksamurai1890/PocketEdge.git)
cd PocketEdge
```
- `git clone ...`: Downloads all benchmark and live camera scripts to the phone.
- `cd PocketEdge`: Moves into the project folder where scripts expect the `.onnx` model files.

### 4. Export `yolov5n-seg.onnx` (On Ubuntu Laptop)
Because `.onnx` and `.pt` weights are excluded by `.gitignore`, export them once on your laptop:

```bash
python3 -m venv ~/yolo_env
source ~/yolo_env/bin/activate
git clone --depth 1 [https://github.com/ultralytics/yolov5.git](https://github.com/ultralytics/yolov5.git) ~/yolov5
cd ~/yolov5
pip install pandas matplotlib seaborn thop
curl -4 -L --retry 3 -o yolov5n-seg.pt [https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n-seg.pt](https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n-seg.pt)
python export.py --weights yolov5n-seg.pt --include onnx --imgsz 320 --opset 12
```
- `python3 -m venv ~/yolo_env` & `source ...`: Creates and activates an isolated Python environment so dependencies don't clutter your system Python.
- `git clone --depth 1 ...`: Downloads the classic `ultralytics/yolov5` repo (shallow clone for speed).
- `pip install pandas matplotlib seaborn thop`: Installs the helper packages required by YOLOv5's `export.py`.
- `curl -4 -L --retry 3 ...`: Downloads the pre-trained `yolov5n-seg.pt` weights (~4.1 MB) over IPv4, following redirects and retrying if a CDN IP stalls.
- `python export.py ... --imgsz 320 --opset 12`: Converts the PyTorch model into a `320×320` ONNX graph (`opset 12`) compatible with Termux's ONNX Runtime and embedded platforms like Jetson Nano.

*(Optional — YOLOv8/11/26 export)*:
```bash
pip install ultralytics
yolo export model=yolov8n-seg.pt format=onnx imgsz=320
```

### 5. Copy the Model to the Phone (From Ubuntu Laptop)
Replace `<PHONE_IP>` with your phone's local Wi-Fi IP:

```bash
scp -P 8022 ~/yolov5/yolov5n-seg.onnx <PHONE_IP>:~/PocketEdge/
```
- `scp -P 8022`: Securely copies the exported `.onnx` file over Termux's SSH port (`8022`) into the `PocketEdge` directory on your phone.

### 6. Run the Benchmark (On the Phone)
```bash
cd ~/PocketEdge
termux-wake-lock
python yolo_seg_bench.py
```
- `termux-wake-lock`: Prevents Android from sleeping or throttling the Termux process during long runs.
- `python yolo_seg_bench.py`: Runs a 20-second CPU inference benchmark and prints FPS, min/median latency, p95, and max spike.

### 7. Run the Live Camera Pipeline (On the Phone)
1. Open the **IP Webcam** app on your phone and tap **Start server** (default port `8080`).
2. In **Termux**, run:
   ```bash
   cd ~/PocketEdge
   termux-wake-lock
   python yolov5_seg_cam.py
   ```
   - Loads `yolov5n-seg.onnx`, pulls live frames from `http://127.0.0.1:8080/shot.jpg` in a background thread, runs pixel-level segmentation + NumPy NMS, calculates `80×80` mask area (`×16`), and serves an MJPEG stream on port `8090`.
3. Open a browser on the phone (or same Wi-Fi network) and visit:
   ```text
   [http://127.0.0.1:8090](http://127.0.0.1:8090)
   ```
   - Displays the live `320×320` annotated video feed with green segmentation masks and real-time `FPS`, `inf`, and `post` timings.
---

## Why I Approached This Project

Dedicated edge-AI boards like a **Raspberry Pi** or **Jetson Nano** are great, but they aren't always practical or affordable for quick prototypes, student builds, and lightweight drone/robotics experiments. When you look at what a Raspberry Pi actually gives you for a vision project, it comes down to two things: **a Linux computer with a camera** and **GPIO pins to control hardware**.

I realized I already had both sitting on my desk:
- **An old Android smartphone (Oppo F17)** — which already packs a multi-core ARM CPU, RAM, storage, a decent camera, Wi-Fi, a built-in battery, and a screen into one compact package.
- **An ESP32** — which is inexpensive, reliable, and built for real-time GPIO, PWM, motor drivers, and sensor I/O.

Instead of buying another single-board computer, the goal was to **split the job**: let the phone run the heavy computer vision and instance segmentation models inside Termux, and let the ESP32 act as the physical hardware controller over a local WebSocket connection (`ws://192.168.1.29:81`).

Beyond saving cost, I wanted to test the **real limits** of a budget phone CPU—not just simple bounding-box detection, but full **pixel-level instance segmentation**—and document every bottleneck, Termux/ONNX failure, workaround, and optimization path openly so anyone can replicate or build on the same setup with whatever phone they already own.
## Repository Structure

| File | Purpose |
| :--- | :--- |
| `yolo_seg_bench.py` | 20-second headless CPU benchmark (FPS, min/median/p95/max latency) |
| `yolo_seg_cam.py` | Live camera segmentation script for `yolov8n/11n/26n-seg.onnx` (`[1, 116, 2100]`) |
| `yolov5_seg_cam.py` | Zero-OpenCV live pipeline for `yolov5n-seg.onnx` (`[1, 6300, 117]`, Pillow + NumPy NMS) |
| `.gitignore` | Excludes heavy `.onnx`, `.pt`, and `.engine` weights from Git |

---

## Key Configuration Variables

Inside `yolov5_seg_cam.py`, adjust these constants at the top of the file for your setup:

| Variable | Default | What It Controls |
| :--- | :--- | :--- |
| `MODEL` | `"yolov5n-seg.onnx"` | Path to your exported ONNX model |
| `CAM_URL` | `"http://127.0.0.1:8080/shot.jpg"` | IP Webcam frame endpoint |
| `STREAM_PORT` | `8090` | Local port for the annotated MJPEG preview |
| `IMG_SIZE` | `320` | Input resolution (`320` or `256` if exported at 256) |
| `CONF_THRESH` | `0.35` | Minimum confidence score to keep a detection |
| `IOU_THRESH` | `0.45` | Overlap threshold for NumPy NMS |

---

## ESP32 WebSocket Interface *(Planned / WIP)*

The phone handles vision inference and will send compact JSON telemetry over WebSocket (`ws://<ESP32_IP>:81`):

```json
{
  "det": 2,
  "area_px": 14880,
  "fps": 8.1
}
```
The ESP32 parses those values to drive relays, servos, motors, or status LEDs in real time.

---

## Test It on Your Phone

Since PocketEdge is hardware-agnostic, feel free to run `yolo_seg_bench.py` on your own Android device and open an issue or pull request with:
- Phone model & SoC (e.g., Snapdragon, Dimensity, Exynos)
- Termux Python & ONNX Runtime versions
- Model name, input size, FPS, and min/median/p95/max latency

---

## License

Released under the [MIT License](LICENSE).
