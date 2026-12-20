# PocketEdge — Quick Command Cheat Sheet

Copy-paste commands only. For architecture, benchmarks, and explanations, see [README.md](README.md).

---

## 1. Android Phone (Termux) — First-Time Setup

```bash
# Update Termux and install base tools
pkg update && pkg upgrade -y
pkg install python git openssh wget -y

# Install Python runtime dependencies (no OpenCV needed)
pip install numpy pillow onnxruntime

# Clone PocketEdge
git clone [https://github.com/darksamurai1890/PocketEdge.git](https://github.com/darksamurai1890/PocketEdge.git)
cd PocketEdge
```

### Enable SSH on Termux (to receive `.onnx` models from PC)
```bash
passwd
sshd
whoami
ifconfig
```
> Note your Termux **username** (from `whoami`) and **Wi-Fi IP** (from `ifconfig`, e.g. `192.168.1.26`).

---

## 2. Ubuntu / Linux PC — Export Models

```bash
# Create & activate isolated Python environment
python3 -m venv ~/yolo_env
source ~/yolo_env/bin/activate

# Clone YOLOv5 (v7.0) and install export dependencies
git clone --depth 1 [https://github.com/ultralytics/yolov5.git](https://github.com/ultralytics/yolov5.git) ~/yolov5
cd ~/yolov5
pip install pandas matplotlib seaborn thop

# Download yolov5n-seg.pt weights (IPv4 + retry)
curl -4 -L --retry 3 -o yolov5n-seg.pt [https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n-seg.pt](https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n-seg.pt)

# Export to 320x320 ONNX (opset 12)
python export.py --weights yolov5n-seg.pt --include onnx --imgsz 320 --opset 12
```

### Copy Model from PC to Phone (over Wi-Fi)
Replace `<PHONE_IP>` with your phone's IP:
```bash
scp -P 8022 ~/yolov5/yolov5n-seg.onnx <PHONE_IP>:~/PocketEdge/
```

### Optional: Export YOLOv8n / YOLO11n / YOLO26n-seg
```bash
source ~/yolo_env/bin/activate
pip install ultralytics
yolo export model=yolov8n-seg.pt format=onnx imgsz=320
# Copy to phone:
scp -P 8022 yolov8n-seg.onnx <PHONE_IP>:~/PocketEdge/
```

### Exit Python venv (Ubuntu only)
```bash
deactivate
```

---

## 3. Run on Android Phone (Termux)

### Run 20-second CPU Benchmark
```bash
cd ~/PocketEdge
termux-wake-lock
python yolo_seg_bench.py
```

### Run Live Camera Segmentation
1. Open **IP Webcam** app on the phone → tap **Start server** (port `8080`).
2. Run in Termux:
```bash
cd ~/PocketEdge
termux-wake-lock
python yolov5_seg_cam.py
```
3. Open in browser:
```text
[http://127.0.0.1:8090](http://127.0.0.1:8090)
```

### Release Wake Lock (when finished)
```bash
termux-wake-unlock
```

---

## 4. Quick Fix Commands

```bash
# Rename duplicate downloaded weights
mv -f yolov5n-seg.pt.1 yolov5n-seg.pt

# Chain export + scp so scp only runs if export succeeds
python export.py --weights yolov5n-seg.pt --include onnx --imgsz 320 --opset 12 && scp -P 8022 yolov5n-seg.onnx <PHONE_IP>:~/PocketEdge/

# Update PocketEdge repo on phone after pulling new changes
cd ~/PocketEdge && git pull
```
