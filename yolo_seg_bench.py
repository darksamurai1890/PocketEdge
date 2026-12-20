import time
import numpy as np
import onnxruntime as ort

MODEL = "yolov5n-seg.onnx"

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

sess = ort.InferenceSession(MODEL, sess_options=opts, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]
shape = [d if isinstance(d, int) else 1 for d in inp.shape]
print(f"Loaded {MODEL} | input={inp.name} {shape}")

dummy = np.random.rand(*shape).astype(np.float32)

# Warmup
for _ in range(3):
    outs = sess.run(None, {inp.name: dummy})
print("Output shapes:", [o.shape for o in outs])

print("Running 20s YOLOv8n-seg benchmark...")
times, f1, f2 = [], 0, 0
t_start = time.perf_counter()

while time.perf_counter() - t_start < 20.0:
    t0 = time.perf_counter()
    outs = sess.run(None, {inp.name: dummy})
    dt = (time.perf_counter() - t0) * 1000
    times.append(dt)
    if time.perf_counter() - t_start < 10.0:
        f1 += 1
    else:
        f2 += 1
    if dt > 400:
        print(f"  SPIKE frame {len(times)}: {dt:.1f} ms")

s = sorted(times)
fps = len(times) / 20.0
drop = ((f1 - f2) / f1 * 100) if f1 else 0.0

print("\n=== YOLOv8n-seg ONNX RESULTS (Oppo F17) ===")
print(f"Frames:       {len(times)} | Throughput: {fps:.2f} FPS")
print(f"1st/2nd 10s:  {f1} vs {f2} frames (drop: {drop:.1f}%)")
print(f"Min / Median: {s[0]:.1f} / {s[len(s)//2]:.1f} ms")
print(f"p95 / Max:    {s[int(len(s)*0.95)]:.1f} / {s[-1]:.1f} ms")
