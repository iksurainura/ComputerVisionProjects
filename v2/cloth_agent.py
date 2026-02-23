import cv2
import time
import serial
import torch # Needed to check GPU status
from ultralytics import YOLO

# --- HARDWARE VALIDATION ---
def check_hardware():
    print("-" * 30)
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        print(f"✅ GPU DETECTED: {device_name}")
        # RTX 2050 should show up here
        if "RTX" in device_name:
            print("🚀 TENSOR CORES: Active and ready for optimization.")
    else:
        print("❌ GPU NOT FOUND: Running on CPU (This will be SLOW!)")
        print("Tip: Check your NVIDIA drivers and CUDA installation.")
    print("-" * 30)

check_hardware()

# --- CONFIGURATION ---
MODEL_PATH = "yolo11m-seg.pt" 
SERIAL_PORT = "/dev/ttyACM0" 
CONF_THRESHOLD = 0.8
HOLD_TIME = 2.0

# Load Model strictly on GPU (device=0)
# Even if you use .engine, specifying device=0 ensures the context is correct
model = YOLO(MODEL_PATH, task="segment")

# Setup Camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

flipper_active = False
trigger_time = 0

try:
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        # Inference on GPU
        # We use device=0 here to force GPU usage
        results = model.track(frame, imgsz=1024, stream=True, conf=CONF_THRESHOLD, device=0)

        defect_detected = False
        for r in results:
            if r.boxes is not None and 1 in r.boxes.cls.int().tolist():
                defect_detected = True

        # Logic for Flipper
        current_time = time.time()
        if defect_detected and not flipper_active:
            print(f"[{time.strftime('%H:%M:%S')}] DEFECT! -> Sending to Arduino")
            # ser.write(b'H') 
            trigger_time = current_time
            flipper_active = True

        if flipper_active and (current_time - trigger_time > HOLD_TIME):
            # ser.write(b'L')
            flipper_active = False

        # Visual FPS counter to prove GPU speed
        fps = 1 / (time.time() - current_time + 0.0001)
        if int(current_time) % 5 == 0: # Print FPS every 5 seconds
            print(f"Current Performance: {fps:.2f} FPS")

except KeyboardInterrupt:
    print("Stopping...")
finally:
    cap.release()