import cv2
import time
import serial
import torch
from ultralytics import YOLO

# --- 1. YOUR SPECIFIC COORDINATES ---
ROI_X, ROI_Y = 73, 15
ROI_W, ROI_H = 1190, 705

# --- 2. HARDWARE INITIALIZATION ---
def setup_hardware():
    print("\n" + "="*40)
    # Check if GPU is actually working
    if torch.cuda.is_available():
        print(f"✅ GPU ACTIVE: {torch.cuda.get_device_name(0)}")
    else:
        print("❌ ERROR: GPU NOT FOUND! Check your CUDA installation.")
        return None, None

    # Connect to Arduino (Adjust 'COM3' for Windows or '/dev/ttyACM0' for Ubuntu)
    try:
        ser = serial.Serial('COM3', 9600, timeout=0.1) 
        time.sleep(2) # Wait for connection
        print("✅ ARDUINO: Connected")
    except:
        print("⚠️ WARNING: Arduino not found. Running in simulation mode.")
        ser = None
    return ser

arduino_ser = setup_hardware()

# Load the TensorRT model on the GPU (device 0)
# Ensure you have exported your model to .engine format for the RTX 2050
model = YOLO("best.engine", task="segment") 

# --- 3. VIDEO PROCESSING ---
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

flipper_active = False
flipper_timer = 0

print("🚀 SCANNER ACTIVE. Press 'q' to stop.")

try:
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        # STEP A: CROP TO YOUR SPECIFIC BELT AREA
        # This is where we use your 73, 15, 1190, 705
        roi_frame = frame[ROI_Y : ROI_Y + ROI_H, ROI_X : ROI_X + ROI_W]

        # STEP B: EXECUTE MODEL ON THE CROP
        # device=0 ensures it uses your RTX 2050
        results = model.track(roi_frame, imgsz=1024, conf=0.8, device=0, persist=True, stream=True)

        defect_detected = False
        for r in results:
            if r.boxes is not None:
                # Assuming Class 1 is your 'defect'
                if 1 in r.boxes.cls.int().tolist():
                    defect_detected = True

        # STEP C: ARDUINO 2-SECOND FLIPPER LOGIC
        current_time = time.time()

        if defect_detected and not flipper_active:
            print(f"[{time.strftime('%H:%M:%S')}] !!! DEFECT FOUND !!!")
            if arduino_ser: arduino_ser.write(b'H') # Send 'H' to kick
            flipper_timer = current_time
            flipper_active = True

        # Reset flipper after 2 seconds
        if flipper_active and (current_time - flipper_timer > 2.0):
            print("--- BELT CLEAR: Resetting Flipper ---")
            if arduino_ser: arduino_ser.write(b'L') # Send 'L' to retract
            flipper_active = False

        # STEP D: MONITORING WINDOW
        # Draw a blue box on the screen so you know it's working
        cv2.rectangle(frame, (ROI_X, ROI_Y), (ROI_X+ROI_W, ROI_Y+ROI_H), (255, 0, 0), 2)
        cv2.imshow("RTX 2050 - Conveyor Monitor", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    if arduino_ser: arduino_ser.write(b'L') # Safety reset
    cap.release()
    cv2.destroyAllWindows()
    if arduino_ser: arduino_ser.close()