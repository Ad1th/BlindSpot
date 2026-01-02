import os
import torch
from collections import deque
from cnn_lstm_model import CNN_LSTM
from ultralytics import YOLO
import cv2
import requests
import subprocess  # for espeak
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ========================================
# Configuration
# ========================================
MODAL_LLM_ENDPOINT = os.getenv("MODAL_LLM_ENDPOINT")

YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolov8n-seg.pt")
CNN_LSTM_WEIGHTS = os.getenv("CNN_LSTM_WEIGHTS", "trained_models/cnn_lstm_best (1).pth")
SEQUENCE_LENGTH = int(os.getenv("SEQUENCE_LENGTH", "8"))

# Map CNN-LSTM output indices to action labels
ACTION_MAP = {
    0: "walking",
    1: "running",
    2: "standing",
    3: "jogging",
    4: "standing",
    5: "standing",
    # extend if needed
}

# ========================================
# Load Models
# ========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# YOLO for object detection
yolo_model = YOLO(YOLO_MODEL_PATH)

# CNN-LSTM for action recognition
model_cnn_lstm = CNN_LSTM(num_classes=len(ACTION_MAP)).to(device)
checkpoint = torch.load(CNN_LSTM_WEIGHTS, map_location=device)
model_dict = model_cnn_lstm.state_dict()
filtered_checkpoint = {k: v for k, v in checkpoint.items() if k in model_dict and v.shape == model_dict[k].shape}
model_dict.update(filtered_checkpoint)
model_cnn_lstm.load_state_dict(model_dict, strict=False)
model_cnn_lstm.eval()

# ========================================
# Frame Buffer for LSTM
# ========================================
frame_buffer = deque(maxlen=SEQUENCE_LENGTH)

# ========================================
# Open Webcam
# ========================================
last_narration = None

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Failed to open webcam")
    exit()

print("▶️ Starting real-time detection. Press 'q' to quit.")

# ========================================
# Helper function for speech
# ========================================
def speak(text: str):
    """Speak text using espeak on Raspberry Pi"""
    try:
        subprocess.run(["espeak", "-s", "150", text], check=True)
    except Exception as e:
        print("❌ Speech failed:", e)

# ========================================
# Main Loop
# ========================================
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to capture frame")
        break

    fusion_detections = []

    # --------------------
    # Run YOLO detection
    # --------------------
    results = yolo_model(frame)
    person_tensors = []

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = yolo_model.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

            if label == "person":
                # Crop person and preprocess for LSTM
                person_crop = frame[y1:y2, x1:x2]
                if person_crop.size == 0:
                    continue  # skip empty crops
                person_resized = cv2.resize(person_crop, (224, 224))
                person_tensor = torch.from_numpy(person_resized).permute(2, 0, 1).float() / 255.0
                person_tensors.append(person_tensor)

                # Draw person box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
            else:
                # Draw other objects
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

            fusion_detections.append(label)

    # --------------------
    # Update LSTM frame buffer
    # --------------------
    if person_tensors:
        frame_buffer.append(person_tensors[0])  # take first person per frame

    # --------------------
    # Run CNN-LSTM when buffer full
    # --------------------
    if len(frame_buffer) == SEQUENCE_LENGTH:
        seq_tensor = torch.stack(list(frame_buffer)).unsqueeze(0).to(device)  # (1, seq_len, C, H, W)
        with torch.no_grad():
            pred = model_cnn_lstm(seq_tensor)
            action_idx = pred.argmax(dim=1).item()
            action_label = ACTION_MAP.get(action_idx, "unknown")

        fusion_detections.append(f"person {action_label}")

    # --------------------
    # Send fused output to LLM
    # --------------------
    if fusion_detections:
        payload = {"objects": fusion_detections}
        try:
            response = requests.post(MODAL_LLM_ENDPOINT, json=payload, timeout=200)
            if response.status_code == 200:
                narration_dict = response.json()
                narration_text = narration_dict.get("description", "")
                print("✅ Narration:", narration_text)

                # Save narration to file
                with open("latest_narration.txt", "w", encoding="utf-8") as f:
                    f.write(narration_text)

                # Speak narration only if changed
                if narration_text and narration_text != last_narration:
                    speak(narration_text)
                    last_narration = narration_text

            else:
                print("❌ LLM error:", response.status_code, response.text)
        except requests.exceptions.RequestException as e:
            print("❌ Request failed:", e)

    # --------------------
    # Show annotated frame
    # --------------------
    cv2.imshow("YOLO + CNN-LSTM", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()