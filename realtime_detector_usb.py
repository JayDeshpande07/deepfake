import cv2
import torch
from torchvision import transforms
from PIL import Image
import os

# Import the model architecture
from models.smdnet import get_smdnet

# --- 1. Configuration ---
MODEL_PATH = "models/smdnet_finetuned.pth"
FACE_DETECTOR_PATH = "haarcascade_frontalface_default.xml"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CAMERA_INDEX = 0  # 0 for default camera. Change to 1, 2, etc., if you have multiple cameras.

# --- 2. Load Models ---
print("Loading models...")
model = get_smdnet(num_classes=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
model.to(DEVICE)
model.eval()

face_cascade = cv2.CascadeClassifier(FACE_DETECTOR_PATH)
print("Models loaded successfully.")

# --- 3. Define Transformations ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
class_names = ['fake', 'real']

# --- 4. Start Video Capture ---
video_capture = cv2.VideoCapture(CAMERA_INDEX)
if not video_capture.isOpened():
    raise IOError(f"Cannot open camera at index {CAMERA_INDEX}. Please check the connection.")

print("\nStarting USB webcam feed... Press 'q' to quit.")

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

    for (x, y, w, h) in faces:
        face_roi = frame[y:y+h, x:x+w]
        face_pil = Image.fromarray(cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB))
        input_tensor = transform(face_pil).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            output = model(input_tensor)
            _, predicted_idx = torch.max(output, 1)
            prediction = class_names[predicted_idx.item()]
            
        label = "DEEPFAKE" if prediction == 'fake' else "REAL"
        color = (0, 0, 255) if prediction == 'fake' else (0, 255, 0)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow('USB Webcam - Deepfake Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 5. Cleanup ---
video_capture.release()
cv2.destroyAllWindows()
print("Video capture stopped.")