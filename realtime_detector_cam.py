import cv2
import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import os
from models.smdnet import get_smdnet

MODEL_PATH = "models/smdnet_finetuned.pth"
FACE_DETECTOR_PATH = "haarcascade_frontalface_default.xml"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Loading deepfake detection model from: {MODEL_PATH}")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"FATAL: The model weights file was not found at {MODEL_PATH}")

model = get_smdnet(num_classes=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()
print("Model loaded successfully.")

print(f"Loading face detector from: {FACE_DETECTOR_PATH}")
if not os.path.exists(FACE_DETECTOR_PATH):
    raise FileNotFoundError(f"FATAL: The Haar Cascade file was not found at {FACE_DETECTOR_PATH}\nPlease download it and place it in the project folder.")

face_cascade = cv2.CascadeClassifier(FACE_DETECTOR_PATH)
print("Face detector loaded successfully.")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class_names = ['fake', 'real']

video_capture = cv2.VideoCapture(0)
if not video_capture.isOpened():
    raise IOError("Cannot open webcam. Please check if it is being used by another application.")

print("\nStarting video capture... Press 'q' to quit.")

while True:
    ret, frame = video_capture.read()
    if not ret:
        print("Failed to grab frame. Exiting.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(100, 100) 
    )

    for (x, y, w, h) in faces:       
        face_roi = frame[y:y+h, x:x+w]
        face_pil = Image.fromarray(cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB))
        input_tensor = transform(face_pil).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            output = model(input_tensor)
            _, predicted_idx = torch.max(output, 1)
            prediction = class_names[predicted_idx.item()]
            
        if prediction == 'fake':
            label = "DEEPFAKE"
            color = (0, 0, 255)  
        else:
            label = "REAL"
            color = (0, 255, 0)  

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow('Smile, Bitch !!', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
print("Video capture stopped.")
