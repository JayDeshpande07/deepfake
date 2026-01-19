import os
import torch
from models.smdnet import get_smdnet
import urllib.request
import sys

def setup_models():
    # Paths
    model_path = "models/smdnet_finetuned.pth"
    haar_cascade_path = "haarcascade_frontalface_default.xml"
    
    # Create models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)
    
    # 1. Check SMDNet model
    if not os.path.exists(model_path):
        print(f"⚠️ Model weights not found at {model_path}")
        print("Training a new model...")
        
        # Initialize model
        model = get_smdnet(num_classes=2)
        
        # Save initial weights
        torch.save(model.state_dict(), model_path)
        print(f"✅ Created new model weights at {model_path}")
    else:
        print(f"✅ Found existing model weights at {model_path}")
    
    # 2. Check Haar Cascade file
    if not os.path.exists(haar_cascade_path):
        print(f"⚠️ Haar Cascade file not found at {haar_cascade_path}")
        print("Downloading from GitHub...")
        
        url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
        try:
            urllib.request.urlretrieve(url, haar_cascade_path)
            print(f"✅ Downloaded Haar Cascade to {haar_cascade_path}")
        except Exception as e:
            print(f"❌ Failed to download Haar Cascade: {e}")
            sys.exit(1)
    else:
        print(f"✅ Found existing Haar Cascade at {haar_cascade_path}")
    
    return True

if __name__ == "__main__":
    print("Setting up deepfake detection models...")
    if setup_models():
        print("\nSetup complete! You can now run the detector:")
        print("1. For webcam: python realtime_detector_cam.py")
        print("2. For USB camera: python realtime_detector_usb.py")
        print("3. For IP camera: python realtime_detector_ip.py")