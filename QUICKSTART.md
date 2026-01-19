# Quick Start Guide

## 1. Setup (One-time only)
```powershell
# Open PowerShell and go to the project folder
cd "c:\Users\Dell\Desktop\deepfake"

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install required packages
pip install torch torchvision timm Pillow tqdm
```

## 2. Running the Program

### Option 1: Using USB Camera
```powershell
# Activate environment (if not already activated)
.\venv\Scripts\Activate.ps1

# Run USB camera detector
python realtime_detector_usb.py
```

### Option 2: Using IP Camera
```powershell
# Activate environment (if not already activated)
.\venv\Scripts\Activate.ps1

# Run IP camera detector
python realtime_detector_ip.py
```

### Option 3: Using Webcam
```powershell
# Activate environment (if not already activated)
.\venv\Scripts\Activate.ps1

# Run webcam detector
python realtime_detector_cam.py
```

## Controls
- Press 'q' to quit the program
- Press 'esc' to exit

## Troubleshooting
- If you see "No module found" errors, make sure you activated the virtual environment
- If camera doesn't open, check if it's connected properly
- For IP camera, make sure the IP address is correct in the code