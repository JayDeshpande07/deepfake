# Deepfake Detection Project

This project implements multiple deep learning models for deepfake detection, including Xception, AdapGRNet, and others.

## Setup

1. Create and activate a virtual environment:
```powershell
# Create virtual environment
python -m venv venv

# Activate it (Windows PowerShell)
.\venv\Scripts\Activate.ps1
```

2. Install required packages:
```powershell
pip install torch torchvision timm Pillow tqdm
```

## Project Structure

```
deepfake/
├── data/
│   ├── real/    # Place real images here
│   └── fake/    # Place deepfake images here
├── models/      # Model implementations
│   ├── adapgrnet.py
│   ├── xception.py
│   └── ...
└── utils/       # Helper functions
    ├── dataset.py
    └── train.py
```

## Preparing Your Dataset

1. Create the data directories if they don't exist:
```powershell
mkdir -p data/real data/fake
```

2. Place your images in the correct folders:
- `data/real/` - Put real/authentic images here
- `data/fake/` - Put deepfake/generated images here

Supported image formats: `.jpg`, `.jpeg`, `.png`

## Running Models

### Quick Test
To verify your setup works:
```powershell
python test_dataloader.py
```

### Training Models

1. Train Xception model:
```powershell
python models/xception.py
```

2. Train AdapGRNet model:
```powershell
python models/adapgrnet.py
```

Each model script will:
- Load and split your dataset into train/validation sets
- Train the model using the specified parameters
- Save the best model weights to `models/[modelname].pth`

### Training Parameters

You can modify these parameters in each model's script:
- `batch_size` (default: 32)
- `epochs` (default: 5-10)
- `learning_rate` (default: 0.001)
- `data_dir` (default: "data")

## Model Details

### Xception
- Input size: 299x299 RGB images
- Pretrained: Yes (ImageNet)
- Output: Binary classification (real/fake)

### AdapGRNet
- Input size: 224x224 RGB images
- Features: Adaptive attention mechanism
- Output: Binary classification (real/fake)

## Inference/Testing

Coming soon: Scripts for running inference on new images using trained models.

## Troubleshooting

1. If you see CUDA out of memory errors:
   - Reduce `batch_size` in the model script
   - Use a smaller image size in `utils/dataset.py`

2. If training is slow on CPU:
   - Ensure you have CUDA-capable GPU
   - Install CUDA toolkit and cuDNN
   - Verify torch sees your GPU: `python -c "import torch; print(torch.cuda.is_available())"`