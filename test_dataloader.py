import os
import torch
from PIL import Image
import numpy as np
from utils.dataset import get_dataloaders

def create_test_images():
    # Create some test images (3x224x224 random noise)
    os.makedirs("data/real", exist_ok=True)
    os.makedirs("data/fake", exist_ok=True)
    
    # Create 5 real and 5 fake test images
    for i in range(5):
        # Create random RGB image for real
        img_real = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        Image.fromarray(img_real).save(f"data/real/test_real_{i}.jpg")
        
        # Create random RGB image for fake
        img_fake = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        Image.fromarray(img_fake).save(f"data/fake/test_fake_{i}.jpg")

def test_dataloaders():
    print("Creating test images...")
    create_test_images()
    
    print("\nTesting dataloaders...")
    train_loader, val_loader = get_dataloaders("data", batch_size=2)
    
    print(f"\nDataset size: {len(train_loader.dataset) + len(val_loader.dataset)} images")
    print(f"Training set: {len(train_loader.dataset)} images")
    print(f"Validation set: {len(val_loader.dataset)} images")
    
    # Test loading one batch
    print("\nTesting batch loading...")
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Labels in batch: {labels.tolist()}")
    
    return True

if __name__ == "__main__":
    success = test_dataloaders()
    if success:
        print("\n✅ Dataloaders working correctly!")
    else:
        print("\n❌ Dataloader test failed!")