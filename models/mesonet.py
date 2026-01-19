import torch
import torch.nn as nn
import os

# ==========================
# 1. MODEL DEFINITION
# This class is the only part that will be seen by other scripts when imported.
# ==========================
class MesoNet(nn.Module):
    def __init__(self, num_classes=2):
        super(MesoNet, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1),  # Conv1
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(8, 16, kernel_size=5, stride=1, padding=2),  # Conv2
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=2),  # Conv3
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 32, kernel_size=5, stride=1, padding=2),  # Conv4
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(4, 4)
        )

        # We can calculate the flattened dimension size more robustly
        # The dummy input size must match the expected input of the model
        dummy_input = torch.zeros(1, 3, 128, 128)
        dummy_out = self.features(dummy_input)
        flatten_dim = dummy_out.view(1, -1).size(1)

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(flatten_dim, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1) # Flatten the feature map
        x = self.classifier(x)
        return x

# ===================================================================
# 2. TRAINING SCRIPT
# This block will ONLY run when you execute this file directly
# e.g., `python models/mesonet.py`
# ===================================================================
if __name__ == '__main__':
    # It's good practice to import training-specific modules inside this block
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    from utils.train import train_model

    # --- Configuration ---
    data_dir = "data"
    batch_size = 32
    epochs = 10 # MesoNet is a smaller model, might benefit from more epochs
    learning_rate = 0.001
    model_save_path = "models/mesonet.pth"

    # --- Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Training MesoNet on {device} ---")

    # --- Custom DataLoaders for MesoNet ---
    # MesoNet expects 128x128 images and different normalization
    mesonet_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=mesonet_transform)
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=mesonet_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    print(f"Loaded {len(train_dataset)} training images and {len(val_dataset)} validation images.")

    # --- Model Initialization ---
    model = MesoNet(num_classes=2).to(device)

    # --- Start Training ---
    # We reuse the training function from your utils
    trained_model = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=epochs,
        lr=learning_rate
    )

    # --- Save Final Model ---
    os.makedirs("models", exist_ok=True)
    torch.save(trained_model.state_dict(), model_save_path)
    print(f"\n✅ MesoNet model trained and saved to {model_save_path}")
