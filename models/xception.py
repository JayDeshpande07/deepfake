import torch
import torch.nn as nn
import timm
import os
from torch.utils.data import DataLoader

# ==========================
# 1. MODEL DEFINITION
# This class is the only part that will be seen by other scripts when imported.
# ==========================
class XceptionNet(nn.Module):
    def __init__(self, num_classes=2):
        super(XceptionNet, self).__init__()
        # Load base Xception model, pretrained on ImageNet
        self.model = timm.create_model("xception", pretrained=True)

        # Replace the final classifier layer for our binary (real/fake) task
        in_features = self.model.get_classifier().in_features
        self.model.reset_classifier(num_classes, global_pool="avg")

    def forward(self, x):
        return self.model(x)

# ===================================================================
# 2. TRAINING SCRIPT
# This block will ONLY run when you execute this file directly
# e.g., `python models/xception.py`
# ===================================================================
if __name__ == '__main__':
    # It's good practice to import training-specific modules inside this block
    from utils.dataset import get_dataloaders
    from utils.train import train_model

    # --- Configuration ---
    data_dir = "data"
    batch_size = 32 # You might need to lower this if you run out of GPU memory
    epochs = 5
    learning_rate = 0.001
    model_save_path = "models/xception.pth"

    # --- Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Training XceptionNet on {device} ---")

    # --- DataLoaders ---
    # XceptionNet uses 224x224 images, which get_dataloaders should provide
    train_loader, val_loader = get_dataloaders(data_dir=data_dir, batch_size=batch_size)

    # --- Model Initialization ---
    model = XceptionNet(num_classes=2).to(device)

    # --- Start Training ---
    # We reuse the training function from your utils for consistency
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
    print(f"\n✅ XceptionNet model trained and saved to {model_save_path}")
