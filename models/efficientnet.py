import torch
import torch.nn as nn
import torchvision.models as models
import os

# ==========================
# 1. MODEL DEFINITION
# This class is the only part that will be seen by other scripts when imported.
# ==========================
class EfficientNetModel(nn.Module):
    def __init__(self, num_classes=2):
        super(EfficientNetModel, self).__init__()
        # Load EfficientNet-B0 with the latest recommended pretrained weights
        self.model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        
        # Replace the final layer of the classifier
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)

# ===================================================================
# 2. TRAINING SCRIPT
# This block will ONLY run when you execute this file directly
# e.g., `python models/efficientnet.py`
# ===================================================================
if __name__ == '__main__':
    # It's good practice to import training-specific modules inside this block
    from utils.dataset import get_dataloaders
    from utils.train import train_model

    # --- Configuration ---
    data_dir = "data"
    batch_size = 32 # EfficientNet-B0 is relatively memory-friendly
    epochs = 5
    learning_rate = 0.001
    model_save_path = "models/efficientnet.pth"

    # --- Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Training EfficientNet on {device} ---")

    # --- DataLoaders ---
    # EfficientNet uses 224x224 images, which get_dataloaders provides by default
    train_loader, val_loader = get_dataloaders(data_dir=data_dir, batch_size=batch_size)

    # --- Model Initialization ---
    model = EfficientNetModel(num_classes=2).to(device)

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
    print(f"\n✅ EfficientNet model trained and saved to {model_save_path}")
