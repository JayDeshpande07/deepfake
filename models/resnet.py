import torch
import torch.nn as nn
import torchvision.models as models
import os

# ==========================
# 1. MODEL DEFINITION
# This class is the only part that will be seen by other scripts when imported.
# ==========================
class ResNetNet(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(ResNetNet, self).__init__()
        # Load ResNet18 (you can change this to resnet34, 50, etc.)
        # The `weights` parameter is the modern way to load pretrained models
        if pretrained:
            self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            self.model = models.resnet18(weights=None)
        
        # Replace the final fully connected layer for our binary (real/fake) task
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)

# ===================================================================
# 2. TRAINING SCRIPT
# This block will ONLY run when you execute this file directly
# e.g., `python models/resnet.py`
# ===================================================================
if __name__ == '__main__':
    # It's good practice to import training-specific modules inside this block
    from utils.dataset import get_dataloaders
    from utils.train import train_model

    # --- Configuration ---
    data_dir = "data"
    batch_size = 32
    epochs = 5
    learning_rate = 0.001
    model_save_path = "models/resnet.pth"

    # --- Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Training ResNet on {device} ---")

    # --- DataLoaders ---
    # ResNet uses 224x224 images, which get_dataloaders should provide
    train_loader, val_loader = get_dataloaders(data_dir=data_dir, batch_size=batch_size)

    # --- Model Initialization ---
    # We load the model with pretrained ImageNet weights for better performance
    model = ResNetNet(num_classes=2, pretrained=True).to(device)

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
    print(f"\n✅ ResNet model trained and saved to {model_save_path}")
