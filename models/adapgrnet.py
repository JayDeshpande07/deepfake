import torch
import torch.nn as nn
import torch.nn.functional as F
import os

# ==========================
# 1. MODEL DEFINITION
# This class and function will be seen by other scripts when imported.
# ==========================
class AdapGRNet(nn.Module):
    def __init__(self, num_classes=2):
        super(AdapGRNet, self).__init__()
        
        # CNN backbone
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2,2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # Adaptive attention (simplified)
        self.attn_fc = nn.Linear(128, 128)

        # Global pooling + classifier
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc1 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # Adaptive attention mechanism
        batch, channels, _, _ = x.shape
        # Average features across spatial dimensions
        avg_features = x.view(batch, channels, -1).mean(dim=2)
        # Compute attention scores
        attn_weights = F.softmax(self.attn_fc(avg_features), dim=1)
        # Apply attention
        x = x * attn_weights.view(batch, channels, 1, 1)

        # Global pooling + classifier
        x = self.global_avg_pool(x)
        x = torch.flatten(x,1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def get_adapgrnet(num_classes=2):
    return AdapGRNet(num_classes=num_classes)

# ===================================================================
# 2. TRAINING SCRIPT
# This block will ONLY run when you execute this file directly
# e.g., `python models/adapgrnet.py`
# ===================================================================
if __name__ == '__main__':
    from utils.dataset import get_dataloaders
    from utils.train import train_model

    # --- Configuration ---
    data_dir = "data"
    batch_size = 32
    epochs = 10
    learning_rate = 0.001
    model_save_path = "models/adapgrnet.pth"

    # --- Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Training AdapGRNet on {device} ---")

    # --- DataLoaders ---
    train_loader, val_loader = get_dataloaders(data_dir=data_dir, batch_size=batch_size)

    # --- Model Initialization ---
    model = get_adapgrnet(num_classes=2).to(device)

    # --- Start Training ---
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
    print(f"\n✅ AdapGRNet model trained and saved to {model_save_path}")
