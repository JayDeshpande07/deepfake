import torch
import torch.nn as nn
import torch.nn.functional as F
import os

# --- MODEL DEFINITION (No changes here) ---
class SMDNet(nn.Module):
    # ... (The entire class definition remains exactly the same)
    def __init__(self, num_classes=2):
        super(SMDNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.global_avg_pool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def get_smdnet(num_classes=2):
    return SMDNet(num_classes=num_classes)

# ===================================================================
# FINE-TUNING SCRIPT
# This block will run when you execute `python models/smdnet.py`
# ===================================================================
if __name__ == '__main__':
    from utils.dataset import get_dataloaders
    from utils.train import train_model

    # --- Configuration ---
    data_dir = "data"
    batch_size = 32
    
    # --- CHANGE 1: Increase epochs for more training time ---
    epochs = 25 
    
    # --- CHANGE 2: Lower the learning rate for fine-tuning ---
    learning_rate = 5e-5 # This is 0.00005

    # Define paths for original and new model
    original_model_path = "models/smdnet.pth"
    finetuned_model_save_path = "models/smdnet_finetuned.pth"

    # --- Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Fine-Tuning SMDNet on {device} ---")

    # --- DataLoaders ---
    train_loader, val_loader = get_dataloaders(data_dir=data_dir, batch_size=batch_size)

    # --- Model Initialization ---
    model = get_smdnet(num_classes=2).to(device)

    # --- CHANGE 3: Load the weights from your previously trained model ---
    if not os.path.exists(original_model_path):
        print(f"Error: Original model '{original_model_path}' not found. Cannot fine-tune.")
    else:
        print(f"Loading existing weights from {original_model_path}...")
        model.load_state_dict(torch.load(original_model_path, map_location=device))
        print("Weights loaded successfully.")

        # --- Start Fine-Tuning ---
        trained_model = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=epochs,
            lr=learning_rate # Using the new, lower learning rate
        )

        # --- Save the NEW Fine-Tuned Model ---
        os.makedirs("models", exist_ok=True)
        torch.save(trained_model.state_dict(), finetuned_model_save_path)
        print(f"\n✅ SMDNet fine-tuned and saved to {finetuned_model_save_path}")
