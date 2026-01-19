import torch
import torch.nn as nn
import torchvision.models as models
import os

# ==========================
# 1. MODEL DEFINITION
# This function is the only part that will be seen by other scripts when imported.
# ==========================
def build_vit_model(num_classes=2, fine_tune=False):
    """
    Builds a Vision Transformer model with a custom classifier head.
    
    Args:
        num_classes (int): The number of output classes.
        fine_tune (bool): If True, all model parameters will be trainable. 
                          If False, only the classifier head will be trainable.
    """
    # Load a pretrained Vision Transformer
    model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)

    # Freeze layers if we are not fine-tuning the whole model
    if not fine_tune:
        for param in model.parameters():
            param.requires_grad = False

    # Replace the final classifier head for our binary task
    in_features = model.heads.head.in_features
    # A new layer is created, which will have requires_grad=True by default
    model.heads.head = nn.Linear(in_features, num_classes)

    return model

# ===================================================================
# 2. TRAINING SCRIPT
# This block will ONLY run when you execute this file directly
# e.g., `python models/vit.py`
# ===================================================================
if __name__ == '__main__':
    # It's good practice to import training-specific modules inside this block
    from utils.dataset import get_dataloaders
    from utils.train import train_model

    # --- Configuration ---
    data_dir = "data"
    batch_size = 16 # ViT is large, a smaller batch size is safer for memory
    epochs = 5
    learning_rate = 0.001
    model_save_path = "models/vit.pth"

    # --- Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Training Vision Transformer (ViT) on {device} ---")

    # --- DataLoaders ---
    # ViT uses 224x224 images, which get_dataloaders should provide
    train_loader, val_loader = get_dataloaders(data_dir=data_dir, batch_size=batch_size)

    # --- Model Initialization ---
    # We are only training the head, so fine_tune=False
    model = build_vit_model(num_classes=2, fine_tune=False).to(device)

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
    print(f"\n✅ ViT model trained and saved to {model_save_path}")
