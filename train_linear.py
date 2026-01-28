import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import os
import argparse
import yaml
from types import SimpleNamespace

# --- Import your existing utilities ---
from utils import transform_image, load_model 

# --- Configuration Setup ---
# Path to the configuration file required for the specific model architecture
CONFIG_PATH = "/home/project/endoscopy/automated_annotator/code/zero_shot/models/configs/Kinetics/TimeSformer_divST_8x32_224.yaml" 

# Utility function to convert a dictionary into a SimpleNamespace recursively.
# This allows accessing dictionary keys as attributes (e.g., config.model instead of config['model']).
def dict_to_namespace(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in d.items()})
    return d

# Load the YAML configuration file safely.
# If the file is missing, it handles the error gracefully by setting config to None.
try:
    with open(CONFIG_PATH, 'r') as f:
        config_dict = yaml.safe_load(f)
    config = dict_to_namespace(config_dict)
except FileNotFoundError:
    if __name__ == "__main__": 
        pass 
    config = None 

# --- 1. Define the Dataset ---
"""
KudoDataset Class
-----------------
A custom PyTorch Dataset to handle loading images from a directory structure 
where subfolder names represent class labels (e.g., root_dir/class_A/image1.jpg).

Args:
    root_dir (str): Path to the dataset root.
    transform (callable, optional): Transform to be applied on a sample.
    verbose (bool): If True, prints dataset statistics upon initialization.
"""
class KudoDataset(Dataset):
    def __init__(self, root_dir, transform=None, verbose=True):
        self.root_dir = root_dir
        self.transform = transform
        # Identify classes by listing subdirectories in the root folder
        self.classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        self.image_paths = []
        self.labels = []

        if verbose:
            print(f"Loading data from {root_dir}...")
            print(f"Found {len(self.classes)} classes: {self.classes}")

        # Iterate through class folders and aggregate image paths
        for cls_name in self.classes:
            cls_folder = os.path.join(root_dir, cls_name)
            for img_name in os.listdir(cls_folder):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(cls_folder, img_name))
                    self.labels.append(self.class_to_idx[cls_name])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        # Apply transformations (e.g., resizing, normalization)
        if self.transform:
            image = self.transform(image)
        
        # Add a temporal dimension (C, H, W) -> (C, T, H, W)
        # This is often required for video-based models like TimeSformer or 3D CNNs
        image = image.unsqueeze(1) 
        
        label = self.labels[idx]
        return image, label

# --- 2. Training Function (Updated with Patience) ---
"""
train_linear_probing
--------------------
Performs linear probing (fine-tuning the head only) on a pre-trained model.
Includes an Early Stopping mechanism to prevent overfitting.

Args:
    data_path (str): Path to training data.
    val_path (str): Path to validation data.
    epochs (int): Maximum number of training epochs.
    learning_rate (float): Learning rate for the optimizer.
    patience (int): Number of epochs to wait for validation loss improvement before stopping.
    verbose (bool): Controls logging verbosity.
    output_model_name (str): Filename to save the best model state.
    save_model (bool): Whether to save the model checkpoint to disk.

Returns:
    train_loss_history (list): List of average training losses per epoch.
    val_loss_history (list): List of average validation losses per epoch.
"""
def train_linear_probing(data_path, val_path, epochs, learning_rate, patience, verbose, output_model_name="kudo_linear_model.pth", save_model=True):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    if verbose:
        print(f"Using device: {device}")
        print("Loading pre-trained model...")

    # Load the specific foundation model (EndoFM) with the 'vit_base' architecture
    model, _ = load_model(
        model_name="endofm",           
        model_filename="pytorch_model.bin", 
        model_path="egeozsoy/EndoFM",  
        model_weights=None,            
        arch="vit_base",               
        device=device,
        config=config
    )

    # --- Model Modification ---
    # Replace the classification head to match the number of classes in the current dataset.
    # Note: 768 is the standard hidden size for ViT-Base.
    in_features = 768  
    num_classes = len([d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))])
    model.head = nn.Linear(in_features, num_classes) 
    model.to(device)
    
    if verbose:
        print("Classification head replaced and ready for training.")

    # --- Setup DataLoaders ---
    # 1. Training Set
    train_dataset = KudoDataset(root_dir=data_path, transform=transform_image, verbose=verbose)
    if len(train_dataset) == 0:
        if verbose: print("Error: No training images found.")
        return [], []
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)

    # 2. Validation Set
    val_loader = None
    if val_path:
        val_dataset = KudoDataset(root_dir=val_path, transform=transform_image, verbose=verbose)
        if len(val_dataset) > 0:
            val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)
        elif verbose:
            print("Warning: Validation path provided but no images found.")

    # Only optimize parameters that require gradients (usually just the head if the backbone is frozen,
    # though strictly speaking this line optimizes whatever is trainable in 'model').
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    if verbose:
        print(f"\nStarting Training (LR: {learning_rate}, Patience: {patience})...")
    
    # History Storage
    train_loss_history = []
    val_loss_history = []
    
    # --- Early Stopping Setup ---
    # Initialize best_val_loss to infinity so the first valid loss will be lower
    best_val_loss = float('inf')
    patience_counter = 0

    # --- MAIN LOOP ---
    for epoch in range(epochs):
        
        # A. Training Phase
        model.train() 
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            features = model(images)
            outputs = model.head(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if verbose:
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        # Calculate epoch statistics
        epoch_train_loss = running_loss / len(train_loader)
        train_loss_history.append(epoch_train_loss)
        train_acc = 100 * correct / total if total > 0 else 0

        # B. Validation Phase
        epoch_val_loss = 0.0
        val_acc = 0.0
        
        if val_loader:
            model.eval() 
            val_running_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    features = model(images)
                    outputs = model.head(features)
                    loss = criterion(outputs, labels)
                    
                    val_running_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            
            epoch_val_loss = val_running_loss / len(val_loader)
            val_acc = 100 * val_correct / val_total
            val_loss_history.append(epoch_val_loss)
            
            # --- EARLY STOPPING CHECK ---
            # If the current validation loss is the lowest we've seen, save the model
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                patience_counter = 0 # Reset patience because we improved
                
                # Save the model state immediately
                if save_model:
                    torch.save(model.state_dict(), output_model_name)
                    if verbose: print(f"  -> New Best Model Saved! (Val Loss: {best_val_loss:.4f})")
            else:
                # If loss didn't improve, increment the counter
                patience_counter += 1 
        else:
            # If no validation set, just append 0 and save blindly
            val_loss_history.append(0.0)
            if save_model:
                 torch.save(model.state_dict(), output_model_name)

        # Print Status
        if verbose:
            val_str = f" | Val Loss: {epoch_val_loss:.4f} Val Acc: {val_acc:.2f}%" if val_loader else ""
            print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {epoch_train_loss:.4f}{val_str}")

        # Trigger Early Stopping
        # Break the loop if patience runs out
        if patience_counter >= patience:
            if verbose:
                print(f"\nEarly Stopping triggered! No improvement for {patience} epochs.")
            break

    if verbose:
        print(f"Training finished. Best Validation Loss: {best_val_loss:.4f}")

    return train_loss_history, val_loss_history 

# --- 3. Main Execution ---
if __name__ == "__main__":
    # Setup CLI argument parsing
    parser = argparse.ArgumentParser(description="Fine-tune Kudo Classification")
    parser.add_argument("--data_path", type=str, required=True, help="Path to training folder")
    parser.add_argument("--val_path", type=str, default=None, help="Path to validation folder")
    parser.add_argument("--epochs", type=int, default=50, help="Max number of epochs")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--patience", type=int, default=5, help="Epochs to wait for improvement")
    parser.add_argument("--verbose", type=str, choices=['yes', 'no'], default='yes', 
                        help="Type 'yes' to save model and see logs. Type 'no' for only stats and NO save.")
    
    args = parser.parse_args()

    # Convert verbose string to boolean for the function
    is_verbose = True if args.verbose == 'yes' else False

    # Start the training process
    train_linear_probing(args.data_path, args.val_path, args.epochs, args.lr, args.patience, is_verbose, save_model=True)