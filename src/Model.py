# Importing required libraries
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Any additional libraries go under here
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from collections import Counter
import copy
import time



class MaskDataset(Dataset):
    def __init__(self, filepaths, labels, transform=None):
        self.filepaths = filepaths
        self.labels    = labels
        self.transform = transform

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        img = Image.open(self.filepaths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(self.labels[idx], dtype=torch.long)


class TransformedSubset(Dataset):
    def __init__(self, subset, transform):
        self.subset    = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        if self.transform:
            img = self.transform(img)
        return img, label



class ModelDevelopment:
    """
    Custom deep CNN for binary mask / no-mask classification.

    Architecture: MaskNet
    4 convolutional blocks (each: Conv -> BN -> ReLU -> Conv -> BN -> ReLU -> MaxPool -> Dropout)
    followed by a classifier head (GAP -> FC -> BN -> ReLU -> Dropout -> FC -> Softmax)

    No pretrained weights — built from scratch as required.
    """

    def __init__(self, num_classes: int = 2, img_size: int = 128,
                 learning_rate: float = 1e-3, num_epochs: int = 30,
                 batch_size: int = 64, device: str = None):
        """
        Parameters
        ----------
        num_classes   : int   — number of output classes (2 for mask/no-mask)
        img_size      : int   — input image size (must match preprocessing)
        learning_rate : float — initial learning rate
        num_epochs    : int   — total training epochs
        batch_size    : int   — DataLoader batch size
        device        : str   — 'cuda', 'cpu', or None (auto-detect)
        """
        self.num_classes   = num_classes
        self.img_size      = img_size
        self.learning_rate = learning_rate
        self.num_epochs    = num_epochs
        self.batch_size    = batch_size
        self.device        = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model         = None
        self.optimizer     = None
        self.scheduler     = None
        self.criterion     = None

        # History tracked during training
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc':  [], 'val_acc':  []
        }

        self.best_val_acc  = 0.0
        self.best_weights  = None

        print(f"[ModelDevelopment] Device: {self.device}")

    # 1. Build architecture

    def build_model(self):
        """
        Constructs MaskNet and moves it to the target device.
        Prints a parameter count summary.
        """
        self.model = MaskNet(num_classes=self.num_classes).to(self.device)

        total_params     = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"[build_model] Architecture: MaskNet")
        print(f"[build_model] Total params    : {total_params:,}")
        print(f"[build_model] Trainable params: {trainable_params:,}")
        return self.model

    # 2. Configure loss, optimizer, scheduler

    def configure_training(self):
        """
        Sets up:
        - CrossEntropyLoss
        - AdamW optimizer (better weight decay than Adam)
        - CosineAnnealingLR scheduler (smooth LR decay)
        """
        if self.model is None:
            raise RuntimeError("Call build_model() first.")

        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-4
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.num_epochs,
            eta_min=1e-6
        )
        print("[configure_training] Loss: CrossEntropyLoss (label_smoothing=0.1)")
        print("[configure_training] Optimizer: AdamW  |  Scheduler: CosineAnnealingLR")

    # 3. One epoch of training

    def train_one_epoch(self, train_loader):
        """
        Runs one full pass over the training set.

        Parameters
        ----------
        train_loader : DataLoader

        Returns
        -------
        avg_loss : float
        accuracy : float
        """
        self.model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss    = self.criterion(outputs, labels)
            loss.backward()

            # Gradient clipping — prevents exploding gradients
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted  = outputs.max(1)
            correct       += predicted.eq(labels).sum().item()
            total         += labels.size(0)

        return running_loss / total, correct / total


    # 4. Validation pass

    def validate(self, val_loader):
        """
        Evaluates the model on the validation set (no gradient updates).

        Parameters
        ----------
        val_loader : DataLoader

        Returns
        -------
        avg_loss : float
        accuracy : float
        """
        self.model.eval()
        running_loss, correct, total = 0.0, 0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs        = self.model(images)
                loss           = self.criterion(outputs, labels)

                running_loss  += loss.item() * images.size(0)
                _, predicted   = outputs.max(1)
                correct        += predicted.eq(labels).sum().item()
                total          += labels.size(0)

        return running_loss / total, correct / total


    # 5. Full training loop

    def train(self, train_loader, val_loader, save_path: str = "models/best_model.pth"):
        """
        Runs the complete training loop with early stopping patience,
        best-weight checkpointing, and per-epoch console logging.

        Parameters
        ----------
        train_loader : DataLoader
        val_loader   : DataLoader
        save_path    : str — where to save best model weights
        """
        if self.optimizer is None:
            self.configure_training()

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        patience, no_improve = 7, 0

        print(f"\n{'='*60}")
        print(f"  Training MaskNet for {self.num_epochs} epochs")
        print(f"{'='*60}\n")

        for epoch in range(1, self.num_epochs + 1):
            t0 = time.time()

            train_loss, train_acc = self.train_one_epoch(train_loader)
            val_loss,   val_acc   = self.validate(val_loader)
            self.scheduler.step()

            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)

            elapsed = time.time() - t0
            lr_now  = self.scheduler.get_last_lr()[0]

            print(f"Epoch [{epoch:02d}/{self.num_epochs}] "
                  f"| LR: {lr_now:.2e} "
                  f"| Train Loss: {train_loss:.4f}  Acc: {train_acc*100:.2f}% "
                  f"| Val Loss: {val_loss:.4f}  Acc: {val_acc*100:.2f}% "
                  f"| {elapsed:.1f}s")

            # Checkpoint best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_weights = copy.deepcopy(self.model.state_dict())
                torch.save(self.best_weights, save_path)
                print(f"  ✓ New best val acc: {val_acc*100:.2f}% — model saved.")
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"\n  Early stopping triggered after {epoch} epochs.")
                    break

        # Restore best weights
        self.model.load_state_dict(self.best_weights)
        print(f"\n[train] Training complete. Best val accuracy: {self.best_val_acc*100:.2f}%")

    # 6. Plot training curves

    def plot_training_history(self, save_path: str = "results/training_curves.png"):
        """
        Plots loss and accuracy curves for train and validation splits.

        Parameters
        ----------
        save_path : str — where to save the figure
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        epochs = range(1, len(self.history['train_loss']) + 1)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("MaskNet — Training History", fontsize=14, fontweight='bold')

        # Loss
        ax1.plot(epochs, self.history['train_loss'], 'b-o', markersize=3, label='Train')
        ax1.plot(epochs, self.history['val_loss'],   'r-o', markersize=3, label='Validation')
        ax1.set_title("Loss per Epoch")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Accuracy
        ax2.plot(epochs, [a*100 for a in self.history['train_acc']], 'b-o', markersize=3, label='Train')
        ax2.plot(epochs, [a*100 for a in self.history['val_acc']],   'r-o', markersize=3, label='Validation')
        ax2.set_title("Accuracy per Epoch")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy (%)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        print(f"[plot_training_history] Saved to {save_path}")
        plt.show()

    # 7. Load saved weights
    def load_model(self, weights_path: str):
        """
        Loads saved weights into the model.

        Parameters
        ----------
        weights_path : str — path to .pth file
        """
        if self.model is None:
            self.build_model()
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()
        print(f"[load_model] Weights loaded from {weights_path}")


# MaskNet — Custom CNN Architecture (defined outside class per convention)


class ConvBlock(nn.Module):
    """
    Reusable building block:
    Conv2d → BatchNorm2d → ReLU → Conv2d → BatchNorm2d → ReLU → MaxPool → Dropout
    """
    def __init__(self, in_ch, out_ch, dropout_p=0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_p),
        )

    def forward(self, x):
        return self.block(x)


class MaskNet(nn.Module):
    """
    Custom CNN built from scratch — no pretrained weights.

    Input  : (B, 3, 128, 128)
    Output : (B, num_classes)

    Block progression (channels):
        3 → 32 → 64 → 128 → 256

    After 4 MaxPool(2,2):  128 → 8 spatial map
    Global Average Pooling flattens to 256-dim vector
    Classifier: 256 → 512 → num_classes
    """
    def __init__(self, num_classes: int = 2):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(3,   32,  dropout_p=0.15),   # 128 → 64
            ConvBlock(32,  64,  dropout_p=0.20),   # 64  → 32
            ConvBlock(64,  128, dropout_p=0.25),   # 32  → 16
            ConvBlock(128, 256, dropout_p=0.30),   # 16  → 8
        )

        # Global Average Pooling — collapses spatial dims → (B, 256)
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(512, num_classes),
        )

        # Weight initialisation
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x




def prepare_data(dataset_path: str, img_size: int = 128,
                 batch_size: int = 64, seed: int = 42):
    """
    Convenience function to load data and return train/val/test loaders.
    Use this when running model.py standalone on Colab.
    """
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    classes = sorted([d for d in os.listdir(dataset_path)
                      if os.path.isdir(os.path.join(dataset_path, d))])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    paths, labels = [], []
    for cls in classes:
        for f in os.listdir(os.path.join(dataset_path, cls)):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                paths.append(os.path.join(dataset_path, cls, f))
                labels.append(class_to_idx[cls])

    full = MaskDataset(paths, labels, transform=None)
    n    = len(full)
    n_tr = int(n * 0.70); n_vl = int(n * 0.15); n_te = n - n_tr - n_vl
    tr, vl, te = random_split(full, [n_tr, n_vl, n_te],
                               generator=torch.Generator().manual_seed(seed))

    train_loader = DataLoader(TransformedSubset(tr, train_tf), batch_size=batch_size,
                              shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(TransformedSubset(vl, val_tf),   batch_size=batch_size,
                              shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(TransformedSubset(te, val_tf),   batch_size=batch_size,
                              shuffle=False, num_workers=2, pin_memory=True)

    print(f"[prepare_data] Classes: {class_to_idx}")
    print(f"[prepare_data] Train: {n_tr} | Val: {n_vl} | Test: {n_te}")
    return train_loader, val_loader, test_loader, class_to_idx



def main():

    DATASET_PATH = "data"

    # 1. Load data
    train_loader, val_loader, test_loader, class_to_idx = prepare_data(
        dataset_path=DATASET_PATH,
        img_size=128,
        batch_size=64,
    )

    # 2. Build model
    md = ModelDevelopment(
        num_classes=2,
        img_size=128,
        learning_rate=1e-3,
        num_epochs=30,
        batch_size=64,
    )
    md.build_model()
    md.configure_training()

    # 3. Train
    md.train(train_loader, val_loader, save_path="models/best_model.pth")

    # 4. Plot curves
    md.plot_training_history(save_path="results/training_curves.png")


main()