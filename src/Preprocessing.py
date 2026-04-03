# Importing required libraries
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from collections import Counter


class BasicPreprocessing:

    def __init__(self, dataset_path: str, img_size: int = 128, batch_size: int = 32,
                 train_ratio: float = 0.7, val_ratio: float = 0.15, seed: int = 42):

        self.dataset_path = dataset_path
        self.img_size     = img_size
        self.batch_size   = batch_size
        self.train_ratio  = train_ratio
        self.val_ratio    = val_ratio
        self.seed         = seed

        # Set seeds for reproducibility
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Class label mapping (populated in import_dataset)
        self.class_to_idx = {}
        self.idx_to_class = {}

        # Transforms (populated in get_transforms)
        self.train_transform = None
        self.val_test_transform = None

        # Full dataset and splits
        self.full_dataset  = None
        self.train_dataset = None
        self.val_dataset   = None
        self.test_dataset  = None

        # DataLoaders
        self.train_loader = None
        self.val_loader   = None
        self.test_loader  = None

    # 1. Import dataset

    def import_dataset(self):
        """
        Method
        ------
            Import the given dataset.

        Parameters
        ----------
            As required
        """
        if not os.path.isdir(self.dataset_path):
            raise FileNotFoundError(f"Dataset path not found: {self.dataset_path}")

        # Discover class folders
        classes = sorted([
            d for d in os.listdir(self.dataset_path)
            if os.path.isdir(os.path.join(self.dataset_path, d))
        ])
        if not classes:
            raise ValueError("No class sub-folders found inside dataset_path.")

        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}

        print(f"[import_dataset] Classes found: {self.class_to_idx}")

        # Build a DataFrame with (filepath, label) rows
        records = []
        for cls in classes:
            cls_dir = os.path.join(self.dataset_path, cls)
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                    records.append({
                        'filepath': os.path.join(cls_dir, fname),
                        'label':    self.class_to_idx[cls],
                        'class':    cls
                    })

        self.metadata_df = pd.DataFrame(records)
        print(f"[import_dataset] Total images found: {len(self.metadata_df)}")
        print(self.metadata_df['class'].value_counts().to_string())
        return self.metadata_df

    # 2. Define transforms

    def get_transforms(self):
        """
        Returns train and val/test transform pipelines.

        Train  — resize → random flip → random rotation → color jitter
                 → tensor → normalize
        Val/Test — resize → center crop → tensor → normalize
        """
        mean = [0.485, 0.456, 0.406]   # ImageNet statistics work well as a starting point
        std  = [0.229, 0.224, 0.225]

        self.train_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

        self.val_test_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

        print("[get_transforms] Train and val/test transforms defined.")
        return self.train_transform, self.val_test_transform

    # 3. Build dataset objects and split

    def build_datasets(self):
        """
        Creates MaskDataset objects for train, val, and test splits
        using a reproducible random split.
        """
        if self.metadata_df is None:
            raise RuntimeError("Call import_dataset() first.")
        if self.train_transform is None:
            self.get_transforms()

        # Full dataset (no transform yet — applied per-split)
        all_paths  = self.metadata_df['filepath'].tolist()
        all_labels = self.metadata_df['label'].tolist()

        n_total = len(all_paths)
        n_train = int(n_total * self.train_ratio)
        n_val   = int(n_total * self.val_ratio)
        n_test  = n_total - n_train - n_val

        # Create full dataset with train transform first, then override subsets
        full = MaskDataset(all_paths, all_labels, transform=None)

        train_ds, val_ds, test_ds = random_split(
            full,
            [n_train, n_val, n_test],
            generator=torch.Generator().manual_seed(self.seed)
        )

        # Wrap each split with the correct transform
        self.train_dataset = TransformedSubset(train_ds, self.train_transform)
        self.val_dataset   = TransformedSubset(val_ds,   self.val_test_transform)
        self.test_dataset  = TransformedSubset(test_ds,  self.val_test_transform)

        print(f"[build_datasets] Train: {n_train} | Val: {n_val} | Test: {n_test}")
        return self.train_dataset, self.val_dataset, self.test_dataset

    # 4. Build DataLoaders
    def build_dataloaders(self, num_workers: int = 2):
        """
        Wraps each split in a torch DataLoader.

        Parameters
        ----------
        num_workers : int — parallel data-loading workers
        """
        if self.train_dataset is None:
            self.build_datasets()

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        )
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        )

        print(f"[build_dataloaders] Batch size: {self.batch_size}")
        print(f"  Train batches : {len(self.train_loader)}")
        print(f"  Val batches   : {len(self.val_loader)}")
        print(f"  Test batches  : {len(self.test_loader)}")
        return self.train_loader, self.val_loader, self.test_loader


    # 5. Visualise sample images
    def visualize_samples(self, n: int = 8, save_path: str = None):
        """
        Displays a grid of n sample images (before augmentation) from the dataset.

        Parameters
        ----------
        n         : int  — number of samples to display
        save_path : str  — if provided, saves the figure to this path
        """
        if self.metadata_df is None:
            raise RuntimeError("Call import_dataset() first.")

        sample_df = self.metadata_df.groupby('class').apply(
            lambda x: x.sample(min(n // 2, len(x)), random_state=self.seed)
        ).reset_index(drop=True)

        fig, axes = plt.subplots(2, n // 2, figsize=(15, 6))
        fig.suptitle("Sample Dataset Images", fontsize=14, fontweight='bold')

        for i, (_, row) in enumerate(sample_df.iterrows()):
            ax = axes[i // (n // 2)][i % (n // 2)]
            img = cv2.imread(row['filepath'])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img)
            ax.set_title(row['class'], fontsize=9)
            ax.axis('off')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"[visualize_samples] Saved to {save_path}")
        plt.show()

    # 6. Class distribution plot
    def plot_class_distribution(self, save_path: str = None):
        """
        Plots a bar chart of class distribution across all splits.

        Parameters
        ----------
        save_path : str — if provided, saves the figure to this path
        """
        if self.metadata_df is None:
            raise RuntimeError("Call import_dataset() first.")

        counts = self.metadata_df['class'].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(counts.index, counts.values,
                      color=['#4C72B0', '#DD8452'], edgecolor='black')
        ax.set_title("Class Distribution", fontsize=13, fontweight='bold')
        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                    str(val), ha='center', va='bottom', fontsize=11)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"[plot_class_distribution] Saved to {save_path}")
        plt.show()

    # 7. Verify a single batch
    def verify_batch(self):
        """
        Loads one batch from the train loader and prints shape / label info.
        Useful as a quick sanity check before training.
        """
        if self.train_loader is None:
            raise RuntimeError("Call build_dataloaders() first.")

        images, labels = next(iter(self.train_loader))
        print(f"[verify_batch] Image tensor shape : {images.shape}")
        print(f"[verify_batch] Label tensor shape : {labels.shape}")
        print(f"[verify_batch] Label counts       : {Counter(labels.tolist())}")
        print(f"[verify_batch] Pixel value range  : [{images.min():.3f}, {images.max():.3f}]")
        return images, labels



class MaskDataset(Dataset):
    """
    A lightweight PyTorch Dataset for the mask/no-mask images.
    """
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
    """
    Wraps a Subset and applies a transform, allowing different
    transforms on train vs val/test without duplicating data.
    """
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



def main():

    DATASET_PATH = "data"

    prep = BasicPreprocessing(
        dataset_path=DATASET_PATH,
        img_size=128,
        batch_size=32,
        train_ratio=0.70,
        val_ratio=0.15,
        seed=42
    )

    # Step 1 — Load dataset 
    prep.import_dataset()

    # Step 2 — Define transforms
    prep.get_transforms()

    # Step 3 — Build train test splits
    prep.build_datasets()

    # Step 4 — Wrap in DataLoaders
    prep.build_dataloaders(num_workers=2)

    # Step 5 — Sanity checks
    prep.plot_class_distribution()
    prep.visualize_samples(n=8)
    prep.verify_batch()


main()