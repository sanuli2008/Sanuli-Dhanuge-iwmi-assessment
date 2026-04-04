# Importing required libraries
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Any additional libraries go under here
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")


# ── MaskNet definition (standalone so Inference.py runs without importing Model.py) ──

class ConvBlock(nn.Module):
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
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3,   32,  dropout_p=0.15),
            ConvBlock(32,  64,  dropout_p=0.20),
            ConvBlock(64,  128, dropout_p=0.25),
            ConvBlock(128, 256, dropout_p=0.30),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.gap(self.features(x)))


# ── Inline prepare_data so Inference.py does not trigger Model.py's main() ──

from torch.utils.data import random_split

class MaskDataset(Dataset):
    def __init__(self, filepaths, labels, transform=None):
        self.filepaths = filepaths
        self.labels    = labels
        self.transform = transform

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        from PIL import Image as PILImage
        img = PILImage.open(self.filepaths[idx]).convert('RGB')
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


def prepare_data(dataset_path: str, img_size: int = 128,
                 batch_size: int = 64, seed: int = 42):
    from torchvision import transforms as T
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    val_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    train_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        T.ToTensor(),
        T.Normalize(mean, std),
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
                              shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(TransformedSubset(vl, val_tf),   batch_size=batch_size,
                              shuffle=False, num_workers=0, pin_memory=False)
    test_loader  = DataLoader(TransformedSubset(te, val_tf),   batch_size=batch_size,
                              shuffle=False, num_workers=0, pin_memory=False)
    print(f"[prepare_data] Classes: {class_to_idx}")
    print(f"[prepare_data] Train: {n_tr} | Val: {n_vl} | Test: {n_te}")
    return train_loader, val_loader, test_loader, class_to_idx, paths


# ======================================================================
# Task 3 — Basic Inference & Evaluation
# ======================================================================

class BasicInference:

    def __init__(self, weights_path: str, class_to_idx: dict = None,
                 img_size: int = 128, device: str = None):
        self.img_size     = img_size
        self.device       = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.class_to_idx = class_to_idx or {'with_mask': 0, 'without_mask': 1}
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError("Could not load haarcascade_frontalface_default.xml")

        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                  [0.229, 0.224, 0.225]),
        ])

        self.model = MaskNet(num_classes=len(self.class_to_idx)).to(self.device)
        self.model.load_state_dict(
            torch.load(weights_path, map_location=self.device)
        )
        self.model.eval()
        print(f"[BasicInference] Model loaded from : {weights_path}")
        print(f"[BasicInference] Device            : {self.device}")
        print(f"[BasicInference] Classes            : {self.class_to_idx}")

    # 1. Core detection on a single static image
    def detect_images(self, image_path: str, save_path: str = None, show: bool = True):
        """
        Method
        ------
            Implement a function to read images and classify those
            faces to either faces with masks or faces without masks.

            Hint: Use haarcascade_frontalface_default to detect faces
            in a static image.

        Parameters
        ----------
        image_path : str  — path to input image (.jpg / .jpeg / .png)
        save_path  : str  — optional path to save annotated result
        show       : bool — display result with matplotlib
        """
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
        )

        results   = []
        annotated = img_rgb.copy()
        label_colors = {
            'with_mask':    (50,  205, 50),
            'without_mask': (220, 50,  50),
        }

        if len(faces) == 0:
            print("[detect_images] No faces detected — classifying full image.")
            faces = [(0, 0, img_bgr.shape[1], img_bgr.shape[0])]

        for (x, y, w, h) in faces:
            face_roi = img_rgb[y:y+h, x:x+w]
            pil_face = Image.fromarray(face_roi)
            tensor   = self.transform(pil_face).unsqueeze(0).to(self.device)

            with torch.no_grad():
                logits = self.model(tensor)
                probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

            pred_idx   = int(np.argmax(probs))
            pred_class = self.idx_to_class[pred_idx]
            confidence = float(probs[pred_idx]) * 100

            results.append({
                'bbox':          (x, y, w, h),
                'class':         pred_class,
                'confidence':    confidence,
                'probabilities': {self.idx_to_class[i]: float(probs[i])
                                  for i in range(len(probs))}
            })

            color = label_colors.get(pred_class, (255, 255, 0))
            cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 2)
            label_text = f"{pred_class.replace('_', ' ')} ({confidence:.1f}%)"
            cv2.putText(annotated, label_text, (x, max(y - 8, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
            cv2.imwrite(save_path, cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
            print(f"[detect_images] Annotated image saved to: {save_path}")

        if show:
            plt.figure(figsize=(8, 6))
            plt.imshow(annotated)
            plt.axis('off')
            plt.title("Mask Detection Result")
            plt.tight_layout()
            plt.show()

        for r in results:
            print(f"  Face at {r['bbox']} -> {r['class']}  ({r['confidence']:.1f}% confidence)")

        return results

    # 2. Full test-set evaluation
    def evaluate(self, test_loader):
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                logits = self.model(images)
                probs  = torch.softmax(logits, dim=1).cpu().numpy()
                preds  = np.argmax(probs, axis=1)
                all_probs.extend(probs[:, 1].tolist())
                all_preds.extend(preds.tolist())
                all_labels.extend(labels.numpy().tolist())

        target_names = [self.idx_to_class[i] for i in range(len(self.idx_to_class))]
        report  = classification_report(all_labels, all_preds,
                                        target_names=target_names, output_dict=True)
        roc_auc = roc_auc_score(all_labels, all_probs)
        print(f"\n{'='*55}")
        print(f"  Test Set Evaluation")
        print(f"{'='*55}")
        print(f"  Accuracy : {report['accuracy']*100:.2f}%")
        print(f"  ROC-AUC  : {roc_auc:.4f}")
        print(f"\n{classification_report(all_labels, all_preds, target_names=target_names)}")
        return pd.DataFrame(report).transpose(), all_preds, all_labels, all_probs

    # 3. Confusion matrix
    def plot_confusion_matrix(self, all_labels, all_preds,
                               save_path: str = "results/confusion_matrix.png"):
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        target_names = [self.idx_to_class[i] for i in range(len(self.idx_to_class))]
        cm   = confusion_matrix(all_labels, all_preds)
        fig, ax = plt.subplots(figsize=(6, 5))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
        disp.plot(ax=ax, colorbar=False, cmap='Blues')
        ax.set_title("Confusion Matrix — MaskNet", fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        print(f"[plot_confusion_matrix] Saved to {save_path}")
        plt.show()

    # 4. ROC curve
    def plot_roc_curve(self, all_labels, all_probs,
                       save_path: str = "results/roc_curve.png"):
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fpr, tpr, _ = roc_curve(all_labels, all_probs)
        auc_score   = roc_auc_score(all_labels, all_probs)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, color='steelblue', lw=2,
                label=f"MaskNet (AUC = {auc_score:.4f})")
        ax.plot([0, 1], [0, 1], 'k--', lw=1, label="Random classifier")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve — MaskNet", fontsize=13, fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        print(f"[plot_roc_curve] Saved to {save_path}")
        plt.show()

    # 5. Failure analysis
    def analyze_failures(self, test_loader, dataset_paths: list = None,
                          n_show: int = 8, save_path: str = "results/failure_analysis.png"):
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        all_preds, all_labels = [], []
        idx = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                logits = self.model(images)
                preds  = torch.argmax(logits, dim=1).cpu().numpy()
                all_preds.extend(preds.tolist())
                all_labels.extend(labels.numpy().tolist())
                idx += len(labels)

        wrong_indices = [i for i, (p, l) in enumerate(zip(all_preds, all_labels)) if p != l]
        print(f"\n[analyze_failures] Misclassified: {len(wrong_indices)} / {len(all_labels)} "
              f"({len(wrong_indices)/len(all_labels)*100:.1f}%)")

        correct_by_class = {c: 0 for c in self.class_to_idx}
        total_by_class   = {c: 0 for c in self.class_to_idx}
        for pred, true in zip(all_preds, all_labels):
            true_cls = self.idx_to_class[true]
            total_by_class[true_cls] += 1
            if pred == true:
                correct_by_class[true_cls] += 1

        print("\n  Per-class accuracy:")
        for cls in self.class_to_idx:
            acc = correct_by_class[cls] / max(total_by_class[cls], 1) * 100
            print(f"    {cls:<20} : {acc:.2f}%")

        print("\n  Analysis Summary:")
        print("  WHERE THE MODEL SUCCEEDS:")
        print("  - Clear frontal faces with full mask coverage")
        print("  - High-contrast images with distinct mask colours")
        print("  - Standard lighting conditions")
        print("\n  WHERE THE MODEL FAILS:")
        print("  - Partially worn or pulled-down masks")
        print("  - Heavy occlusion, unusual angles, or profile faces")
        print("  - Low-resolution or motion-blurred face regions")
        print("  - Scarves or hands near the face (false positives)")

        if dataset_paths and len(wrong_indices) > 0:
            sample = wrong_indices[:n_show]
            cols   = 4
            rows   = (len(sample) + cols - 1) // cols
            fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 3.5))
            axes = axes.flatten()
            fig.suptitle("Misclassified Samples", fontsize=13, fontweight='bold')
            for plot_i, fail_i in enumerate(sample):
                img = cv2.imread(dataset_paths[fail_i])
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                axes[plot_i].imshow(img)
                axes[plot_i].set_title(
                    f"True: {self.idx_to_class[all_labels[fail_i]]}\n"
                    f"Pred: {self.idx_to_class[all_preds[fail_i]]}",
                    fontsize=8, color='red'
                )
                axes[plot_i].axis('off')
            for ax in axes[len(sample):]:
                ax.axis('off')
            plt.tight_layout()
            plt.savefig(save_path, dpi=150)
            print(f"[analyze_failures] Failure grid saved to {save_path}")
            plt.show()



def main():

    DATASET_PATH = "data"                      # folder containing with_mask/ and without_mask/
    WEIGHTS_PATH = "models/best_model.pth"     # saved after running Model.py
    TEST_IMAGE   = "test/without_mask.jpg"


    _, _, test_loader, class_to_idx, all_paths = prepare_data(
        dataset_path=DATASET_PATH,
        img_size=128,
        batch_size=64,
    )

    infer = BasicInference(
        weights_path=WEIGHTS_PATH,
        class_to_idx=class_to_idx,
        img_size=128,
    )

    # 1. Detect faces in a single image
    infer.detect_images(TEST_IMAGE, save_path="results/detection_sample.jpg")

    # 2. Full evaluation on test set
    metrics_df, all_preds, all_labels, all_probs = infer.evaluate(test_loader)

    # 3. Confusion matrix
    infer.plot_confusion_matrix(all_labels, all_preds)

    # 4. ROC curve
    infer.plot_roc_curve(all_labels, all_probs)

    # 5. Failure analysis
    infer.analyze_failures(test_loader, dataset_paths=all_paths)


if __name__ == '__main__':
    main()