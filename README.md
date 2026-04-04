# IWMI Face Mask Detection — MaskNet

A custom-built convolutional neural network that classifies faces as **masked** or **unmasked**, deployed as an interactive web application. Built for the International Water Management Institute (IWMI) Data Science Internship Assessment.

---

## Results

| Metric            | Value   |
|-------------------|---------|
| Best Val Accuracy | 97.53%  |
| Best Epoch        | 16 / 30 |
| Final Train Acc   | 97.35%  |
| Early Stop Epoch  | 23      |
| Total Parameters  | 1,306,850 |

---

## Project Structure

```
Sanuli-Dhanuge-iwmi-assessment/
├── README.md
├── requirements.txt
├── src/
│   ├── Preprocessing.py       # Task 1 — data loading, splits, augmentation
│   ├── Model.py               # Task 2 — MaskNet architecture and training
│   └── Inference.py           # Task 3 — evaluation, detection, metrics
├── app/
│   └── streamlit_app.py       # Task 4 — Streamlit web application
├── models/
│   └── best_model.pth         # Saved model weights (best val accuracy)
└── results/
    ├── training_curves.png
    └── confusion_matrix.png
```

---

## Dataset

- **Source:** Provided via Google Drive (IWMI assessment link)
- **Classes:** `with_mask` / `without_mask`
- **Total images:** 7,553
- **Split:** 70% train / 15% val / 15% test
- **Train:** 5,287 | **Val:** 1,132 | **Test:** 1,134

Place the extracted dataset folder inside the project root and name it `data/`:

```
data/
├── with_mask/
│   ├── image1.jpg
│   └── ...
└── without_mask/
    ├── image1.jpg
    └── ...
```

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/sanuli2008/Sanuli-Dhanuge-iwmi-assessment.git
cd Sanuli-Dhanuge-iwmi-assessment
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## How to Run

### Task 1 — Preprocessing

Loads the dataset, applies transforms, and creates DataLoaders. Run this to verify your dataset is set up correctly.

```bash
python src/Preprocessing.py
```

Expected output:
```
[import_dataset] Classes found: {'with_mask': 0, 'without_mask': 1}
[import_dataset] Total images found: 7553
[build_dataloaders] Train batches: 166 | Val batches: 36 | Test batches: 36
```

### Task 2 — Training

Trains MaskNet from scratch. Before running, open `src/Model.py` and set `DATASET_PATH` to your dataset folder path.

```bash
python src/Model.py
```

Training logs are printed per epoch. The best model weights are saved automatically to `models/best_model.pth`. Training curves are saved to `results/training_curves.png`.

> Recommended: Run on Google Colab with GPU for faster training (~46s/epoch vs several minutes on CPU).

### Task 3 — Evaluation and Inference

Runs the trained model on the test set and produces metrics, confusion matrix, ROC curve, and failure analysis. Before running, verify `WEIGHTS_PATH` and `DATASET_PATH` in `src/Inference.py`.

```bash
python src/Inference.py
```

Outputs saved to `results/`:
- `confusion_matrix.png`
- `roc_curve.png`
- `failure_analysis.png`
- `detection_sample.jpg`

### Task 4 — Streamlit App

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser. Update the model weights path in the sidebar if needed.

---

## Architecture — MaskNet

Custom CNN built from scratch. No pretrained models used.

```
Input (3 x 128 x 128)
     |
ConvBlock 1: Conv(3->32) -> BN -> ReLU -> Conv(32->32) -> BN -> ReLU -> MaxPool -> Dropout(0.15)
     |
ConvBlock 2: Conv(32->64) -> BN -> ReLU -> Conv(64->64) -> BN -> ReLU -> MaxPool -> Dropout(0.20)
     |
ConvBlock 3: Conv(64->128) -> BN -> ReLU -> Conv(128->128) -> BN -> ReLU -> MaxPool -> Dropout(0.25)
     |
ConvBlock 4: Conv(128->256) -> BN -> ReLU -> Conv(256->256) -> BN -> ReLU -> MaxPool -> Dropout(0.30)
     |
Global Average Pooling  ->  (256,)
     |
FC(256->512) -> BN -> ReLU -> Dropout(0.5) -> FC(512->2)
     |
Output (2 classes)
```

**Training configuration:**

| Setting        | Value                        |
|----------------|------------------------------|
| Optimizer      | AdamW (weight decay = 1e-4)  |
| Learning rate  | 1e-3 (cosine annealing)      |
| Loss function  | CrossEntropyLoss (smoothing=0.1) |
| Batch size     | 64                           |
| Max epochs     | 30 (early stopping patience=7) |
| Image size     | 128 x 128                    |

---

## Performance Metrics

Evaluated on the held-out test set (1,134 images) after training:

- **Accuracy:** reported after running `Inference.py`
- **Precision / Recall / F1:** per-class breakdown printed to console
- **ROC-AUC score:** saved to `results/roc_curve.png`
- **Confusion matrix:** saved to `results/confusion_matrix.png`

---

## Deployment

The app is deployed on Streamlit Community Cloud.

**Live URL:** `https://your-app-url.streamlit.app`

To deploy your own instance:
1. Push this repository to GitHub (public)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo and set the main file to `app/streamlit_app.py`
4. Click Deploy

---

## Dependencies

All dependencies are listed in `requirements.txt`. Key libraries:

- `torch` / `torchvision` — model training and inference
- `opencv-python` — Haar cascade face detection
- `streamlit` — web application
- `scikit-learn` — evaluation metrics
- `matplotlib` / `seaborn` — visualisation
- `Pillow` — image handling

---

## Notes

- Set `num_workers=0` in DataLoaders when running on Windows to avoid multiprocessing errors
- The model weights file (`best_model.pth`) must be present for inference and the Streamlit app to work
- All result plots are saved automatically to the `results/` folder during training and evaluation
