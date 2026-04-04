import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import streamlit as st
import matplotlib.pyplot as plt


# Page config

st.set_page_config(
    page_title="MaskNet | IWMI Face Mask Detector",
    page_icon=":shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,wght@0,300;0,600;1,300&family=DM+Mono:wght@400;500&family=Nunito:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Nunito', sans-serif;
}
.stApp {
    background-color: #faf6f1;
    color: #3d2c2c;
}
.main-header {
    font-family: 'Fraunces', serif;
    font-size: 3rem;
    font-weight: 600;
    color: #c0533a;
    letter-spacing: -1.5px;
    line-height: 1;
    margin-bottom: 2px;
}
.main-header span {
    font-style: italic;
    color: #7a9e7e;
}
.sub-header {
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    color: #b09a8a;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 6px;
    margin-bottom: 20px;
}
.section-label {
    font-family: 'Fraunces', serif;
    font-size: 1.3rem;
    font-weight: 300;
    color: #5c3d2e;
    margin-bottom: 8px;
}
.badge-mask {
    display: inline-block;
    background: #eaf3eb;
    border: 2px solid #7a9e7e;
    color: #3e6b42;
    border-radius: 30px;
    padding: 7px 20px;
    font-family: 'DM Mono', monospace;
    font-size: 0.88rem;
    font-weight: 500;
    letter-spacing: 0.5px;
}
.badge-nomask {
    display: inline-block;
    background: #fbeee9;
    border: 2px solid #c0533a;
    color: #c0533a;
    border-radius: 30px;
    padding: 7px 20px;
    font-family: 'DM Mono', monospace;
    font-size: 0.88rem;
    font-weight: 500;
    letter-spacing: 0.5px;
}
.metric-card {
    background: #ffffff;
    border: 1.5px solid #e8ddd5;
    border-radius: 16px;
    padding: 20px 16px;
    text-align: center;
    box-shadow: 0 2px 12px rgba(192,83,58,0.06);
}
.metric-value {
    font-family: 'Fraunces', serif;
    font-size: 2.2rem;
    font-weight: 600;
    color: #c0533a;
    line-height: 1;
}
.metric-value-green {
    font-family: 'Fraunces', serif;
    font-size: 2.2rem;
    font-weight: 600;
    color: #7a9e7e;
    line-height: 1;
}
.metric-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #b09a8a;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 6px;
}
.result-stat {
    background: #ffffff;
    border: 1.5px solid #e8ddd5;
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 8px;
    font-family: 'DM Mono', monospace;
    font-size: 0.82rem;
    color: #5c3d2e;
}
.result-stat-value {
    font-family: 'Fraunces', serif;
    font-size: 1.4rem;
    font-weight: 600;
    color: #c0533a;
}
.info-box {
    background: #fff8f4;
    border-left: 4px solid #c0533a;
    border-radius: 0 12px 12px 0;
    padding: 14px 18px;
    margin-bottom: 12px;
    font-size: 0.92rem;
    color: #5c3d2e;
}
.upload-zone {
    background: #ffffff;
    border: 2px dashed #e0cfc5;
    border-radius: 16px;
    padding: 48px 32px;
    text-align: center;
    color: #b09a8a;
}
section[data-testid="stSidebar"] {
    background-color: #f4ede6;
    border-right: 1.5px solid #e8ddd5;
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    font-family: 'Fraunces', serif;
    color: #c0533a;
    font-weight: 600;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] li {
    font-size: 0.88rem;
    color: #5c3d2e;
}
hr { border-color: #e8ddd5 !important; }
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# Model architecture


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


# Cached helpers


@st.cache_resource
def load_model(weights_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = MaskNet(num_classes=2).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model, device


@st.cache_resource
def load_cascade():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(cascade_path)


def get_transform(img_size: int = 128):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                              [0.229, 0.224, 0.225]),
    ])



# Inference


CLASS_NAMES     = {0: 'with_mask',   1: 'without_mask'}
CLASS_LABELS    = {0: 'Mask On',     1: 'No Mask'}
CLASS_COLORS_CV = {
    'with_mask':    (122, 158, 126),
    'without_mask': (192, 83,  58),
}


def run_inference(pil_img, model, device, cascade, img_size=128):
    tf      = get_transform(img_size)
    img_rgb = np.array(pil_img.convert('RGB'))
    gray    = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    faces     = cascade.detectMultiScale(gray, scaleFactor=1.1,
                                         minNeighbors=5, minSize=(40, 40))
    annotated = img_rgb.copy()
    results   = []

    if len(faces) == 0:
        faces = [(0, 0, img_rgb.shape[1], img_rgb.shape[0])]

    for (x, y, w, h) in faces:
        roi    = img_rgb[y:y+h, x:x+w]
        tensor = tf(Image.fromarray(roi)).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        pred_idx   = int(np.argmax(probs))
        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx]) * 100
        color      = CLASS_COLORS_CV[pred_class]

        cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 3)
        label = f"{CLASS_LABELS[pred_idx]}  {confidence:.1f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
        cv2.rectangle(annotated, (x, max(y-34, 0)),
                      (x+tw+12, max(y, 34)), color, -1)
        cv2.putText(annotated, label, (x+6, max(y-9, 22)),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

        results.append({
            'bbox':       (x, y, w, h),
            'class':      pred_class,
            'label':      CLASS_LABELS[pred_idx],
            'confidence': confidence,
            'probs':      {CLASS_NAMES[i]: float(probs[i]) for i in range(len(probs))},
        })

    return annotated, results


def make_bar_chart(probs: dict):
    labels      = list(probs.keys())
    values      = [v * 100 for v in probs.values()]
    colors      = ['#7a9e7e' if 'with_mask' in l else '#c0533a' for l in labels]
    nice_labels = ['With Mask', 'Without Mask']

    fig, ax = plt.subplots(figsize=(5, 2))
    ax.set_facecolor('#faf6f1')
    fig.patch.set_facecolor('#faf6f1')

    bars = ax.barh(nice_labels, values, color=colors,
                   height=0.45, edgecolor='none')
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 1.5,
                bar.get_y() + bar.get_height() / 2,
                f'{val:.1f}%', va='center', color='#5c3d2e',
                fontsize=10, fontfamily='monospace', fontweight='bold')

    ax.set_xlim(0, 120)
    ax.set_xlabel('Confidence (%)', color='#b09a8a', fontsize=9)
    ax.tick_params(colors='#5c3d2e', labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor('#e8ddd5')
    plt.tight_layout(pad=0.4)
    return fig


# Sidebar


with st.sidebar:
    st.markdown("## MaskNet")
    st.markdown("*IWMI Face Mask Detector*")
    st.markdown("---")

    st.markdown("### Model Weights")
    weights_path = st.text_input(
        "Path to best_model.pth",
        value="models/best_model.pth",
        help="Relative or absolute path to your trained model weights"
    )

    st.markdown("---")
    st.markdown("### Architecture")
    st.markdown("""
| Layer       | Details                   |
|-------------|--------------------------|
| Input       | 3 x 128 x 128            |
| ConvBlock 1 | 3->32, Pool, Drop 0.15   |
| ConvBlock 2 | 32->64, Pool, Drop 0.20  |
| ConvBlock 3 | 64->128, Pool, Drop 0.25 |
| ConvBlock 4 | 128->256, Pool, Drop 0.30|
| GAP         | 256-dim vector           |
| FC Head     | 256 -> 512 -> 2          |
| Parameters  | 1,306,850                |
""")

    st.markdown("---")
    st.markdown("### Training Config")
    st.markdown("""
- **Optimizer:** AdamW (lr = 1e-3)
- **Scheduler:** CosineAnnealingLR
- **Loss:** CrossEntropy + label smoothing 0.1
- **Epochs:** 23 (early stopped at 23/30)
- **Augmentation:** Flip, Rotation, ColorJitter
""")

    st.markdown("---")
    st.markdown("### Training Results")
    st.markdown("""
| Metric              | Value     |
|---------------------|-----------|
| Best Val Accuracy   | 97.53%    |
| Best Epoch          | 16        |
| Final Train Acc     | 97.35%    |
| Final Val Loss      | 0.2485    |
| Early Stop Epoch    | 23        |
""")

    st.markdown("---")
    st.markdown("### Dataset")
    st.markdown("""
- **Classes:** with_mask / without_mask
- **Total Images:** 7,553
- **Train / Val / Test:** 70 / 15 / 15
- **Train samples:** 5,287
- **Val samples:** 1,132
- **Test samples:** 1,134
""")

    st.markdown("---")
    st.caption("IWMI Data Science Internship Assessment")


# Main UI


st.markdown(
    '<p class="main-header">Mask<span>Net</span></p>',
    unsafe_allow_html=True
)
st.markdown(
    '<p class="sub-header">IWMI  |  Face Mask Detection  | CNN from Scratch</p>',
    unsafe_allow_html=True
)
st.markdown("---")

# Load model
model_loaded = False
if os.path.exists(weights_path):
    try:
        model, device = load_model(weights_path)
        cascade       = load_cascade()
        model_loaded  = True
        st.success(
            f"Model loaded successfully — device: {str(device).upper()}"
        )
    except Exception as e:
        st.error(f"Failed to load model: {e}")
else:
    st.markdown(
        '<div class="info-box">Model weights not found. '
        'Train the model first using Model.py, '
        'then update the path in the sidebar.</div>',
        unsafe_allow_html=True
    )

st.markdown('<p class="section-label">Upload a face image</p>',
            unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Supported formats: JPG, JPEG, PNG",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

# ── Results ──
if uploaded and model_loaded:
    pil_img = Image.open(uploaded).convert('RGB')
    st.markdown("---")

    col_img, col_result = st.columns([1.3, 1], gap="large")

    with col_img:
        st.markdown('<p class="section-label">Detection Result</p>',
                    unsafe_allow_html=True)
        with st.spinner("Analysing image..."):
            annotated, results = run_inference(pil_img, model, device, cascade)
        st.image(annotated, width='stretch', clamp=True)

    with col_result:
        st.markdown('<p class="section-label">Predictions</p>',
                    unsafe_allow_html=True)

        if not results:
            st.info("No faces detected in this image.")
        else:
            for i, r in enumerate(results):
                if len(results) > 1:
                    st.markdown(f"**Face {i+1}**")

                if r['class'] == 'with_mask':
                    st.markdown('<span class="badge-mask">Mask On</span>',
                                unsafe_allow_html=True)
                else:
                    st.markdown('<span class="badge-nomask">No Mask</span>',
                                unsafe_allow_html=True)

                st.markdown(f"**Confidence:** `{r['confidence']:.1f}%`")
                st.progress(int(r['confidence']))
                st.markdown("**Class Probabilities**")
                fig = make_bar_chart(r['probs'])
                st.pyplot(fig, width='stretch')
                plt.close(fig)

                if i < len(results) - 1:
                    st.markdown("---")

    # Summary metrics
    st.markdown("---")
    st.markdown('<p class="section-label">Summary</p>', unsafe_allow_html=True)

    n_faces  = len(results)
    n_mask   = sum(1 for r in results if r['class'] == 'with_mask')
    n_nomask = n_faces - n_mask
    avg_conf = np.mean([r['confidence'] for r in results]) if results else 0

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{n_faces}</div>'
            f'<div class="metric-label">Faces Detected</div></div>',
            unsafe_allow_html=True)
    with m2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value-green">{n_mask}</div>'
            f'<div class="metric-label">Mask On</div></div>',
            unsafe_allow_html=True)
    with m3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{n_nomask}</div>'
            f'<div class="metric-label">No Mask</div></div>',
            unsafe_allow_html=True)
    with m4:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{avg_conf:.1f}%</div>'
            f'<div class="metric-label">Avg Confidence</div></div>',
            unsafe_allow_html=True)

elif uploaded and not model_loaded:
    st.error("Please provide valid model weights in the sidebar before uploading.")

else:
    st.markdown("""
    <div class="upload-zone">
        <h3 style="font-family:'Fraunces',serif; color:#c0533a;
                   font-weight:300; font-size:1.6rem;">
            Drop an image to get started
        </h3>
        <p style="font-family:'Nunito',sans-serif; color:#b09a8a; margin-top:8px;">
            Upload a .jpg, .jpeg or .png photo of a person.<br>
            MaskNet will detect every face and classify it as
            <b style="color:#7a9e7e;">Mask On</b> or
            <b style="color:#c0533a;">No Mask</b>.
        </p>
    </div>
    """, unsafe_allow_html=True)