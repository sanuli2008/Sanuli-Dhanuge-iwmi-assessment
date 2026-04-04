import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import tempfile


# Page config — must be first Streamlit call
st.set_page_config(
    page_title="MaskNet | IWMI Face Mask Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Dark background */
.stApp {
    background-color: #0d1117;
    color: #e6edf3;
}

/* Header */
.main-header {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    color: #58a6ff;
    letter-spacing: -1px;
    margin-bottom: 0px;
}
.sub-header {
    font-family: 'DM Sans', sans-serif;
    font-size: 1rem;
    color: #8b949e;
    margin-top: 4px;
    margin-bottom: 24px;
}

/* Cards */
.metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
}
.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: #58a6ff;
}
.metric-label {
    font-size: 0.8rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
}

/* Result badge */
.badge-mask {
    display: inline-block;
    background: #1a3a2a;
    border: 1.5px solid #3fb950;
    color: #3fb950;
    border-radius: 20px;
    padding: 6px 18px;
    font-family: 'Space Mono', monospace;
    font-size: 0.95rem;
    font-weight: 700;
    letter-spacing: 0.5px;
}
.badge-nomask {
    display: inline-block;
    background: #3a1a1a;
    border: 1.5px solid #f85149;
    color: #f85149;
    border-radius: 20px;
    padding: 6px 18px;
    font-family: 'Space Mono', monospace;
    font-size: 0.95rem;
    font-weight: 700;
    letter-spacing: 0.5px;
}

/* Confidence bar */
.conf-bar-bg {
    background: #21262d;
    border-radius: 8px;
    height: 10px;
    width: 100%;
    margin-top: 6px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #161b22;
    border-right: 1px solid #30363d;
    color: #cdd9e5;
}
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown div,
section[data-testid="stSidebar"] .stText {
    color: #cdd9e5;
}
section[data-testid="stSidebar"] .stMarkdown h2 {
    font-family: 'Space Mono', monospace;
    font-size: 1rem;
}

/* Upload area */
.upload-zone {
    border: 2px dashed #30363d;
    border-radius: 12px;
    padding: 32px;
    text-align: center;
    color: #8b949e;
    margin-bottom: 16px;
}

/* Divider */
hr { border-color: #21262d; }

/* Hide default streamlit elements */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Model architecture (must match training)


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
    """Load MaskNet weights once and cache across reruns."""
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


# Inference logic


CLASS_NAMES  = {0: 'with_mask', 1: 'without_mask'}
CLASS_LABELS = {0: 'Mask On ', 1: 'No Mask '}
CLASS_COLORS_CV = {
    'with_mask':    (63, 185, 80),
    'without_mask': (248, 81, 73),
}

def run_inference(pil_img: Image.Image, model, device, cascade, img_size: int = 128):
    """
    Detect faces via Haar cascade, classify each with MaskNet.
    Returns annotated RGB numpy array + list of result dicts.
    """
    tf      = get_transform(img_size)
    img_rgb = np.array(pil_img.convert('RGB'))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    faces = cascade.detectMultiScale(gray, scaleFactor=1.1,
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
        cv2.rectangle(annotated, (x, max(y-32, 0)), (x+tw+10, max(y, 32)), color, -1)
        cv2.putText(annotated, label, (x+5, max(y-8, 22)),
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
    """Dark-themed horizontal bar chart for top predictions."""
    labels = list(probs.keys())
    values = [v * 100 for v in probs.values()]
    colors = ['#3fb950' if 'with_mask' in l else '#f85149' for l in labels]

    fig, ax = plt.subplots(figsize=(5, 2.2))
    fig.patch.set_facecolor('#161b22')
    ax.set_facecolor('#161b22')

    bars = ax.barh(labels, values, color=colors, height=0.5, edgecolor='none')
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f'{val:.1f}%', va='center', color='#e6edf3',
                fontsize=10, fontfamily='monospace')

    ax.set_xlim(0, 115)
    ax.set_xlabel('Confidence (%)', color="#d1d3d6", fontsize=9)
    ax.tick_params(colors='#e6edf3', labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')
    ax.xaxis.label.set_color('#e6edf3')
    plt.tight_layout(pad=0.5)
    return fig


# Sidebar


with st.sidebar:
    st.markdown("## MaskNet")
    st.markdown("---")

    st.markdown("### Model Weights")
    weights_path = st.text_input(
        "Path to best_model.pth",
        value="models/best_model.pth",
        help="Relative or absolute path to your trained model weights"
    )

    st.markdown("---")
    st.markdown("### Architecture Summary")

    arch_info = """
| Layer         | Details                        |
|---------------|--------------------------------|
| Input         | 3 x 128 x 128                  |
| ConvBlock 1   | 3->32, MaxPool, Dropout 0.15   |
| ConvBlock 2   | 32->64, MaxPool, Dropout 0.20  |
| ConvBlock 3   | 64->128, MaxPool, Dropout 0.25 |
| ConvBlock 4   | 128->256, MaxPool, Dropout 0.30|
| GAP           | 256-dim vector                 |
| FC Head       | 256->512->2                    |
| Parameters    | 1,306,850                      |
"""
    st.markdown(arch_info)

    st.markdown("---")
    st.markdown("### Training Config")
    st.markdown("""
- **Optimizer:** AdamW (lr=1e-3)
- **Scheduler:** CosineAnnealingLR
- **Loss:** CrossEntropy + label smoothing
- **Epochs:** 30 (early stopping)
- **Augmentation:** Flip, Rotation, ColorJitter
""")

    st.markdown("---")
    st.markdown("### Dataset")
    st.markdown("""
- **Classes:** with_mask / without_mask  
- **Total images:** 7,553  
- **Split:** 70 / 15 / 15  
""")

    st.markdown("---")
    st.caption("IWMI Data Science Internship Assessment")


# Main UI


st.markdown('<p class="main-header">MaskNet</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">IWMI · Face Mask Detection · Custom CNN from Scratch</p>',
            unsafe_allow_html=True)
st.markdown("---")

# Load model
model_loaded = False
if os.path.exists(weights_path):
    try:
        model, device = load_model(weights_path)
        cascade       = load_cascade()
        model_loaded  = True
        st.success(f"Model loaded — running on **{str(device).upper()}**")
    except Exception as e:
        st.error(f"Could not load model: {e}")
else:
    st.warning(
        f"Model weights not found at `{weights_path}`. "
        "Train the model first using `Model.py`, then update the path in the sidebar."
    )

st.markdown("### Upload an Image")
uploaded = st.file_uploader(
    "Supported formats: JPG, JPEG, PNG",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

if uploaded and model_loaded:
    pil_img = Image.open(uploaded).convert('RGB')

    st.markdown("---")
    col_img, col_result = st.columns([1.2, 1], gap="large")

    with col_img:
        st.markdown("#### Detection Result")
        with st.spinner("Detecting faces and classifying..."):
            annotated, results = run_inference(pil_img, model, device, cascade)
        st.image(annotated, width='stretch', clamp=True)

    with col_result:
        st.markdown("#### Predictions")

        if not results:
            st.info("No faces detected in this image.")
        else:
            for i, r in enumerate(results):
                st.markdown(f"**Face {i+1}**")

                # Badge
                if r['class'] == 'with_mask':
                    st.markdown(f'<span class="badge-mask">Mask On ✓</span>',
                                unsafe_allow_html=True)
                else:
                    st.markdown(f'<span class="badge-nomask">No Mask ✗</span>',
                                unsafe_allow_html=True)

                # Confidence
                st.markdown(f"**Confidence:** `{r['confidence']:.1f}%`")
                st.progress(int(r['confidence']))

                # Bar chart
                st.markdown("**Class Probabilities:**")
                fig = make_bar_chart(r['probs'])
                st.pyplot(fig, width='stretch')
                plt.close(fig)

                if i < len(results) - 1:
                    st.markdown("---")

    # Summary metrics row
    st.markdown("---")
    st.markdown("#### Summary")
    n_faces   = len(results)
    n_mask    = sum(1 for r in results if r['class'] == 'with_mask')
    n_nomask  = n_faces - n_mask
    avg_conf  = np.mean([r['confidence'] for r in results]) if results else 0

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{n_faces}</div>'
                    f'<div class="metric-label">Faces Detected</div></div>',
                    unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#3fb950">{n_mask}</div>'
                    f'<div class="metric-label">Mask On</div></div>',
                    unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#f85149">{n_nomask}</div>'
                    f'<div class="metric-label">No Mask</div></div>',
                    unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_conf:.1f}%</div>'
                    f'<div class="metric-label">Avg Confidence</div></div>',
                    unsafe_allow_html=True)

elif uploaded and not model_loaded:
    st.error("Please provide valid model weights in the sidebar before uploading an image.")

else:
    # Placeholder when nothing is uploaded
    st.markdown("""
    <div class="upload-zone">
        <h3 style="color:#58a6ff; font-family:'Space Mono',monospace;">Drop an image above</h3>
        <p>Upload a .jpg, .jpeg or .png image of a person's face.<br>
        MaskNet will detect all faces and classify each as <b>Mask On</b> or <b>No Mask</b>.</p>
    </div>
    """, unsafe_allow_html=True)