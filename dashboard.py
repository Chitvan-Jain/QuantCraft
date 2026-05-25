"""
Enterprise Edge-Fleet Telemetry Dashboard
==========================================
Team Cyber Paneer | Duality AI Track | Quantcraft Hackathon

Live webcam semantic segmentation with real-time hazard detection,
inference latency tracking, and automated alert logging.

Usage:
    streamlit run dashboard.py

Requirements:
    pip install streamlit opencv-contrib-python-headless torch torchvision numpy pillow
"""

import streamlit as st
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import time
from datetime import datetime
from collections import deque
import os


# ============================================================================
# Configuration
# ============================================================================

N_CLASSES = 10
CLASS_NAMES = [
    "Background", "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes",
    "Ground Clutter", "Logs", "Rocks", "Landscape", "Sky"
]

# Hazard classes (safety-critical)
HAZARD_CLASSES = {6: "Logs", 7: "Rocks"}
HAZARD_PIXEL_THRESHOLD = 500  # Min pixels to trigger alert

# Color palette for segmentation overlay (RGB)
CLASS_COLORS = np.array([
    [0,   0,   0],      # 0: Background     — Black
    [34,  139, 34],     # 1: Trees           — Forest Green
    [0,   255, 127],    # 2: Lush Bushes     — Spring Green
    [189, 183, 107],    # 3: Dry Grass       — Dark Khaki
    [139, 119, 101],    # 4: Dry Bushes      — Peach Puff 4
    [160, 82,  45],     # 5: Ground Clutter  — Sienna
    [255, 69,  0],      # 6: Logs            — Red-Orange (HAZARD)
    [255, 0,   0],      # 7: Rocks           — Red (HAZARD)
    [210, 180, 140],    # 8: Landscape       — Tan
    [135, 206, 235],    # 9: Sky             — Sky Blue
], dtype=np.uint8)


# ============================================================================
# Model Architecture (must match training)
# ============================================================================

class SegmentationHeadConvNeXt(nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Dropout2d(p=0.1)
        )

        self.block1 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=7, padding=3, groups=128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=1),
            nn.GELU(),
            nn.Dropout2d(p=0.1)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=7, padding=3, groups=128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=1),
            nn.GELU(),
            nn.Dropout2d(p=0.1)
        )

        self.classifier = nn.Conv2d(128, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block1(x) + x
        x = self.block2(x) + x
        return self.classifier(x)


# ============================================================================
# Model Loading (cached across Streamlit reruns)
# ============================================================================

@st.cache_resource
def load_models(model_path, device_str):
    """Load DINOv2 backbone + trained segmentation head."""
    device = torch.device(device_str)

    # Load DINOv2 backbone (local)
    backbone = torch.hub.load(
        repo_or_dir=r"D:/coding/hackathon/facebookresearch/dinov2",
        model="dinov2_vits14",
        source='local'
    )
    backbone.eval()
    backbone.to(device)

    # Image dimensions (must match training)
    w = int(((960 / 2) // 14) * 14)   # 476
    h = int(((540 / 2) // 14) * 14)   # 266

    # Probe embedding dimension
    dummy = torch.randn(1, 3, h, w).to(device)
    with torch.no_grad():
        tokens = backbone.forward_features(dummy)["x_norm_patchtokens"]
    n_embed = tokens.shape[2]

    # Load segmentation head
    head = SegmentationHeadConvNeXt(
        in_channels=n_embed,
        out_channels=N_CLASSES,
        tokenW=w // 14,
        tokenH=h // 14
    )

    if os.path.exists(model_path):
        head.load_state_dict(torch.load(model_path, map_location=device))
        st.sidebar.success(f"✅ Loaded: {os.path.basename(model_path)}")
    else:
        st.sidebar.warning(f"⚠️ Weights not found at {model_path}. Using random init.")

    head.eval()
    head.to(device)

    # CUDA warmup
    if device.type == 'cuda':
        with torch.no_grad(), torch.cuda.amp.autocast():
            _ = head(backbone.forward_features(dummy)["x_norm_patchtokens"])
        torch.cuda.synchronize()

    return backbone, head, device, (h, w)


# ============================================================================
# Inference
# ============================================================================

def run_inference(frame_rgb, backbone, head, device, img_size):
    """Run segmentation on a single frame. Returns mask + latency_ms."""
    h, w = img_size

    # Preprocess
    transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    img_pil = Image.fromarray(frame_rgb)
    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    # Timed inference
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
        tokens = backbone.forward_features(img_tensor)["x_norm_patchtokens"]
        logits = head(tokens)
        pred = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)

    if device.type == 'cuda':
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    latency_ms = (t1 - t0) * 1000
    mask = torch.argmax(pred, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    return mask, latency_ms


def colorize_mask(mask):
    """Convert class-ID mask to RGB color image."""
    h, w = mask.shape
    color = CLASS_COLORS[mask.flatten()].reshape(h, w, 3)
    return color


def overlay_mask(frame_rgb, mask, alpha=0.45):
    """Blend segmentation color mask onto the original frame."""
    # Resize mask to match frame dimensions
    mask_resized = cv2.resize(mask, (frame_rgb.shape[1], frame_rgb.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
    color = colorize_mask(mask_resized)
    blended = cv2.addWeighted(frame_rgb, 1 - alpha, color, alpha, 0)
    return blended


def detect_hazards(mask):
    """Check if hazard classes exceed pixel threshold. Returns list of alerts."""
    alerts = []
    for cls_id, cls_name in HAZARD_CLASSES.items():
        pixel_count = int(np.sum(mask == cls_id))
        if pixel_count > HAZARD_PIXEL_THRESHOLD:
            timestamp = datetime.now().strftime("%H:%M:%S")
            alerts.append(
                f"⚠️ {timestamp} — Class {cls_id} ({cls_name}) Hazard Detected "
                f"({pixel_count:,} px). Initiating Reroute Protocol."
            )
    return alerts


# ============================================================================
# Streamlit UI
# ============================================================================

def main():
    # --- Page config ---
    st.set_page_config(
        page_title="Edge-Fleet Telemetry | Cyber Paneer",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # --- Dark-mode CSS ---
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

        .stApp {
            background-color: #0a0e17;
            color: #e0e6ed;
            font-family: 'Inter', sans-serif;
        }
        header[data-testid="stHeader"] { background-color: #0a0e17; }
        section[data-testid="stSidebar"] {
            background-color: #111827;
            border-right: 1px solid #1e293b;
        }
        .metric-card {
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            margin: 4px 0;
        }
        .metric-value {
            font-size: 2.4rem;
            font-weight: 700;
            background: linear-gradient(90deg, #38bdf8, #818cf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .metric-label {
            font-size: 0.85rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            margin-top: 4px;
        }
        .status-pass {
            color: #22c55e;
            font-weight: 700;
            font-size: 1.3rem;
        }
        .status-fail {
            color: #ef4444;
            font-weight: 700;
            font-size: 1.3rem;
        }
        .hazard-log {
            background-color: #1a1a2e;
            border: 1px solid #e11d48;
            border-radius: 8px;
            padding: 12px 16px;
            font-family: 'Courier New', monospace;
            font-size: 0.82rem;
            color: #fca5a5;
            max-height: 220px;
            overflow-y: auto;
            line-height: 1.7;
        }
        .dashboard-title {
            font-size: 1.6rem;
            font-weight: 700;
            background: linear-gradient(90deg, #38bdf8, #a78bfa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0;
        }
        .dashboard-subtitle {
            font-size: 0.8rem;
            color: #64748b;
            letter-spacing: 2px;
            text-transform: uppercase;
        }
    </style>
    """, unsafe_allow_html=True)

    # --- Header ---
    st.markdown('<p class="dashboard-title">🛰️ Enterprise Edge-Fleet Telemetry Dashboard</p>', unsafe_allow_html=True)
    st.markdown('<p class="dashboard-subtitle">Team Cyber Paneer • Duality AI Track • Real-Time Semantic Segmentation</p>', unsafe_allow_html=True)
    st.markdown("---")

    # --- Sidebar config ---
    st.sidebar.markdown("### ⚙️ Configuration")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_model = os.path.join(script_dir, "best_segmentation_head.pth")

    model_path = st.sidebar.text_input("Model Weights Path", value=default_model)
    camera_idx = st.sidebar.number_input("Camera Index", value=0, min_value=0, max_value=10, step=1)
    overlay_alpha = st.sidebar.slider("Overlay Opacity", 0.0, 1.0, 0.45, 0.05)
    hazard_threshold = st.sidebar.slider("Hazard Pixel Threshold", 100, 5000, 500, 100)
    global HAZARD_PIXEL_THRESHOLD
    HAZARD_PIXEL_THRESHOLD = hazard_threshold

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    st.sidebar.markdown(f"**Device:** `{device_str.upper()}`")
    st.sidebar.markdown(f"**Classes:** `{N_CLASSES}`")

    # --- Legend ---
    st.sidebar.markdown("### 🎨 Class Legend")
    for i, name in enumerate(CLASS_NAMES):
        color = CLASS_COLORS[i]
        hex_color = f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}"
        marker = " 🔴" if i in HAZARD_CLASSES else ""
        st.sidebar.markdown(
            f'<span style="color:{hex_color}; font-size:1.1rem;">●</span> '
            f'**{i}** — {name}{marker}',
            unsafe_allow_html=True
        )

    # --- Load models ---
    with st.spinner("Loading DINOv2 backbone + segmentation head..."):
        backbone, head, device, img_size = load_models(model_path, device_str)

    # --- Layout ---
    col_feed, col_telemetry = st.columns([3, 1])

    with col_feed:
        st.markdown("#### 📹 Live Segmentation Feed")
        frame_placeholder = st.empty()

    with col_telemetry:
        st.markdown("#### 📊 Hardware Telemetry")
        latency_placeholder = st.empty()
        fps_placeholder = st.empty()
        status_placeholder = st.empty()
        st.markdown("---")
        st.markdown("#### 🔎 Frame Stats")
        class_dist_placeholder = st.empty()

    st.markdown("---")
    st.markdown("#### 🚨 Automated Hazard Log")
    hazard_placeholder = st.empty()

    # --- Run button ---
    run_col1, run_col2, _ = st.columns([1, 1, 4])
    with run_col1:
        start = st.button("▶ Start Stream", type="primary", use_container_width=True)
    with run_col2:
        stop = st.button("⏹ Stop Stream", use_container_width=True)

    if start:
        # Open camera
        cap = cv2.VideoCapture(int(camera_idx))
        if not cap.isOpened():
            st.error(f"❌ Cannot open camera index {camera_idx}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

        hazard_log = deque(maxlen=50)
        latency_history = deque(maxlen=60)

        st.sidebar.success("🟢 Stream Active")

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                st.warning("⚠️ Camera frame dropped")
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # Run inference
            mask, latency_ms = run_inference(frame_rgb, backbone, head, device, img_size)
            latency_history.append(latency_ms)

            # Create overlay
            blended = overlay_mask(frame_rgb, mask, alpha=overlay_alpha)

            # Display frame
            frame_placeholder.image(blended, channels="RGB", use_container_width=True)

            # Telemetry
            avg_latency = np.mean(list(latency_history))
            fps = 1000.0 / avg_latency if avg_latency > 0 else 0
            passed = avg_latency < 50

            latency_placeholder.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{latency_ms:.1f} ms</div>'
                f'<div class="metric-label">Inference Latency</div>'
                f'</div>', unsafe_allow_html=True
            )
            fps_placeholder.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{fps:.1f}</div>'
                f'<div class="metric-label">Throughput (FPS)</div>'
                f'</div>', unsafe_allow_html=True
            )
            status_class = "status-pass" if passed else "status-fail"
            status_text = "✅ PASS" if passed else "❌ FAIL"
            status_placeholder.markdown(
                f'<div class="metric-card">'
                f'<div class="{status_class}">{status_text}</div>'
                f'<div class="metric-label">&lt;50ms Constraint</div>'
                f'</div>', unsafe_allow_html=True
            )

            # Class distribution bar
            unique, counts = np.unique(mask, return_counts=True)
            total_px = mask.size
            dist_lines = []
            for cls_id, cnt in sorted(zip(unique, counts), key=lambda x: -x[1]):
                pct = cnt / total_px * 100
                name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"Unknown({cls_id})"
                bar_len = int(pct / 5)
                dist_lines.append(f"`{cls_id:2d}` {name:15s} {'█' * bar_len} {pct:.1f}%")
            class_dist_placeholder.code("\n".join(dist_lines[:6]), language=None)

            # Hazard detection
            alerts = detect_hazards(mask)
            for alert in alerts:
                hazard_log.appendleft(alert)

            if hazard_log:
                log_html = "<br>".join(list(hazard_log))
                hazard_placeholder.markdown(
                    f'<div class="hazard-log">{log_html}</div>',
                    unsafe_allow_html=True
                )
            else:
                hazard_placeholder.markdown(
                    '<div class="hazard-log" style="border-color: #22c55e; color: #86efac;">'
                    '✅ No hazards detected. All zones clear.</div>',
                    unsafe_allow_html=True
                )

            # Check stop (Streamlit reruns on button press)
            if stop:
                break

            time.sleep(0.01)  # Yield to Streamlit event loop

        cap.release()
        st.sidebar.info("🔴 Stream Stopped")


if __name__ == "__main__":
    main()
