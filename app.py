"""
Unified Edge Inference Dashboard — app.py
==========================================
Team Cyber Paneer | Duality AI Track | Quantcraft Hackathon

Architecture: Conditional Compute Loop
    Stage 1 (Safety):   MediaPipe Hands → Dead Man's Switch override
    Stage 2 (Perceive): DINOv2 + ConvNeXt segmentation → A* path planning
    Stage 3 (Render):   Alpha-blended overlay + telemetry + hazard log

Input Sources: Simulator Dataset (Virtual Video) or Live Webcam

Usage:
    streamlit run app.py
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
import heapq
from datetime import datetime
from collections import deque
import os
import glob

try:
    import mediapipe as mp
    _mp_hands_module = mp.solutions.hands
    MEDIAPIPE_AVAILABLE = True
except (ImportError, AttributeError):
    MEDIAPIPE_AVAILABLE = False
    _mp_hands_module = None

# ============================================================================
# Configuration
# ============================================================================
N_CLASSES = 10
CLASS_NAMES = [
    "Background", "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes",
    "Ground Clutter", "Logs", "Rocks", "Landscape", "Sky"
]
HAZARD_CLASSES = {6: "Logs", 7: "Rocks"}
HAZARD_PIXEL_THRESHOLD = 500

CLASS_COLORS = np.array([
    [0,   0,   0],      # Background
    [34,  139, 34],     # Trees
    [0,   255, 127],    # Lush Bushes
    [189, 183, 107],    # Dry Grass
    [139, 119, 101],    # Dry Bushes
    [160, 82,  45],     # Ground Clutter
    [255, 69,  0],      # Logs (HAZARD)
    [255, 0,   0],      # Rocks (HAZARD)
    [210, 180, 140],    # Landscape
    [135, 206, 235],    # Sky
], dtype=np.uint8)

TRAVERSAL_COST = {
    0: 5, 1: 8, 2: 6, 3: 2, 4: 4, 5: 3, 6: 255, 7: 255, 8: 1, 9: 255
}

# ============================================================================
# Model Architecture (must match training)
# ============================================================================
class SegmentationHeadConvNeXt(nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=7, padding=3), nn.GELU(), nn.Dropout2d(p=0.1)
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=7, padding=3, groups=128), nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=1), nn.GELU(), nn.Dropout2d(p=0.1)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=7, padding=3, groups=128), nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=1), nn.GELU(), nn.Dropout2d(p=0.1)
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
# Cached Resource Loaders
# ============================================================================
@st.cache_resource
def load_mediapipe():
    if not MEDIAPIPE_AVAILABLE:
        return None
    return _mp_hands_module.Hands(
        static_image_mode=False, max_num_hands=1,
        min_detection_confidence=0.7, min_tracking_confidence=0.5
    )

@st.cache_resource
def load_segmentation_models(model_path, device_str):
    """Load DINOv2 backbone + trained ConvNeXt segmentation head."""
    device = torch.device(device_str)
    backbone = torch.hub.load(
        repo_or_dir=r"D:/Code/Hackathon/dinov2",
        model="dinov2_vits14", source='local'
    )
    backbone.eval()
    backbone.to(device)

    # Image dims must match training: 960/2 rounded to 14-divisible
    w = int(((960 / 2) // 14) * 14)   # 476
    h = int(((540 / 2) // 14) * 14)   # 266

    # Probe embedding dimension
    dummy = torch.randn(1, 3, h, w).to(device)
    with torch.no_grad():
        tokens = backbone.forward_features(dummy)["x_norm_patchtokens"]
    n_embed = tokens.shape[2]

    head = SegmentationHeadConvNeXt(
        in_channels=n_embed, out_channels=N_CLASSES,
        tokenW=w // 14, tokenH=h // 14
    )
    if os.path.exists(model_path):
        head.load_state_dict(torch.load(model_path, map_location=device))
    else:
        st.sidebar.warning(f"Weights not found: {model_path}. Using random init.")
    head.eval()
    head.to(device)

    # CUDA warmup
    if device.type == 'cuda':
        with torch.no_grad(), torch.cuda.amp.autocast():
            _ = head(backbone.forward_features(dummy)["x_norm_patchtokens"])
        torch.cuda.synchronize()

    return backbone, head, device, (h, w)

# ============================================================================
# Inference Functions
# ============================================================================
def detect_hand_override(frame_rgb, hands_model):
    if hands_model is None:
        return False
    results = hands_model.process(frame_rgb)
    return results.multi_hand_landmarks is not None

def morphological_cleanup(pred_mask, kernel_size=5):
    """OpenCV structural cleanup to remove salt-and-pepper noise."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = pred_mask.copy()
    for class_id in range(N_CLASSES):
        binary = (cleaned == class_id).astype(np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        cleaned[binary == 1] = class_id
    return cleaned

def run_segmentation(frame_rgb, backbone, head, device, img_size, use_tta=True, use_morph=True):
    """Run DINOv2 + ConvNeXt segmentation with optional TTA + morphological cleanup."""
    h, w = img_size
    transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    img_pil = Image.fromarray(frame_rgb)
    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
        # Pass 1: Normal
        tokens = backbone.forward_features(img_tensor)["x_norm_patchtokens"]
        logits1 = head(tokens)
        logits1_up = F.interpolate(logits1, size=(h, w), mode="bilinear", align_corners=False)
        probs = F.softmax(logits1_up, dim=1)

        if use_tta:
            # Pass 2: Horizontal flip
            img_flip = torch.flip(img_tensor, dims=[3])
            tokens_flip = backbone.forward_features(img_flip)["x_norm_patchtokens"]
            logits2 = head(tokens_flip)
            logits2_up = F.interpolate(logits2, size=(h, w), mode="bilinear", align_corners=False)
            probs2 = F.softmax(torch.flip(logits2_up, dims=[3]), dim=1)
            probs = (probs + probs2) / 2.0

    if device.type == 'cuda':
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000

    mask = torch.argmax(probs, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    if use_morph:
        mask = morphological_cleanup(mask, kernel_size=5)

    return mask, latency_ms

COST_LOOKUP = np.full(256, 10.0, dtype=np.float32)
for _k, _v in TRAVERSAL_COST.items():
    COST_LOOKUP[_k] = _v
COST_LOOKUP[6] = 10000.0  # Logs
COST_LOOKUP[7] = 10000.0  # Rocks
COST_LOOKUP[9] = 10000.0  # Sky

def compute_cost_grid(mask, grid_scale=8):
    h, w = mask.shape
    gh, gw = h // grid_scale, w // grid_scale
    
    pixel_costs = COST_LOOKUP[mask]
    
    # Crop to perfectly match the grid boundaries
    pixel_costs = pixel_costs[:gh*grid_scale, :gw*grid_scale]
    
    # Fast block average using reshaping
    cost_grid = pixel_costs.reshape(gh, grid_scale, gw, grid_scale).mean(axis=(1, 3))
    return cost_grid, grid_scale

def astar_path(cost_grid, start, max_iterations=400):
    rows, cols = cost_grid.shape
    start = (min(start[0], rows-1), min(start[1], cols-1))
    
    # Center column to gently guide the heuristic
    goal_c = cols // 2
    
    open_set = [(0.0, start[0], start[1])]
    came_from = {}
    g_score = np.full((rows, cols), np.inf, dtype=np.float32)
    g_score[start] = 0.0
    
    directions = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]

    # Track furthest forward progress in case top row is fully blocked
    closest_r = start[0]
    closest_node = start
    
    iterations = 0

    while open_set:
        iterations += 1
        if iterations > max_iterations:
            break
            
        cost, r, c = heapq.heappop(open_set)
        
        # Track forward progress
        if r < closest_r:
            closest_r = r
            closest_node = (r, c)
            
        # Success condition: Reached the top row
        if r == 0:
            closest_node = (r, c)
            break
            
        for dr, dc in directions:
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols:
                cell_cost = cost_grid[nr, nc]
                if cell_cost >= 200: continue
                move_cost = cell_cost * (1.414 if abs(dr)+abs(dc)==2 else 1.0)
                new_g = g_score[r, c] + move_cost
                
                if new_g < g_score[nr, nc]:
                    g_score[nr, nc] = new_g
                    # Heuristic: Progress to top (nr) + slight pull towards the center
                    h = nr * 1.0 + abs(nc - goal_c) * 0.1
                    came_from[(nr, nc)] = (r, c)
                    heapq.heappush(open_set, (new_g+h, nr, nc))
                    
    # Reconstruct best path
    path = [closest_node]
    curr = closest_node
    while curr in came_from:
        curr = came_from[curr]
        path.append(curr)
    return list(reversed(path))

def draw_path_on_frame(frame, path, mask_shape, grid_scale=8, color=(0,255,255), thickness=2):
    if len(path) < 2: return frame
    fh, fw = frame.shape[:2]
    mh, mw = mask_shape
    scale_x = fw / mw
    scale_y = fh / mh
    
    points = [((c + 0.5) * grid_scale, (r + 0.5) * grid_scale) for r, c in path]
    scaled = [(int(x * scale_x), int(y * scale_y)) for x, y in points]
    
    for i in range(len(scaled)-1):
        cv2.line(frame, scaled[i], scaled[i+1], color, thickness, cv2.LINE_AA)
    cv2.circle(frame, scaled[0], 6, (0,255,0), -1, cv2.LINE_AA)
    cv2.circle(frame, scaled[-1], 6, (255,255,0), -1, cv2.LINE_AA)
    return frame

def overlay_mask(frame_rgb, mask, alpha=0.45):
    mask_resized = cv2.resize(mask, (frame_rgb.shape[1], frame_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    color = CLASS_COLORS[mask_resized.flatten()].reshape(frame_rgb.shape[0], frame_rgb.shape[1], 3)
    return cv2.addWeighted(frame_rgb, 1-alpha, color, alpha, 0)

def detect_hazards(mask):
    alerts = []
    for cls_id, cls_name in HAZARD_CLASSES.items():
        pixel_count = int(np.sum(mask == cls_id))
        if pixel_count > HAZARD_PIXEL_THRESHOLD:
            timestamp = datetime.now().strftime("%H:%M:%S")
            alerts.append(f"[{timestamp}] Class {cls_id} ({cls_name}) Hazard Detected ({pixel_count:,} px). Initiating Reroute Protocol.")
    return alerts

# ============================================================================
# Streamlit Dashboard
# ============================================================================
def run_dashboard():
    st.set_page_config(page_title="Edge-Fleet Telemetry | Cyber Paneer", layout="wide", initial_sidebar_state="expanded")

    st.markdown("""
    <style>
        .stApp { background-color: #0a0e17; color: #e0e6ed; }
        header[data-testid="stHeader"] { background-color: #0a0e17; }
        section[data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1e293b; }
        .metric-card { background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); border: 1px solid #334155; border-radius: 12px; padding: 18px; text-align: center; margin: 4px 0; }
        .metric-value { font-size: 2.2rem; font-weight: 700; background: linear-gradient(90deg, #38bdf8, #818cf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .metric-label { font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 1.5px; margin-top: 4px; }
        .status-pass { color: #22c55e; font-weight: 700; font-size: 1.2rem; }
        .status-fail { color: #ef4444; font-weight: 700; font-size: 1.2rem; }
        .status-override { color: #f59e0b; font-weight: 700; font-size: 1.2rem; }
        .hazard-log { background-color: #1a1a2e; border: 1px solid #e11d48; border-radius: 8px; padding: 12px 16px; font-family: 'Courier New', monospace; font-size: 0.8rem; color: #fca5a5; max-height: 200px; overflow-y: auto; line-height: 1.7; }
        .override-banner { background: linear-gradient(90deg, #7f1d1d, #991b1b); border: 2px solid #ef4444; border-radius: 10px; padding: 16px 24px; text-align: center; color: #fef2f2; font-weight: 700; font-size: 1.3rem; animation: pulse 1s ease-in-out infinite alternate; }
        @keyframes pulse { from { opacity: 0.8; } to { opacity: 1.0; } }
        .dashboard-title { font-size: 1.5rem; font-weight: 700; background: linear-gradient(90deg, #38bdf8, #a78bfa); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<p class="dashboard-title">Enterprise Edge-Fleet Telemetry Dashboard</p>', unsafe_allow_html=True)
    st.markdown('Team Cyber Paneer | Duality AI Track | DINOv2 + ConvNeXt Architecture')
    st.markdown("---")

    # --- Sidebar ---
    st.sidebar.markdown("### Configuration")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_model = os.path.join(script_dir, "best_segmentation_head.pth")
    model_path = st.sidebar.text_input("Model Weights", value=default_model)

    input_source = st.sidebar.radio("Input Source", ["Simulator Dataset (Virtual Video)", "Live Webcam"])
    camera_idx = st.sidebar.number_input("Camera Index (if Webcam)", value=0, min_value=0, max_value=10)

    st.sidebar.markdown("### Algorithm Settings")
    use_tta = st.sidebar.checkbox("Test-Time Augmentation (TTA)", value=True)
    use_morph = st.sidebar.checkbox("Morphological Post-Processing", value=True)
    show_path = st.sidebar.checkbox("Show A* Path Overlay", value=True)
    overlay_alpha = st.sidebar.slider("Overlay Opacity", 0.0, 1.0, 0.45, 0.05)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    st.sidebar.markdown(f"**Device:** `{device_str.upper()}`")

    # Class legend
    st.sidebar.markdown("### Class Legend")
    for i, name in enumerate(CLASS_NAMES):
        c = CLASS_COLORS[i]
        hex_c = f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"
        tag = " [HAZARD]" if i in HAZARD_CLASSES else ""
        st.sidebar.markdown(f'<span style="color:{hex_c}; font-size:1.1rem;">&#9679;</span> **{i}** {name}{tag}', unsafe_allow_html=True)

    # --- Load Models ---
    with st.spinner("Loading DINOv2 + ConvNeXt..."):
        hands_model = load_mediapipe()
        if hands_model is None:
            st.sidebar.warning("MediaPipe unavailable — Hand detection disabled")
        else:
            st.sidebar.success("MediaPipe Hands loaded")
        backbone, head, device, img_size = load_segmentation_models(model_path, device_str)

    # --- Layout ---
    col_feed, col_telem = st.columns([3, 1])
    with col_feed:
        st.markdown("#### Live Perception Feed")
        frame_placeholder = st.empty()
        override_placeholder = st.empty()
    with col_telem:
        st.markdown("#### Hardware Telemetry")
        latency_ph = st.empty()
        fps_ph = st.empty()
        status_ph = st.empty()
        mode_ph = st.empty()
        st.markdown("---")
        st.markdown("#### Frame Analysis")
        class_dist_ph = st.empty()

    st.markdown("---")
    st.markdown("#### Automated Hazard & Override Log")
    hazard_ph = st.empty()

    c1, c2, _ = st.columns([1, 1, 4])
    with c1: start = st.button("Start Stream", type="primary", use_container_width=True)
    with c2: stop = st.button("Stop Stream", use_container_width=True)

    if start:
        hazard_log = deque(maxlen=50)
        latency_history = deque(maxlen=60)
        override_count = 0
        latency_ms = 0.0

        def frame_generator():
            if "Simulator Dataset" in input_source:
                img_dir = os.path.join(script_dir,"..", "Offroad_Segmentation_testImages", "Color_Images")
                if not os.path.exists(img_dir):
                    st.error(f"Dataset not found at {img_dir}")
                    return
                images = sorted(glob.glob(os.path.join(img_dir, "*.png")))
                if not images:
                    st.error("No images found in dataset directory.")
                    return
                while True:
                    for img_path in images:
                        yield cv2.imread(img_path)
            else:
                cap = cv2.VideoCapture(int(camera_idx))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
                while cap.isOpened():
                    ret, frame_bgr = cap.read()
                    if not ret: break
                    yield frame_bgr
                cap.release()

        for frame_bgr in frame_generator():
            if frame_bgr is None: break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            if "Simulator Dataset" in input_source:
                time.sleep(0.03)

            # STAGE 1: Dead Man's Switch
            t_s1 = time.perf_counter()
            hand_detected = detect_hand_override(frame_rgb, hands_model)
            s1_ms = (time.perf_counter() - t_s1) * 1000

            if hand_detected:
                override_count += 1
                latency_ms = s1_ms
                latency_history.append(latency_ms)
                cv2.rectangle(frame_rgb, (0,0), (frame_rgb.shape[1]-1, frame_rgb.shape[0]-1), (255,50,50), 8)
                frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
                override_placeholder.markdown('<div class="override-banner">EMERGENCY OVERRIDE — Operator Hand Detected — Vehicle HALTED</div>', unsafe_allow_html=True)
                mode_ph.markdown('<div class="metric-card"><div class="status-override">OVERRIDE</div><div class="metric-label">Compute Mode</div></div>', unsafe_allow_html=True)
                hazard_log.appendleft(f"[{datetime.now().strftime('%H:%M:%S')}] OVERRIDE #{override_count}: Hand detected. Latency: {s1_ms:.1f}ms")
            else:
                override_placeholder.empty()
                # STAGE 2: Perception
                mask, seg_lat = run_segmentation(frame_rgb, backbone, head, device, img_size, use_tta=use_tta, use_morph=use_morph)
                t_path = time.perf_counter()
                cost_grid, grid_scale = compute_cost_grid(mask, grid_scale=8)
                gh, gw = cost_grid.shape
                path = astar_path(cost_grid, (gh-1, gw//2))
                path_ms = (time.perf_counter() - t_path) * 1000
                latency_ms = seg_lat + path_ms
                latency_history.append(latency_ms)

                # STAGE 3: Render
                blended = overlay_mask(frame_rgb, mask, alpha=overlay_alpha)
                if show_path and path:
                    blended = draw_path_on_frame(blended, path, mask.shape, grid_scale)
                frame_placeholder.image(blended, channels="RGB", use_container_width=True)
                mode_ph.markdown('<div class="metric-card"><div class="status-pass">PERCEIVE</div><div class="metric-label">Compute Mode</div></div>', unsafe_allow_html=True)

                alerts = detect_hazards(mask)
                for a in alerts: hazard_log.appendleft(a)

                unique, counts = np.unique(mask, return_counts=True)
                dist = []
                for cid, cnt in sorted(zip(unique, counts), key=lambda x: -x[1]):
                    pct = cnt / mask.size * 100
                    name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else "?"
                    dist.append(f"{cid:2d} {name:15s} {chr(9608)*int(pct/5)} {pct:.1f}%")
                class_dist_ph.code("\n".join(dist[:6]), language=None)

            # Telemetry
            avg_lat = np.mean(list(latency_history)) if latency_history else 0
            fps = 1000.0 / avg_lat if avg_lat > 0 else 0
            passed = avg_lat < 50
            latency_ph.markdown(f'<div class="metric-card"><div class="metric-value">{latency_ms:.1f} ms</div><div class="metric-label">Inference Latency</div></div>', unsafe_allow_html=True)
            fps_ph.markdown(f'<div class="metric-card"><div class="metric-value">{fps:.1f}</div><div class="metric-label">Throughput (FPS)</div></div>', unsafe_allow_html=True)
            status_ph.markdown(f'<div class="metric-card"><div class="{"status-pass" if passed else "status-fail"}">{"PASS" if passed else "FAIL"}</div><div class="metric-label">&lt;50ms Constraint</div></div>', unsafe_allow_html=True)

            if hazard_log:
                hazard_ph.markdown(f'<div class="hazard-log">{"<br>".join(list(hazard_log))}</div>', unsafe_allow_html=True)
            else:
                hazard_ph.markdown('<div class="hazard-log" style="border-color:#22c55e;color:#86efac;">All zones clear. No hazards or overrides detected.</div>', unsafe_allow_html=True)

            if stop: break

if __name__ == "__main__":
    run_dashboard()