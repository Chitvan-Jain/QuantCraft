"""
Unified Edge Inference Dashboard — app.py
==========================================
Team Cyber Paneer | Duality AI Track | Quantcraft Hackathon

Architecture: Conditional Compute Loop
    Stage 1 (Safety):   MediaPipe Hands → Dead Man's Switch override
    Stage 2 (Perceive): SegFormer v2 segmentation → A* path planning
    Stage 3 (Render):   Alpha-blended overlay + telemetry + hazard log

Usage:
    streamlit run app.py
"""

import streamlit as st
import cv2
import torch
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

# HuggingFace SegFormer
from transformers import SegformerForSemanticSegmentation

# MediaPipe for Dead Man's Switch (hand detection)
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

# Hazard classes (safety-critical)
HAZARD_CLASSES = {6: "Logs", 7: "Rocks"}
HAZARD_PIXEL_THRESHOLD = 500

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

# Traversal cost map: class_id -> movement cost for A* pathfinding
TRAVERSAL_COST = {
    0: 5,     # Background
    1: 8,     # Trees
    2: 6,     # Lush Bushes
    3: 2,     # Dry Grass      — safe
    4: 4,     # Dry Bushes
    5: 3,     # Ground Clutter
    6: 255,   # Logs           — BLOCKED
    7: 255,   # Rocks          — BLOCKED
    8: 1,     # Landscape      — optimal
    9: 255,   # Sky            — non-traversable
}


# ============================================================================
# Cached Resource Loaders
# ============================================================================

@st.cache_resource
def load_mediapipe():
    if not MEDIAPIPE_AVAILABLE:
        return None
    return _mp_hands_module.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )


@st.cache_resource
def load_segmentation_model(model_path, device_str):
    """Load SegFormer v2 (MiT-B0). Cached to prevent reloading across reruns."""
    device = torch.device(device_str)

    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/mit-b0",
        num_labels=N_CLASSES,
        id2label={i: name for i, name in enumerate(CLASS_NAMES)},
        label2id={name: i for i, name in enumerate(CLASS_NAMES)},
        ignore_mismatched_sizes=True
    )

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    else:
        st.sidebar.warning(f"Weights not found at {model_path}. Using random init.")

    model.eval()
    model.to(device)

    # CUDA warmup
    if device.type == 'cuda':
        with torch.no_grad(), torch.amp.autocast('cuda'):
            dummy = torch.randn(1, 3, 512, 512).to(device)
            _ = model(pixel_values=dummy)
        torch.cuda.synchronize()

    return model, device


# ============================================================================
# Inference Functions
# ============================================================================

def detect_hand_override(frame_rgb, hands_model):
    """Stage 1: Dead Man's Switch."""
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


def run_segmentation(frame_rgb, model, device, img_size=(512, 512), use_tta=True, use_morph=True):
    """Stage 2a: Run SegFormer v2 segmentation on a single frame."""
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    img_pil = Image.fromarray(frame_rgb)
    img_tensor = transform(img_pil).unsqueeze(0).to(device)
    orig_h, orig_w = frame_rgb.shape[:2]

    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        if use_tta:
            # Test-Time Augmentation (Horizontal Flip)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                out1 = model(pixel_values=img_tensor)
                logits1 = F.interpolate(out1.logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                probs1 = F.softmax(logits1, dim=1)

                img_flip = torch.flip(img_tensor, dims=[3])
                out2 = model(pixel_values=img_flip)
                logits2 = F.interpolate(out2.logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                probs2 = F.softmax(torch.flip(logits2, dims=[3]), dim=1)

                probs = (probs1 + probs2) / 2.0
                pred = torch.argmax(probs, dim=1)
        else:
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                out = model(pixel_values=img_tensor)
                logits = F.interpolate(out.logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                pred = torch.argmax(logits, dim=1)

    if device.type == 'cuda':
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000

    mask = pred.squeeze(0).cpu().numpy().astype(np.uint8)

    if use_morph:
        mask = morphological_cleanup(mask, kernel_size=5)

    return mask, latency_ms


def compute_cost_grid(mask, grid_scale=8):
    """Stage 2b: Convert mask to traversal cost grid."""
    h, w = mask.shape
    gh, gw = h // grid_scale, w // grid_scale
    cost_grid = np.zeros((gh, gw), dtype=np.float32)
    for gy in range(gh):
        for gx in range(gw):
            patch = mask[gy*grid_scale:(gy+1)*grid_scale, gx*grid_scale:(gx+1)*grid_scale]
            costs = np.array([TRAVERSAL_COST.get(int(c), 10) for c in patch.flatten()])
            cost_grid[gy, gx] = costs.mean()
    return cost_grid, grid_scale


def astar_path(cost_grid, start, goal):
    """Stage 2c: A* pathfinding."""
    rows, cols = cost_grid.shape
    start = (min(start[0], rows - 1), min(start[1], cols - 1))
    goal = (max(goal[0], 0), max(goal[1], 0))

    open_set = [(0.0, start[0], start[1])]
    came_from = {}
    g_score = np.full((rows, cols), np.inf, dtype=np.float32)
    g_score[start[0], start[1]] = 0.0

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    while open_set:
        cost, r, c = heapq.heappop(open_set)
        if (r, c) == goal:
            path = [(r, c)]
            while (r, c) in came_from:
                r, c = came_from[(r, c)]
                path.append((r, c))
            return list(reversed(path))

        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                cell_cost = cost_grid[nr, nc]
                if cell_cost >= 200:
                    continue
                move_cost = cell_cost * (1.414 if abs(dr) + abs(dc) == 2 else 1.0)
                new_g = g_score[r, c] + move_cost
                if new_g < g_score[nr, nc]:
                    g_score[nr, nc] = new_g
                    h = ((nr - goal[0])**2 + (nc - goal[1])**2) ** 0.5
                    came_from[(nr, nc)] = (r, c)
                    heapq.heappush(open_set, (new_g + h, nr, nc))
    return []


def draw_path_on_frame(frame, path, grid_scale, color=(0, 255, 255), thickness=2):
    """Draw A* path on frame."""
    if len(path) < 2: return frame
    points = [(int((c + 0.5) * grid_scale), int((r + 0.5) * grid_scale)) for r, c in path]
    fh, fw = frame.shape[:2]
    mask_h = (frame.shape[0] // grid_scale) * grid_scale
    scale_x = fw / ((frame.shape[1] // grid_scale) * grid_scale) if grid_scale else 1
    scale_y = fh / mask_h if mask_h else 1
    scaled = [(int(x * scale_x), int(y * scale_y)) for x, y in points]

    for i in range(len(scaled) - 1):
        cv2.line(frame, scaled[i], scaled[i + 1], color, thickness, cv2.LINE_AA)
    cv2.circle(frame, scaled[0], 6, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.circle(frame, scaled[-1], 6, (255, 255, 0), -1, cv2.LINE_AA)
    return frame


def overlay_mask(frame_rgb, mask, alpha=0.45):
    """Blend segmentation mask onto frame."""
    color_mask = CLASS_COLORS[mask.flatten()].reshape(mask.shape[0], mask.shape[1], 3)
    return cv2.addWeighted(frame_rgb, 1 - alpha, color_mask, alpha, 0)


def detect_hazards(mask):
    alerts = []
    for cls_id, cls_name in HAZARD_CLASSES.items():
        pixel_count = int(np.sum(mask == cls_id))
        if pixel_count > HAZARD_PIXEL_THRESHOLD:
            timestamp = datetime.now().strftime("%H:%M:%S")
            alerts.append(f"[{timestamp}] Class {cls_id} ({cls_name}) Hazard Detected "
                          f"({pixel_count:,} px). Initiating Reroute Protocol.")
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
    st.markdown('Team Cyber Paneer | Duality AI Track | SegFormer v2 Architecture')
    st.markdown("---")

    # --- Sidebar ---
    st.sidebar.markdown("### Configuration")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_model = os.path.join(script_dir, "best_segformer.pth")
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

    # --- Load Models ---
    with st.spinner("Loading SegFormer v2..."):
        hands_model = load_mediapipe()
        model, device = load_segmentation_model(model_path, device_str)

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

    # --- Controls ---
    c1, c2, _ = st.columns([1, 1, 4])
    with c1: start = st.button("Start Stream", type="primary", use_container_width=True)
    with c2: stop = st.button("Stop Stream", use_container_width=True)

    if start:
        hazard_log = deque(maxlen=50)
        latency_history = deque(maxlen=60)
        override_count = 0
        frame_count = 0

        # Generator for virtual video vs webcam
        def frame_generator():
            if "Simulator Dataset" in input_source:
                img_dir = os.path.join(script_dir, "Offroad_Segmentation_testImages", "Color_Images")
                if not os.path.exists(img_dir):
                    st.error(f"Dataset not found at {img_dir}")
                    return
                images = sorted(glob.glob(os.path.join(img_dir, "*.png")))
                if not images:
                    st.error("No images found in dataset directory.")
                    return
                # Infinite loop over dataset
                while True:
                    for img_path in images:
                        frame_bgr = cv2.imread(img_path)
                        yield frame_bgr
            else:
                cap = cv2.VideoCapture(int(camera_idx))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
                while cap.isOpened():
                    ret, frame_bgr = cap.read()
                    if not ret: break
                    yield frame_bgr
                cap.release()

        frames = frame_generator()

        for frame_bgr in frames:
            if frame_bgr is None: break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            
            # Simulated frame rate for dataset so it doesn't fly by instantly
            if "Simulator Dataset" in input_source:
                time.sleep(0.03)

            # STAGE 1: Dead Man's Switch
            t_stage1 = time.perf_counter()
            hand_detected = detect_hand_override(frame_rgb, hands_model)
            stage1_ms = (time.perf_counter() - t_stage1) * 1000

            if hand_detected:
                override_count += 1
                latency_history.append(stage1_ms)
                cv2.rectangle(frame_rgb, (0, 0), (frame_rgb.shape[1]-1, frame_rgb.shape[0]-1), (255, 50, 50), 8)
                frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
                override_placeholder.markdown('<div class="override-banner">EMERGENCY OVERRIDE — Operator Hand Detected — Vehicle HALTED</div>', unsafe_allow_html=True)
                mode_ph.markdown('<div class="metric-card"><div class="status-override">OVERRIDE</div><div class="metric-label">Compute Mode</div></div>', unsafe_allow_html=True)
                hazard_log.appendleft(f"[{datetime.now().strftime('%H:%M:%S')}] OVERRIDE #{override_count}: Hand detected. Latency: {stage1_ms:.1f}ms")
            else:
                override_placeholder.empty()

                # STAGE 2: Perception
                mask, seg_lat = run_segmentation(frame_rgb, model, device, use_tta=use_tta, use_morph=use_morph)
                
                t_path = time.perf_counter()
                cost_grid, grid_scale = compute_cost_grid(mask, grid_scale=8)
                path = astar_path(cost_grid, (cost_grid.shape[0]-1, cost_grid.shape[1]//2), (0, cost_grid.shape[1]//2))
                path_lat = (time.perf_counter() - t_path) * 1000

                latency_ms = seg_lat + path_lat
                latency_history.append(latency_ms)

                # STAGE 3: Render
                blended = overlay_mask(frame_rgb, mask, alpha=overlay_alpha)
                if show_path and path:
                    blended = draw_path_on_frame(blended, path, grid_scale)

                frame_placeholder.image(blended, channels="RGB", use_container_width=True)
                mode_ph.markdown('<div class="metric-card"><div class="status-pass">PERCEIVE</div><div class="metric-label">Compute Mode</div></div>', unsafe_allow_html=True)

                alerts = detect_hazards(mask)
                for a in alerts: hazard_log.appendleft(a)

                # Dist
                unique, counts = np.unique(mask, return_counts=True)
                dist = []
                for cid, cnt in sorted(zip(unique, counts), key=lambda x: -x[1]):
                    pct = cnt / mask.size * 100
                    name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else "?"
                    dist.append(f"{cid:2d} {name:15s} {chr(9608)*int(pct/5)} {pct:.1f}%")
                class_dist_ph.code("\n".join(dist[:6]), language=None)

            # Telemetry Update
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

            if stop:
                break


if __name__ == "__main__":
    run_dashboard()
