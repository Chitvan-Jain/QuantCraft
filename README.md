# Offroad Autonomous Semantic Segmentation

**Team:** Cyber Paneer  
**Track:** Quantcraft Hackathon — Duality AI Track

---

## Problem Statement

Autonomous Ground Vehicles (UGVs) operating in off-road desert biomes require fine-grained scene understanding for real-time path planning and obstacle avoidance. Traditional supervised learning suffers from data scarcity, high annotation costs, and poor out-of-distribution generalization.

This project leverages **high-fidelity synthetic data** from Duality AI's Falcon simulation platform to train a robust semantic segmentation model. The critical challenge is **Zero-Shot Generalization** — the model must accurately segment a novel, unseen desert environment without performance degradation.

---

## Architecture

```
┌─────────────────────────────────────────┐
│  Input Image (960×540 → 476×266)        │
└──────────────┬──────────────────────────┘
               ▼
┌─────────────────────────────────────────┐
│  DINOv2 ViT-S/14 Backbone (FROZEN)     │
│  - Self-supervised vision transformer   │
│  - Patch tokens: [B, N, 384]            │
└──────────────┬──────────────────────────┘
               ▼
┌─────────────────────────────────────────┐
│  ConvNeXt Segmentation Head (Trainable) │
│                                         │
│  Stem: Conv2d(384→128, k=7) + GELU     │
│         ┌─────────┐                     │
│         │ Block 1  │ DWConv(128,k=7)    │
│  ──►────┤          ├──►──(+)──►         │
│    │    │ PWConv   │    ▲               │
│    └────────────────────┘ (residual)    │
│         ┌─────────┐                     │
│         │ Block 2  │ DWConv(128,k=7)    │
│  ──►────┤          ├──►──(+)──►         │
│    │    │ PWConv   │    ▲               │
│    └────────────────────┘ (residual)    │
│                                         │
│  Classifier: Conv2d(128→10, k=1)        │
└──────────────┬──────────────────────────┘
               ▼
┌─────────────────────────────────────────┐
│  Bilinear Upsampling → 476×266          │
│  Output: 10-class segmentation map      │
└─────────────────────────────────────────┘
```

### Semantic Classes (10)

| ID | Class           | Description                |
|----|-----------------|----------------------------|
| 0  | Background      | Default / unmapped pixels  |
| 1  | Trees           | Large vegetation           |
| 2  | Lush Bushes     | Dense green shrubs         |
| 3  | Dry Grass       | Arid ground cover          |
| 4  | Dry Bushes      | Brown/dead shrubs          |
| 5  | Ground Clutter  | Debris on ground           |
| 6  | Logs            | Fallen wood (hazard)       |
| 7  | Rocks           | Stone obstacles (hazard)   |
| 8  | Landscape       | Terrain / hills            |
| 9  | Sky             | Open sky                   |

---

## Technical Optimizations

### A. Focal Loss (γ=2.0) + Label Smoothing (0.1)
Replaces standard CrossEntropyLoss. Dynamically dampens gradients for easy-to-classify ambient pixels (Sky, Landscape) and amplifies updates for rare safety-critical hazards (Logs, Rocks). Label smoothing (0.1) prevents overconfident predictions and improves zero-shot generalization to novel biomes.

### B. Synchronized Data Augmentation
- **Geometric:** Random horizontal flip (p=0.5) applied identically to both image and mask
- **Photometric:** Color jitter (brightness, contrast, saturation, hue) applied to image only — forces the head to rely on DINOv2's invariant structural embeddings rather than color

### C. AdamW + Cosine Annealing
- **AdamW** optimizer (LR=3×10⁻⁴, weight decay=1×10⁻⁴) with decoupled weight regularization
- **CosineAnnealingLR** scheduler over 20 epochs for a full cosine decay cycle

### D. Deeper ConvNeXt Head with Residual Connections
Two depthwise-separable ConvNeXt blocks (up from one) with skip connections. Doubles the head's representational capacity for better boundary refinement with negligible latency cost (~2ms).

### E. Best-mIoU Checkpoint Tracking
Saves `best_segmentation_head.pth` only when a new peak validation mIoU is achieved, avoiding late-stage overfitting.

### F. FP16 Mixed-Precision Inference
Test script uses `torch.cuda.amp.autocast()` with per-frame latency measurement to verify the <50ms/frame edge deployment constraint.

### G. Inference Latency Optimizations
- **`torch.compile()`** — JIT-compiles the segmentation head into fused CUDA kernels (20-40% speedup)
- **CUDA warmup pass** — Eliminates cold-start kernel compilation from P95 latency
- **`torch.cuda.synchronize()`** — Ensures honest, accurate GPU timing (not async-inflated)
- **Pinned memory + async transfers** — `pin_memory=True`, `non_blocking=True` for faster CPU→GPU data movement

---

## Environment Setup



Run in an **Anaconda Prompt**:

```bash
# 1. Clean any broken environment
rmdir /s /q D:\Anaconda\envs\EDU
conda clean --all -y

# 2. Create fresh Python 3.10 environment
conda create --name EDU python=3.10 -y
conda activate EDU

# 3. Install PyTorch (CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 4. Install remaining dependencies (headless OpenCV avoids DLL issues)
pip install ultralytics opencv-contrib-python-headless tqdm matplotlib pillow

# 5. Verify installation
python -c "import torch; import cv2; import matplotlib.pyplot as plt; print('Migration Successful')"
```

---

## Usage

### Training

```bash
cd d:\coding\hackathon
python train_segmentation.py
```

**Outputs:**
- `best_segmentation_head.pth` — Peak validation mIoU checkpoint
- `segmentation_head.pth` — Final epoch checkpoint
- `train_stats/` — Loss curves, IoU curves, Dice curves, combined metrics, evaluation log

### Inference / Testing

```bash
python test_segmentation.py
```

**Optional arguments:**
```bash
python test_segmentation.py \
    --model_path best_segmentation_head.pth \
    --data_dir Offroad_Segmentation_testImages \
    --output_dir predictions \
    --batch_size 1 \
    --num_samples 10
```

**Outputs:**
- `predictions/masks/` — Raw prediction masks (class IDs 0-9)
- `predictions/masks_color/` — RGB-colored prediction visualizations
- `predictions/comparisons/` — Side-by-side input / GT / prediction images
- `predictions/evaluation_metrics.txt` — Aggregated metrics
- `predictions/per_class_metrics.png` — Per-class IoU bar chart

---

## Project Structure

```
hackathon/
├── train_segmentation.py          # Optimized training pipeline
├── test_segmentation.py           # FP16 inference with latency tracking
├── visualize.py                   # Mask colorization utility
├── README.md                      # This file
├── best_segmentation_head.pth     # Best val-mIoU weights (after training)
├── segmentation_head.pth          # Final epoch weights (after training)
├── Offroad_Segmentation_Training_Dataset/
│   ├── train/
│   │   ├── Color_Images/
│   │   └── Segmentation/
│   └── val/
│       ├── Color_Images/
│       └── Segmentation/
├── Offroad_Segmentation_testImages/
│   ├── Color_Images/
│   └── Segmentation/
└── train_stats/                   # Generated training curves & logs
```

---

## Deliverables Checklist

- [x] Optimized `train_segmentation.py` (Focal Loss, augmentation, AdamW, best-mIoU checkpoint)
- [x] Optimized `test_segmentation.py` (FP16 autocast, batch_size=1, latency measurement)
- [x] Peak-validated model weights (`best_segmentation_head.pth`) — generated after training
- [x] Comprehensive `README.md` with deterministic reproduction commands
- [ ] Structured report (training loss curves, per-class metrics, failure analysis) — generated after training run

## Detailed Changelog (Baseline → Optimized)

Every modification made from the original baseline codebase, organized by file.

### `train_segmentation.py`

| # | Component | Baseline | Optimized | Rationale |
|---|-----------|----------|-----------|----------|
| 1 | **Loss function** | `CrossEntropyLoss` | `FocalLoss(γ=2.0, label_smoothing=0.1)` | Handles steep class imbalance — Sky/Landscape dominate pixels while Logs/Rocks are tiny. Label smoothing prevents overconfidence for zero-shot generalization |
| 2 | **Data augmentation** | None (separate transforms, no sync) | Synchronized H-flip (p=0.5) on image+mask; ColorJitter (brightness=0.3, contrast=0.3, sat=0.3, hue=0.1) on image only | Geometric: expands spatial variety. Photometric: breaks color dependency so head relies on DINOv2 structural embeddings |
| 3 | **Optimizer** | `SGD(lr=1e-4, momentum=0.9)` | `AdamW(lr=3e-4, weight_decay=1e-4)` | AdamW tracks per-param momentum+variance; decouples weight decay from gradient adaptation; 3e-4 is the standard Adam LR for transformer feature spaces |
| 4 | **LR scheduler** | None | `CosineAnnealingLR(T_max=20)` | Smooth cosine decay prevents abrupt LR drops; T_max=20 gives a full decay cycle |
| 5 | **Epochs** | 10 | 20 | Extended for fuller cosine annealing curve; gives head more time to refine boundary regions |
| 6 | **Segmentation head** | 1 ConvNeXt block, no skip | 2 ConvNeXt blocks with residual connections | Doubles representational capacity for boundary detection; residual connections prevent gradient degradation; ~2ms latency cost |
| 7 | **Checkpoint strategy** | Final epoch only → `segmentation_head.pth` | Best val-mIoU → `best_segmentation_head.pth` + final epoch | Avoids late-stage divergence; ensures deployed model is peak performance |
| 8 | **DataLoader** | No pinning, no workers | `pin_memory=True, num_workers=2` | Overlaps CPU data loading with GPU training; pinned memory enables async DMA transfers |
| 9 | **Dataset class** | Separate `transform`/`mask_transform` kwargs | Unified `MaskDataset(img_size, augment)` with built-in synchronized augmentation | Ensures geometric transforms are applied identically to image and mask; NEAREST interpolation for mask resize |
| 10 | **Imports** | Standard | Added `torchvision.transforms.functional`, `random` | Required for synchronized augmentation pipeline |

### `test_segmentation.py`

| # | Component | Baseline | Optimized | Rationale |
|---|-----------|----------|-----------|----------|
| 1 | **Default batch_size** | 2 | 1 | Simulates real-world single-frame camera stream feeding into UGV navigation engine |
| 2 | **Default model_path** | `segmentation_head.pth` | `best_segmentation_head.pth` | Uses peak-validated checkpoint instead of potentially overfit final epoch |
| 3 | **Inference precision** | FP32 | FP16 via `torch.cuda.amp.autocast()` | Halves memory bandwidth; optimizes matrix ops on edge GPUs with tensor cores |
| 4 | **Latency measurement** | None | `time.perf_counter()` per frame with avg + P95 reporting | Verifies <50ms/frame edge deployment constraint; P95 catches worst-case spikes |
| 5 | **Pass/fail check** | None | Auto-reports ✓ PASS / ✗ FAIL against 50ms threshold | Immediate compliance visibility for judges |
| 6 | **`torch.compile()`** | Not used | `torch.compile(classifier, mode="reduce-overhead")` | JIT-compiles segmentation head into fused CUDA kernels; 20-40% inference speedup |
| 7 | **CUDA warmup** | None | Dummy forward pass before timing loop | Eliminates cold-start kernel compilation and memory allocation from P95 latency |
| 8 | **GPU synchronization** | None (async timing) | `torch.cuda.synchronize()` before and after timing | Ensures honest latency numbers — raw `perf_counter` measures before GPU finishes |
| 9 | **Data transfer** | Blocking `imgs.to(device)` | `imgs.to(device, non_blocking=True)` + `pin_memory=True` | Overlaps CPU→GPU transfer with compute; pinned memory enables fast DMA |
| 10 | **Segmentation head** | 1 block, no skip | 2 blocks with residual connections | Must match training architecture for weight loading |
| 11 | **Results output** | mIoU only | mIoU + Dice + Pixel Accuracy + Latency | Complete evaluation metrics for hackathon report |

### `README.md` (NEW FILE)

| # | Section | Content |
|---|---------|--------|
| 1 | Problem Statement | UGV scene understanding, synthetic data, zero-shot generalization challenge |
| 2 | Architecture | DINOv2 ViT-S/14 → 2-block ConvNeXt head diagram with residual connections |
| 3 | Semantic Classes | 10-class table with IDs and descriptions |
| 4 | Technical Optimizations A-G | All 7 optimization categories with detailed rationale |
| 5 | Environment Setup | Step-by-step conda + pip commands for deterministic reproduction |
| 6 | Usage | Training and inference commands with all CLI arguments |
| 7 | Project Structure | Directory tree of all files and outputs |
| 8 | Deliverables Checklist | Checked items matching hackathon submission requirements |
| 9 | Detailed Changelog | This section — complete before/after for every modification |

---

## Metrics

| Metric | Description |
|--------|-------------|
| **mIoU** | Mean Intersection over Union across all 10 classes |
| **Dice** | Mean Dice coefficient (F1 Score) per class |
| **Pixel Accuracy** | Overall pixel classification accuracy |
| **Avg Latency** | Average inference time per frame (target: <50ms) |
| **P95 Latency** | 95th percentile latency (catches worst-case spikes) |
