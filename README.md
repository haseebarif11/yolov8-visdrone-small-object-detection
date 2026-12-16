# Small Object Detection Using YOLOv8 — Baseline vs. Fine-Tuned Model

**Name:** Haseeb Arif | **Roll No:** F2023376334  
**Course:** AI 375 Computer Vision — Assignment 2  
**Dataset:** VisDrone2019-DET | **Architecture:** YOLOv8n (`640×640`)

---

## 1. Project Overview

This repository benchmarks a pretrained **YOLOv8n** baseline (trained on MS COCO 80 classes) against a domain-adapted **YOLOv8n** model fine-tuned on **VisDrone2019-DET** for aerial small-object detection. Both models are evaluated on the exact same `1,610`-image test split (`75,102` ground-truth objects, of which `65,647` [87.4%] are small objects `< 32×32 px` at `640×640`).

### Key Results (`1,610` Test Images)

| Method | Precision (Best-F1) | Recall (Best-F1) | mAP@0.5 | mAP@0.5:0.95 | Small-Obj Recall (`conf=0.25`) | Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline YOLOv8n (COCO)** | `0.1338` | `0.0443` | `0.0341` | `0.0186` | `3.22%` | `71.88 FPS` (inf) / `51.17 FPS` (e2e) |
| **Fine-Tuned YOLOv8n (VisDrone)** | `0.3961` | `0.2639` | `0.2254` | `0.1266` | `29.87%` | `68.01 FPS` (inf) / `47.94 FPS` (e2e) |
| **Fine-Tuned + 2×2 Tiled (`640×640`/tile)** | **`0.4221`** | **`0.3472`** | **`0.3055`** | **`0.1738`** | **`45.64%`** | `18.73 FPS` (e2e) |

---

## 2. Repository Structure

```text
.
├── configs/
│   └── VisDrone.yaml                                 # Dataset configuration (10 classes, relative paths)
├── source_code/
│   ├── prepare_visdrone.py                           # Converts raw VisDrone annotations to YOLO format
│   ├── eval_utils.py                                 # Shared DetMetrics & small-object evaluation utilities
│   ├── evaluate_baseline.py                          # Task 1: Baseline yolov8n.pt evaluation on test set
│   ├── train_finetune.py                             # Task 2: Fine-tuning yolov8n.pt on VisDrone train/val
│   ├── evaluate_compare.py                           # Task 3: Fine-tuned evaluation & CSV comparison
│   ├── evaluate_tiled_ablation.py                    # Ablation: 2x2 overlapping tiled inference @ 640x640
│   ├── generate_visuals.py                           # Task 4: Loss curves, comparison charts & 5 samples
│   ├── demo_realtime.py                              # Task 5: Real-time webcam / video detection demo
│   └── YOLOv8_VisDrone_Small_Object_Detection.ipynb  # Complete 8-step executed notebook
├── training_files/
│   ├── args.yaml                                     # Exact training hyperparameters
│   └── results.csv                                   # Per-epoch training/validation metrics (25 epochs)
├── model_evaluation/                                 # JSON metrics & overall/per-class CSV tables
├── performance_comparison/                           # Loss curves, performance & confidence charts
├── detection_results/                                # 5 side-by-side GT / Baseline / Fine-Tuned images
├── requirements.txt                                  # Python package dependencies
├── Technical_Report.pdf                              # 6-page technical report
└── README.md                                         # Project documentation
```

> **Note:** Large dataset files (`datasets/`), model weights (`best.pt`), and video recordings (`*.mp4`) are excluded from GitHub via `.gitignore` and are included in the assignment submission ZIP.

---

## 3. Dataset Download & Preprocessing

**Dataset:** VisDrone2019-DET (*Vision Meets Drones: Object Detection in Images*)  
**Official Sources:**
- [VisDrone GitHub](https://github.com/VisDrone/VisDrone-Dataset)
- [Kaggle Mirror](https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset/data)

### Step A — Download & Extract Raw Dataset
Download `VisDrone2019-DET-train`, `VisDrone2019-DET-val`, and `VisDrone2019-DET-test-dev` and extract them under `datasets/VisDrone_raw/`:

```text
datasets/VisDrone_raw/
├── VisDrone2019-DET-train/     (images/, annotations/)
├── VisDrone2019-DET-val/       (images/, annotations/)
└── VisDrone2019-DET-test-dev/  (images/, annotations/)
```

### Step B — Convert Annotations to YOLO Format
Run the preprocessing script from the project root:

```bash
python source_code/prepare_visdrone.py --raw-dir datasets/VisDrone_raw --out-dir datasets/VisDrone
```

What `prepare_visdrone.py` does:
- Converts raw VisDrone annotations `(x_left, y_top, w, h, score_flag, class_id, ...)` into normalized YOLO format `(class_id x_center y_center width height)`.
- Maps VisDrone target classes `1..10` to `0..9`: `pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor`.
- Excludes ignored regions (`score_flag == 0`) and non-target categories (`0`, `11`).
- Preserves strict split isolation: `6,471` train images, `548` val images, `1,610` test images (`75,102` objects).

---

## 4. Environment & Dependencies

- **OS:** Windows 11 (64-bit) | **Python:** `3.11.9`
- **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA 12.6)
- **Random Seed:** `42` (`deterministic=True`)

```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Pretrained `yolov8n.pt` downloads automatically from Ultralytics on first run.

---

## 5. Training Configuration

- **Base Weights:** `yolov8n.pt` (`3,134,894` parameters, `8.6` GFLOPs)
- **Epochs:** `25` (`warmup_epochs=3.0`, `close_mosaic=10`)
- **Batch Size:** `16` | **Resolution:** `640×640` | **AMP:** `True`
- **Optimizer:** `AdamW` (`lr0=0.002`, `lrf=0.01`, cosine LR, `weight_decay=0.0005`)
- **Seed:** `42` (`deterministic=True`)

---

## 6. Reproducibility Commands

Run all commands from the project root directory:

1. **Baseline Evaluation (`yolov8n.pt` with COCO-to-VisDrone mapping):**
   ```bash
   python source_code/evaluate_baseline.py
   ```
2. **Fine-Tuning on VisDrone2019-DET (`train`/`val` splits):**
   ```bash
   python source_code/train_finetune.py
   ```
   *(Copy `runs/detect/yolov8n_visdrone_finetune/weights/best.pt` to `training_files/best.pt` if re-training.)*
3. **Fine-Tuned Evaluation & Comparison CSVs:**
   ```bash
   python source_code/evaluate_compare.py
   ```
4. **2×2 Tiled Small-Object Ablation (`640×640` per tile):**
   ```bash
   python source_code/evaluate_tiled_ablation.py
   ```
5. **Generate Loss Curves, Comparison Charts & 5 Sample Detections:**
   ```bash
   python source_code/generate_visuals.py
   ```
6. **Real-Time Object Detection Demo:**
   - **Live Webcam Mode (`VideoCapture(0)`):**
     ```bash
     python source_code/demo_realtime.py --weights training_files/best.pt --source webcam --duration 18 --show
     ```
   - **Prerecorded Continuous Video Mode:**  
     Download the external overhead highway traffic sample video ([sample_video.mp4](https://github.com/FarzadNekouee/YOLOv8_Traffic_Density_Estimation/raw/master/sample_video.mp4)) to `work/aerial_traffic_input.mp4`, then run:
     ```bash
     python source_code/demo_realtime.py --weights training_files/best.pt --source work/aerial_traffic_input.mp4 --output demo_video/demo_realtime_detection.mp4 --duration 18
     ```
