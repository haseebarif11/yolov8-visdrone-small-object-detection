================================================================================
AI 375 Computer Vision — Assignment 2
Small Object Detection Using YOLOv8: Baseline vs. Fine-Tuned Model
================================================================================

1. PROJECT OVERVIEW
-------------------
This project benchmarks a pretrained YOLOv8n baseline (COCO 80 classes) against
a domain-adapted YOLOv8n model fine-tuned on VisDrone2019-DET for aerial small-
object detection. Both models are evaluated on the exact same 1,610-image test
set (75,102 ground-truth objects) at 640x640 input resolution.

GitHub Repository:
  https://github.com/haseebarif11/yolov8-visdrone-small-object-detection

2. DIRECTORY STRUCTURE
----------------------
.
├── configs/
│   └── VisDrone.yaml                 # Dataset configuration (10 classes, relative paths)
├── source_code/
│   ├── prepare_visdrone.py           # Converts raw VisDrone annotations to YOLO format
│   ├── eval_utils.py                 # Shared DetMetrics & small-object evaluation utilities
│   ├── evaluate_baseline.py          # Task 1: Baseline yolov8n.pt evaluation on test set
│   ├── train_finetune.py             # Task 2: Fine-tuning yolov8n.pt on VisDrone train/val
│   ├── evaluate_compare.py           # Task 3: Fine-tuned evaluation & CSV comparison
│   ├── evaluate_tiled_ablation.py    # Ablation: 2x2 tiled inference at 640x640
│   ├── generate_visuals.py           # Task 4: Loss curves, comparison charts & 5 samples
│   ├── demo_realtime.py              # Task 5: Real-time webcam / video detection demo
│   └── YOLOv8_VisDrone_Small_Object_Detection.ipynb  # Complete 8-step executed notebook
├── training_files/
│   ├── best.pt                       # Fine-tuned YOLOv8n weights (6.5 MB)
│   ├── args.yaml                     # Exact training hyperparameters
│   └── results.csv                   # Per-epoch training/validation metrics (25 epochs)
├── model_evaluation/                 # JSON metrics & overall/per-class CSV tables
├── performance_comparison/           # Loss curves, performance & confidence charts
├── detection_results/                # 5 side-by-side GT / Baseline / Fine-Tuned images
├── demo_video/
│   └── demo_realtime_detection.mp4   # 18.0s (540 frames @ 30 FPS) real-time inference demo
├── requirements.txt                  # Python package dependencies
├── Technical_Report.pdf              # 6-page technical report
└── README.txt                        # This file

3. DATASET DOWNLOAD & PREPROCESSING
-----------------------------------
Dataset: VisDrone2019-DET (Vision Meets Drones: Object Detection in Images)
Official Sources:
- https://github.com/VisDrone/VisDrone-Dataset
- https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset/data

Step A — Download & Extract Raw Dataset:
Download the three VisDrone2019-DET archives (`VisDrone2019-DET-train`,
`VisDrone2019-DET-val`, and `VisDrone2019-DET-test-dev`) from the official
VisDrone GitHub or Kaggle mirror above and extract them into `datasets/VisDrone_raw/`:
  datasets/VisDrone_raw/
    ├── VisDrone2019-DET-train/    (images/, annotations/)
    ├── VisDrone2019-DET-val/      (images/, annotations/)
    └── VisDrone2019-DET-test-dev/ (images/, annotations/)

Step B — Convert Annotations to YOLO Format:
Run the dedicated preprocessing script from the project root:
  python source_code/prepare_visdrone.py --raw-dir datasets/VisDrone_raw --out-dir datasets/VisDrone

What `prepare_visdrone.py` does:
- Converts raw VisDrone annotations (x_left, y_top, w, h, score_flag, class_id, ...)
  into normalized YOLO format (class_id x_center y_center width height).
- Maps VisDrone target classes 1..10 to 0..9:
    0: pedestrian, 1: people, 2: bicycle, 3: car, 4: van,
    5: truck, 6: tricycle, 7: awning-tricycle, 8: bus, 9: motor
- Excludes ignored regions (`score_flag == 0`) and non-target classes (0, 11).
- Preserves strict split isolation (no test data used in training):
    train: 6,471 images | val: 548 images | test: 1,610 images (75,102 objects)
- Raises an error if any image is missing its annotation file.

Expected YOLO Directory Structure (matching `configs/VisDrone.yaml`):
  datasets/VisDrone/
    ├── images/{train,val,test}/*.jpg
    └── labels/{train,val,test}/*.txt

4. EXECUTION ENVIRONMENT, HARDWARE & DEPENDENCIES
-------------------------------------------------
- Tested OS: Windows 11 (64-bit) | Python: 3.11.9
- Tested GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA 12.6)
- Random Seed: 42 (`deterministic=True`)

Install dependencies:
  pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
  pip install -r requirements.txt

Pretrained Weights:
  `yolov8n.pt` is automatically downloaded by Ultralytics on first run.
  Fine-tuned weights are already provided at `training_files/best.pt`.

5. TRAINING CONFIGURATION
-------------------------
- Base Weights: yolov8n.pt (3,134,894 parameters, 8.6 GFLOPs)
- Epochs: 25 (warmup_epochs=3.0, close_mosaic=10)
- Batch Size: 16 | Image Resolution: 640x640 | AMP: True
- Optimizer: AdamW (lr0=0.002, lrf=0.01, cosine LR, weight_decay=0.0005)
- Seed: 42 (deterministic=True)

6. REPRODUCIBILITY COMMANDS (RUN FROM PROJECT ROOT)
---------------------------------------------------
1) Baseline Evaluation (COCO-to-VisDrone class mapping, 1,610 test images):
     python source_code/evaluate_baseline.py

2) Fine-Tuning on VisDrone2019-DET (train/val splits):
     python source_code/train_finetune.py
   (If re-training, copy `runs/detect/yolov8n_visdrone_finetune/weights/best.pt`
    to `training_files/best.pt`.)

3) Fine-Tuned Evaluation & Comparison CSVs:
     python source_code/evaluate_compare.py

   Optional Small-Object Tiled Inference Ablation (2x2 overlapping tiles @ 640x640):
     python source_code/evaluate_tiled_ablation.py

4) Generate Loss Curves, Comparison Charts & 5 Sample Detections:
     python source_code/generate_visuals.py

5) Real-Time Object Detection Demo:
   - Live Webcam Mode (`VideoCapture(0)`):
       python source_code/demo_realtime.py --weights training_files/best.pt --source webcam --duration 18 --show
   - Prerecorded Continuous Video Mode (used to record `demo_video/demo_realtime_detection.mp4`):
       Download the external overhead highway traffic sample video:
       https://github.com/FarzadNekouee/YOLOv8_Traffic_Density_Estimation/raw/master/sample_video.mp4
       Save as `work/aerial_traffic_input.mp4`, then run:
       python source_code/demo_realtime.py --weights training_files/best.pt --source work/aerial_traffic_input.mp4 --output demo_video/demo_realtime_detection.mp4 --duration 18
