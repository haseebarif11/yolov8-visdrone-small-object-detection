================================================================================
AI 375 Computer Vision — Assignment 2
Small Object Detection Using YOLOv8: Baseline vs. Fine-Tuned Model
================================================================================

1. DIRECTORY STRUCTURE
----------------------
.
├── configs/
│   └── VisDrone.yaml                 # Dataset configuration (10 classes, relative paths)
├── source_code/
│   ├── eval_utils.py                 # Shared DetMetrics & small-object evaluation utilities
│   ├── evaluate_baseline.py          # Task 1: Baseline yolov8n.pt evaluation on test set
│   ├── train_finetune.py             # Task 2: Fine-tuning yolov8n.pt on VisDrone train/val
│   ├── evaluate_compare.py           # Task 3: Fine-tuned evaluation & CSV comparison
│   ├── generate_visuals.py           # Task 4: Loss curves, comparison charts & 5 samples
│   ├── demo_realtime.py              # Task 5: Real-time webcam / video detection demo
│   └── YOLOv8_VisDrone_Small_Object_Detection.ipynb  # Executed notebook with outputs
├── training_files/
│   ├── best.pt                       # Fine-tuned YOLOv8n weights (6.5 MB)
│   ├── args.yaml                     # Exact training hyperparameters
│   └── results.csv                   # Per-epoch training/validation metrics (25 epochs)
├── model_evaluation/                 # JSON metrics & overall/per-class CSV tables
├── performance_comparison/           # Loss curves, performance & confidence charts
├── detection_results/                # 5 side-by-side GT / Baseline / Fine-Tuned images
├── demo_video/
│   └── demo_realtime_detection.mp4   # 18s (540 frames @ 30 FPS) real-time inference demo
├── Technical_Report.pdf              # 5-page technical report
└── README.txt                        # This file

2. DATASET DETAILS & PREPROCESSING
----------------------------------
Dataset: VisDrone2019-DET (Vision Meets Drones: Object Detection in Images)
Official Sources:
- https://github.com/VisDrone/VisDrone-Dataset
- https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset/data

Dataset Splits (strictly separated; test split never used in training):
- Training Split   (VisDrone2019-DET-train)    : 6,471 images
- Validation Split (VisDrone2019-DET-val)      :   548 images (38,759 instances)
- Test Split       (VisDrone2019-DET-test-dev) : 1,610 images (75,102 instances)

10 VisDrone Object Classes:
  0: pedestrian   1: people   2: bicycle   3: car   4: van
  5: truck        6: tricycle 7: awning-tricycle   8: bus   9: motor

Preprocessing:
- Raw VisDrone annotations were converted to normalized YOLO format
  (class_id x_center y_center width height), excluding ignored regions (flag=0).
- Both models use identical 640x640 input resolution and IoU NMS = 0.6.
- For zero-shot Baseline evaluation (yolov8n.pt pretrained on COCO 80 classes),
  overlapping COCO classes are mapped to VisDrone IDs:
    0 (person) -> 0 (pedestrian), 1 (bicycle) -> 2 (bicycle), 2 (car) -> 3 (car),
    3 (motorcycle) -> 9 (motor),  5 (bus) -> 8 (bus),         7 (truck) -> 5 (truck).
- Small objects are defined as ground-truth boxes with normalized area < 0.0025
  (equivalent to < 32x32 pixels at 640x640 resolution): 65,647 of 75,102 test objects.

3. EXECUTION ENVIRONMENT & DEPENDENCIES
---------------------------------------
- Tested OS: Windows 11 (64-bit) | Python 3.11.9
- Tested GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU
- Random Seed: 42 (deterministic=True)

Install required libraries:
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
  pip install ultralytics opencv-python-headless pandas matplotlib nbformat reportlab

4. REPRODUCIBILITY INSTRUCTIONS
-------------------------------
1. Download VisDrone2019-DET into `datasets/VisDrone/` (or let Ultralytics download
   it automatically via `python -c "from ultralytics.data.utils import check_det_dataset; check_det_dataset('VisDrone.yaml')"`).
   Pretrained `yolov8n.pt` downloads automatically from Ultralytics on first run.
2. Run all commands from the project root directory:
   - Baseline evaluation:
       python source_code/evaluate_baseline.py
   - Fine-tuning (25 epochs, batch=16, imgsz=640, AdamW, lr0=0.002, seed=42):
       python source_code/train_finetune.py
       (Copy best weights to training_files/best.pt if re-training from scratch)
   - Fine-tuned evaluation & comparison tables:
       python source_code/evaluate_compare.py
   - Generate loss curves, comparison plots & 5 sample detections:
       python source_code/generate_visuals.py
   - Run real-time demo (live webcam or continuous video file):
       python source_code/demo_realtime.py --weights training_files/best.pt --source webcam --duration 18 --show
       python source_code/demo_realtime.py --weights training_files/best.pt --source path/to/traffic_video.mp4 --output demo_video/demo_realtime_detection.mp4 --duration 18
