"""Task 2: Fine-tune YOLOv8n on VisDrone2019-DET train/val splits."""

import torch
from ultralytics import YOLO

if __name__ == "__main__":
    print(f"Using device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    model = YOLO("yolov8n.pt")
    results = model.train(
        data="configs/VisDrone.yaml",
        epochs=25,
        batch=16,
        imgsz=640,
        lr0=0.002,
        lrf=0.01,
        cos_lr=True,
        optimizer="AdamW",
        weight_decay=0.0005,
        warmup_epochs=3.0,
        seed=42,
        deterministic=True,
        device=0,
        workers=0,
        project="runs/detect",
        name="yolov8n_visdrone_finetune",
        exist_ok=True,
        val=True,
        plots=True,
    )
    print("Training complete! Best weights saved at:", results.save_dir / "weights" / "best.pt")
