"""Task 4: Generate all required visualizations for results, loss curves, confidence, and performance comparison."""

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

from eval_utils import COCO_TO_VISDRONE, VISDRONE_NAMES, load_yolo_gt

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
})


def draw_boxes(img_rgb: np.ndarray, boxes: np.ndarray, classes: np.ndarray, confs: np.ndarray | None = None,
               color=(0, 255, 0), title_prefix="") -> np.ndarray:
    """Draw bounding boxes with class labels (and optional confidence) on an RGB image."""
    out = img_rgb.copy()
    h, w = out.shape[:2]
    thickness = max(1, int(round(min(h, w) / 400)))
    font_scale = max(0.35, min(h, w) / 1800.0)

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        cls_id = int(classes[i])
        label = VISDRONE_NAMES.get(cls_id, str(cls_id))
        if confs is not None:
            label = f"{label} {confs[i]:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty1 = max(0, y1 - th - 4)
        cv2.rectangle(out, (x1, ty1), (x1 + tw + 4, ty1 + th + 4), color, -1)
        cv2.putText(out, label, (x1 + 2, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def select_five_diverse_images(test_images_dir: Path, test_labels_dir: Path) -> list[Path]:
    """Select 5 diverse test images with many small objects (crowded, highway, pedestrian, mixed)."""
    candidates = []
    for img_p in sorted(test_images_dir.glob("*.jpg")):
        lbl_p = test_labels_dir / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        lines = [l for l in lbl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if 25 <= len(lines) <= 90:
            classes = {int(l.split()[0]) for l in lines}
            if len(classes) >= 4:
                candidates.append((len(classes), len(lines), img_p))
    candidates.sort(key=lambda x: (-x[0], -x[1]))
    # Pick 5 spread across the sorted list for visual diversity
    step = max(1, len(candidates) // 5)
    selected = [candidates[i * step][2] for i in range(5)]
    return selected


def generate_sample_comparisons(baseline_model: YOLO, finetuned_model: YOLO, selected_imgs: list[Path],
                                test_labels_dir: Path, out_dir: Path, conf_vis: float = 0.25):
    """Create 5 side-by-side (Ground Truth | Baseline | Fine-Tuned) comparison images and collect confidences."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_stats = []

    for idx, img_p in enumerate(selected_imgs, start=1):
        bgr = cv2.imread(str(img_p))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        gt_cls, gt_boxes = load_yolo_gt(test_labels_dir / f"{img_p.stem}.txt", w, h)

        # Baseline prediction
        b_res = baseline_model.predict(source=bgr, imgsz=640, conf=conf_vis, iou=0.6, device="0", verbose=False)[0]
        if b_res.boxes is not None and len(b_res.boxes) > 0:
            b_xyxy = b_res.boxes.xyxy.cpu().numpy()
            b_conf = b_res.boxes.conf.cpu().numpy()
            b_cls_raw = b_res.boxes.cls.cpu().numpy().astype(int)
            keep = [i for i, c in enumerate(b_cls_raw) if int(c) in COCO_TO_VISDRONE]
            b_xyxy = b_xyxy[keep]
            b_conf = b_conf[keep]
            b_cls = np.array([COCO_TO_VISDRONE[int(b_cls_raw[i])] for i in keep], dtype=int)
        else:
            b_xyxy, b_conf, b_cls = np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)

        # Fine-tuned prediction
        f_res = finetuned_model.predict(source=bgr, imgsz=640, conf=conf_vis, iou=0.6, device="0", verbose=False)[0]
        if f_res.boxes is not None and len(f_res.boxes) > 0:
            f_xyxy = f_res.boxes.xyxy.cpu().numpy()
            f_conf = f_res.boxes.conf.cpu().numpy()
            f_cls = f_res.boxes.cls.cpu().numpy().astype(int)
        else:
            f_xyxy, f_conf, f_cls = np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)

        img_gt = draw_boxes(rgb, gt_boxes, gt_cls, None, color=(34, 197, 94))
        img_base = draw_boxes(rgb, b_xyxy, b_cls, b_conf, color=(239, 68, 68))
        img_ft = draw_boxes(rgb, f_xyxy, f_cls, f_conf, color=(59, 130, 246))

        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        axes[0].imshow(img_gt)
        axes[0].set_title(f"Ground Truth ({len(gt_cls)} objects)", fontweight="bold")
        axes[0].axis("off")

        axes[1].imshow(img_base)
        b_mean_c = float(np.mean(b_conf)) if len(b_conf) else 0.0
        axes[1].set_title(f"Baseline YOLOv8n ({len(b_cls)} dets, avg conf={b_mean_c:.2f})", fontweight="bold")
        axes[1].axis("off")

        axes[2].imshow(img_ft)
        f_mean_c = float(np.mean(f_conf)) if len(f_conf) else 0.0
        axes[2].set_title(f"Fine-Tuned YOLOv8n ({len(f_cls)} dets, avg conf={f_mean_c:.2f})", fontweight="bold")
        axes[2].axis("off")

        fig.suptitle(f"Sample {idx}: {img_p.name} ({w}x{h})", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(out_dir / f"sample_{idx}_comparison.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        sample_stats.append({
            "sample": f"Sample {idx}",
            "image": img_p.name,
            "gt_count": int(len(gt_cls)),
            "baseline_count": int(len(b_cls)),
            "finetuned_count": int(len(f_cls)),
            "baseline_avg_conf": round(b_mean_c, 4),
            "finetuned_avg_conf": round(f_mean_c, 4),
        })
    return sample_stats


def plot_training_curves(results_csv: Path, out_path: Path):
    """Plot training and validation loss curves + validation mAP progression."""
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    epochs = df["epoch"]

    # Box Loss
    axes[0, 0].plot(epochs, df["train/box_loss"], label="Train Box Loss", marker="o", markersize=3)
    axes[0, 0].plot(epochs, df["val/box_loss"], label="Val Box Loss", marker="s", markersize=3)
    axes[0, 0].set_title("Box Regression Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Cls Loss
    axes[0, 1].plot(epochs, df["train/cls_loss"], label="Train Cls Loss", marker="o", markersize=3)
    axes[0, 1].plot(epochs, df["val/cls_loss"], label="Val Cls Loss", marker="s", markersize=3)
    axes[0, 1].set_title("Classification Loss")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # DFL Loss
    axes[1, 0].plot(epochs, df["train/dfl_loss"], label="Train DFL Loss", marker="o", markersize=3)
    axes[1, 0].plot(epochs, df["val/dfl_loss"], label="Val DFL Loss", marker="s", markersize=3)
    axes[1, 0].set_title("Distribution Focal Loss (DFL)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # Validation mAP
    axes[1, 1].plot(epochs, df["metrics/mAP50(B)"], label="Val mAP@0.5", marker="o", markersize=3, color="#2563eb")
    axes[1, 1].plot(epochs, df["metrics/mAP50-95(B)"], label="Val mAP@0.5:0.95", marker="s", markersize=3, color="#16a34a")
    axes[1, 1].set_title("Validation mAP Progression")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("mAP")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    fig.suptitle("YOLOv8n Fine-Tuning on VisDrone2019-DET: Training & Validation Curves", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_performance_comparison(base: dict, ft: dict, out_path: Path):
    """Plot overall and per-class comparison between Baseline and Fine-Tuned YOLOv8n."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Overall metrics
    metric_labels = ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95", "Small-Obj\nRecall (@0.25)"]
    base_vals = [
        base["precision"], base["recall"], base["mAP50"], base["mAP50_95"],
        base["operational_conf_025"]["small_object_recall_025"],
    ]
    ft_vals = [
        ft["precision"], ft["recall"], ft["mAP50"], ft["mAP50_95"],
        ft["operational_conf_025"]["small_object_recall_025"],
    ]
    x = np.arange(len(metric_labels))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, base_vals, w, label="Baseline YOLOv8n (COCO)", color="#ef4444", alpha=0.85)
    b2 = axes[0].bar(x + w / 2, ft_vals, w, label="Fine-Tuned YOLOv8n (VisDrone)", color="#2563eb", alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_labels)
    axes[0].set_ylim(0, max(ft_vals) * 1.22)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Overall Test Set Performance", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8)

    # Per-class mAP@0.5
    classes = list(VISDRONE_NAMES.values())
    b_cls_vals = [base["per_class"].get(c, {}).get("mAP50", 0.0) for c in classes]
    f_cls_vals = [ft["per_class"].get(c, {}).get("mAP50", 0.0) for c in classes]
    x2 = np.arange(len(classes))
    axes[1].bar(x2 - w / 2, b_cls_vals, w, label="Baseline", color="#ef4444", alpha=0.85)
    axes[1].bar(x2 + w / 2, f_cls_vals, w, label="Fine-Tuned", color="#2563eb", alpha=0.85)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(classes, rotation=35, ha="right")
    axes[1].set_ylabel("mAP@0.5")
    axes[1].set_title("Per-Class mAP@0.5 on VisDrone Test Set", fontweight="bold")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confidence_comparison(baseline_model: YOLO, finetuned_model: YOLO, test_images_dir: Path, out_path: Path):
    """Compare detection confidence score distributions across 200 test images."""
    img_paths = sorted(test_images_dir.glob("*.jpg"))[:200]
    b_confs, f_confs = [], []
    for p in img_paths:
        br = baseline_model.predict(source=str(p), imgsz=640, conf=0.25, iou=0.6, device="0", verbose=False)[0]
        if br.boxes is not None and len(br.boxes) > 0:
            raw_cls = br.boxes.cls.cpu().numpy().astype(int)
            confs = br.boxes.conf.cpu().numpy()
            b_confs.extend([float(confs[i]) for i, c in enumerate(raw_cls) if int(c) in COCO_TO_VISDRONE])
        fr = finetuned_model.predict(source=str(p), imgsz=640, conf=0.25, iou=0.6, device="0", verbose=False)[0]
        if fr.boxes is not None and len(fr.boxes) > 0:
            f_confs.extend(fr.boxes.conf.cpu().numpy().tolist())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    bins = np.linspace(0.25, 1.0, 20)
    axes[0].hist(b_confs, bins=bins, alpha=0.65, label=f"Baseline (n={len(b_confs)}, mean={np.mean(b_confs):.3f})", color="#ef4444", density=True)
    axes[0].hist(f_confs, bins=bins, alpha=0.65, label=f"Fine-Tuned (n={len(f_confs)}, mean={np.mean(f_confs):.3f})", color="#2563eb", density=True)
    axes[0].set_xlabel("Detection Confidence Score")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Confidence Score Distribution (conf >= 0.25)", fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].boxplot([b_confs, f_confs], tick_labels=["Baseline\nYOLOv8n", "Fine-Tuned\nYOLOv8n"], showmeans=True)
    axes[1].set_ylabel("Confidence Score")
    axes[1].set_title("Confidence Score Spread & Mean", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    test_imgs = Path("datasets/VisDrone/images/test")
    test_lbls = Path("datasets/VisDrone/labels/test")
    best_pt = "training_files/best.pt"
    results_csv = Path("training_files/results.csv")

    base_model = YOLO("yolov8n.pt")
    ft_model = YOLO(best_pt)

    selected = select_five_diverse_images(test_imgs, test_lbls)
    sample_stats = generate_sample_comparisons(base_model, ft_model, selected, test_lbls, Path("detection_results"))
    Path("detection_results/sample_stats.json").write_text(json.dumps(sample_stats, indent=2), encoding="utf-8")

    Path("performance_comparison").mkdir(parents=True, exist_ok=True)
    plot_training_curves(results_csv, Path("performance_comparison/training_loss_curves.png"))

    base_m = json.loads(Path("model_evaluation/baseline_metrics.json").read_text(encoding="utf-8"))
    ft_m = json.loads(Path("model_evaluation/finetuned_metrics.json").read_text(encoding="utf-8"))
    plot_performance_comparison(base_m, ft_m, Path("performance_comparison/performance_comparison.png"))
    plot_confidence_comparison(base_model, ft_model, test_imgs, Path("performance_comparison/confidence_comparison.png"))
    print("All visualizations generated successfully!")
