"""Shared evaluation utilities for YOLOv8 on VisDrone2019-DET test set."""

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import DetMetrics, box_iou

VISDRONE_NAMES = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}

# Mapping from COCO 80-class IDs to VisDrone 10-class IDs for zero-shot baseline evaluation.
# COCO classes: 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
COCO_TO_VISDRONE = {
    0: 0,  # person -> pedestrian
    1: 2,  # bicycle -> bicycle
    2: 3,  # car -> car
    3: 9,  # motorcycle -> motor
    5: 8,  # bus -> bus
    7: 5,  # truck -> truck
}


def match_predictions(pred_classes: np.ndarray, true_classes: np.ndarray, iou: np.ndarray, iouv: np.ndarray) -> np.ndarray:
    """Match predictions to ground truth across IoU thresholds (Ultralytics-compatible greedy matching)."""
    correct = np.zeros((len(pred_classes), len(iouv)), dtype=bool)
    if len(pred_classes) == 0 or len(true_classes) == 0:
        return correct
    iou_masked = iou * (true_classes[:, None] == pred_classes[None, :])
    for i, threshold in enumerate(iouv):
        matches = np.nonzero(iou_masked >= threshold)
        if matches[0].shape[0]:
            matches_arr = np.concatenate((np.stack(matches, 1), iou_masked[matches[0], matches[1]][:, None]), 1)
            if matches_arr.shape[0] > 1:
                matches_arr = matches_arr[matches_arr[:, 2].argsort()[::-1]]
                matches_arr = matches_arr[np.unique(matches_arr[:, 1], return_index=True)[1]]
                matches_arr = matches_arr[np.unique(matches_arr[:, 0], return_index=True)[1]]
            correct[matches_arr[:, 1].astype(int), i] = True
    return correct


def load_yolo_gt(label_path: Path, img_w: int, img_h: int):
    """Load YOLO normalized labels and convert to [cls, x1, y1, x2, y2] in pixel coordinates."""
    if not label_path.exists():
        raise FileNotFoundError(f"Missing ground-truth annotation file: {label_path}")
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return np.zeros((0,), dtype=int), np.zeros((0, 4), dtype=np.float32)
    cls_list = []
    box_list = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        c = int(parts[0])
        xc, yc, w, h = map(float, parts[1:5])
        x1 = (xc - w / 2.0) * img_w
        y1 = (yc - h / 2.0) * img_h
        x2 = (xc + w / 2.0) * img_w
        y2 = (yc + h / 2.0) * img_h
        cls_list.append(c)
        box_list.append([x1, y1, x2, y2])
    if not cls_list:
        return np.zeros((0,), dtype=int), np.zeros((0, 4), dtype=np.float32)
    return np.array(cls_list, dtype=int), np.array(box_list, dtype=np.float32)


def evaluate_model_on_visdrone(
    weights_path: str,
    test_images_dir: str,
    test_labels_dir: str,
    output_json_path: str,
    class_map: dict[int, int] | None = None,
    imgsz: int = 640,
    conf_thres: float = 0.001,
    iou_thres: float = 0.6,
    device: str = "0",
    model_label: str = "Model",
) -> dict:
    """Evaluate a YOLOv8 model on VisDrone test set with exact DetMetrics and batch=1 latency."""
    model = YOLO(weights_path)
    img_paths = sorted(Path(test_images_dir).glob("*.jpg"))
    lbl_dir = Path(test_labels_dir)

    iouv = np.linspace(0.5, 0.95, 10)
    metrics = DetMetrics(names=VISDRONE_NAMES)

    # Warmup GPU with 10 images
    for p in img_paths[:10]:
        model.predict(source=str(p), imgsz=imgsz, conf=conf_thres, iou=iou_thres, device=device, verbose=False)

    inf_times_ms = []
    e2e_times_ms = []

    # Small object (<32x32 in 640x640 normalized => area < (32/640)^2 = 0.0025 of image) stats at conf>=0.25, IoU>=0.5
    small_gt_total = 0
    small_gt_detected = 0
    all_gt_total = 0
    all_gt_detected_025 = 0
    all_pred_025 = 0
    all_tp_025 = 0

    for idx, img_path in enumerate(img_paths):
        im = cv2.imread(str(img_path))
        img_h, img_w = im.shape[:2]
        gt_cls, gt_boxes = load_yolo_gt(lbl_dir / f"{img_path.stem}.txt", img_w, img_h)

        t0 = time.perf_counter()
        results = model.predict(source=im, imgsz=imgsz, conf=conf_thres, iou=iou_thres, device=device, verbose=False)
        t1 = time.perf_counter()

        res = results[0]
        speed = res.speed  # dict with preprocess, inference, postprocess in ms
        inf_times_ms.append(float(speed["inference"]))
        e2e_times_ms.append((t1 - t0) * 1000.0)

        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            pred_xyxy = boxes.xyxy.cpu().numpy()
            pred_conf = boxes.conf.cpu().numpy()
            pred_cls_raw = boxes.cls.cpu().numpy().astype(int)

            if class_map is not None:
                keep = [i for i, c in enumerate(pred_cls_raw) if int(c) in class_map]
                if keep:
                    pred_xyxy = pred_xyxy[keep]
                    pred_conf = pred_conf[keep]
                    pred_cls = np.array([class_map[int(pred_cls_raw[i])] for i in keep], dtype=int)
                else:
                    pred_xyxy = np.zeros((0, 4), dtype=np.float32)
                    pred_conf = np.zeros((0,), dtype=np.float32)
                    pred_cls = np.zeros((0,), dtype=int)
            else:
                pred_cls = pred_cls_raw
        else:
            pred_xyxy = np.zeros((0, 4), dtype=np.float32)
            pred_conf = np.zeros((0,), dtype=np.float32)
            pred_cls = np.zeros((0,), dtype=int)

        # Sort predictions by descending confidence
        if len(pred_conf) > 0:
            order = np.argsort(-pred_conf)
            pred_xyxy = pred_xyxy[order]
            pred_conf = pred_conf[order]
            pred_cls = pred_cls[order]

        if len(gt_boxes) > 0 and len(pred_xyxy) > 0:
            iou_mat = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(pred_xyxy)).numpy()
            tp = match_predictions(pred_cls, gt_cls, iou_mat, iouv)
        else:
            tp = np.zeros((len(pred_cls), len(iouv)), dtype=bool)
            iou_mat = np.zeros((len(gt_boxes), len(pred_xyxy)), dtype=np.float32)

        metrics.update_stats(
            {
                "tp": tp,
                "conf": pred_conf,
                "pred_cls": pred_cls,
                "target_cls": gt_cls,
                "target_img": np.unique(gt_cls),
                "im_name": img_path.name,
            }
        )

        # Operational stats at conf >= 0.25, IoU >= 0.5
        all_gt_total += len(gt_cls)
        if len(gt_boxes) > 0:
            gt_area_frac = ((gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])) / float(img_w * img_h)
            small_mask = gt_area_frac < 0.0025  # equivalent to < 32x32 px at 640x640
            small_gt_total += int(small_mask.sum())
        else:
            small_mask = np.zeros((0,), dtype=bool)

        mask_025 = pred_conf >= 0.25
        all_pred_025 += int(mask_025.sum())
        if len(gt_boxes) > 0 and mask_025.any():
            p_cls_025 = pred_cls[mask_025]
            iou_025 = iou_mat[:, mask_025]
            iou_025_cls = iou_025 * (gt_cls[:, None] == p_cls_025[None, :])
            # Greedy 1-to-1 at IoU >= 0.5
            matches = np.nonzero(iou_025_cls >= 0.5)
            matched_gt = set()
            if matches[0].shape[0]:
                m_arr = np.concatenate((np.stack(matches, 1), iou_025_cls[matches[0], matches[1]][:, None]), 1)
                m_arr = m_arr[m_arr[:, 2].argsort()[::-1]]
                m_arr = m_arr[np.unique(m_arr[:, 1], return_index=True)[1]]
                m_arr = m_arr[np.unique(m_arr[:, 0], return_index=True)[1]]
                matched_gt = set(m_arr[:, 0].astype(int).tolist())
            all_tp_025 += len(matched_gt)
            all_gt_detected_025 += len(matched_gt)
            if len(small_mask) > 0:
                small_gt_detected += sum(1 for g_idx in matched_gt if small_mask[g_idx])

        if (idx + 1) % 400 == 0:
            print(f"[{model_label}] Processed {idx + 1}/{len(img_paths)} images...")

    metrics.process(save_dir=Path(output_json_path).parent, plot=False)
    mp, mr, map50, map50_95 = metrics.mean_results()

    mean_inf_ms = float(np.mean(inf_times_ms))
    mean_e2e_ms = float(np.mean(e2e_times_ms))
    fps_inf = 1000.0 / mean_inf_ms if mean_inf_ms > 0 else 0.0
    fps_e2e = 1000.0 / mean_e2e_ms if mean_e2e_ms > 0 else 0.0

    per_class = {}
    for i, cls_idx in enumerate(metrics.ap_class_index):
        c_p, c_r, c_ap50, c_ap = metrics.class_result(i)
        per_class[VISDRONE_NAMES[int(cls_idx)]] = {
            "class_id": int(cls_idx),
            "precision": round(float(c_p), 4),
            "recall": round(float(c_r), 4),
            "mAP50": round(float(c_ap50), 4),
            "mAP50_95": round(float(c_ap), 4),
        }

    summary = {
        "model_label": model_label,
        "weights": str(weights_path),
        "num_test_images": len(img_paths),
        "imgsz": imgsz,
        "conf_thres_eval": conf_thres,
        "iou_thres_nms": iou_thres,
        "precision": round(float(mp), 4),
        "recall": round(float(mr), 4),
        "mAP50": round(float(map50), 4),
        "mAP50_95": round(float(map50_95), 4),
        "inference_time_ms": round(mean_inf_ms, 2),
        "e2e_time_ms": round(mean_e2e_ms, 2),
        "fps_inference": round(fps_inf, 2),
        "fps_e2e": round(fps_e2e, 2),
        "operational_conf_025": {
            "total_gt_objects": all_gt_total,
            "total_predictions": all_pred_025,
            "true_positives_iou50": all_tp_025,
            "false_positives_iou50": all_pred_025 - all_tp_025,
            "precision_025": round(all_tp_025 / all_pred_025, 4) if all_pred_025 > 0 else 0.0,
            "recall_025": round(all_gt_detected_025 / all_gt_total, 4) if all_gt_total > 0 else 0.0,
            "small_gt_total": small_gt_total,
            "small_gt_detected": small_gt_detected,
            "small_object_recall_025": round(small_gt_detected / small_gt_total, 4) if small_gt_total > 0 else 0.0,
        },
        "per_class": per_class,
    }

    Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{model_label}] Done! P={summary['precision']:.4f}, R={summary['recall']:.4f}, mAP50={summary['mAP50']:.4f}, mAP50-95={summary['mAP50_95']:.4f}, Inf={summary['inference_time_ms']:.2f}ms ({summary['fps_inference']:.1f} FPS)")
    return summary
