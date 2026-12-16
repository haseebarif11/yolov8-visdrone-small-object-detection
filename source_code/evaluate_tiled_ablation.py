"""Ablation: 2x2 Overlapping Tiled Inference (SAHI-style) at 640x640 using Fine-Tuned YOLOv8n (best.pt).

Boosts detection of tiny/occluded VisDrone classes (bicycle, people, tricycle, pedestrian)
by running the 640x640 detector on overlapping 2x2 tiles + full-frame context, then merging via NMS.
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO
from ultralytics.utils.metrics import DetMetrics, box_iou

from eval_utils import VISDRONE_NAMES, load_yolo_gt, match_predictions


def generate_tile_boxes(img_w: int, img_h: int, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    """Return full-frame box + 2x2 overlapping tile boxes (x1, y1, x2, y2)."""
    tiles = [(0, 0, img_w, img_h)]
    tw = int(img_w * (0.5 + overlap / 2.0))
    th = int(img_h * (0.5 + overlap / 2.0))
    xs = [0, max(0, img_w - tw)]
    ys = [0, max(0, img_h - th)]
    for y1 in ys:
        for x1 in xs:
            tiles.append((x1, y1, min(img_w, x1 + tw), min(img_h, y1 + th)))
    return tiles


def evaluate_tiled_visdrone(
    weights_path: str = "training_files/best.pt",
    test_images_dir: str = "datasets/VisDrone/images/test",
    test_labels_dir: str = "datasets/VisDrone/labels/test",
    output_json_path: str = "model_evaluation/tiled_ablation_metrics.json",
    imgsz: int = 640,
    conf_thres: float = 0.001,
    iou_thres: float = 0.6,
    device: str = "0",
) -> dict:
    model = YOLO(weights_path)
    img_paths = sorted(Path(test_images_dir).glob("*.jpg"))
    lbl_dir = Path(test_labels_dir)

    iouv = np.linspace(0.5, 0.95, 10)
    metrics = DetMetrics(names=VISDRONE_NAMES)

    # Warmup
    for p in img_paths[:5]:
        model.predict(source=str(p), imgsz=imgsz, conf=conf_thres, iou=iou_thres, device=device, verbose=False)

    e2e_times_ms = []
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
        tiles = generate_tile_boxes(img_w, img_h, overlap=0.2)
        crops = [im[y1:y2, x1:x2] for (x1, y1, x2, y2) in tiles]
        results = model.predict(source=crops, imgsz=imgsz, conf=conf_thres, iou=iou_thres, device=device, verbose=False)

        all_boxes, all_confs, all_cls = [], [], []
        for (x1, y1, _, _), res in zip(tiles, results):
            if res.boxes is not None and len(res.boxes) > 0:
                b = res.boxes.xyxy.cpu().numpy()
                b[:, [0, 2]] += x1
                b[:, [1, 3]] += y1
                all_boxes.append(b)
                all_confs.append(res.boxes.conf.cpu().numpy())
                all_cls.append(res.boxes.cls.cpu().numpy().astype(int))

        if all_boxes:
            cat_b = torch.from_numpy(np.concatenate(all_boxes, axis=0)).float()
            cat_c = torch.from_numpy(np.concatenate(all_confs, axis=0)).float()
            cat_cls = torch.from_numpy(np.concatenate(all_cls, axis=0)).long()
            # Class-aware batched NMS via coordinate offset
            max_wh = 4096.0
            offsets = cat_cls.float().unsqueeze(1) * max_wh
            keep = nms(cat_b + offsets, cat_c, iou_thres)
            pred_xyxy = cat_b[keep].numpy()
            pred_conf = cat_c[keep].numpy()
            pred_cls = cat_cls[keep].numpy().astype(int)
        else:
            pred_xyxy = np.zeros((0, 4), dtype=np.float32)
            pred_conf = np.zeros((0,), dtype=np.float32)
            pred_cls = np.zeros((0,), dtype=int)

        e2e_times_ms.append((time.perf_counter() - t0) * 1000.0)

        if len(pred_conf) > 0:
            order = np.argsort(-pred_conf)
            pred_xyxy, pred_conf, pred_cls = pred_xyxy[order], pred_conf[order], pred_cls[order]

        if len(gt_boxes) > 0 and len(pred_xyxy) > 0:
            iou_mat = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(pred_xyxy)).numpy()
            tp = match_predictions(pred_cls, gt_cls, iou_mat, iouv)
        else:
            tp = np.zeros((len(pred_cls), len(iouv)), dtype=bool)
            iou_mat = np.zeros((len(gt_boxes), len(pred_xyxy)), dtype=np.float32)

        metrics.update_stats({
            "tp": tp,
            "conf": pred_conf,
            "pred_cls": pred_cls,
            "target_cls": gt_cls,
            "target_img": np.unique(gt_cls),
            "im_name": img_path.name,
        })

        all_gt_total += len(gt_cls)
        if len(gt_boxes) > 0:
            gt_area_frac = ((gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])) / float(img_w * img_h)
            small_mask = gt_area_frac < 0.0025
            small_gt_total += int(small_mask.sum())
        else:
            small_mask = np.zeros((0,), dtype=bool)

        mask_025 = pred_conf >= 0.25
        all_pred_025 += int(mask_025.sum())
        if len(gt_boxes) > 0 and mask_025.any():
            p_cls_025 = pred_cls[mask_025]
            iou_025 = iou_mat[:, mask_025] * (gt_cls[:, None] == p_cls_025[None, :])
            matches = np.nonzero(iou_025 >= 0.5)
            matched_gt = set()
            if matches[0].shape[0]:
                m_arr = np.concatenate((np.stack(matches, 1), iou_025[matches[0], matches[1]][:, None]), 1)
                m_arr = m_arr[m_arr[:, 2].argsort()[::-1]]
                m_arr = m_arr[np.unique(m_arr[:, 1], return_index=True)[1]]
                m_arr = m_arr[np.unique(m_arr[:, 0], return_index=True)[1]]
                matched_gt = set(m_arr[:, 0].astype(int).tolist())
            all_tp_025 += len(matched_gt)
            all_gt_detected_025 += len(matched_gt)
            if len(small_mask) > 0:
                small_gt_detected += sum(1 for g_idx in matched_gt if small_mask[g_idx])

        if (idx + 1) % 400 == 0:
            print(f"[Tiled 2x2 YOLOv8n] Processed {idx + 1}/{len(img_paths)} images...")

    metrics.process(save_dir=Path(output_json_path).parent, plot=False)
    mp, mr, map50, map50_95 = metrics.mean_results()
    mean_e2e_ms = float(np.mean(e2e_times_ms))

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
        "model_label": "Fine-Tuned YOLOv8n (2x2 Tiled @ 640x640)",
        "weights": weights_path,
        "num_test_images": len(img_paths),
        "imgsz": imgsz,
        "precision": round(float(mp), 4),
        "recall": round(float(mr), 4),
        "mAP50": round(float(map50), 4),
        "mAP50_95": round(float(map50_95), 4),
        "e2e_time_ms": round(mean_e2e_ms, 2),
        "fps_e2e": round(1000.0 / mean_e2e_ms, 2) if mean_e2e_ms > 0 else 0.0,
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
    print(f"[Tiled 2x2 YOLOv8n] Done! P={summary['precision']:.4f}, R={summary['recall']:.4f}, mAP50={summary['mAP50']:.4f}, mAP50-95={summary['mAP50_95']:.4f}, SmallRecall@0.25={summary['operational_conf_025']['small_object_recall_025']:.4f}, E2E={summary['e2e_time_ms']:.2f}ms ({summary['fps_e2e']:.1f} FPS)")
    return summary


if __name__ == "__main__":
    evaluate_tiled_visdrone(
        weights_path="submission/training_files/best.pt",
        output_json_path="work/tiled_ablation_metrics.json",
    )
