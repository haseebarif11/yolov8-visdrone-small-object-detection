"""Compute density-stratified (<20, 20-50, >50 GT objects/image) Recall@0.25 and mAP@0.5 on VisDrone test set."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import DetMetrics, box_iou

from eval_utils import COCO_TO_VISDRONE, VISDRONE_NAMES, load_yolo_gt, match_predictions


def eval_by_density(weights_path: str, class_map: dict[int, int] | None = None) -> dict:
    model = YOLO(weights_path)
    img_paths = sorted(Path("datasets/VisDrone/images/test").glob("*.jpg"))
    lbl_dir = Path("datasets/VisDrone/labels/test")
    iouv = np.linspace(0.5, 0.95, 10)

    buckets = {
        "<20": {"metrics": DetMetrics(names=VISDRONE_NAMES), "imgs": 0, "gt": 0, "tp025": 0},
        "20-50": {"metrics": DetMetrics(names=VISDRONE_NAMES), "imgs": 0, "gt": 0, "tp025": 0},
        ">50": {"metrics": DetMetrics(names=VISDRONE_NAMES), "imgs": 0, "gt": 0, "tp025": 0},
    }

    for img_path in img_paths:
        im = cv2.imread(str(img_path))
        h, w = im.shape[:2]
        gt_cls, gt_boxes = load_yolo_gt(lbl_dir / f"{img_path.stem}.txt", w, h)
        n_gt = len(gt_cls)
        bkey = "<20" if n_gt < 20 else ("20-50" if n_gt <= 50 else ">50")

        res = model.predict(source=im, imgsz=640, conf=0.001, iou=0.6, device="0", verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            pred_xyxy = res.boxes.xyxy.cpu().numpy()
            pred_conf = res.boxes.conf.cpu().numpy()
            pred_cls_raw = res.boxes.cls.cpu().numpy().astype(int)
            if class_map is not None:
                keep = [i for i, c in enumerate(pred_cls_raw) if int(c) in class_map]
                pred_xyxy = pred_xyxy[keep]
                pred_conf = pred_conf[keep]
                pred_cls = np.array([class_map[int(pred_cls_raw[i])] for i in keep], dtype=int)
            else:
                pred_cls = pred_cls_raw
            order = np.argsort(-pred_conf)
            pred_xyxy, pred_conf, pred_cls = pred_xyxy[order], pred_conf[order], pred_cls[order]
        else:
            pred_xyxy, pred_conf, pred_cls = np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)

        if n_gt > 0 and len(pred_xyxy) > 0:
            iou_mat = box_iou(torch.from_numpy(gt_boxes), torch.from_numpy(pred_xyxy)).numpy()
            tp = match_predictions(pred_cls, gt_cls, iou_mat, iouv)
        else:
            tp = np.zeros((len(pred_cls), len(iouv)), dtype=bool)
            iou_mat = np.zeros((n_gt, len(pred_xyxy)), dtype=np.float32)

        b = buckets[bkey]
        b["imgs"] += 1
        b["gt"] += n_gt
        b["metrics"].update_stats({
            "tp": tp, "conf": pred_conf, "pred_cls": pred_cls,
            "target_cls": gt_cls, "target_img": np.unique(gt_cls), "im_name": img_path.name,
        })

        mask_025 = pred_conf >= 0.25
        if n_gt > 0 and mask_025.any():
            iou_025 = iou_mat[:, mask_025] * (gt_cls[:, None] == pred_cls[mask_025][None, :])
            matches = np.nonzero(iou_025 >= 0.5)
            if matches[0].shape[0]:
                m_arr = np.concatenate((np.stack(matches, 1), iou_025[matches[0], matches[1]][:, None]), 1)
                m_arr = m_arr[m_arr[:, 2].argsort()[::-1]]
                m_arr = m_arr[np.unique(m_arr[:, 1], return_index=True)[1]]
                m_arr = m_arr[np.unique(m_arr[:, 0], return_index=True)[1]]
                b["tp025"] += len(m_arr)

    out = {}
    for k, b in buckets.items():
        b["metrics"].process(save_dir=Path("work"), plot=False)
        mp, mr, map50, map50_95 = b["metrics"].mean_results()
        out[k] = {
            "images": b["imgs"],
            "gt_objects": b["gt"],
            "recall_025": round(b["tp025"] / b["gt"], 4) if b["gt"] else 0.0,
            "mAP50": round(float(map50), 4),
            "mAP50_95": round(float(map50_95), 4),
        }
    return out


if __name__ == "__main__":
    res = {
        "baseline": eval_by_density("yolov8n.pt", COCO_TO_VISDRONE),
        "finetuned": eval_by_density("submission/training_files/best.pt", None),
    }
    Path("work/density_comparison.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
