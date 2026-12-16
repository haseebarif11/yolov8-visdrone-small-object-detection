"""Task 3: Evaluate fine-tuned YOLOv8n on VisDrone test set and compare with baseline."""

import csv
import json
from pathlib import Path

from eval_utils import VISDRONE_NAMES, evaluate_model_on_visdrone

if __name__ == "__main__":
    best_weights = "training_files/best.pt"
    ft_summary = evaluate_model_on_visdrone(
        weights_path=best_weights,
        test_images_dir="datasets/VisDrone/images/test",
        test_labels_dir="datasets/VisDrone/labels/test",
        output_json_path="model_evaluation/finetuned_metrics.json",
        class_map=None,
        imgsz=640,
        conf_thres=0.001,
        iou_thres=0.6,
        device="0",
        model_label="Fine-Tuned YOLOv8n (VisDrone)",
    )

    base = json.loads(Path("model_evaluation/baseline_metrics.json").read_text(encoding="utf-8"))
    ft = ft_summary

    rows = [
        ("Precision", base["precision"], ft["precision"], round(ft["precision"] - base["precision"], 4)),
        ("Recall", base["recall"], ft["recall"], round(ft["recall"] - base["recall"], 4)),
        ("mAP@0.5", base["mAP50"], ft["mAP50"], round(ft["mAP50"] - base["mAP50"], 4)),
        ("mAP@0.5:0.95", base["mAP50_95"], ft["mAP50_95"], round(ft["mAP50_95"] - base["mAP50_95"], 4)),
        ("Inference Time (ms)", base["inference_time_ms"], ft["inference_time_ms"], round(ft["inference_time_ms"] - base["inference_time_ms"], 2)),
        ("FPS (Inference)", base["fps_inference"], ft["fps_inference"], round(ft["fps_inference"] - base["fps_inference"], 2)),
        ("Small Object Recall (@0.25)", base["operational_conf_025"]["small_object_recall_025"], ft["operational_conf_025"]["small_object_recall_025"],
         round(ft["operational_conf_025"]["small_object_recall_025"] - base["operational_conf_025"]["small_object_recall_025"], 4)),
        ("Precision (@0.25)", base["operational_conf_025"]["precision_025"], ft["operational_conf_025"]["precision_025"],
         round(ft["operational_conf_025"]["precision_025"] - base["operational_conf_025"]["precision_025"], 4)),
        ("Recall (@0.25)", base["operational_conf_025"]["recall_025"], ft["operational_conf_025"]["recall_025"],
         round(ft["operational_conf_025"]["recall_025"] - base["operational_conf_025"]["recall_025"], 4)),
    ]

    for out_dir in [Path("model_evaluation"), Path("performance_comparison")]:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "overall_comparison.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Metric", "Baseline YOLOv8n", "Fine-Tuned YOLOv8n", "Absolute Change"])
            w.writerows(rows)

        with open(out_dir / "per_class_comparison.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "Class ID", "Class Name",
                "Baseline Precision", "Fine-Tuned Precision",
                "Baseline Recall", "Fine-Tuned Recall",
                "Baseline mAP@0.5", "Fine-Tuned mAP@0.5",
                "Baseline mAP@0.5:0.95", "Fine-Tuned mAP@0.5:0.95",
            ])
            for cid, cname in VISDRONE_NAMES.items():
                b_c = base["per_class"].get(cname, {})
                f_c = ft["per_class"].get(cname, {})
                w.writerow([
                    cid, cname,
                    b_c.get("precision", 0.0), f_c.get("precision", 0.0),
                    b_c.get("recall", 0.0), f_c.get("recall", 0.0),
                    b_c.get("mAP50", 0.0), f_c.get("mAP50", 0.0),
                    b_c.get("mAP50_95", 0.0), f_c.get("mAP50_95", 0.0),
                ])

    print("Saved comparison CSVs to model_evaluation/ and performance_comparison/")
