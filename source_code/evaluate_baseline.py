"""Task 1: Evaluate pretrained YOLOv8n baseline on VisDrone2019-DET test set."""

from eval_utils import COCO_TO_VISDRONE, evaluate_model_on_visdrone

if __name__ == "__main__":
    evaluate_model_on_visdrone(
        weights_path="yolov8n.pt",
        test_images_dir="datasets/VisDrone/images/test",
        test_labels_dir="datasets/VisDrone/labels/test",
        output_json_path="model_evaluation/baseline_metrics.json",
        class_map=COCO_TO_VISDRONE,
        imgsz=640,
        conf_thres=0.001,
        iou_thres=0.6,
        device="0",
        model_label="Baseline YOLOv8n (COCO Pretrained)",
    )
