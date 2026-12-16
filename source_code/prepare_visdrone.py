"""Dataset preparation script: converts raw VisDrone2019-DET annotations to YOLO format.

Expected raw directory layout under `--raw-dir` (default: `datasets/VisDrone_raw`):
  VisDrone2019-DET-train/   (images/, annotations/)
  VisDrone2019-DET-val/     (images/, annotations/)
  VisDrone2019-DET-test-dev/(images/, annotations/)

Outputs YOLO-formatted splits under `--out-dir` (default: `datasets/VisDrone`),
matching `configs/VisDrone.yaml`:
  images/{train,val,test}/*.jpg
  labels/{train,val,test}/*.txt
"""

import argparse
import shutil
from pathlib import Path
from PIL import Image

VISDRONE_CLASSES = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}

DEFAULT_SPLITS = {
    "VisDrone2019-DET-train": "train",
    "VisDrone2019-DET-val": "val",
    "VisDrone2019-DET-test-dev": "test",
}


def convert_split(raw_split_dir: Path, out_dir: Path, split_name: str, copy_images: bool = True) -> dict:
    """Convert one VisDrone split to YOLO format while excluding ignored regions."""
    src_img_dir = raw_split_dir / "images"
    src_ann_dir = raw_split_dir / "annotations"
    if not src_img_dir.exists() or not src_ann_dir.exists():
        raise FileNotFoundError(f"Expected images/ and annotations/ inside {raw_split_dir}")

    dst_img_dir = out_dir / "images" / split_name
    dst_lbl_dir = out_dir / "labels" / split_name
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    img_files = sorted(src_img_dir.glob("*.jpg"))
    total_images = len(img_files)
    total_annotations = 0
    excluded_ignored = 0
    missing_annotations = 0
    invalid_lines = 0

    for img_path in img_files:
        ann_path = src_ann_dir / f"{img_path.stem}.txt"
        if not ann_path.exists():
            missing_annotations += 1
            raise FileNotFoundError(f"Missing raw annotation file for {img_path.name}: {ann_path}")

        with Image.open(img_path) as im:
            img_w, img_h = im.size
        dw, dh = 1.0 / img_w, 1.0 / img_h

        yolo_lines = []
        raw_text = ann_path.read_text(encoding="utf-8").strip()
        if raw_text:
            for line in raw_text.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 6:
                    invalid_lines += 1
                    continue
                try:
                    x, y, w, h = map(int, parts[:4])
                    score_flag = int(parts[4])
                    raw_cls = int(parts[5])
                except ValueError:
                    invalid_lines += 1
                    continue

                # Exclude ignored regions (score_flag == 0) and non-target classes (0=ignored, 11=others)
                if score_flag == 0 or raw_cls not in VISDRONE_CLASSES or w <= 0 or h <= 0:
                    excluded_ignored += 1
                    continue

                cls_id = raw_cls - 1  # Map VisDrone 1..10 -> YOLO 0..9
                xc = max(0.0, min(1.0, (x + w / 2.0) * dw))
                yc = max(0.0, min(1.0, (y + h / 2.0) * dh))
                wn = max(0.0, min(1.0, w * dw))
                hn = max(0.0, min(1.0, h * dh))
                yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")
                total_annotations += 1

        dst_img = dst_img_dir / img_path.name
        if copy_images:
            shutil.copy2(img_path, dst_img)
        else:
            img_path.replace(dst_img)

        (dst_lbl_dir / f"{img_path.stem}.txt").write_text("".join(yolo_lines), encoding="utf-8")

    return {
        "split": split_name,
        "images": total_images,
        "annotations_kept": total_annotations,
        "excluded_ignored": excluded_ignored,
        "missing_annotations": missing_annotations,
        "invalid_lines": invalid_lines,
    }


def prepare_visdrone(raw_dir: Path, out_dir: Path, copy_images: bool = True) -> list[dict]:
    """Convert train, val, and test splits from raw VisDrone2019-DET to YOLO format."""
    summaries = []
    for folder_name, split_name in DEFAULT_SPLITS.items():
        split_dir = raw_dir / folder_name
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing raw split directory: {split_dir}")
        stats = convert_split(split_dir, out_dir, split_name, copy_images=copy_images)
        summaries.append(stats)
        print(
            f"[{stats['split']}] images={stats['images']}, "
            f"annotations={stats['annotations_kept']}, "
            f"excluded_ignored={stats['excluded_ignored']}, "
            f"invalid_lines={stats['invalid_lines']}"
        )
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert VisDrone2019-DET annotations to YOLO format.")
    parser.add_argument("--raw-dir", type=Path, default=Path("datasets/VisDrone_raw"), help="Directory containing VisDrone2019-DET-* folders")
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/VisDrone"), help="Output YOLO dataset root (matches configs/VisDrone.yaml)")
    parser.add_argument("--move", action="store_true", help="Move images instead of copying")
    args = parser.parse_args()

    prepare_visdrone(args.raw_dir, args.out_dir, copy_images=not args.move)
