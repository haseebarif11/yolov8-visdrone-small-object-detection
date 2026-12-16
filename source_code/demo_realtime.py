"""Task 5: Real-time object detection demo supporting live webcam (VideoCapture(0)) or genuine continuous video file."""

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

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

PALETTE = [
    (34, 197, 94), (59, 130, 246), (249, 115, 22), (236, 72, 153),
    (168, 85, 247), (234, 179, 8), (20, 184, 166), (239, 68, 68),
    (14, 165, 233), (132, 204, 22),
]


def run_realtime_demo(
    weights_path: str,
    source: str,
    output_video_path: str,
    duration_sec: int = 18,
    conf_thres: float = 0.25,
    iou_thres: float = 0.6,
    imgsz: int = 640,
    device: str = "0",
    show_window: bool = False,
):
    """Run real-time YOLOv8 inference on webcam (0) or video file and record an MP4 demonstration."""
    model = YOLO(weights_path)
    cap_source = 0 if str(source).lower() in ("0", "webcam") else str(source)
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if not fps_in or fps_in <= 1.0 or fps_in > 120.0:
        fps_in = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    max_frames = int(round(duration_sec * fps_in))

    Path(output_video_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video_path, fourcc, fps_in, (width, height))

    ret, first_frame = cap.read()
    if not ret:
        cap.release()
        writer.release()
        raise RuntimeError(f"Failed to read initial frame from source: {source}")

    # GPU warmup before timing
    model.predict(source=first_frame, imgsz=imgsz, conf=conf_thres, iou=iou_thres, device=device, verbose=False)

    frame_idx = 0
    inf_times = []
    frame = first_frame
    while frame_idx < max_frames:
        t0 = time.perf_counter()
        res = model.predict(source=frame, imgsz=imgsz, conf=conf_thres, iou=iou_thres, device=device, verbose=False)[0]
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        inf_ms = float(res.speed["inference"]) if hasattr(res, "speed") and "inference" in res.speed else e2e_ms
        inf_times.append(inf_ms)
        live_fps = 1000.0 / max(e2e_ms, 0.1)

        n_det = 0
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            n_det = len(clss)
            for box, c, cid in zip(xyxy, confs, clss):
                x1, y1, x2, y2 = map(int, box)
                color = PALETTE[int(cid) % len(PALETTE)]
                lbl = f"{VISDRONE_NAMES.get(int(cid), str(cid))} {c:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                ty = max(0, y1 - th - 4)
                cv2.rectangle(frame, (x1, ty), (x1 + tw + 4, ty + th + 4), color, -1)
                cv2.putText(frame, lbl, (x1 + 2, ty + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        # HUD overlay with live FPS, inference time (ms), and object count
        cv2.rectangle(frame, (12, 12), (680, 62), (15, 23, 42), -1)
        cv2.putText(
            frame,
            f"YOLOv8n-VisDrone | FPS: {live_fps:.1f} | Inf: {inf_ms:.1f} ms | Objects: {n_det}",
            (22, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (56, 189, 248),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)
        if show_window:
            cv2.imshow("YOLOv8n VisDrone Real-Time Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1
        ret, frame = cap.read()
        if not ret:
            break

    cap.release()
    writer.release()
    if show_window:
        cv2.destroyAllWindows()

    avg_inf = sum(inf_times) / len(inf_times) if inf_times else 0.0
    print(f"Saved {frame_idx} frames ({frame_idx/fps_in:.1f}s @ {fps_in:.1f} FPS) to {output_video_path} | Avg inference: {avg_inf:.2f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time YOLOv8n VisDrone detection demo")
    parser.add_argument("--weights", default="training_files/best.pt", help="Path to fine-tuned weights (best.pt)")
    parser.add_argument("--source", default="work/aerial_traffic_input.mp4", help="'webcam' (0) or path to video file")
    parser.add_argument("--output", default="work/demo_realtime_detection.mp4", help="Output MP4 path")
    parser.add_argument("--duration", type=int, default=18, help="Duration in seconds (15-20s recommended)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--show", action="store_true", help="Display live OpenCV window")
    args = parser.parse_args()

    run_realtime_demo(
        weights_path=args.weights,
        source=args.source,
        output_video_path=args.output,
        duration_sec=args.duration,
        conf_thres=args.conf,
        show_window=args.show,
    )
