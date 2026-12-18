import sys
import time
from collections import Counter
from pathlib import Path

import cv2
from tqdm import tqdm
from ultralytics import YOLO

# Add project root to Python path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import (
    PROJECT_NAME,
    MODEL_PATH,
    DEVICE,
    IMAGE_SIZE,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    HALF_PRECISION,
    MAX_DETECTIONS,
    CLASS_IDS,
    DEFAULT_VIDEO,
    BASELINE_DIR,
)


def main():

    print("=" * 60)
    print(f"{PROJECT_NAME.upper()} - BASELINE DETECTION")
    print("=" * 60)

    video_path = DEFAULT_VIDEO

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    # -------------------------------------------------
    # LOAD PRETRAINED MODEL
    # -------------------------------------------------

    print("\nLoading pretrained YOLO model...")

    model = YOLO(str(MODEL_PATH))

    print(f"Model      : {MODEL_PATH.name}")
    print(f"Device     : {DEVICE}")
    print(f"Image Size : {IMAGE_SIZE}")
    print(f"Confidence : {CONFIDENCE_THRESHOLD}")
    print(f"FP16       : {HALF_PRECISION}")

    # -------------------------------------------------
    # LOAD VIDEO
    # -------------------------------------------------

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Unable to open input video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video metadata.")

    output_path = BASELINE_DIR / f"{video_path.stem}_baseline.mp4"

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Unable to create output video.")

    print("\nVIDEO INFORMATION")
    print("-" * 60)
    print(f"Video      : {video_path.name}")
    print(f"Resolution : {width} x {height}")
    print(f"FPS        : {fps:.2f}")
    print(f"Frames     : {total_frames}")
    print(f"Duration   : {total_frames / fps:.2f} seconds")

    # -------------------------------------------------
    # OBJECT DETECTION
    # -------------------------------------------------

    detection_counts = Counter()
    processed_frames = 0

    print("\nStarting baseline detection...\n")

    start_time = time.perf_counter()

    try:
        with tqdm(
            total=total_frames,
            desc="Processing",
            unit="frame",
        ) as progress:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                result = model.predict(
                    source=frame,
                    device=DEVICE,
                    imgsz=IMAGE_SIZE,
                    conf=CONFIDENCE_THRESHOLD,
                    iou=IOU_THRESHOLD,
                    half=HALF_PRECISION,
                    classes=CLASS_IDS,
                    max_det=MAX_DETECTIONS,
                    verbose=False,
                )[0]

                # Count detections by class
                if result.boxes is not None:

                    class_ids = (
                        result.boxes.cls.int().cpu().tolist()
                    )

                    for class_id in class_ids:
                        class_name = model.names[class_id]
                        detection_counts[class_name] += 1

                # Draw detection boxes
                annotated_frame = result.plot(
                    labels=True,
                    conf=True,
                    line_width=2,
                )

                writer.write(annotated_frame)

                processed_frames += 1
                progress.update(1)

    finally:
        cap.release()
        writer.release()

    elapsed_time = time.perf_counter() - start_time

    processing_fps = (
        processed_frames / elapsed_time
        if elapsed_time > 0 else 0
    )

    # -------------------------------------------------
    # FINAL RESULTS
    # -------------------------------------------------

    print("\n" + "=" * 60)
    print("BASELINE DETECTION COMPLETED")
    print("=" * 60)

    print(f"Processed Frames : {processed_frames}")
    print(f"Processing Time  : {elapsed_time:.2f} seconds")
    print(f"Processing FPS   : {processing_fps:.2f}")

    print("\nDETECTIONS ACROSS ALL FRAMES")
    print("-" * 60)

    for class_name, count in detection_counts.most_common():
        print(f"{class_name:<20}: {count}")

    print(f"\nTotal Detections : {sum(detection_counts.values())}")
    print(f"Output Video     : {output_path}")

    print("=" * 60)


if __name__ == "__main__":
    main()