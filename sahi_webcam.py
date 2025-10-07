"""
sahi_webcam.py

Run SAHI sliced predictions on a webcam feed (or video device).

Usage (from workspace root):
    python sahi_webcam.py --model best.pt

This script saves each sampled frame to a temp file, calls get_sliced_prediction,
exports a visualization image (prediction_visual.png) and displays it using OpenCV.

Notes:
- This approach writes a temp image per prediction (simpler and compatible with
  the SAHI helper used in your notebook). It's not the fastest path for real-time
  but works well for demos. To improve speed, reduce `--process-every-n-frames`.
"""
import argparse
import os
import tempfile
import time
import shutil

import cv2

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction


def parse_args():
    p = argparse.ArgumentParser(description="Run SAHI sliced predictions on webcam/video device")
    p.add_argument("--model", required=True, help="Path to trained model file (e.g. best.pt)")
    p.add_argument("--device", default="cpu", help="Device to run model on (e.g. cpu or cuda:0)")
    p.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    p.add_argument("--slice-h", type=int, default=256, help="Slice height for SAHI")
    p.add_argument("--slice-w", type=int, default=256, help="Slice width for SAHI")
    p.add_argument("--overlap-h", type=float, default=0.2, help="Overlap height ratio")
    p.add_argument("--overlap-w", type=float, default=0.2, help="Overlap width ratio")
    p.add_argument("--confidence", type=float, default=0.6, help="Confidence threshold")
    p.add_argument("--output-dir", default="demo_data", help="Directory to write prediction visuals")
    p.add_argument("--process-every-n-frames", type=int, default=8, help="Run prediction every N frames to reduce load")
    return p.parse_args()


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def main():
    args = parse_args()
    ensure_dir(args.output_dir)

    print(f"Loading detection model from {args.model} (device={args.device})...")
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=args.model,
        confidence_threshold=args.confidence,
        device=args.device,
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Unable to open camera index {args.camera}")
        return

    print("Press 'q' to quit. Predictions will run every {} frames.".format(args.process_every_n_frames))

    frame_idx = 0
    last_prediction_time = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera; exiting")
                break

            display_frame = frame.copy()

            # Only run heavy prediction every N frames
            if frame_idx % args.process_every_n_frames == 0:
                # write frame to temp file (SAHI helper in this repo worked with file paths)
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    tmp_path = tmp.name
                    cv2.imwrite(tmp_path, frame)

                try:
                    result = get_sliced_prediction(
                        tmp_path,
                        detection_model,
                        slice_height=args.slice_h,
                        slice_width=args.slice_w,
                        overlap_height_ratio=args.overlap_h,
                        overlap_width_ratio=args.overlap_w,
                    )

                    # Export visuals to output directory (the notebook used demo_data/prediction_visual.png)
                    result.export_visuals(export_dir=args.output_dir)
                    vis_path = os.path.join(args.output_dir, "prediction_visual.png")
                    if os.path.exists(vis_path):
                        vis = cv2.imread(vis_path)
                        if vis is not None:
                            display_frame = vis
                except Exception as e:
                    print(f"Prediction error: {e}")
                finally:
                    # remove the temp image file
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass

                last_prediction_time = time.time()

            # show the frame (prediction visual if available)
            cv2.imshow("SAHI Webcam", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            frame_idx += 1

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
