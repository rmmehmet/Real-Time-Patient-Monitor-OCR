"""
Raw PaddleOCR live test - NO preprocessing (no HSV, no ROI merge, no label-value matching).
Plays the video, runs PaddleOCR directly on each processed frame, draws detection boxes +
recognized text live in a window, and prints results to console. Nothing is saved to disk.

Usage:
    python raw_ocr_test.py --video monitor.mp4
    python raw_ocr_test.py --video monitor.mp4 --interval 0.5

    --video     path to input video file
    --interval  seconds between OCR runs (default 0.0 = every single frame, continuous).
                Raise this (e.g. 0.5) if you want the display to look smoother at the
                cost of OCR running less often.
    --lang      PaddleOCR language model (default "en")

Controls:
    q  -> quit
    space -> pause/resume
"""

import argparse
import time

import cv2
from paddleocr import PaddleOCR


def parse_args():
    p = argparse.ArgumentParser(description="Raw PaddleOCR live baseline test (no preprocessing)")
    p.add_argument("--video", required=True, help="Path to input video file")
    p.add_argument("--interval", type=float, default=0.0,
                    help="Seconds between OCR runs (default 0 = every frame)")
    p.add_argument("--lang", default="en", help="PaddleOCR language model to use")
    return p.parse_args()


def poly_to_bbox(poly):
    xs = [pt[0] for pt in poly]
    ys = [pt[1] for pt in poly]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


def draw_detections(frame, detections):
    for det in detections:
        x0, y0, x1, y1 = det["bbox"]
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
        label = f'{det["text"]} ({det["confidence"]:.2f})'
        cv2.putText(frame, label, (x0, max(0, y0 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    return frame


def main():
    args = parse_args()

    print("Loading PaddleOCR model (detection + recognition, no preprocessing)...")
    ocr = PaddleOCR(use_angle_cls=True, lang=args.lang, show_log=False)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    ocr_frame_interval = max(1, int(round(fps * args.interval)))

    window_name = "Raw PaddleOCR (no preprocessing)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    frame_idx = 0
    last_detections = []
    paused = False

    display_fps = 0.0
    fps_frame_count = 0
    fps_timer_start = time.time()

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("Video ended.")
                break

            # rolling display FPS, updated once per second
            fps_frame_count += 1
            now = time.time()
            if now - fps_timer_start >= 1.0:
                display_fps = fps_frame_count / (now - fps_timer_start)
                fps_frame_count = 0
                fps_timer_start = now

            if frame_idx % ocr_frame_interval == 0:
                t0 = time.time()
                result = ocr.ocr(frame, cls=True)
                elapsed = time.time() - t0

                last_detections = []
                if result and result[0]:
                    for poly, (text, conf) in result[0]:
                        last_detections.append({
                            "bbox": poly_to_bbox(poly),
                            "text": text,
                            "confidence": float(conf),
                        })

                timestamp_sec = frame_idx / fps
                print(f"[t={timestamp_sec:6.2f}s] ocr_time={elapsed:.3f}s "
                      f"detections={len(last_detections)}")
                for d in last_detections:
                    print(f"    {d['text']!r:20s} conf={d['confidence']:.2f} bbox={d['bbox']}")

            frame_idx += 1
            display_frame = draw_detections(frame.copy(), last_detections)
            cv2.putText(display_frame, f"FPS: {display_fps:.1f}", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        else:
            # keep last shown frame (with its FPS text already burned in) while paused
            pass

        cv2.imshow(window_name, display_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            paused = not paused

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()