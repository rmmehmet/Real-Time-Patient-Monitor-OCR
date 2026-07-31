# -*- coding: utf-8 -*-
"""
main.py
=======
RK3576/NPU entry point for this port of ../../new_method - identical
producer/consumer threaded video loop and CLI flags
(--every-n/--no-display/--no-screen-tracking/--vlm-bootstrap), plus the
RKNN-specific flags (--engine/--det-model/--rec-model/--char-dict/--core).
`pipeline.py`/`screen_tracker.py`/`annotate.py`/`video_source.py` are
UNCHANGED copies of the PC version - only `core/ocr_engine.py` differs
(RKNN backend via `core/engines.py`/`core/pp_ocr_pre_post.py`, both copied
in from rk3576_deploy/ - this new_method/ folder is fully self-contained,
takes nothing from outside itself, deployable on its own).

    python3 main.py --video "MH Vitals.mp4" --engine rknn-sim   # WSL/PC simulator
    python3 main.py --video 0 --no-display                      # real RK3576 board (--engine board is the default)

`--engine onnx`/`--engine rknn-sim` only work where onnxruntime/rknn-toolkit2
are installed (WSL/PC) - `--engine board` (the default) requires rknnlite
and only runs on the actual RK3576 device. `--det-model`/`--rec-model`/
`--char-dict` default to this folder's own `models/` (det_pp_en.rknn/
rec_pp_en.rknn/en_dict.txt).
"""
import argparse
import os
import queue
import sys
import threading
import time
import warnings

warnings.filterwarnings("ignore")

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "core"))
sys.path.insert(0, os.path.join(_HERE, "core", "role_classifier"))

import cv2

from annotate import draw_status_line, draw_vitals_panel
from ocr_engine import OCREngine
from pipeline import VitalsPipeline, decide_frame_kind
from profiler import FrameProfiler
from video_source import VideoSource

WINDOW_NAME = "new_method (RK3576) - Faz B"
_STOP = object()  # producer -> consumer sentinel: source ended.
_MODELS_DIR = os.path.join(_HERE, "models")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True, help="Video file, camera index, or RTSP URL")
    parser.add_argument("--every-n", type=int, default=1, help="Process every N frames")
    parser.add_argument("--no-display", action="store_true", help="Headless: no GUI window, print only")
    parser.add_argument(
        "--no-screen-tracking", action="store_true",
        help="Kill-switch: always full-detect every frame (Faz A behavior, for debug/comparison)",
    )
    parser.add_argument(
        "--vlm-bootstrap", action="store_true",
        help="Enable the Florence-2 cold-start hint (requires torch/transformers; result not yet consumed)",
    )
    parser.add_argument(
        "--engine", choices=["onnx", "rknn-sim", "board"], default="board",
        help="onnx/rknn-sim: WSL/PC simulation only. board: real RK3576 NPU (default, needs rknnlite).",
    )
    parser.add_argument("--det-model", default=os.path.join(_MODELS_DIR, "det_pp_en.rknn"))
    parser.add_argument("--rec-model", default=os.path.join(_MODELS_DIR, "rec_pp_en.rknn"))
    parser.add_argument("--char-dict", default=os.path.join(_MODELS_DIR, "en_dict.txt"))
    parser.add_argument(
        "--core", choices=["auto", "0", "1", "2", "0_1", "0_1_2", "all"], default="auto",
        help="--engine board only: which RK3576 NPU core(s) to run on - see rk3576_deploy/README.md",
    )
    parser.add_argument(
        "--profile", action="store_true",
        help="Per-stage timing report (Detection Preprocess/Inference/Postprocess, "
             "Recognition Preprocess/Inference/Decode) printed every frame + a summary at shutdown",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Print raw detect()/recognize() box counts + a text sample every frame, plus "
             "classify_frame's chrome/header/unknown counts - use this to diagnose "
             "'vitals={}' every frame (is detection finding nothing, or is OCR text just "
             "not matching any known label/pattern?)",
    )
    return parser.parse_args()


def _put_or_stop(work_queue: "queue.Queue", item, stop_event: threading.Event) -> bool:
    while not stop_event.is_set():
        try:
            work_queue.put(item, timeout=0.5)
            return True
        except queue.Full:
            continue
    return False


def _producer_loop(video, pipeline, process_every_n_frames, stop_event, work_queue, detect_profiler=None):
    frame_index = 0
    while not stop_event.is_set():
        ok, frame = video.read()
        if not ok:
            break
        frame_index += 1

        if frame_index % process_every_n_frames == 0:
            kind = decide_frame_kind(pipeline.tracker_state)
            if kind in ("full", "verify"):  # both need a real detect step
                dt_boxes = pipeline.detect(frame)
                if detect_profiler is not None:
                    detect_profiler.end_frame()
                pending = (kind, dt_boxes)
            else:  # "tracking" - no detect step on this thread at all
                pending = (kind, None)
        else:
            pending = None

        if not _put_or_stop(work_queue, (frame, pending), stop_event):
            return
    _put_or_stop(work_queue, _STOP, stop_event)


def main() -> None:
    args = parse_args()
    video_path = int(args.video) if str(args.video).isdigit() else args.video
    display = not args.no_display

    if display:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    # Two SEPARATE FrameProfiler instances, not one shared - detect() only
    # ever runs on the producer thread, recognize()/recognize_rois() only
    # ever on the consumer thread (see ocr_engine.OCREngine's own docstring
    # for why a single shared profiler would be unsafe here).
    detect_profiler = FrameProfiler() if args.profile else None
    recognize_profiler = FrameProfiler() if args.profile else None

    engine = OCREngine(
        engine_name=args.engine, det_model=args.det_model, rec_model=args.rec_model,
        char_dict_path=args.char_dict, core=args.core,
        detect_profiler=detect_profiler, recognize_profiler=recognize_profiler, debug=args.debug,
    )
    pipeline = VitalsPipeline(
        engine=engine,
        screen_tracking_enabled=not args.no_screen_tracking,
        vlm_bootstrap_enabled=args.vlm_bootstrap,
    )
    frame_count = 0
    prev_time = time.time()
    stop_event = threading.Event()
    work_queue = queue.Queue(maxsize=1)

    try:
        with VideoSource(video_path) as video:
            producer = threading.Thread(
                target=_producer_loop,
                args=(video, pipeline, args.every_n, stop_event, work_queue, detect_profiler),
                daemon=True,
            )
            producer.start()

            while True:
                item = work_queue.get()
                if item is _STOP:
                    print("Video finished or camera disconnected.")
                    break
                frame, pending = item
                frame_count += 1

                if pending is not None:
                    kind, payload = pending
                    if kind == "full":
                        result = pipeline.recognize_and_classify(frame, payload)
                    elif kind == "tracking":
                        result = pipeline.handle_tracking_frame(frame)
                    else:  # "verify"
                        result = pipeline.handle_verify_frame(frame, dt_boxes=payload)
                    if recognize_profiler is not None:
                        recognize_profiler.end_frame()
                    readable = {k: v["value"] for k, v in result.vitals.items()}
                    line = f"frame={frame_count} kind={kind} vitals={readable}"
                    if args.debug:
                        box_count = len(payload) if payload is not None else "-"
                        unknown_sample = [b.text for b in result.unknown[:10]]
                        line += (
                            f" | dt_boxes={box_count} chrome={len(result.chrome)}"
                            f" header={len(result.header)} unknown={len(result.unknown)}"
                            f" unknown_sample={unknown_sample}"
                        )
                    print(line)
                else:
                    result = None

                if display:
                    now = time.time()
                    fps = 1.0 / max(now - prev_time, 1e-6)
                    prev_time = now
                    output = frame.copy()
                    if result is not None:
                        draw_vitals_panel(output, result.vitals)
                    draw_status_line(output, f"FPS: {fps:.1f}")
                    cv2.imshow(WINDOW_NAME, output)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        stop_event.set()
                        break
    finally:
        stop_event.set()
        try:
            while True:
                work_queue.get_nowait()
        except queue.Empty:
            pass
        pipeline.close()
        if display:
            cv2.destroyAllWindows()
        if args.profile:
            print("\n===== DETECTION (producer thread) =====")
            detect_profiler.print_summary()
            print("\n===== RECOGNITION (consumer thread) =====")
            recognize_profiler.print_summary()


if __name__ == "__main__":
    main()
