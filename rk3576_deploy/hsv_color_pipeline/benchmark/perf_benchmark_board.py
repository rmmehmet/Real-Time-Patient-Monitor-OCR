# -*- coding: utf-8 -*-
"""
perf_benchmark_board.py
=========================
../pc_pipeline/benchmark/perf_benchmark.py'nin RK3576/RKNN (ya da WSL rknn-sim/
ONNX) karsiligi - infer_hsv_onnx_video.py'nin main()'de kullandigi GERCEK
uretici (Detection: detect_and_crop)/tuketici (Recognition: recognize_and_merge)
thread mimarisiyle throughput olcer (ocr_runner.py/benchmark_board.py'nin
kullandigi tek-thread'li, saniyede-bir-kare ornekleme DEGIL - o sadece
dogruluk icin process_frame()'i cagirir, gercek main()'in pipeline-parallelism
kazanimini yansitmaz).

Videoyu bastan sona, HER karede (aksi belirtilmedikce --every-n), headless
(ekran/kayit/klavye yok - main()'in donguru IO'su cikarilmis hali, bkz. _run()
asagida) calistirir, main() ile BIREBIR ayni sekilde uretici/tuketici icin
AYRI birer FrameProfiler kullanarak (bkz. main()'in profiler kurulum notu -
FrameProfiler'in ic sozlukleri iki thread'den ayni anda mutasyona ugramamali).

Output (bu klasorde):
    perf_report_board.csv   - PC'deki perf_report.csv ile AYNI sema: her
                              (thread, stage) icin bir satir - avg/min/max ms,
                              count, o thread'in kendi Frame Total'ina gore
                              yuzde (FrameProfiler.get_stage_summary())
    perf_summary_board.csv  - PC'deki perf_summary.csv ile AYNI sema: tek
                              satir - frames_processed, elapsed_s, overall_fps,
                              producer_frame_total_avg_ms,
                              consumer_frame_total_avg_ms (main()'in kapanista
                              yazdirdigi "===== TOPLAM ... =====" bloguyla ayni
                              sayilar)

ONEMLI: bu script sadece CSV uretir - gorsellestirme (PNG) icin
perf_visualize_board.py'yi calistir (matplotlib/pandas/seaborn gerektirir,
genelde kartta degil PC/WSL'de kurulu olur; CSV'leri karttan indirip orada
calistirmak yeterli).

ONEMLI (performans sayilarinin anlami): --engine board disindaki motorlar
(onnx/rknn-sim) sadece WSL/PC'de mantik dogrulamasi icindir - gercek NPU
hizini YANSITMAZ (bkz. README.md). FPS/stage-suresi iddialari sadece
--engine board ile, GERCEK kartta olculdugunde gecerlidir.

KULLANIM (ONNX ile, mantik dogrulama - Windows/WSL'de de calisir):
    python perf_benchmark_board.py --engine onnx \
        --det-model ./onnx_out/det.onnx --rec-model ./onnx_out/rec.onnx \
        --char-dict ./latin_dict.txt

KULLANIM (GERCEK RK3576 KARTINDA):
    python3 perf_benchmark_board.py --engine board \
        --det-model ./models/det_pp_en.rknn --rec-model ./models/rec_pp_en.rknn \
        --char-dict ./models/en_dict.txt --core auto

--video verilmezse bu klasordeki "MH Vitals.mp4" kullanilir.
"""
import argparse
import csv
import os
import queue
import sys
import threading
import time
import warnings

warnings.filterwarnings("ignore")

import cv2

_PIPELINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PIPELINE_ROOT)  # infer_hsv_onnx_video.py lives here
sys.path.insert(0, os.path.join(_PIPELINE_ROOT, "core"))  # engines.py/screen_tracker.py/profiler.py live here

import screen_tracker
from engines import build_engine
from infer_hsv_onnx_video import (
    ACTIVE_CHANNELS_DEFAULT, EXPECTED_LABELS, LABEL_MATCH_QUORUM_RATIO,
    LABEL_POSITION_TOLERANCE_PX, LABEL_SIMILARITY_THRESHOLD, MIN_CONFIDENCE_DEFAULT,
    REC_BATCH_SIZE, SCREEN_CHANGE_CHECK_INTERVAL_SEC,
    _decide_frame_kind, _maybe_build_reference, _recognize_tracking_frame, _recognize_verify_frame,
    detect_and_crop, load_char_dict, recognize_and_merge,
)
from profiler import FrameProfiler

_STOP = object()


def _detection_producer_loop(
    cap, engine, active_channels, process_every_n_frames, profiler, work_queue,
    tracker_state, screen_change_check_interval_sec,
):
    """PC'deki perf_benchmark.py::_detection_producer_loop ile ayni sekilde
    sadelestirilmis main()::_detection_producer_loop - pause/stop_event/
    active_channels_lock yok (bu sabit uzunluklu, headless bir toplu kosum,
    'q'/duraklatma ile kesilebilen interaktif bir oturum degil).

    2026-07-27: main()'in kendi _decide_frame_kind()'iyla ayni 3 yollu
    dispatch (bkz. infer_hsv_onnx_video.py'nin ust docstring'i)."""
    frame_index = 0
    while True:
        with profiler.measure("Frame Capture"):
            ok, frame = cap.read()
        if not ok:
            break
        frame_index += 1

        if frame_index % process_every_n_frames == 0:
            kind, tracking_reference = _decide_frame_kind(tracker_state, screen_change_check_interval_sec)
            if kind == "tracking":
                pending = ("tracking", tracking_reference)
            else:
                pending = (kind, detect_and_crop(frame, engine, active_channels, profiler))
        else:
            pending = None
        profiler.end_frame()
        work_queue.put((frame, pending))
    work_queue.put(_STOP)


def _run(
    video_path: str, engine, char_dict: list, min_confidence: float, process_every_n_frames: int,
    screen_tracking_enabled: bool = True,
):
    producer_profiler = FrameProfiler(print_every_n_frames=10 ** 9)
    consumer_profiler = FrameProfiler(print_every_n_frames=10 ** 9)

    active_channels = dict(ACTIVE_CHANNELS_DEFAULT)
    tracker_state = screen_tracker.ScreenTrackerState() if screen_tracking_enabled else None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")

    work_queue = queue.Queue(maxsize=1)
    producer = threading.Thread(
        target=_detection_producer_loop,
        args=(cap, engine, active_channels, process_every_n_frames, producer_profiler, work_queue,
              tracker_state, SCREEN_CHANGE_CHECK_INTERVAL_SEC),
        daemon=True,
    )

    frame_count = 0
    run_start = time.time()
    producer.start()
    try:
        while True:
            item = work_queue.get()
            if item is _STOP:
                break
            frame, pending = item
            if pending is not None:
                kind, payload = pending
                if kind == "full":
                    recognize_and_merge(payload, engine, char_dict, min_confidence, consumer_profiler)
                    if tracker_state is not None:
                        _maybe_build_reference(tracker_state, EXPECTED_LABELS, LABEL_SIMILARITY_THRESHOLD)
                elif kind == "tracking":
                    _recognize_tracking_frame(frame, payload, engine, char_dict, min_confidence, consumer_profiler)
                else:  # "verify"
                    _recognize_verify_frame(
                        payload, tracker_state, engine, char_dict, min_confidence,
                        LABEL_SIMILARITY_THRESHOLD, LABEL_POSITION_TOLERANCE_PX, LABEL_MATCH_QUORUM_RATIO,
                        consumer_profiler,
                    )
            consumer_profiler.end_frame()
            frame_count += 1
    finally:
        producer.join(timeout=5.0)
        cap.release()

    elapsed = time.time() - run_start
    return frame_count, elapsed, producer_profiler, consumer_profiler


def _write_stage_report(report_path: str, producer_profiler: FrameProfiler, consumer_profiler: FrameProfiler) -> None:
    """PC'deki perf_benchmark.py::_write_stage_report ile ayni sema: her
    (thread, stage) icin bir satir - percent, o stage'in KENDI thread'inin
    Frame Total'ina gore payi (print_summary()'nin o thread icin tek basina
    gosterecegi sayiyla ayni)."""
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["thread", "stage", "avg_ms", "min_ms", "max_ms", "count", "percent"])
        writer.writeheader()
        for thread_name, profiler in (("producer", producer_profiler), ("consumer", consumer_profiler)):
            for row in profiler.get_stage_summary():
                writer.writerow({"thread": thread_name, **row})


def _write_summary_report(
    summary_path: str, frame_count: int, elapsed: float,
    producer_profiler: FrameProfiler, consumer_profiler: FrameProfiler,
) -> None:
    """PC'deki perf_benchmark.py::_write_summary_report ile ayni sema: tek
    satir - main()'in kapanista yazdirdigi "===== TOPLAM ... =====" bloguyla
    ayni sayilar, artik CSV'de."""
    producer_ft = producer_profiler.get_frame_total_summary() or {}
    consumer_ft = consumer_profiler.get_frame_total_summary() or {}
    overall_fps = frame_count / elapsed if elapsed > 0 else 0.0

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "frames_processed", "elapsed_s", "overall_fps",
            "producer_frame_total_avg_ms", "consumer_frame_total_avg_ms",
        ])
        writer.writeheader()
        writer.writerow({
            "frames_processed": frame_count,
            "elapsed_s": round(elapsed, 3),
            "overall_fps": round(overall_fps, 3),
            "producer_frame_total_avg_ms": round(producer_ft.get("avg_ms", 0.0), 3),
            "consumer_frame_total_avg_ms": round(consumer_ft.get("avg_ms", 0.0), 3),
        })


def parse_args() -> argparse.Namespace:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default=os.path.join(here, "MH Vitals.mp4"))
    parser.add_argument("--engine", choices=["onnx", "rknn-sim", "board"], default="onnx")
    parser.add_argument("--det-model", required=True)
    parser.add_argument("--rec-model", required=True)
    parser.add_argument("--char-dict", required=True)
    parser.add_argument(
        "--core", choices=["auto", "0", "1", "2", "0_1", "0_1_2", "all"], default="auto",
        help="Sadece --engine board icin: RK3576'nin NPU core secimi (bkz. engines.py::BoardEngine)",
    )
    parser.add_argument("--min-confidence", type=float, default=MIN_CONFIDENCE_DEFAULT)
    parser.add_argument(
        "--every-n", type=int, default=1,
        help="Detection'i her N karede bir calistir (varsayilan: 1, her kare) - "
             "PC'deki perf_benchmark.py'nin --every-n'iyle ayni anlamda",
    )
    parser.add_argument("--report", default=os.path.join(here, "perf_report_board.csv"))
    parser.add_argument("--summary", default=os.path.join(here, "perf_summary_board.csv"))
    parser.add_argument(
        "--no-screen-tracking", action="store_true",
        help="OCR-based screen change detection/tracking'i kapat (her zaman tam-detect baseline'ini olcer)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    char_dict = load_char_dict(args.char_dict)
    engine = build_engine(args.engine, args.det_model, args.rec_model, rec_batch_size=REC_BATCH_SIZE, core=args.core)

    try:
        frame_count, elapsed, producer_profiler, consumer_profiler = _run(
            args.video, engine, char_dict, args.min_confidence, args.every_n,
            screen_tracking_enabled=not args.no_screen_tracking,
        )
    finally:
        engine.close()

    _write_stage_report(args.report, producer_profiler, consumer_profiler)
    _write_summary_report(args.summary, frame_count, elapsed, producer_profiler, consumer_profiler)

    overall_fps = frame_count / elapsed if elapsed > 0 else 0.0
    print(f"Islenen kare : {frame_count}")
    print(f"Toplam sure  : {elapsed:.2f} s")
    print(f"Ortalama FPS : {overall_fps:.2f}")
    print(f"\nDetayli stage raporu yazildi: {args.report}")
    print(f"Ozet yazildi: {args.summary}")


if __name__ == "__main__":
    main()
