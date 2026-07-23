# -*- coding: utf-8 -*-
"""
main.py
=======
Entry point: reads the configuration, sets up the backend,
and runs the video/camera loop.

Usage on RK3576 (RKNN backend, headless / no display):
    python main.py --backend rknn --video 0 --no-display \
        --det-model models/det.rknn --rec-model models/rec.rknn \
        --char-dict models/ppocr_keys_v1.txt --save output.mp4

Keyboard controls (only meaningful when display=True):
    1-4   -> toggle color channels (green/yellow/white/red)
    space -> pause/resume
    q     -> quit
"""

import argparse
import queue
import threading
import time

import cv2

from config import OCRConfig, ACTIVE_CHANNELS_DEFAULT, KEY_TO_CHANNEL
from ocr_backend import get_backend
from pipeline import OCRPipeline
from profiler import FrameProfiler
from video_source import VideoSource
from annotate import draw_status_overlay


_STOP = object()  # uretici -> tuketici sentinel'i: video/kaynak bitti ya da durduruldu, daha fazla is yok


def _put_or_stop(work_queue: "queue.Queue", item, stop_event: threading.Event) -> bool:
    """work_queue.put()'u SINIRSIZ bloke olmadan dener - maxsize=1 kuyruk
    doluyken tuketici de durmussa (orn. 'q' ile cikis) sonsuza kadar
    beklemek yerine, stop_event her 0.5s'de kontrol edilir. main()'in
    finally blogu 'q' sonrasi kuyrugu bir kez bosalttigi icin bu normalde
    hemen basarili olur - burasi sadece kilitlenme onleyici bir guvenlik
    agi. Basarili olursa True, stop_event set edilip vazgecilirse False
    doner. (rk3576_deploy/infer_hsv_onnx_video.py'deki ayni isimli
    yardimcinin PC karsiligi.)"""
    while not stop_event.is_set():
        try:
            work_queue.put(item, timeout=0.5)
            return True
        except queue.Full:
            continue
    return False


def _detection_producer_loop(
    video, pipeline, active_channels, active_channels_lock,
    process_every_n_frames, profiler, pause_event, stop_event, work_queue,
):
    """Arka plan (uretici) thread'i: Frame Capture + (process_every_n_frames'e
    uyan karelerde) pipeline.detect() (HSV + Detection + ROI Merge + Crop).
    Ana thread'deki tuketici pipeline.recognize()'i (Recognition + OCR Result
    Merge + Visualization) calistirirken bu thread BIR SONRAKI karenin
    Detection'ini calistirabilir - rk3576_deploy/infer_hsv_onnx_video.py'nin
    (commit 938d35e) _detection_producer_loop'uyla AYNI pipeline parallelism
    deseni, PaddleOCR/PC tarafina tasindi.

    work_queue maxsize=1 (main()'de olusturulur) oldugu icin tuketici bir
    onceki kareyi bitirmeden bu thread ikinci bir kareyi kuyruklayamaz -
    "N+1 Detection, N Recognition" derinliginde kaliyor.

    process_every_n_frames'e uymayan kareler icin pending=None kuyruklanir -
    tuketici bu kareyi hic recognize() etmeden ham haliyle gosterir/kaydeder,
    ana projenin --every-n davranisiyla (islenmeyen karede sadece frame.copy()
    gosterilmesi) birebir ayni.

    Kendi profiler nesnesini kullanir (ana thread'in kendi profiler'indan
    AYRI) - FrameProfiler'in _current/_totals dict'leri iki thread'den ayni
    anda mutasyona ugramasin diye (bkz. main()'in profiler kurulumu)."""
    frame_index = 0
    while not stop_event.is_set():
        if pause_event.is_set():
            time.sleep(0.01)
            continue
        with profiler.measure("Frame Capture"):
            ok, frame = video.read()
        if not ok:
            break
        frame_index += 1

        if frame_index % process_every_n_frames == 0:
            with active_channels_lock:
                channels_snapshot = dict(active_channels)
            pending = pipeline.detect(frame, channels_snapshot, profiler)
        else:
            pending = None
        profiler.end_frame()

        if not _put_or_stop(work_queue, (frame, pending), stop_event):
            return
    _put_or_stop(work_queue, _STOP, stop_event)


def parse_args() -> OCRConfig:
    parser = argparse.ArgumentParser(description="Real-time OCR with detection and recognition, with color mask overlay.")
    parser.add_argument("--video", default=None, help="Video file, camera index, or RTSP URL")
    parser.add_argument("--backend", choices=["paddle", "rknn"], default=None)
    parser.add_argument("--no-display", action="store_true", help="Do not open GUI window (headless/SBC)")
    parser.add_argument("--save", default=None, help="Save annotated output to this .mp4 file")
    parser.add_argument("--every-n", type=int, default=None, help="Process every N frames (default: 1)")
    # for RKNN backend, specify model paths and char dict
    parser.add_argument("--det-model", default=None, help="RKNN detection model path (.rknn)")
    parser.add_argument("--rec-model", default=None, help="RKNN recognition model path (.rknn)")
    parser.add_argument("--char-dict", default=None, help="Recognition model for character dictionary path (.txt)")

    args = parser.parse_args()
    config = OCRConfig()

    if args.video is not None:
        # camera index is an integer, video file or RTSP URL is a string
        config.video_path = int(args.video) if args.video.isdigit() else args.video
    if args.backend is not None:
        config.backend = args.backend
    if args.no_display:
        config.display = False
    if args.save is not None:
        config.save_output_path = args.save
    if args.every_n is not None:
        config.process_every_n_frames = args.every_n
    if args.det_model is not None:
        config.rknn_det_model_path = args.det_model
    if args.rec_model is not None:
        config.rknn_rec_model_path = args.rec_model
    if args.char_dict is not None:
        config.rknn_rec_char_dict_path = args.char_dict

    return config

def main() -> None:
    config = parse_args()

    print(f"OCR model loading (backend={config.backend})...")
    backend = get_backend(config)
    backend.warmup()

    # Producer (Detection) and consumer (Recognition) THREAD BASINA AYRI
    # birer FrameProfiler kullanir - ikisi de ayni nesneyi paylasirsa
    # _current/_totals dict'lerine iki thread'den ayni anda yazilir (bkz.
    # _detection_producer_loop'un hangi thread'den cagrildigi).
    # blank_line_after sadece basilan raporu gorsel olarak gruplar, olcumu
    # etkilemez.
    producer_profiler = FrameProfiler(
        print_every_n_frames=1,
        blank_line_after=("Frame Capture", "Mask Combine", "Detection Postprocess", "Crop Text Regions"),
    )
    consumer_profiler = FrameProfiler(
        print_every_n_frames=1,
        blank_line_after=("Recognition Decode", "OCR Result Merge"),
    )
    # Attached after warmup() so the dummy warmup inference isn't counted.
    # Detection-side hooks bind to producer_profiler (always called from the
    # producer thread), recognition-side hooks bind to consumer_profiler
    # (always called from the consumer/main thread) - see
    # ocr_backend/paddle_profiling.py's instrument_detector_stages/
    # instrument_recognizer_stages.
    backend.attach_profilers(detect_profiler=producer_profiler, recognize_profiler=consumer_profiler)

    pipeline = OCRPipeline(backend)

    active_channels = dict(ACTIVE_CHANNELS_DEFAULT)
    active_channels_lock = threading.Lock()
    paused = False
    prev_time = time.time()
    frame_count = 0
    run_start = time.time()
    writer = None
    output = None

    pause_event = threading.Event()
    stop_event = threading.Event()
    work_queue = queue.Queue(maxsize=1)  # "N+1 Detection, N Recognition" derinliginde - daha derin degil

    with VideoSource(config.video_path) as video:
        if config.display:
            cv2.namedWindow(config.window_name, cv2.WINDOW_NORMAL)

        if config.save_output_path:
            w, h = video.frame_size
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(config.save_output_path, fourcc, video.fps or 25.0, (w, h))

        producer = threading.Thread(
            target=_detection_producer_loop,
            args=(video, pipeline, active_channels, active_channels_lock,
                  config.process_every_n_frames, producer_profiler,
                  pause_event, stop_event, work_queue),
            daemon=True,
        )
        producer.start()

        try:
            while True:
                if not paused:
                    item = work_queue.get()
                    if item is _STOP:
                        print("Video finished or camera disconnected.")
                        break
                    frame, pending = item

                    if pending is not None:
                        output, _results = pipeline.recognize(frame, pending, consumer_profiler)
                    else:
                        output = frame.copy()

                # fps/prev_time and the status overlay are computed every loop
                # iteration regardless of `paused` - same structure the
                # pre-split main.py used (only the *string* shown differs by
                # paused; the timer itself doesn't gate on it). While paused,
                # `output` is whatever the last processed frame produced -
                # unchanged, nothing re-reads or re-processes it.
                now = time.time()
                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now
                status = "PAUSED" if paused else f"FPS: {fps:.1f}"
                with consumer_profiler.measure("Visualization"):
                    draw_status_overlay(output, status, active_channels)

                with consumer_profiler.measure("Video Write"):
                    if writer is not None:
                        writer.write(output)

                if not paused:
                    consumer_profiler.end_frame()
                    frame_count += 1
                    # Additive only: backend.last_vitals is the clean
                    # {label: value} reading (see roi_merge.py), separate from
                    # the List[OCRResult] used above for the video overlay -
                    # printed here just to make it visible/verifiable.
                    if getattr(backend, "last_vitals", None):
                        print(f"Vitals: {backend.last_vitals}")

                if config.display:
                    if output is not None:
                        cv2.imshow(config.window_name, output)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        stop_event.set()
                        break
                    elif key == ord(" "):
                        paused = not paused
                        if paused:
                            pause_event.set()
                        else:
                            pause_event.clear()
                    elif key in KEY_TO_CHANNEL:
                        channel = KEY_TO_CHANNEL[key]
                        with active_channels_lock:
                            active_channels[channel] = not active_channels[channel]
        finally:
            stop_event.set()
            # Uretici, kuyruk dolu (maxsize=1) oldugu icin put()'ta bekliyor
            # olabilir ('q' ile cikildiginde tuketici artik hic get() cagirmiyor) -
            # bir kez bosaltip _put_or_stop()'un stop_event'i gorup cikmasini
            # saglamak icin kuyrugu drenaj ediyoruz, sonra producer.join() ile
            # temiz kapanisi garanti ediyoruz.
            try:
                while True:
                    work_queue.get_nowait()
            except queue.Empty:
                pass
            producer.join(timeout=5.0)

            if writer is not None:
                writer.release()
            if config.display:
                cv2.destroyAllWindows()
            backend.close()

            elapsed = time.time() - run_start
            overall_fps = frame_count / elapsed if elapsed > 0 else 0.0
            print("\n===== TOPLAM (iki thread birlikte, gercek pipeline hizi) =====")
            print(f"Islenen kare        : {frame_count}")
            print(f"Toplam sure         : {elapsed:.2f} s")
            print(f"Ortalama FPS        : {overall_fps:.2f}")

            print("\n===== DETECTION THREAD (uretici) profili =====")
            producer_profiler.print_summary()
            print("\n===== RECOGNITION THREAD (tuketici) profili =====")
            consumer_profiler.print_summary()


if __name__ == "__main__":
    main()
