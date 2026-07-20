# Real-Time OCR for Patient Monitor Vitals

A real-time OCR pipeline that reads vitals (HR, SpO2, NIBP, temperature, etc.) directly off a
patient monitor's screen from a live video feed. Text is isolated using HSV color-channel masking
(green / yellow / red / white / gray) before being handed to a text detection + recognition engine,
so the OCR model only ever "sees" colored digits and labels — not ECG/Pleth/CO2 waveforms, grid
lines, or other on-screen chrome.

The pipeline runs unmodified on two targets:

| Target                     | Backend    | Notes                                              |
|-----------------------------|------------|-----------------------------------------------------|
| PC / development machine    | PaddleOCR  | GPU or CPU, used for iterating on the HSV thresholds and pipeline logic |
| Rockchip RK3576 (headless SBC) | RKNN (NPU) | Deployed via `rk3576_deploy/`, converted from PaddleOCR through ONNX → RKNN |

---

## How it works

```
video_source.VideoSource  -->  color_masks.build_all_masks / build_combined_mask
                           -->  ocr_backend.OCRBackend.infer()
                           -->  annotate.annotate_frame / draw_status_overlay
```

1. **Capture** — a frame is pulled from a video file, camera index, or RTSP stream
   (`video_source.py`).
2. **Color masking** — the frame is converted to HSV and an `inRange` mask is built per active
   color channel (`color_masks.py`). Each channel isolates one on-screen text color (e.g. HR is
   usually green, alarms are red).
3. **Mask combine** — instead of running detection once per channel, all active per-channel masks
   are OR-combined into a **single** black-background image. This is the core performance
   optimization: detection runs **once per frame**, not once per color.
4. **OCR inference** — the combined mask image goes into the active `OCRBackend` (PaddleOCR on
   PC, RKNN on the RK3576), which returns `(bbox, text, confidence)` tuples.
5. **Annotate** — detected boxes are colored back according to which channel they fall in
   (`classify_channel`) and drawn on the original frame, along with an FPS/pause/active-channel
   status overlay.

The backend is fully pluggable behind the `OCRBackend` ABC — `pipeline.py`, `color_masks.py`, and
`annotate.py` never need to know which engine is running underneath.

---

## Project layout

```
config.py            OCRConfig dataclass — every runtime setting in one place
main.py              CLI entry point, video loop, keyboard handling
pipeline.py          Per-frame orchestration: masks -> combine -> infer -> annotate
color_masks.py       HSV inRange mask builders + channel classification
video_source.py       cv2.VideoCapture wrapper (file / camera / RTSP)
annotate.py           Drawing: OCR boxes/labels, FPS/status overlay
profiler.py           Per-stage timing helper (see "Performance profiling" below)
ocr_backend/
  base.py             OCRBackend ABC — the interface every backend implements
  paddle_backend.py    PaddleOCR-based backend (PC / development)
  paddle_profiling.py   Instruments a live PaddleOCR engine so FrameProfiler can time its
                        Detection/Recognition sub-stages individually (see below)
  __init__.py          get_backend() factory
rk3576_deploy/         RK3576 (RKNN/NPU) deployment: ONNX/RKNN engines, board inference script
find-hsv-mask.py       Interactive HSV/BGR pixel inspector used to tune inRange bounds
media/                 Sample monitor footage for local testing
```

---

## Requirements

```
opencv-python
numpy
paddlepaddle      # or paddle-gpu for CUDA acceleration
paddleocr
```

Install with:

```bash
pip install -r requirements.txt
```

The RKNN stack (`rknn-toolkit-lite2` / `rknnlite`) is **not** installable from PyPI — it ships as a
Rockchip wheel that must be installed directly on the RK3576 board. Both backend modules do their
heavy import lazily inside `__init__`, so importing `ocr_backend` never requires the other
backend's dependency to be present.

---

## Usage

### Default run (PaddleOCR, GUI display, video from `config.py`)

```bash
python main.py
```

### Headless run on RK3576 (RKNN backend, no GUI)

```bash
python main.py --backend rknn --video 0 --no-display \
    --det-model models/det.rknn --rec-model models/rec.rknn \
    --char-dict models/ppocr_keys_v1.txt --save output.mp4
```

### CLI flags

| Flag             | Description                                                    |
|-------------------|------------------------------------------------------------------|
| `--video`         | Video file path, camera index, or RTSP URL                      |
| `--backend`       | `paddle` (default) or `rknn`                                     |
| `--no-display`    | Run headless, no GUI window                                     |
| `--save <path>`   | Save annotated output to an `.mp4` file                          |
| `--every-n <N>`   | Process every Nth frame (skips OCR on the rest, keeps the display live) |
| `--det-model`     | RKNN detection model path (`.rknn`)                              |
| `--rec-model`     | RKNN recognition model path (`.rknn`)                            |
| `--char-dict`     | Recognition char dictionary path (`.txt`)                        |

### Keyboard controls (when a GUI window is open)

| Key       | Action                                    |
|-----------|--------------------------------------------|
| `1` – `5` | Toggle color channels: green/yellow/red/white/gray |
| `space`   | Pause / resume                            |
| `q`       | Quit                                      |

---

## Performance profiling

Every run of `main.py` automatically times each stage of the frame loop using
`profiler.FrameProfiler` (`time.perf_counter()`, millisecond resolution) and prints a live,
per-frame breakdown plus a summary report on exit — no flags needed, no logic changed. PaddleOCR's
detection and recognition internals are individually instrumented too (see below), not just
wrapped as one opaque call.

**Per-frame output** (abridged — recognition prints one line per detected text region, see below):

```
Frame: 352

Frame Capture             :   2.14 ms

HSV Color Mask            :  10.73 ms
Mask Combine              :   3.04 ms

Detection Preprocess      :   2.31 ms
Detection Inference       :  78.64 ms
Detection Postprocess     :  19.43 ms

Crop Text Regions         :   3.58 ms

Recognition Preprocess ROI Count: 7

ROI1 Recognition Preprocess:   0.32 ms
ROI2 Recognition Preprocess:   0.28 ms
...
ROI7 Recognition Preprocess:   0.35 ms

Recognition Preprocess Total      :   2.11 ms
Average ROI Recognition Preprocess:   0.30 ms
Fastest ROI Recognition Preprocess:   0.24 ms
Slowest ROI Recognition Preprocess:   0.35 ms
Recognition Inference     :  47.82 ms
Recognition Decode        :   8.92 ms

Recognition Total         :  58.85 ms
OCR Result Merge          :   1.06 ms

Visualization             :   2.42 ms
Video Write               :   0.00 ms

Frame Total               : 182.56 ms
FPS                       :   5.48
```

**Summary on exit (Ctrl-C, `q`, or end of video):**

```
===== PERFORMANCE SUMMARY =====

Stage                    Avg(ms)   Min(ms)   Max(ms)   Percent
Frame Capture                2.4       1.9       4.1      1.1%
HSV Color Mask               8.1       6.8      12.5      3.7%
Mask Combine                 2.9       2.1       5.0      1.3%
Detection Preprocess         2.6       2.1       3.4      1.2%
Detection Inference         78.9      70.2      91.4     36.1%
Detection Postprocess       18.7      15.0      22.6      8.6%
Crop Text Regions            3.4       2.8       4.5      1.6%
Recognition Preprocess       0.3       0.2       0.5      1.4%
Recognition Inference       47.5      42.0      55.3     21.7%
Recognition Decode           8.7       7.2      10.1      4.0%
Recognition Total           58.8      53.0      64.5     26.9%
OCR Result Merge             1.0       0.6       1.5      0.5%
Visualization                 3.0       0.2       5.1      1.4%

Frames profiled     : 230
Total elapsed        : 12.4 s
Frame Total avg/min/max: 218.5 / 2.4 / 222.8 ms

Recognition Preprocess Summary
Frames Processed          : 230
Average ROI Count         : 6.80
Average Recognition Time  : 58.83 ms
Average Per ROI           : 0.30 ms
Minimum ROI Time          : 0.18 ms
Maximum ROI Time          : 0.52 ms
Total ROI Processed       : 1564
```

Measured stages: `Frame Capture`, `HSV Color Mask`, `Mask Combine`, `Detection Preprocess`,
`Detection Inference`, `Detection Postprocess`, `Crop Text Regions`, `Recognition Preprocess`
(per-ROI), `Recognition Inference`, `Recognition Decode`, `Recognition Total`, `OCR Result Merge`,
`Visualization`, `Video Write`, `Frame Total`.

**How Detection/Recognition are broken down without touching PaddleOCR's algorithm.** From the
outside, `PaddleOCR.ocr()` is one opaque call. Internally it already calls out to distinct
real objects for each stage — `TextDetector.predict()` calls `transform(...)` for preprocessing,
then `self.predictor.run(...)` for the model forward pass, then `self.postprocess_op(...)` +
`self.filter_tag_det_res(...)` for DB decode/box filtering; `TextSystem.__call__` crops each box
via `get_rotate_crop_image`/`get_minarea_rect_crop`; `TextRecognizer.__call__` calls
`resize_norm_img*(...)` per crop, then `self.predictor.run(...)`, then `self.postprocess_op(...)`
for CTC decoding. `ocr_backend/paddle_profiling.py` wraps each of those calls *in place* with a
timing shim that forwards args/kwargs/return values/exceptions completely unchanged — nothing is
reimplemented or altered, only wall-clock time is added around real, already-existing call
boundaries. Each hook is independent and best-effort: PaddleOCR's internals have shifted across
versions (see `paddle_backend.py`'s fallback-chain constructor), so a missing attribute just skips
that one stage instead of raising.

**Why Recognition Inference/Decode are batch totals, not truly per-ROI.** PaddleOCR batches every
detected crop into a **single** model call and a **single** decode call per batch (up to
`rec_batch_num`, 16 by default — effectively every frame in this project, since a monitor rarely
has more than a handful of text regions). There is no real, separate "this ROI's inference" event
in the code to measure — faking one by dividing the batch time would be an estimate, not a
measurement, so `Recognition Inference`/`Recognition Decode` are reported as exactly what they are:
the total time for every ROI in that batch. `resize_norm_img*`, however, genuinely runs once per
ROI inside that same batching loop, so `Recognition Preprocess` *is* measured per-region (via
`measure_roi()`, see below) and gives a true per-ROI breakdown, and `Recognition Total` is the exact
sum of `Recognition Preprocess + Recognition Inference + Recognition Decode` for that frame — real
arithmetic on real measurements, not a guess.

On the RK3576/RKNN path, where detection and recognition are hand-rolled in `rk3576_deploy/`,
timings are already broken down per model call — see `rk3576_deploy/README.md`.

`FrameProfiler` (in `profiler.py`) is a small, reusable helper with no external dependencies:
- `measure(stage)` — a context manager; accumulates duration if called more than once per frame
  under the same stage name, and stays accurate even if the wrapped code raises (the elapsed time
  is recorded before the exception propagates).
- `measure_roi(stage)` — the same, for a stage made of several real per-item calls in one frame
  (e.g. one recognizer preprocess call per detected region); keeps each item's duration for a
  per-item breakdown in the frame report, on top of the usual aggregate.
- `record_value(stage, ms)` / `peek(stage)` — let a caller compose an exact derived total (a sum of
  other already-measured real stages, like `Recognition Total`) without estimating anything.

It can be dropped into any other frame loop in this repo the same way.

---

## Tuning HSV thresholds

If OCR misses text, the first thing to check is whether the relevant channel's `inRange` bounds in
`color_masks.py` need adjusting — not the pipeline logic. Use `find-hsv-mask.py`, a standalone
zoom/pan HSV/BGR pixel inspector over `media/sample-screenshot.png`, to sample the exact HSV range
of the text you're missing and update the corresponding `low_*`/`high_*` bounds.

---

## RK3576 deployment

`rk3576_deploy/` contains the full RKNN conversion and on-device inference path: ONNX export,
RKNN-toolkit2 conversion, a simulator engine for testing off-board, and a `board` engine that loads
`.rknn` models directly through `rknnlite.api.RKNNLite`. See `rk3576_deploy/README.md` for
conversion steps and board-specific usage.

---

## Notes

- There is no test suite, linter, or CI configured for this repository. Verify changes by running
  `main.py` against the sample video in `media/`.
- Comments and docstrings are a mix of Turkish and English throughout the codebase — this is
  intentional; preserve the existing convention when editing a file rather than translating it.
- `paddle_gpu/` is a committed (gitignored) virtualenv — its contents are not part of the project.
- `sample-project/` is a vendored third-party reference repo that the HSV color-masking approach
  was adapted from; it is not part of this project's own code.
