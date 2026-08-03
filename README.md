# Real-Time OCR for Patient Monitor Vitals

A real-time OCR pipeline that reads vitals (HR, SpO2, etCO2, temperature, NBP, etc.) directly off a
patient monitor's screen from a live video feed, on both a PC (dev) and a headless Rockchip RK3576
NPU board (deployment target).

This repository actually contains **two independent implementations** of that goal, built in that
order, kept side by side:

1. **`hsv_color_pipeline/`** — the original approach: HSV color-channel masking isolates on-screen
   text by its color (green/yellow/white/red) before handing it to PaddleOCR/RKNN detection +
   recognition. Fast, mature, thoroughly tuned against this project's own monitor footage — but its
   HSV thresholds and label/value matching heuristics are calibrated to *this specific monitor's*
   colors and layout.
2. **`role_based_vital_ocr/`** — a newer, monitor-independent approach: no HSV masking, no
   pixel-coordinate assumptions at all. Every recognized text box is classified into a *role*
   (chrome/header/vital-label/vital-value/alarm-limit/NBP) using a vocabulary file + regex +
   relative geometry, so switching to a different monitor brand only means editing two YAML config
   files — no code or pixel-coordinate changes. It also adds two features the HSV pipeline doesn't
   have at all: deterministic alarm-severity detection (reads "** Tperi High **"-style banners) and
   an optional small-LLM (Qwen2.5-0.5B-Instruct via RKLLM) screen-state classifier (is the screen in
   normal monitoring, a settings menu, paused, or a trend graph view).

Both run unmodified on two targets:

| Target                          | Backend    | Folder(s)                                              |
|----------------------------------|------------|----------------------------------------------------------|
| PC / development machine         | PaddleOCR  | `hsv_color_pipeline/`, `role_based_vital_ocr/`            |
| Rockchip RK3576 (headless SBC)   | RKNN (NPU) | `rk3576_deploy/hsv_color_pipeline/`, `rk3576_deploy/role_based_vital_ocr/` |

Each PC-side folder is fully self-contained and run as a script, not an installed package (e.g.
`python hsv_color_pipeline/main.py`, `python role_based_vital_ocr/main.py`) — both rely on Python
auto-adding their own directory to `sys.path`, so their bare `from config import ...`-style imports
resolve against their own siblings. `rk3576_deploy/` holds independent, self-contained
reimplementations of both for the RK3576/RKNN target — see "RK3576 deployment" below.

---

## Which one should I run?

|                                   | `hsv_color_pipeline/` (HSV masking)              | `role_based_vital_ocr/` (role-based)                     |
|-----------------------------------|---------------------------------------------------|-------------------------------------------------------------|
| **Core idea**                     | Isolate text by on-screen color before OCR         | Classify every recognized box's *role* via vocabulary + geometry, no color/pixel assumptions |
| **Portable to a new monitor brand?** | No — HSV bounds + label/value heuristics are tuned to this monitor's exact colors/layout | Yes by design — edit `config/vocabulary.yaml` + `config/expected_vitals.yaml`, no code changes |
| **Alarm severity detection**       | Not implemented                                    | Yes — deterministic, reads alarm banner text directly (`core/role_classifier/pattern_filter.py`) |
| **Screen-state classification**    | Not implemented                                    | Yes — small-LLM (Qwen2.5-0.5B-Instruct via RKLLM) fallback classifier for menu/paused/trend-view detection |
| **Screen tracking (skip full detection on static frames)** | Yes (`screen_tracker.py`) | Yes (`core/screen_tracker.py`) — same idea, independently implemented |
| **Maturity / tuning depth**        | Most mature — heavily tuned over many iterations (`det_db_unclip_ratio`, cluster distances, exclusion regions, etc.) | Newer — Faz A/B/C phased development, some known weak spots left open (NBP ~51-52%) |
| **Value accuracy (this sample video, full-detect baseline)** | 83.1% overall | 91.7% overall |
| **Label accuracy (canonical, full-detect baseline)** | 91.4% | 93.2% |
| **FPS, tracking enabled (PC)**     | 23.7 FPS                                           | ~28-33 FPS                                                  |
| **RK3576 board port**              | `rk3576_deploy/hsv_color_pipeline/`                | `rk3576_deploy/role_based_vital_ocr/`                       |

Both numbers come from the same ground-truth CSV and the same sample video
(`media/MH Vitals.mp4`), so they're directly comparable — see each method's own "Accuracy
benchmarking" section below for the full per-field breakdown, and "Comparing the two methods" near
the end of this document for a side-by-side summary.

**Rule of thumb:** if you're only ever going to point this at the *one* monitor this project was
built and tuned against, `hsv_color_pipeline/` is faster to get right (its thresholds are already
tuned) and doesn't need an LLM/RKLLM dependency at all. If you need this to generalize across
different monitor brands/layouts with just a config edit, or you want alarm-severity/screen-state
awareness, use `role_based_vital_ocr/`.

---

## Method 1: HSV Color-Channel Pipeline (`hsv_color_pipeline/`)

### How it works

```
video_source.VideoSource  -->  color_masks.build_all_masks / build_combined_mask
                           -->  ocr_backend.OCRBackend.infer()
                                    -->  text_detector          (full-detect / verify passes only)
                                    -->  roi_merge.prepare_ocr_rois   (color group -> label/value split -> nearest-neighbor pairing)
                                    -->  text_recognizer         (matched label+value boxes, or just the known value ROIs in tracking mode)
                           -->  annotate.annotate_frame / draw_status_overlay
```

1. **Capture** — a frame is pulled from a video file, camera index, or RTSP stream
   (`hsv_color_pipeline/video_source.py`).
2. **Color masking** — the frame is converted to HSV and an `inRange` mask is built per active
   color channel (`hsv_color_pipeline/color_masks.py`): **green, yellow, white, red**. Each channel
   isolates one on-screen text color as a single-channel binary mask.
3. **Mask combine** — instead of running detection once per channel, all active per-channel masks
   are OR-combined into one binary mask, then colorized against the original frame **once**. This
   is a core performance optimization: detection runs **once per frame** (when it runs at all — see
   "OCR-based screen tracking" below), not once per color.
4. **Detection.** The combined image goes into `PaddleOCRBackend`, which calls PaddleOCR's
   `text_detector` directly (see below) to get every box the neural DB detector finds — typically
   ~50-60 boxes on a busy monitor screen (real values, their labels, alarm limits, waveform-shaped
   noise, footer buttons, the title bar, etc.). Once screen tracking has locked onto a stable
   layout, most frames skip this step entirely (see below) — only the very first frame and periodic
   re-verification passes run it.
5. **ROI Merge — cuts detection's ~60 boxes down to the ~10-16 worth recognizing**
   (`hsv_color_pipeline/roi_merge/`, see "Label/value matching" below for the full algorithm).
6. **Recognition** — only the matched label+value boxes are cropped and run through PaddleOCR's
   `text_recognizer` (or, in steady-state tracking mode, just the value ROIs already known from the
   locked reference — no detection or ROI-merge step at all). `infer()`/the tracking fast-path both
   return the same `List[(bbox, text, confidence, channel)]` shape (so the video overlay is
   unaffected either way), plus store the clean `{label_text: value_text}` reading separately as
   `backend.last_vitals`. `det_db_unclip_ratio` (3.0, up from PaddleOCR's default 1.5 — see
   `hsv_color_pipeline/ocr_backend/paddle_backend.py`) pads every detected box with extra margin before
   that crop: the detector's own box regression is otherwise unstable frame-to-frame even on
   perfectly static text (confirmed on real footage — the same pixels, same HSV mask, yet the box's
   left edge drifts by several pixels between frames, some of which clip a thin glyph like "H"'s
   left stroke clean off and get recognized as "1R"/"IR" instead of "HR"). Measured on this footage:
   raises "HR" read-accuracy from ~57% to ~92-96% with no new false box merges; pushing it much past
   ~4.0 starts bleeding in stray neighboring pixels instead.
7. **Annotate** — detected boxes are colored back according to which channel they fall in
   (`classify_channel`, majority-vote over the box's whole region) and drawn on the original frame,
   along with an FPS/pause/active-channel status overlay.

The backend is fully pluggable behind the `OCRBackend` ABC — `pipeline.py`, `color_masks.py`, and
`annotate.py` never need to know which engine is running underneath.


---

### OCR-based screen tracking (steady-state optimization)

`hsv_color_pipeline/screen_tracker.py` (design doc:
`docs/superpowers/specs/2026-07-27-screen-change-detection-design.md`) is what actually lets the
pipeline skip full detection on most frames. An earlier attempt at detecting screen changes via
raw pixel/frame diffing was unreliable — waveforms, numeric values, and animations change
constantly even when the monitor's layout hasn't, so pixel diffing produced constant false
positives. This instead tracks layout **structurally**, via OCR itself: it compares the *set and
position* of recognized labels against a reference, never raw pixels.

`hsv_color_pipeline/app.py`'s producer/consumer loop runs one of three modes per frame, decided by
`screen_tracker.ScreenTrackerState`:

1. **Cold (full pipeline)** — today's full detect → ROI merge → recognize, unchanged. Used before
   any reference exists, and immediately after a detected screen change. Once every label in
   `config.expected_labels` is read confidently in a single frame (as a genuine geometric
   label+value pair, or via NBP's special-cased sys/mean boxes), a `ScreenReference` is built and
   locked in — each tracked label's `label_box` (for future position-matching) and `value_box`
   (padded proportionally to its own width, so a value growing a digit — `"98"` → `"102"` — doesn't
   get clipped by a stale, unpadded quad).
2. **Tracking (fast value-only read)** — the steady state once a reference exists: crop and
   recognize *only* the reference's known value ROIs directly from the raw frame. No detection call,
   no ROI merge, at all.
3. **Periodic verification** — every `config.screen_change_check_interval_sec` (5.0s default),
   instead of a tracking-mode frame, run full detection + a *label-only* recognition pass (never
   re-reading values), and fuzzy-match (Levenshtein similarity, tolerant of misreads like `SpO2` →
   `SP02`) each reference label's identity and on-screen position against what was just detected. If
   at least `label_match_quorum_ratio` (0.7 default) of the reference's labels still match within
   `label_position_tolerance_px` (40px default), the layout is judged unchanged and tracking
   continues uninterrupted; otherwise the reference is dropped and the very next frame goes back to
   cold/full-detect to rebuild it against whatever's on screen now.

This is a real, measured win, not just fewer detection calls in theory:
`benchmark/perf_benchmark.py` on the same 9289-frame sample video went from **10.92 FPS** (baseline,
full detect every frame) to **23.7 FPS** (tracking enabled) — see
`benchmark/perf_summary.csv`/`perf_summary_tracking.csv`, and
`benchmark/compare_baseline_vs_tracking.py` for the accuracy-vs-baseline comparison dashboard
(`benchmark_comparison_baseline_vs_tracking.png`).

Set `config.screen_tracking_enabled = False` (or run with `--no-screen-tracking`) to fall back to
always-full-detect — a safety kill-switch, and the easiest way to isolate whether a pairing/accuracy
issue is coming from the tracking layer or from ROI Merge itself.


---

### Color detection: how a pixel becomes "green" / "yellow" / "white" / "red"

`hsv_color_pipeline/color_masks.py` holds the HSV `inRange` bounds for all 4 channels, sampled directly
off real monitor footage with `hsv-find.py` (click a pixel, it prints ready-to-use
`lower_hsv`/`upper_hsv`):

| Channel | Bounds (HSV) | Notes |
|---|---|---|
| green  | `[50,195,155]` – `[70,255,255]` | single range |
| yellow | `[18,195,195]` – `[38,255,255]` | single range |
| white  | `[0,0,194]`–`[10,60,255]` **or** `[170,0,194]`–`[179,60,255]` | wraps around hue 0, so it's two ranges OR'd together |
| red    | `[0,129,195]`–`[13,249,255]` **or** `[173,129,195]`–`[179,249,255]` | same hue-wrap situation |

White and red need two ranges because hue is circular (0 and 179 are adjacent) and both colors'
true hue sits right at that seam — a single `inRange` call would clip one side off.

**Per-box classification** (`classify_channel`) is a majority vote, not a single-pixel check: for
each active channel's mask, it counts how many pixels inside the box's *whole* bounding rectangle
are set, and picks whichever channel has the most matches. Earlier this only sampled the box's
center pixel, which frequently landed in a background gap (between two letters, or between a label
and its value) and misclassified plenty of clearly-colored boxes as `"unknown"` (drawn gray) —
fixed by voting over the whole region instead.

If detection ever misses real text, the first thing to check is whether the relevant channel's
`inRange` bounds need adjusting — not the pipeline logic. Re-sample with `hsv-find.py` and update
the corresponding `*_LOW`/`*_HIGH` arrays.


---

### Label/value matching — how "HR" and "78" become `{"HR": "78"}`

This is `hsv_color_pipeline/roi_merge/` (`regions.py`, `clustering.py`, `classification.py`,
`matching.py`, `core.py`, `text_cleanup.py`, re-exported as one public API via `__init__.py`), and
it runs strictly between detection and recognition — it does not touch the HSV masks, the detector,
or the recognizer. It exists purely to decide which of the detector's ~50-60 boxes are worth
recognizing at all (only relevant to "cold"/"verify" frames — see "OCR-based screen tracking"
above; tracking-mode frames skip this whole module and detection along with it).

```
detector boxes (~60)
      |
      v
group_rois_by_color()        color-isolated groups (green/yellow/white/red never mix)      [regions.py]
      |
      v
_cluster_by_proximity()      per color group: split into spatially-separate field clusters  [clustering.py]
      |
      v
classify_value_label_rois()  per cluster: value candidates vs label candidates, by area      [classification.py]
      |
      v
match_labels_with_values()   nearest-neighbor, one label <-> one value, greedy + distance-capped [matching.py]
      |
      v
prepare_ocr_rois()            flat list of (label_index, value_index) pairs                  [core.py]
      |
      v
only matched pairs -> cropped -> text_recognizer -> {label_text: value_text}                [text_cleanup.py]
```

1. **`group_rois_by_color`** — computes `x, y, width, height, area, center_x, center_y` for every
   detector box, classifies each box's color the same way `annotate.py` does (majority-vote over
   the box's region), and groups boxes by color. A box that doesn't land in any active color
   (`"unknown"`) is dropped immediately — it can't be a label or value candidate either way.

2. **`_cluster_by_proximity`** — a single color can cover several unrelated on-screen fields at once
   (e.g. white covers `Tperi`'s label, `etCO2`'s label+value, `awRR`'s label+value, `imCO2`, the CO2
   waveform's axis numbers, and footer button captions, all simultaneously). Splitting the *next*
   step's value/label boundary across an entire color group at once breaks badly in that case —
   confirmed on real footage: the one group-wide area jump can isolate a single stray box as "the
   only label" and lump every other field's label *and* value together as "values", silently
   dropping whichever fields land on the wrong side (`etCO2`/`awRR` disappeared entirely in some
   frames). This step connects any two same-color boxes within `DEFAULT_CLUSTER_DISTANCE` pixels of
   each other (transitively) into one cluster *before* the area split runs, so that split only ever
   has to find the boundary within one field's own local box cluster, where the label/value size gap
   is actually clean.

3. **`classify_value_label_rois`** — within *one* spatial cluster, splits boxes into value candidates
   (the real, current reading — always the biggest font on screen) and label candidates (the
   parameter's name, and everything else: alarm limits, footer buttons, etc.). The obvious approach
   — "value if area ≥ some ratio × the group's median area" — **doesn't work**: a color group mixes
   tiny footer buttons, several mid-sized labels, and only 1-2 much bigger value boxes, so the
   median lands in "small label" territory. A longer label string (e.g. `"etCO2"`, wide only
   because of its character count, not its font size) can then slip past a median-based threshold
   and get misclassified as a value — confirmed on real footage, where this produced garbage pairs
   like `{"Trends": "awRR"}`. Instead, this sorts the cluster by area and finds the single biggest
   *proportional jump* between consecutive areas: real label/value boundaries show a clean 4-6x
   jump, while two boxes with the same role (two labels, or two values) never differ by nearly that
   much. Everything below that jump is a label; everything at/above it is a value. This adapts per
   cluster instead of assuming one fixed ratio works everywhere, and still supports more than
   one label+value pair per cluster (e.g. white `SYS/120`, `DIA/80`, `MAP/95` all in one cluster —
   each box only needs to clear its own cluster's jump point, not compete for one "biggest box" slot).

4. **`match_labels_with_values`** — pairs each label with its nearest value by center-to-center
   Euclidean distance (`sqrt((lx-vx)² + (ly-vy)²)`), resolved greedily closest-first and strictly
   one-to-one (a value already claimed by one label is never reused by another). An optional
   `max_distance` cap can reject a pairing if even the nearest candidate is implausibly far away.

5. **`prepare_ocr_rois`** glues the four steps together per color group/cluster and returns
   `(label_index, value_index)` pairs. Only boxes appearing in a pair get cropped and recognized —
   in `hsv_color_pipeline/ocr_backend/paddle_backend.py`, which calls `text_detector`/`text_recognizer`
   directly instead of PaddleOCR's single `ocr()` call, specifically so there's a place to intercept
   boxes between detection and recognition. A pair only makes it into the final `{label: value}`
   reading if *both* its label and its value clear PaddleOCR's own confidence threshold
   (`drop_score`) — same bar the visual overlay already applies.

**Additional cleanup layered on top of the five steps above**, all in `roi_merge/`:

- **`EXCLUDED_REGIONS`** (`regions.py`) — static (x1,y1,x2,y2) rectangles, tuned to this monitor
  layout exactly like the HSV bounds above, dropped before color classification even runs. Currently
  covers: `imCO2`'s label (its actual reading renders in a desaturated gray no active HSV channel
  covers, so the label box can never find a same-color value to pair with — it only ever passed
  through as its own frozen-looking static text, and being the box nearest awRR's real value risked
  winning that pairing instead of "awRR"), the bottom button bar, the `Pleth`/`1mV` waveform channel
  labels, intermittent alarm-limit header text, and the NBP block's historical (non-current) auto-BP
  rows. Confirmed on real footage: this alone cut typical per-frame recognized-box count from ~28-34
  down to ~9-19, closer to the "~10 boxes actually worth reading" this module always promised.
- **`_tight_bbox_for_color`** (`regions.py`) — re-derives a classified box's geometry from just its
  own winning color's mask pixels inside the detector's box, instead of trusting the detector's box
  extent as-is, and writes the corrected quad back into the detector's own box list (so the later
  recognition crop benefits too). The detector occasionally fuses two adjacent same-row fields at a
  large font size into one box even when they're different colors — confirmed on real footage:
  `awRR`'s white "16" value box sometimes also swallowed `Pulse`'s yellow value right next to it,
  producing a garbled single reading like `"104 16"`. Tightening to just the white pixels recovers a
  clean `"16"`.
- **`_normalize_label_text`** (`text_cleanup.py`) — strips a stray leading punctuation character
  recognition sometimes prepends to a label only (never the value): confirmed on real footage,
  `etCO2`'s label reads as `"-etCO"`/`"-etCO2"` and `awRR`'s as `'"awRR'` just as often as the clean
  version — a tiny stray pixel just left of the label occasionally falls inside the box after the
  unclip padding above and gets read as a leading `-`/`"`/space.
- **`clean_nbp_text` / `extract_nbp_reading`** (`text_cleanup.py`) — NBP is a special case: its
  current reading renders as `"Sys.141/85"` with no gap between the label and the digits, so
  there's no second box for the five-step algorithm above to ever split it into a (label, value)
  pair from in the first place, and its own header box (`"NBP Auto 1 min <timestamp>"`) is one long
  fused string that occasionally swallows extra timestamp/history noise when the detector's box
  regression merges adjacent lines (the same instability class as the `unclip_ratio` note above).
  `clean_nbp_text` regex-strips that header down to just `"NBP"` plus whatever `x/y`/`(z)` pattern
  happens to be fused into it; `extract_nbp_reading` then synthesizes a proper
  `"NBP": "141/85 (104)"` entry in `last_vitals` by pulling the `x/y` out of whichever recognized
  text has the `"sys"` keyword and the `(z)` out of whichever recognized text matches that
  parenthesized pattern — the only vital whose final reading is assembled from two
  independently-recognized strings rather than one geometric pair.

**Known limitation:** this is heuristic, tuned against the sample footage in `media/`, not a
guaranteed-correct algorithm. `DEFAULT_VALUE_AREA_RATIO` (3.0), `DEFAULT_MAX_MATCH_DISTANCE`
(`None`, uncapped), `DEFAULT_CLUSTER_DISTANCE` (220px), and `EXCLUDED_REGIONS` are the knobs to
retune if pairings look wrong on a different monitor layout — same empirical-tuning expectation as
the HSV bounds above. See `benchmark/` for the current accuracy numbers (both value and label
recognition) and the tooling used to measure them.


---

### Project layout

```
hsv_color_pipeline/
  config.py            OCRConfig dataclass — every runtime setting in one place, incl. screen
                        tracking's knobs (see above)
  main.py               Thin entry point: cli.parse_args() then app.run(config)
  cli.py                 CLI arg parsing into OCRConfig
  app.py                 Producer/consumer video loop, keyboard handling, screen-tracking dispatch
  pipeline.py            Per-frame orchestration: masks -> combine -> infer -> annotate
  color_masks.py         HSV inRange mask builders + region-based channel classification
  screen_tracker.py       OCR-based screen change detection / tracking state machine (see above)
  roi_merge/              Label/value matching before recognition (see above)
  video_source.py         cv2.VideoCapture wrapper (file / camera / RTSP)
  annotate.py             Drawing: OCR boxes/labels, FPS/status overlay
  profiler.py             Per-stage timing helper (see "Performance profiling" below)
  ocr_backend/
    base.py               OCRBackend ABC — the interface every backend implements
    paddle_backend.py      PaddleOCR-based backend (PC / development) - detect -> ROI merge -> recognize,
                          plus the two tracking-only fast-path recognition methods
    paddle_profiling.py     Instruments a live PaddleOCR engine so FrameProfiler can time its
                          Detection/Recognition sub-stages individually (see below)
    __init__.py            get_backend() factory
  benchmark/               Ground-truth accuracy benchmarks + throughput/perf benchmark (PC),
                          including baseline-vs-tracking comparisons — see "Accuracy benchmarking" /
                          "Performance benchmarking" / "OCR-based screen tracking" above
  vlm_experiments/         Standalone VLM probe, NOT part of the runtime pipeline — see
                          "VLM experiment" below
ocr_backend/              Root-level copy of the same OCRBackend interface — kept here as the
                          shared interface for a future non-PC backend; hsv_color_pipeline always imports
                          its OWN hsv_color_pipeline/ocr_backend/ copy, never this one
rk3576_deploy/             RK3576 (RKNN/NPU) deployment: ONNX/RKNN engines, board inference script
                          (independent reimplementation — see "RK3576 deployment" below)
docs/superpowers/specs/    Design docs for major features (screen tracking, pipeline parallelism, etc.)
hsv-find.py                Interactive HSV/BGR pixel inspector used to sample/tune inRange bounds
media/                     Sample monitor footage for local testing
```


---

### Accuracy benchmarking

`hsv_color_pipeline/benchmark/` measures the pipeline against a **manually-verified, per-second ground
truth** — `ground_truth_manual.csv` was built by visually reading `media/MH Vitals.mp4` frame by
frame (one frame per second, ~664 rows) via `make_review_sheets.py` (tiles frames into
contact-sheet images, kept alongside the sheets themselves in `frames_review/` as an audit trail),
never by trusting the OCR pipeline's own output — that would make any accuracy number circular.

Two independent benchmarks, both scoped to the 7 vitals ground truth tracks (`NBP`, `Pulse`,
`awRR`, `etCO2`, `SpO2`, `HR`, `Tperi`), and both runnable with or without screen tracking enabled
(`--no-screen-tracking`) to isolate whether tracking changes accuracy:

- **Value benchmark** (`value_benchmark.py`) — does `backend.last_vitals[field]` match ground
  truth exactly, for every second ground truth has a non-empty reading? Reports Correct / Wrong /
  Missed / False-Positive counts and Accuracy / Miss-Rate / False-Positive-Rate, per field and
  overall, plus a detailed per-cell CSV (`value_report.csv` / `value_report_tracking.csv`).
- **Label benchmark** (`label_benchmark.py`) — independent of the value above, does the pipeline
  recognize the right vital *name*, regardless of whether the accompanying number is also right?
  Two modes: **Mode 1 (raw)** is exact string match, no normalization at all (`"HR"` vs `"IR"` →
  Wrong); **Mode 2 (canonical)** first normalizes the recognized label to whichever of the 7 valid
  names it's closest to via RapidFuzz, accepted only at ≥80 similarity, else `"Unknown"` — a
  `"Unknown"` result on a field with no close match to any of the 7 valid vital names is a distinct
  outcome from `"Wrong"` (which means it resembled a *different* real vital than the one expected).
  Both modes share one alignment step (`label_metrics.align_labels`) — greedy nearest-first,
  one-to-one pairing between each second's expected fields and the raw recognized labels that
  second, by string similarity, mirroring `roi_merge.match_labels_with_values`'s own approach just
  over text instead of pixel distance.

```bash
python hsv_color_pipeline/benchmark/value_benchmark.py
python hsv_color_pipeline/benchmark/label_benchmark.py
python hsv_color_pipeline/benchmark/visualize_results.py   # re-renders the seaborn summary tables below
                                                     # from the report CSVs above - doesn't re-run OCR
python hsv_color_pipeline/benchmark/compare_baseline_vs_tracking.py  # baseline vs. tracking-enabled
                                                                # accuracy + FPS, side by side
```

`visualize_results.py` turns the three reports into seaborn-styled PNG tables (counts in blue,
rates/accuracy in a red-green scale) — `value_benchmark_table.png`, `label_raw_table.png`,
`label_canonical_table.png`, and `benchmark_summary.png` combining all three. Needs `pandas` +
`seaborn` + `matplotlib` (benchmark-only extras, see Requirements below) — not re-running OCR means
it stays fast even though the benchmarks themselves each take a full pass over the video.

Current numbers (this footage, this pipeline, refreshed 2026-07-23 after the PC pipeline-parallelism
change — accuracy is unaffected by that change since it only moved *when* Detection/Recognition
run, not *what* they compute): Value benchmark **83.1%** overall accuracy (weakest fields: `HR`
73.2%, `etCO2` 53.7%). Label benchmark: **83.5%** raw / **91.4%** canonical overall — canonical
normalization recovers most of `etCO2`'s misreadings (54.3% → 99.7%) since those are mostly small
character-level noise (a dropped subscript digit, a stray leading character), but makes no
difference at all for `HR` (73.5% in both modes) — those failures are genuine misses or
unrecognizable text, not spelling variants RapidFuzz can fix. See
`benchmark_comparison_baseline_vs_tracking.png` for how these numbers hold up with screen tracking
enabled vs. this always-full-detect baseline.

`rk3576_deploy/` has its own, older, self-contained `ground_truth.csv`/`compare_utils.py` pair
(different methodology — 10-second sampling, `imCO2`/NBP-sys-dia-map columns instead of the 7 fields
above) predating this per-second visual ground truth; see `rk3576_deploy/README.md`.


---

### Requirements

```
opencv-python
numpy
paddlepaddle      # or paddle-gpu for CUDA acceleration
paddleocr

# benchmark/ only
rapidfuzz         # label_metrics.py's canonical-label fuzzy matching
pandas            # visualize_results.py
seaborn           # visualize_results.py
matplotlib        # visualize_results.py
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

### Usage

#### Default run (PaddleOCR, GUI display, video from `hsv_color_pipeline/config.py`)

```bash
python hsv_color_pipeline/main.py
```

Each processed frame prints a `Vitals: {...}` line to the console — the clean, final
`{label: value}` reading (e.g. `Vitals: {'HR': '78', 'SpO7': '100', 'etCO2': '35'}`) — in addition
to the usual video overlay and profiler output.

#### Headless run on RK3576 (RKNN backend, no GUI)

```bash
python hsv_color_pipeline/main.py --backend rknn --video 0 --no-display \
    --det-model models/det.rknn --rec-model models/rec.rknn \
    --char-dict models/ppocr_keys_v1.txt --save output.mp4
```

#### CLI flags

| Flag                  | Description                                                    |
|-------------------------|------------------------------------------------------------------|
| `--video`              | Video file path, camera index, or RTSP URL                      |
| `--backend`            | `paddle` (default) or `rknn`                                     |
| `--no-display`         | Run headless, no GUI window                                     |
| `--no-screen-tracking` | Disable OCR-based screen tracking (safety kill-switch: always full-detect every frame — see "OCR-based screen tracking" above) |
| `--save <path>`        | Save annotated output to an `.mp4` file                          |
| `--every-n <N>`        | Process every Nth frame (skips OCR on the rest, keeps the display live) |
| `--det-model`          | RKNN detection model path (`.rknn`)                              |
| `--rec-model`          | RKNN recognition model path (`.rknn`)                            |
| `--char-dict`          | Recognition char dictionary path (`.txt`)                        |

#### Keyboard controls (when a GUI window is open)

| Key       | Action                                    |
|-----------|--------------------------------------------|
| `1` – `4` | Toggle color channels: green/yellow/white/red |
| `space`   | Pause / resume                            |
| `q`       | Quit                                      |


---

### Performance profiling

**PC pipeline parallelism (2026-07-23):** `main.py` no longer runs Detection and Recognition
sequentially on one thread. A background producer thread runs Frame Capture + `pipeline.detect()`
(HSV + Detection + ROI Merge + Crop) while the main/consumer thread runs `pipeline.recognize()`
(Recognition + OCR Result Merge + Visualization) for the *previous* frame, connected by a
`queue.Queue(maxsize=1)` — frame N+1's Detection overlaps with frame N's Recognition, mirroring the
same producer/consumer design already shipped for RK3576 (see `rk3576_deploy/README.md`). Each
thread carries its own `FrameProfiler` instance (`FrameProfiler`'s internal dicts aren't
thread-safe across threads), so the stage names/semantics below are unchanged, but the summary on
exit is now printed **twice** — once per thread — plus an overall FPS line for the two threads
combined (see "Summary on exit" below). `OCRBackend.attach_profilers(detect_profiler,
recognize_profiler)` (replacing the old single-profiler `attach_profiler`) wires each thread's
profiler into the matching half of `PaddleOCRBackend` (`ocr_backend/paddle_profiling.py`'s
`instrument_detector_stages`/`instrument_recognizer_stages`). Note that once screen tracking (above)
is in steady-state tracking mode, most frames skip Detection/ROI-Merge/Crop entirely — the
per-frame breakdown below is representative of a "cold"/"verify" (full-pipeline) frame; a
tracking-mode frame only pays a much smaller "Value-Only Recognition" cost.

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

ROI Merge                 :   5.86 ms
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

**Summary on exit (Ctrl-C, `q`, or end of video):** the per-frame breakdown and the stage names/
semantics below predate the thread split and are otherwise unchanged, but `main.py` now prints this
summary table **twice** — once for the producer/Detection thread's `FrameProfiler`, once for the
consumer/Recognition thread's — under `===== DETECTION THREAD (uretici) profili =====` /
`===== RECOGNITION THREAD (tuketici) profili =====` headers, preceded by an overall
`===== TOPLAM (iki thread birlikte, gercek pipeline hizi) =====` block (frames processed, total
elapsed, and the two threads' *combined* real-world FPS — not the sum of each thread's own FPS,
since they run concurrently). See "Performance benchmarking" below for a batch/offline tool that
captures exactly these same two per-thread tables plus the overall FPS into CSV + a seaborn chart,
for the full sample video rather than a single live session.

```
===== PERFORMANCE SUMMARY =====

Stage                    Avg(ms)   Min(ms)   Max(ms)   Percent
Frame Capture                2.4       1.9       4.1      1.1%
HSV Color Mask               8.1       6.8      12.5      3.7%
Mask Combine                 2.9       2.1       5.0      1.3%
Detection Preprocess         2.6       2.1       3.4      1.2%
Detection Inference         78.9      70.2      91.4     36.1%
Detection Postprocess       18.7      15.0      22.6      8.6%
ROI Merge                    5.6       5.2       7.6      2.6%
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
Average ROI Count         : 12.80
Average Recognition Time  : 58.83 ms
Average Per ROI           : 0.30 ms
Minimum ROI Time          : 0.18 ms
Maximum ROI Time          : 0.52 ms
Total ROI Processed       : 2944
```

Measured stages: `Frame Capture`, `HSV Color Mask`, `Mask Combine`, `Detection Preprocess`,
`Detection Inference`, `Detection Postprocess`, `ROI Merge`, `Crop Text Regions`,
`Recognition Preprocess` (per-ROI), `Recognition Inference`, `Recognition Decode`,
`Recognition Total`, `OCR Result Merge`, `Visualization`, `Video Write`, `Frame Total` — plus, on a
tracking-mode frame, `Value-Only Recognition` (the whole fast-path cost) or `Label Verification`
(a periodic verify-pass's cost) in place of the Detection/ROI-Merge/Recognition breakdown above.

**How Detection/Recognition are broken down without touching PaddleOCR's algorithm.** From the
outside, `PaddleOCR.ocr()` is one opaque call. Internally it already calls out to distinct
real objects for each stage — `TextDetector.predict()` calls `transform(...)` for preprocessing,
then `self.predictor.run(...)` for the model forward pass, then `self.postprocess_op(...)` +
`self.filter_tag_det_res(...)` for DB decode/box filtering; `TextRecognizer.__call__` calls
`resize_norm_img*(...)` per crop, then `self.predictor.run(...)`, then `self.postprocess_op(...)`
for CTC decoding. `ocr_backend/paddle_profiling.py` wraps each of those calls *in place* with a
timing shim that forwards args/kwargs/return values/exceptions completely unchanged — nothing is
reimplemented or altered, only wall-clock time is added around real, already-existing call
boundaries. `paddle_backend.py` calls `self._engine.text_detector`/`text_recognizer` directly
(rather than PaddleOCR's convenience `ocr()` method) specifically so ROI Merge has a place to sit
between them — the same instrumented `TextDetector`/`TextRecognizer` instances are used either way,
so all these hooks fire exactly as before. Each hook is independent and best-effort: PaddleOCR's
internals have shifted across versions (see `paddle_backend.py`'s fallback-chain constructor), so a
missing attribute just skips that one stage instead of raising.

**Why Recognition Inference/Decode are batch totals, not truly per-ROI.** PaddleOCR batches every
detected crop into a **single** model call and a **single** decode call per batch (up to
`rec_batch_num`, 16 by default). There is no real, separate "this ROI's inference" event in the code
to measure — faking one by dividing the batch time would be an estimate, not a measurement, so
`Recognition Inference`/`Recognition Decode` are reported as exactly what they are: the total time
for every ROI in that batch. `resize_norm_img*`, however, genuinely runs once per ROI inside that
same batching loop, so `Recognition Preprocess` *is* measured per-region (via `measure_roi()`, see
below) and gives a true per-ROI breakdown, and `Recognition Total` is the exact sum of
`Recognition Preprocess + Recognition Inference + Recognition Decode` for that frame — real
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

### Performance benchmarking

`hsv_color_pipeline/benchmark/perf_benchmark.py` measures the PC pipeline's real-world throughput — the
same producer(Detection)/consumer(Recognition) thread architecture `main.py` runs (see "Performance
profiling" above), not the single-threaded, 1-frame-per-second sampling `ocr_runner.py` uses for the
accuracy benchmarks above (that would only measure raw OCR speed, not the pipeline-parallelism
overlap `main.py` actually gets). It runs the full sample video end to end, every frame, headless
(no display/save/keyboard), with the same two separate `FrameProfiler` instances `main.py` uses, and
supports `--no-screen-tracking` the same way `main.py` does, writing two CSVs instead of printing to
a live console:

- `benchmark/perf_report.csv` / `perf_report_tracking.csv` — one row per (thread, stage): `avg_ms`/
  `min_ms`/`max_ms`/`count`/`percent` (that stage's share of its own thread's Frame Total) — via
  `FrameProfiler.get_stage_summary()`.
- `benchmark/perf_summary.csv` / `perf_summary_tracking.csv` — one row: `frames_processed`,
  `elapsed_s`, `overall_fps`, `producer_frame_total_avg_ms`, `consumer_frame_total_avg_ms` — the
  overall, real, two-threads-combined throughput, via `FrameProfiler.get_frame_total_summary()`.

```bash
python hsv_color_pipeline/benchmark/perf_benchmark.py
python hsv_color_pipeline/benchmark/perf_benchmark.py --no-screen-tracking \
    --report benchmark/perf_report.csv --summary benchmark/perf_summary.csv
python hsv_color_pipeline/benchmark/perf_visualize.py   # renders perf_report.csv/perf_summary.csv as a
                                                  # seaborn bar chart - doesn't re-run
```

Current numbers (this footage, isolated run — no other GPU work running concurrently), same
9289-frame video both ways:

| Run                         | Overall FPS | Producer (Detection) avg/frame | Consumer (Recognition) avg/frame |
|------------------------------|-------------|----------------------------------|-------------------------------------|
| Baseline (`--no-screen-tracking`) | **10.92**   | 56.8 ms | 115.9 ms |
| Screen tracking enabled (default) | **23.7**    | 9.2 ms  | 63.4 ms  |

The baseline run's achieved **~91.6 ms/frame** effective rate (1000 / 10.92) sits close to the
Recognition-thread bottleneck (115.9 ms) rather than near the sum of both (56.8 + 115.9 = 172.7 ms,
which is what a fully sequential, non-overlapped pipeline would need per frame) — confirming the
producer/consumer split is genuinely overlapping Detection and Recognition, not just running them
on separate threads cosmetically. Screen tracking roughly halves *both* threads' per-frame cost on
top of that overlap (most frames skip Detection/ROI-Merge entirely, and Recognition drops to just
the known value ROIs), for the >2x overall FPS gain above.


---

### Tuning HSV thresholds

If OCR misses text, the first thing to check is whether the relevant channel's `inRange` bounds in
`color_masks.py` need adjusting — not the pipeline logic. Use `hsv-find.py`, a standalone
HSV/BGR pixel inspector (click a pixel on an image or webcam frame, it computes and prints
ready-to-use `lower_hsv`/`upper_hsv` bounds with adjustable tolerance trackbars), to sample the
exact HSV range of the text you're missing and update the corresponding `*_LOW`/`*_HIGH` arrays.


---

### VLM experiment (standalone, not part of the pipeline)

`hsv_color_pipeline/vlm_experiments/vlm_bbox_state_test.py` is a self-contained probe script exploring
whether a small vision-language model could help locate on-screen labels — it is **not** imported
by, or in any way wired into, `app.py`/`pipeline.py`/`screen_tracker.py`/`config.py`. It runs
completely on its own:

```bash
python hsv_color_pipeline/vlm_experiments/vlm_bbox_state_test.py --video "media/MH Vitals.mp4" --interval 5
```

It uses `microsoft/Florence-2-base` (via `transformers`) and runs its `<OCR_WITH_REGION>` task once
per turn — this reads every text span on screen in a single call, then matches the recognized spans
against `EXPECTED_LABELS` by normalized (uppercased, alphanumeric-only) containment, rather than
using Florence-2's `<CAPTION_TO_PHRASE_GROUNDING>` task (tried first): grounding a bare abbreviation
like `"HR"` as if it were a describable visual object performed poorly, often falling back to a box
covering the whole frame. Re-queries on a fixed **video-timestamp** interval (`--interval`, default
5s) — video playback blocks for the duration of each VLM turn, and the found boxes are drawn on
every frame in between so they visibly hold still and only jump when the next turn completes. A
screen-state classification feature (`NORMAL`/`PAUSED`/`ALARM`) was also tried but dropped: Florence-2
only exposes fixed task tokens (captioning/detection/grounding/OCR/segmentation), not free-form
instruction-following, so it can't answer an open-ended classification question the way a model
like moondream2's `.query()` could.

This script requires `torch`/`transformers`/`pillow`, which are **intentionally not** in
`requirements.txt` — install them manually only if running this experiment:

```bash
pip install torch transformers pillow einops timm
```

**Why this stayed a standalone experiment instead of a pipeline feature:** an earlier attempt
integrated this same idea directly into `screen_tracker.py`'s tracking-recovery path (VLM finds
label positions when periodic verification fails, `paddle_backend.py`'s own detector/recognizer
finds the value next to each one) — real end-to-end testing surfaced two findings before it was
reverted: (1) a genuine thread-safety bug (`PaddleOCRBackend._engine.text_detector` is a single,
non-thread-safe Paddle object; calling it from a second thread crashed the producer thread's own
concurrent call, fixed with a lock — a fix worth remembering if a similar cross-thread call is ever
added again), and (2) the VLM's result was rarely useful in practice: native `try_build_reference()`
already retries every cold frame at ~150ms, so it almost always won the race before Florence-2's
10-30+ second turn finished — the recovered reference was usually discarded (tracking had already
been re-established another way) before the VLM's result even arrived. The pipeline integration was
fully reverted; only this standalone probe remains.

---

## Method 2: Role-Based Vital OCR (`role_based_vital_ocr/`)

**Full details (in Turkish, matching this codebase's existing documentation convention) live in
`role_based_vital_ocr/README.md` — this section is an English summary covering architecture, how to
run it, and current benchmark numbers.**

Where `hsv_color_pipeline/` isolates text by *color*, this approach makes no color or
pixel-coordinate assumptions at all: every box PaddleOCR/RKNN detects is classified into a **role**
— `CHROME` (menu/nav text), `HEADER`, `VITAL_LABEL`, `VITAL_VALUE`, `ALARM_LIMIT`, or `NBP` — purely
from a vocabulary file, regex/pattern matching, and each box's position *relative to* other boxes on
the same screen (never an absolute pixel coordinate). That's what makes it monitor-independent by
design: porting to a different monitor brand/layout is a **config edit, not a code change** (see
"Switching to a new monitor brand" below).

It was built in three phases, each adding a layer on top of the last:

- **Phase A** — the role classifier itself: CHROME/HEADER/VITAL_LABEL/VITAL_VALUE/ALARM_LIMIT/NBP
  role assignment, validated against 3 real monitor dumps (`tests/fixtures/`), with a value/label
  accuracy benchmark against the same ground-truth CSV the HSV pipeline uses.
- **Phase B** — a screen-tracking performance layer (`core/screen_tracker.py`) with the same goal as
  `hsv_color_pipeline/screen_tracker.py` (skip full detect+classify once the screen's layout is
  known to be stable) and a producer/consumer threaded architecture, independently implemented.
- **Phase C** — alarm banner + screen/layout/pause change detection (`core/screen_events.py`), plus
  — only when reference loss persists — a small text-only LLM (RKLLM runtime, Qwen2.5-0.5B-Instruct)
  that classifies the screen's overall *mode* (`NORMAL_MONITORING` / `SETTINGS_MENU` / `PAUSED` /
  `TREND_GRAPH_VIEW` / `UNKNOWN`) from the same OCR word+role data Phase A already produces — no
  image is re-examined, and the LLM is never asked about alarm severity (that stays fully
  deterministic, see below).

### How it works

```
video_source.VideoSource --> OCREngine.run() (detect+recognize, PaddleOCR/RKNN)
                          --> core/role_classifier.classify_frame()
                                 (vocabulary + regex + relative geometry -> per-box role)
                          --> geometry_grouper (cluster boxes, split VITAL_LABEL vs VITAL_VALUE
                                 by area-jump, same idea as roi_merge's ratio test but role-driven)
                          --> pattern_filter.detect_alarm_severity() (deterministic alarm read)
                          --> core/screen_tracker.py (skip full detect on stable frames — Phase B)
                          --> core/screen_state_classifier.py (LLM fallback — Phase C, rare)
                          --> core/annotate.py (status panel overlay)
```

`FrameResult` doesn't carry a bounding box per vital (unlike the HSV pipeline's annotated boxes) —
the GUI instead draws two summary panels: top-left lists every vital as `label: value unit [status]`
(color-coded by `VitalStatus`: green=OK, orange=NO_SIGNAL/NO_CUFF, yellow=NO_VALUE, red=UNKNOWN),
top-right lists active alarms + the Phase C screen-mode hint.

### Switching to a new monitor brand

No code or coordinate changes required — just:
1. Add that brand's button/menu vocabulary to `config/vocabulary.yaml` (append, don't remove
   existing entries).
2. Add that brand's vital name/aliases to `config/expected_vitals.yaml`.

### Running it

```bash
cd role_based_vital_ocr
pip install --break-system-packages -r requirements.txt

# GUI (default) — status panels drawn over the video, 'q' to quit
python main.py --video "../media/MH Vitals.mp4" --every-n 30

# Headless (no window, console only — for benchmarking/CI)
python main.py --video "../media/MH Vitals.mp4" --every-n 30 --no-display

# Phase A behavior (screen tracking off, full detect every frame — debug/comparison)
python main.py --video "../media/MH Vitals.mp4" --no-screen-tracking
```

Screen tracking is **on by default** (Phase B) — `main.py` runs the same producer/consumer thread
architecture as the HSV pipeline, and prints `kind=full|tracking|verify` plus `active_alarms=...`
and `screen_mode_hint=...` on every console line.

### Testing

```bash
cd role_based_vital_ocr
pytest tests/ -v
```

### Accuracy benchmarking (Phase A, full-detect baseline)

```bash
cd role_based_vital_ocr/benchmark
python value_benchmark.py
python label_benchmark.py
python visualize_results.py   # renders the same 3-panel PNG summary the HSV pipeline uses
```

Current numbers (`media/MH Vitals.mp4`, same ground truth as the HSV pipeline's benchmark, refreshed
2026-07-30 after a "forced value" bug fix — see `role_based_vital_ocr/README.md` for the full root
cause writeups):

| Vital   | Value Accuracy | Value MissRate | Value FPRate | Label Accuracy (raw) | Label Accuracy (canonical) |
|---------|----------------|-----------------|---------------|------------------------|------------------------------|
| NBP     | 51.4%          | 48.6%           | 8.6%          | 52.3%                  | 52.6%                        |
| Pulse   | 99.2%          | 0.0%            | 15.4%         | 32.0%                  | 100.0%                       |
| awRR    | 100.0%         | 0.0%            | 6.7%          | 92.1%                  | 100.0%                       |
| etCO2   | 92.0%          | 7.1%            | 0.0%          | 95.2%                  | 99.8%                        |
| SpO2    | 99.7%          | 0.3%            | 0.0%          | 84.9%                  | 99.8%                        |
| HR      | 99.4%          | 0.3%            | 7.1%          | 99.8%                  | 100.0%                       |
| Tperi   | 99.8%          | 0.0%            | 3.4%          | 100.0%                 | 100.0%                       |
| **OVERALL** | **91.7%**  | **8.0%**        | **5.2%**      | **79.1%**              | **93.2%**                    |

NBP is this method's known weak spot (~51-52% on both value and label) — the "160" false-positive
bug that used to make it worse is fixed (see `role_based_vital_ocr/README.md`'s "Çözülmüş geçmiş
bug'lar" section), but NBP's remaining low accuracy is a separate, not-yet-root-caused issue, called
out explicitly as out of scope for the current phase (this project's goal is proving the classifier
generalizes across monitor brands, not perfecting any one video's numbers).

### Phase B: Screen tracking (performance layer)

Same motivation as the HSV pipeline's tracking layer: once the same vital set reads stable for a few
consecutive frames (`reference_lock_frames`, default 3), a `ScreenReference` locks in, and
subsequent frames only re-recognize the known value/label boxes (`OCREngine.recognize_rois()`) — no
detector call at all. A background VERIFY pass every `verify_interval_sec` (default 5.0s)
re-validates the reference and folds in any newly-appeared vitals.

Measured on `media/MH Vitals.mp4` (1500 frames):

| Mode                             | FPS       | Time (1500 frames) |
|-----------------------------------|-----------|----------------------|
| Baseline (full detect every frame) | 5.69      | 263.5s               |
| Tracking enabled                   | **28.33** | 53.0s                |

**~5.0x speedup.** Tracking-mode's *own* accuracy (measured separately via
`value_benchmark.py --tracking` / `label_benchmark.py --tracking`, since the baseline benchmark's
per-second seek-sampling is incompatible with tracking's frame-to-frame state) comes out at 93.7%
value / 97.4-97.5% label overall — label accuracy in particular is noticeably *higher* than the
full-detect baseline, since a locked reference keeps re-reading the same correct label box instead
of re-classifying it (and re-risking a misread) every single frame.

### Phase C: Alarm severity + screen-state classification

- **Alarm severity** (`core/role_classifier/pattern_filter.py::detect_alarm_severity`) is fully
  deterministic — it reads the monitor's own alarm banner text (e.g. `"** Tperi High **"`) and maps
  it to the nearest vital label, with no LLM involved at all. Hardened against three real, screenshot-verified
  root causes (named-condition alarms like `"*** EXTREME BRADY"`, banner-to-label distance
  mismatches, and explicit vital names in parentheses like `"*** BRADY (Pulse)"`) — see
  `role_based_vital_ocr/README.md`'s "Alarm modülü sağlamlaştırma" section for the full writeup. This
  module is now considered feature-complete/frozen.
- **Screen-state classification** (`core/screen_state_classifier.py`) is the fallback for everything
  alarm detection doesn't cover — is the screen showing normal monitoring, a settings menu, a paused
  state, or a trend graph? A cheap prefilter answers this from OCR'd chrome words directly whenever
  possible; only when that's inconclusive *and* reference loss has persisted for multiple VERIFY
  cycles does it fall through to a real LLM call (Qwen2.5-0.5B-Instruct, converted to `.rkllm` for
  the board — PC-side testing uses a real transformers backend, `core/llm_engine.py`). The LLM is
  never asked about alarm severity or clinical meaning — only the screen's operating mode.
- Both are surfaced in the GUI as a top-right panel (`core/annotate.py::draw_alarm_and_llm_panel`)
  and on every console line (`active_alarms=...`, `screen_mode_hint=...`).
- **Two selectable PC-side screen-state backends** — `--screen-state-llm <path>` (the text-only
  Qwen2.5-0.5B-Instruct backend above, `core/llm_engine.py`) or `--screen-state-vlm <model id>` (an
  image-based alternative, `core/vlm_engine.py::FlorenceVlmEngine`, using Florence-2's smallest
  checkpoint, `microsoft/Florence-2-base`) — `main.py`'s CLI flags are mutually exclusive, exactly
  one backend runs per session. Florence-2 has no free-form instruction-following (only fixed task
  tokens), so this backend runs a fixed `<MORE_DETAILED_CAPTION>` task on the current frame and maps
  the resulting free-text caption to one of the 5 categories via a keyword heuristic — noticeably
  weaker than the text LLM's scoring-guaranteed output by construction, kept for
  comparison/experimentation rather than as a recommended default. See `core/vlm_engine.py`'s
  docstring and `role_based_vital_ocr/README.md`'s own writeup for the full tradeoff.

### Project layout

```
role_based_vital_ocr/
  main.py                     Entry point: CLI + producer/consumer video loop
  config/
    vocabulary.yaml           Per-monitor-brand button/menu word lists (append-only across brands)
    expected_vitals.yaml      Per-monitor-brand vital name/alias lists
    settings.py                Tunable ratios/thresholds (min_value_to_label_ratio, etc.)
  core/
    role_classifier/          Vocabulary + regex + geometry -> per-box role classification,
                              alarm-severity detection, canonical label normalization
    ocr_engine.py              PaddleOCR/RKNN detect+recognize wrapper
    pipeline.py                 Per-frame orchestration (classify -> track -> alarm cache -> LLM trigger)
    screen_tracker.py           Screen-tracking state machine (Phase B, see above)
    screen_events.py            Alarm banner / layout / pause change detection (Phase C)
    screen_state_classifier.py  LLM-based screen-mode fallback classifier (Phase C)
    llm_engine.py                PC-side real Qwen2.5-0.5B-Instruct backend (transformers)
    vlm_engine.py                 Alternative image-based backend (Florence-2, mutually exclusive with llm_engine.py)
    annotate.py                  GUI status/alarm/LLM panel drawing
    video_source.py               cv2.VideoCapture wrapper
  rkllm_conversion/            PC-side tooling to convert Qwen2.5-0.5B-Instruct to .rkllm for the board
  models/                      Qwen2.5-0.5B-Instruct (HF) + its .rkllm conversion
  benchmark/                   Value/label/perf benchmarks + Faz A vs Faz B comparison (see above)
  tests/                       pytest suite, incl. 3 real-monitor-dump fixtures
  docs/superpowers/            Design docs for major features (screen tracking, alarm/LLM panel, etc.)
```

### Requirements

```
opencv-python
numpy
paddlepaddle
paddleocr
pyyaml            # config/vocabulary.yaml, config/expected_vitals.yaml
rapidfuzz         # canonical label matching
transformers      # core/llm_engine.py's real Qwen2.5-0.5B-Instruct backend (PC-side testing only)
torch             # required by transformers above
pillow            # core/vlm_engine.py's Florence-2 backend (--screen-state-vlm, alternative to the above)
pandas            # benchmark/ report tables
seaborn           # benchmark/visualize_results.py, compare_faz_a_vs_faz_b.py
matplotlib        # benchmark/visualize_results.py, compare_faz_a_vs_faz_b.py
pytest            # tests/
```

See `role_based_vital_ocr/requirements.txt` for exact versions. The RKLLM runtime itself
(`librkllmrt.so`) is board-only, exactly like `rknnlite` — it cannot be installed or run on PC/x86.

---

## Comparing the two methods

Both methods were benchmarked against the same manually-verified, per-second ground truth
(`media/MH Vitals.mp4`, 7 vitals: `NBP`, `Pulse`, `awRR`, `etCO2`, `SpO2`, `HR`, `Tperi`), so these
numbers are directly comparable — not just "similar setup," the literal same CSV and video.

### Accuracy (full-detect baseline, screen tracking off)

| Metric                          | `hsv_color_pipeline/` | `role_based_vital_ocr/` |
|-----------------------------------|------------------------|----------------------------|
| Value accuracy (overall)          | 83.1%                  | **91.7%**                  |
| Weakest value field                | HR 73.2%, etCO2 53.7%   | NBP 51.4%                   |
| Label accuracy, raw (overall)      | 83.5%                   | 79.1%                       |
| Label accuracy, canonical (overall) | 91.4%                  | **93.2%**                  |

### Throughput (PC, screen tracking enabled vs. baseline)

| Metric                          | `hsv_color_pipeline/` | `role_based_vital_ocr/` |
|-----------------------------------|------------------------|----------------------------|
| Baseline FPS (no tracking)         | 10.92                  | 5.69                        |
| Tracking-enabled FPS               | 23.7                    | **28.33**                   |
| Speedup from tracking              | ~2.2x                  | **~5.0x**                   |

### Takeaways

- **Role-based OCR is more accurate on this footage overall** (91.7% vs 83.1% value accuracy) and
  gets a bigger relative speedup from screen tracking (~5x vs ~2.2x) — but neither pipeline's
  strengths and weaknesses line up field-by-field: HSV masking struggles most with `HR`/`etCO2`,
  while role-based struggles almost entirely with `NBP` (a still-open, not-yet-root-caused issue —
  see `role_based_vital_ocr/README.md`'s "Bilinen kapsam dışı kalan durumlar" section).
- **HSV masking is the more mature, more heavily tuned pipeline** — its heuristics (unclip ratio,
  cluster distances, exclusion regions) went through more iterations against this exact footage.
  Role-based OCR's Phase A/B/C development is newer and has explicitly-acknowledged open items (NBP
  accuracy, no per-stage profiler yet, no cross-thread lock around detector/recognizer calls).
- **Only role-based OCR is designed to generalize to a different monitor brand** without code
  changes — that's its entire reason for existing, not a side effect. If you need to run this
  against monitor footage this project has never seen, start there.
- **Only role-based OCR detects alarm severity and screen state** (menu/paused/trend-view) — the HSV
  pipeline has no equivalent feature at all.

---

## RK3576 deployment

`rk3576_deploy/` contains independent, self-contained board ports of **both** methods above, each
with its own RKNN conversion + on-device inference path: ONNX export, RKNN-toolkit2 conversion, a
simulator engine for testing off-board, and a `board` engine that loads `.rknn` models directly
through `rknnlite.api.RKNNLite`.

| Folder                                    | Ports                | Status |
|---------------------------------------------|-----------------------|----------|
| `rk3576_deploy/hsv_color_pipeline/`          | `hsv_color_pipeline/` | Most mature — full accuracy/perf validation chain against Paddle-native/ONNX/RKNN-sim, real board profiling and NPU tuning (NHWC layout, batch=8, multi-core, pipeline parallelism). See `rk3576_deploy/hsv_color_pipeline/README.md`'s changelog for the complete history. |
| `rk3576_deploy/role_based_vital_ocr/`        | `role_based_vital_ocr/` | Synced as of 2026-08-03 — role classifier, alarm-severity fixes, and screen-state classifier logic all ported; the RKLLM screen-state backend (`core/rkllm_engine.py`) additionally attempts a best-effort adaptation of the PC-side LLM scoring approach (few-shot priming only — true PMI-style scoring isn't portable, since RKLLM's C API exposes no tokenizer binding). See `rk3576_deploy/role_based_vital_ocr/README.md` for the full port notes and this limitation's detailed writeup. |

Both ports import nothing from their PC-side counterparts or the root `ocr_backend/` — each folder
can be copied onto the board entirely on its own. Each also has its own screen-tracking counterpart
mirroring its PC-side design, and its own tracking-vs-baseline benchmark tooling.

**`rk3576_deploy/hsv_color_pipeline/` in sync as of 2026-07-22:** `roi_merge.py`'s fixes
(`EXCLUDED_REGIONS`, `_tight_bbox_for_color`, `_normalize_label_text`, `clean_nbp_text`/
`extract_nbp_reading`) and `det_db_unclip_ratio` are ported and match the PC repo's copies;
`hsv_mask.py` also picked up the mask-stabilization morphological close that
`color_masks.py::build_combined_mask` already had. Beyond parity, this port has FPS optimizations
with no PC-side counterpart (they only make sense for the RKNN/NPU runtime): NHWC-native tensor
layout, recognition batching at a fixed RKNN batch size, a detection canvas sized to this footage's
actual aspect ratio instead of a wasteful square letterbox, RK3576 multi-core NPU (`--core`), and
pipeline parallelism (Detection and Recognition on separate threads). The recognition model's
`.rknn` is no longer built from this repo's own `paddle2onnx` export either — see
`rk3576_deploy/hsv_color_pipeline/README.md` for why (a real, unexplained numeric drift in that
export path) and which external ONNX source it uses instead.

**`rk3576_deploy/role_based_vital_ocr/` in sync as of 2026-08-03:** the alarm-severity hardening and
screen-state classifier fixes made on the PC side (see Method 2's "Phase C" section above) were
ported over, verified with 178/178 tests passing. The one PC feature that could **not** be fully
ported is the LLM scoring calibration half of the screen-state classifier fix — `rkllm_engine.py`'s
`_build_primed_prompt` embeds the same few-shot examples as literal prompt text (the portable half
of the fix), but the PMI-style log-likelihood scoring/calibration half requires a tokenizer binding
that RKLLM Runtime's C API doesn't expose, so it's a weaker, defensively-wrapped fallback rather than
the PC side's full fix — documented extensively in that module's own docstring and
`rk3576_deploy/role_based_vital_ocr/README.md`.

---

## Notes

- `hsv_color_pipeline/` has no test suite, linter, or CI — verify changes by running
  `hsv_color_pipeline/main.py` against the sample video in `media/`. `role_based_vital_ocr/` does
  have a pytest suite (`role_based_vital_ocr/tests/`, run via `pytest tests/ -v` from that folder),
  including fixtures built from 3 real monitor dumps.
- Comments and docstrings are a mix of Turkish and English throughout the codebase — this is
  intentional; preserve the existing convention when editing a file rather than translating it. Both
  `hsv_color_pipeline/README.md`-equivalent content (this file) and `rk3576_deploy/README.md`s follow
  the same split: this root README is in English, while `role_based_vital_ocr/README.md` and each
  `rk3576_deploy/*/README.md` are in Turkish.
- `paddle_gpu/` is a committed (gitignored) virtualenv — its contents are not part of the project.
- `sample-project/` is a vendored third-party reference repo that the HSV color-masking approach
  was adapted from; it is not part of this project's own code.
