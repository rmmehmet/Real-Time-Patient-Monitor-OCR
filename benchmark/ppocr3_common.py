# -*- coding: utf-8 -*-
"""
ppocr3_common.py
================
Shared orchestration for the three PaddleOCR 3.x model benchmark scripts
(benchmark_ppocrv6_tiny.py, benchmark_ppocrv6_small.py,
benchmark_ppocrv5_mobile.py). Runs in the isolated .venv_ppocr3 virtualenv
(paddleocr>=3.0) - NOT the project's main environment (paddleocr==2.8.1,
used by ocr_backend/paddle_backend.py, which this file never imports or
touches).

Reuses the existing, unmodified project modules for everything except the
model calls themselves: video_source.py, color_masks.py, roi_merge.py,
annotate.py, profiler.py, config.py, benchmark/gt_loader.py,
benchmark/value_metrics.py - none of these import paddleocr at all, so they
work identically under this isolated venv's interpreter.

get_rotate_crop_image() is the one genuinely new piece of code: the
production pipeline gets this from paddleocr 2.8.1's own internal
tools.infer.predict_system module (see ocr_backend/paddle_backend.py's
_crop_functions()), which does not exist in paddleocr>=3.0's package
layout. This is the same well-known PaddleOCR perspective-warp crop
algorithm, reimplemented here standalone - not a different algorithm.

res_dict() normalizes whatever shape paddleocr>=3.0's
TextDetection/TextRecognition .predict() results come back as (a plain
dict, or an object exposing a .json property) into one plain dict, so the
rest of this file doesn't need to know which shape the installed version
uses - see the module docstring's own Task 1 verification step for what
was actually observed.
"""
import numpy as np
import cv2


def get_rotate_crop_image(img: np.ndarray, quad) -> np.ndarray:
    """Crops and perspective-warps a quadrilateral text region out of
    `img` into an upright rectangle - the same algorithm PaddleOCR's own
    tools.infer.predict_system.get_rotate_crop_image uses (quad's 4 points
    in order: top-left, top-right, bottom-right, bottom-left). Rotates 90
    degrees if the resulting crop is much taller than wide (tall/narrow
    vertical text), matching the original's behavior.
    """
    points = np.asarray(quad, dtype=np.float32)
    img_crop_width = int(max(
        np.linalg.norm(points[0] - points[1]),
        np.linalg.norm(points[2] - points[3]),
    ))
    img_crop_height = int(max(
        np.linalg.norm(points[0] - points[3]),
        np.linalg.norm(points[1] - points[2]),
    ))
    if img_crop_width <= 0 or img_crop_height <= 0:
        return np.zeros((0, 0, 3), dtype=img.dtype)

    pts_std = np.float32([
        [0, 0],
        [img_crop_width, 0],
        [img_crop_width, img_crop_height],
        [0, img_crop_height],
    ])
    matrix = cv2.getPerspectiveTransform(points, pts_std)
    dst_img = cv2.warpPerspective(
        img, matrix, (img_crop_width, img_crop_height),
        borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC,
    )
    dst_h, dst_w = dst_img.shape[:2]
    if dst_w > 0 and dst_h * 1.0 / dst_w >= 1.5:
        dst_img = np.rot90(dst_img)
    return dst_img


def res_dict(result) -> dict:
    """Normalizes one paddleocr>=3.0 .predict() result item (whatever
    shape it comes back as) into a single plain dict with the actual
    fields (dt_polys/dt_scores for detection, rec_text/rec_score for
    recognition) - see this module's docstring / Task 1's verification
    step for what the installed version's real shape is.
    """
    data = result.json if hasattr(result, "json") else result
    return data.get("res", data)
