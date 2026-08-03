"""
PP-OCR (det + rec) pre/post-processing - PaddleOCR source code samples (logic) 
are used, but the code is rewritten in a single file for RKNN deployment.

Referenced PaddleOCR files (logically):
  - ppocr/data/imaug/operators.py          -> DecodeImage (img_mode=BGR!), DetResizeForTest
  - ppocr/postprocess/db_postprocess.py    -> DBPostProcess (pyclipper unclip, box_score_fast)
  - ppocr/data/imaug/rec_img_aug.py        -> resize_norm_img (rec preprocessing)
  - tools/infer/utility.py                 -> get_rotate_crop_image
  - tools/infer/predict_det.py             -> order_points_clockwise, clip_det_res,
                                               filter_tag_det_res

Critical Note: Color Channel Order (BGR vs RGB)
-------------------------------
PaddleOCR's DecodeImage transform uses img_mode='BGR' by default.
This means that both detection and recognition normalization (mean/std) is 
applied DIRECTLY to the BGR channel order, and it is NEVER converted to RGB. 
In this file, cv2.cvtColor is deliberately NOT called - adding 
it would deviate from PaddleOCR's actual behavior.

Dependencies: pip install opencv-python numpy shapely pyclipper
"""
import math

import cv2
import numpy as np
import pyclipper
from shapely.geometry import Polygon

# ---------------------------------------------------------------------------
# 0) Constants (Export and Inference Parameters)
# ---------------------------------------------------------------------------
# (H, W) - Const dimensions for RKNN deployment (letterbox padding is applied).
# 2026-07-22 perf pass: was (960, 960) - a square canvas wastes ~44% of its
# pixels as black letterbox padding on this project's actual 1280x720 (16:9)
# footage (scale=min(960/720,960/1280)=0.75 -> content only fills 960x540 of
# the 960x960 canvas). Changed to (544, 960) - still a multiple of 32 (the
# DB backbone's stride requirement), sized to fit this footage's real aspect
# ratio (960x540 content fits inside 960x544 with only 4 rows of padding,
# under 1% waste). The det model was re-exported/re-converted at this new
# input shape (model_conversion/paddle_to_onnx.py + onnx_to_rknn.py
# --det-input-shape 544 960) and requalified end to end (Paddle-native vs
# ONNX vs RKNN-sim numeric equivalence + full-video benchmark accuracy) -
# see docs/superpowers/plans/2026-07-22-rk3576-fps-optimization.md.
# If you point this pipeline at a different, non-16:9 video source, this
# shape will still work correctly (the letterbox math handles any aspect
# ratio) - it just won't be maximally tight for that source.
DET_INPUT_SHAPE = (544, 960)
REC_INPUT_SHAPE = (48, 320)   # (H, W) - Const dimensions for RKNN deployment (letterbox padding is applied)

DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # BGR channel order (PaddleOCR uses BGR, not RGB)
DET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Precomputed so det_preprocess can do (canvas * DET_SCALE - DET_SHIFT) in one
# pass instead of the original (canvas/255 - DET_MEAN)/DET_STD in three passes -
# same real-number formula (canvas/(255*STD) - MEAN/STD == canvas*(1/(255*STD)) - MEAN/STD),
# just fewer full-array elementwise ops. Float32 reordering introduces only
# ~1e-7-level rounding noise, far below anything that could flip a DB
# threshold decision (measured drift needed for that was >=1e-3, see
# DB_UNCLIP_RATIO's note above).
DET_SCALE = (1.0 / (255.0 * DET_STD)).astype(np.float32)
DET_SHIFT = (DET_MEAN / DET_STD).astype(np.float32)

# PaddleOCR CLI defaults (det_db_thresh / det_db_box_thresh / det_db_unclip_ratio)
DB_THRESH = 0.3
DB_BOX_THRESH = 0.6
# PaddleOCR'in kendi varsayilani 1.5'ti - ana projede (ocr_backend/paddle_backend.py,
# DEFAULT_DET_DB_UNCLIP_RATIO) gercek footage'da 3.0'a yukseltildi: DB'nin frame-basina
# olasilik haritasi ince/kucuk glyph'lerde (bu footage'da "HR" etiketi) kararsiz, ayni
# statik piksellerde bile kutunun sol kenari kareden kareye kayip bazen "H" harfinin sol
# cizgisini kirpiyor ("HR" yerine "1R"/"IR"/"HF" okunuyor). unclip_ratio'yu artirmak her
# kutuya daha fazla pay birakip bu titremeyi yutuyor - 150 kare ornekte olculdu: 1.5 ->
# ~%57 dogru "HR" okuma, 3.0 -> ~%92, 3.5 -> ~%96 (yeni sahte kutu birlesmesi yok);
# ~4.0'in ustunde komsu piksel sizmaya basliyor. Bu, model yapisina degil DB
# post-processing'in kendi (pyclipper unclip) esigine ait bir parametre oldugu icin
# burada da ayni deger kullanildi - kartta/simulatorde henuz dogrulanmadi.
DB_UNCLIP_RATIO = 3.0
DB_MAX_CANDIDATES = 1000
DB_MIN_SIZE = 3


# ---------------------------------------------------------------------------
#1) DETECTION PREPROCESS - DetResizeForTest logic + letterbox for RKNN# 
# ---------------------------------------------------------------------------
# In the original PaddleOCR (resize_image_type0), the image is resized while
# preserving the aspect ratio, and the model receives input of VARIABLE
# dimensions (the fully-convolutional DB network accepts any size that is a
# multiple of 32). However, since the RKNN NPU requires a FIXED input shape,
# we preserve the aspect ratio and place the image onto a fixed 960x960
# canvas using letterbox padding (adding empty space to the right and bottom).
# Consequently, the post-processing step utilizes only the `resize_h` x
# `resize_w` region containing the actual content (the padded area is
# completely excluded); this ensures the mathematical result matches the
# original PaddleOCR mapping exactly.
#
# _det_canvas/_det_last_resize: module-level reusable buffer (2026-07-22 perf
# pass). For a fixed video/camera resolution, resize_h/resize_w are IDENTICAL
# every frame, so the black letterbox padding never actually needs re-zeroing
# after the first frame - only the [:resize_h, :resize_w] region ever gets
# overwritten, and it always gets overwritten before det_preprocess reads it
# back out. Re-allocating (and zero-filling) an 11 MB uint8 array every single
# frame was pure waste; this only re-zeros if resize_h/resize_w actually
# change (e.g. the video source's own resolution changes mid-run).
_det_canvas = None
_det_last_resize = None


def det_preprocess(img_bgr: np.ndarray):
    """PaddleOCR DetResizeForTest + letterbox padding for RKNN deployment.
    The original DetResizeForTest resizes the image while preserving the aspect
    ratio, but the RKNN NPU requires a fixed input shape. Therefore, we place the
    resized image onto a fixed 960x960 canvas using letterbox padding (adding
    empty space to the right and bottom). The post-processing step uses only the
    `resize_h` x `resize_w` region containing the actual content (the padded area
    is completely excluded); this ensures the mathematical result matches the
    original PaddleOCR mapping exactly.
    
    Args:
        img_bgr (np.ndarray): Input image in BGR format.

    Returns:
        tuple: Preprocessed image and metadata.
    """
    h0, w0 = img_bgr.shape[:2]
    canvas_h, canvas_w = DET_INPUT_SHAPE

    scale = min(canvas_h / h0, canvas_w / w0)
    resize_h = max(int(round(h0 * scale)), 1)
    resize_w = max(int(round(w0 * scale)), 1)

    resized = cv2.resize(img_bgr, (resize_w, resize_h), interpolation=cv2.INTER_LINEAR)

    global _det_canvas, _det_last_resize
    if _det_canvas is None:
        _det_canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    elif (resize_h, resize_w) != _det_last_resize:
        _det_canvas[:] = 0  # letterbox boyutu degisti (video kaynagi degisti) - eski icerik temizlenmeli
    _det_last_resize = (resize_h, resize_w)
    _det_canvas[:resize_h, :resize_w, :] = resized

    # Fused normalize (bkz. DET_SCALE/DET_SHIFT'in yukaridaki notu): tek
    # carpma-cikarma gecisi, eskiden 3 ayri tam-array gecisiydi (astype/255,
    # -MEAN, /STD). BGR channel order (PaddleOCR uses BGR, not RGB).
    img = _det_canvas.astype(np.float32) * DET_SCALE - DET_SHIFT
    # NHWC, not NCHW: RKNN's NPU executes convolutions natively in NHWC - feeding
    # NCHW makes rknn-toolkit2 insert a per-call CPU-side transpose before every
    # inference (the "input need NHWC data format, but NCHW set" warning).
    # Feeding it already-NHWC skips that transpose. Verified in the WSL
    # rknn-toolkit2 simulator: feeding the identical tensor as NCHW vs. as a
    # transposed NHWC array (with the matching data_format in engines.py) gives
    # bit-identical output (max diff 0.0) - this is a memory-layout hint, not a
    # numeric change, so det_postprocess's math below is untouched.
    img = np.expand_dims(img, 0)      # NHWC (canvas is already HWC)
    # ascontiguousarray: verified a no-op here (img is already C-contiguous
    # after the ops above) - kept as a cheap safety net, not a real copy.
    img = np.ascontiguousarray(img, dtype=np.float32)

    meta = {"src_h": h0, "src_w": w0, "resize_h": resize_h, "resize_w": resize_w}
    return img, meta


# ---------------------------------------------------------------------------
# 2) DETECTION POSTPROCESS - DBPostProcess
# ---------------------------------------------------------------------------
def _get_mini_boxes(contour):
    """"Returns the minimum area rectangle for a contour and its shortest side length.
    Args:
        contour (np.ndarray): Input contour.

    Returns:
        tuple: Minimum area rectangle and shortest side length.
    """
    bounding_box = cv2.minAreaRect(contour)
    points = sorted(list(cv2.boxPoints(bounding_box)), key=lambda x: x[0])

    if points[1][1] > points[0][1]:
        index_1, index_4 = 0, 1
    else:
        index_1, index_4 = 1, 0
    if points[3][1] > points[2][1]:
        index_2, index_3 = 2, 3
    else:
        index_2, index_3 = 3, 2

    box = [points[index_1], points[index_2], points[index_3], points[index_4]]
    return box, min(bounding_box[1])


def _box_score_fast(pred_prob, box):
    """Calculates the mean score of the pixels inside a detected 
    box on the probability map.
    
    Args:
        pred_prob (np.ndarray): Probability map.
        box (np.ndarray): Bounding box coordinates.

    Returns:
        float: Mean score of the pixels inside the box.
    """
    h, w = pred_prob.shape[:2]
    box = box.copy()
    xmin = np.clip(np.floor(box[:, 0].min()).astype("int32"), 0, w - 1)
    xmax = np.clip(np.ceil(box[:, 0].max()).astype("int32"), 0, w - 1)
    ymin = np.clip(np.floor(box[:, 1].min()).astype("int32"), 0, h - 1)
    ymax = np.clip(np.ceil(box[:, 1].max()).astype("int32"), 0, h - 1)

    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    box[:, 0] -= xmin
    box[:, 1] -= ymin
    cv2.fillPoly(mask, box.reshape(1, -1, 2).astype("int32"), 1)
    return cv2.mean(pred_prob[ymin:ymax + 1, xmin:xmax + 1], mask)[0]


def _unclip(box, unclip_ratio):
    """Expands a detected box by a specified unclip ratio using pyclipper.
    
    Args:
        box (np.ndarray): Bounding box coordinates.
        unclip_ratio (float): Unclip ratio.

    Returns:
        np.ndarray: Expanded box coordinates.
    """
    poly = Polygon(box)
    distance = poly.area * unclip_ratio / poly.length
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(box, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    expanded = np.array(offset.Execute(distance))
    return expanded

def _boxes_from_bitmap(pred_prob, bitmap, dest_w, dest_h):
    """PaddleOCR DBPostProcess logic: Extracts boxes from the probability map and bitmap.
    
    Args:
        pred_prob (np.ndarray): Probability map.
        bitmap (np.ndarray): Binary bitmap of detected text regions.
        dest_w (int): Destination width.
        dest_h (int): Destination height.
    Returns:
        list: List of extracted boxes.
        list: List of corresponding scores.
    """
    height, width = bitmap.shape

    contours, _ = cv2.findContours((bitmap * 255).astype(np.uint8),
                                    cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    num_contours = min(len(contours), DB_MAX_CANDIDATES)

    boxes, scores = [], []
    for index in range(num_contours):
        contour = contours[index]
        points, sside = _get_mini_boxes(contour)
        if sside < DB_MIN_SIZE:
            continue
        points = np.array(points)

        score = _box_score_fast(pred_prob, points.reshape(-1, 2))
        if score < DB_BOX_THRESH:
            continue

        box = _unclip(points, DB_UNCLIP_RATIO)
        if len(box) == 0:
            continue
        box = box.reshape(-1, 1, 2)
        box, sside = _get_mini_boxes(box)
        if sside < DB_MIN_SIZE + 2:
            continue
        box = np.array(box, dtype=np.float32)

        box[:, 0] = np.clip(np.round(box[:, 0] / width * dest_w), 0, dest_w)
        box[:, 1] = np.clip(np.round(box[:, 1] / height * dest_h), 0, dest_h)
        boxes.append(box)
        scores.append(score)
    return boxes, scores

def _order_points_clockwise(pts):
    """Orders the points of a quadrilateral in clockwise order 
    starting from the top-left point.
    Args:
        pts (np.ndarray): Input points of shape (4, 2).
    Returns:
        np.ndarray: Points ordered in clockwise direction.
    """
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    tmp = np.delete(pts, (np.argmin(s), np.argmax(s)), axis=0)
    diff = np.diff(tmp, axis=1)
    rect[1] = tmp[np.argmin(diff)]
    rect[3] = tmp[np.argmax(diff)]
    return rect

def det_postprocess(pred: np.ndarray, meta: dict):
    """PaddleOCR DBPostProcess logic: Extracts boxes from the probability map and bitmap.
    Args:
        pred (np.ndarray): Probability map from the detection model.
        meta (dict): Metadata containing original and resized dimensions.
    Returns:
        list: List of extracted boxes.
    """
    if pred.ndim == 4:
        pred = pred[0, 0]
    elif pred.ndim == 3:
        pred = pred[0]

    resize_h, resize_w = meta["resize_h"], meta["resize_w"]
    src_h, src_w = meta["src_h"], meta["src_w"]

    # Important: We do NOT include the letterbox padding area in post-processing -
    # we use only the region containing the actual content (resize_h x resize_w),
    # ensuring that the width/height scaling remains perfectly consistent
    # with the original PaddleOCR mapping (assuming bitmap size == post-resize size).
    pred_crop = pred[:resize_h, :resize_w]
    bitmap = (pred_crop > DB_THRESH).astype(np.uint8)

    raw_boxes, _scores = _boxes_from_bitmap(pred_crop, bitmap, src_w, src_h)

    final_boxes = []
    for box in raw_boxes:
        box = _order_points_clockwise(box)
        box[:, 0] = np.clip(box[:, 0], 0, src_w - 1)
        box[:, 1] = np.clip(box[:, 1], 0, src_h - 1)

        rect_w = int(np.linalg.norm(box[0] - box[1]))
        rect_h = int(np.linalg.norm(box[0] - box[3]))
        if rect_w <= 3 or rect_h <= 3:
            continue
        final_boxes.append(box.astype(np.float32))
    return final_boxes

# ---------------------------------------------------------------------------
# 3) TEXT CROP - get_rotate_crop_image (tools/infer/utility.py)
# ---------------------------------------------------------------------------
def get_rotate_crop_image(img: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Crops a rotated rectangle from the image based on the provided points.

         Args:
            img (np.ndarray): Input image.
            points (np.ndarray): Coordinates of the rectangle's corners.
        Returns:
            np.ndarray: Cropped image.
        """
    assert points.shape == (4, 2), "points should be of shape (4, 2)"
    points = points.astype(np.float32)

    img_crop_width = int(max(
        np.linalg.norm(points[0] - points[1]),
        np.linalg.norm(points[2] - points[3])))
    img_crop_height = int(max(
        np.linalg.norm(points[0] - points[3]),
        np.linalg.norm(points[1] - points[2])))
    img_crop_width = max(img_crop_width, 1)
    img_crop_height = max(img_crop_height, 1)

    pts_std = np.float32([
        [0, 0],
        [img_crop_width, 0],
        [img_crop_width, img_crop_height],
        [0, img_crop_height],
    ])
    M = cv2.getPerspectiveTransform(points, pts_std)
    dst_img = cv2.warpPerspective(
        img, M, (img_crop_width, img_crop_height),
        borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)

    dst_h, dst_w = dst_img.shape[0:2]
    if dst_h * 1.0 / dst_w >= 1.5:
        dst_img = np.rot90(dst_img)
    return dst_img

# ---------------------------------------------------------------------------
# 4) RECOGNITION PREPROCESS - resize_norm_img 
# ---------------------------------------------------------------------------
def rec_preprocess(crop_bgr: np.ndarray, out: np.ndarray = None) -> np.ndarray:
    """Resizes and normalizes the cropped text image for recognition.
    The image is resized to a fixed height (48) while preserving the aspect ratio.
    If the resized width exceeds the maximum width (320), it is capped at 320.
    The image is then normalized to the range [-1, 1] and padded to a
    fixed size of (48, 320) with zeros.

    Args:
        crop_bgr (np.ndarray): Cropped image in BGR format.
        out: optional preallocated (1, imgH, imgW, 3) float32 buffer - if given,
            the result is written directly into it (no new array is allocated)
            instead of building/returning a fresh (1, H, W, 3) zeros array.
            2026-07-22 perf pass: lets recognize_batched() write straight into
            its shared batch tensor instead of building a list of 8 separate
            arrays and then paying for a full np.concatenate copy over all of
            them afterwards. If `out` is wider than this crop's resized_w
            (i.e. a narrower crop reused a slot a wider one previously wrote
            into), the leftover tail is explicitly zeroed so stale content
            from a prior call never leaks into the model's input.

    Returns:
        np.ndarray: Preprocessed image (== `out` when `out` was given).
    """
    imgH, imgW = REC_INPUT_SHAPE  # (48, 320) - RKNN sabit shape
    h, w = crop_bgr.shape[:2]
    ratio = w / float(h)

    if math.ceil(imgH * ratio) > imgW:
        resized_w = imgW
    else:
        resized_w = int(math.ceil(imgH * ratio))
    resized_w = max(resized_w, 1)

    resized_image = cv2.resize(crop_bgr, (resized_w, imgH))
    resized_image = resized_image.astype("float32") / 255  # HWC - BGR kanal sirasi korunur
    resized_image -= 0.5
    resized_image /= 0.5

    # NHWC (bkz. det_preprocess'in ayni notu).
    if out is None:
        out = np.zeros((1, imgH, imgW, 3), dtype=np.float32)
    out[0, :, 0:resized_w, :] = resized_image
    if resized_w < imgW:
        out[0, :, resized_w:, :] = 0  # onceki (daha genis) kirpmadan kalan icerik varsa temizle
    return out

# ---------------------------------------------------------------------------
# 5) CTC GREEDY DECODE
# ---------------------------------------------------------------------------
def ctc_greedy_decode(preds: np.ndarray, char_dict: list, blank_idx: int = 0):
    """Greedy decoding for CTC-based recognition models.
    
    Args:
        preds (np.ndarray): Model predictions of shape (N, T, C) or (T, C).
        char_dict (list): List of characters corresponding to class indices.
        blank_idx (int): Index of the CTC blank token.
        
    Returns:
        tuple: Decoded text and its confidence score."""
    if preds.ndim == 3:
        preds = preds[0]
    ids = preds.argmax(axis=1)
    scores = preds.max(axis=1)

    text_ids, text_scores = [], []
    last_id = -1
    for t, idx in enumerate(ids):
        if idx != blank_idx and idx != last_id:
            text_ids.append(idx)
            text_scores.append(scores[t])
        last_id = idx

    text = "".join(char_dict[i] for i in text_ids if i < len(char_dict))
    conf = float(np.mean(text_scores)) if text_scores else 0.0
    return text, conf