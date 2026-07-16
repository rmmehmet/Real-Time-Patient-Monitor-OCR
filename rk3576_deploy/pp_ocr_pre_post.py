"""
PP-OCR (det + rec) pre/post-processing - PaddleOCR kaynak koduna BIREBIR sadik.

Referans alinan PaddleOCR dosyalari (mantik olarak):
  - ppocr/data/imaug/operators.py          -> DecodeImage (img_mode=BGR!), DetResizeForTest
  - ppocr/postprocess/db_postprocess.py    -> DBPostProcess (pyclipper unclip, box_score_fast)
  - ppocr/data/imaug/rec_img_aug.py        -> resize_norm_img (rec preprocessing)
  - tools/infer/utility.py                 -> get_rotate_crop_image
  - tools/infer/predict_det.py             -> order_points_clockwise, clip_det_res,
                                               filter_tag_det_res

KRITIK NOT - RENK KANALI:
PaddleOCR'nin DecodeImage transform'u varsayilan olarak img_mode='BGR' kullanir.
Yani hem det hem rec normalizasyonu (mean/std) DOGRUDAN BGR kanal sirasina
uygulanir, RGB'ye HICBIR ZAMAN cevrilmez. Bu dosyada bilerek cv2.cvtColor
cagirilMIYOR - bunu eklemek PaddleOCR'nin gercek davranisindan sapmaktir.

Bagimliliklar: pip install opencv-python numpy shapely pyclipper
"""
import math

import cv2
import numpy as np
import pyclipper
from shapely.geometry import Polygon

# ---------------------------------------------------------------------------
# 0) ORTAK SABITLER (export ve inference ile AYNI olmak zorunda)
# ---------------------------------------------------------------------------
DET_INPUT_SHAPE = (960, 960)  # (H, W) - RKNN icin sabit canvas boyutu
REC_INPUT_SHAPE = (48, 320)   # (H, W) - RKNN icin sabit boyut

DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # BGR kanallarina DOGRUDAN uygulanir
DET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# PaddleOCR CLI varsayilanlari (det_db_thresh / det_db_box_thresh / det_db_unclip_ratio)
DB_THRESH = 0.3
DB_BOX_THRESH = 0.6
DB_UNCLIP_RATIO = 1.5
DB_MAX_CANDIDATES = 1000
DB_MIN_SIZE = 3


# ---------------------------------------------------------------------------
# 1) DETECTION PREPROCESS - DetResizeForTest mantigi + RKNN icin letterbox
# ---------------------------------------------------------------------------
# Orijinal PaddleOCR'da (resize_image_type0) aspect ratio korunarak resize
# edilir ve modele DEGISKEN boyutta girdi verilir (fully-convolutional DB
# agi herhangi bir 32'nin kati boyutu kabul eder). RKNN NPU ise SABIT input
# shape istedigi icin, aspect ratio'yu koruyoruz + 960x960 sabit canvas'a
# sag/alt bosluk (letterbox padding) ile yerlestiriyoruz. Postprocess bu
# yuzden sadece "gercek icerigin oldugu" resize_h x resize_w bolgesini
# kullanacak (padding bolgesi hic ise dahil edilmiyor) - bu sayede matematik
# orijinal PaddleOCR mapping'i ile birebir ayni sonucu verir.
def det_preprocess(img_bgr: np.ndarray):
    h0, w0 = img_bgr.shape[:2]
    canvas_h, canvas_w = DET_INPUT_SHAPE

    scale = min(canvas_h / h0, canvas_w / w0)
    resize_h = max(int(round(h0 * scale)), 1)
    resize_w = max(int(round(w0 * scale)), 1)

    resized = cv2.resize(img_bgr, (resize_w, resize_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:resize_h, :resize_w, :] = resized

    img = canvas.astype(np.float32) / 255.0
    img = (img - DET_MEAN) / DET_STD  # BGR uzerinde dogrudan - RGB donusumu YOK
    img = img.transpose(2, 0, 1)      # HWC -> CHW
    img = np.expand_dims(img, 0)      # NCHW
    img = np.ascontiguousarray(img, dtype=np.float32)

    meta = {"src_h": h0, "src_w": w0, "resize_h": resize_h, "resize_w": resize_w}
    return img, meta


# ---------------------------------------------------------------------------
# 2) DETECTION POSTPROCESS - DBPostProcess (PaddleOCR ile birebir)
# ---------------------------------------------------------------------------
def _get_mini_boxes(contour):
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
    """box_score_fast: bbox icindeki ortalama olasiligi skor olarak kullan."""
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
    poly = Polygon(box)
    distance = poly.area * unclip_ratio / poly.length
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(box, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    expanded = np.array(offset.Execute(distance))
    return expanded


def _boxes_from_bitmap(pred_prob, bitmap, dest_w, dest_h):
    """PaddleOCR DBPostProcess.boxes_from_bitmap - box_type='quad', score_mode='fast'."""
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
    """tools/infer/predict_det.py:order_points_clockwise ile birebir."""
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
    """
    pred: model ciktisi - (1,1,960,960) / (1,960,960) / (960,960) olasilik haritasi
    meta: det_preprocess'in dondurdugu dict (src_h, src_w, resize_h, resize_w)

    Donus: her biri (4,2) float32 - orijinal goruntu koordinatlarinda, saat
    yonunde siralanmis kutu listesi.
    """
    if pred.ndim == 4:
        pred = pred[0, 0]
    elif pred.ndim == 3:
        pred = pred[0]

    resize_h, resize_w = meta["resize_h"], meta["resize_w"]
    src_h, src_w = meta["src_h"], meta["src_w"]

    # ONEMLI: letterbox padding bolgesini postprocess'e HIC sokmuyoruz -
    # sadece gercek icerigin oldugu (resize_h x resize_w) bolgeyi kullaniyoruz,
    # boylece width/height oranlamasi orijinal PaddleOCR mapping'i ile
    # (bitmap boyutu == resize sonrasi boyut varsayimi) birebir tutarli olur.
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
# 3) TEXT CROP - get_rotate_crop_image (tools/infer/utility.py ile birebir)
# ---------------------------------------------------------------------------
def get_rotate_crop_image(img: np.ndarray, points: np.ndarray) -> np.ndarray:
    """PaddleOCR'nin get_rotate_crop_image fonksiyonu - 4 nokta perspective
    transform ile egik/donuk kutulari duzlestirir. cv2.boundingRect KULLANMAZ."""
    assert points.shape == (4, 2), "points 4x2 olmali"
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
# 4) RECOGNITION PREPROCESS - resize_norm_img ile birebir
# ---------------------------------------------------------------------------
def rec_preprocess(crop_bgr: np.ndarray) -> np.ndarray:
    """PaddleOCR ppocr/data/imaug/rec_img_aug.py + tools/infer/predict_rec.py
    resize_norm_img fonksiyonuyla BIREBIR ayni (BGR->RGB donusumu YOK)."""
    imgH, imgW = REC_INPUT_SHAPE  # (48, 320) - RKNN sabit shape
    h, w = crop_bgr.shape[:2]
    ratio = w / float(h)

    if math.ceil(imgH * ratio) > imgW:
        resized_w = imgW
    else:
        resized_w = int(math.ceil(imgH * ratio))
    resized_w = max(resized_w, 1)

    resized_image = cv2.resize(crop_bgr, (resized_w, imgH))
    resized_image = resized_image.astype("float32")
    resized_image = resized_image.transpose((2, 0, 1)) / 255  # CHW - BGR kanal sirasi korunur
    resized_image -= 0.5
    resized_image /= 0.5

    padding_im = np.zeros((3, imgH, imgW), dtype=np.float32)
    padding_im[:, :, 0:resized_w] = resized_image
    padding_im = np.expand_dims(padding_im, 0)  # NCHW
    return np.ascontiguousarray(padding_im, dtype=np.float32)


# ---------------------------------------------------------------------------
# 5) CTC GREEDY DECODE
# ---------------------------------------------------------------------------
def ctc_greedy_decode(preds: np.ndarray, char_dict: list, blank_idx: int = 0):
    """preds: (1, T, num_classes) -> metin + ortalama guven skoru."""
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