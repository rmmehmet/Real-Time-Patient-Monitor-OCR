# -*- coding: utf-8 -*-
"""
ocr_backend/rknn_backend.py
=============================
RK3576 NPU'su icin RKNN tabanli OCRBackend iskeleti.

ONEMLI - BU DOSYA BIR BASLANGIC NOKTASIDIR:
PaddleOCR'in Python tarafindaki detection (DB) ve recognition (CTC)
son-isleme (postprocess) mantigi burada SADELESTIRILMIS haliyle
yeniden yazildi. RK3576'da PaddleOCR paketinin kendisi calismaz;
sadece .rknn'e cevrilmis det/rec modelleri + bu son-isleme kodu calisir.

Gerekli hazirlik adimlari (bu dosyanin DISINDA, ayri bir export ortaminda
yapilir - genelde x86 PC, RK3576'nin kendisinde degil):
    1. PaddleOCR det ve rec modellerini once ONNX'e cevir
       (paddle2onnx araci ile).
    2. rknn-toolkit2 ile ONNX -> .rknn cevir; export sirasinda
       `target_platform="rk3576"` ve (varsa) INT8 quantization icin
       temsili bir kalibrasyon veri seti kullan.
    3. Cikan .rknn dosyalarinin yolunu config.py'deki
       rknn_det_model_path / rknn_rec_model_path alanlarina yaz.
    4. Recognition modelinin karakter sozlugunu (char dict, PaddleOCR
       repo'sundaki ppocr/utils/*_dict.txt dosyalarindan biri) indirip
       rknn_rec_char_dict_path alanina yaz.

RK3576 uzerinde calisirken rknn-toolkit2 DEGIL, daha hafif olan
`rknn-toolkit-lite2` (rknnlite paketi) kullanilir; asagidaki kod
RKNNLite API'sine gore yazilmistir.

DIKKAT: Asagidaki DB (detection) kutu cikarma ve CTC (recognition) decode
adimlari basitlestirilmis referans implementasyonlardir. Kendi export
ettigin modelin input/output shape'ine ve normalizasyon degerlerine
(mean/std) gore INPUT_SIZE, MEAN, STD ve postprocess parametrelerini
mutlaka kendi modeline gore dogrulayip ayarlaman gerekir.
"""

from typing import List, Tuple

import cv2
import numpy as np

from .base import OCRBackend, OCRResult

# --- Bu degerler PP-OCR'in varsayilan on-isleme ayarlaridir; kendi
#     export ettigin modelle DOGRULA. ---
DET_INPUT_SIZE = 640          # detection modeli genelde kare/32'nin katina resize edilir
DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DET_DB_THRESH = 0.3            # olasilik haritasi esik degeri
DET_DB_BOX_THRESH = 0.5        # kutu skor esigi
DET_MIN_BOX_SIZE = 3

REC_INPUT_HEIGHT = 48
REC_MAX_WIDTH = 320
REC_MEAN = 0.5
REC_STD = 0.5


def _load_char_dict(path: str) -> List[str]:
    """PaddleOCR formatindaki char dict dosyasini okur.
    Ilk satir index 0'a karsilik gelmez; PaddleOCR'de index 0 CTC
    'blank' tokenidir, bu yuzden basa bos bir karakter eklenir.
    """
    with open(path, "r", encoding="utf-8") as f:
        chars = [line.rstrip("\n") for line in f]
    return ["<blank>"] + chars + [" "]


class RKNNOCRBackend(OCRBackend):
    def __init__(
        self,
        det_model_path: str,
        rec_model_path: str,
        char_dict_path: str,
        core_mask: str = "AUTO",
    ):
        if not det_model_path or not rec_model_path or not char_dict_path:
            raise ValueError(
                "RKNN backend icin det_model_path, rec_model_path ve "
                "char_dict_path doldurulmali (config.py)."
            )

        from rknnlite.api import RKNNLite  # RK3576 uzerinde kurulu olan paket

        self._RKNNLite = RKNNLite
        self._core_mask_value = self._resolve_core_mask(core_mask)

        self.det_engine = self._load_rknn(det_model_path)
        self.rec_engine = self._load_rknn(rec_model_path)
        self.char_dict = _load_char_dict(char_dict_path)

    def _resolve_core_mask(self, core_mask: str):
        RKNNLite = __import__("rknnlite.api", fromlist=["RKNNLite"]).RKNNLite
        mapping = {
            "AUTO": RKNNLite.NPU_CORE_AUTO,
            "0": RKNNLite.NPU_CORE_0,
            "1": RKNNLite.NPU_CORE_1,
            "2": RKNNLite.NPU_CORE_2,
        }
        return mapping.get(core_mask.upper(), RKNNLite.NPU_CORE_AUTO)

    def _load_rknn(self, model_path: str):
        engine = self._RKNNLite()
        ret = engine.load_rknn(model_path)
        if ret != 0:
            raise RuntimeError(f"RKNN model yuklenemedi: {model_path}")
        ret = engine.init_runtime(core_mask=self._core_mask_value)
        if ret != 0:
            raise RuntimeError(f"RKNN runtime baslatilamadi: {model_path}")
        return engine

    # ------------------------------------------------------------------
    # Detection (DB) - basitlestirilmis
    # ------------------------------------------------------------------
    def _preprocess_det(self, image: np.ndarray) -> Tuple[np.ndarray, float, float]:
        h, w = image.shape[:2]
        scale = DET_INPUT_SIZE / max(h, w)
        new_h, new_w = int(round(h * scale / 32) * 32), int(round(w * scale / 32) * 32)
        new_h, new_w = max(new_h, 32), max(new_w, 32)
        resized = cv2.resize(image, (new_w, new_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - DET_MEAN) / DET_STD
        input_tensor = np.expand_dims(normalized, axis=0)  # NHWC; modelin export shape'ine gore degistir
        return input_tensor, w / new_w, h / new_h

    def _postprocess_det(self, prob_map: np.ndarray, scale_x: float, scale_y: float) -> List[np.ndarray]:
        prob_map = np.squeeze(prob_map)
        binary = (prob_map > DET_DB_THRESH).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        for contour in contours:
            rect = cv2.minAreaRect(contour)
            (cx, cy), (bw, bh), angle = rect
            if min(bw, bh) < DET_MIN_BOX_SIZE:
                continue
            box = cv2.boxPoints(rect)
            box[:, 0] *= scale_x
            box[:, 1] *= scale_y
            boxes.append(box.astype(np.float32))
        return boxes

    # ------------------------------------------------------------------
    # Recognition (CTC) - basitlestirilmis
    # ------------------------------------------------------------------
    def _crop_box(self, image: np.ndarray, box: np.ndarray) -> np.ndarray:
        """Egik/dortgen kutuyu perspektif donusumle duz bir dikdortgene cevirir."""
        width = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
        height = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
        width, height = max(width, 1), max(height, 1)
        dst = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(box.astype(np.float32), dst)
        return cv2.warpPerspective(image, matrix, (width, height))

    def _preprocess_rec(self, crop: np.ndarray) -> np.ndarray:
        h, w = crop.shape[:2]
        new_w = min(REC_MAX_WIDTH, max(1, int(w * REC_INPUT_HEIGHT / h)))
        resized = cv2.resize(crop, (new_w, REC_INPUT_HEIGHT))
        canvas = np.zeros((REC_INPUT_HEIGHT, REC_MAX_WIDTH, 3), dtype=np.uint8)
        canvas[:, :new_w, :] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - REC_MEAN) / REC_STD
        return np.expand_dims(normalized, axis=0)  # NHWC; modelin export shape'ine gore degistir

    def _ctc_decode(self, logits: np.ndarray) -> Tuple[str, float]:
        """Greedy CTC decode: ardisik tekrarlari ve blank (index 0) tokenini birlestirir."""
        logits = np.squeeze(logits)
        pred_indices = np.argmax(logits, axis=-1)
        pred_probs = np.max(_softmax(logits), axis=-1)

        chars, confidences = [], []
        prev_idx = -1
        for idx, prob in zip(pred_indices, pred_probs):
            if idx != 0 and idx != prev_idx:
                if idx < len(self.char_dict):
                    chars.append(self.char_dict[idx])
                    confidences.append(prob)
            prev_idx = idx

        text = "".join(chars)
        confidence = float(np.mean(confidences)) if confidences else 0.0
        return text, confidence

    # ------------------------------------------------------------------
    def infer(self, image: np.ndarray) -> List[OCRResult]:
        det_input, scale_x, scale_y = self._preprocess_det(image)
        det_outputs = self.det_engine.inference(inputs=[det_input])
        boxes = self._postprocess_det(det_outputs[0], scale_x, scale_y)

        results: List[OCRResult] = []
        for box in boxes:
            crop = self._crop_box(image, box)
            if crop.size == 0:
                continue
            rec_input = self._preprocess_rec(crop)
            rec_outputs = self.rec_engine.inference(inputs=[rec_input])
            text, confidence = self._ctc_decode(rec_outputs[0])
            if text.strip():
                results.append((box.tolist(), text, confidence))
        return results

    def warmup(self) -> None:
        dummy = np.zeros((64, 256, 3), dtype=np.uint8)
        try:
            self.infer(dummy)
        except Exception:
            pass

    def close(self) -> None:
        self.det_engine.release()
        self.rec_engine.release()


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)