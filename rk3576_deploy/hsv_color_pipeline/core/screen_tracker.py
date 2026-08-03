# -*- coding: utf-8 -*-
"""
screen_tracker.py
==================
../pc_pipeline/screen_tracker.py ile BIREBIR ayni mantik - bu klasore ozel
(parent dizine bagimli olmadan tasinmis) kopyasi, rk3576_deploy'un "tek basina
calisabilmeli" kuralina uyar (bkz. roi_merge.py'nin kendi ust docstring'i).

OCR-based screen change detection: her karede tam detection calistirmak
yerine, beklenen vital'lerin hepsi temiz okundugunda bir "referans" (label
basina ROI konumlari) kilitler, sonrasinda sadece bilinen value ROI'lerini
okur ve label yerlesimini periyodik olarak (varsayilan 5 saniyede bir) OCR
label kimligi + konumuyla dogrular - piksel/kare farkiyla DEGIL (dalga
formu/animasyonlarla dolu monitor goruntusunde guvenilir degil). Bkz.
../docs/superpowers/specs/2026-07-27-screen-change-detection-design.md.

Kasitli olarak bagimliliksiz (sadece stdlib, rapidfuzz yok) ve roi_merge.py/
hsv_mask.py/infer_hsv_onnx_video.py'den import ETMEZ - sadece infer_hsv_onnx_
video.py'nin (recognize_value_rois/recognize_pending_labels_only + module-level
last_confident_boxes/last_confident_pairs, detect_and_crop()/recognize_and_
merge()'in yanina EKLENMIS, onlari degistirmeyen) verdigi duz veriyi
(dict/tuple/list) tuketir.
"""

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

BBox = List[List[float]]  # quad, ayni sekil (roi_merge.py'nin quad'lariyla)


def _levenshtein(a: str, b: str) -> int:
    """Classic O(len(a)*len(b)) edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def similarity_ratio(a: str, b: str) -> float:
    """1.0 = identical, 0.0 = completely different (case-insensitive)."""
    a, b = a.lower(), b.lower()
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return 1.0 - (_levenshtein(a, b) / longest)


def match_label_to_expected(
    text: str, expected_labels: Sequence[str], threshold: float
) -> Optional[str]:
    """Returns whichever expected_labels entry `text` is most similar to, if
    that similarity clears `threshold` - tolerant of OCR misreads like
    SpO2->SP02/SpO7, etCO2->etCO. Returns None if nothing clears threshold.
    """
    best_label = None
    best_ratio = 0.0
    for expected in expected_labels:
        ratio = similarity_ratio(text, expected)
        if ratio > best_ratio:
            best_ratio = ratio
            best_label = expected
    if best_ratio >= threshold:
        return best_label
    return None


@dataclass
class LabelEntry:
    """One tracked vital's stored geometry: where its label sat (used by
    verify_reference()'s position-tolerance check) and where its value sat
    (re-cropped every tracking frame by read_tracking_frame())."""
    label_box: BBox
    value_box: BBox


@dataclass
class NbpEntry:
    """NBP never forms a geometric label:value pair (its reading is
    regex-extracted from up to two unpaired boxes) - tracked separately
    from `ScreenReference.labels`."""
    sys_box: Optional[BBox] = None
    mean_box: Optional[BBox] = None


@dataclass
class ScreenReference:
    labels: Dict[str, LabelEntry] = field(default_factory=dict)
    nbp: NbpEntry = field(default_factory=NbpEntry)
    created_at: float = 0.0


class ScreenTrackerState:
    """main()'in uretici ve tuketici thread'leri arasinda paylasilir, `lock`
    ile korunur - ../pc_pipeline/app.py'nin active_channels_lock'iyla ayni
    desen."""

    def __init__(self):
        self.lock = threading.Lock()
        self.mode = "cold"  # "cold" | "tracking"
        self.reference: Optional[ScreenReference] = None
        self.last_check_time = 0.0

    def snapshot(self) -> Tuple[str, Optional[ScreenReference], float]:
        """Returns (mode, reference, seconds_since_last_check) under lock -
        what the producer thread needs to decide this frame's action."""
        with self.lock:
            return self.mode, self.reference, time.time() - self.last_check_time

    def set_tracking(self, reference: ScreenReference) -> None:
        with self.lock:
            self.mode = "tracking"
            self.reference = reference
            self.last_check_time = time.time()

    def reset_check_timer(self) -> None:
        with self.lock:
            self.last_check_time = time.time()

    def set_cold(self) -> None:
        with self.lock:
            self.mode = "cold"
            self.reference = None


_SYS_KEYWORD_RE = re.compile(r"sys", re.IGNORECASE)
_SYS_DIA_RE = re.compile(r"\d{2,3}\s*/\s*\d{2,3}")
_MEAN_RE = re.compile(r"\(\s*\d{1,3}\s*\)")
# roi_merge.py'nin kendi (private, export edilmemis) regex'lerinden import
# etmek yerine burada tekrar tanimlandi - bu dosyayi roi_merge.py'den tamamen
# bagimsiz ve referanssiz tutar, tasarimin acik kurali.

_VALUE_LEADING_NOISE_RE = re.compile(r"^[^A-Za-z0-9(]+")
# roi_merge.py'nin kendi _normalize_value_text()'iyle AYNI kural - recognition'in
# bazen bir degerin basina ekledigi rastgele noktalama isaretini temizler
# (orn. " 78"/"-78"), ama bastaki "(" korunur (NBP'nin ortalama okumasi, orn.
# "(104)"). Yukaridaki NBP regex'leriyle ayni sebeple burada tekrar tanimlandi.
# Bu olmadan, ayni okuma tam-detection yolundan mi (normalize eder) yoksa bu
# tracking hizli yolundan mi (etmezdi) geldigine gore farkli formatlanirdi.


def _normalize_value_text(text: str) -> str:
    return _VALUE_LEADING_NOISE_RE.sub("", text).strip()


def _box_center(box: BBox) -> Tuple[float, float]:
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _center_distance(a: BBox, b: BBox) -> float:
    ax, ay = _box_center(a)
    bx, by = _box_center(b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


# Takip edilen bir degerin gorunen genisligi kareden kareye buyuyebilir
# ("98" -> "102", "98.7" -> "100.2") ama hizli yol her zaman referans
# olusturulurken hangi glyph'ler varsa ONA gore kirpilmis AYNI quad'i tekrar
# kirpar - pedsiz bir quad daha genis bir okumayi sessizce kirpma riski tasir
# (ve periyodik dogrulama value'lari hic tekrar kontrol etmez, yani kirpilmis
# bir deger ilgisiz bir tam-katman degisikligi olmadan kendini duzeltemez).
# Sabit bir piksel payi goruntu/cozunurluk/font boyutuna gore olceklenmedigi
# icin, pay kutunun KENDI genisligiyle orantili: bir deger bir hane daha
# kazandiginda tipik olarak kendi genisliginin kabaca 1/(hane sayisi) kadar
# buyur (orn. "99"->"100" +%50), bu yuzden kutu genisliginin saglikli bir
# oranindaki pay bir ekstra karakteri rahatlikla yutar. Taban deger, kisa
# degerleri (orn. "16") kapsar - sadece genislige dayali pay onlar icin
# anlamsiz derecede kucuk kalirdi. Sadece yatay - hane buyudukce genislik
# artar, yukseklik degil.
_VALUE_BOX_PADDING_RATIO = 0.5
_VALUE_BOX_MIN_PADDING_PX = 15.0


def _pad_box_horizontally(box: BBox) -> BBox:
    """Her kosesini kendi merkezinden disariya dogru, kutunun kendi
    genisligiyle orantili bir payla (_VALUE_BOX_MIN_PADDING_PX'te
    tabanlanmis) x ekseninde iter, y'ye dokunmaz. Detector'in urettigi
    eksen-hizali-gibi quad'lar icin calisir, gercek kenar normali gerekmez."""
    cx, _cy = _box_center(box)
    xs = [x for x, _y in box]
    width = max(xs) - min(xs)
    padding_px = max(_VALUE_BOX_MIN_PADDING_PX, width * _VALUE_BOX_PADDING_RATIO)
    padded = []
    for x, y in box:
        if x >= cx:
            padded.append([x + padding_px, y])
        else:
            padded.append([x - padding_px, y])
    return padded


def try_build_reference(
    confident_boxes: Dict[int, Tuple[BBox, str, float]],
    confident_pairs: Sequence[Tuple[int, int]],
    expected_labels: Sequence[str],
    similarity_threshold: float,
) -> Optional[ScreenReference]:
    """Called after a full recognize() while state.mode == "cold". Builds a
    ScreenReference the first time every entry in expected_labels is
    accounted for in this single frame - non-NBP labels via a confident
    geometric pair, NBP via its sys/mean passthrough boxes. Returns None if
    incomplete this frame (deliberately not "close enough" - see design's
    reference-creation gate: an unstable startup must never lock in a bad
    reference).
    """
    labels: Dict[str, LabelEntry] = {}
    for label_idx, value_idx in confident_pairs:
        if label_idx not in confident_boxes or value_idx not in confident_boxes:
            continue
        label_box, label_text, _label_conf = confident_boxes[label_idx]
        value_box, _value_text, _value_conf = confident_boxes[value_idx]
        matched = match_label_to_expected(label_text, expected_labels, similarity_threshold)
        if matched is not None and matched != "NBP" and matched not in labels:
            padded_value_box = _pad_box_horizontally(value_box)
            labels[matched] = LabelEntry(label_box=label_box, value_box=padded_value_box)

    nbp = NbpEntry()
    if "NBP" in expected_labels:
        for _box_idx, (box, text, _conf) in confident_boxes.items():
            if nbp.sys_box is None and _SYS_KEYWORD_RE.search(text) and _SYS_DIA_RE.search(text):
                nbp.sys_box = _pad_box_horizontally(box)
            if nbp.mean_box is None and _MEAN_RE.search(text):
                nbp.mean_box = _pad_box_horizontally(box)
            if nbp.sys_box is not None and nbp.mean_box is not None:
                break

    required = set(expected_labels) - {"NBP"}
    if not required.issubset(labels.keys()):
        return None
    if "NBP" in expected_labels and nbp.sys_box is None:
        return None

    return ScreenReference(labels=labels, nbp=nbp, created_at=time.time())


def verify_reference(
    reference: ScreenReference,
    pending,
    label_texts: Dict[int, Tuple[str, float]],
    similarity_threshold: float,
    position_tolerance_px: float,
    quorum_ratio: float,
) -> bool:
    """Periodic re-check: True if the screen is judged unchanged (reference
    still valid), False if changed. Never looks at value text - only the
    label identity/position `label_texts` (from
    recognize_pending_labels_only()) carries. `pending` duck-types
    infer_hsv_onnx_video.py's PendingRecognition (needs .boxes and .pairs).
    """
    if not reference.labels:
        return False

    boxes = pending.boxes
    label_indices = {label_idx for label_idx, _value_idx in pending.pairs}
    matched_count = 0
    for canonical_label, entry in reference.labels.items():
        found = False
        for idx in label_indices:
            if idx not in label_texts:
                continue
            text, _confidence = label_texts[idx]
            if match_label_to_expected(text, [canonical_label], similarity_threshold) is None:
                continue
            box = boxes[idx]
            box = box.tolist() if hasattr(box, "tolist") else box
            if _center_distance(box, entry.label_box) <= position_tolerance_px:
                found = True
                break
        if found:
            matched_count += 1

    return (matched_count / len(reference.labels)) >= quorum_ratio


_NBP_SYS_KEY = "__nbp_sys__"
_NBP_MEAN_KEY = "__nbp_mean__"


def _build_nbp_reading(sys_text: Optional[str], mean_text: Optional[str]) -> Optional[str]:
    """Mirrors roi_merge.py's extract_nbp_reading(), adapted for two
    already-known, separately-read texts instead of scanning many candidate
    texts - same two regexes, same output shape."""
    sys_value = None
    if sys_text:
        match = _SYS_DIA_RE.search(sys_text)
        if match:
            sys_value = match.group()
    mean_value = None
    if mean_text:
        match = _MEAN_RE.search(mean_text)
        if match:
            mean_value = match.group()
    if sys_value is None:
        return None
    return f"{sys_value} {mean_value}" if mean_value else sys_value


def read_tracking_frame(
    backend, frame, reference: ScreenReference
) -> Tuple[Dict[str, str], List[Tuple[BBox, str, float, str]]]:
    """Steady-state fast path: recognizes only the reference's known value
    ROIs (+ NBP's sys/mean boxes, if tracked) directly from `frame` - no
    detection call at all. Returns (vitals, ocr_results); ocr_results is
    (bbox, text, confidence, channel)-shaped for drawing. `backend` duck-types
    a small adapter exposing recognize_value_rois(raw_image, quads) - see
    infer_hsv_onnx_video.py's _TrackingBackend.
    """
    quads: Dict[str, BBox] = {label: entry.value_box for label, entry in reference.labels.items()}
    if reference.nbp.sys_box is not None:
        quads[_NBP_SYS_KEY] = reference.nbp.sys_box
    if reference.nbp.mean_box is not None:
        quads[_NBP_MEAN_KEY] = reference.nbp.mean_box

    if not quads:
        return {}, []

    read = backend.recognize_value_rois(frame, quads)

    vitals: Dict[str, str] = {}
    ocr_results: List[Tuple[BBox, str, float, str]] = []
    for label, entry in reference.labels.items():
        if label in read:
            text, confidence = read[label]
            text = _normalize_value_text(text)
            vitals[label] = text
            ocr_results.append((entry.value_box, text, confidence, "tracking"))

    sys_text, sys_confidence = read.get(_NBP_SYS_KEY, (None, None))
    mean_text, mean_confidence = read.get(_NBP_MEAN_KEY, (None, None))
    nbp_reading = _build_nbp_reading(sys_text, mean_text)
    if nbp_reading is not None:
        vitals["NBP"] = _normalize_value_text(nbp_reading)
        if sys_text is not None:
            ocr_results.append((reference.nbp.sys_box, sys_text, sys_confidence, "tracking"))
        if mean_text is not None:
            ocr_results.append((reference.nbp.mean_box, mean_text, mean_confidence, "tracking"))

    return vitals, ocr_results
