# -*- coding: utf-8 -*-
"""
roi_merge.py
============
../roi_merge.py (ana proje) ile BIREBIR ayni mantik - bu klasore ozel (parent
dizine bagimli olmadan, sadece bu klasordeki hsv_mask.py'yi kullanarak)
tasinmis hali. Detection'in bulduğu kutulari (det_postprocess'in urettigi
(4,2) quad listesi) renk+alan+en-yakin-komsu mantigiyla label+value ciftlerine
indirger, boylece recognition'a (rec_preprocess/run_rec/ctc_greedy_decode)
sadece anlamli ciftler gonderilir - bir monitorde tespit edilen ~50-60
kutudan sadece gercekten bir parametrenin etiket+degeri olan ~5-15 tanesi.

Bu dosya HSV maskelerine, detection/recognition modellerine veya
pp_ocr_pre_post.py'deki pre/post-processing fonksiyonlarina DOKUNMAZ - sadece
detection BITTIKTEN SONRA, recognition BASLAMADAN ONCE hangi kutularin
taninmaya deger oldugunu belirler.

Pipeline:
    det_postprocess() kutulari -> group_rois_by_color()        (renk-izole gruplar)
                               -> classify_value_label_rois()  (en buyuk alan sicramasi -> value/label)
                               -> match_labels_with_values()   (en yakin komsu eslestirme)
                               -> prepare_ocr_rois()           (yukaridaki 3'unu her renk grubu icin birlestirir)
"""

import math
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from hsv_mask import build_all_masks, classify_channel_with_fill_ratio

_ALL_CHANNELS_ACTIVE = {"green": True, "yellow": True, "white": True, "red": True}

# Sezgisel varsayilanlar (../color_masks.py'deki HSV sabitleri gibi olculmus
# degerler DEGIL) - gercek goruntude eslesmeler yanlis gorunuyorsa yeniden
# ayarlanmasi beklenir.
DEFAULT_VALUE_AREA_RATIO = 3.0        # value/label ayrimini kabul etmek icin gereken min. alan sicramasi orani
DEFAULT_MAX_MATCH_DISTANCE = None     # label<->value merkez mesafesi icin opsiyonel ust sinir (piksel); None = sinirsiz
DEFAULT_MIN_FILL_RATIO = 0.08         # dalga formu (ince cizgi) sahte kutularini elemek icin min. doluluk orani
DEFAULT_CLUSTER_DISTANCE = 220.0      # kural 0 (bolunmeden ONCE): ayni renkteki iki kutu, merkezleri bu mesafenin
                                       # (piksel, capture cozunurlugu) altindaysa ayni alan kumesine dahil edilir -
                                       # bkz. classify_value_label_rois'in guncellenmis docstring'i: TEK bir renk
                                       # ayni anda birbiriyle alakasiz birden fazla alani (Tperi etiketi + etCO2
                                       # etiket/deger + awRR etiket/deger + CO2 dalga formu eksen sayilari, hepsi
                                       # beyaz) kapsayabiliyor - kumeleme yapilmadan tek bir global alan-sicramasi
                                       # bu alanlardan bazilarini yanlislikla birbirine karistirip sessizce dusurebiliyor.


class RoiBox(NamedTuple):
    """Bir detector kutusunun, bu modulun ihtiyac duydugu ozelliklere
    indirgenmis hali. `index`, orijinal kutu listesindeki konumunu tutar."""
    index: int
    x: int
    y: int
    width: int
    height: int
    area: int
    center_x: int
    center_y: int


def _to_roi_box(index: int, quad: np.ndarray) -> RoiBox:
    xs = quad[:, 0]
    ys = quad[:, 1]
    x1, y1 = int(xs.min()), int(ys.min())
    x2, y2 = int(xs.max()), int(ys.max())
    width, height = x2 - x1, y2 - y1
    return RoiBox(index, x1, y1, width, height, width * height, (x1 + x2) // 2, (y1 + y2) // 2)


def group_rois_by_color(
    boxes: Sequence[np.ndarray], image: np.ndarray, min_fill_ratio: float = DEFAULT_MIN_FILL_RATIO
) -> Dict[str, List[RoiBox]]:
    """Her detector kutusu icin x/y/width/height/area/center_x/center_y
    hesaplar ve HSV renk kanalina gore gruplar. Bir kutunun rengi
    belirlenemiyorsa ("unknown") ya da kazanan rengin doluluk orani
    `min_fill_ratio`'nun altindaysa (ince bir dalga formu cizgisi genis ama
    neredeyse bos bir kutu olusturur - gercek metin kutunun buyuk kismini
    doldurur) o kutu tamamen elenir.
    """
    rois = [_to_roi_box(i, box) for i, box in enumerate(boxes)]
    if not rois:
        return {}

    masks = build_all_masks(image, _ALL_CHANNELS_ACTIVE)
    groups: Dict[str, List[RoiBox]] = {}
    for roi in rois:
        color, fill_ratio = classify_channel_with_fill_ratio(masks, roi.x, roi.y, roi.x + roi.width, roi.y + roi.height)
        if color == "unknown" or fill_ratio < min_fill_ratio:
            continue
        groups.setdefault(color, []).append(roi)
    return groups


def _cluster_by_proximity(rois: Sequence[RoiBox], max_distance: float) -> List[List[RoiBox]]:
    """Kural 0 (alan-bazli bolunmeden ONCE calisir): bir renk grubunu, merkez-
    merkez mesafesi `max_distance` icinde olan kutulari birbirine baglayarak
    (gecisli - A, B'ye yakinsa ve B, C'ye yakinsa, A ile C uzak olsa bile
    ucu de ayni kumeye girer) konumsal olarak ayri kumelere boler.

    Neden once bu gerekli: tek bir renk ayni anda birden fazla alakasiz alani
    kapsayabilir (orn. beyaz: `Tperi` etiketi, `etCO2` etiket+deger, `awRR`
    etiket+deger, `imCO2`, CO2 dalga formunun eksen sayilari, footer buton
    yazilari - hepsi ayni anda). Gercek goruntude dogrulandi:
    classify_value_label_rois()'in TEK bir grup-genelinde alan sicramasi
    secmesi, renkte birden fazla bagimsiz alan oldugunda sicramayi hemen
    hemen her yere koyabiliyor (orn. tek bir kucuk kutuyu "tek label" olarak
    izole edip diger TUM alanlarin etiket VE degerini "value" kefesine
    yigarak, yanlis tarafta kalan her alani sessizce dusuruyor). Once
    konumsal kumeleme yapmak, classify_value_label_rois()'in siniri sadece
    TEK bir alanin kendi yerel kutu kumesinde bulmasini saglar - orada
    label/value alan farki gercekten temiz.
    """
    if not rois:
        return []

    n = len(rois)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        for j in range(i + 1, n):
            distance = math.hypot(rois[i].center_x - rois[j].center_x, rois[i].center_y - rois[j].center_y)
            if distance <= max_distance:
                union(i, j)

    clusters: Dict[int, List[RoiBox]] = {}
    for i, roi in enumerate(rois):
        clusters.setdefault(find(i), []).append(roi)
    return list(clusters.values())


def classify_value_label_rois(
    rois: Sequence[RoiBox], value_area_ratio: float = DEFAULT_VALUE_AREA_RATIO
) -> Tuple[List[RoiBox], List[RoiBox]]:
    """Bir renk grubunun kutularini alanlarina gore siralayip aralarindaki en
    buyuk ORANSAL sicramayi bulur - gercek label/value siniri genelde 4-6x'lik
    bir sicrama gosterir, iki ayni-rol kutusu (iki label ya da iki value) bu
    kadar farkli olmaz. Sicramanin altindakiler label, ustundekiler value.

    `value_area_ratio`, bir sicramayi kabul etmek icin gereken MINIMUM oran -
    grubun en buyuk sicramasi bu bari gecmiyorsa, hicbir kutu "value" olarak
    kabul edilmez, hepsi label olarak dondurulur.

    En az 2 kutu gerekir - tek kutu varsa kiyaslanacak bir sey yok.
    """
    if len(rois) < 2:
        return [], list(rois)

    ordered = sorted(rois, key=lambda r: r.area)
    best_gap_ratio = 1.0
    best_split = len(ordered)
    for i in range(1, len(ordered)):
        prev_area = ordered[i - 1].area
        if prev_area <= 0:
            continue
        gap_ratio = ordered[i].area / prev_area
        if gap_ratio > best_gap_ratio:
            best_gap_ratio = gap_ratio
            best_split = i

    if best_gap_ratio < value_area_ratio:
        return [], list(ordered)

    labels = ordered[:best_split]
    values = ordered[best_split:]
    return values, labels


def match_labels_with_values(
    labels: Sequence[RoiBox],
    values: Sequence[RoiBox],
    max_distance: Optional[float] = DEFAULT_MAX_MATCH_DISTANCE,
) -> List[Tuple[RoiBox, RoiBox]]:
    """Her label'i, merkez-merkez Oklid mesafesine gore en yakin value ile
    esleştirir - greedy ve bire-bir (bir value iki kez kullanilmaz)."""
    if not labels or not values:
        return []

    candidates = []
    for li, label in enumerate(labels):
        for vi, value in enumerate(values):
            distance = math.hypot(label.center_x - value.center_x, label.center_y - value.center_y)
            if max_distance is None or distance <= max_distance:
                candidates.append((distance, li, vi))
    candidates.sort(key=lambda c: c[0])

    matched_labels: set = set()
    matched_values: set = set()
    pairs: List[Tuple[RoiBox, RoiBox]] = []
    for _distance, li, vi in candidates:
        if li in matched_labels or vi in matched_values:
            continue
        matched_labels.add(li)
        matched_values.add(vi)
        pairs.append((labels[li], values[vi]))
    return pairs


def prepare_ocr_rois(
    boxes: Sequence[np.ndarray],
    image: np.ndarray,
    value_area_ratio: float = DEFAULT_VALUE_AREA_RATIO,
    max_match_distance: Optional[float] = DEFAULT_MAX_MATCH_DISTANCE,
    min_fill_ratio: float = DEFAULT_MIN_FILL_RATIO,
    cluster_distance: float = DEFAULT_CLUSTER_DISTANCE,
) -> Tuple[List[Tuple[int, int]], List[int]]:
    """Giris noktasi: group_rois_by_color -> _cluster_by_proximity ->
    classify_value_label_rois -> match_labels_with_values, her renk grubu,
    her konumsal kume icin.

    Returns:
        (pairs, passthrough):
          - pairs: (label_index, value_index) ciftlerinin duz listesi.
          - passthrough: classify_value_label_rois'in HIC value bulamadigi
            renk gruplarindaki kutu indeksleri - yani detector'in zaten
            label+value'yu TEK kutuda birlestirdigi durumlar (orn. NIBP'nin
            "Sys.122/80" gibi tek kutuda tespit edilmesi) - boyle bir grupta
            eslestirilecek ikinci bir kutu yok, bu yuzden hicbir sey
            elenmeden tek tek recognition'a gonderilir (sadece label:value
            sozlugune giremezler, cunku bir cift degiller).
    """
    pairs: List[Tuple[int, int]] = []
    passthrough: List[int] = []
    for color_rois in group_rois_by_color(boxes, image, min_fill_ratio).values():
        for cluster_rois in _cluster_by_proximity(color_rois, cluster_distance):
            values, labels = classify_value_label_rois(cluster_rois, value_area_ratio)
            if not values:
                passthrough.extend(r.index for r in cluster_rois)
                continue
            for label, value in match_labels_with_values(labels, values, max_match_distance):
                pairs.append((label.index, value.index))
    return pairs, passthrough


def build_label_value_output(pairs: Sequence[Tuple[int, int]], texts: Mapping[int, str]) -> Dict[str, str]:
    """Eslesen (label_index, value_index) ciftlerinden ve her kutu indeksinin
    tanidigi metinden final {label_text: value_text} sozlugunu olusturur -
    koordinat/alan/renk/guven skoru gibi ara bilgi icermez.
    """
    return {texts[label_idx]: texts[value_idx] for label_idx, value_idx in pairs}
