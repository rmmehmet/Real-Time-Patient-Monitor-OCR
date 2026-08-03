# -*- coding: utf-8 -*-
"""
geometry.py
===========
Pure bbox math shared by geometry_grouper.py/pairing.py/pattern_filter.py -
kept separate so none of them re-derive center/area/distance slightly
differently.
"""
from typing import Tuple

from roles import BBox


def box_center(bbox: BBox) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def box_top_left(bbox: BBox) -> Tuple[float, float]:
    x1, y1, _x2, _y2 = bbox
    return (x1, y1)


def box_area(bbox: BBox) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5


def label_candidate_distance(candidate_bbox: BBox, label_bbox: BBox) -> float:
    """Bir aday kutu (value / sys-dia ratio kutusu - buyuk/uzun olabilir) ile
    bir VITAL_LABEL kutusu (kucuk) arasindaki mesafe. Hem proximity
    clustering hem BP-composite anchoring hem de final pairing bunu kullanir.

    Bilincli olarak ASIMETRIK: ADAYIN SOL-UST kosesini LABEL'in MERKEZINE
    karsi olcer, merkez-merkez DEGIL - uzun bir value kutusunun kendi
    merkezi, bir alt satirdaki label'a dogru kayar ve o label'a daha yakin
    gorunur. Bu hata modu bu projede iki kez bagimsiz olarak bulunup ayni
    sekilde duzeltildi (geometry_grouper.cluster_by_label ve
    pattern_filter.build_bp_composites); bu helper ucuncu bir kopya-yapistir
    reimplementasyonu onlemek icin var.

    Olculmus ornekler:
      - fixture 1, HR "83" (y=102..208): merkez-merkez SpO2'ye daha yakin
        (113px vs HR 131px) -> YANLIS; sol-ust vs merkez ile HR 47px vs
        SpO2 118px -> DOGRU.
      - fixture 2, "24/10": merkez-merkez C.O 110.0px vs PAP 115.4px ->
        YANLIS; sol-ust vs merkez PAP 59.7px vs C.O 160.8px -> DOGRU.
      - fixture 3, "115/81": merkez-merkez MAP 83.6px vs ABP 90.4px ->
        YANLIS; sol-ust vs merkez ABP 41.7px vs MAP 70.0px -> DOGRU.

    Label tarafi kendi merkeziyle karsilastirilir (label'lar kucuk oldugu
    icin merkez ve sol-ust onlarda neredeyse ayni sey) - sadece aday tarafi
    sol-ust kullanir.
    """
    return distance(box_top_left(candidate_bbox), box_center(label_bbox))
