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

NOT (2026-07-21 senkronizasyonu): bu dosya bir sure ana projenin roi_merge.py'
sinden GERI kalmisti - ana projede PC/PaddleOCR uzerinde gercek footage'a
karsi bulunup duzeltilen bircok kok-sebep hatasi burada eksikti (asagida her
biri kendi yorumunda anlatiliyor: EXCLUDED_REGIONS, _tight_bbox_for_color,
_normalize_label_text/_normalize_value_text, clean_nbp_text/
extract_nbp_reading, ve eslesmeyen kutulari artik dusurmeyen passthrough
mantigi). Bu dosya ana projedeki guncel haliyle BIREBIR ayni mantiga
getirildi - sadece import satiri (hsv_mask.py) ve yorumlarin dili farkli.
Kartta/simulatorde henuz calistirilip dogrulanmadi (bu makinede rknnlite/
rknn-toolkit2 kurulu degil) - board/WSL tarafinda benchmark_board.py ile
tekrar test edilmesi gerekiyor.

Pipeline:
    det_postprocess() kutulari -> group_rois_by_color()        (renk-izole gruplar)
                               -> classify_value_label_rois()  (en buyuk alan sicramasi -> value/label)
                               -> match_labels_with_values()   (en yakin komsu eslestirme)
                               -> prepare_ocr_rois()           (yukaridaki 3'unu her renk grubu icin birlestirir)
"""

import math
import re
from typing import Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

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
ABOVE_LABEL_PENALTY = 220.0           # match_labels_with_values (kural 3): value kutusu kendi label'inin USTUNDEYSE
                                       # (value.center_y < label.center_y) mesafeye eklenen sabit ceza - bkz. o
                                       # fonksiyonun guncellenmis docstring'i (dikey olarak ust uste dizilmis iki
                                       # komsu alanin, orn. etCO2/awRR, deger kutusu ikisine de esit mesafedeyken
                                       # capraz eslesmeyi onluyor). DEFAULT_CLUSTER_DISTANCE ile ayni buyuklukte -
                                       # gercek footage'daki tipik kume-ici mesafelerin (max ~220px) tamamindan
                                       # daha buyuk bir ceza, boylece "yanlis yon" bir aday sadece BASKA HICBIR
                                       # aday yokken kazanabilir.

# Monitor-yerlesimine ozel sabit disleme bolgeleri (x1, y1, x2, y2, capture
# cozunurlugunde) - color_masks.py'deki HSV sabitleri gibi, kural 0-3
# akisinin bir parcasi degil, sadece calismadan ONCE dusurulmesi bilinen
# kutular. Ana projedeki roi_merge.py ile BIREBIR AYNI liste (bkz. o
# dosyanin gercek footage uzerinde bulunmus kok-sebep notlari):
EXCLUDED_REGIONS: List[Tuple[int, int, int, int]] = [
    (845, 430, 930, 480),    # imCO2 etiketi - gercek okumasi color_masks'in kapsamadigi soluk gri
                             # renkte, bu yuzden hicbir zaman ayni renkte bir value ile eslesemiyor -
                             # sadece kendi statik metnini ("imCO2") passthrough olarak veriyor, bu da
                             # sahte-donmus bir okuma gibi gorunuyor ve awRR'in kendi value'suyla
                             # yanlislikla eslesme riski tasiyor.
    (0, 645, 1280, 720),     # alt buton cubugu (Silence/Pause/Start/Graph/Main/...) - statik UI,
                             # vital degil; gercek footage'da filtrelenmezse kare basina ~30 kutunun
                             # ~20'sini olusturuyor.
    (0, 185, 80, 240),       # "Pleth" dalga formu kanal etiketi
    (55, 85, 120, 125),      # "1mV" dalga formu olcek etiketi
    (280, 25, 410, 70),      # "** Tperi" alarm-limit baslik metni (araliklarla gorunuyor)
    (580, 25, 650, 70),      # "High" alarm-limit baslik metni (araliklarla gorunuyor)
    (260, 455, 500, 575),    # NBP gecmis satirlari (mevcut okumanin altinda yigilan eski oto-tansiyon
                             # okumalari) - mevcut okumanin kendi "NBP Auto 1 min <saat>" basligi
                             # (genis kaynasmis olsa bile - bkz. clean_nbp_text), "Sys.<x>/<y>" ve
                             # "(<ortalama>)" kutulari hep x=260'in solunda kaliyor (gozlenen x-max
                             # ~245); gecmis satirlari x~257-271'de basliyor. Sadece mevcut okuma bir
                             # vital; gecmis bir trend listesi.
    (1070, 503, 1170, 532),  # Tperi'nin kendi ust alarm-limit sayisi (orn. "101.0") - normalde
                             # color_masks'in GREEN_LOW/HIGH V tabanini gecemeyecek kadar soluk/
                             # doygunluksuz bir yesil, yani pipeline'a gorunmez. Tperi'nin gercek
                             # okumasi o limite ulasinca, monitor bu sayiyi alarm uyarisi olarak tam
                             # parlaklikta yesile boyuyor (gercek footage'da olculdu: limitin altinda
                             # BGR (33,96,38), limitte/ustunde (13,246,0)) - o an gercek metinden ayirt
                             # edilemez hale geliyor, ve classify_value_label_rois zaten buyuk mevcut-
                             # okuma kutusunu alana gore "value" olarak dogru tutmaya devam ettigi icin
                             # (bu kutu parlasa bile label-boyutunda kaliyor), tek hata modu
                             # match_labels_with_values'un bazen "Tperi" yerine bu artik gorunur sayiyi
                             # daha yakin label olarak secmesi (gercek footage'da: last_vitals'a
                             # "Tperi" yerine bozuk "L01."/"01." anahtari giriyor, "Tperi" ise
                             # eslesmemis passthrough'a duşuyor). Bu tek sabit konumu dislemek, soluk ya
                             # da parlak fark etmeksizin hicbir zaman label adayi olmasini engelliyor -
                             # Tperi'nin kendi etiket konumu (merkez y~483) ve value'sunun konumu
                             # (merkez y>=542) her iki durumda da bu araligin disinda kaliyor.
]


def _is_excluded(roi: "RoiBox", regions: Sequence[Tuple[int, int, int, int]]) -> bool:
    """roi'nin merkezi `regions`'dan (bkz. EXCLUDED_REGIONS) herhangi birinin icindeyse True."""
    return any(x1 <= roi.center_x <= x2 and y1 <= roi.center_y <= y2 for x1, y1, x2, y2 in regions)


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


def _tight_bbox_for_color(mask: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> Optional[Tuple[int, int, int, int]]:
    """Bir kutunun sinirlarini, detector'in kendi kutu genisligine guvenmek
    yerine, kazanan rengin SADECE kendi on-plan piksellerinden yeniden
    hesaplar.

    Detector'in kendi kutu regresyonu bazen fazla comert davranip, buyuk
    font boyutunda birbirine yakin duran iki komsu alani TEK kutuda
    birlestiriyor - gercek footage'da dogrulandi: awRR'in beyaz "16"
    degeri kutusu bazen hemen yanindaki Pulse'un sari degerini de yutuyor
    (tek kutu ikisini de kapsiyor, tek bir bozuk "104 16" string'i olarak
    taniniyor). group_rois_by_color zaten bir kutunun hangi TEK renge
    dahil edildigini bildigi icin, geometrisini sadece o rengin kendi
    piksellerine sikilastirmak, recognition hic gormeden diger alanin
    icerigini dusuruyor - gercek footage'da dogrulandi: ayni kutu, sadece
    beyaz piksellerine kirpilinca temiz bir sekilde "16" olarak taniniyor
    ("104 16" yerine). Zaten kendi rengi icin sikiysa (tight) hicbir sey
    degismiyor (ayni genisligi uretiyor), bu yuzden sadece supheli kutulara
    degil, kosulsuz olarak uygulamak guvenli.
    """
    h, w = mask.shape[:2]
    x1c, y1c = max(0, min(int(x1), w - 1)), max(0, min(int(y1), h - 1))
    x2c, y2c = max(0, min(int(x2), w - 1)), max(0, min(int(y2), h - 1))
    if x2c < x1c or y2c < y1c:
        return None

    region = mask[y1c:y2c + 1, x1c:x2c + 1]
    ys, xs = np.nonzero(region)
    if len(xs) == 0:
        return None
    return (x1c + int(xs.min()), y1c + int(ys.min()), x1c + int(xs.max()), y1c + int(ys.max()))


def group_rois_by_color(
    boxes: Sequence[np.ndarray],
    image: np.ndarray,
    min_fill_ratio: float = DEFAULT_MIN_FILL_RATIO,
    masks: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, List[RoiBox]]:
    """Her detector kutusu icin x/y/width/height/area/center_x/center_y
    hesaplar ve HSV renk kanalina gore gruplar. Bir kutunun rengi
    belirlenemiyorsa ("unknown") ya da kazanan rengin doluluk orani
    `min_fill_ratio`'nun altindaysa (ince bir dalga formu cizgisi genis ama
    neredeyse bos bir kutu olusturur - gercek metin kutunun buyuk kismini
    doldurur) o kutu tamamen elenir.

    Merkezi EXCLUDED_REGIONS icinde kalan bir kutu da renk siniflandirmasi
    calismadan ONCE ayni sekilde dusurulur - bkz. o sabitin yorumu.

    Hayatta kalan her kutunun geometrisi de kazandigi rengin kendi
    piksellerine sikilastirilir (bkz. _tight_bbox_for_color) - ve
    `boxes[roi.index]` bu sikilastirilmis quad ile yerinde guncellenir,
    boylece caller'in daha sonraki recognition kirpmasi (ayni `boxes`
    dizisini index ile tekrar okuyan) da bu duzeltmeyi alir, sadece bu
    fonksiyonun kendi gruplamasi degil.

    Args:
        masks: bu `image` icin onceden hesaplanmis {kanal: mask} - caller
            zaten bu frame icin baska bir amacla hesaplamissa (orn.
            infer_hsv_onnx_video.py cizim/annotate icin), cv2.cvtColor + 4x
            cv2.inRange'i ikinci kez odemek yerine ayni sozluk buraya
            gecirilebilir. Verilmezse (onceki davranis, degismedi) icerde
            yeniden hesaplanir.
    """
    rois = [_to_roi_box(i, box) for i, box in enumerate(boxes)]
    if not rois:
        return {}

    if masks is None:
        masks = build_all_masks(image, _ALL_CHANNELS_ACTIVE)
    groups: Dict[str, List[RoiBox]] = {}
    for roi in rois:
        if _is_excluded(roi, EXCLUDED_REGIONS):
            continue
        color, fill_ratio = classify_channel_with_fill_ratio(masks, roi.x, roi.y, roi.x + roi.width, roi.y + roi.height)
        if color == "unknown" or fill_ratio < min_fill_ratio:
            continue

        tight = _tight_bbox_for_color(masks[color], roi.x, roi.y, roi.x + roi.width, roi.y + roi.height)
        if tight is not None:
            tx1, ty1, tx2, ty2 = tight
            boxes[roi.index][:] = np.array(
                [[tx1, ty1], [tx2, ty1], [tx2, ty2], [tx1, ty2]], dtype=boxes[roi.index].dtype
            )
            roi = RoiBox(
                roi.index, tx1, ty1, tx2 - tx1, ty2 - ty1,
                (tx2 - tx1) * (ty2 - ty1), (tx1 + tx2) // 2, (ty1 + ty2) // 2,
            )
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
    esleştirir - greedy ve bire-bir (bir value iki kez kullanilmaz).

    ABOVE_LABEL_PENALTY: gercek footage'da dogrulanan TUM eslesen ciftlerde
    (Tperi, Pulse, SpO2, HR, etCO2, awRR) value HER ZAMAN kendi label'inin
    ALTINDA render ediliyor (value.center_y > label.center_y) - hicbir
    dogru cift bunun tersini gostermedi. Bu, dikey olarak ust uste dizilmis
    iki komsu alanin (orn. etCO2 ustte, awRR altta) deger kutularindan biri
    HER IKI label'e de ESIT/YAKIN mesafedeyken capraz eslesmeyi onluyor -
    gercek footage'da dogrulandi: etCO2'nin degeri (91px) hem etCO2'ye hem
    awRR'ye (ayni 91px) esit mesafedeydi; ceza olmadan greedy algoritma bu
    degeri awRR'ye kaptiriyor, etCO2 de geriye kalan cok daha uzak (211px)
    - ve YANLIS - bir degerle (awRR'nin kendi degeriyle) eslesiyordu. Ceza
    kucuk bir sabit (DEFAULT_CLUSTER_DISTANCE ile ayni buyuklukte) - zaten
    acik farkla en yakin olan dogru eslesmeleri degistirmiyor, sadece esit/
    yakin-mesafeli belirsizlik durumunda doğru yonu tercih ettiriyor.
    """
    if not labels or not values:
        return []

    candidates = []
    for li, label in enumerate(labels):
        for vi, value in enumerate(values):
            distance = math.hypot(label.center_x - value.center_x, label.center_y - value.center_y)
            if value.center_y < label.center_y:
                distance += ABOVE_LABEL_PENALTY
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
    masks: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[List[Tuple[int, int]], List[int], Dict[int, str]]:
    """Giris noktasi: group_rois_by_color -> _cluster_by_proximity ->
    classify_value_label_rois -> match_labels_with_values, her renk grubu,
    her konumsal kume icin.

    Returns:
        (pairs, passthrough, channel_by_index):
          - pairs: (label_index, value_index) ciftlerinin duz listesi.
          - passthrough: eslesmis bir cifte hic girmeyen kutu indeksleri -
            ya kumesi hic value/label ayrimi bulamadi (detector zaten
            label+value'yu TEK kutuda birlestirmisse, orn. NIBP'nin
            "Sys.122/80"si), ya da kumesi bir ayrim buldu ama bu kutu
            hicbir ciftte yer almadi (eslesmemis bir label, ya da yeterince
            yakin bir label'i olmayan bir value). Her iki durumda da bu
            hala gercek, guvenilir renkte bir metin - sessizce atmak yerine
            tek basina taninmaya deger.
          - channel_by_index: group_rois_by_color'in zaten hesapladigi renk
            atamasi - caller (infer_hsv_onnx_video.py) her taninan kutunun
            kanalini annotate icin tekrar hesaplamadan buradan alabilir.

    Sadece `pairs` ya da `passthrough` icinde gorunen kutular kirpilip
    taninmaya deger; geri kalan her sey ya yanlis renkteydi ya da gercek
    metin olamayacak kadar ince bir doluluk oranina sahipti (bkz.
    group_rois_by_color).
    """
    pairs: List[Tuple[int, int]] = []
    passthrough: List[int] = []
    channel_by_index: Dict[int, str] = {}
    for color, color_rois in group_rois_by_color(boxes, image, min_fill_ratio, masks=masks).items():
        for roi in color_rois:
            channel_by_index[roi.index] = color
        for cluster_rois in _cluster_by_proximity(color_rois, cluster_distance):
            values, labels = classify_value_label_rois(cluster_rois, value_area_ratio)
            if not values:
                passthrough.extend(r.index for r in cluster_rois)
                continue
            matched = match_labels_with_values(labels, values, max_match_distance)
            pairs.extend((label.index, value.index) for label, value in matched)
            matched_indices = {label.index for label, _ in matched} | {value.index for _, value in matched}
            passthrough.extend(r.index for r in cluster_rois if r.index not in matched_indices)
    return pairs, passthrough, channel_by_index


def build_label_value_output(pairs: Sequence[Tuple[int, int]], texts: Mapping[int, str]) -> Dict[str, str]:
    """Eslesen (label_index, value_index) ciftlerinden ve her kutu indeksinin
    tanidigi metinden final {label_text: value_text} sozlugunu olusturur -
    koordinat/alan/renk/guven skoru gibi ara bilgi icermez.
    """
    return {
        _normalize_label_text(texts[label_idx]): _normalize_value_text(texts[value_idx])
        for label_idx, value_idx in pairs
    }


_LEADING_NOISE_RE = re.compile(r"^[^A-Za-z0-9]+")


def _normalize_label_text(text: str) -> str:
    """Recognition'in bazen bir etiketin basina eklestirdigi rastgele
    noktalama isaretini temizler (gercek footage'da dogrulandi: etCO2'nin
    etiketi "-etCO"/"-etCO2", awRR'inki '"awRR' olarak da en az temiz hali
    kadar sik okunuyor - etiketin hemen solundaki rastgele bir piksel,
    _tight_bbox_for_color/unclip payindan sonra kutunun icine dusup baslangic
    "-"/'"'/bosluk olarak okunuyor). Sadece bir ciftin ETIKET tarafina
    uygulanir - value tarafinda bir bastaki "(" anlamli oldugu icin
    (NBP'nin ortalama okumasi) dokunulmaz - value tarafinin dengi icin bkz.
    _normalize_value_text (o karakteri silmek yerine koruyor)."""
    return _LEADING_NOISE_RE.sub("", text)


_VALUE_LEADING_NOISE_RE = re.compile(r"^[^A-Za-z0-9(]+")


def _normalize_value_text(text: str) -> str:
    """_normalize_label_text ile ayni turden rastgele bas gurultusunu, ama
    bir ciftin VALUE tarafindan temizler - gercek footage'da bunun orada da
    oldugu dogrulandi (orn. Tperi'nin degeri temiz "98.8"/"101.0"/"101.7"
    yerine " 98.8"/": 101.0"/"* 101.7" olarak okunuyor - Tperi'nin benchmark
    "Wrong" sonuclarinin buyuk cogunlugunun sebebi: ayni sayi, sadece ground
    truth ile birebir string eslesmiyor). Etiket-tarafi versiyonundan
    farkli olarak bastaki "(" silme kumesinden HARIC tutulur - value
    tarafinda anlamli (NBP'nin ortalama okumasi, orn. "(104)")."""
    return _VALUE_LEADING_NOISE_RE.sub("", text).strip()


_NBP_KEYWORD_RE = re.compile(r"nbp", re.IGNORECASE)
_SYS_DIA_RE = re.compile(r"\d{2,3}\s*/\s*\d{2,3}")
_MEAN_RE = re.compile(r"\(\s*\d{1,3}\s*\)")


def clean_nbp_text(text: str) -> str:
    """NBP blogunun mevcut-okuma baslik kutusundan "NBP" anahtar kelimesi ve
    iki deger deseni (sistolik/diastolik "x/y", ortalama "(z)") disindaki
    her seyi temizler.

    O baslik kutusu "NBP", "Auto 1 min", bir zaman damgasi ve - detector'in
    kutu regresyonunun komsu satirlari kaynastirdigi karelerde (bu
    pipeline'daki "HR" yanlis okumalari ve awRR/Pulse kaynasmasiyla ayni
    turden kararsizlik) - bazen ikinci bir zaman damgasi ve okumanin
    kendisini de iceren TEK kaynasmis bir string. "Auto 1 min"/zaman
    damgasi gurultusunun hicbiri bir vital okuma degil; sadece "NBP" artı
    hangi "x/y" ve "(z)" desenleri varsa onlar.

    "NBP" anahtar kelimesi olmayan herhangi bir metin icin no-op'tur (orn.
    ayni blokdaki zaten temiz "Sys.141/85" ya da "(104)" kutulari) - sadece
    bu tek spesifik baslik formati temizlenmeye ihtiyac duyuyor.
    """
    if not _NBP_KEYWORD_RE.search(text):
        return text

    parts = ["NBP"]
    sys_dia = _SYS_DIA_RE.search(text)
    if sys_dia:
        parts.append(sys_dia.group())
    mean = _MEAN_RE.search(text)
    if mean:
        parts.append(mean.group())
    return " ".join(parts)


_SYS_KEYWORD_RE = re.compile(r"sys", re.IGNORECASE)


def extract_nbp_reading(texts: Iterable[str]) -> Optional[str]:
    """last_vitals'daki sentetik "NBP" girdisi icin "141/85 (104)" okuma
    string'ini olusturur.

    Buradaki diger her vital'in aksine, NBP'nin mevcut okumasi hicbir zaman
    geometrik bir label:value cifti olamaz: "Sys.141/85", "Sys." anahtar
    kelimesi ile sayilar arasinda hic bosluk olmadan TEK kesintisiz bir
    string olarak render ediliyor (gercek footage'da dogrulandi - karede
    kareye sabit), yani classify_value_label_rois/match_labels_with_values'
    in bunu daha en basta ayirabilecegi ikinci bir kutu yok. "(104)" ortalama
    okumasi ise gercekten ayri bir kutu, bu yuzden bu fonksiyon "sys" anahtar
    kelimesi olan metinden "x/y"yi, o desenle eslesen metinden de "(z)"yi
    cekip, normal bir ciftin value tarafindan beklenen TEK string'e
    yapistiriyor.

    `texts` icinde "x/y" degeri olan "sys" anahtar-kelimeli bir metin hic
    bulunamazsa None doner (bu karede NBP okumasi olarak raporlanacak bir
    sey yok).
    """
    sys_value = None
    mean_value = None
    for text in texts:
        if sys_value is None and _SYS_KEYWORD_RE.search(text):
            match = _SYS_DIA_RE.search(text)
            if match:
                sys_value = match.group()
        if mean_value is None:
            match = _MEAN_RE.search(text)
            if match:
                mean_value = match.group()
        if sys_value is not None and mean_value is not None:
            break

    if sys_value is None:
        return None
    return f"{sys_value} {mean_value}" if mean_value else sys_value
