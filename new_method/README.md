# vitals_ocr_v2 (new_method/) — Faz A: Rol Tabanlı, Monitör-Bağımsız Vital OCR

Faz A kapsamı: mutlak piksel koordinatı olmadan (vocabulary + regex/pattern
+ göreli geometri ile) hasta monitörü ekranındaki CHROME/HEADER/VITAL_LABEL/
VITAL_VALUE/ALARM_LIMIT/NBP ayrımını yapan bir rol sınıflandırıcı, 3 farklı
gerçek monitör dump'ında (tests/fixtures/) doğrulanmış, ve mevcut
ground-truth CSV'ye karşı value/label benchmark'ı çalıştırılmış durumda.

Ekran değişikliği tespiti (screen tracking performans katmanı), VLM
bootstrap ve alarm-event mantığı bu fazın KAPSAMI DIŞINDA - ayrı bir Faz B
planına bırakıldı.

## Kurulum

```bash
pip install --break-system-packages -r requirements.txt
```

## Yeni bir monitör markasına geçiş

Kod veya koordinat değişikliği GEREKMEZ. Sadece:
1. `config/vocabulary.yaml`'a o markanın buton/kelime setini EKLE (var
   olanları silme).
2. `config/expected_vitals.yaml`'a o markanın vital isim/alias'larını EKLE.

## Çalıştırma

Varsayılan olarak bir GUI penceresi açılır: video karesinin üzerine sol üstte
her vital için `label: value unit [status]` satırları (VitalStatus'e göre
renkli - yeşil=OK, turuncu=NO_SIGNAL/NO_CUFF, kırmızı=UNKNOWN) ve sol altta
FPS bilgisi çizilir (`core/annotate.py`), `q` ile pencere kapatılır.
`FrameResult` Faz A'da vital başına bbox tutmuyor, o yüzden ekrandaki gerçek
rakamların üzerine kutu çizilmiyor - panel ayrı bir overlay olarak duruyor.

```bash
python main.py --video "../media/MH Vitals.mp4" --every-n 30

# headless (pencere yok, sadece konsola yazar - benchmark/CI için):
python main.py --video "../media/MH Vitals.mp4" --every-n 30 --no-display
```

## Test

```bash
pytest tests/ -v
```

## Benchmark

```bash
cd benchmark
python value_benchmark.py
python label_benchmark.py
```

### Sonuçlar (media/MH Vitals.mp4, 2026-07-30)

#### Value Benchmark (value_benchmark.py)

```
Vital       Expected  Correct   Wrong  Missed  FalsePos   Accuracy   MissRate   FPRate
--------------------------------------------------------------------------------------
NBP              629      322       8     299        28      51.2%      47.5%    80.0%
Pulse            651      646       5       0        10      99.2%       0.0%    76.9%
awRR             649      648       1       0        11      99.8%       0.0%    73.3%
etCO2            650      598      51       1        14      92.0%       0.2%   100.0%
SpO2             661      660       0       1         3      99.8%       0.2%   100.0%
HR               650      646       4       0        11      99.4%       0.0%    78.6%
Tperi            547      322       1     224         5      58.9%      41.0%     4.3%
--------------------------------------------------------------------------------------
OVERALL         4437     3842      70     525        82      86.6%      11.8%    38.9%
```

#### Label Benchmark — RAW (exact string match)

```
Vital       Expected  Correct   Wrong  Missing   Accuracy
---------------------------------------------------------
NBP              629      328     240       61      52.1%
Pulse            651      208     443        0      32.0%
awRR             649      597      52        0      92.0%
etCO2            650      619      31        0      95.2%
SpO2             661      561     100        0      84.9%
HR               650      649       1        0      99.8%
Tperi            547      323     224        0      59.0%
---------------------------------------------------------
OVERALL         4437     3285    1091       61      74.0%
```

#### Label Benchmark — CANONICAL (RapidFuzz >= 80)

```
Vital       Expected  Correct   Wrong  Unknown  Missing   Accuracy
------------------------------------------------------------------
NBP              629      330       0      238       61      52.5%
Pulse            651      651       0        0        0     100.0%
awRR             649      648       0        1        0      99.8%
etCO2            650      649       0        1        0      99.8%
SpO2             661      660       0        1        0      99.8%
HR               650      650       0        0        0     100.0%
Tperi            547      323       0      224        0      59.0%
------------------------------------------------------------------
OVERALL         4437     3911       0      465       61      88.1%
```

## "RR" vs "awRR" notu

`config/expected_vitals.yaml`'da `awRR`'nin alias listesine `RR` bilinçli
olarak eklendi (fixture 3'teki monitör solunum hızını sade "RR" gösteriyor).
Bu iki isim BAZI monitörlerde farklı ölçümler olabilir - eğer ileride bunun
doğru olmadığı bir marka eklenirse, alias'ı oradan çıkarıp ayrı bir "RR"
üst-seviye vital'i açın; otomatik/sessiz bir birleştirme kuralı yoktur, bu
her zaman elle karar verilen bir liste girdisidir.

## Bilinen kapsam dışı kalan durumlar

- `geometry_grouper`'ın çoklu-VITAL_VALUE cluster'ı (ör. SYS/DIA/MAP üçlüsü
  tek bir label altında) genel yol üzerinden DEĞİL, yalnızca
  `pattern_filter.build_bp_composites`'in NBP/ABP/PAP'a özel sys/dia/mean
  mantığı üzerinden destekleniyor - hiçbir fixture bunun dışında gerçek bir
  çoklu-value senaryosu içermiyor.

- **NBP zayıf noktası (~51-52% accuracy, 80% FP rate) — alarm limitinden
  oluşan cluster'ın "değeri yok" sonucu üretememesi:**
  `geometry_grouper.classify_cluster`'ın area-jump ayrımı, bir cluster'daki EN
  BÜYÜK kutuyu HER ZAMAN `VITAL_VALUE`'ya yükseltir (`split_idx = 1`
  varsayılanı; alan oranı `value_area_jump_ratio`=3.0 eşiğini geçmese bile).
  Cluster içinde HİÇ gerçek anlık ölçüm olmayıp yalnızca alarm limitleri
  varsa bile bu olur. Videonun başında (t=3..) monitör NBP değeri yerine
  "----" gösterirken NBP cluster'ında yalnızca alarm limitleri kalıyor
  (`"160"` alan 1728, `"90"` alan 1015 — oran 1.70 < 3.0, yani bir area-jump
  bulunamıyor, varsayılan devreye giriyor) ve NBP değeri `"160"` olarak,
  üstelik `status: OK` ile raporlanıyor. NBP'nin False Positive/Wrong
  kayıtlarının tamamı (25 FP + 8 Wrong) bu tek desendir: `predicted = "160"`.
  Bu, area-jump sezgiselinde gerçek bir boşluktur ("bu cluster'da hiç değer
  yok" diye bir sonuç seçeneği yok); Faz A kapsamı gereği burada sessizce
  düzeltilmemiştir ama bir bug olarak açıkça kayıtlıdır.

- **Tperi zayıf noktası (~59% accuracy, 41% miss rate) — alarm banner'ının
  label slot'unu kapması:** Gerçek video benchmark'ında ham OCR label'ı
  `"** Tperi"` (yıldızlı, yani alarm durumu) okunan HER karede `value: None`
  dönüyor (224 kare; value benchmark'ındaki 224 Missed ile bire bir aynı
  kareler). Sebep ne canonicalization ne de o label varyantı için geometri
  clustering'inin çökmesi: `canonical_labels.normalize_label("** Tperi")`
  zaten doğru şekilde `Tperi` üretiyor (fuzz.ratio = 83.3 >= eşik 78).
  Sorun, ekranın ÜST kısmındaki alarm banner'ının kendisinin de `Tperi`'ye
  normalize olması ve `classify_frame`'deki ilk-gelen-kazanır label kaydının
  (`if canonical is not None and canonical not in label_boxes`) OCR okuma
  sırasında önce gelen banner kutusunu (ör. bbox `(294,33)-(394,65)`) `Tperi`
  label kutusu olarak kaydetmesi. Vital'in kendi gerçek label kutusu
  (`(1076,462)-(1164,507)`) böylece `unknown`'a düşüyor; banner'ın etrafında
  hiçbir numerik kutu bulunmadığı için Tperi `value: None, status: UNKNOWN`
  oluyor — 101.0/98.8 gibi gerçek değer kutusu tamamen okunmuş olsa bile.

  *Benchmark sayısı hakkında uyarı:* `benchmark/label_metrics.py`'nin
  `canonicalize_label()`'ı (plan gereği referans projeden birebir
  kopyalanmıştır) gerçek sınıflandırıcının `canonical_labels.normalize_label()`
  fonksiyonundan FARKLI eşleştirme semantiği kullanır (büyük/küçük harf
  duyarlı, boşluk atmıyor, alias tablosu yok, eşik 80 — sınıflandırıcı ise
  küçük harfe indirir, boşlukları atar, alias tablosunu kullanır, eşik 78);
  `"** Tperi"` benchmark'ta 76.9 < 80 ile "Unknown" sayılırken sınıflandırıcıda
  83.3 >= 78 ile doğru şekilde `Tperi`'ye normalize olur. Yani CANONICAL label
  tablosundaki Tperi sayısı (%59.0, 224 Unknown) benchmark'ın kendi daha kaba
  canonicalizer'ını ölçüyor, gerçek sınıflandırıcının davranışını değil.

- Yukarıdaki iki durum da Faz A kapsamında düzeltilmemiştir çünkü belirli
  vital'lerin doğruluğunu tuning etmek bu planın kapsamı dışındadır
  (kapsamımız sınıflandırıcının monitör markaları arası genelleme yeteneğini
  kanıtlamaktır, herhangi bir videonun sayılarını mükemmelleştirmek değil).
  Gelecekteki bir tuning geçişinde ele alınmaya uygun adaylardır.
