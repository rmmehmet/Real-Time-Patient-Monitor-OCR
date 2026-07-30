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
renkli - yeşil=OK, turuncu=NO_SIGNAL/NO_CUFF, sarı=NO_VALUE, kırmızı=UNKNOWN)
ve sol altta FPS bilgisi çizilir (`core/annotate.py`), `q` ile pencere kapatılır.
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

Ayrıca üç PNG olarak da kaydedilir (`benchmark/visualize_results.py` -
`value_benchmark_table.png`, `label_raw_table.png`,
`label_canonical_table.png`, hepsi `benchmark_summary.png`'de tek panelde):

```bash
cd benchmark
python visualize_results.py
```

### Sonuçlar (media/MH Vitals.mp4, 2026-07-30 — "zorla value üretme" bug fix'inden SONRA)

Aşağıdaki üç tablo, "Bilinen kapsam dışı kalan durumlar"daki NBP/Tperi kök
neden analizinden sonra yapılan düzeltmenin (bkz. o bölüm) SONRASI gerçek
sonuçlardır. Fix öncesi sayılar karşılaştırma için parantez içinde.

#### Value Benchmark (value_benchmark.py)

```
Vital       Expected  Correct   Wrong  Missed  FalsePos   Accuracy   MissRate   FPRate
--------------------------------------------------------------------------------------
NBP              629      323       0     306         3      51.4%      48.6%     8.6%
Pulse            651      646       5       0         2      99.2%       0.0%    15.4%
awRR             649      649       0       0         1     100.0%       0.0%     6.7%
etCO2            650      598       6      46         0      92.0%       7.1%     0.0%
SpO2             661      659       0       2         0      99.7%       0.3%     0.0%
HR               650      646       2       2         1      99.4%       0.3%     7.1%
Tperi            547      546       1       0         4      99.8%       0.0%     3.4%
--------------------------------------------------------------------------------------
OVERALL         4437     4067      14     356        11      91.7%       8.0%     5.2%
```

Öncesi: OVERALL accuracy %86.6, MissRate %11.8, **FPRate %38.9**. Tperi tek
başına %58.9 → %99.8. NBP'nin Wrong'u 8→0, FalsePos'u 28→3 (Correct sayısı
neredeyse sabit kaldı - artık "160" gibi yanlış bir değeri özgüvenle
üretmek yerine dürüstçe Missed diyor, bu beklenen ve istenen davranış).

#### Label Benchmark — RAW (exact string match)

```
Vital       Expected  Correct   Wrong  Missing   Accuracy
---------------------------------------------------------
NBP              629      329     239       61      52.3%
Pulse            651      208     443        0      32.0%
awRR             649      598      51        0      92.1%
etCO2            650      619      31        0      95.2%
SpO2             661      561     100        0      84.9%
HR               650      649       1        0      99.8%
Tperi            547      547       0        0     100.0%
---------------------------------------------------------
OVERALL         4437     3511     865       61      79.1%
```

Öncesi: OVERALL %74.0. Tperi %59.0 → **%100.0**.

#### Label Benchmark — CANONICAL (gerçek `canonical_labels.normalize_label` ile)

```
Vital       Expected  Correct   Wrong  Unknown  Missing   Accuracy
------------------------------------------------------------------
NBP              629      331     237        0       61      52.6%
Pulse            651      651       0        0        0     100.0%
awRR             649      649       0        0        0     100.0%
etCO2            650      649       1        0        0      99.8%
SpO2             661      660       1        0        0      99.8%
HR               650      650       0        0        0     100.0%
Tperi            547      547       0        0        0     100.0%
------------------------------------------------------------------
OVERALL         4437     4137     239        0       61      93.2%
```

Öncesi: OVERALL %88.1. Tperi %59.0 → **%100.0**. NBP'nin Unknown'u 238→0
(artık gerçek sınıflandırıcıyla aynı canonicalizer'ı kullandığı için "**
Tperi" gibi okumalar doğru ölçülüyor - bkz. aşağıdaki not) ama Wrong 237 ile
NBP'nin kendi ayrı, hâlâ açıklanmamış bir label-hizalama sorunu kalıyor.

## "RR" vs "awRR" notu

`config/expected_vitals.yaml`'da `awRR`'nin alias listesine `RR` bilinçli
olarak eklendi (fixture 3'teki monitör solunum hızını sade "RR" gösteriyor).
Bu iki isim BAZI monitörlerde farklı ölçümler olabilir - eğer ileride bunun
doğru olmadığı bir marka eklenirse, alias'ı oradan çıkarıp ayrı bir "RR"
üst-seviye vital'i açın; otomatik/sessiz bir birleştirme kuralı yoktur, bu
her zaman elle karar verilen bir liste girdisidir.

## Çözülmüş geçmiş bug'lar ("zorla value üretme" yaması, 2026-07-30)

Aşağıdaki iki kök neden bulunup düzeltildi - detaylar için bkz. `roles.py`
(dolaylı: `VitalStatus.NO_VALUE`), `pattern_filter.is_placeholder_text`,
`geometry_grouper.classify_cluster`, ve `classify_frame`'in label-seçim
tiebreak mantığı:

- **NBP'nin "160" false-positive'i — cluster-içi area-jump'ın "hiç değer
  yok" sonucu üretememesi:** Eski `classify_cluster`, bir cluster'daki EN
  BÜYÜK kutuyu HER ZAMAN `VITAL_VALUE`'ya yükseltiyordu (`split_idx = 1`
  varsayılanı) - cluster'da sadece alarm limitleri kalıp gerçek bir değer
  hiç yoksa bile. NBP videonun başında (t=3..) monitör NBP değeri yerine
  "----" gösterirken bu, NBP'nin tüm False Positive/Wrong kayıtlarının
  (25 FP + 8 Wrong, hepsi `predicted="160"`) tek sebebiydi. **Düzeltme:**
  `classify_cluster` artık bir cluster'daki her adayın alanını KENDİ
  `VITAL_LABEL`'ının alanına oranlıyor (`config.settings.SETTINGS.
  min_value_to_label_ratio=2.5` - üç fixture'ın gerçek value/label
  (3.20-20.79x) ve limit/label (0.11-1.28x) oranlarına bakılarak
  kalibre edildi); hiçbir aday bu oranı geçemezse hiçbir şey zorla
  `VITAL_VALUE` yapılmaz, tüm adaylar `ALARM_LIMIT` kalır ve vital
  `value: None, status: NO_VALUE` olur. **Önemli istisna:** bu oran
  testi SADECE cluster'da 2+ sayısal aday varken çalışır - tek adaylı
  cluster'lar (ör. fixture 3'ün MAP'i: label/value oranı sadece 1.04,
  RR: 2.10) hiç dokunulmadan eski davranışını korur, çünkü belirsizlik
  yok (rakip yok). Sonuç: NBP value benchmark'ında Wrong 8→0,
  FalsePos 28→3 (Correct sayısı sabit - artık dürüstçe Missed diyor).
  `pattern_filter.is_placeholder_text()` de eklendi ("--"/"N/A" gibi
  monitörün kendi gösterdiği placeholder metinleri, "160" bug'ından
  ayrı ama aynı `NO_VALUE` durumuna eşleniyor).

- **Tperi'nin banner-çakışması — ilk-gelen-kazanır label seçimi:**
  Ekranın üst kısmındaki alarm banner'ı da (`"** Tperi"`) `Tperi`'ye
  normalize oluyordu ve OCR okuma sırasında gerçek label'dan ÖNCE
  gelirse label slot'unu çalıyordu - gerçek label `unknown`'a düşüyor,
  Tperi her seferinde `value: None` oluyordu (224 kare, value
  benchmark'ındaki 224 Missed ile bire bir aynı). **Düzeltme:**
  `classify_frame` artık aynı kanonik isme normalize olan TÜM
  adayları toplayıp, etrafında en az bir sayısal kutu (value/limit)
  olanı seçiyor - banner'ın etrafında hiç sayı yok, gerçek label'ın
  etrafında var; hiçbirinde sayı yoksa ilk-gelen davranışına geri
  dönülüyor (nadir fallback). Sonuç: Tperi value accuracy %58.9→%99.8,
  label RAW/CANONICAL ikisi de %59.0→**%100.0**.

- **Benchmark ölçüm tutarlılığı:** `benchmark/label_metrics.py`'nin kendi
  `canonicalize_label()`'ı SİLİNDİ; artık gerçek sınıflandırıcının
  `core/role_classifier/canonical_labels.normalize_label()`'ını doğrudan
  kullanıyor - benchmark artık kendi ayrı/daha kaba bir yaklaşımını değil,
  gerçek çalışma zamanı davranışını ölçüyor.

Beş "sağlıklı" vital'in (HR/SpO2/Pulse/awRR/etCO2) doğruluğu bu yamadan
ÖNCE de yüksekti, yamadan SONRA da bozulmadı (regresyon testi - bkz.
yukarıdaki tablolar) - değişiklik tüm cluster mantığını etkilediği için bu
özellikle kontrol edildi.

## Bilinen kapsam dışı kalan durumlar

- `geometry_grouper`'ın çoklu-VITAL_VALUE cluster'ı (ör. SYS/DIA/MAP üçlüsü
  tek bir label altında) genel yol üzerinden DEĞİL, yalnızca
  `pattern_filter.build_bp_composites`'in NBP/ABP/PAP'a özel sys/dia/mean
  mantığı üzerinden destekleniyor - hiçbir fixture bunun dışında gerçek bir
  çoklu-value senaryosu içermiyor.

- **NBP'nin kalan zayıf noktası (~51-52% accuracy, hem value hem label'da):**
  "160" false-positive'i düzeldi (yukarıya bkz.) ama NBP'nin temel doğruluğu
  hâlâ düşük - CANONICAL label tablosunda 237 Wrong (artık Unknown değil,
  gerçek canonicalizer ile ölçülüyor ama NBP'ye eşleşmiyor) ve value
  tablosunda 306 Missed kalıyor. Bu, bugünkü yamanın kapsamı dışında,
  henüz kök nedeni araştırılmamış AYRI bir sorun (muhtemelen NBP'nin kendi
  ekran düzeninin OCR'ca ne sıklıkla temiz okunduğuyla ilgili, composite
  sys/dia/mean okumasının o karede hiç oluşmamasıyla ilgili olabilir).
  Gelecekteki bir tuning geçişinde ele alınmaya uygun bir aday.

- Yukarıdaki durum Faz A kapsamında düzeltilmemiştir çünkü belirli
  vital'lerin doğruluğunu tuning etmek bu planın kapsamı dışındadır
  (kapsamımız sınıflandırıcının monitör markaları arası genelleme yeteneğini
  kanıtlamaktır, herhangi bir videonun sayılarını mükemmelleştirmek değil).
