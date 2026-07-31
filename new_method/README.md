# vitals_ocr_v2 (new_method/) — Rol Tabanlı, Monitör-Bağımsız Vital OCR

**Faz A** kapsamı: mutlak piksel koordinatı olmadan (vocabulary + regex/pattern
+ göreli geometri ile) hasta monitörü ekranındaki CHROME/HEADER/VITAL_LABEL/
VITAL_VALUE/ALARM_LIMIT/NBP ayrımını yapan bir rol sınıflandırıcı, 3 farklı
gerçek monitör dump'ında (tests/fixtures/) doğrulanmış, ve mevcut
ground-truth CSV'ye karşı value/label benchmark'ı çalıştırılmış durumda.

**Faz B** kapsamı (bu bölümün altında belgelendi): ekran değişikliği tespiti
(screen tracking performans katmanı - `core/screen_tracker.py`), producer/
consumer thread mimarisi, ve Florence-2 VLM cold-start ipucu
(`core/bootstrap_vlm.py`, deneysel/opsiyonel). Alarm-event mantığı hâlâ
kapsam dışı - bu ayrı, gelecekteki bir proje.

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

# Faz A davranışı (screen tracking kapalı, her karede tam detect - debug/karşılaştırma):
python main.py --video "../media/MH Vitals.mp4" --no-screen-tracking

# Florence-2 VLM cold-start ipucunu dene (opsiyonel, torch/transformers gerektirir,
# sonucu classify_frame TARAFINDAN KULLANILMIYOR - bkz. aşağıdaki Faz B notu):
python main.py --video "../media/MH Vitals.mp4" --vlm-bootstrap
```

Faz B'de varsayılan olarak screen tracking AÇIK: `main.py` producer/consumer
thread mimarisiyle çalışır (bkz. aşağıdaki "Faz B: Screen Tracking" bölümü),
konsola her karede `kind=full|tracking|verify` bilgisini de yazar.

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

## Faz B: Screen Tracking (performans katmanı)

Faz A'nın her karede tam `OCREngine.run()` (detect+recognize, ~60 kutunun
hepsi) + `classify_frame()` çalıştırması yerine: aynı vital seti birkaç kare
üst üste stabil okunduktan sonra bir `ScreenReference` kilitlenir
(`core/screen_tracker.py`), ve sonraki karelerde SADECE bilinen value/label
kutuları `OCREngine.recognize_rois()` ile (detector hiç çalışmadan) yeniden
okunur. Bu, hızın asıl kaynağı - thread mimarisi (aşağıya bkz.) ayrıca küçük
bir ek kazanç sağlıyor.

### Durum makinesi

```
COLD      -> her karede tam detect+recognize+classify, aynı vital seti
             reference_lock_frames (varsayılan 3) kare üst üste stabil
             kalana kadar
TRACKING  -> sadece bilinen kutuları recognize_rois ile oku - detector YOK
VERIFY    -> her verify_interval_sec (varsayılan 5.0 GERÇEK saniye) bir kere,
             tam bir classify_frame çalıştırıp mevcut referansı doğrula VE
             o ana kadar görünmeyen yeni vital'leri referansa EKLE
```

`try_build_reference`, marka-nötr ilkeye uygun olarak sabit bir
"expected_labels" listesi ARAMAZ - `classify_frame`'in ampirik olarak
"OK" okuduğu vital SETİNİN birkaç kare boyunca stabil kalmasını bekler.

### Yol boyunca bulunan üç gerçek bug (implementasyon + gerçek video testi ile)

1. **Referans sadece o an mevcut olan alt kümeyi kilitliyordu, geri kalanı
   sonsuza dek kaybediyordu.** İlk tasarım her karenin TAM AYNI seti
   göstermesini istiyordu; gerçek videoda 7 vital'in hepsi aynı anda hiç
   hizalanmadığı için sadece en kolay ikisi (Tperi, SpO2) kilitleniyor, diğer
   5 vital TRACKING modunda (hiç classify_frame çalışmadığı için) tamamen
   kayboluyordu. **Düzeltme:** `try_build_reference` artık pencere boyunca
   bir UNION biriktiriyor (tek bir vital'in o anki kare kaçırması birikmiş
   ilerlemeyi silmiyor), kilit "yeni vital eklenmeyi durdurunca" oluşuyor.
2. **VERIFY, videonun başında (monitör hâlâ başlatılırken) kilitlenen küçük
   referansı asla büyütmüyordu.** Basit bir "label'lar hâlâ okunuyor mu"
   kontrolü sonsuza dek Tperi/SpO2'yi onaylar, ama sonradan görünmeye
   başlayan HR/Pulse/awRR/etCO2/NBP'yi asla fark etmezdi. **Düzeltme:**
   VERIFY artık tam bir `classify_frame` çalıştırıp (`extend_or_verify_reference`)
   referansı yeni görünen vital'lerle GENİŞLETİYOR - gerçek videoda bu
   sayede ~30 saniye içinde 7 vital'in 6'sı (`imCO2` bu videoda hiçbir zaman
   değer göstermiyor, Faz A'da da öyleydi) referansa dahil oluyor.
3. **Value kutusu padding'i komşu label/limit metnine taşıyordu.**
   pc_pipeline'ın kullandığı 0.5 oran/15px taban padding'i bu projenin daha
   sıkışık monitör düzeninde SpO2'nin değerini HER TRACKING KARESİNDE
   bozuyordu (`"100"` → `"A*100"`). Tperi'de daha küçük bir padding bile ara
   sıra bozulmaya (`"#98.7"`) sebep oldu - o vital'in etiket/limit sütunu
   değer kutusundan sadece ~13px uzakta. **Düzeltme:** padding tamamen
   kaldırıldı (0); `classify_frame`'in kendi OCR kutusu zaten sıkı ve doğru
   okunuyor, digit-büyümesi riski periyodik VERIFY ile kendi kendini onarıyor.

### Gerçek performans sonucu (media/MH Vitals.mp4, 1500 kare, aynı --every-n=1)

```bash
cd benchmark
python perf_benchmark.py --no-screen-tracking --max-frames 1500 --summary perf_summary.csv
python perf_benchmark.py --max-frames 1500 --summary perf_summary_tracking.csv
python compare_baseline_vs_tracking.py
```

| Mod | FPS | Süre (1500 kare) |
|---|---|---|
| Baseline (her karede tam detect) | 5.69 | 263.5s |
| Tracking | **32.92** | 45.6s |

**~5.8x hızlanma** - brief'in hedeflediği "en az 2x"in oldukça üzerinde.
`benchmark_comparison_baseline_vs_tracking.png`'de görsel olarak da var.

**Doğruluk sürekliliği notu:** `benchmark/ocr_runner.py` (value/label
benchmark'ların kullandığı) varsayılan olarak `screen_tracking_enabled=False`
ile çalışıyor - saniye-bazlı seek-atlama, tracking'in kare-arası durumuyla
uyumsuz (bkz. o dosyanın kendi docstring'i). Yani Faz A bölümündeki value/
label doğruluk sayıları "her zaman tam detect" senaryosunu ölçüyor. Tracking
modunun KENDİ doğruluğu için `--tracking` bayrağıyla sequential-decode
tabanlı bir ölçüm de eklendi (`_iter_raw_vitals_tracking`, aynı dosyada):

```bash
cd benchmark
python value_benchmark.py --tracking
python label_benchmark.py --tracking
```

#### Value Benchmark — Tracking modu (`--tracking`, media/MH Vitals.mp4)

```
Vital       Expected  Correct   Wrong  Missed  FalsePos   Accuracy   MissRate   FPRate
--------------------------------------------------------------------------------------
NBP              629      492     107      30        20      78.2%       4.8%    57.1%
Pulse            651      618       4      29         0      94.9%       4.5%     0.0%
awRR             649      622       0      27         0      95.8%       4.2%     0.0%
etCO2            650      614       7      29         0      94.5%       4.5%     0.0%
SpO2             661      534     125       2         0      80.8%       0.3%     0.0%
HR               650      604      18      28         0      92.9%       4.3%     0.0%
Tperi            547      539       8       0         1      98.5%       0.0%     0.9%
--------------------------------------------------------------------------------------
OVERALL         4437     4023     269     145        21      90.7%       3.3%    10.0%
```

Faz A baseline'a (%91.7 OVERALL) yakın ama SpO2 belirgin şekilde daha kötü
(%99.7 → %80.8, 125 Wrong) - VERIFY aralıkları arasında değer kutusunun
kaydığı/kaymış bir referansın yeniden okunduğu bir senaryoya işaret ediyor;
kök nedeni henüz araştırılmadı. NBP'nin FPRate'i de baseline'ın (%8.6)
üstünde (%57.1) - tracking'in COLD/VERIFY geçişlerinde NBP'nin zaten zayıf
olan (bkz. yukarıdaki "Bilinen kapsam dışı kalan durumlar") referans
kilidinin daha sık yanlış value üretmesi muhtemel.

#### Label Benchmark — Tracking modu (`--tracking`, RAW + CANONICAL)

```
RAW:
Vital       Expected  Correct   Wrong  Missing   Accuracy
---------------------------------------------------------
NBP              629      604       3       22      96.0%
Pulse            651      626       2       23      96.2%
awRR             649      628       0       21      96.8%
etCO2            650      628       0       22      96.6%
SpO2             661      658       2        1      99.5%
HR               650      628       0       22      96.6%
Tperi            547      547       0        0     100.0%
---------------------------------------------------------
OVERALL         4437     4319       7      111      97.3%

CANONICAL:
Vital       Expected  Correct   Wrong  Unknown  Missing   Accuracy
------------------------------------------------------------------
NBP              629      604       3        0       22      96.0%
Pulse            651      628       0        0       23      96.5%
awRR             649      628       0        0       21      96.8%
etCO2            650      628       0        0       22      96.6%
SpO2             661      660       0        0        1      99.8%
HR               650      628       0        0       22      96.6%
Tperi            547      547       0        0        0     100.0%
------------------------------------------------------------------
OVERALL         4437     4323       3        0      111      97.4%
```

Label doğruluğu tracking modunda Faz A baseline'ından (RAW %79.1, CANONICAL
%93.2) belirgin şekilde DAHA İYİ (%97.3 / %97.4) - beklenen sonuç, çünkü bir
referans kilitlendikten sonra aynı label kutusu tekrar tekrar okunuyor
(NBP'nin baseline'daki kalıcı label-hizalama sorunu bile burada Missing'e
düşüyor, Wrong'a değil). Missing oranı (111/4437, %2.5) COLD/VERIFY
geçişlerinin arada bir karede henüz kilitlenmemiş/referanstan düşmüş bir
vital'i o saniye için boş bırakmasından kaynaklanıyor.

### Florence-2 VLM Bootstrap (`core/bootstrap_vlm.py`) — dürüst durum

Brief'in istediği gibi: cold-mode'a her girişte arka planda (bloklamadan) bir
Florence-2 `<OCR_WITH_REGION>` geçişi başlatılabilir (`--vlm-bootstrap`).
Ama **`classify_frame` bu sonucu HİÇ okumuyor** - brief'in kendi ifadesiyle
VLM'nin bu yarışı native cold-detect'e karşı kaybetmesi bekleniyor (native
milisaniyeler sürer, Florence-2 inference saniyeler sürer). Şu an bu modül
gerçek anlamda iskelet/gelecek-hazırlığı: torch/transformers kurulu değilse
veya model indirilemiyorsa sessizce devre dışı kalır, hiçbir şeyi bozmaz
(unit testleri gerçek modeli hiç yüklemeden, injectable fonksiyonlarla
doğrulanmıştır). Gelecekte bir kaba-bölge önceliği olarak `classify_frame`'e
bağlanabilir ama bu, ayrı bir iş.

### Bilinen sonraki adımlar (bu Faz B geçişinde yapılmadı)

- SpO2'nin tracking modunda çöken doğruluğunun (%99.7 → %80.8, yukarıya
  bkz.) kök nedeni araştırılmadı.
- `perf_benchmark.py`'nin pc_pipeline'daki gibi stage-bazlı (`Frame Capture`/
  `Detection`/`Recognition` vb.) detaylı bir profiler'ı yok - sadece toplam
  FPS ölçülüyor.
- Producer/consumer thread'leri arasında `OCREngine`'in `text_detector`/
  `text_recognizer` çağrıları için pc_pipeline'ın kullandığı türden bir lock
  yok - bu proje detect()'i SADECE producer'da, recognize()/recognize_rois()'i
  SADECE consumer'da çağıracak şekilde tasarlandığı için (farklı model
  nesneleri, çapraz-thread çağrı yok) şu ana kadar gerçek video testinde
  hiçbir çökme/veri bozulması gözlenmedi - ama pc_pipeline'ın kendi deneyimi
  (`PreconditionNotMetError`) bunun garanti olmadığını gösteriyor, ileride
  bir sorun çıkarsa ilk bakılacak yer burası.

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
