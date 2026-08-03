# role_based_vital_ocr/ — Rol Tabanlı, Monitör-Bağımsız Vital OCR

**Faz A** kapsamı: mutlak piksel koordinatı olmadan (vocabulary + regex/pattern
+ göreli geometri ile) hasta monitörü ekranındaki CHROME/HEADER/VITAL_LABEL/
VITAL_VALUE/ALARM_LIMIT/NBP ayrımını yapan bir rol sınıflandırıcı, 3 farklı
gerçek monitör dump'ında (tests/fixtures/) doğrulanmış, ve mevcut
ground-truth CSV'ye karşı value/label benchmark'ı çalıştırılmış durumda.

**Faz B** kapsamı (bu bölümün altında belgelendi): ekran değişikliği tespiti
(screen tracking performans katmanı - `core/screen_tracker.py`), producer/
consumer thread mimarisi.

**Faz C** kapsamı: alarm banner + screen/layout/pause değişikliği tespiti
(`core/screen_events.py`) ve, referans kaybı ısrarla sürerse, metin-tabanlı
küçük bir LLM (RKLLM, Qwen2.5-0.5B-Instruct) ile ekran-durumu sınıflandırması
(`core/screen_state_classifier.py`) - bkz. aşağıdaki "Faz C" bölümü.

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
renkli - yeşil=OK, turuncu=NO_SIGNAL/NO_CUFF, sarı=NO_VALUE, kırmızı=UNKNOWN),
sağ üstte aktif alarmlar + Faz C'nin ekran-modu tahmini (`draw_alarm_and_llm_
panel` - `"ALARMS: Tperi HIGH"` / `"ALARMS: none"`, `"SCREEN MODE: <hint>"` /
`"SCREEN MODE: -"` hiç tetiklenmediyse) ve sol altta FPS bilgisi çizilir
(`core/annotate.py`), `q` ile pencere kapatılır. `FrameResult` Faz A'da vital
başına bbox tutmuyor, o yüzden ekrandaki gerçek rakamların üzerine kutu
çizilmiyor - paneller ayrı bir overlay olarak duruyor.

```bash
python main.py --video "../media/MH Vitals.mp4" --every-n 30

# headless (pencere yok, sadece konsola yazar - benchmark/CI için):
python main.py --video "../media/MH Vitals.mp4" --every-n 30 --no-display

# Faz A davranışı (screen tracking kapalı, her karede tam detect - debug/karşılaştırma):
python main.py --video "../media/MH Vitals.mp4" --no-screen-tracking

# Faz C ekran-durumu sınıflandırıcısını gerçek modelle ac - iki backend'den
# SADECE biri secilebilir (--screen-state-llm ile --screen-state-vlm birbirini
# dislar, ikisi birden verilirse hata - bkz. asagidaki "Faz C" bolumu):
python main.py --video "../media/MH Vitals.mp4" --screen-state-llm models/Qwen2.5-0.5B-Instruct
python main.py --video "../media/MH Vitals.mp4" --screen-state-vlm microsoft/Florence-2-base

# Faz C'yi test icin daha hizli tetiklemek istersen (gercek ~15s yerine 1 VERIFY
# dongusunde tetiklenir):
python main.py --video "../media/MH Vitals.mp4" --screen-state-vlm microsoft/Florence-2-base --persistent-loss-cycles 1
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
   değer kutusundan sadece ~13px uzakta. **İlk düzeltme:** padding tamamen
   kaldırıldı (0). Bu, sıfır-padding'in kendi yeni bug'ını doğurdu (SpO2'nin
   99↔100 basamak-sayısı geçişlerinde donmuş kutunun üçüncü haneyi kırpması,
   %99.7→%80.8) - **son düzeltme** (bkz. aşağıdaki "SpO2'nin çöken value
   doğruluğu" bölümü) yönlü, kutu-yüksekliğine-oranlı ve GERÇEK ölçülmüş
   komşu boşluğuyla sınırlanan bir büyüme payı ekliyor; sıfır padding artık
   sadece "hiç komşu tespit edilmediyse" fallback'i değil, "label tarafı"
   için kalıcı bir kural.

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
| Tracking | **28.33** | 53.0s |

**~5.0x hızlanma** - brief'in hedeflediği "en az 2x"in oldukça üzerinde
(çalıştırmadan çalıştırmaya donanım gürültüsüyle ~28-33 FPS arası
değişiyor, aşağıdaki padding düzeltmesi FPS'i etkilemiyor - bkz. o bölümün
kendi doğrulaması). `benchmark_comparison_baseline_vs_tracking.png`'de
görsel olarak da var.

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
NBP              629      514      88      27        20      81.7%       4.3%    57.1%
Pulse            651      590      36      25         0      90.6%       3.8%     0.0%
awRR             649      626       0      23         0      96.5%       3.5%     0.0%
etCO2            650      619       7      24         0      95.2%       3.7%     0.0%
SpO2             661      659       0       2         0      99.7%       0.3%     0.0%
HR               650      612      14      24         0      94.2%       3.7%     0.0%
Tperi            547      537      10       0         1      98.2%       0.0%     0.9%
--------------------------------------------------------------------------------------
OVERALL         4437     4157     155     125        21      93.7%       2.8%    10.0%
```

#### Label Benchmark — Tracking modu (`--tracking`, RAW + CANONICAL)

```
RAW:
Vital       Expected  Correct   Wrong  Missing   Accuracy
---------------------------------------------------------
NBP              629      606       1       22      96.3%
Pulse            651      625       3       23      96.0%
awRR             649      627       1       21      96.6%
etCO2            650      628       0       22      96.6%
SpO2             661      660       0        1      99.8%
HR               650      628       0       22      96.6%
Tperi            547      547       0        0     100.0%
---------------------------------------------------------
OVERALL         4437     4321       5      111      97.4%

CANONICAL:
Vital       Expected  Correct   Wrong  Unknown  Missing   Accuracy
------------------------------------------------------------------
NBP              629      606       1        0       22      96.3%
Pulse            651      628       0        0       23      96.5%
awRR             649      628       0        0       21      96.8%
etCO2            650      628       0        0       22      96.6%
SpO2             661      660       0        0        1      99.8%
HR               650      628       0        0       22      96.6%
Tperi            547      547       0        0        0     100.0%
------------------------------------------------------------------
OVERALL         4437     4325       1        0      111      97.5%
```

Label doğruluğu tracking modunda Faz A baseline'ından (RAW %79.1, CANONICAL
%93.2) belirgin şekilde DAHA İYİ (%97.4 / %97.5) - beklenen sonuç, çünkü bir
referans kilitlendikten sonra aynı label kutusu tekrar tekrar okunuyor
(NBP'nin baseline'daki kalıcı label-hizalama sorunu bile burada Missing'e
düşüyor, Wrong'a değil). Missing oranı (111/4437, %2.5) COLD/VERIFY
geçişlerinin arada bir karede henüz kilitlenmemiş/referanstan düşmüş bir
vital'i o saniye için boş bırakmasından kaynaklanıyor.

**SpO2'nin çöken value doğruluğu (%99.7 → %80.8) - teşhis ve düzeltme
(2026-07-31):** Yukarıdaki tablolar bu düzeltmeden SONRAKİ sayılardır (fix
öncesi SpO2 %80.8'di, 125/125 Wrong hep `ground_truth="100"` idi). Kök
neden `core/screen_tracker.py`'nin `ScreenReference` value kutusunu SIFIR
kenar boşluğuyla kilitlemesiydi: SpO2 bu videoda "99" (2 hane) ile "100"
(3 hane) arasında `verify_interval_sec`'ten (5s) daha hızlı salınıyor,
kutu "99" iken kilitlenince sonraki "100" okumaları üçüncü haneyi kırpıp
"101" okuyordu (bkz. artık silinmiş `benchmark/diagnose_spo2.py`'nin ürettiği
kanıt: kilitli kutunun x2'si "99"nin ~1087'sinde sabit kalıyordu, "100"ün
gerçek x2'si ~1157). Marka-bağımsız, tek bir monitöre özel sabit
içermeyen genel çözüm `core/screen_tracker.py`'de:

- Value kutusu, label'a göre AWAY yönünde (bkz. `_growth_direction`),
  kutunun KENDİ yüksekliğine oranlı (`_DIGIT_GROWTH_PAD_RATIO=0.5`,
  tipografik bir oran - bir hanenin genişliği tipik olarak kendi
  yüksekliğinin ~0.5 katıdır, hiçbir piksel sabiti yok) bir pay ile
  büyütülüyor; label tarafı sıfır kalıyor (tarihsel olarak bulaşmanın
  hep o taraftan geldiği - bkz. dosyanın kendi padding-history yorumu).
- Bu pay, `role_classifier.FrameResult.limit_source_boxes` (o vitalin
  kendi reddedilmiş alarm-limit adayları) ve o an bilinen diğer tüm
  vitallerin label/value kutularına olan GERÇEK ölçülmüş boşlukla
  sınırlanıyor (`_NEIGHBOR_GAP_SAFETY_RATIO=0.5` - gerçek boşluğun en
  fazla yarısı kullanılıyor) - böylece SpO2 gibi gerçekten boş alanı olan
  bir vital tam paydan faydalanırken, awRR/Pulse gibi kendi alarm
  limitine sadece ~12-45px uzaklıktaki vitaller otomatik olarak çok daha
  az pay alıyor, hiçbir vitale özel kod olmadan.
- Bu komşu bilgisi, referansın ömrü boyunca (kilit penceresi + her
  VERIFY) BİRİKTİRİLİYOR (`ScreenReference.neighbor_bboxes`, union) - tek
  bir VERIFY karesinin bir komşuyu tespit edememesi, önceden öğrenilmiş
  bilgiyi silmiyor (bkz. Pulse'ın "124"→"124*" bulaşmasının kök nedeni:
  bir VERIFY karesi `*` işaretini kaçırdığında pay güvenlik sınırı
  olmadan tam orana geri dönüyordu).

Denenmiş ama TERK EDİLMİŞ bir ara adım: label pozisyonuna bakmadan HER İKİ
tarafı da kendi gerçek boşluğuyla bağımsız sınırlamak (yön tahminini
tamamen kaldırmak) - bu monitörde çoğu label value'nun ÜSTÜNDE olduğu için
(yanında değil) label'ın kendisi neredeyse hiçbir zaman gerçek bir kısıt
oluşturmuyor, bu da her iki tarafın da sık sık sınırsız tam paya
düşmesine ve OVERALL'ın %94.0'dan %71.9'a çökmesine yol açtı - geri
alındı. `core/screen_tracker.py`'nin başındaki yorum bu denemenin tam
geçmişini (7 adım) belgeliyor.

**Kabul edilen kalıntı:** Tperi'nin gerçek monitör düzeninde value kutusu
ile kendi alarm-limit sütunu arasında sadece ~9-12px var - bir hanenin tam
genişliğini güvenle kullanmaya yetecek kadar değil. Bu yüzden Tperi
baseline'a göre marjinal olarak aynı kalıyor (%98.5→%98.2); Pulse'ın kendi
gerçek boşluğu (~45px) tam bir hane için yine de dar kalıyor, bu yüzden
küçük bir regresyon kalıcı (%94.9→%90.6). İkisi de SpO2'nin kendi
orijinal "100"/"101" kenar-kırpma belirsizliğiyle (yukarıya bkz.) aynı
sınıfta kabul edilmiş bir ödünleşim - herhangi bir monitöre özel sabit
olmadan bu videonun GERÇEK piksel geometrisinin izin verdiği en iyi sonuç.

### Faz C: Ekran-Durumu Sınıflandırması (`core/screen_state_classifier.py`)

Önceki tasarımda görüntü-tabanlı bir VLM (Florence-2, `core/bootstrap_vlm.py`)
cold-mode'a her girişte tetiklenirdi - bu KALDIRILDI (bkz.
`docs/superpowers/specs/2026-07-31-phase-c-screen-state-rkllm-design.md`).
Yerine: VERIFY zaten her `verify_interval_sec` saniyede bir tam
`classify_frame` çalıştırıp kelime+rol verisi ürettiği için, bu veri
doğrudan metin-tabanlı küçük bir LLM'e (Qwen2.5-0.5B-Instruct, RKLLM ile
`.rkllm`'e dönüştürülmüş) verilir - görüntüye tekrar bakmaya gerek yok.

- **Tetikleme:** `ReferenceLossTracker`, referans kaybı ısrarla (varsayılan
  3 ardışık VERIFY döngüsü, `~verify_interval_sec * persistent_loss_cycles`)
  sürerse tetiklenir - per-frame ÇAĞRILMAZ.
- **Ucuz ön-filtre:** `chrome` listesi bilinen menü/trend kelimeleriyle
  baskınsa LLM'e hiç gidilmez, doğrudan `SETTINGS_MENU`/`TREND_GRAPH_VIEW`
  döner.
- **Kapalı kategori seti (güncelleme 2):** `NORMAL_MONITORING`,
  `SETTINGS_MENU`, `PAUSED`, `TREND_GRAPH_VIEW`, `UNKNOWN` - LLM bunun
  dışında bir şey üretemez, malformed çıktı sessizce `UNKNOWN`'a düşer.
  Hiçbir otomatik aksiyon tetiklemez, sadece bir `screen_mode_hint` sinyali.
  **Alarm şiddeti (`ALARM_HIGH`/`ALARM_LOW`) artık bu LLM'e SORULMUYOR** -
  `core/role_classifier/pattern_filter.py::detect_alarm_severity` tarafından
  tamamen deterministik olarak (OCR'ın kendisinden, "Tperi High"/"HR Lo" gibi
  metni doğrudan okuyup en yakın vital label'a eşleştirerek) tespit ediliyor,
  ilgili vital'in `status` alanına yazılıyor - LLM'e giden özet bu bilgiyi
  MASKELİYOR (`ALARM_HIGH`/`ALARM_LOW` → `"OK"`), LLM'in kafasını
  karıştırmasın diye. `detect_alarm_severity` monitörün alarm banner'ının
  gerçek metnini - tek taraflı (`"** Tperi High"`) veya İKİ taraflı
  sarmalanmış (`"** Tperi High **"`, ki bu ikincisi gerçek videoda
  görülen asıl şekil) - alfanümerik olmayan token'ları (nerede olursa
  olsun: baştaki, sondaki, aradaki `**`) tamamen ATARAK eşleştiriyor;
  herhangi bir monitöre özel sabit değil, genel bir kural.
- **TRACKING modunda alarm'ın korunması:** `detect_alarm_severity` SADECE
  `classify_frame` içinde (yani `full`/`verify` karelerinde) çalışıyor -
  `core/screen_tracker.py::read_tracking_frame` TRACKING karelerinde hiç
  rol sınıflandırması yapmıyor, her vital için `status=OK` sabit yazıyor.
  `VitalsPipeline` bunu bir alarm cache'iyle telafi ediyor:
  `_update_alarm_cache` her full/verify karede tespit edilen alarmı hatırlar
  (temizlenirse siler), `handle_tracking_frame` bu cache'i sonraki TRACKING
  karelerine uyguluyor - bir alarm en az bir sonraki `verify_interval_sec`
  boyunca (~5sn) GUI'de görünür kalıyor, her tracking karesinde `OK`'a
  geri düşmüyor (tasarım: `docs/superpowers/specs/2026-08-01-tracking-mode-
  alarm-persistence-design.md`).
- **PC/board ayrımı:** bu modüldeki gerçek LLM çağrısı enjekte edilebilir bir
  arayüz (`llm_call: Callable[[str], str]`) üzerinden yapılır - testler sahte
  bir çağrıyla çalışır. Gerçek RKLLM Runtime (C API) SADECE board'da (ARM/NPU)
  çalışabilir; PC/x86 tarafında sadece dönüşüm (rkllm-toolkit) çalıştırılabilir.
  Board-side entegrasyon `rk3576_deploy/`'un ayrı, gelecekteki bir işi.
- **GUI görünürlüğü:** aktif alarmlar (`detect_alarm_severity`) ve
  `screen_mode_hint` GUI'de sağ üst köşede ayrı bir panelle özetleniyor (bkz.
  yukarıdaki "Çalıştırma" bölümü, `core/annotate.py::draw_alarm_and_llm_panel`
  - tasarım: `docs/superpowers/specs/2026-08-01-alarm-llm-overlay-panel-design.md`).
- **Garanti ilk tetikleme (2026-08-03 düzeltmesi):** Yukarıdaki persistent-loss
  mekanizması TEK BAŞINA yetersizdi - stabil bir videoda referans hiç
  kaybolmayabilir, bu durumda LLM tüm run boyunca BİR KEZ bile çalışmaz
  (`screen_mode_hint` sonsuza dek `None`/`-` kalır). `pipeline.py`'ye artık her
  run'ın İLK VERIFY döngüsünde (kayıp olsun olmasın) bir kerelik garanti bir
  tetikleme eklendi - persistent-loss mekanizması aynen üzerine eklenerek
  korundu, kaldırılmadı. Tetiklendiğinde konsola
  `[screen_state_classifier] screen_mode_hint=...` yazılır (GUI panelinden
  bağımsız); `main.py`'nin her satırı da artık `screen_mode_hint=` alanını HER
  ZAMAN gösterir (boşsa `-`, GUI'de görünmese bile terminalden takip edilebilir).
  Persistent-loss eşiğini test için geçici düşürmek istersen: `--persistent-loss-cycles 1`.
- **İkinci bir backend seçeneği — Florence-2 VLM (2026-08-03):** `core/llm_
  engine.py`'nin (metin-tabanlı Qwen2.5-0.5B-Instruct) yanına, aynı `llm_call`
  arayüzünü uygulayan alternatif bir `core/vlm_engine.py::FlorenceVlmEngine`
  eklendi - Florence-2'nin en küçük checkpoint'i (`microsoft/Florence-2-base`).
  `main.py`'de `--screen-state-llm` ile `--screen-state-vlm` birbirini
  dışlıyor (argparse `mutually_exclusive_group` - ikisi birden verilirse
  hata), yani her run'da SADECE biri seçiliyor. **Önemli fark:** Florence-2
  serbest talimat takibi yapamıyor (sadece sabit görev token'ları var - bkz.
  ana projenin README'sindeki "VLM experiment" bölümü, bu özellik Florence-2
  ile bir kere denenip TAM OLARAK BU YÜZDEN terk edilmişti), bu yüzden
  `FlorenceVlmEngine` `system_prompt`/`user_prompt`'u YOK SAYIYOR, bunun
  yerine geçerli kareyi `<MORE_DETAILED_CAPTION>` görev token'ıyla
  betimliyor ve ortaya çıkan serbest metni anahtar-kelime eşlemesiyle
  (`_map_caption_to_category`) 5 kategoriden birine indirgiyor. Bu, metin-
  LLM'in skorlama garantisinden (çıktı HER ZAMAN 5 kategoriden biri) çok
  daha zayıf bir yaklaşım - gerçek görüntü üzerinde doğrulanmadı, deneysel/
  karşılaştırma amaçlı tutuluyor. Ayrıntılar için `core/vlm_engine.py`'nin
  kendi docstring'ine bakın. `core/pipeline.py`, enjekte edilen `llm_call`'ın
  bir `set_frame(frame)` metodu olup olmadığını (`hasattr`) kontrol ediyor -
  varsa (yalnızca `FlorenceVlmEngine`'de var), asıl `llm_call(...)` çağrısından
  hemen önce geçerli karenin bir KOPYASINI oraya veriyor; metin-tabanlı
  `TransformersLlmEngine`'de böyle bir metod olmadığı için hiç etkilenmiyor.

### Alarm modülü sağlamlaştırma — gerçek ekran görüntüleriyle (2026-08-03)

`detect_alarm_severity` gerçek çalışan sistemden alınan ekran görüntüleriyle
tek tek test edilerek üç ayrı, birbirinden bağımsız kök neden bulunup
düzeltildi (173 test, 12 yeni regresyon testi):

1. **İsimlendirilmiş durum alarmları** (ör. `"*** EXTREME BRADY"`) - ne vital
   adı ne de düz bir High/Low kelimesi içeriyor, durumun KLİNİK ADI kendi
   içinde hem vitali hem yönü ima ediyor. `config/vocabulary.yaml`'a yeni bir
   `alarm_condition_words` sözlüğü eklendi (`{vital: {HIGH/LOW: [durum
   isimleri]}}` - Brady/Tachy/Asystole/Desat/Apnea/Hiper-Hipotansiyon/
   Hiper-Hipotermi gibi, marka-nötr ve genişletilebilir); metin bu isimlerden
   biriyle (dekoratif işaretlerden arındırılmış) birebir eşleşirse doğrudan
   ilgili vitale bağlanıyor.
2. **Banner ile gerçek etiket arasındaki mesafe** - bazı monitörler banner'ı
   (`"** etCO2"` + `"Low"`) İKİ AYRI kutuya bölüyor, bunlar ekranın ÜST
   kısmında, gerçek vital etiketi ise ALT kısımdaki vitals satırında - aradaki
   mesafe normal label↔value eşleştirmesi için kalibre edilmiş
   `cluster_distance`'ın çok üzerinde. Çözüm: `"Low"` gibi tek başına duran bir
   şiddet kelimesi artık önce KENDİ banner şeridindeki (dikey örtüşmesi kendi
   yüksekliğinin en az yarısı olan) yakın metne bakıyor, sadece bu başarısız
   olursa eski `label_boxes` geometri aramasına düşüyor. İlk denemede bir
   gerileme de bulundu ve düzeltildi: banner şeridi vitals satırındaki gerçek
   HR etiketinin hemen ÜSTÜNDE olduğundan basit bir dikey-merkez-mesafesi
   testi HR'ı yanlışlıkla "aynı satır" sayıyordu; nihai test dikey ARALIĞIN
   ÖRTÜŞME ORANINA bakıyor, salt mesafeye değil.
3. **Parantez içinde açıkça belirtilen vital** (ör. `"*** BRADY (Pulse)"`) -
   1. maddedeki örtük durumdan farklı olarak vital burada TAHMİN EDİLMİYOR,
   doğrudan parantezden okunuyor (`_match_condition_with_explicit_vital`):
   parantez içi `canonical_labels.normalize_label` ile vitale, parantez öncesi
   durum kelimesi ise vitalden bağımsız bir aramayla şiddete çözülüyor - daha
   da güvenilir, çünkü hiçbir şey tahmin edilmiyor.

Üçü de gerçek ekran görüntüleri üzerinde uçtan uca (OCR → sınıflandırma →
alarm durumu) doğrulandı. **Bu modül artık dondurulmuştur** - kullanıcı kararı
gereği başka bir düzeltme planlanmıyor.

### Ekran-durumu LLM sağlamlaştırma — kök neden analizi (2026-08-03)

Faz C'nin `core/llm_engine.py` (PC-tarafı gerçek Qwen2.5-0.5B-Instruct
backend'i) gerçek video testinde HİÇBİR ZAMAN anlamlı bir sonuç üretmediği
fark edildi; sırayla dört kök neden bulunup düzeltildi:

1. **Garanti olmayan tetikleme** - yukarıdaki "garanti ilk tetikleme" notuna
   bkz.
2. **Serbest üretimin talimatı takip etmemesi** - `model.generate()` gerçek
   testte `"Tek Kelime: STOP"` gibi 5 kategoriden hiçbirine uymayan çıktılar
   üretti, `parse_llm_output` bu yüzden HER ZAMAN sessizce `UNKNOWN`'a
   düşüyordu. Çözüm: serbest üretim yerine, modelin her 5 kategori string'ini
   üretme log-olabilirliğini (`_score_completion`) doğrudan skorlayıp en
   yükseği seçmek - çıktı artık HER ZAMAN 5 kategoriden biri.
3. **Bağlamdan bağımsız skorlama** - saf skorlama tek başına yetersizdi, 4
   farklı gerçek senaryoda model HER SEFERİNDE aynı kategoriyi seçiyordu (ham
   skorlar bağlamdan çok kategori string'inin kendi "yaygınlığına" göre
   baskınlaşıyordu). Çözüm: few-shot örnekler (`screen_state_classifier.
   FEW_SHOT_EXAMPLES` - her kategori için bir örnek) + PMI-tipi kalibrasyon
   (her kategorinin skorundan, aynı kategorinin İÇERİKSİZ bir promptaki temel
   skoru çıkarılıyor - "Calibrate Before Use", Zhao vd. 2021). Bu ikisi
   birlikte 4/4 tutulan (held-out) sentetik senaryoda doğru sonuç verdi.
4. **Yanlış sinyale güvenme (gerçek videoda bulundu)** - Anesthesia Scenario
   videosunda 5/8 vital gerçekten aktif okunurken LLM `SETTINGS_MENU` dedi;
   kök neden bu monitörün `"Setup"/"Trends"/"Alarms"` gibi TÜM gezinme
   butonlarını HER ZAMAN (o menü açık olmasa bile) göstermesiydi - few-shot
   örnekleri bu kelimeleri yanlışlıkla güçlü bir SETTINGS_MENU işareti olarak
   öğretmişti. Çözüm, alarm şiddetiyle AYNI ilkeye dayanıyor: OCR'ın zaten
   KESİN cevapladığı bir soruyu LLM'e sormamak. `cheap_prefilter`'a, chrome
   kelimelerine bakmadan ÖNCE çalışan yeni bir kural eklendi - vitallerin
   YARISINDAN FAZLASI aktifse LLM'e hiç gidilmeden doğrudan
   `NORMAL_MONITORING` dönüyor.

**Denenip GERİ ALINAN bir prompt değişikliği:** Sistem promptuna
`chrome_words`'ün kalıcı buton isimleri olabileceğini açıklayan bir cümle
eklenmesi denendi - gerçek modelle test edildiğinde bu cümlenin ÖNCEDEN DOĞRU
bir senaryoyu (4/4 vital aktif) YANLIŞ biçimde `PAUSED`'a çevirdiği (net bir
gerileme) kanıtlandı ve cümle geri alındı; yalnızca somut bir few-shot örneği
(yoğun menü kelimeleri + aktif vitaller karışıklığını gösteren) kalıcı olarak
tutuldu. Ders: küçük (0.5B) bir modelde soyut talimatların etkisi
öngörülemez olabilir, somut örnekler daha güvenilir - her prompt değişikliği
gerçek modelle ÖLÇÜLEREK doğrulanmalı, "mantıklı görünüyor" varsayımıyla değil.

### Bilinen sonraki adımlar (bu Faz B geçişinde yapılmadı)

- Pulse'ın kalan küçük regresyonu (%94.9→%90.6, yukarıya bkz. "SpO2'nin
  çöken value doğruluğu" notu) kabul edilmiş bir ödünleşim - gerçek
  monitör geometrisinin izin verdiği kadarı yapıldı, daha fazlası için
  monitöre özel bir sabit gerekirdi.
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
