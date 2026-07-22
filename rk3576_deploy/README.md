# RK3576 Board Deploy Paketi

Bu klasör, RK3576 kartına atıp orada deneyeceğin her şeyi içeriyor. WSL'de dönüştürülen
modeller ve gerçek monitör videosuyla test edilmiş HSV+OCR script'i burada.

Ana projedeki (`../`) HSV renk maskeleme, ROI Merge (label/value eşleştirme) ve detaylı
profiling mantığı bu klasöre de taşındı - model preprocessing/postprocessing'e
(`pp_ocr_pre_post.py`) ve motor sınıflarına (`engines.py`) hiç dokunulmadan, sadece
HSV/ROI-Merge/profiling katmanında.

## İçerik

| Dosya | Ne işe yarar |
|---|---|
| `models/det_pp_en.rknn` | Detection modeli (`en_PP-OCRv3_det_infer` - PC'nin `lang="en"` ile kullandığı AYNI checkpoint, PaddleOCR'da "en" için v4 detection modeli yayınlanmadığı için v3, FP16, sabit 1×3×960×960 giriş) - kendi `model_conversion/paddle_to_onnx.py`+`onnx_to_rknn.py` zincirimizle export edildi, Paddle-native ile karşılaştırıldığında max fark 7.8e-5 (bkz. "2026-07-22" değişiklik geçmişi) |
| `models/rec_pp_en.rknn` | Recognition modeli (`en_PP-OCRv4_rec_infer` - PC ile AYNI checkpoint, FP16, sabit **1**×3×48×320 giriş - batch=1, "önce doğruluk" fazı gereği). **Kaynak: `deepghs/paddleocr` HuggingFace reposundaki hazır `.onnx`** (`rec/en_PP-OCRv4_rec/model.onnx`), kendi `paddle2onnx` export'umuz DEĞİL - bkz. "2026-07-22" değişiklik geçmişi: kendi export'umuzda gerçek, kaynağı tam tespit edilemeyen bir sayısal sapma vardı (Paddle-native ile karşılaştırıldığında bazı karakterlerde güven skoru 0.99→0.5 civarına düşüyordu), bu hazır model ise Paddle-native ile 1.14e-5 farkla (makine hassasiyetinde) eşleşiyor |
| `models/en_dict.txt` | Recognition karakter sözlüğü (CTC decode için gerekli - PaddleOCR'ın kendi `ppocr/utils/en_dict.txt`'i, `rec_pp_en.rknn` ile AYNI checkpoint'in sözlüğü - `deepghs/paddleocr`'ın kendi `dict.txt`'i ile bayt-bayt özdeş olduğu doğrulandı; `load_char_dict()` PaddleOCR'ın `use_space_char=True` davranışını taklit edip sona bir boşluk karakteri ekler, bkz. `infer_hsv_onnx_video.py`) |
| `pp_ocr_pre_post.py` | Preprocessing/postprocessing fonksiyonları (export sırasında kullanılanla BİREBİR aynı olmalı — değiştirme) |
| `hsv_mask.py` | HSV renk maskeleme (ana projenin `color_masks.py`'siyle aynı eşikler: green/yellow/white/red) |
| `roi_merge.py` | Label/value eşleştirme + konumsal kümeleme (ana projenin `roi_merge.py`'siyle birebir aynı mantık) - detection'ın bulduğu ~50-60 kutuyu recognition'a gitmeden önce ~5-15'e indirger |
| `profiler.py` | Ana projedeki `profiler.py` ile birebir aynı (`FrameProfiler`) - değişiklik yok |
| `engines.py` | Motor sınıfları — `OnnxEngine` / `RknnSimEngine` / `BoardEngine` (`build_engine()` ile seçilir) |
| `infer_hsv_onnx_video.py` | Giriş noktası — CLI + video döngüsü, yukarıdaki modülleri birleştirir |
| `MH Vitals.mp4` | Ana projedeki sample video'nun bir kopyası (MD5 doğrulandı - birebir aynı dosya) - `ground_truth.csv` bu videoya göre hazırlandı |
| `ground_truth.csv` | **(2026-07-21 güncellendi)** `../benchmark/ground_truth_manual.csv` ile BİREBİR AYNI dosya - saniyede bir, görsel olarak elle doğrulanmış 7 alan (`NBP/Pulse/awRR/etCO2/SpO2/HR/Tperi`, `NBP` tek `"141/85 (104)"` string'i). Eski 10-saniyede-bir örneklenen, `imCO2`/`NBP_sys`/`NBP_dia`/`NBP_map` içeren 9 alanlık sürümün yerini aldı |
| `compare_utils.py` | **(2026-07-21 güncellendi)** `../benchmark/value_metrics.py` ile BİREBİR AYNI mantık (Correct/Wrong/Missed/FalsePositive, Accuracy/MissRate/FPRate) - artık bulanık (difflib) etiket eşlemesine gerek yok, çünkü `vitals` sözlüğü zaten canonical alan adıyla aranıyor (ana projenin `ocr_backend/paddle_backend.py`'siyle aynı yaklaşım) |
| `benchmark_board.py` | `infer_hsv_onnx_video.py`'yi yukarıdaki `ground_truth.csv`'ye karşı çalıştırıp `compare_utils.py` ile doğruluk raporu üretir - artık `../benchmark/value_benchmark.py` ile birebir aynı metodoloji ve metrikler, PC ve kart sonuçları doğrudan karşılaştırılabilir |

## HSV renk maskeleme + ROI Merge (label/value)

Ana projedeki (`../README.md`'de detaylı anlatılan) mantığın birebir aynısı:

1. `hsv_mask.build_all_masks`/`build_combined_mask` — green/yellow/white/red kanalları
   (gray kaldırıldı), white ve red hue-wrap nedeniyle iki aralığın OR'u.
2. `roi_merge.group_rois_by_color` — her kutunun rengini, kutunun TÜM bölgesi üzerinden
   çoğunluk oyuyla belirler; ayrıca doluluk oranı (`fill_ratio`) düşükse (dalga formu
   çizgisi gibi ince/sahte kutular) kutuyu tamamen eler.
3. `roi_merge._cluster_by_proximity` — TEK bir renk (örn. beyaz) ayni anda birbiriyle
   alakasız birden fazla alanı kapsayabiliyor (`Tperi` etiketi, `etCO2` etiket+değer,
   `awRR` etiket+değer, CO2 dalga formunun eksen sayıları, footer butonları - hepsi
   beyaz). Bir sonraki adımın (alan sıçraması) TÜM renk grubu üzerinde tek seferde
   çalışması gerçek görüntüde bazı alanları (örn. `etCO2`/`awRR`) tamamen kaybettiriyordu
   - bu yüzden alan sıçraması çalışmadan ÖNCE, aynı renkteki kutular merkez-merkez
   mesafesi `DEFAULT_CLUSTER_DISTANCE` (220px) içindeyse aynı kümeye (geçişli olarak)
   toplanır; sonraki adım her kümeyi ayrı ayrı işler.
4. `roi_merge.classify_value_label_rois` — bir kümede kutuları alana göre sıralayıp
   en büyük ORANSAL sıçramayı bulur; sıçramanın altı label, üstü value adayı.
5. `roi_merge.match_labels_with_values` — her label'ı en yakın (Öklid mesafesi) value ile
   eşleştirir, greedy + bire-bir.
6. `roi_merge.prepare_ocr_rois` — yukarıdakileri birleştirir; bir kümede HİÇ value
   bulunamazsa (detector zaten label+value'yu TEK kutuda birleştirmişse, örn. NIBP'nin
   "Sys.122/80"si) o kümenin kutuları "passthrough" olarak tek tek tanınır (elenmez, sadece
   {label: value} sözlüğüne giremezler).

Sadece eşleşen çiftler + passthrough kutuları `rec_preprocess`/`run_rec`/`ctc_greedy_decode`'a
gönderilir - geri kalan her şey (eşleşmeyen alarm limitleri, dalga formu gürültüsü) hiç
tanınmadan elenir. Her karede `Vitals: {'HR': '78', 'SpO2': '99', ...}` satırı yazdırılır
(`--profile` bayrağından bağımsız, her zaman).

**Senkronize edildi (2026-07-21):** ana projedeki `roi_merge.py`'ye PC/PaddleOCR üzerinde gerçek
footage'a karşı bulunup düzeltilen tüm kök-sebep hataları buraya da taşındı - `EXCLUDED_REGIONS`
statik dışlama bölgeleri (imCO2 etiketi, footer buton çubuğu, Pleth/1mV etiketleri, alarm-limit
başlıkları, NBP geçmiş satırları, Tperi'nin parlayan üst alarm-limit sayısı), kutuyu kendi renginin
piksellerine göre sıkılaştıran `_tight_bbox_for_color`, etiket/değer taraflarındaki gürültü
karakterlerini temizleyen `_normalize_label_text`/`_normalize_value_text`, NBP okumasını
`clean_nbp_text`/`extract_nbp_reading` ile birleştiren mantık, ve eşleşmeyen kutuları artık
düşürmeyen (`passthrough`) davranış - hepsi `infer_hsv_onnx_video.py`'ye de işlendi. `pp_ocr_pre_post.py`'
deki `DB_UNCLIP_RATIO` da PC'nin `det_db_unclip_ratio` bulgusuyla (1.5 → 3.0) hizalandı - bu, model
yapısına değil DB post-processing'in kendi (pyclipper unclip) parametresine ait, bkz. o sabitin
yorumu. **Önemli:** bu makinede ne `onnxruntime` ne `rknnlite`/`rknn-toolkit2` kurulu olduğu için bu
port GERÇEK KARTTA/SİMÜLATÖRDE ÇALIŞTIRILARAK DOĞRULANAMADI - sadece mantık, gerçek PC tarafının
tespit ettiği kutu koordinatlarıyla (aynı video, aynı `roi_merge.py` girdileri) çapraz kontrol
edildi ve PC ile birebir aynı çıktıyı verdiği doğrulandı. Kartta/WSL simülatöründe
`benchmark_board.py` ile gerçek çalıştırma testi hâlâ gerekiyor.

## Detaylı profiling

`--profile` verilirse ana projedeki `main.py` ile birebir aynı detayda rapor yazdırılır:
her aşama (`HSV Color Mask + Combine`, `Detection Preprocess/Inference/Postprocess`,
`ROI Merge`, `Crop Text Regions`, `Recognition Preprocess/Inference/Decode`,
`OCR Result Merge`, `Visualization`) + çıkışta özet tablo. Bu script kırpmaları TEK TEK
işlediği için (PaddleOCR'ın aksine batch yapmıyor), `Recognition Inference`/`Decode`
burada GERÇEKTEN ROI-başına — ana projede (PaddleOCR batch yaptığı için) bunlar batch
toplamı olarak raporlanmak zorundaydı.

`--profile` verilmese bile `Vitals: {...}` satırı her karede yazdırılır - profiling'den
bağımsız.

## rec.rknn artık sabit batch=1 (2026-07-22'de batch=8'den geri alındı)

`REC_BATCH_SIZE` (`infer_hsv_onnx_video.py`) ve `REC_BATCH_SIZE_DEFAULT` (`engines.py`)
artık **1** - "önce doğruluk, sonra performans" fazı gereği, ROI'ler recognition'a
TEK TEK gönderiliyor, batch YOK. `recognize_batched()` fonksiyonu değişmedi - batch=1
ile doğal olarak tek-tek-işleme'ye dönüşüyor, ayrı bir kod yolu eklenmedi.
`../model_conversion/paddle_to_onnx.py`/`onnx_to_rknn.py`'nin `--rec-batch` parametresi
hâlâ var (performans fazında tekrar kullanılacak) ama varsayılanı artık 1.

```bash
pip install opencv-python numpy   # ekran yoksa: opencv-python-headless
# rknn-toolkit-lite2 karta özel kurulur (Rockchip'in kendi imajında genelde hazır gelir;
# gelmiyorsa Rockchip'in RK3576 için sağladığı rknnlite wheel'i kurulmalı)
```

## Çalıştırma

```bash
python3 infer_hsv_onnx_video.py --engine board \
    --video 0 \
    --det-model ./models/det_pp_en.rknn --rec-model ./models/rec_pp_en.rknn \
    --char-dict ./models/en_dict.txt \
    --no-display
```

- `--video 0` → USB/CSI kamera; video dosyası yolu da verilebilir.
- `--no-display` → ekran/GUI yoksa (SBC headless); ekran varsa kaldırıp `q` ile çıkış, `space` ile duraklat, `1-5` ile renk kanalı aç/kapa kullanabilirsin.
- `--save output.mp4` → sonucu dosyaya kaydetmek istersen.

## Düzeltme geçmişi (2026-07-16)

İlk denemede sonuçlar kötüydü. Neden: `RKNN.inference()`'ın `data_format` parametresi
verilmediğinde varsayılan `'nhwc'` (kurulu `rknn-toolkit2` paketinin kendi docstring'inde
doğrulandı), ama `pp_ocr_pre_post.py` tensörleri her zaman **NCHW** üretiyor. RKNN bu
uyuşmazlığı hata vermeden sessizce yanlış yorumluyordu (eleman sayısı aynı olduğu için
shape kontrolü geçiyor, ama eksen anlamı karışıyor). `infer_hsv_onnx_video.py` içindeki
tüm `.inference()` çağrılarına artık `data_format="nchw"` veriliyor — WSL'de RKNN
simulator üzerinden gerçek monitör görüntüsüyle test edildi, ONNX referansıyla
neredeyse birebir aynı sonucu verdi (78 kutu, `HR`/`SpO2`/`etCO2`/`NBP`/`Pulse` vb.
doğru okundu). Kartta tekrar denerken bu güncel dosyayı kullan.

## Düzeltme geçmişi (2026-07-20)

- **Model checkpoint'i İngilizceye (en) çevrildi:** `det.rknn`/`rec.rknn` artık Multilingual/Latin
  değil, PC'nin `lang="en"` ile gerçekte kullandığı checkpoint'lerden (`en_PP-OCRv3_det_infer`,
  `en_PP-OCRv4_rec_infer`) export ediliyor - bkz. yukarıdaki "İçerik" tablosu.
- **Recognition batch=8:** `rec.rknn` artık sabit `8×3×48×320` giriş şekliyle export ediliyor,
  runtime (`infer_hsv_onnx_video.py`/`engines.py`) buna göre güncellendi - bkz. yukarıdaki bölüm.
- **`roi_merge.py`'ye konumsal kümeleme eklendi** (`_cluster_by_proximity`) - gerçek görüntüde
  bir renk grubunun (özellikle beyaz: `Tperi`, `etCO2`, `awRR`, CO2 dalga formu eksen sayıları
  hepsi aynı anda) tek bir global alan-sıçramasıyla bölünmesi bazı alanları (`etCO2`/`awRR`)
  tamamen kaybettiriyordu - ana projedeki `README.md`'nin "Label/value matching" bölümünde detaylı
  anlatılıyor. 664 satırlık ground truth benchmark'ta doğrulandı: %51.6 → %54.2, gerileme yok.

## Düzeltme geçmişi (2026-07-22) - batch=1'e dönüş + tam doğrulama zinciri + rec model kaynağı değişti

Bu port'un ilk kez gerçek sayısal doğrulamadan geçtiği tur. Önceki sürümler
(2026-07-16/20) mantığı PC'nin kendi tespit ettiği kutu koordinatlarıyla çapraz
kontrol etmişti ama **hiçbir zaman Paddle-native çıktıyla veya ONNX Runtime/RKNN
simulator ile sayısal olarak karşılaştırılmamıştı** (o zaman bu makinede ne
`onnxruntime` ne `rknn-toolkit2` kuruluydu). Bu turda WSL `rk3576` distro'sunda iki
conda env (`paddle_export`: paddlepaddle+paddle2onnx+onnxruntime, `rknn`:
rknn-toolkit2+onnxruntime) üzerinden tam zincir doğrulandı.

**1) Batch=8 → batch=1'e geri alındı** - "önce doğruluk, sonra performans" fazı
gereği (bkz. yukarıdaki bölüm).

**2) `model_conversion/paddle_to_onnx.py`'a `onnxslim` adımı eklendi** - `paddle2onnx`'in
ham export'u (hem batch=1 hem eski batch=8 sürümünde) ONNX Runtime'ın **hiç
yükleyemediği** bozuk bir grafik üretiyordu (`Concat` node'unda rank uyuşmazlığı -
bir reshape-hedefi hesaplama alt-grafiğinde kaçırılmış bir `Unsqueeze`). `rknn-toolkit2`'nin
kendi ONNX parser'ı buna toleranslıydı, bu yüzden şimdiye kadar fark edilmemişti.
`onnxslim` bu bozuk alt-grafiği sabit girdilerden yeniden hesaplayıp temizliyor -
artık her iki araçla da (onnxruntime + rknn-toolkit2) yüklenebilir dosyalar üretiliyor.

**3) `hsv_mask.py`'ye eksik olan maske-stabilizasyon adımı eklendi** - ana projenin
`color_masks.py::_MASK_STABILIZE_KERNEL` + morfolojik CLOSE adımı bu klasörün
`hsv_mask.py`'sinde HİÇ yoktu (README'nin önceki "birebir aynı" iddiasının aksine).
Bu, ince karakterlerin (küçük harfler, "Pulse" gibi etiketler) anti-aliasing kenar
piksellerinin kareden kareye maskeye girip çıkmasına yol açıyordu - "Pulse" etiketi
tutarlı biçimde "Pu se" gibi bozuk okunuyordu. Düzeltme sonrası awRR %72→%83.5,
Tperi %81.5→%84.1 doğruluğa çıktı (tek video benchmark run'ı, aşağıdaki tabloya bkz).

**4) `rec_pp_en.rknn`'in kaynağı değişti - kendi `paddle2onnx` export'umuz yerine
`deepghs/paddleocr` (HuggingFace) reposundaki hazır `.onnx` kullanılıyor.** Kendi
export'umuzda (opset 11/13/16/17/18 hepsi denendi, `--optimize_tool`/`--enable_dist_prim_all`
denendi, LayerNorm epsilon'ları kontrol edildi - hiçbiri açıklamadı) Paddle-native
çıktıyla karşılaştırıldığında GERÇEK, tekrarlanabilir bir sayısal sapma vardı: bazı
karakterlerin güven skoru 0.99'dan 0.5 civarına düşüyordu (57 kutudan 19'unda metin
uyuşmazlığı, frame 300 örneğinde). `deepghs/paddleocr`'ın `rec/en_PP-OCRv4_rec/model.onnx`'i
(AYNI checkpoint, AYNI karakter sözlüğü - bayt-bayt doğrulandı) ise Paddle-native ile
**57/57 kutuda birebir aynı metni, max fark 1.14e-05 (makine hassasiyetinde)** üretiyor.
Kök neden tam olarak izole edilemedi (muhtemelen `paddle2onnx`'in bu spesifik SVTR
mimarisini export ederken kaçırdığı bir semantik detay - örn. swish/hard-swish
karışıklığı şüpheli ama kapalı-kaynak `paddle2onnx` ikili dosyasında doğrulanamadı),
ama pratik çözüm (farklı export kaynağı kullanmak) doğrulandı. `engines.py`'nin
`RknnSimEngine`'inde bu modelin dinamik giriş boyutları (`p2o.DynamicDimension.*`)
için `load_onnx`'a `inputs=["x"]` parametresi eklendi (kendi export'umuz sabit
boyutluydu, buna ihtiyaç duymuyordu).

**Doğrulama zinciri sonuçları (frame 300, 57 kutu):**

| Karşılaştırma | Sonuç |
|---|---|
| Detection: Paddle-native vs ONNX | max fark 7.8e-05 |
| Recognition (deepghs): Paddle-native vs ONNX | 57/57 metin eşleşti, max fark 1.14e-05 |
| Recognition (deepghs): ONNX vs RKNN-sim (FP16) | 57/57 metin eşleşti |
| Detection kutu koordinatları: Paddle-native vs ONNX | 31/31 kutu piksel-piksel özdeş (frame t=15) |

**Tam video benchmark sonuçları (664 kare, `ground_truth.csv`'ye karşı, `--engine rknn-sim`):**

| Alan | PC baseline (`../benchmark/value_report.csv`) | RK3576 port (bu tur) |
|---|---|---|
| NBP | 97.6% | **97.6%** (birebir aynı) |
| Pulse | 75.2% | **92.2%** (PC'den iyi) |
| etCO2 | 53.7% | **79.7%** (PC'den iyi) |
| awRR | 98.5% | 86.9% |
| Tperi | 93.4% | 84.5% |
| HR | 73.1% | 48.0% (bilinen sorun, aşağıya bkz) |
| SpO2 | 90.2% | 0.0% (bilinen sorun, aşağıya bkz) |

**Bilinen, ÇÖZÜLMEMİŞ iki sorun (model dönüşümüyle İLGİSİZ, ikisi de tespit
(detection) kararsızlığından kaynaklanıyor, letterbox preprocessing'e bağlı olabilir):**

- **SpO2 (%0):** Etiket her zaman "SpO" + ayrı bir "2" kutusuna bölünüyor (Paddle-native
  ile BİLE, yani recognition modeliyle ilgisi yok) - `roi_merge` bu ikisini tek etikette
  birleştirmiyor, `compare_utils.py` tam string eşleşmesi arıyor, hiçbir zaman "SpO2"
  bulamıyor. PC'nin kendi benchmark'ında da SpO2 %100 değil (%90.2) - orada da bir miktar
  görülüyor ama bu kadar mutlak (0/661) değil.
- **HR (%48 vs PC %73):** Bazı karelerde (test edilen ~13 örnek karenin ~3'ünde) detector
  HR için HİÇBİR kutu üretmiyor (ne etiket ne değer) - Paddle-native ile ONNX arasında BİREBİR
  aynı davranış (yani model sapması değil), sadece belirli karelerde tespit tamamen kayboluyor.
  Ana projenin kendi `DEFAULT_DET_DB_UNCLIP_RATIO` notunda anlatılan "HR kutusunun kare-kare
  DB-olasılık kararsızlığı" ile aynı kategori (zaten 1.5→3.0 düzeltmesi burada da uygulanmış
  durumda), ama bu pipeline'ın kendi letterbox/960×960 tespit davranışında hâlâ mevcut.
  `DB_BOX_THRESH`/`DB_UNCLIP_RATIO`'yu bu pipeline'ın kendi footage'ına göre ölçerek yeniden
  ayarlamak gerekebilir (ana projenin Tperi için yaptığı gibi - dikkat: o ayarlama HR'yi
  düzeltirken Tperi'yi bozabilir, tek kare değil TAM VİDEO üzerinde ölçülmesi şart) - bu turda
  denenmedi, sonraki bir tur için açık bırakıldı.

## Dikkat edilmesi gerekenler

- **`--engine board` seçilmeli** — `onnx` ve `rknn-sim` modları sadece WSL/PC tarafında simülasyon için, kartta çalışmaz (rknn-toolkit2 yok, sadece rknn-toolkit-lite2/`rknnlite` var).
- Modeller **quantize edilmemiş (FP16)** — INT8 kalibrasyonu yapılmadı, bu yüzden ek bir kalibrasyon seti/dataset.txt gerekmiyor.
- `pp_ocr_pre_post.py`'nin preprocessing SAYILARI (letterbox 960×960, mean/std, resize oranları) export sırasında kullanılanla birebir aynı kalmalı.
- HSV renk eşikleri (green/yellow/white/red) script içinde ana projenin `color_masks.py` ile aynı sabit değerler — monitörün gerçek renkleri farklıysa `../hsv-find.py` ile yeniden ayarlanabilir.
- `roi_merge.py`'deki `DEFAULT_VALUE_AREA_RATIO`/`DEFAULT_MAX_MATCH_DISTANCE`/`DEFAULT_MIN_FILL_RATIO`/`DEFAULT_CLUSTER_DISTANCE` da HSV eşikleri gibi sezgisel varsayılanlar — farklı bir monitör yerleşiminde eşleşmeler yanlış görünüyorsa yeniden ayarlanması gerekebilir (bkz. ana projedeki `roi_merge.py`'nin aynı notu).
- `REC_BATCH_SIZE` (`infer_hsv_onnx_video.py`) modelin gerçek export batch boyutuyla (`--rec-batch`) BİREBİR aynı olmalı, aksi halde RKNN shape hatası verir.
