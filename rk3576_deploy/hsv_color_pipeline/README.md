# RK3576 Board Deploy Paketi

Bu klasör, RK3576 kartına atıp orada deneyeceğin her şeyi içeriyor. WSL'de dönüştürülen
modeller ve gerçek monitör videosuyla test edilmiş HSV+OCR script'i burada.

**2026-08-03 klasör düzeni (PC tarafındaki `hsv_color_pipeline/` ile aynı mantık):** dosya
sayısı fazlalaşınca, kod içerikleri/RKNN preprocessing mantığı DEĞİŞTİRİLMEDEN, sadece
konumları düzenlendi:

```
hsv_color_pipeline/
├── infer_hsv_onnx_video.py   # giris noktasi - hem CLI hem de benchmark/*.py'nin import ettigi paylasilan modul, bu yuzden UST seviyede kaldi
├── models/                    # det_pp_en.rknn / rec_pp_en.rknn / en_dict.txt (degismedi)
├── core/                      # engines.py, pp_ocr_pre_post.py, hsv_mask.py, roi_merge.py, profiler.py, screen_tracker.py
├── tests/                     # test_screen_tracker.py
└── benchmark/                 # benchmark_board.py, label_benchmark_board.py, perf_benchmark_board.py,
    ├── metrics/                #   compare_utils.py, label_metrics.py, ground_truth.csv, "MH Vitals.mp4", vs.
```

Asagidaki tablodaki/komutlardaki dosya adlari bu yeni konumlara gore okunmali (`core/...`,
`benchmark/...`) - dosyalarin KENDI ICERIGI (preprocessing sayilari, RKNN cagrilari,
HSV/ROI Merge mantigi) bu tasimada HIC degismedi, sadece hangi klasorde durduklari.

Ana projedeki (`../`) HSV renk maskeleme, ROI Merge (label/value eşleştirme) ve detaylı
profiling mantığı bu klasöre de taşındı. **2026-07-22 güncellemesi:** `pp_ocr_pre_post.py`
ve `engines.py` artık "hiç dokunulmayan" dosyalar değil - performans fazında ikisi de
(NHWC tensor düzeni, detection canvas boyutu, recognition batch boyutu, NPU core_mask,
pipeline parallelism) dikkatle, her adımda WSL'de sayısal doğrulanarak değiştirildi;
HSV/ROI Merge/OCR-sonuç-birleştirme ALGORİTMALARI hiç değişmedi (sadece bu iki dosyanın
tensor-düzeni/runtime/threading tarafı) - detaylar için aşağıdaki değişiklik geçmişi
bölümlerine bakın.

## İçerik

| Dosya | Ne işe yarar |
|---|---|
| `models/det_pp_en.rknn` | Detection modeli (`en_PP-OCRv3_det_infer` - PC'nin `lang="en"` ile kullandığı AYNI checkpoint, PaddleOCR'da "en" için v4 detection modeli yayınlanmadığı için v3, FP16, sabit **1×3×544×960** giriş - 2026-07-22 performans fazında 960×960'dan küçültüldü, letterbox israfını azaltmak için, bkz. aşağıdaki "performans fazı" değişiklik geçmişi) - kendi `model_conversion/paddle_to_onnx.py`+`onnx_to_rknn.py` zincirimizle export edildi, Paddle-native ile karşılaştırıldığında max fark 5.05e-5 |
| `models/rec_pp_en.rknn` | Recognition modeli (`en_PP-OCRv4_rec_infer` - PC ile AYNI checkpoint, FP16, sabit **8**×3×48×320 giriş - batch=8, performans fazında geri alındı). **Kaynak: `deepghs/paddleocr` HuggingFace reposundaki hazır `.onnx`** (`rec/en_PP-OCRv4_rec/model.onnx`), kendi `paddle2onnx` export'umuz DEĞİL - bkz. "2026-07-22" değişiklik geçmişi: kendi export'umuzda gerçek, kaynağı tam tespit edilemeyen bir sayısal sapma vardı (Paddle-native ile karşılaştırıldığında bazı karakterlerde güven skoru 0.99→0.5 civarına düşüyordu), bu hazır model ise Paddle-native ile 1.14e-5 farkla (makine hassasiyetinde) eşleşiyor - batch=8'e yeniden export edildikten sonra da 57/57 kutuda birebir aynı metni üretmeye devam ettiği doğrulandı |
| `models/en_dict.txt` | Recognition karakter sözlüğü (CTC decode için gerekli - PaddleOCR'ın kendi `ppocr/utils/en_dict.txt`'i, `rec_pp_en.rknn` ile AYNI checkpoint'in sözlüğü - `deepghs/paddleocr`'ın kendi `dict.txt`'i ile bayt-bayt özdeş olduğu doğrulandı; `load_char_dict()` PaddleOCR'ın `use_space_char=True` davranışını taklit edip sona bir boşluk karakteri ekler, bkz. `infer_hsv_onnx_video.py`) |
| `pp_ocr_pre_post.py` | Preprocessing/postprocessing fonksiyonları - SAYISAL mantık (resize oranları, DB eşikleri, normalize formülü) export sırasında kullanılanla BİREBİR aynı olmalı. 2026-07-22'de tensor DÜZENİ (NCHW→NHWC), `DET_INPUT_SHAPE` (960×960→544×960) ve bellek-tekrar-kullanım optimizasyonları eklendi - her biri WSL'de sayısal doğrulandı, bkz. aşağıdaki değişiklik geçmişi |
| `hsv_mask.py` | HSV renk maskeleme (ana projenin `color_masks.py`'siyle aynı eşikler: green/yellow/white/red). 2026-07-22'de eksik olan maske-stabilizasyon (morfolojik close) adımı eklendi - bkz. değişiklik geçmişi |
| `roi_merge.py` | Label/value eşleştirme + konumsal kümeleme (ana projenin `roi_merge.py`'siyle birebir aynı mantık) - detection'ın bulduğu ~50-60 kutuyu recognition'a gitmeden önce ~5-15'e indirger |
| `profiler.py` | Ana projedeki `profiler.py` ile birebir aynı (`FrameProfiler`) - değişiklik yok. `infer_hsv_onnx_video.py` artık bunun İKİ AYRI örneğini kullanıyor (üretici/tüketici thread'leri için, bkz. pipeline parallelism değişiklik geçmişi) |
| `engines.py` | Motor sınıfları — `OnnxEngine` / `RknnSimEngine` / `BoardEngine` (`build_engine()` ile seçilir). 2026-07-22'de `data_format="nhwc"`, batch=8, ve genişletilmiş `core_mask` desteği eklendi - bkz. değişiklik geçmişi |
| `infer_hsv_onnx_video.py` | Giriş noktası — CLI + video döngüsü, yukarıdaki modülleri birleştirir. 2026-07-22'de `process_frame()` `detect_and_crop()`+`recognize_and_merge()`'e bölündü, `main()` artık Detection/Recognition için ayrı thread'ler kullanıyor (pipeline parallelism) - bkz. değişiklik geçmişi. `benchmark_board.py` bundan ETKİLENMEDİ |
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

## rec.rknn artık sabit batch=8 (performans fazında geri alındı)

`REC_BATCH_SIZE` (`infer_hsv_onnx_video.py`) ve `REC_BATCH_SIZE_DEFAULT` (`engines.py`)
artık **8** - "önce doğruluk" fazı (batch=1) doğrulandıktan sonra performans fazında
geri alındı (bkz. aşağıdaki "Düzeltme geçmişi (2026-07-22, performans fazı)"). ROI'ler
8'lik sabit parçalara bölünüp recognition'a öyle gönderiliyor; 8'e tam bölünmeyen son
parça sıfır-dolgu (dummy) kırpmalarla tamamlanıyor (dummy satırların çıktısı atılıyor).
`recognize_batched()` fonksiyonu HİÇ değişmedi - bu mantık zaten oradaydı (daha önceki,
kaynağı hatalı bir rec modeliyle denenmiş, sonra batch=1'e geri alınmış bir denemeden
kalma), sadece `REC_BATCH_SIZE` sabiti değişti. `../model_conversion/paddle_to_onnx.py`/
`onnx_to_rknn.py`'nin `--rec-batch` parametresi hâlâ var ama artık `rec_pp_en.rknn`
kendi `paddle2onnx` export'umuzdan değil, `deepghs/paddleocr`'dan geliyor (bkz. yukarıdaki
"İçerik" tablosu) - bu iki script sadece `det_pp_en.rknn`'i yeniden üretmek istersen
kullanışlı.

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
- `--core auto|all` → sadece `--engine board` için: RK3576'nin 2 NPU core'undan `auto` (varsayılan, runtime kendi seçer) veya `all` (ikisi de) - bkz. "Düzeltme geçmişi (2026-07-22, performans fazı)".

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

## Düzeltme geçmişi (2026-07-22, performans fazı) - NHWC, batch=8, multi-core NPU

"Önce doğruluk" fazı (yukarıdaki "batch=1'e dönüş + tam doğrulama zinciri" bölümü)
tamamlanıp doğrulandıktan sonra, AYNI GÜN içinde, doğruluğu koruyarak FPS
optimizasyonu fazı uygulandı. HSV/ROI Merge/crop/OCR-sonuç-birleştirme mantığına
DOKUNULMADI - sadece tensor bellek düzeni, recognition batch boyutu ve NPU
core seçimi değişti.

**1) NHWC/NCHW uyumsuzluğu giderildi.** `pp_ocr_pre_post.py::det_preprocess`/
`rec_preprocess` artık NCHW değil **NHWC** tensor üretiyor (`.transpose(2,0,1)`
adımı kaldırıldı, sayısal değerler AYNI - sadece eksen sırası değişti).
`engines.py`'deki tüm `.inference(data_format=...)` çağrıları `"nchw"`'dan
`"nhwc"`'ye çevrildi. Neden: RKNN'in NPU'su convolution'ları native olarak
NHWC'de çalıştırıyor - NCHW beslemek, `rknn-toolkit2`'nin her `.inference()`
çağrısında CPU tarafında ekstra bir transpose yapmasına yol açıyordu ("input
need NHWC data format, but NCHW set" uyarısının kök nedeni). WSL `rknn`
env'inde doğrulandı: aynı mantıksal tensörü NCHW+`"nchw"` ile de NHWC+`"nhwc"`
ile de besleyince RKNN-sim çıktısı bit-bit aynı (rastgele veriyle max fark
`0.0`); gerçek video verisiyle de hem detection (max fark 7.8e-05'lik Paddle-
native referansla tutarlı) hem recognition (57/57 kutu, 0 uyuşmazlık) hem de
tam-video benchmark (664 kare - her alanda birebir aynı doğruluk: NBP %97.6,
Pulse %92.2, etCO2 %79.7, awRR %86.9, Tperi %84.5, HR %48.0, SpO2 %0.0)
değişmeden kaldı.

**2) Recognition batch=8'e geri alındı.** `REC_BATCH_SIZE`/`REC_BATCH_SIZE_DEFAULT`
1'den 8'e çıkarıldı. `deepghs/paddleocr` kaynaklı, zaten doğrulanmış rec ONNX'i
(`rec_deepghs.onnx`, dinamik giriş boyutlu) bu kez `input_size_list=[[8,3,48,320]]`
ile RKNN'e yeniden export edildi (aynı yöntem: FP16, `do_quantization=False`,
`mean_values`/`std_values=None`). `recognize_batched()` zaten (daha önceki,
kaynağı hatalı bir rec modeliyle denenmiş batch=8 girişiminden kalma) 8'lik
sabit parçalara bölme/sıfır-dolgu/dummy-atma mantığını içeriyordu - kod
DEĞİŞMEDİ, sadece sabit değişti. Doğrulama: 57 kutunun tamamı 8'li gruplara
bölünüp (son grup 1 gerçek + 7 dummy) Paddle-native referansla karşılaştırıldı,
0 uyuşmazlık; tam-video benchmark yine her alanda birebir aynı doğruluğu verdi.

**3) Multi-core NPU desteği eklendi.** RK3576'nin 2 NPU çekirdeği var (6 TOPS
toplam). `BoardEngine`'e `core: "auto"|"all"` parametresi eklendi -
`RKNNLite.init_runtime(core_mask=RKNNLite.NPU_CORE_ALL veya NPU_CORE_AUTO)`.
`--core` CLI bayrağı hem `infer_hsv_onnx_video.py`'ye hem `benchmark_board.py`'ye
eklendi. **Bu WSL makinesinde `rknnlite` kurulu olmadığı için (sadece kartta
kurulur) bu değişiklik burada TEST EDİLEMEDİ** - kartta çalıştırıp doğrulaman
gerekiyor (bkz. aşağıdaki komutlar). `NPU_CORE_ALL`, RK3576'ya özel olası
yanlış bir sabit adı varsaymamak için (örn. RK3588'in 3-çekirdekli
`NPU_CORE_0_1_2`'si gibi platforma özel isimlere bağlı kalınmadı) bilerek
tercih edildi - rknnlite'ın çok-çekirdekli her platformda tutarlı bulunan bir
sabiti. **"all" her zaman daha hızlı olmayabilir** - bu kadar küçük iki model
için birden fazla çekirdeğe bölmenin senkronizasyon maliyeti kazanılan
paralellikten fazla olabilir; gerçek ölçüm şart, varsayılan olarak "all"a
geçmeden önce iki modu da ölç.

**Kartta doğrulama komutları (Task 3'ün asıl testi, WSL'de yapılamadı):**

```bash
# core=auto (varsayılan)
python3 infer_hsv_onnx_video.py --engine board --video "benchmark/MH Vitals.mp4" \
    --det-model ./models/det_pp_en.rknn --rec-model ./models/rec_pp_en.rknn \
    --char-dict ./models/en_dict.txt --core auto --profile --no-display

# core=all (2 NPU çekirdeği)
python3 infer_hsv_onnx_video.py --engine board --video "benchmark/MH Vitals.mp4" \
    --det-model ./models/det_pp_en.rknn --rec-model ./models/rec_pp_en.rknn \
    --char-dict ./models/en_dict.txt --core all --profile --no-display

# ikisinin de doğruluğunu ground_truth.csv'ye karşı kontrol et
python3 benchmark/benchmark_board.py --engine board --core auto \
    --det-model ./models/det_pp_en.rknn --rec-model ./models/rec_pp_en.rknn \
    --char-dict ./models/en_dict.txt --video "benchmark/MH Vitals.mp4" --output board_final.csv
```

Beklenti: `board_final.csv`'deki alan-bazlı doğruluk, WSL `rknn-sim`'deki
sayılarla (yukarıdaki tablo) yakın olmalı (FP16 simülatör ile gerçek FP16 NPU
birebir aynı olmayabilir ama büyük bir fark gösterirse bu, simülatörün
yakalayamadığı yeni bir bilgidir - simülatör sayılarını sorgulamadan doğru
kabul etme). `--profile`'ın çıkış özetindeki FPS, bu üç optimizasyonun
GERÇEK etkisini gösterecek ilk ölçüm - WSL simülatörü gerçek NPU hızını
yansıtmaz, bu yüzden performans iddiası burada değil, kartta doğrulanır.

## Düzeltme geçmişi (2026-07-22, CPU-tarafı optimizasyonlar + canvas boyutu)

Gerçek kart profiling verisi (`Detection Preprocess: 51.92ms`, `Recognition Inference: ~100ms/batch`, `NPU Core0: %42, Core1: %0`) üzerinden yapılan detaylı performans analizinin ardından uygulanan CPU-tarafı ve model-şekli optimizasyonları.

**1) `det_preprocess`: canvas yeniden kullanımı + tek geçişli normalize.**
`pp_ocr_pre_post.py::det_preprocess`, eskiden HER KAREDE yeni bir `np.zeros(960,960,3)` (~11MB) allocate ediyordu ve normalize işlemini 3 ayrı tam-array geçişinde yapıyordu (`/255`, `-MEAN`, `/STD`). Artık:
- Letterbox canvas'ı modül-seviyesinde BİR KEZ allocate edilip yeniden kullanılıyor (`_det_canvas`/`_det_last_resize`) - sabit video/kamera çözünürlüğünde letterbox padding alanı hiçbir zaman yeniden sıfırlanmıyor, sadece resize boyutları GERÇEKTEN değişirse (örn. farklı bir video kaynağı) sıfırlanıyor.
- Normalize `canvas * DET_SCALE - DET_SHIFT` (önceden hesaplanmış sabitler) ile TEK geçişe indirildi - eski 3-geçişli formülle matematiksel olarak AYNI, sadece kayan-nokta işlem sırası farklı (doğrulandı: max fark `4.77e-07`, DB eşiği kararını etkilemesi için gereken `~1e-3` seviyesinin çok altında).
- `ascontiguousarray` çağrısı KONTROL EDİLDİ - array zaten contiguous olduğu için bu çağrı zaten no-op'tu (kopya yapmıyordu), kaldırılmadı çünkü kaldırmanın gerçek bir kazancı yok.

**2) `recognize_batched`: `np.concatenate` kaldırıldı.**
Eskiden her kırpma kendi `(1,H,W,3)` array'ine önişlenip bir listeye ekleniyor, sonra `np.concatenate` TÜM 8 array'i İKİNCİ KEZ kopyalayarak tek batch tensörüne birleştiriyordu. `rec_preprocess` artık opsiyonel bir `out=` parametresi alıyor - `recognize_batched`, paylaşılan batch buffer'ının kendi dilimine DOĞRUDAN yazıyor, concatenate'in o ikinci tam-kopyası tamamen elendi. Eksik kalan son parçada (chunk REC_BATCH_SIZE'dan küçükse) buffer tamamen sıfırlanıyor; `rec_preprocess`'in kendi iç tail-temizlemesi de her YAZILAN slottaki eski (daha geniş bir önceki kırpmadan kalma) artıkları temizliyor.

Bu iki değişiklik tam-video benchmark'ta doğruluğu (pratikte) hiç etkilemedi - Pulse/awRR'de tek bir karede ±1 sayım farkı (eşik sınırında duran bir güven skorunun float yuvarlamasıyla nadiren diğer tarafa düşmesi), geri kalan her alan bit-bit aynı.

**3) Detection canvas'ı 960×960'dan 544×960'a küçültüldü.**
Bu projenin gerçek görüntüsü (1280×720, 16:9) kare bir 960×960 canvas'a sığdırılınca içerik sadece 960×540'ı dolduruyor - kalan **%43.75'lik alan boşa harcanan siyah letterbox padding**. `544×960` (hâlâ 32'nin katı - DB backbone'un stride gereksinimi) bu footage'ın gerçek en-boy oranına göre seçildi (960×540 içerik, 960×544 canvas'a <%1 israfla sığıyor) - toplam piksel sayısı **%43 azaldı**.

Model `model_conversion/paddle_to_onnx.py`+`onnx_to_rknn.py` ile (`--det-input-shape 544 960`) yeniden export edilip WSL'de tam zincir doğrulandı: Paddle-native↔ONNX max fark `5.05e-05`, Paddle-native↔RKNN-sim max fark `0.43` (önceki 960×960 build'iyle aynı mertebede FP16 gürültüsü), üç motor da aynı karede **58 kutu** buluyor.

**Tam-video benchmark sonucu - KARIŞIK, net bir kazanç DEĞİL:**

| Alan | 960×960 (eski) | 544×960 (yeni) |
|---|---|---|
| Tperi | 84.5% | **90.7%** (+6.2pp) |
| HR | 48.0% | **51.8%** (+3.8pp) |
| Pulse | 92.3% | 92.3% |
| SpO2 | 0.0% | 0.0% |
| NBP | 97.6% | 97.0% (-0.6pp) |
| awRR | 86.8% | **83.2%** (-3.6pp) |
| etCO2 | 79.7% | **74.3%** (-5.4pp) |
| **Toplam (7 alan)** | **%69.27** (3081/4448) | **%69.20** (3078/4448) |

Toplam doğruluk pratikte AYNI (fark %0.07, gürültü seviyesinde) - kazanç yok, sadece hatalar alanlar arasında yeniden dağılmış (tam olarak ana projenin `DB_BOX_THRESH` notunun uyardığı türden bir etki: bir tarafı düzeltirken diğerini bozuyor). **Kullanıcı, Tperi/HR'nin awRR/etCO2'den daha öncelikli olduğuna karar vererek 544×960'da kalınmasını istedi** - bu bilinçli bir tercih, "performansı doğruluk pahasına iyileştirdik" DEĞİL (aggregate doğruluk değişmedi, sadece hangi alanların iyi çalıştığı değişti). Farklı bir önceliklendirme gerekirse `model_conversion/onnx_to_rknn.py --det-input-shape 960 960` ile eski haline dönülebilir (WSL'de `rknn_out/det_pp_en.rknn`'in eski 960×960 build'i hâlâ mevcut değilse yeniden export edilmesi gerekir).

**Henüz uygulanmayan/beklemede olan optimizasyonlar (aynı analiz turundan):**
- **`--core all` testi** - kod hazır (bkz. yukarıdaki "NHWC, batch=8, multi-core NPU" bölümü), kartta ölçülmesi gerekiyor.
- **Zero-copy API (`create_mem`/`set_io_mem`)** - `rknn-toolkit2`'nin PC-tarafı API'sinde (aynı SDK ailesi) bu metodlar YOK; board-only `rknnlite`'a özel olabilir ya da bu SDK sürümünde mevcut olmayabilir. Tahminle kod yazılmadı - kartta `dir(RKNNLite)` çıktısı görülmeden entegre edilemez.
- **RGA entegrasyonu** ve **INT8 quantization** - ayrı, daha büyük efor gerektiren optimizasyonlar, bu turda uygulanmadı.

## Düzeltme geçmişi (2026-07-22, NPU core_mask netleştirme + zero-copy kapatıldı)

FPS ≈2.7, `Detection Inference ≈75ms`, `Recognition Inference ≈157ms (2 batch)`,
`NPU Core0: ~%48, Core1: %0` profiling verisi üzerine RK3576'nın gerçek NPU
mimarisi araştırıldı - **varsayım yapılmadı**, hem resmi Rockchip datasheet'i
hem de kartın kendi SDK'sı incelendi.

**Resmi datasheet (rock-chips.com, RK3576 Brief Datasheet V1.2) belirsiz:**
blok diyagramında NPU TEK kutu olarak çiziliyor ("RKNN High Performance NPU",
6 TOPS@INT8) - RK3588'in datasheet'lerindeki gibi ayrı Core0/1/2 kutuları YOK,
çekirdek sayısı hiç belirtilmiyor.

**Kartın kendi SDK'sı kesin cevabı verdi** (`dir(RKNNLite)`, rknn-toolkit-lite2
2.3.2, commit 1482e03):
```
NPU_CORE_0, NPU_CORE_1, NPU_CORE_2, NPU_CORE_0_1, NPU_CORE_0_1_2, NPU_CORE_ALL, NPU_CORE_AUTO
```
Bu, RK3588 ile AYNI enum yüzeyi (Rockchip bu Python binding'lerini RK35xx
ailesinde paylaşıyor). Kullanıcının kendi board profiling'i (Core0 + Core1
kullanım yüzdesi raporlanıyor) en az **2 gerçek fiziksel çekirdek** olduğunu
ampirik olarak doğruluyor; `NPU_CORE_2`/`NPU_CORE_0_1_2`'nin gerçek bir 3.
çekirdeğe mi karşılık geldiği, yoksa SDK'nın RK3588 ile paylaştığı enum
yüzeyinde bir kalıntı mı olduğu KARTTA denenmeden bilinemez.

**Zero-copy API (`create_mem`/`set_io_mem`) kesin olarak KAPALI** - `dir(RKNNLite)`
çıktısında `mem`/`io` içeren HİÇBİR metod yok. Önceki turda "belirsiz, kartta
denenmeden bilinemez" denmişti - artık kesin: bu SDK sürümünde bu API mevcut
değil, uygulanamaz.

**`engines.py::BoardEngine` genişletildi** - `_resolve_core_mask` artık
DOĞRULANAN tüm sabitleri destekliyor (`--core auto|0|1|2|0_1|0_1_2|all`).
Pipeline hâlâ tamamen SENKRON (det bitmeden rec başlamıyor, mimari
değişmedi) - bu yüzden det/rec'i FARKLI core'lara pinlemek (paralellik
gerektirir, bu turda kapsam dışı) yerine, HER İKİ motora da AYNI çok-
çekirdekli mask veriliyor: `"0_1"` gibi bir mask, TEK bir modelin TEK bir
inference çağrısını (det VEYA rec, hangisi o an çalışıyorsa) birden fazla
çekirdeğe İÇTEN böler (data-parallel) - pipeline'ın senkron kalmasından
bağımsız çalışır, mimariye dokunmaz.

**Kartta test sırası (öncelik sırasına göre, her birinde `--profile` ile FPS +
`benchmark_board.py` ile doğruluk ölç):**

```bash
# 1) mevcut durum (auto) - referans
python3 infer_hsv_onnx_video.py --engine board --video "benchmark/MH Vitals.mp4" \
    --det-model ./models/det_pp_en.rknn --rec-model ./models/rec_pp_en.rknn \
    --char-dict ./models/en_dict.txt --core auto --profile --no-display

# 2) 2-cekirdek (profiling'in zaten gosterdigi 2 gercek core) - EN OLASI KAZANC
python3 infer_hsv_onnx_video.py --engine board --video "benchmark/MH Vitals.mp4" \
    --det-model ./models/det_pp_en.rknn --rec-model ./models/rec_pp_en.rknn \
    --char-dict ./models/en_dict.txt --core 0_1 --profile --no-display

# 3) 3-cekirdek (SDK'da var ama fiziksel varligi belirsiz - hata verirse Core2 yok demektir)
python3 infer_hsv_onnx_video.py --engine board --video "benchmark/MH Vitals.mp4" \
    --det-model ./models/det_pp_en.rknn --rec-model ./models/rec_pp_en.rknn \
    --char-dict ./models/en_dict.txt --core 0_1_2 --profile --no-display
```

`0_1_2` init_runtime() sırasında hata verirse (`init_runtime basarisiz`),
bu RK3576'nın gerçekten sadece 2 fiziksel çekirdeğe sahip olduğunun kesin
kanıtıdır - `0_1`'de kal. Hata vermezse ama FPS `0_1`'den farklı değilse,
muhtemelen 3. "çekirdek" bir alias/no-op'tur. FPS gerçekten artarsa (ki bu
durumda datasheet'in "tek blok" çizimi yanıltıcı bir sadeleştirmeymiş
demektir), `0_1_2`'yi varsayılan yap.

## Düzeltme geçmişi (2026-07-22, pipeline parallelism - Detection/Recognition thread'leri)

Detection ve Recognition'ın tamamen senkron çalışması (Kare N'in Recognition'ı
bitmeden Kare N+1'in Detection'ı başlamıyor) darboğaz olarak tespit edildikten
sonra, `infer_hsv_onnx_video.py`'ye 2-aşamalı pipeline parallelism eklendi.
HSV/Detection/ROI Merge/Crop/Recognition/OCR Result Merge algoritmalarının
**tek satırı değişmedi** - sadece hangi kodun hangi thread'de, ne zaman
çalıştığı değişti.

**Mimari:** `process_frame()` ikiye bölündü:
- `detect_and_crop()` - HSV + Detection + ROI Merge + Crop (eski kodun
  BİREBİR AYNISI, sadece fonksiyon sınırı buraya çekildi)
- `recognize_and_merge()` - Recognition + OCR Result Merge + Visualization
  (aynı şekilde, eski kodun birebir aynısı)
- `process_frame()` bu ikisini sırayla çağıran bir sarmalayıcıya dönüştü -
  **`benchmark_board.py` hiç değişmedi**, hâlâ bu fonksiyonu tek-thread'li
  çağırıyor.

`main()`'de artık: Detection (`detect_and_crop`) bir arka plan **üretici**
thread'inde, Recognition+görselleştirme+klavye (`recognize_and_merge`) ana
**tüketici** thread'inde çalışıyor, aralarında `maxsize=1` bir `queue.Queue`
var - "Kare N+1 Detection, Kare N Recognition" derinliğinde, daha derin değil.

**Güvenlik gerekçesi:** `engines.py::BoardEngine`'de `self.det`/`self.rec`
zaten iki AYRI `RKNNLite` nesnesi (önceki analizde doğrulandı) - detection'ı
HER ZAMAN üretici thread'inden, recognition'ı HER ZAMAN tüketici
thread'inden çağırarak, **aynı nesneye iki thread'den erişim tamamen
önleniyor** (kilit gerekmiyor). Sıralama/kare-sonuç eşleşmesi
`queue.Queue`'nun FIFO garantisiyle (tek üretici, tek tüketici) korunuyor.
`profiler.py`'nin kendisi DEĞİŞMEDİ ama artık üretici ve tüketici **kendi
ayrı `FrameProfiler` nesnesini** kullanıyor (paylaşılan tek nesne iki
thread'den aynı anda mutasyona uğrardı) - çıkışta iki ayrı özet + gerçek
pipeline FPS'i (duvar-saati tabanlı, thread'lerden bağımsız) ayrı ayrı
yazdırılıyor. `active_channels` dict'i bir `threading.Lock` ile korunuyor
(klavye 1-4 tuşları / üretici thread'in HSV okuması arasında).

**Doğrulama (WSL, `test_pipeline_parallelism.py` - geçici test dosyası,
depoya eklenmedi):** 100 ardışık karede tek-thread'li (`process_frame`) ile
thread'li (üretici/tüketici) çalıştırma karşılaştırıldı - **0 uyuşmazlık,
100/100 kare birebir aynı vitals** üretti. Bu, kuyruk aktarımının/kare-sonuç
eşleştirmesinin/thread koordinasyonunun Python seviyesinde tamamen doğru
çalıştığını kanıtlıyor.

**KARTTA DOĞRULANMASI GEREKEN TEK VARSAYIM:** `rknnlite`'ın C-uzantısının,
FARKLI iki model nesnesi (`self.det`, `self.rec`) için bile olsa, gerçekten
eş zamanlı `inference()` çağrılarına güvenli olup olmadığı ne
dokümantasyondan ne bu kod tabanından doğrulanabildi - WSL'deki
`rknn-toolkit2` (PC simülatörü) tamamen FARKLI bir C-uzantısı olduğu için bu
testte doğrulanamaz, SADECE gerçek kartta (çökme/donma/bozuk sonuç OLMADAN
çalışmasıyla) doğrulanabilir. **Sorun çıkarsa** (çökme, donma, ya da
`benchmark_board.py --engine board` ile doğruluk PC/rknn-sim'den belirgin
şekilde düşerse): `engines.py::BoardEngine.run_det`/`run_rec` çağrılarını
tek bir modül-seviyesi `threading.Lock()` ile sarmalamak en basit geri-dönüş
- bu, paralellik faydasını feda eder ama pipeline yapısını (ve mevcut
doğruluğu) korur, mimariyi değiştirmez.

## Düzeltme geçmişi (2026-07-22, etCO2/awRR çapraz eşleşme düzeltmesi)

Kartta gözlemlenen "etCO2'nin son hanesi bazen 7 gibi görünüyor / doğrudan
etCO olarak alınıyor" şikayeti araştırıldı. Kök neden, karakter tanımayla
İLGİSİZ çıktı - `roi_merge.py::match_labels_with_values`'un en-yakın-komşu
eşleştirmesinde bir belirsizlik: etCO2 (üstte) ve awRR (altta) dikey olarak
üst üste dizili iki alan, ve bazı karelerde etCO2'nin kendi değer kutusu
HER İKİ etikete de (etCO2 ve awRR) TAM OLARAK eşit mesafede duruyor (t=300s'de
doğrulandı: ikisine de 91.35px). Ceza olmadan greedy algoritma bu değeri
awRR'ye kaptırıyor, etCO2 de geriye kalan çok daha uzak (211px) ve YANLIŞ
bir değerle (awRR'nin kendi sabit "16" okumasıyla) eşleşiyor - "etCO2: 16"
gibi fizyolojik olarak imkansız, video boyunca sabit kalan bir değer olarak
görünüyor. **Hem Paddle-native hem ONNX'te birebir aynı şekilde oluşuyor** -
recognition modeliyle hiç ilgisi yok, saf geometrik/algoritmik bir hata.

**Düzeltme:** `match_labels_with_values`'a `ABOVE_LABEL_PENALTY` (220px,
`DEFAULT_CLUSTER_DISTANCE` ile aynı büyüklükte) eklendi - gerçek footage'da
doğrulanan TÜM doğru eşleşen çiftlerde (Tperi, Pulse, SpO2, HR, etCO2, awRR)
değerin HER ZAMAN kendi etiketinin ALTINDA render edildiği gözlemine
dayanıyor. Bir değer kutusu kendi etiketinin ÜSTÜNDEYSE mesafeye bu ceza
ekleniyor - bu, zaten açık farkla en yakın olan DOĞRU eşleşmeleri hiç
etkilemiyor, sadece eşit/yakın-mesafeli belirsizlik durumunda doğru yönü
tercih ettiriyor.

**Tam-video benchmark sonucu (664 kare) - net iyileşme, hiçbir alan
bozulmadı:**

| Alan | Düzeltme öncesi (544×960) | Düzeltme sonrası |
|---|---|---|
| awRR | 83.2% | **99.4%** (+16.2pp) |
| etCO2 | 74.3% | **80.0%** (+5.7pp) |
| Tperi | 90.7% | 90.7% (değişmedi) |
| Pulse | 92.3% | 92.3% (değişmedi) |
| HR | 51.8% | 51.8% (değişmedi) |
| NBP | 97.0% | 97.0% (değişmedi) |
| SpO2 | 0.0% | 0.0% (değişmedi - ayrı, yapısal bir sorun, bkz. yukarıdaki notlar) |
| **Toplam (7 alan)** | %69.20 | **%72.39** (+3.19pp) |

**Not:** Ana projenin `../roi_merge.py`'si bu fonksiyonun BİREBİR AYNISINI
içeriyor - aynı çapraz-eşleşme hatası muhtemelen PC/PaddleOCR tarafında da
var (PC'nin kendi etCO2 doğruluğu zaten düşüktü, %53.7 - bkz.
`../benchmark/value_report.csv`). Bu turda SADECE `rk3576_deploy/roi_merge.py`
düzeltildi (bu oturumun odağı); ana projeye aynı düzeltmeyi taşımak ayrı bir
karar - istenirse yapılabilir.

## Dikkat edilmesi gerekenler

- **`--engine board` seçilmeli** — `onnx` ve `rknn-sim` modları sadece WSL/PC tarafında simülasyon için, kartta çalışmaz (rknn-toolkit2 yok, sadece rknn-toolkit-lite2/`rknnlite` var).
- Modeller **quantize edilmemiş (FP16)** — INT8 kalibrasyonu yapılmadı, bu yüzden ek bir kalibrasyon seti/dataset.txt gerekmiyor.
- `pp_ocr_pre_post.py`'nin preprocessing SAYILARI (letterbox **544×960** - 2026-07-22'de 960×960'dan küçültüldü, bkz. değişiklik geçmişi -, mean/std, resize oranları) export sırasında kullanılanla birebir aynı kalmalı.
- HSV renk eşikleri (green/yellow/white/red) script içinde ana projenin `color_masks.py` ile aynı sabit değerler — monitörün gerçek renkleri farklıysa `../hsv-find.py` ile yeniden ayarlanabilir.
- `roi_merge.py`'deki `DEFAULT_VALUE_AREA_RATIO`/`DEFAULT_MAX_MATCH_DISTANCE`/`DEFAULT_MIN_FILL_RATIO`/`DEFAULT_CLUSTER_DISTANCE` da HSV eşikleri gibi sezgisel varsayılanlar — farklı bir monitör yerleşiminde eşleşmeler yanlış görünüyorsa yeniden ayarlanması gerekebilir (bkz. ana projedeki `roi_merge.py`'nin aynı notu).
- `REC_BATCH_SIZE` (`infer_hsv_onnx_video.py`) modelin gerçek export batch boyutuyla (`--rec-batch`) BİREBİR aynı olmalı, aksi halde RKNN shape hatası verir.
- `--core 0_1_2` kartta `init_runtime basarisiz` hatasıyla başarısız olursa, RK3576'nın gerçekten sadece 2 fiziksel NPU çekirdeğine sahip olduğunun kanıtıdır - `0_1`'de kal (bkz. "core_mask netleştirme" değişiklik geçmişi).
- Pipeline artık 2 thread'li (Detection üretici, Recognition tüketici) - `rknnlite`'ın iki ayrı `RKNNLite` nesnesine gerçekten eş zamanlı `inference()` çağrılarına güvenli olup olmadığı SADECE kartta doğrulanabildi (WSL simülatörü farklı bir C-uzantısı kullanıyor). Çökme/donma/doğruluk düşüşü görülürse `engines.py::BoardEngine.run_det`/`run_rec` çağrılarını tek bir `threading.Lock()` ile sarmalamak geri-dönüş - bkz. "pipeline parallelism" değişiklik geçmişi.
