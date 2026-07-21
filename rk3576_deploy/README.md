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
| `models/det_pp_en.rknn` | Detection modeli (`en_PP-OCRv3_det_infer` - PC'nin `lang="en"` ile kullandığı AYNI checkpoint, PaddleOCR'da "en" için v4 detection modeli yayınlanmadığı için v3, FP16, sabit 1×3×960×960 giriş) |
| `models/rec_pp_en.rknn` | Recognition modeli (`en_PP-OCRv4_rec_infer` - PC ile AYNI checkpoint, FP16, sabit **8**×3×48×320 giriş — `model_conversion/` scriptlerinin `--rec-batch 8`'i ile export edildi, bkz. aşağıdaki not) |
| `models/en_dict.txt` | Recognition karakter sözlüğü (CTC decode için gerekli - PaddleOCR'ın kendi `ppocr/utils/en_dict.txt`'i, `rec_pp_en.rknn` ile AYNI checkpoint'in sözlüğü; `load_char_dict()` PaddleOCR'ın `use_space_char=True` davranışını taklit edip sona bir boşluk karakteri ekler, bkz. `infer_hsv_onnx_video.py`) |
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

## rec.rknn artık sabit batch=8 ile export ediliyor (runtime tarafı da güncellendi)

`../model_conversion/paddle_to_onnx.py` ve `../model_conversion/onnx_to_rknn.py` artık
`--rec-batch` parametresi alıyor (varsayılan 8) - `rec.rknn`'in giriş şekli artık
`8×3×48×320` (önceden `1×3×48×320`'ydi). Bu klasördeki `infer_hsv_onnx_video.py`
(`REC_BATCH_SIZE = 8`, `recognize_batched()`) ve `engines.py` (`RknnSimEngine`'in
`rec_batch_size` parametresi) bu sabit batch şeklini bekleyecek şekilde güncellendi:
seçilen kırpmalar 8'lik sabit parçalara bölünüyor, 8'e tam bölünmeyen son parça
sıfır-dolgu (dummy) kırpmalarla tamamlanıyor (dummy satırların çıktısı atılıyor, sadece
gerçek ROI'lerin sonucu kullanılıyor). `REC_BATCH_SIZE`, model export'undaki
`--rec-batch` değeriyle BİREBİR aynı olmalı - farklı bir `rec.rknn`/`rec.onnx` ile
çalışıyorsan bu sabiti ona göre güncelle.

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

## Dikkat edilmesi gerekenler

- **`--engine board` seçilmeli** — `onnx` ve `rknn-sim` modları sadece WSL/PC tarafında simülasyon için, kartta çalışmaz (rknn-toolkit2 yok, sadece rknn-toolkit-lite2/`rknnlite` var).
- Modeller **quantize edilmemiş (FP16)** — INT8 kalibrasyonu yapılmadı, bu yüzden ek bir kalibrasyon seti/dataset.txt gerekmiyor.
- `pp_ocr_pre_post.py`'nin preprocessing SAYILARI (letterbox 960×960, mean/std, resize oranları) export sırasında kullanılanla birebir aynı kalmalı.
- HSV renk eşikleri (green/yellow/white/red) script içinde ana projenin `color_masks.py` ile aynı sabit değerler — monitörün gerçek renkleri farklıysa `../hsv-find.py` ile yeniden ayarlanabilir.
- `roi_merge.py`'deki `DEFAULT_VALUE_AREA_RATIO`/`DEFAULT_MAX_MATCH_DISTANCE`/`DEFAULT_MIN_FILL_RATIO`/`DEFAULT_CLUSTER_DISTANCE` da HSV eşikleri gibi sezgisel varsayılanlar — farklı bir monitör yerleşiminde eşleşmeler yanlış görünüyorsa yeniden ayarlanması gerekebilir (bkz. ana projedeki `roi_merge.py`'nin aynı notu).
- `REC_BATCH_SIZE` (`infer_hsv_onnx_video.py`) modelin gerçek export batch boyutuyla (`--rec-batch`) BİREBİR aynı olmalı, aksi halde RKNN shape hatası verir.
