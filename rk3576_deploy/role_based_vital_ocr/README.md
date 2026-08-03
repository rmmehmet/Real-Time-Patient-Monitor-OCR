# new_method/ (RK3576/NPU portu)

`../../new_method/`'ün (rol tabanlı, monitör-bağımsız vital OCR - Faz A + Faz B
screen tracking) RK3576 NPU portu. **TAMAMEN KENDİ KENDİNE YETERLİ** - bu
klasörün üstündeki (`rk3576_deploy/`) HİÇBİR dosyaya bağımlı değil, tek başına
başka bir makineye/karta kopyalanıp çalıştırılabilir (bkz. aşağıdaki "Neden
kendi kendine yeterli" notu - bu, karttaki gerçek bir hatadan sonra bilinçli
bir tercih).

**Sadece `core/ocr_engine.py` farklı** - role_classifier/pipeline/
screen_tracker/annotate/video_source birebir aynı kopya (PaddleOCR'a hiç
bağımlı değiller, sadece `OCREngine`'in `detect`/`recognize`/`recognize_rois`/
`run`/`close` arayüzüne bağımlılar). Bu port o arayüzü PC'nin PaddleOCR'ı
yerine `core/engines.py` (`build_engine` - onnx/rknn-sim/board) +
`core/pp_ocr_pre_post.py` (det/rec preprocessing, DB post-processing, CTC
decode) ile dolduruyor.

## KÖK NEDEN BULUNDU: CTC char_dict off-by-one (2026-07-31)

`--debug` çıktısında `dt_boxes>0` ve YÜKSEK güvenle (`0.9-0.99`) okunan ama
SİSTEMATİK OLARAK BOZUK metin görüldü: `"Tdsffo"`, `"Tfuvq"`, `"Usfoet"`,
`"Nbjo"` vb. Bunlar rastgele OCR hatası DEĞİL - her harf alfabede TAM OLARAK
+1 kaydırılmış Sezar şifreleridir (`Tdsffo`→`Screen`, `Tfuvq`→`Setup`,
`Usfoet`→`Trends`, `Nbjo`→`Main`). Bu imza, recognition modelinin kendisiyle
değil, **CTC decode'daki sınıf-index ↔ karakter-sözlüğü hizalamasıyla**
ilgili kesin bir kanıt.

**Kök neden:** `core/ocr_engine.py`'nin `load_char_dict()`'i sözlüğün SONUNA
bir boşluk ekliyordu (`chars + [" "]`), ama kanıtlanmış çalışan
`rk3576_deploy/infer_hsv_onnx_video.py::load_char_dict()` sözlüğün BAŞINA
`"blank"` ekliyor (`["blank"] + [...]`). CTC modelinin sınıf 0'ı gerçek bir
"blank" (boş) sınıfıdır ve `ctc_greedy_decode` bunu index kaydırması
yapmadan doğrudan `char_dict[idx]` ile okur - yani `char_dict[0]` bir
YER TUTUCU olmalı ki sınıf 1 → `char_dict[1]` (dosyanın 1. satırı, blank'tan
SONRAKİ ilk gerçek karakter) doğru eşleşsin. Bende bu yer tutucu YOKTU,
bu yüzden her gerçek karakter sınıfı sözlükte BİR SONRAKİ satıra denk
geliyordu - alfabetik sıralı `en_dict.txt`'de "bir sonraki satır" hemen
hemen her zaman "alfabede bir sonraki harf" demek, tam gözlemlenen kaymayı
açıklıyor.

**Düzeltme:** `load_char_dict()` artık `rk3576_deploy/infer_hsv_onnx_video.py`
ile BİREBİR aynı (`["blank"] + [...]`, sona ayrıca boşluk EKLENMİYOR -
`en_dict.txt`'in zaten kendi son satırı bir boşluk karakteri). Sentetik bir
test ile doğrulandı (`s`/`t` sınıflarını zorlayıp `ctc_greedy_decode`'un
artık doğru `"st"` ürettiği, kaymasız - bu makinede rknnlite olmadığı için
gerçek modelle DEĞİL ama decode fonksiyonunun index matematiğiyle
doğrulandı). **Kartta tekrar `--debug` ile çalıştırıp `unknown_sample`'ın
artık okunaklı gerçek metin (`"HR"`, `"SpO2"`, `"99"` gibi) ürettiğini
doğrula** - bu port'un asıl OCR doğruluğu ilk kez bu düzeltmeden SONRA
gerçek anlamda test edilebilir hale geliyor.

**Sonuç (kartta doğrulandı):** CTC düzeltmesinden sonra tracking modu 6
vital'i (Tperi/SpO2/Pulse/awRR/etCO2/HR) yüksek güvenle (`0.92-0.99`) ve
~9-11 FPS'te okuyor. NBP hâlâ hiç görünmüyordu - ayrı bir kök neden
bulunup düzeltildi, bkz. hemen aşağıdaki bölüm.

## KÖK NEDEN BULUNDU #2: NBP composite'i hiç oluşmuyordu (2026-07-31)

`--debug` çıktısında `unknown_sample` içinde `'sys.122/80'` görüldü - yani
"Sys." anahtar kelimesi ile "122/80" oranı AYRI iki kutu değil, TEK bir
kutu/metin olarak tanınıyor (PC'nin PaddleOCR'ının aksine, bu RKNN
detektörünün DB post-processing'i bu ikisini tek bir contour'a
birleştiriyor). `pattern_filter.RATIO_RE` (`^\d{2,3}\s*/\s*\d{2,3}$`)
SADECE saf sayı/slash kabul ediyor - başında "sys." varken eşleşmiyor, bu
yüzden bu kutu hiçbir zaman ratio olarak tanınmıyor ve `build_bp_composites`
NBP'yi asla oluşturamıyor (vitals'ta "NBP" anahtarı hiç görünmüyor - "NBP:
None" bile değil).

**Düzeltme (`core/role_classifier/pattern_filter.py`, monitöre özel değil,
genel bir sağlamlaştırma):**
- `_LABELED_RATIO_RE` eklendi - "sys."/"dia." öneki + oran şeklindeki
  BİRLEŞİK metni de tanıyor.
- `is_ratio_box` artık ikisini de kabul ediyor; yeni `extract_ratio_text()`
  composite'in görüntülenen değerinden "sys." önekini temizliyor (ratio
  kutusunun kendisi/`ratio_box.text` değişmiyor, sadece composite string'i
  temiz).
- `build_bp_composites` içinde: ratio kutusunun kendi metni bu birleşik
  deseni taşıyorsa (yakında ayrı bir "Sys." kutusu ARAMADAN) doğrudan NBP'ye
  bağlanıyor - detector'ın onu ayrı bir kutu olarak üretmediği durumlar için.
- İki yeni regresyon testi eklendi (`tests/test_pattern_filter.py`):
  `test_ratio_box_accepts_merged_keyword_prefix`,
  `test_build_bp_composites_merged_keyword_ratio_box`. 96 test geçiyor.

**Not:** Bu düzeltme SADECE bu port'un (`rk3576_deploy/new_method/`) kendi
`pattern_filter.py` kopyasına uygulandı - PC'nin `../../new_method/`'ü aynı
merge davranışını göstermiyor (PaddleOCR "Sys." ve oranı ayrı kutular
olarak buluyor), bu yüzden oraya taşınmadı; istenirse ayrı bir karar.

## `dt_boxes=0` teşhisi (2026-07-31) — HSV maskeleme denendi, TERK EDİLDİ

Kartta ilk gerçek testte `det_pp_en.rknn` HER KEREDE 0 kutu buluyordu
(`--debug` çıktısı: `dt_boxes=0`, hep `kind=full`, hiç `tracking`'e
geçmiyor). `rk3576_deploy/infer_hsv_onnx_video.py`'nin kendi kullanım
deseninde detector'a ham kare değil, HSV maskesiyle birleştirilmiş
(siyah arka planlı, sadece renkli metin) bir görüntü verildiğini görünce bu
adım geçici olarak eklendi - **ama kullanıcı bunun kendisinin farklı bir
yöntem denemek için eklediği, gerçek çalışan kurulumun parçası OLMAYAN bir
adım olduğunu belirtti; kaldırıldı.** `detect()`/`recognize()`/
`recognize_rois()` şu an tekrar PC'nin `ocr_engine.py`'si gibi ham kare
üzerinde doğrudan çalışıyor - `core/hsv_mask.py` silindi.

Kullanıcının asıl hatırladığı (ve zaten karşılanan) gereksinim "orijinal
en-boy oranını bozmadan resize + padding" idi - bu, `pp_ocr_pre_post.py`'nin
kendi `det_preprocess`'inin YAPTIĞI şey (letterbox: aspect-ratio korunarak
resize + sabit `DET_INPUT_SHAPE` canvas'a padding) - ayrıca bir adım
eklenmedi, zaten oradaydı, hiç değişmedi.

**`dt_boxes=0` teşhisi hâlâ AÇIK** - kartta `--debug` ile tekrar çalıştırıp
sonucu paylaş (bkz. aşağıdaki "--profile / --debug" bölümü); 0 kutu hâlâ
görülüyorsa kök neden başka bir yerde (model dosyası/yolu, RKNN
`init_runtime`, veya DB eşiklerinin bu GERÇEK video için çok sıkı olması)
olmalı - tahmin yürütmeden önce o çıktıyı görmek gerekiyor.

## Neden kendi kendine yeterli (2026-07-31 düzeltmesi)

İlk sürüm `core/ocr_engine.py`'de `engines.py`/`pp_ocr_pre_post.py`'yi bir üst
dizinden (`rk3576_deploy/`) import ediyordu - geliştirme makinesindeki
`rk3576_deploy/new_method/` yerleşimine göre doğruydu. **Karta gerçekten
kopyalanınca `ModuleNotFoundError: No module named 'engines'` hatasıyla
çöktü** - kart üzerindeki gerçek yerleşim `~/ocr_project/{new_method,
board_deploy}/` şeklinde, yani `new_method/` `board_deploy/`'un (rk3576_deploy'un
karttaki adı) ALTINDA değil, YANINDA (kardeş klasör). "Üst dizine göre bul"
varsayımı bu yüzden kırıldı.

**Düzeltme:** `engines.py`/`pp_ocr_pre_post.py` ve modeller (`det_pp_en.rknn`/
`rec_pp_en.rknn`/`en_dict.txt`) artık `rk3576_deploy/`'dan buraya KOPYALANDI
(`core/engines.py`, `core/pp_ocr_pre_post.py`, `models/`) - bu klasör dışarıdan
hiçbir şey import etmiyor/beklemiyor. Bedeli: `rk3576_deploy/engines.py`/
`pp_ocr_pre_post.py` ileride güncellenirse buraya AYRICA kopyalanması gerekir
(tek kaynak yok, bilinçli bir ödünleşim - taşınabilirlik > tekilleştirme).

## Yapı

```
new_method/
  models/                  # KOPYA - rk3576_deploy/models/'in ayni dosyalari (det_pp_en.rknn/rec_pp_en.rknn/en_dict.txt)
  config/                  # SETTINGS + vocabulary.yaml/expected_vitals.yaml - PC ile birebir ayni (kopya)
  core/
    role_classifier/       # PC ile birebir ayni (kopya) - OCR backend'inden tamamen bagimsiz
    pipeline.py             # PC ile birebir ayni (kopya)
    screen_tracker.py       # PC ile birebir ayni (kopya)
    annotate.py             # PC ile birebir ayni (kopya)
    video_source.py         # PC ile birebir ayni (kopya)
    screen_events.py        # PC ile birebir ayni (kopya) - Faz C alarm banner + screen/layout/pause degisikligi
    screen_state_classifier.py  # PC ile birebir ayni (kopya) - Faz C ekran-durumu siniflandirma (LLM cagrisi injectable)
    rkllm_engine.py          # YENI - RKLLM Runtime'a (librkllmrt.so) ctypes binding, sadece board'da calisir (bu dosyanin kendi docstring'i)
    librkllmrt.so            # KOPYA - rknn-llm/rkllm-runtime/Linux/librkllm_api/aarch64/librkllmrt.so (git'e girmez, bkz. .gitignore)
    engines.py              # KOPYA - rk3576_deploy/engines.py ile ayni (bkz. yukaridaki not)
    pp_ocr_pre_post.py      # KOPYA - rk3576_deploy/pp_ocr_pre_post.py ile ayni (bkz. yukaridaki not)
    profiler.py             # KOPYA - rk3576_deploy/profiler.py ile ayni (FrameProfiler, --profile icin)
    ocr_engine.py            # YENI - RKNN backend (bu dosyanin kendi docstring'i)
  benchmark/                # PC ile ayni metodoloji, ocr_runner.py RKNN motoru kullanacak sekilde guncellendi
  tests/                    # PC ile birebir ayni (kopya) - pure-logic, RKNN'e hic dokunmuyor
  main.py                   # YENI CLI (--engine/--det-model/--rec-model/--char-dict/--core/--profile/--debug eklendi)
```

## --profile / --debug (2026-07-31 eklendi)

Kartta ilk çalıştırmada her karede `vitals={}` görülmesi ("full" modda takılı
kalıp hiç `tracking`'e geçmemesi de aynı belirtinin parçası - bkz.
`try_build_reference`'ın hiç kilitlenmemesi anlamına gelir) üzerine eklendi -
NEREDE kırıldığını (detection 0 kutu mu buluyor, yoksa OCR metin okuyor da
role_classifier mi eşleştiremiyor?) görmeden tahmin yürütmemek için.

```bash
python3 main.py --video "..." --no-display --debug
```

Her satıra şunları ekler: `dt_boxes=N` (o karede kaç kutu tespit edildi),
`chrome=N header=N unknown=N` (`FrameResult`'ın kendi sayaçları -
`role_classifier`'ın hiçbir vitale eşleyemediği metinler `unknown`'a düşer),
`unknown_sample=[...]` (ilk 10 tanınmayan metin - OCR'ın GERÇEKTE ne okuduğunu
gösterir). Ayrıca `core/ocr_engine.py` da `detect()`/`recognize()`/
`recognize_rois()` içinde kaç kutu bulunduğunu ve ilk birkaç `(metin, güven)`
çiftini stdout'a yazar.

**Okuma rehberi:**
- `dt_boxes=0` her karede → **Detection modelinin kendisi bir şey bulmuyor** -
  model dosyası doğru yüklendi mi (`det_pp_en.rknn`, doğru yol), RKNN
  `init_runtime()` gerçekten başarılı mı (build_engine hata fırlatmadan
  döndüyse evet) kontrol et.
- `dt_boxes>0` ama `unknown_sample` boş/anlamsız karakterler (`###`, boş
  string, tek harfler) → **Recognition modeli/CTC decode bozuk** - `en_dict.txt`
  doğru mu (95 satır olmalı), `REC_BATCH_SIZE`/rec.rknn'in gerçek export
  batch boyutu uyuşuyor mu kontrol et.
- `dt_boxes>0` ve `unknown_sample` OKUNAKLI gerçek metin (ör. "HR", "99",
  "SpO2") ama yine de `vitals={}` → OCR çalışıyor, sorun
  `role_classifier`'ın bu metinleri tanımaması - `config/vocabulary.yaml`/
  `expected_vitals.yaml`'a bakılmalı (muhtemelen değil, bunlar PC'den birebir
  kopya ve PC'de çalışıyor) ya da metinlerin GERÇEKTE OCR'dan biraz bozuk
  çıkması (RKNN'in kendi DB eşikleri/unclip oranı `pp_ocr_pre_post.py`'de
  ESKİ hsv_mask+roi_merge pipeline'ının maskelenmiş görüntüsüne göre
  kalibre edilmişti - bu port ham video karesi üzerinde çalışıyor, farklı
  davranabilir).

```bash
python3 main.py --video "..." --no-display --profile
```

Her karede Detection (Preprocess/Inference/Postprocess) ve Recognition
(Preprocess/Inference/Decode) aşama sürelerini, kapanışta da özet
tabloyu (Avg/Min/Max/Percent) yazdırır - iki AYRI `FrameProfiler` (biri
producer/Detection, biri consumer/Recognition thread'i için - tek bir
paylaşılan profiler iki thread'den aynı anda mutasyona uğrardı, bkz.
`core/ocr_engine.py`'nin kendi notu).

## Çalıştırma

```bash
# WSL/PC simulator (rknn-toolkit2 kurulu, kartsız test)
python3 main.py --video "MH Vitals.mp4" --engine rknn-sim --no-display

# Gercek RK3576 kart (varsayilan --engine board) - models/ zaten bu klasorde
python3 main.py --video 0 --no-display
```

`--det-model`/`--rec-model`/`--char-dict` verilmezse bu klasörün KENDİ
`models/` altındaki `det_pp_en.rknn`/`rec_pp_en.rknn`/`en_dict.txt` kullanılır
- başka bir yol vermek istersen (ör. kartta modelleri farklı bir yere
koyduysan) elle geçebilirsin.

Diğer bütün bayraklar (`--every-n`, `--no-display`, `--no-screen-tracking`)
PC'nin `main.py`'siyle birebir aynı - bkz. `../../new_method/README.md`.

Faz C ekran-durumu sınıflandırmasını (RKLLM, gerçek NPU) açmak için:

```bash
python3 main.py --video 0 --no-display \
  --screen-state-rkllm models/qwen2.5-0.5b-instruct_w4a16_rk3576.rkllm
```

Varsayılan olarak KAPALI (`--screen-state-rkllm` verilmezse
`screen_mode_hint` hiç üretilmez) - `librkllmrt.so`'yu (varsayılan olarak
`core/librkllmrt.so`, `--screen-state-rkllm-lib` ile değiştirilebilir) ve
gerçek RK3576 NPU'yu gerektirir, tıpkı `--engine board`'un kendi donanım
gereksinimi gibi.

## Test

```bash
cd new_method
pytest tests/ -v
```

94 test, hepsi pure-logic (role_classifier/pipeline/screen_tracker) - RKNN'e
hiç dokunmuyor, bu makinede (rknnlite/rknn-toolkit2/onnxruntime kurulu
olmadan) de çalışır ve geçer (doğrulandı).

## Benchmark

```bash
cd benchmark
python value_benchmark.py --engine rknn-sim              # Faz A
python value_benchmark.py --engine rknn-sim --tracking    # Faz B
python label_benchmark.py --engine rknn-sim
python label_benchmark.py --engine rknn-sim --tracking
```

`--ground-truth` varsayılanı bu klasördeki `benchmark/ground_truth_manual.csv`'ye
işaret eder (PC'nin `../../new_method/benchmark/ground_truth_manual.csv`'siyle
birebir aynı dosya, buraya kopyalandı). `--video`'nun varsayılanı sadece bir
tahmin (`../../MH Vitals.mp4`) - test videosu bu klasöre kopyalanmadı (ağır
dosya), gerçek konumuna göre `--video` ile elle ver.

## Doğrulama durumu — dürüst özet

**Bu port GERÇEK KARTTA/SİMÜLATÖRDE ÇALIŞTIRILARAK DOĞRULANAMADI** - bu
makinede (Windows/PC) ne `onnxruntime` ne `rknn-toolkit2` ne `rknnlite`
kurulu (aynı kısıt `../README.md`'nin kendi "Dikkat edilmesi gerekenler"
bölümünde de var). Yapılan/yapılamayan doğrulamalar:

- ✅ **94/94 unit test geçiyor** - role_classifier/pipeline/screen_tracker
  mantığı PC ile birebir aynı kod, davranışta hiçbir fark yok (kopya, port
  değil).
- ✅ **`core/ocr_engine.py` PC'nin `OCREngine`'iyle arayüz-birebir aynı** -
  `detect`/`recognize`/`recognize_rois`/`run`/`close` imzaları ve dönüş
  şekilleri (RawOCRBox listesi / `{key: (text, confidence)}`) birebir
  eşleşiyor, `pipeline.py`/`screen_tracker.py` tek satır değişmeden çalışıyor
  (statik/mantıksal olarak doğrulandı, syntax + import-safety kontrol edildi
  - bkz. aşağıdaki not).
- ✅ Tüm dosyalar `python -m py_compile` ile derleniyor, `core/ocr_engine.py`
  RKNN/onnxruntime kurulu OLMADAN import edilebiliyor (lazy import - PC
  versiyonunun `from paddleocr import PaddleOCR`'ı nasıl `__init__` içinde
  gecikmeliyse, burada da `engines`/`pp_ocr_pre_post` importu `__init__`
  içinde).
- ❌ **Gerçek bir video karesiyle uçtan uca çalıştırılmadı** - `--engine
  rknn-sim`/`--engine board` gerektiriyor, ikisi de bu makinede yok.
- ❌ **`benchmark/value_benchmark.py --tracking`/`label_benchmark.py
  --tracking` hiç çalıştırılmadı** - aynı sebeple. `../../new_method/`'ün
  PC/PaddleOCR tarafındaki Faz A/Faz B sonuçları (bkz. o projenin kendi
  README'si) bu port için bir referans/beklenti olabilir ama BİREBİR AYNI
  sonucu garanti etmez - RKNN modelleri (FP16, farklı bir preprocessing/
  postprocessing kod yolu) PC'nin PaddleOCR'ından farklı kutu/metin üretebilir
  (`../README.md`'nin kendi "Bilinen, ÇÖZÜLMEMİŞ iki sorun" bölümü - SpO2/HR -
  tam olarak bu türden bir sapmanın örneği, farklı bir pipeline'da ama aynı
  modellerle).

**Kartta/WSL'de doğrulama için yapılması gerekenler (öncelik sırasına göre):**

1. WSL'de (`rknn-toolkit2` kurulu) `python3 main.py --video "../MH Vitals.mp4"
   --engine rknn-sim --no-display` çalıştırıp çökmeden bittiğini doğrula.
2. `benchmark/value_benchmark.py --engine rknn-sim` ve `label_benchmark.py
   --engine rknn-sim` (Faz A, `--tracking` olmadan) ile tam video üzerinde
   doğruluk ölç, `../../new_method/benchmark/value_report.csv`'nin PC
   sonuçlarıyla karşılaştır - büyük bir sapma varsa (SpO2/HR gibi) kök nedeni
   araştır (muhtemelen `../pp_ocr_pre_post.py`'nin DB eşikleri bu farklı
   sınıflandırma mantığıyla farklı davranıyor olabilir).
3. `--tracking` ile Faz B'yi ölç - `../../new_method`'ün kendi Faz B
   düzeltmesinde bulunan SpO2/Pulse/Tperi tipi padding sorunlarının bu
   portta da (farklı gerçek piksel geometrisiyle, RKNN'in kendi kutu
   koordinatlarıyla) ortaya çıkıp çıkmadığını kontrol et - `core/
   screen_tracker.py` PC ile birebir aynı kod olduğu için AYNI genel
   mekanizmayı kullanıyor, ama gerçek komşu boşlukları (piksel cinsinden)
   farklı bir detection modelinde farklı olabilir.
4. Gerçek kartta `--engine board` ile FPS ölç (`main.py --profile` yok bu
   projede - `../infer_hsv_onnx_video.py`'nin aksine bu port henüz
   stage-bazlı profiling içermiyor, `../../new_method/benchmark/
   perf_benchmark.py`'nin RKNN karşılığı henüz yazılmadı, bir sonraki adım).

## Bilinen sınırlamalar / sonraki adımlar

- **2026-08-03 senkronizasyonu tamamlandı** - PC'nin `../../role_based_vital_ocr/`
  kopyasının o gün aldığı alarm modülü + Faz C ekran-durumu düzeltmeleri
  buraya taşındı: `core/role_classifier/pattern_filter.py` (named-condition
  alarmları, banner-satırı eşleştirmesi, parantez içi vital deseni),
  `core/role_classifier/__init__.py`, `config/vocabulary.yaml`
  (`alarm_condition_words`), `core/pipeline.py` (alarm cache + garantili ilk
  VERIFY tetiklemesi), `core/screen_tracker.py` (`persistent_loss_cycles`
  parametresi), `core/screen_state_classifier.py` (`FEW_SHOT_EXAMPLES` +
  çoğunluk-vital `cheap_prefilter` kuralı), `core/annotate.py`
  (`draw_alarm_and_llm_panel`), `main.py` (`--persistent-loss-cycles`,
  konsolda çözülmüş alarm durumu + ekran-modu her zaman gösterimi, GUI'de
  alarm paneli) - bu dosyaların hiçbiri RKNN ön-işleme/çıkarım koduna
  dokunmuyor (`core/engines.py`/`core/pp_ocr_pre_post.py`/`core/ocr_engine.py`/
  `models/` bilinçli olarak DEĞİŞTİRİLMEDİ). 178/178 pure-logic test geçiyor
  (bu makinede RKNN/RKLLM kurulu olmadan çalıştırılabilenler).
  **Board'da gerçek video/ekran testi henüz yapılmadı** - `test_rkllm_engine.py`
  hâlâ sahte (injected) bir ctypes kütüphanesiyle çalışıyor, gerçek donanımda
  doğrulama bekliyor.
- **`core/rkllm_engine.py`'ye eklenen few-shot priming - DOĞRULANAMADI:** PC
  tarafı (`llm_engine.py`), serbest metin üretiminin bu modelde güvenilmez
  olduğunu bulup few-shot örnekler + PMI-tipi log-olabilirlik SKORLAMASIYLA
  çözdü (bkz. PC'nin kendi README'si). Skorlama kısmı BU API'ye taşınamadı -
  `rkllm_run`'ın tek-tur (system, user) -> üretim arayüzünde bir adayın
  olabilirliğini ölçmek için TOKENIZER erişimi gerekir (hangi token id'nin
  hangi karaktere karşılık geldiğini bilmek), ve bu ctypes binding'i (header'ın
  transkribe edilen alt kümesi) hiç tokenizer sunmuyor. Bunun yerine
  `_build_primed_prompt`, aynı few-shot örneklerini TEK bir prompt metni
  içine gömüyor (PC'nin çok-turlu mesaj listesiyle aynı fikir, daha zayıf bir
  mekanizma) - `tests/test_rkllm_engine.py` bunun DOĞRU PROMPT'U oluşturduğunu
  doğruluyor, ama PC'nin kendi bulgusuna göre (kalibrasyon olmadan sadece
  few-shot, tutulan 4 senaryodan sadece 1'ini doğru sınıflandırdı) bu tek
  başına yeterli OLMAYABİLİR - gerçek donanımda ölçülmeden bilinemez.
  Öneri: gelecekte gerçek bir skorlama mekanizması için ya Rockchip'in
  token-seviyesi bir API sunması, ya da HF tokenizer'ının `models/` altına
  ayrıca kopyalanıp SADECE aday metinleri token id'lerine çevirmek için
  (yerelde, RKLLM çağrısı dışında) kullanılması gerekir - yine de
  `RKLLMResultLogits`'in generate-dışı bir modda gerçekten dolduğunu
  doğrulamadan bu da tam bir çözüm değildir.
- `benchmark/perf_benchmark.py`/`compare_baseline_vs_tracking.py` (PC'nin Faz
  B FPS ölçümü) bu porta henüz taşınmadı - `../perf_benchmark.py`'nin/
  `../benchmark_board.py`'nin bu projeye özel bir karşılığı yazılmalı.
- `main.py`'de `../infer_hsv_onnx_video.py`'nin sahip olduğu detaylı
  `--profile` (stage-bazlı FPS: HSV/Detection/Recognition/vb.) yok - bu port
  şimdilik sadece basit "FPS: X" overlay'i gösteriyor (PC'nin kendi `main.py`'si
  gibi).
- Florence-2 VLM bootstrap (`core/bootstrap_vlm.py`, `--vlm-bootstrap`) hem
  PC hem board'dan tamamen KALDIRILDI (2026-07-31) - yerine Faz C'nin
  metin-tabanlı RKLLM ekran-durumu sınıflandırması geldi (`--screen-state-rkllm`,
  yukarıya bkz.), bu SEFER board'da GERÇEKTEN çalışabilir (RKLLM Runtime NPU
  üzerinde, görüntü-tabanlı bir vision encoder gerektirmiyor).
