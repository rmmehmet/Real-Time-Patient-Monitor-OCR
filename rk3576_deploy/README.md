# RK3576 Board Deploy Paketi

Bu klasör, RK3576 kartına atıp orada deneyeceğin her şeyi içeriyor. WSL'de dönüştürülen
modeller ve gerçek monitör videosuyla test edilmiş HSV+OCR script'i burada.

## İçerik

| Dosya | Ne işe yarar |
|---|---|
| `det.rknn` | Detection modeli (Multilingual PP-OCRv3, FP16, sabit 960×960 giriş) |
| `rec.rknn` | Recognition modeli (Latin PP-OCRv3, FP16, sabit 48×320 giriş) |
| `latin_dict.txt` | Recognition karakter sözlüğü (CTC decode için gerekli) |
| `pp_ocr_pre_post.py` | Preprocessing/postprocessing fonksiyonları (export sırasında kullanılanla BİREBİR aynı olmalı — değiştirme) |
| `hsv_mask.py` | HSV renk maskeleme (ana projenin `color_masks.py`'siyle aynı eşikler) |
| `engines.py` | Motor sınıfları — `OnnxEngine` / `RknnSimEngine` / `BoardEngine` (`build_engine()` ile seçilir) |
| `infer_hsv_onnx_video.py` | Giriş noktası — CLI + video döngüsü, yukarıdaki iki modülü birleştirir |

## Kartta çalıştırmadan önce kurulması gerekenler

```bash
pip install opencv-python numpy   # ekran yoksa: opencv-python-headless
# rknn-toolkit-lite2 karta özel kurulur (Rockchip'in kendi imajında genelde hazır gelir;
# gelmiyorsa Rockchip'in RK3576 için sağladığı rknnlite wheel'i kurulmalı)
```

## Çalıştırma

```bash
python3 infer_hsv_onnx_video.py --engine board \
    --video 0 \
    --det-model ./det.rknn --rec-model ./rec.rknn \
    --char-dict ./latin_dict.txt \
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

## Dikkat edilmesi gerekenler

- **`--engine board` seçilmeli** — `onnx` ve `rknn-sim` modları sadece WSL/PC tarafında simülasyon için, kartta çalışmaz (rknn-toolkit2 yok, sadece rknn-toolkit-lite2/`rknnlite` var).
- Modeller **quantize edilmemiş (FP16)** — INT8 kalibrasyonu yapılmadı, bu yüzden ek bir kalibrasyon seti/dataset.txt gerekmiyor.
- `pp_ocr_pre_post.py`'yi değiştirmeden bırak — preprocessing (BGR, letterbox 960×960, mean/std) export sırasında kullanılanla birebir aynı olmak zorunda, aksi halde sonuçlar bozulur.
- HSV renk eşikleri (green/yellow/red/white/gray) script içinde ana projenin `color_masks.py` ile aynı sabit değerler — monitörün gerçek renkleri farklıysa `model_conversion/find-hsv-mask.py` ile yeniden ayarlanabilir.
