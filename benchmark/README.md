# OCR Accuracy Benchmark

Bu klasör, `media/MH Vitals.mp4` videosuna karşı **PC (PaddleOCR)** ve **RK3576 (RKNN)**
pipeline'larının doğruluğunu ölçmek için gereken her şeyi içerir.

## İçerik

| Dosya | Ne işe yarar |
|---|---|
| `ground_truth.csv` | Videodaki gerçek ekran değerleri, her 1 saniyede bir (bkz. aşağıdaki metodoloji) |
| `compare_utils.py` | Ground truth yükleme + OCR çıktısını ground truth ile karşılaştırma mantığı |
| `benchmark_pc.py` | PC/PaddleOCR pipeline'ını (root projedeki `pipeline.py`) test eder |

RK3576 tarafı `../rk3576_deploy/benchmark_board.py` + aynı `compare_utils.py`'nin
(ve `ground_truth.csv`'nin) birer kopyası orada — `rk3576_deploy/`'un "karta atıp
tek başına çalışabilmeli" kuralına uyması için.

## `ground_truth.csv` nasıl oluşturuldu

**Önemli metodoloji notu:** bu ground truth **OCR sisteminin kendi çıktısından
otomatik üretilmedi** — öyle olsaydı, sistemi kendi ürettiği "doğru" değerlere karşı
test etmek dairesel (circular) ve anlamsız olurdu (sistemin yaptığı hatalar ground
truth'a da sızardı).

Bunun yerine:
1. Video 14 fps, ~663 saniye. **Her 1 saniyede bir** kare (`t = 0, 1, 2, ..., 663`
   → 664 kare) çıkarıldı.
2. Her kare için ekranın ilgili bölgeleri (sağdaki HR/SpO2/etCO2/imCO2/awRR/Tperi
   sütunu + sol-alttaki NBP kutusu) yakınlaştırılıp 25 zaman damgası içeren
   "contact sheet" görüntülerinde (toplam 27 sayfa) birleştirildi.
3. Bu görüntüler **görsel olarak (Claude'un vision yeteneğiyle, OCR'a hiç
   başvurmadan) tek tek okunarak** değerler elle transkript edildi.
4. Belirsiz/küçük yazılan alanlar (`imCO2`'nin küçük gri değeri, `Tperi`'nin bazen
   tamamen kaybolan büyük değeri, video başlangıcındaki yükleme ekranı) ayrıca
   yakınlaştırılıp doğrulandı.

**Doğruluk notu:** 664 tek-tek saniyenin elle transkripsiyonu, önceki 67 satırlık
geçişe göre çok daha büyük ölçekte bir manuel iş - birkaç saniyede sayfa/kare
sınırında (ör. `t=148-149`, `t=596-599`) doğrudan bir contact sheet'e denk
gelmeyen ara değerler, komşu okumalardan enterpole edildi. Büyük çoğunluk
doğrudan görsel okuma.

**Gerçek bir bulgu:** `Tperi` değeri videoda periyodik olarak tamamen kayboluyor
(muhtemelen ekranın kendi güncelleme döngüsü) - bu GERÇEK bir ekran davranışı,
OCR hatası değil. Ground truth bu anları boş (`,,`) bırakır - `compare_utils.py`
boş ground truth hücrelerini karşılaştırmadan tamamen hariç tutar (ne başarı ne
başarısızlık sayılır), böylece bu gerçek "değer yok" anları yanlışlıkla "OCR kaçırdı"
diye sayılmaz.

`imCO2` ise videonun tamamında sabit `4` - değişmiyor (kontrol edildi, video başı
ve sonu).

## CSV formatı

```
time_s,HR,SpO2,etCO2,imCO2,awRR,Tperi,NBP_sys,NBP_dia,NBP_map
20,79,100,35,4,16,98.7,122,80,94
```

- `NBP_sys`/`NBP_dia`: ekrandaki "Sys. 122/80" yazısının iki sayısı.
- `NBP_map`: hemen altındaki "(94)" - parantez içindeki değer.
- Boş hücre = o anda ekranda o değer gösterilmiyordu (yükleme ekranı ya da Tperi'nin
  periyodik kaybolması gibi) - bilerek boş bırakıldı, tahmin edilmedi.
- Sadece **istenen 7 parametre** var (HR, SpO2, etCO2, imCO2, awRR, Tperi, NBP) -
  ekrandaki diğer değerler (Pulse, alarm limitleri üst/alt sınırlar) dahil edilmedi.

## Karşılaştırma mantığı (`compare_utils.py`)

OCR'nin **etiket** metni de yanlış okunabildiği için (ör. "SpO2" → "SpO7", "HR" →
"IR"), tam string eşitliği yerine `difflib` ile en yakın canonical etikete (küçük
edit-distance ile) eşleniyor - ama **değer** karşılaştırması her zaman tam (sayısal)
eşitlik gerektiriyor.

NBP özel bir durum: mevcut `roi_merge.py` mantığında "Sys.122/80" ve "(94)" genelde
ayrı birer kutu olarak tespit ediliyor ama aralarında net bir alan farkı olmadığından
(rule 2: value/label ayrımı) **eşleşmiyorlar** - yani `roi_merge`'ün ürettiği
`{label: value}` sözlüğünde hiç görünmüyorlar (passthrough olarak tek tek tanınıyorlar
ama bir çift oluşturmuyorlar). Bu yüzden NBP'yi ölçmek için `compare_utils.py`,
`vitals` sözlüğüne ek olarak o karede tanınan **TÜM** ham metinleri de tarayıp
`\d+/\d+` ve `\(\d+\)` desenlerini arıyor - mevcut pipeline/pairing mantığına hiç
dokunmadan, sistemin gerçekte ne okuduğunu ölçmenin tek yolu bu.

## Kullanım

```bash
# PC
python benchmark/benchmark_pc.py
python benchmark/benchmark_pc.py --output benchmark/results_pc.csv   # detaylı kare-kare CSV

# RK3576 (ya da WSL üzerinden ONNX/rknn-sim ile PC'de deneme)
cd rk3576_deploy
python benchmark_board.py --engine onnx --det-model ./onnx_out/det.onnx --rec-model ./onnx_out/rec.onnx --char-dict ./models/en_dict.txt
python3 benchmark_board.py --engine board --det-model ./models/det_pp_en.rknn --rec-model ./models/rec_pp_en.rknn --char-dict ./models/en_dict.txt
```

Her ikisi de aynı çıktı formatını (`===== BENCHMARK ACCURACY =====`, alan başına
doğru/toplam/yüzde + genel toplam) üretir - PC ve kart sonuçları doğrudan
karşılaştırılabilir.

## Gerçek çalıştırmadan alınan sonuç (PC, PaddleOCR)

664 saniyelik (1s çözünürlük) ground truth'un tamamında çalıştırıldı, genel doğruluk
**%54.2** (`roi_merge.py`'ye konumsal kümeleme - `_cluster_by_proximity` - eklendikten
sonra; öncesinde aynı ground truth'a karşı %51.6 idi, hiçbir alanda gerileme olmadan).
Alan başına:

| Alan | Doğruluk | Not |
|---|---|---|
| NBP_map | %94.5 | En güvenilir |
| SpO2 | %83.9 | İyi |
| awRR | %76.2 | İyi - kümeleme düzeltmesiyle %69.6'dan yükseldi |
| etCO2 | %56.3 | Orta - kümeleme düzeltmesiyle %52.6'dan yükseldi |
| Tperi | %53.5 | Kümeleme düzeltmesiyle %42.4'ten yükseldi; bazen ekranda gerçekten yok (yukarıda), bazen okunamıyor |
| HR | %51.8 | Orta - çoğu MISS "hiç okunamadı", yanlış değer değil |
| NBP_sys/dia | %35.1 | En zayıf - NBP her ~1 dakikada güncellendiği icin bazı karelerde bir önceki okuma hâlâ görünüyor olabilir |
| **imCO2** | **%0.0** | **Hiç yakalanmıyor** - `imCO2`'nin kendi yerel kümesinde bile label/value için yeterli bir alan sıçraması bulunamıyor (ayrı, henüz çözülmemiş bir sorun) |

Bu sayılar **gerçek pipeline'ın gerçek davranışını** yansıtıyor - düzeltilmedi,
olduğu gibi raporlandı. `roi_merge.py`'deki kümeleme düzeltmesinin detayları ve
kök sebep analizi için ana projedeki `README.md`'nin "Label/value matching"
bölümüne bakın.
