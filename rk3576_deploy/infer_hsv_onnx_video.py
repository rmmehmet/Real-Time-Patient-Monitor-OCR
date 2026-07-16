# -*- coding: utf-8 -*-
"""
infer_hsv_onnx_video.py
=========================
Ana projedeki (real-time-ocr) HSV renk maskeleme yaklasimini, bu klasorde
donusturulmus PaddleOCR modelleriyle (varsayilan: det.onnx + rec.onnx;
RKNN simulator icin --engine rknn-sim; RK3576 KARTI icin --engine board)
birlestiren TEK dosyalik test scripti.

Akis (ana projenin pipeline.py + color_masks.py mantigiyla BIREBIR ayni):
    1) Frame'den 5 renk kanali (green/yellow/red/white/gray) icin HSV maskesi
       cikar, hepsini TEK bir goruntude birlestir (bitwise_or) - boylece
       detection SADECE BIR KEZ calisir (ana projenin ana optimizasyonu,
       bkz. ../color_masks.py::build_combined_mask).
    2) Bu birlesik (renkli metin disi her sey siyah) goruntuyu det modeline ver.
    3) Cikan her kutuyu AYNI birlesik goruntuden kirp (orijinal frame'den DEGIL -
       ana proje de boyle yapiyor: sadece renkli metin taniniyor, arka plandaki
       tesadufen benzer metin yok sayiliyor).
    4) Her kirpmayi rec modeline ver, CTC decode ile metni cikar.
    5) Kutu+metni orijinal frame uzerine ciz, goster/kaydet.

Pre/post-processing fonksiyonlari bu klasordeki pp_ocr_pre_post.py'den AYNEN
kullanilir (export/build sirasinda kullanilan sabitlerle - DET_INPUT_SHAPE,
REC_INPUT_SHAPE, DB_* esikleri - birebir tutarli olmasi icin; bu dosyayi
degistirmeden calistir, aksi halde export/inference preprocessing'i birbirinden
sapar - bkz. model_conversion/docs/08_accuracy_pitfalls_checklist.md).

KULLANIM (ONNX ile, Windows'ta da calisir - onnxruntime taşınabilir):
    python infer_hsv_onnx_video.py \
        --video "../model_conversion/media/MH Vitals.mp4" \
        --det-model ./onnx_out/det.onnx --rec-model ./onnx_out/rec.onnx \
        --char-dict ./latin_dict.txt

KULLANIM (RKNN simulator ile - SADECE WSL/Linux, rknn-toolkit2 kurulu ortamda):
    python infer_hsv_onnx_video.py --engine rknn-sim \
        --video "../model_conversion/media/MH Vitals.mp4" \
        --det-model ./onnx_out/det.onnx --rec-model ./onnx_out/rec.onnx \
        --char-dict ./latin_dict.txt
    (NOT: rknn-sim modu --det-model/--rec-model olarak YINE .onnx yollarini
    ister, cunku onceden export edilmis .rknn dosyasini load_rknn ile yeniden
    yuklemek simulator'da CALISMAZ - rknn-toolkit2 bu asamada 'load_xxx + build'
    ile ayni oturumda yeniden derlenmesini zorunlu kilar. build_det_rknn.py'nin
    kullandigi AYNI config (FP16, mean/std=None) burada da kullanilir, boylece
    board'a giden .rknn ile bu simulator testi arasinda fark olmaz.)

KULLANIM (GERCEK RK3576 KARTI uzerinde - rknn-toolkit-lite2/rknnlite kurulu ortamda):
    python3 infer_hsv_onnx_video.py --engine board \
        --video 0 --det-model ./det.rknn --rec-model ./rec.rknn \
        --char-dict ./latin_dict.txt --no-display
    (Bu mod dogrudan onceden export edilmis .rknn dosyalarini rknnlite.api.RKNNLite
    ile yukler - rknn-sim'deki 'yeniden build' kisitlamasi board runtime'inda
    YOK, gercek .rknn dosyasi oldugu gibi calisir. Ekran yoksa --no-display kullan,
    GUI kutuphaneleri kurulu degilse opencv-python-headless tercih edilebilir.)

Tuslar (--no-display verilmediginde): q=cikis, space=duraklat/devam,
    1-5=renk kanali ac/kapa (green/yellow/red/white/gray)
"""
import argparse
import time

import cv2
import numpy as np

from pp_ocr_pre_post import (
    DET_INPUT_SHAPE, REC_INPUT_SHAPE,
    det_preprocess, det_postprocess,
    rec_preprocess, ctc_greedy_decode,
    get_rotate_crop_image,
)

# ---------------------------------------------------------------------------
# HSV renk maskeleri - ana projenin color_masks.py ile BIREBIR ayni esikler
# ---------------------------------------------------------------------------
def _mask(hsv, low, high):
    return cv2.inRange(hsv, np.array(low), np.array(high))


def build_combined_mask(frame_bgr: np.ndarray, active_channels: dict) -> np.ndarray:
    """../color_masks.py::build_all_masks + build_combined_mask ile ayni mantik,
    tek fonksiyonda birlestirildi (ara maskeleri saklamiyoruz, sadece birlesigi)."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    combined_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

    if active_channels.get("green", True):
        combined_mask |= _mask(hsv, [50, 25, 25], [70, 255, 255])
    if active_channels.get("yellow", True):
        combined_mask |= _mask(hsv, [25, 80, 80], [40, 255, 255])
    if active_channels.get("red", True):
        combined_mask |= _mask(hsv, [0, 70, 50], [10, 255, 255])
        combined_mask |= _mask(hsv, [170, 70, 50], [180, 255, 255])
    if active_channels.get("white", True):
        combined_mask |= _mask(hsv, [0, 0, 168], [172, 111, 255])
    if active_channels.get("gray", True):
        combined_mask |= _mask(hsv, [0, 0, 115], [180, 25, 135])

    return cv2.bitwise_and(frame_bgr, frame_bgr, mask=combined_mask)


# ---------------------------------------------------------------------------
# Model motoru soyutlamasi (onnx / rknn-sim / board) - ayni arayuz, tek kod yolu
# ---------------------------------------------------------------------------
class OnnxEngine:
    def __init__(self, det_path: str, rec_path: str):
        import onnxruntime as ort

        self.det = ort.InferenceSession(det_path, providers=["CPUExecutionProvider"])
        self.rec = ort.InferenceSession(rec_path, providers=["CPUExecutionProvider"])
        self._det_input = self.det.get_inputs()[0].name
        self._rec_input = self.rec.get_inputs()[0].name

    def run_det(self, x: np.ndarray) -> np.ndarray:
        return self.det.run(None, {self._det_input: x})[0]

    def run_rec(self, x: np.ndarray) -> np.ndarray:
        return self.rec.run(None, {self._rec_input: x})[0]

    def close(self) -> None:
        pass


class RknnSimEngine:
    """RKNN simulator (WSL/x86, rknn-toolkit2 - rknn-toolkit-lite2 DEGIL).

    ONEMLI: onceden export edilmis .rknn dosyasini load_rknn ile yeniden
    yuklemek simulator'da CALISMAZ (bu proje icinde pipeline_convert_and_verify.py
    ADIM 4'te tam olarak bu hatayla karsilasildi: "not support inference on the
    simulator, please set target first / use load_xxx & build instead of
    load_rknn"). Bu yuzden burada build_det_rknn.py/build_rec_rknn.py ile AYNI
    config'i (FP16, mean/std=None) kullanarak ONNX'ten AYNI OTURUMDA yeniden
    build ediyoruz - board'a giden .rknn ile sayisal olarak ayni model.
    """

    def __init__(self, det_onnx: str, rec_onnx: str):
        from rknn.api import RKNN

        det_h, det_w = DET_INPUT_SHAPE
        rec_h, rec_w = REC_INPUT_SHAPE

        self.det = RKNN(verbose=False)
        self.det.config(target_platform="rk3576", mean_values=None, std_values=None)
        if self.det.load_onnx(model=det_onnx, input_size_list=[[1, 3, det_h, det_w]]) != 0:
            raise RuntimeError(f"det load_onnx basarisiz: {det_onnx}")
        if self.det.build(do_quantization=False) != 0:
            raise RuntimeError("det build basarisiz")
        if self.det.init_runtime() != 0:
            raise RuntimeError("det init_runtime basarisiz")

        self.rec = RKNN(verbose=False)
        self.rec.config(target_platform="rk3576", mean_values=None, std_values=None)
        if self.rec.load_onnx(model=rec_onnx, input_size_list=[[1, 3, rec_h, rec_w]]) != 0:
            raise RuntimeError(f"rec load_onnx basarisiz: {rec_onnx}")
        if self.rec.build(do_quantization=False) != 0:
            raise RuntimeError("rec build basarisiz")
        if self.rec.init_runtime() != 0:
            raise RuntimeError("rec init_runtime basarisiz")

    def run_det(self, x: np.ndarray) -> np.ndarray:
        # data_format='nchw' ZORUNLU: rknn-toolkit2'nin inference() varsayilani
        # 'nhwc'dir (kendi docstring'inde dogrulandi); pp_ocr_pre_post.py'nin
        # urettigi tensor NCHW oldugu icin bu parametre verilmezse RKNN veriyi
        # sessizce yanlis eksende yorumlar (hata firlatmaz, sonuc bozuk cikar -
        # "sonuclar kotu" belirtisinin kok nedeni buydu).
        return self.det.inference(inputs=[x], data_format="nchw")[0]

    def run_rec(self, x: np.ndarray) -> np.ndarray:
        return self.rec.inference(inputs=[x], data_format="nchw")[0]

    def close(self) -> None:
        self.det.release()
        self.rec.release()


class BoardEngine:
    """Gercek RK3576 karti icin - rknn-toolkit-lite2 (rknnlite paketi).

    rknn-sim'deki kisitlama (onceden export edilmis .rknn'i yeniden yuklemek
    simulator'da calismamasi) burada YOK - rknnlite tam olarak bunun icin var:
    onceden build edilmis .rknn dosyasini oldugu gibi NPU'da calistirir.
    """

    def __init__(self, det_rknn: str, rec_rknn: str):
        from rknnlite.api import RKNNLite

        self.det = self._load(RKNNLite, det_rknn)
        self.rec = self._load(RKNNLite, rec_rknn)

    @staticmethod
    def _load(RKNNLite, path: str):
        engine = RKNNLite()
        if engine.load_rknn(path) != 0:
            raise RuntimeError(f"load_rknn basarisiz: {path}")
        if engine.init_runtime() != 0:
            raise RuntimeError(f"init_runtime basarisiz: {path}")
        return engine

    def run_det(self, x: np.ndarray) -> np.ndarray:
        # bkz. RknnSimEngine'deki data_format notu - rknnlite ayni API'yi paylasir
        return self.det.inference(inputs=[x], data_format="nchw")[0]

    def run_rec(self, x: np.ndarray) -> np.ndarray:
        return self.rec.inference(inputs=[x], data_format="nchw")[0]

    def close(self) -> None:
        self.det.release()
        self.rec.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True, help="Video dosyasi / kamera index / RTSP url")
    parser.add_argument("--engine", choices=["onnx", "rknn-sim", "board"], default="onnx")
    parser.add_argument("--det-model", required=True, help="engine=onnx/rknn-sim -> det.onnx; engine=board -> det.rknn")
    parser.add_argument("--rec-model", required=True, help="engine=onnx/rknn-sim -> rec.onnx; engine=board -> rec.rknn")
    parser.add_argument("--char-dict", required=True, help="latin_dict.txt / ppocr_keys_v1.txt")
    parser.add_argument("--save", default=None, help="Kaydedilecek .mp4 yolu (opsiyonel)")
    parser.add_argument("--no-display", action="store_true", help="GUI penceresi acma (WSL headless icin)")
    args = parser.parse_args()

    with open(args.char_dict, "r", encoding="utf-8") as f:
        char_dict = ["blank"] + [line.strip("\n") for line in f]

    if args.engine == "onnx":
        engine = OnnxEngine(args.det_model, args.rec_model)
    elif args.engine == "rknn-sim":
        engine = RknnSimEngine(args.det_model, args.rec_model)
    else:
        engine = BoardEngine(args.det_model, args.rec_model)

    active_channels = {"green": True, "yellow": True, "red": True, "white": True, "gray": True}
    key_to_channel = {ord("1"): "green", ord("2"): "yellow", ord("3"): "red", ord("4"): "white", ord("5"): "gray"}

    source = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {args.video}")

    writer = None
    if args.save:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    paused = False
    prev_time = time.time()
    frame = None

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    print("Video bitti / kamera koptu.")
                    break

            combined = build_combined_mask(frame, active_channels)

            det_input, meta = det_preprocess(combined)
            det_out = engine.run_det(det_input)
            boxes = det_postprocess(det_out, meta)

            output = frame.copy()
            for box in boxes:
                crop = get_rotate_crop_image(combined, box)
                if crop.size == 0:
                    continue
                rec_input = rec_preprocess(crop)
                rec_out = engine.run_rec(rec_input)
                text, conf = ctc_greedy_decode(rec_out, char_dict)
                if not text:
                    continue
                pts = box.astype(np.int32)
                cv2.polylines(output, [pts], True, (0, 255, 0), 2)
                cv2.putText(
                    output, f"{text} ({conf:.2f})", tuple(pts[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA,
                )

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            status = "PAUSED" if paused else f"FPS: {fps:.1f}"
            cv2.putText(output, status, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

            if writer is not None:
                writer.write(output)

            if not args.no_display:
                cv2.imshow(f"HSV + OCR ({args.engine})", output)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord(" "):
                    paused = not paused
                elif key in key_to_channel:
                    ch = key_to_channel[key]
                    active_channels[ch] = not active_channels[ch]
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        engine.close()


if __name__ == "__main__":
    main()
