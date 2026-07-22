# -*- coding: utf-8 -*-
"""
engines.py
============
Detection/recognition modellerini calistiran motor siniflari. Ucu de ayni
arayuzu (run_det, run_rec, close) paylasir, boylece infer_hsv_onnx_video.py
hangi motorun kullanildigini bilmeden ayni kodu calistirabilir.

    OnnxEngine     -> onnxruntime (Windows dahil her yerde calisir)
    RknnSimEngine  -> rknn-toolkit2 simulator (SADECE WSL/Linux, PC tarafi)
    BoardEngine    -> rknn-toolkit-lite2 / rknnlite (SADECE gercek RK3576 karti)

pp_ocr_pre_post.py'nin urettigi tensorler HER ZAMAN NCHW'dir (bkz. o dosyanin
docstring'i) - bu yuzden RknnSimEngine/BoardEngine.inference() cagrilarinda
data_format="nchw" ZORUNLUDUR (bkz. asagidaki not).
"""
import numpy as np

from pp_ocr_pre_post import DET_INPUT_SHAPE, REC_INPUT_SHAPE

# ../model_conversion/paddle_to_onnx.py + onnx_to_rknn.py'nin --rec-batch
# varsayilaniYLA (1) BIREBIR ayni olmali - rec.onnx/rec.rknn artik bu sabit
# batch boyutuyla export ediliyor (dinamik batch YOK). Batching (>1) bu
# projenin "once dogruluk" fazinda kasitli olarak devre disi - performans
# optimizasyonu sonraki faza birakildi (bkz. README.md degisiklik gecmisi).
REC_BATCH_SIZE_DEFAULT = 1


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
    yuklemek simulator'da CALISMAZ ("not support inference on the simulator,
    please set target first / use load_xxx & build instead of load_rknn").
    Bu yuzden burada onnx_to_rknn.py ile AYNI config'i (FP16, mean/std=None)
    kullanarak ONNX'ten AYNI OTURUMDA yeniden build ediyoruz - board'a giden
    .rknn ile sayisal olarak ayni model.
    """

    def __init__(self, det_onnx: str, rec_onnx: str, rec_batch_size: int = REC_BATCH_SIZE_DEFAULT):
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

        # rec_batch_size, rec.onnx'in gercekten export edildigi sabit batch
        # boyutuyla (--rec-batch, bkz. model_conversion/paddle_to_onnx.py)
        # BIREBIR ayni olmali - RKNN dinamik batch desteklemedigi icin farkli
        # bir deger verilirse load_onnx burada shape uyusmazligindan patlar.
        self.rec = RKNN(verbose=False)
        self.rec.config(target_platform="rk3576", mean_values=None, std_values=None)
        if self.rec.load_onnx(model=rec_onnx, inputs=["x"], input_size_list=[[rec_batch_size, 3, rec_h, rec_w]]) != 0:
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


def build_engine(engine_name: str, det_model: str, rec_model: str, rec_batch_size: int = REC_BATCH_SIZE_DEFAULT):
    """--engine secimine gore uygun motor sinifini olusturur (bkz. main script).

    rec_batch_size: sadece RknnSimEngine icin anlamli (bkz. o sinifin notu) -
    OnnxEngine/BoardEngine zaten kendi dosyalarinin (rec.onnx/rec.rknn) icine
    gomulu sabit batch boyutunu kullanir, run_rec()'e verilen tensorun ilk
    ekseni o dosyanin export edildigi boyutla eslesmek ZORUNDA (bkz.
    infer_hsv_onnx_video.py'nin REC_BATCH_SIZE sabiti).
    """
    if engine_name == "onnx":
        return OnnxEngine(det_model, rec_model)
    if engine_name == "rknn-sim":
        return RknnSimEngine(det_model, rec_model, rec_batch_size=rec_batch_size)
    if engine_name == "board":
        return BoardEngine(det_model, rec_model)
    raise ValueError(f"Bilinmeyen engine: {engine_name!r}")
