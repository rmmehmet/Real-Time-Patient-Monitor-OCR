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

pp_ocr_pre_post.py'nin urettigi tensorler HER ZAMAN NHWC'dir (2026-07-22'de
NCHW'den degistirildi - bkz. o dosyanin docstring'i: RKNN NPU'su convolution'lari
native olarak NHWC'de calistirir, NCHW beslemek her inference'ta runtime'in
kendi icinde ekstra bir transpose yapmasina yol aciyordu). Bu yuzden
RknnSimEngine/BoardEngine.inference() cagrilarinda data_format="nhwc"
kullaniliyor (bkz. asagidaki not).
"""
import numpy as np

from pp_ocr_pre_post import DET_INPUT_SHAPE, REC_INPUT_SHAPE

# ../model_conversion/paddle_to_onnx.py + onnx_to_rknn.py'nin --rec-batch
# varsayilaniYLA (8) BIREBIR ayni olmali - rec.onnx/rec.rknn artik bu sabit
# batch boyutuyla export ediliyor (dinamik batch YOK). 2026-07-22'de "once
# dogruluk" fazi tamamlandiktan sonra performans fazinda batch=1'den 8'e
# geri alindi - deepghs/paddleocr kaynakli rec ONNX'inden batch=8 RKNN
# yeniden export edildi, Paddle-native ile 57/57 kutuda birebir ayni metin
# uretti (bkz. docs/superpowers/plans/2026-07-22-rk3576-fps-optimization.md).
REC_BATCH_SIZE_DEFAULT = 8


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
        # data_format='nhwc': pp_ocr_pre_post.py artik NHWC tensor uretiyor
        # (2026-07-22) - RKNN'in kendi native NPU sirasiyla ayni, bu yuzden
        # runtime her inference'ta ekstra bir transpose yapmiyor (eskiden
        # data_format='nchw' + NCHW tensor ile bu transpose her karede
        # yapiliyordu - bkz. modulun ust docstring'i). WSL rknn-toolkit2
        # simulator'da dogrulandi: ayni mantiksal veriyi NCHW+'nchw' ile de
        # NHWC+'nhwc' ile de besleyince cikti bit-bit ayni (max fark 0.0).
        return self.det.inference(inputs=[x], data_format="nhwc")[0]

    def run_rec(self, x: np.ndarray) -> np.ndarray:
        return self.rec.inference(inputs=[x], data_format="nhwc")[0]

    def close(self) -> None:
        self.det.release()
        self.rec.release()


class BoardEngine:
    """Gercek RK3576 karti icin - rknn-toolkit-lite2 (rknnlite paketi).

    rknn-sim'deki kisitlama (onceden export edilmis .rknn'i yeniden yuklemek
    simulator'da calismamasi) burada YOK - rknnlite tam olarak bunun icin var:
    onceden build edilmis .rknn dosyasini oldugu gibi NPU'da calistirir.

    core: 2026-07-22'de kartta `dir(RKNNLite)` ile DOGRULANDI (rknn-toolkit-lite2
    2.3.2, commit 1482e03) - su NPU_CORE_* sabitleri gercekten mevcut:
    NPU_CORE_0, NPU_CORE_1, NPU_CORE_2, NPU_CORE_0_1, NPU_CORE_0_1_2,
    NPU_CORE_ALL, NPU_CORE_AUTO. Resmi RK3576 datasheet'i NPU'yu TEK blok
    olarak cizip cekirdek sayisi vermiyor (RK3588'in datasheet'lerindeki gibi
    ayri Core0/1/2 kutulari yok) - bu yuzden fiziksel cekirdek sayisi belgeden
    degil, kullanicinin kendi board profiling'inden (Core0 + Core1 kullanim
    yuzdesi raporlayan bir izleme araci - en az 2 gercek cekirdek oldugunun
    ampirik kaniti) cikarildi. NPU_CORE_2/NPU_CORE_0_1_2'nin gercekten
    3. bir fiziksel cekirdege mi karsilik geldigi, yoksa SDK'nin RK3588 ile
    paylastigi enum yuzeyinde bir kalintı mi oldugu KARTTA denenmeden
    bilinemez.

    Pipeline hala tamamen SENKRON (det bitmeden rec baslamiyor, hicbir zaman
    ayni anda iki inference calismiyor) - bu yuzden det/rec'i FARKLI
    core'lara pinlemenin (orn. det=NPU_CORE_0, rec=NPU_CORE_1) su anki
    mimaride HICBIR faydasi yok (bu, gercek paralellik icin pipelining/
    threading gerektirir - kapsam disi, mimari degismeyecek). Bunun yerine
    HER IKI motora da AYNI cok-cekirdekli mask veriliyor - "0_1" gibi bir
    mask, TEK bir modelin TEK bir inference cagrisini birden fazla corea
    ICTEN boler (data-parallel), pipeline'in senkron kalmasindan bagimsiz
    calisir. "all"/"0_1"/"0_1_2" HER ZAMAN daha hizli olmayabilir (kucuk
    modelleri birden fazla corea bolmenin senkronizasyon maliyeti,
    kazandigi paralellikten fazla olabilir) - gercek olcum sart.
    """

    _CORE_MASK_NAMES = {
        "auto": "NPU_CORE_AUTO",
        "0": "NPU_CORE_0",
        "1": "NPU_CORE_1",
        "2": "NPU_CORE_2",
        "0_1": "NPU_CORE_0_1",
        "0_1_2": "NPU_CORE_0_1_2",
        "all": "NPU_CORE_ALL",
    }

    def __init__(self, det_rknn: str, rec_rknn: str, core: str = "auto"):
        from rknnlite.api import RKNNLite

        core_mask = self._resolve_core_mask(RKNNLite, core)
        self.det = self._load(RKNNLite, det_rknn, core_mask)
        self.rec = self._load(RKNNLite, rec_rknn, core_mask)

    @classmethod
    def _resolve_core_mask(cls, RKNNLite, core: str):
        """core CLI degerini (bkz. _CORE_MASK_NAMES) karsilik gelen
        RKNNLite.NPU_CORE_* sabitine cevirir - 2026-07-22'de kartta
        dogrulanan gercek sabit adlariyla (bkz. sinif docstring'i)."""
        try:
            attr_name = cls._CORE_MASK_NAMES[core]
        except KeyError:
            raise ValueError(f"Bilinmeyen --core degeri: {core!r} (secenekler: {sorted(cls._CORE_MASK_NAMES)})")
        return getattr(RKNNLite, attr_name)

    @staticmethod
    def _load(RKNNLite, path: str, core_mask):
        engine = RKNNLite()
        if engine.load_rknn(path) != 0:
            raise RuntimeError(f"load_rknn basarisiz: {path}")
        if engine.init_runtime(core_mask=core_mask) != 0:
            raise RuntimeError(f"init_runtime basarisiz: {path}")
        return engine

    def run_det(self, x: np.ndarray) -> np.ndarray:
        # bkz. RknnSimEngine'deki data_format notu - rknnlite ayni API'yi paylasir
        return self.det.inference(inputs=[x], data_format="nhwc")[0]

    def run_rec(self, x: np.ndarray) -> np.ndarray:
        return self.rec.inference(inputs=[x], data_format="nhwc")[0]

    def close(self) -> None:
        self.det.release()
        self.rec.release()


def build_engine(engine_name: str, det_model: str, rec_model: str, rec_batch_size: int = REC_BATCH_SIZE_DEFAULT, core: str = "auto"):
    """--engine secimine gore uygun motor sinifini olusturur (bkz. main script).

    rec_batch_size: sadece RknnSimEngine icin anlamli (bkz. o sinifin notu) -
    OnnxEngine/BoardEngine zaten kendi dosyalarinin (rec.onnx/rec.rknn) icine
    gomulu sabit batch boyutunu kullanir, run_rec()'e verilen tensorun ilk
    ekseni o dosyanin export edildigi boyutla eslesmek ZORUNDA (bkz.
    infer_hsv_onnx_video.py'nin REC_BATCH_SIZE sabiti).

    core: sadece BoardEngine icin anlamli (bkz. o sinifin notu) - "auto" veya
    "all". OnnxEngine/RknnSimEngine'in gercek NPU coru yok, bu parametreyi
    yok sayarlar.
    """
    if engine_name == "onnx":
        return OnnxEngine(det_model, rec_model)
    if engine_name == "rknn-sim":
        return RknnSimEngine(det_model, rec_model, rec_batch_size=rec_batch_size)
    if engine_name == "board":
        return BoardEngine(det_model, rec_model, core=core)
    raise ValueError(f"Bilinmeyen engine: {engine_name!r}")
