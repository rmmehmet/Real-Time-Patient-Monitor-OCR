# -*- coding: utf-8 -*-
"""
onnx_to_rknn.py
==================
ONNX modelini (paddle_to_onnx.py ciktisi) RK3576 hedefli .rknn modeline
cevirir. Bu script, karta aktarilan det.rknn/rec.rknn modellerinin GERCEKTE
hangi ayarlarla uretildigini birebir yansitir.

Quantization YOK (do_quantization=False) -> model FP16 olarak build edilir.
mean_values=None, std_values=None -> normalize islemi modelin ICINE
GOMULMEZ; preprocessing (mean/std uygulama) tamamen inference tarafinda,
modelin DISINda yapilir (bkz. bu modellerle calisan inference script'i).

Bu script SADECE PC/x86 (rknn-toolkit2 kurulu) ortamda calisir - RK3576
kartinin kendisinde DEGIL (kartta rknn-toolkit-lite2/rknnlite kullanilir).

KULLANIM:
    python onnx_to_rknn.py \
        --det-onnx ./onnx_out/det.onnx --rec-onnx ./onnx_out/rec.onnx \
        --det-rknn-out ./rknn_out/det.rknn --rec-rknn-out ./rknn_out/rec.rknn

Varsayilan giris boyutlari (paddle_to_onnx.py ile AYNI olmak zorunda):
    Detection:   1x3x960x960
    Recognition: 1x3x48x320
"""
import argparse
from pathlib import Path

DET_INPUT_SHAPE = (960, 960)   # (H, W)
REC_INPUT_SHAPE = (48, 320)    # (H, W)


def convert_to_rknn(onnx_path: str, save_path: str, input_size_list: list) -> None:
    """ONNX modelini FP16 .rknn modeline cevirir (quantization yok).

    Args:
        onnx_path: paddle_to_onnx.py ile uretilmis .onnx dosyasi.
        save_path: uretilecek .rknn dosyasinin yolu.
        input_size_list: [1, 3, H, W] - onnx modelinin sabit giris shape'i.

    Raises:
        RuntimeError: load_onnx/build/export_rknn adimlarindan biri basarisiz olursa.
    """
    from rknn.api import RKNN

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    rknn = RKNN(verbose=True)
    rknn.config(target_platform="rk3576", mean_values=None, std_values=None)

    if rknn.load_onnx(model=onnx_path, input_size_list=[input_size_list]) != 0:
        raise RuntimeError(f"load_onnx basarisiz: {onnx_path}")
    if rknn.build(do_quantization=False) != 0:
        raise RuntimeError(f"build basarisiz: {onnx_path}")
    if rknn.export_rknn(save_path) != 0:
        raise RuntimeError(f"export_rknn basarisiz: {save_path}")
    rknn.release()

    print(f"-> {save_path} yazildi (FP16, giris: {input_size_list})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--det-onnx", required=True)
    parser.add_argument("--rec-onnx", required=True)
    parser.add_argument("--det-rknn-out", default="./rknn_out/det.rknn")
    parser.add_argument("--rec-rknn-out", default="./rknn_out/rec.rknn")
    parser.add_argument("--det-input-shape", nargs=2, type=int, default=list(DET_INPUT_SHAPE), metavar=("H", "W"))
    parser.add_argument("--rec-input-shape", nargs=2, type=int, default=list(REC_INPUT_SHAPE), metavar=("H", "W"))
    args = parser.parse_args()

    det_h, det_w = args.det_input_shape
    rec_h, rec_w = args.rec_input_shape

    print("=== Detection: ONNX -> RKNN ===")
    convert_to_rknn(args.det_onnx, args.det_rknn_out, [1, 3, det_h, det_w])

    print("\n=== Recognition: ONNX -> RKNN ===")
    convert_to_rknn(args.rec_onnx, args.rec_rknn_out, [1, 3, rec_h, rec_w])


if __name__ == "__main__":
    main()
