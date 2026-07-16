# -*- coding: utf-8 -*-
"""
paddle_to_onnx.py
====================
PaddleOCR inference modelini (Paddle .pdmodel/.pdiparams) sabit-shape ONNX'e
cevirir. Bu script, RK3576 kartina aktarilan det.rknn/rec.rknn modellerinin
GERCEKTE hangi adimlarla uretildigini birebir yansitir.

Neden iki asamali (export + optimize)?
    paddlepaddle 3.x ile gelen paddle2onnx surumu, --input_shape_dict
    parametresini export komutundan kaldirdi. Bu yuzden once paddle2onnx CLI
    ile DINAMIK shape'li ONNX export edilir, sonra ayri bir
    'paddle2onnx.optimize' adimiyla giris shape'i SABITLENIR (RKNN dinamik
    shape kabul etmedigi icin bu sabitleme sarttir).

KULLANIM:
    python paddle_to_onnx.py \
        --det-model-dir ./Multilingual_PP-OCRv4_det_infer \
        --rec-model-dir ./latin_PP-OCRv4_rec_infer \
        --det-onnx-out ./onnx_out/det.onnx \
        --rec-onnx-out ./onnx_out/rec.onnx

Varsayilan giris boyutlari (kartta calisan modellerle AYNI):
    Detection:   1x3x960x960
    Recognition: 1x3x48x320
"""
import argparse
import subprocess
import sys
from pathlib import Path

DET_INPUT_SHAPE = (960, 960)   # (H, W)
REC_INPUT_SHAPE = (48, 320)    # (H, W)


def export_to_onnx(model_dir: str, save_file: str, input_shape: tuple) -> None:
    """paddle2onnx ile dinamik shape export edip, paddle2onnx.optimize ile
    giris shape'ini sabitler.

    Args:
        model_dir: inference.pdmodel + inference.pdiparams iceren klasor.
        save_file: uretilecek .onnx dosyasinin yolu.
        input_shape: (H, W) - modelin sabitlenecek giris tensor boyutu.

    Raises:
        RuntimeError: paddle2onnx export ya da optimize adimi basarisiz olursa.
    """
    Path(save_file).parent.mkdir(parents=True, exist_ok=True)
    h, w = input_shape
    shape_str = "{'x':[1,3,%d,%d]}" % (h, w)

    export_cmd = [
        "paddle2onnx",
        "--model_dir", model_dir,
        "--model_filename", "inference.pdmodel",
        "--params_filename", "inference.pdiparams",
        "--save_file", save_file,
        "--opset_version", "11",
        "--enable_onnx_checker", "True",
    ]
    print(f"$ {' '.join(export_cmd)}")
    result = subprocess.run(export_cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"paddle2onnx export basarisiz (returncode={result.returncode})")

    optimize_cmd = [
        sys.executable, "-m", "paddle2onnx.optimize",
        "--input_model", save_file,
        "--output_model", save_file,
        "--input_shape_dict", shape_str,
    ]
    print(f"$ {' '.join(optimize_cmd)}")
    result = subprocess.run(optimize_cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"paddle2onnx.optimize basarisiz (returncode={result.returncode})")

    print(f"-> {save_file} yazildi (sabit giris: 1x3x{h}x{w})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--det-model-dir", required=True, help="Detection Paddle inference model klasoru")
    parser.add_argument("--rec-model-dir", required=True, help="Recognition Paddle inference model klasoru")
    parser.add_argument("--det-onnx-out", default="./onnx_out/det.onnx")
    parser.add_argument("--rec-onnx-out", default="./onnx_out/rec.onnx")
    parser.add_argument("--det-input-shape", nargs=2, type=int, default=list(DET_INPUT_SHAPE), metavar=("H", "W"))
    parser.add_argument("--rec-input-shape", nargs=2, type=int, default=list(REC_INPUT_SHAPE), metavar=("H", "W"))
    args = parser.parse_args()

    print("=== Detection: Paddle -> ONNX ===")
    export_to_onnx(args.det_model_dir, args.det_onnx_out, tuple(args.det_input_shape))

    print("\n=== Recognition: Paddle -> ONNX ===")
    export_to_onnx(args.rec_model_dir, args.rec_onnx_out, tuple(args.rec_input_shape))


if __name__ == "__main__":
    main()
