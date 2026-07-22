# -*- coding: utf-8 -*-
"""
paddle_to_onnx.py
====================
It converts the PaddleOCR inference model (Paddle .pdmodel/.pdiparams) to a fixed-shape ONNX model. 
This script exactly reflects the actual names used when generating the det.rknn/rec.rknn 
models deployed to the RK3576 board.

Why 2 steps?:
    With PaddlePaddle 3.x, the `--input_shape` parameter was removed 
    from the `paddle2onnx` export command. Consequently, an ONNX model with dynamic 
    shapes is first exported using the `paddle2onnx` CLI, and the input shape 
    is subsequently fixed via a separate `paddle2onnx.optimize` step 
    (this step is mandatory because RKNN does not support dynamic shapes).

PC ile birebir karsilastirilabilir sonuc icin PC'nin gercekte kullandigi (PaddleOCR'in
lang="en" icin kendi indirdigi) modeller kullanilmali - Multilingual/Latin DEGIL:
    Detection:   en_PP-OCRv3_det_infer   (PaddleOCR'da "en" icin v4 detection modeli
                 hic yayinlanmadi, PP-OCRv4 tablosunda bile "en" hala v3'e isaret eder)
    Recognition: en_PP-OCRv4_rec_infer   (PaddleOCR'in "en" icin yayinladigi en guncel
                 recognition modeli)

Usage:
    python paddle_to_onnx.py \
        --det-model-dir ./en_PP-OCRv3_det_infer \
        --rec-model-dir ./en_PP-OCRv4_rec_infer \
        --det-onnx-out ./onnx_out/det.onnx \
        --rec-onnx-out ./onnx_out/rec.onnx \
        --rec-batch 8

Default input dimensions (SAME as models running on the card):
    Detection:   1x3x960x960
    Recognition: Nx3x48x320  (N = --rec-batch, varsayilan 8)

Not: Detection batch HER ZAMAN 1 - video kare kare islenir, ayni anda birden fazla
kare det modeline verilmez. Recognition batch >1 anlamlidir cunku bir karede birden
fazla ROI (kirpma) TEK bir inference cagrisinda toplu islenebilir (bkz. rk3576_deploy/
infer_hsv_onnx_video.py'nin recognition asamasi - bu script'in urettigi rec.onnx/rec.rknn
ile AYNI batch boyutunu kullanacak sekilde guncellenmesi gerekir).
"""
import argparse
import subprocess
import sys
from pathlib import Path

# 2026-07-22 perf pass: 960x960 wasted ~44% of its pixels as black letterbox
# padding on this project's actual 1280x720 (16:9) footage. 544x960 (still a
# multiple of 32) fits that footage tightly (<1% waste) - see rk3576_deploy/
# pp_ocr_pre_post.py::DET_INPUT_SHAPE's note for the full requalification
# writeup. Override with --det-input-shape for a different-aspect-ratio source.
DET_INPUT_SHAPE = (544, 960)   # (H, W)
REC_INPUT_SHAPE = (48, 320)    # (H, W)
REC_BATCH_DEFAULT = 8


def print_model_info(name: str, model_dir: str, save_file: str, batch: int, h: int, w: int) -> None:
    """Konsola modelle ilgili ozet bilgi yazdirir - hangi Paddle modelinden
    uretildigi, sabit giris sekli ve cikan .onnx dosyasinin boyutu (MB).
    Dosyaya yazmiyor, sadece stdout - kullanicinin istedigi budur."""
    size_mb = Path(save_file).stat().st_size / (1024 * 1024)
    print(f"[{name}] kaynak Paddle modeli : {model_dir}")
    print(f"[{name}] cikan .onnx          : {save_file}")
    print(f"[{name}] giris sekli          : {batch}x3x{h}x{w}")
    print(f"[{name}] dosya boyutu         : {size_mb:.2f} MB")


def export_to_onnx(model_dir: str, save_file: str, input_shape: tuple, batch: int = 1) -> None:
    """Exports with a dynamic shape using
    paddle2onnx, then fixes the input shape using paddle2onnx.optimize.

    Args:
        model_dir: inference.pdmodel + inference.pdiparams folder.
        save_file: path to the output .onnx file.
        input_shape: (H, W) - the fixed input tensor dimensions.
        batch: sabitlenecek batch boyutu (det icin hep 1, rec icin --rec-batch).

    Raises:
        RuntimeError: if the export or optimization steps fail.
    """
    Path(save_file).parent.mkdir(parents=True, exist_ok=True)
    h, w = input_shape
    shape_str = "{'x':[%d,3,%d,%d]}" % (batch, h, w)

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
        raise RuntimeError(f"paddle2onnx export failed (returncode={result.returncode})")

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
        raise RuntimeError(f"paddle2onnx.optimize failed (returncode={result.returncode})")

    # paddle2onnx's raw export leaves a rank-mismatched Concat behind (a
    # scalar-vs-1D shape input to a reshape-parameter Concat) that ONNX
    # Runtime's loader hard-fails on with "Input tensor must have at least
    # 2 dimensions" - confirmed on both en_PP-OCRv4_rec_infer's batch=1 and
    # batch=8 exports, so it's not batch-size-dependent. RKNN's own ONNX
    # parser tolerates the same file and loads it fine, which is why this
    # went unnoticed until the model was loaded with plain onnxruntime.
    # onnxslim resolves it (verified: identical op counts otherwise, just
    # the broken Concat/Shape chain folded away) - run it unconditionally
    # so every .onnx this script produces is loadable by both onnxruntime
    # and rknn-toolkit2, not just the latter.
    slim_cmd = [sys.executable, "-m", "onnxslim", save_file, save_file]
    print(f"$ {' '.join(slim_cmd)}")
    result = subprocess.run(slim_cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"onnxslim failed (returncode={result.returncode})")

    print(f"-> {save_file} written (const input: {batch}x3x{h}x{w})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--det-model-dir", required=True, help="Detection Paddle inference model folder")
    parser.add_argument("--rec-model-dir", required=True, help="Recognition Paddle inference model folder")
    parser.add_argument("--det-onnx-out", default="./onnx_out/det.onnx")
    parser.add_argument("--rec-onnx-out", default="./onnx_out/rec.onnx")
    parser.add_argument("--det-input-shape", nargs=2, type=int, default=list(DET_INPUT_SHAPE), metavar=("H", "W"))
    parser.add_argument("--rec-input-shape", nargs=2, type=int, default=list(REC_INPUT_SHAPE), metavar=("H", "W"))
    parser.add_argument(
        "--rec-batch", type=int, default=REC_BATCH_DEFAULT,
        help=f"Recognition modelinin sabit batch boyutu (varsayilan: {REC_BATCH_DEFAULT}). "
             f"Detection HER ZAMAN batch=1 ile export edilir.",
    )
    args = parser.parse_args()

    det_h, det_w = args.det_input_shape
    rec_h, rec_w = args.rec_input_shape

    print("=== Detection: Paddle -> ONNX ===")
    export_to_onnx(args.det_model_dir, args.det_onnx_out, (det_h, det_w), batch=1)
    print_model_info("Detection", args.det_model_dir, args.det_onnx_out, 1, det_h, det_w)

    print("\n=== Recognition: Paddle -> ONNX ===")
    export_to_onnx(args.rec_model_dir, args.rec_onnx_out, (rec_h, rec_w), batch=args.rec_batch)
    print_model_info("Recognition", args.rec_model_dir, args.rec_onnx_out, args.rec_batch, rec_h, rec_w)


if __name__ == "__main__":
    main()
