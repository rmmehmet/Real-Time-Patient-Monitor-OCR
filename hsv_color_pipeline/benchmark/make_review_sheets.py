# -*- coding: utf-8 -*-
"""
make_review_sheets.py
======================
Bu script OCR icin degil - Claude'un videoyu GOZLE (OCR guvenmeden) okuyup
gercek ground truth uretebilmesi icin video karelerini "contact sheet"
(grid) resimlerine donusturur.

Her saniye icin bir kare alinir, waveform/basliksiz sadece vitals bolgesi
kirpilir (frame[55:625, 0:1280]), 2x kucultulur (640x285 - okunabilirligi
test edildi, tum degerler hala net), ustune "t=XXXs" etiketi eklenir, ve
GRID_SIZE kadar kare tek bir buyuk resimde (grid) birlestirilir.

Cikti: benchmark/frames_review/sheet_0000.png, sheet_0001.png, ...
Her sheet GRID_COLS x GRID_ROWS kadar kare icerir.
"""
import cv2
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIDEO_PATH = os.path.join(os.path.dirname(__file__), "..", "media", "MH Vitals.mp4")
OUT_DIR = os.path.join(os.path.dirname(__file__), "frames_review")
GRID_COLS = 4
GRID_ROWS = 5
PER_SHEET = GRID_COLS * GRID_ROWS
LABEL_H = 26

os.makedirs(OUT_DIR, exist_ok=True)


def extract_tile(frame, t):
    crop = frame[55:625, 0:1280]
    small = cv2.resize(crop, (640, 285), interpolation=cv2.INTER_AREA)
    small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    img = Image.new("RGB", (640, 285 + LABEL_H), (30, 30, 30))
    img.paste(Image.fromarray(small_rgb), (0, LABEL_H))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 640, LABEL_H], fill=(50, 50, 50))
    draw.text((8, 5), f"t={t}s", fill=(255, 255, 0))
    return img


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = int(total_frames / fps)

    tiles = []
    for t in range(duration_s + 1):
        frame_idx = int(round(t * fps))
        if frame_idx >= total_frames:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        tiles.append(extract_tile(frame, t))
    cap.release()

    print(f"{len(tiles)} tile hazir, {PER_SHEET} tanesi bir sheet'te -> {-(-len(tiles)//PER_SHEET)} sheet")

    tile_w, tile_h = tiles[0].size
    for sheet_idx in range(0, len(tiles), PER_SHEET):
        batch = tiles[sheet_idx:sheet_idx + PER_SHEET]
        sheet = Image.new("RGB", (tile_w * GRID_COLS, tile_h * GRID_ROWS), (0, 0, 0))
        for i, tile in enumerate(batch):
            r, c = divmod(i, GRID_COLS)
            sheet.paste(tile, (c * tile_w, r * tile_h))
        out_path = os.path.join(OUT_DIR, f"sheet_{sheet_idx // PER_SHEET:04d}.png")
        sheet.save(out_path)

    print(f"Yazildi: {OUT_DIR}")


if __name__ == "__main__":
    main()
