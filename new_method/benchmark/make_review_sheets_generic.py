# -*- coding: utf-8 -*-
"""
make_review_sheets_generic.py
==============================
make_review_sheets.py'nin cok-videolu genellestirilmis hali. Her video kendi
crop/resize/grid ayarlariyla `VIDEOS` sozlugunde tanimlanir; ayni "contact
sheet" yontemiyle (Claude'un OCR'a guvenmeden gozle ground truth uretebilmesi
icin) frames_review/<key>/sheet_NNNN.png dosyalarini yazar.

Kullanim: python make_review_sheets_generic.py <key>
"""
import cv2
import os
import sys
from PIL import Image, ImageDraw

BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "media")
OUT_BASE = os.path.join(os.path.dirname(__file__), "frames_review")
LABEL_H = 26

VIDEOS = {
    "anesthesia": {
        "path": os.path.join(BASE_DIR, "Anesthesia Scenario.mp4"),
        "crop": (0, 625, 0, 1276),  # y0,y1,x0,x1 - button bar disarida
        "resize": (640, 313),
        "grid": (4, 5),
    },
    "hospital2": {
        "path": os.path.join(BASE_DIR, "Hospital Monitor Part 2 - ICU.mp4"),
        "crop": (0, 620, 0, 1036),
        "resize": (520, 311),
        "grid": (4, 5),
    },
}


def extract_tile(frame, t, resize):
    y0, y1, x0, x1 = cfg["crop"]
    crop = frame[y0:y1, x0:x1]
    small = cv2.resize(crop, resize, interpolation=cv2.INTER_AREA)
    small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    w, h = resize
    img = Image.new("RGB", (w, h + LABEL_H), (30, 30, 30))
    img.paste(Image.fromarray(small_rgb), (0, LABEL_H))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, w, LABEL_H], fill=(50, 50, 50))
    draw.text((8, 5), f"t={t}s", fill=(255, 255, 0))
    return img


def main(key):
    global cfg
    cfg = VIDEOS[key]
    out_dir = os.path.join(OUT_BASE, key)
    os.makedirs(out_dir, exist_ok=True)

    grid_cols, grid_rows = cfg["grid"]
    per_sheet = grid_cols * grid_rows

    cap = cv2.VideoCapture(cfg["path"])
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
        tiles.append(extract_tile(frame, t, cfg["resize"]))
    cap.release()

    print(f"{len(tiles)} tile hazir, {per_sheet} tanesi bir sheet'te -> {-(-len(tiles)//per_sheet)} sheet")

    tile_w, tile_h = tiles[0].size
    for sheet_idx in range(0, len(tiles), per_sheet):
        batch = tiles[sheet_idx:sheet_idx + per_sheet]
        sheet = Image.new("RGB", (tile_w * grid_cols, tile_h * grid_rows), (0, 0, 0))
        for i, tile in enumerate(batch):
            r, c = divmod(i, grid_cols)
            sheet.paste(tile, (c * tile_w, r * tile_h))
        out_path = os.path.join(out_dir, f"sheet_{sheet_idx // per_sheet:04d}.png")
        sheet.save(out_path)

    print(f"Yazildi: {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1])
