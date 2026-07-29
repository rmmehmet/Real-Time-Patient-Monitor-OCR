# -*- coding: utf-8 -*-
"""
vlm_bbox_state_test.py
=======================
Standalone test script: probes Florence-2-base against a patient-monitor video (default
media/MH Vitals.mp4) to locate the monitor's vital-sign labels as bounding boxes, re-querying
on a fixed VIDEO-TIMESTAMP interval (not wall-clock). Fully standalone - does not import
anything from pc_pipeline/ (config.py, pipeline.py, app.py, etc.).

Originally probed moondream2, which also offered a free-form .query() API for a screen-state
(NORMAL/PAUSED/ALARM) classification. Florence-2-base was swapped in because moondream2 was too
heavy - but Florence-2 only exposes fixed task tokens (<OD>, <CAPTION_TO_PHRASE_GROUNDING>,
captioning, OCR, segmentation), not free-form instruction-following, so it cannot answer an
arbitrary classification question the way moondream2's .query() could. Per an explicit decision,
screen-state classification was dropped entirely - this script is bbox-location-only now.

Label bboxes use <OCR_WITH_REGION> (reads every text span on screen in one call, then matches
recognized spans against EXPECTED_LABELS) rather than <CAPTION_TO_PHRASE_GROUNDING> (tried first,
but grounding a bare abbreviation like "HR" as if it were a describable visual object performed
poorly - it often fell back to a box covering the whole frame instead of the actual label text).

Requires (NOT in the project's requirements.txt - manual install only for this
experiment):
    pip install torch transformers pillow einops timm

Usage:
    python pc_pipeline/vlm_experiments/vlm_bbox_state_test.py --video "media/MH Vitals.mp4" --interval 5

Keyboard: 'q' quit, 'space' manual pause/resume (independent of the VLM-triggered
blocking pause during a VLM turn).

See docs/superpowers/specs/2026-07-29-vlm-bbox-state-test-design.md for the full design
(state-classification sections of that spec no longer apply after this model swap).
"""

import argparse
import sys

import cv2

EXPECTED_LABELS = ["HR", "SpO2", "Pulse", "NBP", "etCO2", "awRR", "Tperi"]

_OCR_TASK = "<OCR_WITH_REGION>"


def _quad_to_bbox(quad):
    """Florence-2's OCR_WITH_REGION returns an 8-value quad
    [x1,y1,x2,y2,x3,y3,x4,y4] per text span - collapse to an axis-aligned
    [x_min, y_min, x_max, y_max] box for drawing."""
    xs = quad[0::2]
    ys = quad[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def _normalize_text(text):
    """Uppercase, alphanumeric-only - lets 'SpO2' match an OCR read of
    'Sp02' or 'SPO2' without needing a fuzzy-matching dependency."""
    return "".join(ch for ch in text.upper() if ch.isalnum())


def load_model(model_id):
    """Lazy import - torch/transformers are only required when this script
    actually runs (see the module docstring for the manual install command;
    these are intentionally NOT in the project's requirements.txt). Returns
    (model, processor) - Florence-2 needs both (unlike moondream2, which
    bundled everything behind the model object alone)."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor
        from PIL import Image  # noqa: F401 - validates Pillow is installed up front
    except ImportError as exc:
        print("HATA: bu script icin ek bagimliliklar gerekli:")
        print("    pip install torch transformers pillow einops timm")
        print(f"(eksik: {exc})")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[VLM] {model_id} yukleniyor ({device})...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch_dtype, trust_remote_code=True
    ).to(device)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    print("[VLM] model hazir.")
    return model, processor


def locate_labels(model, processor, pil_image, labels):
    """Calls Florence-2's <OCR_WITH_REGION> task ONCE per turn - reads every
    text span on screen with its quad box, then matches each of `labels`
    against the recognized spans by normalized (uppercased, alphanumeric-only)
    containment. This reads the monitor's actual on-screen text directly,
    instead of phrase-grounding a bare abbreviation as if it were a
    describable visual object (which Florence-2's <CAPTION_TO_PHRASE_GROUNDING>
    handled poorly for labels like "HR"/"SpO2" - often falling back to a
    box covering the whole frame). Returns {label: [x1, y1, x2, y2]} in pixel
    coordinates for whichever labels matched some recognized span - a label
    with no match is simply absent from the dict, not an error. Any exception
    from the OCR call itself propagates to the caller (main()'s existing
    per-turn try/except), matching how every other VLM-call failure in this
    script is handled - a failed OCR call fails the whole turn rather than
    silently returning zero boxes as if it had succeeded."""
    import torch

    device = model.device
    torch_dtype = model.dtype

    inputs = processor(text=_OCR_TASK, images=pil_image, return_tensors="pt").to(
        device, torch_dtype
    )
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3,
        )
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(
        generated_text, task=_OCR_TASK, image_size=(pil_image.width, pil_image.height)
    )
    quad_boxes = parsed[_OCR_TASK]["quad_boxes"]
    ocr_texts = parsed[_OCR_TASK]["labels"]

    boxes = {}
    for label in labels:
        normalized_label = _normalize_text(label)
        for quad, text in zip(quad_boxes, ocr_texts):
            normalized_text = _normalize_text(text)
            if normalized_label and (
                normalized_label in normalized_text or normalized_text in normalized_label
            ):
                boxes[label] = _quad_to_bbox(quad)
                break
    return boxes


def draw_overlay(frame, boxes, last_vlm_t):
    """Returns a NEW annotated frame (does not mutate `frame`) - draws every
    entry in `boxes` as a rectangle + label, plus a persistent top-left text
    block with the last-update timestamp. Called every displayed frame
    regardless of whether a VLM turn just ran, so the boxes visibly hold still
    between VLM turns and only jump/update exactly when the caller passes in
    new values."""
    display = frame.copy()

    for label, (x1, y1, x2, y2) in boxes.items():
        pt1 = (int(x1), int(y1))
        pt2 = (int(x2), int(y2))
        cv2.rectangle(display, pt1, pt2, (255, 0, 255), 2)
        cv2.putText(display, label, (pt1[0], max(pt1[1] - 6, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

    cv2.putText(display, f"Son VLM guncelleme: t={last_vlm_t:.1f}s", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    return display


def parse_args():
    parser = argparse.ArgumentParser(description="VLM bbox test probe (Florence-2)")
    parser.add_argument("--video", default="media/MH Vitals.mp4", help="Video file path")
    parser.add_argument("--interval", type=float, default=5.0,
                         help="Seconds of VIDEO timestamp between VLM turns")
    parser.add_argument("--model-id", default="microsoft/Florence-2-base", help="HF model id")
    return parser.parse_args()


def main():
    args = parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"HATA: video acilamadi: {args.video}")
        sys.exit(1)

    model, processor = load_model(args.model_id)

    paused = False
    boxes = {}
    last_vlm_t = -1.0  # negatif -> ilk karede hemen bir VLM turu tetiklenir
    frame = None

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("Video bitti.")
                break

        video_t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

        if video_t - last_vlm_t >= args.interval:
            waiting_frame = draw_overlay(frame, boxes, last_vlm_t)
            cv2.putText(waiting_frame, "VLM sorgulaniyor...", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            cv2.imshow("VLM bbox test", waiting_frame)
            cv2.waitKey(1)

            try:
                from PIL import Image
                pil_image = Image.fromarray(frame[:, :, ::-1])  # BGR -> RGB
                boxes = locate_labels(model, processor, pil_image, EXPECTED_LABELS)
                last_vlm_t = video_t
                print(f"[VLM] t={video_t:.1f}s -> {len(boxes)}/{len(EXPECTED_LABELS)} etiket")
            except Exception as exc:
                print(f"[VLM] tur basarisiz, onceki degerler korunuyor: {exc}")

        display = draw_overlay(frame, boxes, last_vlm_t)
        cv2.imshow("VLM bbox test", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            paused = not paused

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
