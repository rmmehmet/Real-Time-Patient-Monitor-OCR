# -*- coding: utf-8 -*-
"""
bootstrap_vlm.py
=================
Optional Florence-2 cold-start hint - runs `<OCR_WITH_REGION>` ONCE, in a
background thread, whenever the pipeline enters (or re-enters) COLD mode.
Its result is a coarse regional prior (e.g. "top strip looks like a
header", "this box looks like a button bar") meant for a FUTURE, more
geometry-aware classifier - `classify_frame()` never reads it. The native
PaddleOCR + role-classifier cold path is the only thing that actually
builds a reference; this deliberately never blocks it and is designed to
lose the race every time (Florence-2 inference takes seconds, native
cold-detect+classify takes a fraction of a second) - see the project
brief's own explicit framing: this is scaffolding for later, not a
functional part of Faz A/B's real-time reading.

Never imports torch/transformers at module load time - only inside
`_ensure_loaded()`, so importing this module (or importing anything that
imports it) never requires a GPU-capable ML stack to be installed. Any
failure (no internet, no VRAM, no torch installed) is caught, logged once,
and leaves `get_result()` returning None forever after - it must never
crash or block the real-time pipeline around it.
"""
import threading
from typing import Callable, Optional


class VlmBootstrapHint:
    def __init__(
        self,
        model_name: str = "microsoft/Florence-2-base",
        model_loader: Optional[Callable[[str], tuple]] = None,
        region_extractor: Optional[Callable[[object, object, object], object]] = None,
    ):
        """`model_loader`/`region_extractor` are injectable for testing
        without a real torch/transformers install - default to the real
        Florence-2 loading/inference when not given."""
        self._model_name = model_name
        self._model_loader = model_loader or self._load_florence2
        self._region_extractor = region_extractor or self._run_ocr_with_region
        self._lock = threading.Lock()
        self._model = None
        self._processor = None
        self._result = None
        self._thread: Optional[threading.Thread] = None
        self._failed = False

    def start(self, frame) -> None:
        """Fire-and-forget: no-op if a run is already in flight. Never
        blocks the caller - the actual work happens on a daemon thread."""
        if self._failed:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        frame_copy = frame.copy() if hasattr(frame, "copy") else frame
        self._thread = threading.Thread(target=self._run, args=(frame_copy,), daemon=True)
        self._thread.start()

    def get_result(self):
        """Whatever the most recent completed run found, or None if none
        has finished yet (including: never started, still running, or
        every attempt so far has failed)."""
        with self._lock:
            return self._result

    def _run(self, frame) -> None:
        try:
            if self._model is None:
                self._model, self._processor = self._model_loader(self._model_name)
            regions = self._region_extractor(self._model, self._processor, frame)
            with self._lock:
                self._result = regions
        except Exception as exc:  # noqa: BLE001 - must never crash the pipeline around it
            self._failed = True
            print(f"[bootstrap_vlm] disabled after a failed run ({exc}) - native cold-detect is unaffected")

    @staticmethod
    def _load_florence2(model_name: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True).to(device)
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        return model, processor

    @staticmethod
    def _run_ocr_with_region(model, processor, frame):
        import torch
        from PIL import Image

        image = Image.fromarray(frame[:, :, ::-1])  # BGR (cv2) -> RGB (PIL)
        device = next(model.parameters()).device
        prompt = "<OCR_WITH_REGION>"
        inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                max_new_tokens=1024, num_beams=1,
            )
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        return processor.post_process_generation(
            generated_text, task=prompt, image_size=(image.width, image.height)
        )
