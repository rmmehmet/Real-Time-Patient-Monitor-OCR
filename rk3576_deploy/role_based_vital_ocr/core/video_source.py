# -*- coding: utf-8 -*-
"""
video_source.py
================
Minimal video reader - file path, camera index (int), or RTSP URL. No
preprocessing, no color masking (this project reads OCR text directly,
unlike pc_pipeline/'s HSV-mask approach - see the project brief's opening
rationale for why).
"""
from typing import Tuple, Union

import cv2


class VideoSource:
    def __init__(self, source: Union[str, int]):
        self._source = source
        self._cap = None

    def __enter__(self) -> "VideoSource":
        self._cap = cv2.VideoCapture(self._source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Video acilamadi: {self._source}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._cap is not None:
            self._cap.release()

    def read(self):
        return self._cap.read()

    @property
    def frame_size(self) -> Tuple[int, int]:
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return w, h

    @property
    def fps(self) -> float:
        return self._cap.get(cv2.CAP_PROP_FPS)

    @property
    def frame_count(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
