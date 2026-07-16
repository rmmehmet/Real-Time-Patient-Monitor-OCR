# -*- coding: utf-8 -*-
"""
video_source.py
================
cv2.VideoCapture encapsulation for video file, camera index, or RTSP stream.

RK3576 use case examples:
    - File: VideoSource("C:/Users/mehmet/Desktop/real-time-ocr/media/MH Vitals.mp4")
    - Camera: VideoSource(0)  # camera index
    - RTSP akisi: VideoSource("rtsp://...")
This file format is UTF-8, so you can use Turkish characters in comments and docstrings.
"""

from typing import Optional, Tuple

import cv2
import numpy as np

class VideoSource:
    def __init__(self, source):
        """
        Args:
            source: Video file path (str), camera index (int) or
                RTSP/URL (str) - whatever cv2.VideoCapture supports.
        """
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Video-camera not opened: {source}")

    @property
    def fps(self) -> float:
        return self._cap.get(cv2.CAP_PROP_FPS) or 0.0

    @property
    def frame_size(self) -> Tuple[int, int]:
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return w, h

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        return self._cap.read()

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()