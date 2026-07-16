# -*- coding: utf-8 -*-
"""
ocr_backend/__init__.py
=========================
config.py file which contains the OCRConfig class is imported 
here to avoid circular imports.

New backends can be added by following these steps:
    1. Create a new backend class in ocr_backend/ (e.g., t
    flite_backend.py) that inherits from OCRBackend and implements the infer() method.
    2. get_backend() function in this file should be updated to include the 
    new backend option.
    3. config.py should be updated to include any new configuration options
      needed for the new backend.
"""

from .base import OCRBackend
from config import OCRConfig

def get_backend(config: OCRConfig) -> OCRBackend:
    """
    This function returns an instance of the selected OCRBackend based on the 
    provided configuration.
    Args:
        config: OCRConfig object containing the configuration for the backend.
    Returns:
        An instance of the selected OCRBackend (PaddleOCRBackend or RKNNOCRBackend
        based on the config.backend value).
    """
    if config.backend == "paddle":
        from .paddle_backend import PaddleOCRBackend
        return PaddleOCRBackend(
            lang=config.lang,
            use_angle_cls=config.use_angle_cls,
            rec_batch_num=config.rec_batch_num,
        )

    if config.backend == "rknn":
        from .rknn_backend import RKNNOCRBackend
        return RKNNOCRBackend(
            det_model_path=config.rknn_det_model_path,
            rec_model_path=config.rknn_rec_model_path,
            char_dict_path=config.rknn_rec_char_dict_path,
            core_mask=config.rknn_core_mask,
        )

    raise ValueError(f"Unknown backend: {config.backend!r} (valid: 'paddle', 'rknn')")