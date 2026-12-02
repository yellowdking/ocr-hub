"""Standalone Chinese and English OCR service with zero-config OHP-v1 protocol."""

from ocr_hub.client import DEFAULT_OCR_PORT, OcrClient

__version__ = "0.5.0"

__all__ = ["DEFAULT_OCR_PORT", "OcrClient", "__version__"]
