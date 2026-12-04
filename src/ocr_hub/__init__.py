"""Standalone Chinese and English OCR service with zero-config OHP-v1 protocol."""

from ocr_hub.client import DEFAULT_OCR_PORT, OcrClient, OcrClientError

__version__ = "0.7.0"

__all__ = ["DEFAULT_OCR_PORT", "OcrClient", "OcrClientError", "__version__"]
