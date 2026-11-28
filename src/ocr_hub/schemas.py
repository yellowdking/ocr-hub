"""Pydantic request and response schemas for OCR Hub."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ocr_hub.config import ModelTier

__all__ = [
    "BatchItemResult",
    "BatchJsonItem",
    "BatchJsonRequest",
    "BatchOcrResponse",
    "HealthResponse",
    "LineResult",
    "ModelInfo",
    "ModelTier",
    "OcrJsonRequest",
    "OcrMeta",
    "OcrResponse",
]


class LineResult(BaseModel):
    text: str
    score: float
    box: list[list[float]]
    rect: list[int]
    page: int = 1


class OcrMeta(BaseModel):
    model: str
    width: int
    height: int
    pages: int = 1
    elapsed_ms: float


class OcrResponse(BaseModel):
    text: str
    lines: list[LineResult]
    meta: OcrMeta


class OcrJsonRequest(BaseModel):
    image_base64: str
    model: ModelTier | None = None
    roi: list[int] | None = None
    sort: bool = True
    preprocess: bool = True
    min_score: float = Field(default=0.5, ge=0.0, le=1.0)


class BatchJsonItem(OcrJsonRequest):
    filename: str | None = None


class BatchJsonRequest(BaseModel):
    items: list[BatchJsonItem]
    model: ModelTier | None = None
    sort: bool = True
    preprocess: bool = True
    min_score: float = Field(default=0.5, ge=0.0, le=1.0)


class BatchItemResult(BaseModel):
    index: int
    filename: str | None = None
    ok: bool
    result: OcrResponse | None = None
    error: str | None = None


class BatchOcrResponse(BaseModel):
    items: list[BatchItemResult]
    elapsed_ms: float


class ModelInfo(BaseModel):
    name: ModelTier
    loaded: bool


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    active_models: list[str]
    queue_depth: int
    uptime_s: float
