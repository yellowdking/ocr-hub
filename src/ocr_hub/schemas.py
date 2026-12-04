"""Pydantic request and response schemas for OCR Hub."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer, model_validator

from ocr_hub.config import ModelTier

OutputFormat = Literal["text", "json", "markdown", "md"]
DEFAULT_CAPABILITIES: tuple[str, ...] = ("zones_v1", "pages_v1", "dual_markdown")

__all__ = [
    "DEFAULT_CAPABILITIES",
    "BatchItemResult",
    "BatchJsonItem",
    "BatchJsonRequest",
    "BatchOcrResponse",
    "ChatCompletionChoice",
    "ChatCompletionMessage",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ChatCompletionUsage",
    "HandshakeRequest",
    "HandshakeResponse",
    "HealthResponse",
    "LineResult",
    "LivenessResponse",
    "ModelCard",
    "ModelInfo",
    "ModelListResponse",
    "ModelTier",
    "OcrJsonRequest",
    "OcrMeta",
    "OcrResponse",
    "OutputFormat",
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
    markdown: str | None = None
    zones: dict[str, Any] | None = None

    @model_serializer(mode="wrap")
    def _serialize_optional_v6_fields(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if self.markdown is None:
            data.pop("markdown", None)
        if self.zones is None:
            data.pop("zones", None)
        return data


class _OcrJsonBase(BaseModel):
    image: str | None = None
    image_base64: str | None = None
    file: str | None = None
    data: str | None = None
    base64: str | None = None
    model: ModelTier | None = None
    roi: list[int] | str | None = None
    sort: bool = True
    preprocess: bool = True
    min_score: float = Field(default=0.5, ge=0.0, le=1.0)
    format: OutputFormat | None = None
    include_markdown: bool | None = None
    pages: str | None = None
    page_map: str | None = None
    z_main: str | list[float] | None = None
    z_header: str | list[float] | None = None
    z_footer: str | list[float] | None = None
    mirror: bool | None = None

    @property
    def resolved_image(self) -> str:
        for candidate in (self.image, self.image_base64, self.file, self.data, self.base64):
            if isinstance(candidate, str) and candidate.strip():
                return candidate
        return ""


class OcrJsonRequest(_OcrJsonBase):
    @model_validator(mode="after")
    def _ensure_image_payload(self) -> OcrJsonRequest:
        for candidate in (self.image, self.image_base64, self.file, self.data, self.base64):
            if isinstance(candidate, str) and candidate.strip():
                return self
        raise ValueError("缺少图像字段（支持 image / image_base64 / file / data）")


class BatchJsonItem(_OcrJsonBase):
    filename: str | None = None


class BatchJsonRequest(BaseModel):
    items: list[BatchJsonItem] = Field(..., max_length=64)
    model: ModelTier | None = None
    sort: bool = True
    preprocess: bool = True
    min_score: float = Field(default=0.5, ge=0.0, le=1.0)
    include_markdown: bool | None = None
    pages: str | None = None
    page_map: str | None = None
    z_main: str | list[float] | None = None
    z_header: str | list[float] | None = None
    z_footer: str | list[float] | None = None
    mirror: bool | None = None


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


class ModelCard(BaseModel):
    id: str
    name: ModelTier
    object: Literal["model"] = "model"
    created: int = 1700000000
    owned_by: str = "ocr-hub"
    loaded: bool


class ModelListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]
    capabilities: list[str] = Field(default_factory=lambda: list(DEFAULT_CAPABILITIES))


class LivenessResponse(BaseModel):
    status: str = "ok"


class HandshakeRequest(BaseModel):
    client_nonce: str
    ts: int
    client: str = "ocr-hub-sdk/1"


class HandshakeResponse(BaseModel):
    protocol: str = "OHP-v1"
    ticket: str
    server_nonce: str
    server_time: int
    expires_in: int = 600


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    active_models: list[str]
    queue_depth: int
    uptime_s: float


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[dict[str, Any]] = Field(..., max_length=64)
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None


class ChatCompletionMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatCompletionMessage
    finish_reason: Literal["stop"] = "stop"


class ChatCompletionUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: ChatCompletionUsage
