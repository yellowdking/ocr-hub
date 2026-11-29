"""OCR engine lifecycle, concurrency/queue control, and image/PDF inference."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import os
import threading
import time
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from rapidocr import EngineType, LangCls, LangDet, LangRec, ModelType, OCRVersion, RapidOCR

from ocr_hub import __version__
from ocr_hub.config import ModelTier, Settings, get_settings
from ocr_hub.preprocess import (
    InvalidImageError,
    PreparedImage,
    prepare_image,
    prepare_pil_image,
    sniff_supported_magic,
    sort_lines_reading_order,
)
from ocr_hub.schemas import HealthResponse, LineResult, ModelInfo, OcrMeta, OcrResponse

__all__ = [
    "InvalidImageError",
    "OcrManager",
    "QueueFullError",
    "preload_model",
]

PDF_RENDER_DPI = 200.0
PDF_POINTS_PER_INCH = 72.0
VALID_TIERS: tuple[ModelTier, ...] = ("fast", "accurate")


class QueueFullError(RuntimeError):
    """Raised when the number of waiting OCR tasks reaches max_queue."""


def _build_rapidocr_params(
    tier: ModelTier,
    *,
    model_dir: str = "",
    max_image_side: int = 4096,
    intra_threads: int = 0,
) -> dict[str, Any]:
    """Construct verified RapidOCR v3 configuration overrides for the requested tier."""
    if tier not in VALID_TIERS:
        raise ValueError(f"Unsupported model tier: {tier!r}")

    rec_det_model_type = ModelType.SMALL if tier == "fast" else ModelType.MEDIUM
    params: dict[str, Any] = {
        "Global.text_score": 0.0,
        "Global.max_side_len": max(736, int(max_image_side)),
        "Global.log_level": "warning",
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Det.lang_type": LangDet.CH,
        "Det.model_type": rec_det_model_type,
        "Cls.engine_type": EngineType.ONNXRUNTIME,
        "Cls.ocr_version": OCRVersion.PPOCRV4,
        "Cls.lang_type": LangCls.CH,
        "Cls.model_type": ModelType.MOBILE,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Rec.lang_type": LangRec.CH,
        "Rec.model_type": rec_det_model_type,
    }

    clean_dir = model_dir.strip()
    if clean_dir:
        resolved = Path(clean_dir).expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        params["Global.model_root_dir"] = str(resolved)

    if intra_threads > 0:
        cpu_limit = os.cpu_count() or intra_threads
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = max(1, min(int(intra_threads), cpu_limit))

    return params


def _create_loaded_engine(
    tier: ModelTier,
    *,
    model_dir: str = "",
    max_image_side: int = 4096,
    intra_threads: int = 0,
) -> RapidOCR:
    """Create a RapidOCR instance and eagerly load det, cls, and rec ONNX sessions."""
    params = _build_rapidocr_params(
        tier,
        model_dir=model_dir,
        max_image_side=max_image_side,
        intra_threads=intra_threads,
    )
    engine = RapidOCR(params=params)
    engine._load_det_model()
    engine._load_cls_model()
    engine._load_rec_model()
    return engine


def preload_model(tier: ModelTier = "fast", model_dir: str = "") -> None:
    """Pre-download and validate ONNX model weights for the given tier."""
    effective_dir = (model_dir or get_settings().model_dir).strip()
    engine = _create_loaded_engine(tier, model_dir=effective_dir, intra_threads=1)
    del engine
    gc.collect()


class OcrManager:
    """Manages ONNX OCR sessions, concurrency/queueing, idle unload, and inference."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._started_at = time.monotonic()
        self._engines: dict[ModelTier, RapidOCR] = {}
        self._last_used: dict[ModelTier, float] = {}
        self._model_locks: dict[ModelTier, threading.Lock] = {
            "fast": threading.Lock(),
            "accurate": threading.Lock(),
        }
        self._state_lock = threading.Lock()
        self._semaphore = asyncio.Semaphore(max(1, self.settings.max_concurrency))
        self._waiting_count = 0
        self._idle_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Start background idle-unload monitor and optionally preload default model."""
        if self.settings.preload_default:
            await asyncio.to_thread(self._get_or_load_engine, self.settings.default_model)

        if self.settings.idle_unload_seconds > 0 and self._idle_task is None:
            self._idle_task = asyncio.create_task(self._idle_monitor_loop())

    async def stop(self) -> None:
        """Stop background tasks and release all loaded models."""
        if self._idle_task is not None:
            self._idle_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._idle_task
            self._idle_task = None

        await asyncio.to_thread(self.unload_idle, True)

    async def _idle_monitor_loop(self) -> None:
        interval = min(15.0, max(1.0, float(self.settings.idle_unload_seconds) / 2.0))
        while True:
            await asyncio.sleep(interval)
            await asyncio.to_thread(self.unload_idle, False)

    def _get_or_load_engine(self, tier: ModelTier) -> RapidOCR:
        if tier not in VALID_TIERS:
            raise ValueError(f"Unsupported model tier: {tier!r}")

        with self._state_lock:
            existing = self._engines.get(tier)
            if existing is not None:
                self._last_used[tier] = time.monotonic()
                return existing

        engine = _create_loaded_engine(
            tier,
            model_dir=self.settings.model_dir,
            max_image_side=self.settings.max_image_side,
            intra_threads=self.settings.intra_threads,
        )
        with self._state_lock:
            self._engines[tier] = engine
            self._last_used[tier] = time.monotonic()
        return engine

    def _infer_prepared_page(
        self,
        prepared: PreparedImage,
        *,
        tier: ModelTier,
        sort: bool,
        min_score: float,
        page_num: int,
    ) -> tuple[list[LineResult], str]:
        lock = self._model_locks[tier]
        with lock:
            engine = self._get_or_load_engine(tier)
            output = engine(prepared.image, text_score=min_score)
            with self._state_lock:
                self._last_used[tier] = time.monotonic()

        if (
            output is None
            or output.boxes is None
            or output.txts is None
            or output.scores is None
            or len(output.txts) == 0
        ):
            return [], ""

        raw_lines: list[LineResult] = []
        for raw_box, txt, score in zip(output.boxes, output.txts, output.scores):
            score_val = float(score)
            if score_val < min_score:
                continue
            clean_txt = str(txt).strip()
            if not clean_txt:
                continue
            box, rect = prepared.map_box(raw_box)
            raw_lines.append(
                LineResult(
                    text=clean_txt,
                    score=round(score_val, 4),
                    box=box,
                    rect=rect,
                    page=page_num,
                )
            )

        if not raw_lines:
            return [], ""

        if sort:
            return sort_lines_reading_order(raw_lines)

        return raw_lines, "\n".join(item.text for item in raw_lines)

    def _recognize_sync(
        self,
        data: bytes,
        *,
        tier: ModelTier,
        roi: list[int] | tuple[int, int, int, int] | None,
        sort: bool,
        preprocess: bool,
        min_score: float,
    ) -> OcrResponse:
        t0 = time.perf_counter()
        if not data:
            raise InvalidImageError("Empty input bytes")
        if not sniff_supported_magic(data):
            raise InvalidImageError("不支持的文件格式")

        effective_min_score = max(0.0, min(1.0, float(min_score)))

        if data[:5] == b"%PDF-":
            lines, text, orig_w, orig_h, pages = self._recognize_pdf_sync(
                data,
                tier=tier,
                roi=roi,
                sort=sort,
                preprocess=preprocess,
                min_score=effective_min_score,
            )
        else:
            prepared = prepare_image(
                data,
                roi=roi,
                preprocess=preprocess,
                max_image_side=self.settings.max_image_side,
            )
            lines, text = self._infer_prepared_page(
                prepared,
                tier=tier,
                sort=sort,
                min_score=effective_min_score,
                page_num=1,
            )
            orig_w = prepared.orig_width
            orig_h = prepared.orig_height
            pages = 1

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return OcrResponse(
            text=text,
            lines=lines,
            meta=OcrMeta(
                model=tier,
                width=orig_w,
                height=orig_h,
                pages=pages,
                elapsed_ms=elapsed_ms,
            ),
        )

    def _recognize_pdf_sync(
        self,
        data: bytes,
        *,
        tier: ModelTier,
        roi: list[int] | tuple[int, int, int, int] | None,
        sort: bool,
        preprocess: bool,
        min_score: float,
    ) -> tuple[list[LineResult], str, int, int, int]:
        try:
            doc = pdfium.PdfDocument(data)
        except Exception as exc:
            raise InvalidImageError(f"Failed to open PDF document: {exc}") from exc

        try:
            total_pages = len(doc)
            if total_pages <= 0:
                raise InvalidImageError("PDF document has no pages")

            num_pages = min(total_pages, max(1, self.settings.max_pdf_pages))
            scale = PDF_RENDER_DPI / PDF_POINTS_PER_INCH

            all_lines: list[LineResult] = []
            page_texts: list[str] = []
            first_w = 0
            first_h = 0

            for idx in range(num_pages):
                try:
                    page = doc[idx]
                    bitmap = page.render(scale=scale)
                    pil_img = bitmap.to_pil()
                    bitmap.close()
                    page.close()
                except InvalidImageError:
                    raise
                except Exception as exc:
                    raise InvalidImageError(f"Failed to render PDF page {idx + 1}: {exc}") from exc

                prepared = prepare_pil_image(
                    pil_img,
                    roi=roi,
                    preprocess=preprocess,
                    max_image_side=self.settings.max_image_side,
                )
                if idx == 0:
                    first_w = prepared.orig_width
                    first_h = prepared.orig_height

                p_lines, p_text = self._infer_prepared_page(
                    prepared,
                    tier=tier,
                    sort=sort,
                    min_score=min_score,
                    page_num=idx + 1,
                )
                all_lines.extend(p_lines)
                if p_text:
                    page_texts.append(p_text)

            return all_lines, "\n\n".join(page_texts), first_w, first_h, num_pages
        finally:
            with contextlib.suppress(Exception):
                doc.close()

    async def recognize_bytes(
        self,
        data: bytes,
        *,
        model: ModelTier | None = None,
        roi: list[int] | tuple[int, int, int, int] | None = None,
        sort: bool = True,
        preprocess: bool = True,
        min_score: float = 0.5,
    ) -> OcrResponse:
        """Run OCR on image or PDF bytes with queue bounding and concurrency limiting."""
        tier: ModelTier = model if model is not None else self.settings.default_model
        if tier not in VALID_TIERS:
            raise ValueError(f"Unsupported model tier: {tier!r}")
        if not data:
            raise InvalidImageError("Empty input bytes")
        if not sniff_supported_magic(data):
            raise InvalidImageError("不支持的文件格式")

        needs_queue = self._semaphore.locked() or self._waiting_count > 0
        if needs_queue:
            if self._waiting_count >= self.settings.max_queue:
                raise QueueFullError("OCR request queue is full")
            self._waiting_count += 1
            try:
                await self._semaphore.acquire()
            except BaseException:
                self._waiting_count -= 1
                raise
            self._waiting_count -= 1
        else:
            await self._semaphore.acquire()

        try:
            return await asyncio.to_thread(
                self._recognize_sync,
                data,
                tier=tier,
                roi=roi,
                sort=sort,
                preprocess=preprocess,
                min_score=min_score,
            )
        finally:
            self._semaphore.release()

    def unload_idle(self, force: bool = False) -> list[str]:
        """Unload models idle for >= idle_unload_seconds (or all idle models if force=True)."""
        unloaded: list[str] = []
        now = time.monotonic()

        for tier in VALID_TIERS:
            lock = self._model_locks[tier]
            acquired = lock.acquire(blocking=force)
            if not acquired:
                continue
            try:
                with self._state_lock:
                    if tier not in self._engines:
                        continue
                    last_used = self._last_used.get(tier, now)
                    if not force and (now - last_used) < float(self.settings.idle_unload_seconds):
                        continue
                    self._engines.pop(tier, None)
                    self._last_used.pop(tier, None)
                    unloaded.append(tier)
            finally:
                lock.release()

        if unloaded or force:
            gc.collect()
        return unloaded

    def get_health(self) -> HealthResponse:
        """Return current service health, loaded models, and queue depth."""
        with self._state_lock:
            active = [tier for tier in VALID_TIERS if tier in self._engines]
        uptime = round(max(0.0, time.monotonic() - self._started_at), 2)
        return HealthResponse(
            status="ok",
            version=__version__,
            model_loaded=bool(active),
            active_models=list(active),
            queue_depth=self._waiting_count,
            uptime_s=uptime,
        )

    def list_models(self) -> list[ModelInfo]:
        """List supported model tiers and whether each is currently resident in memory."""
        with self._state_lock:
            return [ModelInfo(name=tier, loaded=tier in self._engines) for tier in VALID_TIERS]
