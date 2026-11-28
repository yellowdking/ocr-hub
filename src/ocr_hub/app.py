"""FastAPI HTTP application for OCR Hub."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import json
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from pydantic import ValidationError

from ocr_hub import __version__
from ocr_hub.config import ModelTier, Settings, get_settings
from ocr_hub.manager import InvalidImageError, OcrManager, QueueFullError
from ocr_hub.schemas import (
    BatchItemResult,
    BatchJsonRequest,
    BatchOcrResponse,
    HealthResponse,
    ModelInfo,
    OcrJsonRequest,
    OcrResponse,
)

_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
_MAX_BATCH_ITEMS = 16


def _decode_base64_image(b64_str: str, max_bytes: int) -> bytes:
    raw_str = b64_str.strip()
    if raw_str.startswith("data:") and "," in raw_str:
        raw_str = raw_str.split(",", 1)[1]
    cleaned = re.sub(r"\s+", "", raw_str)
    if not cleaned:
        raise InvalidImageError("空图像数据")

    cleaned = cleaned.replace("-", "+").replace("_", "/")
    rem = len(cleaned) % 4
    if rem == 1:
        raise InvalidImageError("无效 Base64 数据")
    if rem in (2, 3):
        cleaned += "=" * (4 - rem)

    est_bytes = (len(cleaned) * 3) // 4 - cleaned.count("=", -2)
    if est_bytes > max_bytes:
        raise HTTPException(status_code=413, detail="文件过大")

    try:
        decoded = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidImageError("无效 Base64 数据") from exc

    if not decoded:
        raise InvalidImageError("空图像数据")
    if len(decoded) > max_bytes:
        raise HTTPException(status_code=413, detail="文件过大")
    return decoded


def _parse_roi(raw_roi: str | list[int] | None) -> list[int] | None:
    if raw_roi is None:
        return None
    if isinstance(raw_roi, list):
        if len(raw_roi) != 4:
            raise InvalidImageError("无效 ROI 参数")
        try:
            return [int(v) for v in raw_roi]
        except (TypeError, ValueError) as exc:
            raise InvalidImageError("无效 ROI 参数") from exc

    text = raw_roi.strip()
    if not text:
        return None
    try:
        if text.startswith("["):
            parsed = json.loads(text)
            if not isinstance(parsed, list) or len(parsed) != 4:
                raise InvalidImageError("无效 ROI 参数")
            return [int(v) for v in parsed]
        parts = [p.strip() for p in text.split(",")]
        if len(parts) != 4:
            raise InvalidImageError("无效 ROI 参数")
        return [int(p) for p in parts]
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise InvalidImageError("无效 ROI 参数") from exc


def _parse_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    text = str(val).strip().lower()
    if not text:
        return default
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise HTTPException(status_code=422, detail="无效布尔参数")


def _parse_min_score(val: Any, default: float = 0.5) -> float:
    if val is None or (isinstance(val, str) and not val.strip()):
        return default
    try:
        score = float(val)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="无效置信度阈值") from exc
    if not (0.0 <= score <= 1.0):
        raise HTTPException(status_code=422, detail="置信度范围需在 0.0-1.0 之间")
    return score


def _parse_model_tier(val: Any) -> ModelTier | None:
    if val is None:
        return None
    text = str(val).strip()
    if not text:
        return None
    if text == "fast":
        return "fast"
    if text == "accurate":
        return "accurate"
    raise HTTPException(status_code=422, detail="无效模型档位")


def _wants_plain_text(fmt: str | None, accept_header: str) -> bool:
    if fmt is not None and fmt.strip():
        normalized = fmt.strip().lower()
        if normalized == "text":
            return True
        if normalized == "json":
            return False
        raise HTTPException(status_code=422, detail="无效输出格式")

    media_types = [
        item.split(";", 1)[0].strip().lower()
        for item in accept_header.split(",")
        if item.strip()
    ]
    return "text/plain" in media_types and "application/json" not in media_types


async def _read_body_bounded(request: Request, max_bytes: int) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                raise HTTPException(status_code=413, detail="文件过大")
        except ValueError:
            pass

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail="文件过大")
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(
    settings: Settings | None = None,
    manager: OcrManager | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    mgr = manager or OcrManager(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await mgr.start()
        try:
            yield
        finally:
            await mgr.stop()

    app = FastAPI(
        title="OCR",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.manager = mgr

    @app.exception_handler(InvalidImageError)
    async def _handle_invalid_image(_request: Request, exc: InvalidImageError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc) or "无效图像"})

    @app.exception_handler(QueueFullError)
    async def _handle_queue_full(_request: Request, exc: QueueFullError) -> JSONResponse:
        return JSONResponse(status_code=429, content={"detail": str(exc) or "队列已满"})

    def verify_auth(request: Request) -> None:
        expected = cfg.api_key
        if not expected:
            return
        auth_header = request.headers.get("authorization", "")
        bearer_token: str | None = None
        if auth_header.lower().startswith("bearer "):
            bearer_token = auth_header[7:].strip()
        api_key_header = request.headers.get("x-api-key")
        candidate = bearer_token if bearer_token is not None else api_key_header
        if not candidate or not hmac.compare_digest(
            candidate.encode("utf-8"),
            expected.encode("utf-8"),
        ):
            raise HTTPException(status_code=401, detail="未授权")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=_STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/v1/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return mgr.get_health()

    @app.get(
        "/v1/models",
        response_model=list[ModelInfo],
        dependencies=[Depends(verify_auth)],
    )
    async def models() -> list[ModelInfo]:
        return mgr.list_models()

    @app.post(
        "/v1/ocr",
        response_model=OcrResponse,
        dependencies=[Depends(verify_auth)],
    )
    async def ocr_single(
        request: Request,
        model: Annotated[ModelTier | None, Query()] = None,
        roi: Annotated[str | None, Query()] = None,
        sort: Annotated[bool | None, Query()] = None,
        preprocess: Annotated[bool | None, Query()] = None,
        min_score: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
        format: Annotated[str | None, Query()] = None,
    ) -> Response | OcrResponse:
        max_bytes = int(cfg.max_upload_mb * 1024 * 1024)
        content_type = request.headers.get("content-type", "").lower()

        eff_model: ModelTier | None = model
        eff_roi: list[int] | None = _parse_roi(roi)
        eff_sort: bool = True if sort is None else sort
        eff_preprocess: bool = True if preprocess is None else preprocess
        eff_min_score: float = 0.5 if min_score is None else min_score
        eff_format: str | None = format

        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="缺少文件字段 file")
            data = await upload.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise HTTPException(status_code=413, detail="文件过大")
            if not data:
                raise InvalidImageError("空文件")

            if eff_model is None and "model" in form:
                eff_model = _parse_model_tier(form.get("model"))
            if eff_roi is None and "roi" in form:
                roi_val = form.get("roi")
                eff_roi = _parse_roi(str(roi_val) if roi_val is not None else None)
            if sort is None and "sort" in form:
                eff_sort = _parse_bool(form.get("sort"), True)
            if preprocess is None and "preprocess" in form:
                eff_preprocess = _parse_bool(form.get("preprocess"), True)
            if min_score is None and "min_score" in form:
                eff_min_score = _parse_min_score(form.get("min_score"), 0.5)
            if eff_format is None and "format" in form:
                fmt_val = form.get("format")
                eff_format = str(fmt_val) if fmt_val is not None else None

        elif "application/json" in content_type:
            json_limit = int(max_bytes * 1.4) + 65536
            raw_body = await _read_body_bounded(request, json_limit)
            try:
                payload = OcrJsonRequest.model_validate_json(raw_body)
            except ValidationError as exc:
                raise RequestValidationError(exc.errors()) from exc

            data = _decode_base64_image(payload.image_base64, max_bytes)
            if eff_model is None:
                eff_model = payload.model
            if eff_roi is None and payload.roi is not None:
                eff_roi = _parse_roi(payload.roi)
            if sort is None:
                eff_sort = payload.sort
            if preprocess is None:
                eff_preprocess = payload.preprocess
            if min_score is None:
                eff_min_score = payload.min_score

        else:
            data = await _read_body_bounded(request, max_bytes)
            if not data:
                raise InvalidImageError("空请求体")

        result = await mgr.recognize_bytes(
            data,
            model=eff_model,
            roi=eff_roi,
            sort=eff_sort,
            preprocess=eff_preprocess,
            min_score=eff_min_score,
        )

        if _wants_plain_text(eff_format, request.headers.get("accept", "")):
            return PlainTextResponse(content=result.text)
        return result

    @app.post(
        "/v1/ocr/batch",
        response_model=BatchOcrResponse,
        dependencies=[Depends(verify_auth)],
    )
    async def ocr_batch(
        request: Request,
        model: Annotated[ModelTier | None, Query()] = None,
        sort: Annotated[bool | None, Query()] = None,
        preprocess: Annotated[bool | None, Query()] = None,
        min_score: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
    ) -> BatchOcrResponse:
        t0 = time.perf_counter()
        max_bytes = int(cfg.max_upload_mb * 1024 * 1024)
        content_type = request.headers.get("content-type", "").lower()
        batch_sem = asyncio.Semaphore(max(1, cfg.max_concurrency))

        if "multipart/form-data" in content_type:
            form = await request.form()
            raw_files = [f for f in form.getlist("files") if hasattr(f, "read")]
            if not raw_files:
                raw_files = [f for f in form.getlist("file") if hasattr(f, "read")]
            if not raw_files or len(raw_files) > _MAX_BATCH_ITEMS:
                raise HTTPException(status_code=400, detail="批量数量需在 1-16 之间")

            eff_model = model if model is not None else _parse_model_tier(form.get("model"))
            eff_sort = sort if sort is not None else _parse_bool(form.get("sort"), True)
            eff_preprocess = (
                preprocess if preprocess is not None else _parse_bool(form.get("preprocess"), True)
            )
            eff_min_score = (
                min_score if min_score is not None else _parse_min_score(form.get("min_score"), 0.5)
            )

            file_payloads: list[tuple[str | None, bytes | None, str | None]] = []
            for upload in raw_files:
                fname = getattr(upload, "filename", None)
                chunk = await upload.read(max_bytes + 1)
                if len(chunk) > max_bytes:
                    file_payloads.append((fname, None, "文件过大"))
                elif not chunk:
                    file_payloads.append((fname, None, "空文件"))
                else:
                    file_payloads.append((fname, chunk, None))

            async def _run_upload(
                idx: int,
                item_tuple: tuple[str | None, bytes | None, str | None],
            ) -> BatchItemResult:
                fname, img_bytes, pre_err = item_tuple
                if pre_err is not None or img_bytes is None:
                    return BatchItemResult(index=idx, filename=fname, ok=False, error=pre_err)
                async with batch_sem:
                    try:
                        res = await mgr.recognize_bytes(
                            img_bytes,
                            model=eff_model,
                            sort=eff_sort,
                            preprocess=eff_preprocess,
                            min_score=eff_min_score,
                        )
                        return BatchItemResult(index=idx, filename=fname, ok=True, result=res)
                    except Exception as exc:  # noqa: BLE001
                        return BatchItemResult(
                            index=idx,
                            filename=fname,
                            ok=False,
                            error=str(exc) or type(exc).__name__,
                        )

            results = list(
                await asyncio.gather(
                    *(_run_upload(i, item) for i, item in enumerate(file_payloads))
                )
            )

        elif "application/json" in content_type:
            json_limit = int(max_bytes * _MAX_BATCH_ITEMS * 1.4) + 131072
            raw_body = await _read_body_bounded(request, json_limit)
            try:
                batch_req = BatchJsonRequest.model_validate_json(raw_body)
            except ValidationError as exc:
                raise RequestValidationError(exc.errors()) from exc

            if not batch_req.items or len(batch_req.items) > _MAX_BATCH_ITEMS:
                raise HTTPException(status_code=400, detail="批量数量需在 1-16 之间")

            base_model = model if model is not None else batch_req.model
            base_sort = sort if sort is not None else batch_req.sort
            base_preprocess = preprocess if preprocess is not None else batch_req.preprocess
            base_min_score = min_score if min_score is not None else batch_req.min_score

            async def _run_json_item(idx: int) -> BatchItemResult:
                item = batch_req.items[idx]
                item_model = item.model if item.model is not None else base_model
                item_sort = item.sort if "sort" in item.model_fields_set else base_sort
                item_preprocess = (
                    item.preprocess if "preprocess" in item.model_fields_set else base_preprocess
                )
                item_min_score = (
                    item.min_score if "min_score" in item.model_fields_set else base_min_score
                )
                async with batch_sem:
                    try:
                        img_bytes = _decode_base64_image(item.image_base64, max_bytes)
                        item_roi = _parse_roi(item.roi) if item.roi is not None else None
                        res = await mgr.recognize_bytes(
                            img_bytes,
                            model=item_model,
                            roi=item_roi,
                            sort=item_sort,
                            preprocess=item_preprocess,
                            min_score=item_min_score,
                        )
                        return BatchItemResult(
                            index=idx,
                            filename=item.filename,
                            ok=True,
                            result=res,
                        )
                    except HTTPException as exc:
                        return BatchItemResult(
                            index=idx,
                            filename=item.filename,
                            ok=False,
                            error=str(exc.detail),
                        )
                    except Exception as exc:  # noqa: BLE001
                        return BatchItemResult(
                            index=idx,
                            filename=item.filename,
                            ok=False,
                            error=str(exc) or type(exc).__name__,
                        )

            results = list(
                await asyncio.gather(*(_run_json_item(i) for i in range(len(batch_req.items))))
            )

        else:
            raise HTTPException(status_code=400, detail="不支持的请求格式")

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return BatchOcrResponse(items=results, elapsed_ms=elapsed_ms)

    return app


app = create_app()
