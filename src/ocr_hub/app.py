"""FastAPI HTTP application for OCR Hub (`v0.6.0` with zero-config `OHP-v1` anti-abuse gate)."""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import hmac
import inspect
import json
import re
import secrets
import sys
import time
import urllib.parse
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import ValidationError

from ocr_hub import __version__
from ocr_hub.config import ModelTier, Settings, get_settings
from ocr_hub.manager import InvalidImageError, OcrManager, QueueFullError
from ocr_hub.preprocess import sort_lines_reading_order
from ocr_hub.schemas import (
    BatchItemResult,
    BatchJsonRequest,
    BatchOcrResponse,
    ChatCompletionChoice,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionUsage,
    HandshakeRequest,
    HandshakeResponse,
    HealthResponse,
    LineResult,
    LivenessResponse,
    ModelCard,
    ModelListResponse,
    OcrJsonRequest,
    OcrResponse,
)
from ocr_hub.security import (
    OHP_VERSION,
    AuthRateLimiter,
    IpAllowlist,
    IpConcurrencyLimiter,
    IpQuotaLimiter,
    ReplayCache,
    derive_session_key,
    is_loopback_ip,
    issue_ohp_ticket,
    resolve_auth_config,
    verify_handshake_proof,
    verify_hmac_signature,
    verify_ohp_ticket,
)
from ocr_hub.zones import ZonesRequestConfig, parse_page_spec, parse_zone_box

_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
_MAX_BATCH_ITEMS = 16
_MAX_VISION_IMAGES = 8
_DATA_URI_RE = re.compile(
    r"data:(?:image/[a-zA-Z0-9.+-]+|application/pdf);base64,[A-Za-z0-9+/=_-]+",
)
_UPLOAD_FIELD_NAMES = ("file", "image", "img", "upload", "document")
_TEXT_IMAGE_FIELD_NAMES = ("image", "image_base64", "file", "data", "base64")


def _decode_base64_image(b64_str: str, max_bytes: int) -> bytes:
    raw_str = b64_str.strip()
    if raw_str.lower().startswith(("http://", "https://")):
        raise InvalidImageError("仅支持 Base64 或 data: 图像数据")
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


def _resolve_vision_tier(raw_model: str | None, default_tier: ModelTier) -> ModelTier:
    if not raw_model:
        return default_tier
    lower = raw_model.strip().lower()
    if lower in ("accurate", "ocr-accurate", "ocr-hub-accurate") or "accurate" in lower:
        return "accurate"
    if lower in ("fast", "ocr-fast", "ocr-hub-fast") or "fast" in lower:
        return "fast"
    return default_tier


def _resolve_output_mode(fmt: str | None, accept_header: str) -> Literal["json", "text", "markdown"]:
    if fmt is not None and fmt.strip():
        normalized = fmt.strip().lower()
        if normalized == "text":
            return "text"
        if normalized in ("markdown", "md"):
            return "markdown"
        if normalized == "json":
            return "json"
        raise HTTPException(status_code=422, detail="无效输出格式")

    media_types = [
        item.split(";", 1)[0].strip().lower()
        for item in accept_header.split(",")
        if item.strip()
    ]
    if "text/markdown" in media_types and "application/json" not in media_types:
        return "markdown"
    if "text/plain" in media_types and "application/json" not in media_types:
        return "text"
    return "json"


def _format_markdown(result: OcrResponse) -> str:
    if result.meta.pages <= 1 or not result.lines:
        return result.text
    by_page: dict[int, list[LineResult]] = {}
    for line in result.lines:
        by_page.setdefault(line.page, []).append(line)
    sections: list[str] = []
    for page_no in sorted(by_page):
        _, page_text = sort_lines_reading_order(by_page[page_no])
        cleaned = page_text.strip()
        if cleaned:
            sections.append(cleaned)
    return "\n\n---\n\n".join(sections)


def _supports_mgr_param(mgr: OcrManager, param_name: str) -> bool:
    try:
        params = inspect.signature(mgr.recognize_bytes).parameters
    except (TypeError, ValueError):
        return False
    return param_name in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    )


def _supports_format_markdown(mgr: OcrManager) -> bool:
    return _supports_mgr_param(mgr, "format_markdown")


def _extract_images_from_content(content: Any) -> list[str]:
    if isinstance(content, str):
        return _DATA_URI_RE.findall(content)

    found: list[str] = []
    if not isinstance(content, list):
        return found

    for part in content:
        if not isinstance(part, dict):
            continue
        ptype = str(part.get("type") or "").strip().lower()
        if ptype in ("image_url", "input_image"):
            img_url = part.get("image_url")
            if isinstance(img_url, dict):
                url_val = img_url.get("url")
                if isinstance(url_val, str) and url_val.strip():
                    found.append(url_val.strip())
            elif isinstance(img_url, str) and img_url.strip():
                found.append(img_url.strip())
        elif ptype in ("image", "file"):
            direct = part.get("image") or part.get("data") or part.get("image_base64")
            if isinstance(direct, str) and direct.strip():
                found.append(direct.strip())
                continue
            source = part.get("source")
            if isinstance(source, dict):
                src_data = source.get("data")
                if isinstance(src_data, str) and src_data.strip():
                    found.append(src_data.strip())
        elif ptype == "text":
            txt = part.get("text")
            if isinstance(txt, str):
                found.extend(_DATA_URI_RE.findall(txt))
    return found


def _extract_vision_images(messages: list[dict[str, Any]]) -> list[str]:
    for msg in reversed(messages):
        if str(msg.get("role") or "").lower() == "user":
            imgs = _extract_images_from_content(msg.get("content"))
            if imgs:
                return imgs

    all_imgs: list[str] = []
    for msg in messages:
        all_imgs.extend(_extract_images_from_content(msg.get("content")))
    return all_imgs


def _get_client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None


def _extract_header_token(request: Request) -> str | None:
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    api_key_header = request.headers.get("x-api-key")
    if api_key_header is not None:
        token = api_key_header.strip()
        if token:
            return token
    return None


def _max_body_bytes_for_request(request: Request, cfg: Settings) -> int:
    max_bytes = int(cfg.max_upload_mb * 1024 * 1024)
    path = request.url.path
    content_type = request.headers.get("content-type", "").lower()
    if path == "/v1/ocr/batch":
        if "application/json" in content_type:
            return int(max_bytes * _MAX_BATCH_ITEMS * 1.4) + 131072
        return int(max_bytes * _MAX_BATCH_ITEMS) + 131072
    if path == "/v1/chat/completions":
        return int(max_bytes * _MAX_VISION_IMAGES * 1.45) + 131072
    if path == "/v1/ocr":
        if "application/json" in content_type or "application/x-www-form-urlencoded" in content_type:
            return int(max_bytes * 1.45) + 65536
        if "multipart/form-data" in content_type:
            return max_bytes + 65536
        return max_bytes
    return 65536


async def _read_body_bounded(request: Request, max_bytes: int) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                raise HTTPException(status_code=413, detail="文件过大")
        except ValueError:
            pass

    cached = getattr(request, "_body", None)
    if isinstance(cached, bytes):
        if len(cached) > max_bytes:
            raise HTTPException(status_code=413, detail="文件过大")
        return cached

    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail="文件过大")
        chunks.append(chunk)
    body = b"".join(chunks)
    request._body = body
    return body


def create_app(
    settings: Settings | None = None,
    manager: OcrManager | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    mgr = manager or OcrManager(cfg)
    auth_mode, active_key, key_path, created_key = resolve_auth_config(cfg)
    server_secret = secrets.token_bytes(32)
    ip_allowlist = IpAllowlist(cfg.allowed_ips)
    rate_limiter = AuthRateLimiter(
        max_failures=cfg.auth_max_failures,
        ban_seconds=cfg.auth_ban_seconds,
    )
    ocr_quota_limiter = IpQuotaLimiter(
        rpm=cfg.rate_limit_rpm,
        burst=cfg.rate_limit_burst,
    )
    handshake_limiter = IpQuotaLimiter(
        rpm=cfg.handshake_rpm,
        burst=max(4, min(10, cfg.handshake_rpm)),
    )
    ip_concurrency_limiter = IpConcurrencyLimiter(
        max_inflight=cfg.max_per_ip_inflight,
    )
    replay_cache = ReplayCache(ttl_seconds=cfg.signature_ttl_seconds)

    async def _security_cleanup_loop() -> None:
        while True:
            await asyncio.sleep(60.0)
            replay_cache.purge_expired()
            rate_limiter.purge_expired()
            ocr_quota_limiter.purge_expired()
            handshake_limiter.purge_expired()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if created_key:
            print(f"密钥已生成: {active_key} ({key_path})", file=sys.stderr)
        elif key_path is not None:
            print(f"密钥文件: {key_path}", file=sys.stderr)
        await mgr.start()
        cleanup_task = asyncio.create_task(_security_cleanup_loop())
        try:
            yield
        finally:
            cleanup_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await cleanup_task
            await mgr.stop()

    app = FastAPI(
        title="OCR",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if cfg.enable_docs else None,
        redoc_url="/redoc" if cfg.enable_docs else None,
        openapi_url="/openapi.json" if cfg.enable_docs else None,
    )
    app.state.settings = cfg
    app.state.manager = mgr
    app.state.auth_mode = auth_mode
    app.state.api_key = active_key
    app.state.server_secret = server_secret
    app.state.ip_allowlist = ip_allowlist
    app.state.rate_limiter = rate_limiter
    app.state.ocr_quota_limiter = ocr_quota_limiter
    app.state.handshake_limiter = handshake_limiter
    app.state.ip_concurrency_limiter = ip_concurrency_limiter
    app.state.replay_cache = replay_cache

    raw_origins = [o.strip() for o in (cfg.cors_origins or "").split(",") if o.strip()]
    if raw_origins:
        wildcard = "*" in raw_origins
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"] if wildcard else raw_origins,
            allow_credentials=not wildcard,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=[
                "Authorization",
                "X-API-Key",
                "X-OCR-Proof",
                "X-OCR-Ticket",
                "X-OCR-Timestamp",
                "X-OCR-Nonce",
                "X-OCR-Signature",
                "Content-Type",
                "Accept",
            ],
        )

    @app.middleware("http")
    async def _security_gate(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        client_ip = _get_client_ip(request)
        if not ip_allowlist.is_allowed(client_ip):
            return JSONResponse(status_code=403, content={"detail": "禁止访问"})
        if rate_limiter.is_banned(client_ip):
            return JSONResponse(status_code=429, content={"detail": "请求受限"})
        return await call_next(request)

    @app.exception_handler(InvalidImageError)
    async def _handle_invalid_image(_request: Request, exc: InvalidImageError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc) or "无效图像"})

    @app.exception_handler(QueueFullError)
    async def _handle_queue_full(_request: Request, exc: QueueFullError) -> JSONResponse:
        return JSONResponse(status_code=429, content={"detail": str(exc) or "队列已满"})

    async def verify_auth(request: Request) -> None:
        if auth_mode == "none":
            return

        client_ip = _get_client_ip(request)
        ticket_hdr = request.headers.get("x-ocr-ticket")
        ts_hdr = request.headers.get("x-ocr-timestamp")
        nonce_hdr = request.headers.get("x-ocr-nonce")
        sig_hdr = request.headers.get("x-ocr-signature")

        # Built-in zero-config OHP-v1 mode (default)
        if auth_mode == "builtin":
            if not (ticket_hdr and ts_hdr and nonce_hdr and sig_hdr):
                rate_limiter.record_failure(client_ip)
                raise HTTPException(status_code=401, detail="需协议握手认证")

            ticket_info = verify_ohp_ticket(
                app.state.server_secret,
                ticket_hdr,
                client_ip=client_ip,
            )
            if ticket_info is None:
                rate_limiter.record_failure(client_ip)
                raise HTTPException(status_code=401, detail="票据无效")

            client_nonce, server_nonce, is_expired = ticket_info
            if is_expired:
                raise HTTPException(status_code=401, detail="票据已过期")

            body_bytes = await _read_body_bounded(
                request,
                _max_body_bytes_for_request(request, cfg),
            )
            path_with_query = request.url.path + (
                f"?{request.url.query}" if request.url.query else ""
            )
            session_key = derive_session_key(client_nonce, server_nonce)
            valid_sig = verify_hmac_signature(
                session_key,
                timestamp=ts_hdr,
                nonce=nonce_hdr,
                signature=sig_hdr,
                method=request.method,
                path_with_query=path_with_query,
                body=body_bytes,
                ttl_seconds=cfg.signature_ttl_seconds,
                replay_cache=replay_cache,
            )
            if valid_sig:
                rate_limiter.record_success(client_ip)
                return

            rate_limiter.record_failure(client_ip)
            raise HTTPException(status_code=401, detail="签名无效")

        # Explicit private `key` mode (when OCR_API_KEY is configured or OCR_AUTH_MODE=key)
        if ts_hdr is not None or nonce_hdr is not None or sig_hdr is not None:
            if not (ts_hdr and nonce_hdr and sig_hdr):
                rate_limiter.record_failure(client_ip)
                raise HTTPException(status_code=401, detail="签名无效")

            body_bytes = await _read_body_bounded(
                request,
                _max_body_bytes_for_request(request, cfg),
            )
            path_with_query = request.url.path + (
                f"?{request.url.query}" if request.url.query else ""
            )
            valid_sig = verify_hmac_signature(
                active_key,
                timestamp=ts_hdr,
                nonce=nonce_hdr,
                signature=sig_hdr,
                method=request.method,
                path_with_query=path_with_query,
                body=body_bytes,
                ttl_seconds=cfg.signature_ttl_seconds,
                replay_cache=replay_cache,
            )
            if valid_sig:
                rate_limiter.record_success(client_ip)
                return
            rate_limiter.record_failure(client_ip)
            raise HTTPException(status_code=401, detail="签名无效")

        if cfg.require_signature:
            rate_limiter.record_failure(client_ip)
            raise HTTPException(status_code=401, detail="需签名认证")

        candidate = _extract_header_token(request)
        if candidate and hmac.compare_digest(
            candidate.encode("utf-8"),
            active_key.encode("utf-8"),
        ):
            rate_limiter.record_success(client_ip)
            return

        rate_limiter.record_failure(client_ip)
        raise HTTPException(status_code=401, detail="未授权")

    async def enforce_ocr_quota(request: Request) -> None:
        client_ip = _get_client_ip(request)
        if not ocr_quota_limiter.allow(client_ip):
            raise HTTPException(status_code=429, detail="请求过于频繁")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index(request: Request) -> HTMLResponse:
        if not cfg.web_ui:
            if auth_mode != "none":
                rate_limiter.record_failure(_get_client_ip(request))
            raise HTTPException(status_code=404, detail="未启用")
        return HTMLResponse(content=_STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/health", response_model=LivenessResponse, include_in_schema=False)
    @app.get("/healthz", response_model=LivenessResponse, include_in_schema=False)
    async def liveness() -> LivenessResponse:
        return LivenessResponse(status="ok")

    @app.post("/v1/handshake", response_model=HandshakeResponse)
    async def handshake(request: Request) -> HandshakeResponse | JSONResponse:
        client_ip = _get_client_ip(request)
        if not handshake_limiter.allow(client_ip):
            raise HTTPException(status_code=429, detail="握手过于频繁")

        raw_body = await _read_body_bounded(request, 4096)
        try:
            hs_req = HandshakeRequest.model_validate_json(raw_body)
        except ValidationError as exc:
            rate_limiter.record_failure(client_ip)
            raise HTTPException(status_code=401, detail="握手参数无效") from exc

        proof_hdr = request.headers.get("x-ocr-proof", "")
        if not verify_handshake_proof(
            ts=hs_req.ts,
            client_nonce=hs_req.client_nonce,
            client_name=hs_req.client,
            proof=proof_hdr,
        ):
            rate_limiter.record_failure(client_ip)
            raise HTTPException(status_code=401, detail="握手证明无效")

        srv_now = int(time.time())
        if abs(srv_now - hs_req.ts) > cfg.signature_ttl_seconds:
            return JSONResponse(
                status_code=409,
                content={"detail": "时钟偏差", "server_time": srv_now},
            )

        rate_limiter.record_success(client_ip)
        ttl = max(60, int(cfg.ticket_ttl_seconds))
        server_nonce = secrets.token_hex(16)
        exp = srv_now + ttl
        ticket = issue_ohp_ticket(
            app.state.server_secret,
            client_nonce=hs_req.client_nonce,
            server_nonce=server_nonce,
            exp=exp,
            client_ip=client_ip,
        )
        return HandshakeResponse(
            protocol=OHP_VERSION,
            ticket=ticket,
            server_nonce=server_nonce,
            server_time=srv_now,
            expires_in=ttl,
        )

    @app.get("/v1/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        if not is_loopback_ip(_get_client_ip(request)):
            await verify_auth(request)
        return mgr.get_health()

    @app.get(
        "/v1/models",
        response_model=ModelListResponse,
        dependencies=[Depends(verify_auth)],
    )
    async def models() -> ModelListResponse:
        cards = [
            ModelCard(id=info.name, name=info.name, loaded=info.loaded)
            for info in mgr.list_models()
        ]
        return ModelListResponse(object="list", data=cards)

    @app.post(
        "/v1/ocr",
        response_model=OcrResponse,
        dependencies=[Depends(verify_auth), Depends(enforce_ocr_quota)],
    )
    async def ocr_single(
        request: Request,
        model: Annotated[ModelTier | None, Query()] = None,
        roi: Annotated[str | None, Query()] = None,
        sort: Annotated[bool | None, Query()] = None,
        preprocess: Annotated[bool | None, Query()] = None,
        min_score: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
        format: Annotated[str | None, Query()] = None,
        include_markdown: Annotated[str | None, Query()] = None,
        pages: Annotated[str | None, Query()] = None,
        page_map: Annotated[str | None, Query()] = None,
        z_main: Annotated[str | None, Query()] = None,
        z_header: Annotated[str | None, Query()] = None,
        z_footer: Annotated[str | None, Query()] = None,
        mirror: Annotated[str | None, Query()] = None,
    ) -> Response | OcrResponse:
        max_bytes = int(cfg.max_upload_mb * 1024 * 1024)
        content_type = request.headers.get("content-type", "").lower()

        eff_model: ModelTier | None = model
        eff_roi: list[int] | None = _parse_roi(roi)
        eff_sort: bool = True if sort is None else sort
        eff_preprocess: bool = True if preprocess is None else preprocess
        eff_min_score: float = 0.5 if min_score is None else min_score
        eff_format: str | None = format
        raw_inc_md: Any = include_markdown
        eff_pages: str | None = pages
        eff_page_map: str | None = page_map
        raw_z_main: Any = z_main
        raw_z_header: Any = z_header
        raw_z_footer: Any = z_footer
        raw_mirror: Any = mirror

        if "multipart/form-data" in content_type:
            form = await request.form()
            upload: Any = None
            for field_name in _UPLOAD_FIELD_NAMES:
                candidate = form.get(field_name)
                if candidate is not None and hasattr(candidate, "read"):
                    upload = candidate
                    break
            if upload is None:
                for val in form.values():
                    if hasattr(val, "read"):
                        upload = val
                        break

            if upload is not None:
                data = await upload.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise HTTPException(status_code=413, detail="文件过大")
                if not data:
                    raise InvalidImageError("空文件")
            else:
                b64_text = ""
                for field_name in _TEXT_IMAGE_FIELD_NAMES:
                    raw_val = form.get(field_name)
                    if isinstance(raw_val, str) and raw_val.strip():
                        b64_text = raw_val
                        break
                if not b64_text:
                    raise HTTPException(status_code=400, detail="缺少文件字段 file 或 image")
                data = _decode_base64_image(b64_text, max_bytes)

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
            if raw_inc_md is None and "include_markdown" in form:
                raw_inc_md = form.get("include_markdown")
            if eff_pages is None and "pages" in form:
                v_pages = form.get("pages")
                eff_pages = str(v_pages) if v_pages is not None else None
            if eff_page_map is None and "page_map" in form:
                v_pmap = form.get("page_map")
                eff_page_map = str(v_pmap) if v_pmap is not None else None
            if raw_z_main is None and "z_main" in form:
                raw_z_main = form.get("z_main")
            if raw_z_header is None and "z_header" in form:
                raw_z_header = form.get("z_header")
            if raw_z_footer is None and "z_footer" in form:
                raw_z_footer = form.get("z_footer")
            if raw_mirror is None and "mirror" in form:
                raw_mirror = form.get("mirror")

        elif "application/json" in content_type:
            json_limit = int(max_bytes * 1.45) + 65536
            raw_body = await _read_body_bounded(request, json_limit)
            try:
                payload = OcrJsonRequest.model_validate_json(raw_body)
            except ValidationError as exc:
                raise RequestValidationError(exc.errors()) from exc

            data = _decode_base64_image(payload.resolved_image, max_bytes)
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
            if eff_format is None and payload.format is not None:
                eff_format = payload.format
            if raw_inc_md is None and payload.include_markdown is not None:
                raw_inc_md = payload.include_markdown
            if eff_pages is None and payload.pages is not None:
                eff_pages = payload.pages
            if eff_page_map is None and payload.page_map is not None:
                eff_page_map = payload.page_map
            if raw_z_main is None and payload.z_main is not None:
                raw_z_main = payload.z_main
            if raw_z_header is None and payload.z_header is not None:
                raw_z_header = payload.z_header
            if raw_z_footer is None and payload.z_footer is not None:
                raw_z_footer = payload.z_footer
            if raw_mirror is None and payload.mirror is not None:
                raw_mirror = payload.mirror

        elif "application/x-www-form-urlencoded" in content_type:
            form_limit = int(max_bytes * 1.45) + 65536
            raw_body = await _read_body_bounded(request, form_limit)
            parsed_qs = urllib.parse.parse_qs(
                raw_body.decode("utf-8", errors="replace"),
                keep_blank_values=False,
            )
            b64_text = ""
            for field_name in _TEXT_IMAGE_FIELD_NAMES:
                vals = parsed_qs.get(field_name)
                if vals and vals[0].strip():
                    b64_text = vals[0]
                    break
            if not b64_text:
                raise HTTPException(status_code=400, detail="缺少图像字段 image")
            data = _decode_base64_image(b64_text, max_bytes)
            if eff_model is None and "model" in parsed_qs:
                eff_model = _parse_model_tier(parsed_qs["model"][0])
            if eff_roi is None and "roi" in parsed_qs:
                eff_roi = _parse_roi(parsed_qs["roi"][0])
            if sort is None and "sort" in parsed_qs:
                eff_sort = _parse_bool(parsed_qs["sort"][0], True)
            if preprocess is None and "preprocess" in parsed_qs:
                eff_preprocess = _parse_bool(parsed_qs["preprocess"][0], True)
            if min_score is None and "min_score" in parsed_qs:
                eff_min_score = _parse_min_score(parsed_qs["min_score"][0], 0.5)
            if eff_format is None and "format" in parsed_qs:
                eff_format = parsed_qs["format"][0]
            if raw_inc_md is None and "include_markdown" in parsed_qs:
                raw_inc_md = parsed_qs["include_markdown"][0]
            if eff_pages is None and "pages" in parsed_qs:
                eff_pages = parsed_qs["pages"][0]
            if eff_page_map is None and "page_map" in parsed_qs:
                eff_page_map = parsed_qs["page_map"][0]
            if raw_z_main is None and "z_main" in parsed_qs:
                raw_z_main = parsed_qs["z_main"][0]
            if raw_z_header is None and "z_header" in parsed_qs:
                raw_z_header = parsed_qs["z_header"][0]
            if raw_z_footer is None and "z_footer" in parsed_qs:
                raw_z_footer = parsed_qs["z_footer"][0]
            if raw_mirror is None and "mirror" in parsed_qs:
                raw_mirror = parsed_qs["mirror"][0]

        else:
            data = await _read_body_bounded(request, max_bytes)
            if not data:
                raise InvalidImageError("空请求体")

        out_mode = _resolve_output_mode(eff_format, request.headers.get("accept", ""))
        eff_include_md = _parse_bool(raw_inc_md, False)
        eff_mirror = _parse_bool(raw_mirror, False)

        if eff_pages is not None and eff_pages.strip():
            parse_page_spec(eff_pages, max_page=None, param_name="pages")
        if eff_page_map is not None and eff_page_map.strip():
            parse_page_spec(eff_page_map, max_page=None, param_name="page_map")

        zones_cfg = ZonesRequestConfig(
            pages=eff_pages,
            page_map=eff_page_map,
            z_main=parse_zone_box(raw_z_main, param_name="z_main"),
            z_header=parse_zone_box(raw_z_header, param_name="z_header"),
            z_footer=parse_zone_box(raw_z_footer, param_name="z_footer"),
            mirror=eff_mirror,
        )

        rec_kwargs: dict[str, Any] = {
            "model": eff_model,
            "roi": eff_roi,
            "sort": eff_sort,
            "preprocess": eff_preprocess,
            "min_score": eff_min_score,
        }
        if _supports_format_markdown(mgr):
            rec_kwargs["format_markdown"] = (out_mode == "markdown") or eff_include_md
        if zones_cfg.is_active and _supports_mgr_param(mgr, "zones_config"):
            rec_kwargs["zones_config"] = zones_cfg

        client_ip = _get_client_ip(request)
        with ip_concurrency_limiter.guard(client_ip) as allowed_slot:
            if not allowed_slot:
                raise HTTPException(status_code=429, detail="并发请求过多")
            result = await mgr.recognize_bytes(data, **rec_kwargs)

        if out_mode == "text":
            return PlainTextResponse(content=result.text)
        if out_mode == "markdown":
            md_val = getattr(result, "markdown", None)
            md_content = str(md_val) if md_val is not None else _format_markdown(result)
            return PlainTextResponse(
                content=md_content,
                media_type="text/markdown; charset=utf-8",
            )
        return result

    @app.post(
        "/v1/ocr/batch",
        response_model=BatchOcrResponse,
        dependencies=[Depends(verify_auth), Depends(enforce_ocr_quota)],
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
        client_ip = _get_client_ip(request)

        with ip_concurrency_limiter.guard(client_ip) as allowed_slot:
            if not allowed_slot:
                raise HTTPException(status_code=429, detail="并发请求过多")

            if "multipart/form-data" in content_type:
                form = await request.form()
                raw_files: list[Any] = []
                for key_name in ("files", "file", "images", "image"):
                    raw_files = [f for f in form.getlist(key_name) if hasattr(f, "read")]
                    if raw_files:
                        break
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
                            img_bytes = _decode_base64_image(item.resolved_image, max_bytes)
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

    @app.post(
        "/v1/chat/completions",
        response_model=ChatCompletionResponse,
        dependencies=[Depends(verify_auth), Depends(enforce_ocr_quota)],
    )
    async def openai_vision_completions(
        request: Request,
    ) -> Response | ChatCompletionResponse:
        max_bytes = int(cfg.max_upload_mb * 1024 * 1024)
        body_limit = _max_body_bytes_for_request(request, cfg)
        raw_body = await _read_body_bounded(request, body_limit)
        try:
            chat_req = ChatCompletionRequest.model_validate_json(raw_body)
        except ValidationError as exc:
            raise RequestValidationError(exc.errors()) from exc

        raw_images = _extract_vision_images(chat_req.messages)
        if not raw_images:
            raise HTTPException(status_code=400, detail="消息中未包含图像数据")
        if len(raw_images) > _MAX_VISION_IMAGES:
            raise HTTPException(status_code=400, detail=f"单次最多支持 {_MAX_VISION_IMAGES} 张图像")

        tier = _resolve_vision_tier(chat_req.model, cfg.default_model)
        texts: list[str] = []
        client_ip = _get_client_ip(request)
        with ip_concurrency_limiter.guard(client_ip) as allowed_slot:
            if not allowed_slot:
                raise HTTPException(status_code=429, detail="并发请求过多")
            for raw_img in raw_images:
                img_bytes = _decode_base64_image(raw_img, max_bytes)
                ocr_res = await mgr.recognize_bytes(img_bytes, model=tier)
                if ocr_res.text:
                    texts.append(ocr_res.text)

        merged_text = "\n\n".join(texts)
        completion_id = f"chatcmpl-{secrets.token_hex(12)}"
        created_ts = int(time.time())
        model_label = (chat_req.model or tier).strip() or tier

        if chat_req.stream:
            async def _sse_stream() -> AsyncIterator[bytes]:
                role_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_label,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n".encode()
                content_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_label,
                    "choices": [{"index": 0, "delta": {"content": merged_text}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(content_chunk, ensure_ascii=False)}\n\n".encode()
                stop_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_label,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(stop_chunk, ensure_ascii=False)}\n\n".encode()
                yield b"data: [DONE]\n\n"

            return StreamingResponse(_sse_stream(), media_type="text/event-stream")

        tok_est = max(1, len(merged_text) // 2) if merged_text else 0
        return ChatCompletionResponse(
            id=completion_id,
            created=created_ts,
            model=model_label,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatCompletionMessage(role="assistant", content=merged_text),
                    finish_reason="stop",
                )
            ],
            usage=ChatCompletionUsage(
                prompt_tokens=len(raw_images) * 64,
                completion_tokens=tok_est,
                total_tokens=len(raw_images) * 64 + tok_est,
            ),
        )

    return app


app = create_app()
