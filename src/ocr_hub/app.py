"""FastAPI HTTP application for OCR Hub (`v0.6.0` with zero-config `OHP-v1` anti-abuse gate)."""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import hmac
import inspect
import json
import os
import re
import secrets
import sys
import time
import urllib.parse
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import ValidationError
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Receive, Scope, Send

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
    TrustedProxyExtractor,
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
    re.IGNORECASE,
)
_UPLOAD_FIELD_NAMES = ("file", "image", "img", "upload", "document")
_TEXT_IMAGE_FIELD_NAMES = ("image", "image_base64", "file", "data", "base64")


@lru_cache(maxsize=1)
def _load_static_index() -> str:
    return _STATIC_INDEX.read_text(encoding="utf-8")


def _decode_base64_image(b64_str: str, max_bytes: int) -> bytes:
    raw_str = b64_str.strip()
    if raw_str.lower().startswith(("http://", "https://")):
        raise InvalidImageError("仅支持 Base64 或 data: 图像数据")
    if raw_str.lower().startswith("data:") and "," in raw_str:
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
        out: list[int] = []
        for v in raw_roi:
            if isinstance(v, bool):
                raise InvalidImageError("无效 ROI 参数")
            try:
                out.append(int(v))
            except (TypeError, ValueError, OverflowError) as exc:
                raise InvalidImageError("无效 ROI 参数") from exc
        return out

    text = raw_roi.strip()
    if not text:
        return None
    try:
        if text.startswith("["):
            parsed = json.loads(text)
            if not isinstance(parsed, list) or len(parsed) != 4:
                raise InvalidImageError("无效 ROI 参数")
            out = []
            for v in parsed:
                if isinstance(v, bool):
                    raise InvalidImageError("无效 ROI 参数")
                out.append(int(v))
            return out
        parts = [p.strip() for p in text.split(",")]
        if len(parts) != 4:
            raise InvalidImageError("无效 ROI 参数")
        return [int(p) for p in parts]
    except (ValueError, TypeError, OverflowError, RecursionError, json.JSONDecodeError) as exc:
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
            file_obj = part.get("file")
            if isinstance(file_obj, dict):
                file_data = file_obj.get("file_data")
                if isinstance(file_data, str) and file_data.strip():
                    found.append(file_data.strip())
                    continue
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


def _normalize_opt_str(val: Any) -> str | None:
    if val is None:
        return None
    text = str(val).strip()
    return text if text else None


def _build_zones_config(
    *,
    pages: str | None,
    page_map: str | None,
    z_main: Any,
    z_header: Any,
    z_footer: Any,
    mirror: bool,
) -> ZonesRequestConfig:
    if pages is not None and pages.strip():
        parse_page_spec(pages, max_page=None, param_name="pages")
    if page_map is not None and page_map.strip():
        parse_page_spec(page_map, max_page=None, param_name="page_map")
    return ZonesRequestConfig(
        pages=pages,
        page_map=page_map,
        z_main=parse_zone_box(z_main, param_name="z_main"),
        z_header=parse_zone_box(z_header, param_name="z_header"),
        z_footer=parse_zone_box(z_footer, param_name="z_footer"),
        mirror=mirror,
    )


def _strip_root_path(path: str, root_path: str) -> str:
    if root_path and root_path != "/":
        norm_root = root_path.rstrip("/")
        if path.startswith(norm_root + "/"):
            return path[len(norm_root) :]
        if path == norm_root:
            return "/"
    return path


def _canonical_path_with_query(request: Request) -> str:
    root_path = str(request.scope.get("root_path") or "")
    path = _strip_root_path(request.url.path, root_path)
    raw_query = request.scope.get("query_string")
    if isinstance(raw_query, (bytes, bytearray)) and raw_query:
        return f"{path}?{bytes(raw_query).decode('latin-1')}"
    if request.url.query:
        return f"{path}?{request.url.query}"
    raw_path = request.scope.get("raw_path")
    if isinstance(raw_path, (bytes, bytearray)) and raw_path.endswith(b"?"):
        return f"{path}?"
    return path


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
    path = _strip_root_path(request.url.path, str(request.scope.get("root_path") or ""))
    content_type = request.headers.get("content-type", "").lower()
    if path in ("/v1/ocr/batch", "/v1/chat/completions"):
        return max(max_bytes + 131072, int(getattr(cfg, "max_batch_mb", 48) * 1024 * 1024))
    if path == "/v1/ocr":
        if (
            "application/json" in content_type
            or "application/x-www-form-urlencoded" in content_type
            or "multipart/form-data" in content_type
        ):
            return int(max_bytes * 1.45) + 65536
        return max_bytes
    return 65536


def _check_content_length(request: Request, max_bytes: int) -> None:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                raise HTTPException(status_code=413, detail="文件过大")
        except ValueError:
            pass


async def _read_body_bounded(request: Request, max_bytes: int) -> bytes:
    _check_content_length(request, max_bytes)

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


def _build_recognize_kwargs(
    mgr: OcrManager,
    *,
    model: ModelTier | None,
    roi: list[int] | None,
    sort: bool,
    preprocess: bool,
    min_score: float,
    format_markdown: bool,
    zones_cfg: ZonesRequestConfig,
) -> dict[str, Any]:
    rec_kwargs: dict[str, Any] = {
        "model": model,
        "roi": roi,
        "sort": sort,
        "preprocess": preprocess,
        "min_score": min_score,
    }
    if _supports_format_markdown(mgr):
        rec_kwargs["format_markdown"] = format_markdown
    if zones_cfg.is_active and _supports_mgr_param(mgr, "zones_config"):
        rec_kwargs["zones_config"] = zones_cfg
    return rec_kwargs


def create_app(
    settings: Settings | None = None,
    manager: OcrManager | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    mgr = manager or OcrManager(cfg)
    auth_mode, active_key, key_path, created_key = resolve_auth_config(cfg)

    raw_internal_secret = os.environ.get("OCR_INTERNAL_SERVER_SECRET", "").strip()
    if len(raw_internal_secret) == 64:
        try:
            server_secret = bytes.fromhex(raw_internal_secret)
        except ValueError:
            server_secret = secrets.token_bytes(32)
    else:
        server_secret = secrets.token_bytes(32)

    proxy_extractor = TrustedProxyExtractor(str(getattr(cfg, "trusted_proxies", "")))
    ip_allowlist = IpAllowlist(cfg.allowed_ips)
    rate_limiter = AuthRateLimiter(
        max_failures=cfg.auth_max_failures,
        ban_seconds=cfg.auth_ban_seconds,
    )
    ocr_quota_limiter = IpQuotaLimiter(
        rpm=cfg.rate_limit_rpm,
        burst=cfg.rate_limit_burst,
    )
    read_quota_limiter = IpQuotaLimiter(
        rpm=max(60, cfg.rate_limit_rpm * 3),
        burst=max(20, cfg.rate_limit_burst * 2),
    )
    handshake_limiter = IpQuotaLimiter(
        rpm=cfg.handshake_rpm,
        burst=max(4, min(10, cfg.handshake_rpm)),
    )
    ip_concurrency_limiter = IpConcurrencyLimiter(
        max_inflight=cfg.max_per_ip_inflight,
    )
    replay_cache = ReplayCache(ttl_seconds=cfg.signature_ttl_seconds * 2 + 5)

    def _get_client_ip(request: Request) -> str | None:
        peer_ip = request.client.host if request.client else None
        return proxy_extractor.extract(
            peer_ip,
            request.headers.get("x-forwarded-for", ""),
            request.headers.get("x-real-ip", ""),
        )

    async def _security_cleanup_loop() -> None:
        while True:
            await asyncio.sleep(60.0)
            replay_cache.purge_expired()
            rate_limiter.purge_expired()
            ocr_quota_limiter.purge_expired()
            read_quota_limiter.purge_expired()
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
    app.state.proxy_extractor = proxy_extractor
    app.state.ip_allowlist = ip_allowlist
    app.state.rate_limiter = rate_limiter
    app.state.ocr_quota_limiter = ocr_quota_limiter
    app.state.read_quota_limiter = read_quota_limiter
    app.state.handshake_limiter = handshake_limiter
    app.state.ip_concurrency_limiter = ip_concurrency_limiter
    app.state.replay_cache = replay_cache

    class _SecurityGateMiddleware:
        def __init__(self, app_inner: ASGIApp) -> None:
            self.app = app_inner

        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            if scope["type"] != "http":
                await self.app(scope, receive, send)
                return
            request = Request(scope, receive)
            client_ip = _get_client_ip(request)
            if not ip_allowlist.is_allowed(client_ip):
                resp = JSONResponse(status_code=403, content={"detail": "禁止访问"})
                await resp(scope, receive, send)
                return
            if rate_limiter.is_banned(client_ip):
                resp = JSONResponse(status_code=429, content={"detail": "请求受限"})
                await resp(scope, receive, send)
                return
            await self.app(scope, receive, send)

    # Register _SecurityGateMiddleware first so CORSMiddleware is outermost.
    app.add_middleware(_SecurityGateMiddleware)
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

    @app.exception_handler(InvalidImageError)
    async def _handle_invalid_image(_request: Request, exc: InvalidImageError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc) or "无效图像"})

    @app.exception_handler(QueueFullError)
    async def _handle_queue_full(_request: Request, exc: QueueFullError) -> JSONResponse:
        return JSONResponse(status_code=429, content={"detail": str(exc) or "队列已满"})

    @app.exception_handler(ClientDisconnect)
    async def _handle_client_disconnect(_request: Request, _exc: ClientDisconnect) -> Response:
        return Response(status_code=499)

    def _verify_auth_pre_body(request: Request) -> tuple[bool, str | None]:
        _check_content_length(request, _max_body_bytes_for_request(request, cfg))
        if auth_mode == "none":
            return (False, None)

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

            return (True, derive_session_key(client_nonce, server_nonce))

        # Explicit private `key` mode (when OCR_API_KEY is configured or OCR_AUTH_MODE=key)
        if ts_hdr is not None or nonce_hdr is not None or sig_hdr is not None:
            if not (ts_hdr and nonce_hdr and sig_hdr):
                rate_limiter.record_failure(client_ip)
                raise HTTPException(
                    status_code=401,
                    detail="签名无效",
                    headers={"X-OCR-Server-Time": str(int(time.time()))},
                )
            return (True, active_key)

        if cfg.require_signature:
            rate_limiter.record_failure(client_ip)
            raise HTTPException(
                status_code=401,
                detail="需签名认证",
                headers={"X-OCR-Server-Time": str(int(time.time()))},
            )

        candidate = _extract_header_token(request)
        if candidate and hmac.compare_digest(
            candidate.encode("utf-8"),
            active_key.encode("utf-8"),
        ):
            rate_limiter.record_success(client_ip)
            return (False, None)

        rate_limiter.record_failure(client_ip)
        raise HTTPException(status_code=401, detail="未授权")

    async def _verify_auth_body(
        request: Request,
        needs_hmac: bool,
        hmac_secret: str | None,
    ) -> bytes | None:
        if not needs_hmac or hmac_secret is None:
            return None

        client_ip = _get_client_ip(request)
        ts_hdr = request.headers.get("x-ocr-timestamp") or ""
        nonce_hdr = request.headers.get("x-ocr-nonce") or ""
        sig_hdr = request.headers.get("x-ocr-signature") or ""

        body_bytes = await _read_body_bounded(
            request,
            _max_body_bytes_for_request(request, cfg),
        )
        valid_sig = verify_hmac_signature(
            hmac_secret,
            timestamp=ts_hdr,
            nonce=nonce_hdr,
            signature=sig_hdr,
            method=request.method,
            path_with_query=_canonical_path_with_query(request),
            body=body_bytes,
            ttl_seconds=cfg.signature_ttl_seconds,
            replay_cache=replay_cache,
        )
        if valid_sig:
            rate_limiter.record_success(client_ip)
            return body_bytes

        rate_limiter.record_failure(client_ip)
        raise HTTPException(
            status_code=401,
            detail="签名无效",
            headers={"X-OCR-Server-Time": str(int(time.time()))},
        )

    async def verify_auth(request: Request) -> None:
        needs_hmac, hmac_secret = _verify_auth_pre_body(request)
        await _verify_auth_body(request, needs_hmac, hmac_secret)

    async def enforce_ocr_quota(request: Request) -> None:
        client_ip = _get_client_ip(request)
        if not ocr_quota_limiter.allow(client_ip):
            raise HTTPException(status_code=429, detail="请求过于频繁")

    async def enforce_read_quota(request: Request) -> None:
        client_ip = _get_client_ip(request)
        if not read_quota_limiter.allow(client_ip):
            raise HTTPException(status_code=429, detail="请求过于频繁")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index(request: Request) -> HTMLResponse:
        if not cfg.web_ui:
            if auth_mode != "none":
                rate_limiter.record_failure(_get_client_ip(request))
            raise HTTPException(status_code=404, detail="未启用")
        return HTMLResponse(content=_load_static_index())

    @app.get("/health", response_model=LivenessResponse, include_in_schema=False)
    @app.get("/healthz", response_model=LivenessResponse, include_in_schema=False)
    async def liveness() -> LivenessResponse:
        return LivenessResponse(status="ok")

    @app.post("/v1/handshake", response_model=HandshakeResponse)
    async def handshake(request: Request) -> HandshakeResponse | JSONResponse:
        if auth_mode == "key":
            raise HTTPException(status_code=403, detail="未启用握手")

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
        client_ip = _get_client_ip(request)
        if not is_loopback_ip(client_ip):
            if not read_quota_limiter.allow(client_ip):
                raise HTTPException(status_code=429, detail="请求过于频繁")
            await verify_auth(request)
        return mgr.get_health()

    @app.get(
        "/v1/models",
        response_model=ModelListResponse,
        dependencies=[Depends(verify_auth), Depends(enforce_read_quota)],
    )
    async def models() -> ModelListResponse:
        cards = [
            ModelCard(id=info.name, name=info.name, loaded=info.loaded)
            for info in mgr.list_models()
        ]
        return ModelListResponse(object="list", data=cards)

    @app.post("/v1/ocr", response_model=OcrResponse)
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
        needs_hmac, hmac_secret = _verify_auth_pre_body(request)
        await enforce_ocr_quota(request)

        max_bytes = int(cfg.max_upload_mb * 1024 * 1024)
        body_limit = _max_body_bytes_for_request(request, cfg)
        content_type = request.headers.get("content-type", "").lower()
        client_ip = _get_client_ip(request)

        with ip_concurrency_limiter.guard(client_ip) as allowed_slot:
            if not allowed_slot:
                raise HTTPException(status_code=429, detail="并发请求过多")

            body_bytes = await _verify_auth_body(request, needs_hmac, hmac_secret)

            eff_model: ModelTier | None = model
            eff_roi: list[int] | None = _parse_roi(roi)
            eff_sort: bool = True if sort is None else sort
            eff_preprocess: bool = True if preprocess is None else preprocess
            eff_min_score: float = 0.5 if min_score is None else min_score
            eff_format: str | None = _normalize_opt_str(format)
            raw_inc_md: Any = _normalize_opt_str(include_markdown)
            eff_pages: str | None = _normalize_opt_str(pages)
            eff_page_map: str | None = _normalize_opt_str(page_map)
            raw_z_main: Any = _normalize_opt_str(z_main)
            raw_z_header: Any = _normalize_opt_str(z_header)
            raw_z_footer: Any = _normalize_opt_str(z_footer)
            raw_mirror: Any = _normalize_opt_str(mirror)

            if "multipart/form-data" in content_type:
                if body_bytes is None:
                    await _read_body_bounded(request, body_limit)
                part_limit = int(max_bytes * 1.45) + 65536
                async with request.form(
                    max_files=2,
                    max_fields=32,
                    max_part_size=part_limit,
                ) as form:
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
                        del b64_text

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
                        eff_format = _normalize_opt_str(form.get("format"))
                    if raw_inc_md is None and "include_markdown" in form:
                        raw_inc_md = _normalize_opt_str(form.get("include_markdown"))
                    if eff_pages is None and "pages" in form:
                        eff_pages = _normalize_opt_str(form.get("pages"))
                    if eff_page_map is None and "page_map" in form:
                        eff_page_map = _normalize_opt_str(form.get("page_map"))
                    if raw_z_main is None and "z_main" in form:
                        raw_z_main = _normalize_opt_str(form.get("z_main"))
                    if raw_z_header is None and "z_header" in form:
                        raw_z_header = _normalize_opt_str(form.get("z_header"))
                    if raw_z_footer is None and "z_footer" in form:
                        raw_z_footer = _normalize_opt_str(form.get("z_footer"))
                    if raw_mirror is None and "mirror" in form:
                        raw_mirror = _normalize_opt_str(form.get("mirror"))

            elif "application/json" in content_type:
                raw_body = (
                    body_bytes
                    if body_bytes is not None
                    else await _read_body_bounded(request, body_limit)
                )
                try:
                    payload = OcrJsonRequest.model_validate_json(raw_body)
                except ValidationError as exc:
                    raise RequestValidationError(
                        exc.errors(include_input=False, include_url=False)
                    ) from exc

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
                    eff_pages = _normalize_opt_str(payload.pages)
                if eff_page_map is None and payload.page_map is not None:
                    eff_page_map = _normalize_opt_str(payload.page_map)
                if raw_z_main is None and payload.z_main is not None:
                    raw_z_main = payload.z_main
                if raw_z_header is None and payload.z_header is not None:
                    raw_z_header = payload.z_header
                if raw_z_footer is None and payload.z_footer is not None:
                    raw_z_footer = payload.z_footer
                if raw_mirror is None and payload.mirror is not None:
                    raw_mirror = payload.mirror
                del raw_body, payload

            elif "application/x-www-form-urlencoded" in content_type:
                raw_body = (
                    body_bytes
                    if body_bytes is not None
                    else await _read_body_bounded(request, body_limit)
                )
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
                    eff_format = _normalize_opt_str(parsed_qs["format"][0])
                if raw_inc_md is None and "include_markdown" in parsed_qs:
                    raw_inc_md = _normalize_opt_str(parsed_qs["include_markdown"][0])
                if eff_pages is None and "pages" in parsed_qs:
                    eff_pages = _normalize_opt_str(parsed_qs["pages"][0])
                if eff_page_map is None and "page_map" in parsed_qs:
                    eff_page_map = _normalize_opt_str(parsed_qs["page_map"][0])
                if raw_z_main is None and "z_main" in parsed_qs:
                    raw_z_main = _normalize_opt_str(parsed_qs["z_main"][0])
                if raw_z_header is None and "z_header" in parsed_qs:
                    raw_z_header = _normalize_opt_str(parsed_qs["z_header"][0])
                if raw_z_footer is None and "z_footer" in parsed_qs:
                    raw_z_footer = _normalize_opt_str(parsed_qs["z_footer"][0])
                if raw_mirror is None and "mirror" in parsed_qs:
                    raw_mirror = _normalize_opt_str(parsed_qs["mirror"][0])
                del raw_body, parsed_qs, b64_text

            else:
                data = (
                    body_bytes
                    if body_bytes is not None
                    else await _read_body_bounded(request, body_limit)
                )
                if not data:
                    raise InvalidImageError("空请求体")

            body_bytes = None
            request._body = b""

            out_mode = _resolve_output_mode(eff_format, request.headers.get("accept", ""))
            eff_include_md = _parse_bool(raw_inc_md, False)
            eff_mirror = _parse_bool(raw_mirror, False)
            zones_cfg = _build_zones_config(
                pages=eff_pages,
                page_map=eff_page_map,
                z_main=raw_z_main,
                z_header=raw_z_header,
                z_footer=raw_z_footer,
                mirror=eff_mirror,
            )
            rec_kwargs = _build_recognize_kwargs(
                mgr,
                model=eff_model,
                roi=eff_roi,
                sort=eff_sort,
                preprocess=eff_preprocess,
                min_score=eff_min_score,
                format_markdown=(out_mode == "markdown") or eff_include_md,
                zones_cfg=zones_cfg,
            )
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

    @app.post("/v1/ocr/batch", response_model=BatchOcrResponse)
    async def ocr_batch(
        request: Request,
        model: Annotated[ModelTier | None, Query()] = None,
        sort: Annotated[bool | None, Query()] = None,
        preprocess: Annotated[bool | None, Query()] = None,
        min_score: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
        include_markdown: Annotated[str | None, Query()] = None,
        pages: Annotated[str | None, Query()] = None,
        page_map: Annotated[str | None, Query()] = None,
        z_main: Annotated[str | None, Query()] = None,
        z_header: Annotated[str | None, Query()] = None,
        z_footer: Annotated[str | None, Query()] = None,
        mirror: Annotated[str | None, Query()] = None,
    ) -> BatchOcrResponse:
        needs_hmac, hmac_secret = _verify_auth_pre_body(request)
        await enforce_ocr_quota(request)

        t0 = time.perf_counter()
        max_bytes = int(cfg.max_upload_mb * 1024 * 1024)
        body_limit = _max_body_bytes_for_request(request, cfg)
        content_type = request.headers.get("content-type", "").lower()
        batch_sem = asyncio.Semaphore(max(1, cfg.max_concurrency))
        client_ip = _get_client_ip(request)

        q_inc_md = _normalize_opt_str(include_markdown)
        q_pages = _normalize_opt_str(pages)
        q_page_map = _normalize_opt_str(page_map)
        q_z_main = _normalize_opt_str(z_main)
        q_z_header = _normalize_opt_str(z_header)
        q_z_footer = _normalize_opt_str(z_footer)
        q_mirror = _normalize_opt_str(mirror)

        with ip_concurrency_limiter.guard(client_ip) as allowed_slot:
            if not allowed_slot:
                raise HTTPException(status_code=429, detail="并发请求过多")

            body_bytes = await _verify_auth_body(request, needs_hmac, hmac_secret)
            disconnected = False

            if "multipart/form-data" in content_type:
                if body_bytes is None:
                    await _read_body_bounded(request, body_limit)

                file_payloads: list[tuple[str | None, bytes | None, str | None]] = []
                async with request.form(
                    max_files=_MAX_BATCH_ITEMS + 1,
                    max_fields=32,
                    max_part_size=max_bytes + 65536,
                ) as form:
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
                        preprocess
                        if preprocess is not None
                        else _parse_bool(form.get("preprocess"), True)
                    )
                    eff_min_score = (
                        min_score
                        if min_score is not None
                        else _parse_min_score(form.get("min_score"), 0.5)
                    )
                    eff_inc_md = _parse_bool(
                        q_inc_md if q_inc_md is not None else _normalize_opt_str(form.get("include_markdown")),
                        False,
                    )
                    eff_pages = q_pages if q_pages is not None else _normalize_opt_str(form.get("pages"))
                    eff_page_map = (
                        q_page_map
                        if q_page_map is not None
                        else _normalize_opt_str(form.get("page_map"))
                    )
                    eff_z_main = q_z_main if q_z_main is not None else _normalize_opt_str(form.get("z_main"))
                    eff_z_header = (
                        q_z_header
                        if q_z_header is not None
                        else _normalize_opt_str(form.get("z_header"))
                    )
                    eff_z_footer = (
                        q_z_footer
                        if q_z_footer is not None
                        else _normalize_opt_str(form.get("z_footer"))
                    )
                    eff_mirror = _parse_bool(
                        q_mirror if q_mirror is not None else _normalize_opt_str(form.get("mirror")),
                        False,
                    )

                    for upload in raw_files:
                        fname = getattr(upload, "filename", None)
                        chunk = await upload.read(max_bytes + 1)
                        if len(chunk) > max_bytes:
                            file_payloads.append((fname, None, "文件过大"))
                        elif not chunk:
                            file_payloads.append((fname, None, "空文件"))
                        else:
                            file_payloads.append((fname, chunk, None))

                body_bytes = None
                request._body = b""

                zones_cfg = _build_zones_config(
                    pages=eff_pages,
                    page_map=eff_page_map,
                    z_main=eff_z_main,
                    z_header=eff_z_header,
                    z_footer=eff_z_footer,
                    mirror=eff_mirror,
                )
                rec_kwargs = _build_recognize_kwargs(
                    mgr,
                    model=eff_model,
                    roi=None,
                    sort=eff_sort,
                    preprocess=eff_preprocess,
                    min_score=eff_min_score,
                    format_markdown=eff_inc_md,
                    zones_cfg=zones_cfg,
                )

                async def _run_upload(
                    idx: int,
                    item_tuple: tuple[str | None, bytes | None, str | None],
                ) -> BatchItemResult:
                    nonlocal disconnected
                    fname, img_bytes, pre_err = item_tuple
                    if pre_err is not None or img_bytes is None:
                        return BatchItemResult(index=idx, filename=fname, ok=False, error=pre_err)
                    async with batch_sem:
                        if disconnected or await request.is_disconnected():
                            disconnected = True
                            raise ClientDisconnect()
                        try:
                            res = await mgr.recognize_bytes(img_bytes, **rec_kwargs)
                            return BatchItemResult(index=idx, filename=fname, ok=True, result=res)
                        except HTTPException as exc:
                            return BatchItemResult(
                                index=idx,
                                filename=fname,
                                ok=False,
                                error=str(exc.detail),
                            )
                        except (InvalidImageError, QueueFullError) as exc:
                            return BatchItemResult(
                                index=idx,
                                filename=fname,
                                ok=False,
                                error=str(exc) or "无效图像",
                            )
                        except Exception as exc:  # noqa: BLE001
                            print(f"批量识别异常: {type(exc).__name__}: {exc}", file=sys.stderr)
                            return BatchItemResult(
                                index=idx,
                                filename=fname,
                                ok=False,
                                error="内部错误",
                            )

                results = list(
                    await asyncio.gather(
                        *(_run_upload(i, item) for i, item in enumerate(file_payloads))
                    )
                )

            elif "application/json" in content_type:
                raw_body = (
                    body_bytes
                    if body_bytes is not None
                    else await _read_body_bounded(request, body_limit)
                )
                try:
                    batch_req = BatchJsonRequest.model_validate_json(raw_body)
                except ValidationError as exc:
                    raise RequestValidationError(
                        exc.errors(include_input=False, include_url=False)
                    ) from exc

                body_bytes = None
                del raw_body
                request._body = b""

                if not batch_req.items or len(batch_req.items) > _MAX_BATCH_ITEMS:
                    raise HTTPException(status_code=400, detail="批量数量需在 1-16 之间")

                base_model = model if model is not None else batch_req.model
                base_sort = sort if sort is not None else batch_req.sort
                base_preprocess = preprocess if preprocess is not None else batch_req.preprocess
                base_min_score = min_score if min_score is not None else batch_req.min_score
                base_inc_md: Any = q_inc_md if q_inc_md is not None else batch_req.include_markdown
                base_pages = q_pages if q_pages is not None else _normalize_opt_str(batch_req.pages)
                base_page_map = (
                    q_page_map if q_page_map is not None else _normalize_opt_str(batch_req.page_map)
                )
                base_z_main: Any = q_z_main if q_z_main is not None else batch_req.z_main
                base_z_header: Any = q_z_header if q_z_header is not None else batch_req.z_header
                base_z_footer: Any = q_z_footer if q_z_footer is not None else batch_req.z_footer
                base_mirror: Any = q_mirror if q_mirror is not None else batch_req.mirror

                async def _run_json_item(idx: int) -> BatchItemResult:
                    nonlocal disconnected
                    item = batch_req.items[idx]
                    item_model = item.model if item.model is not None else base_model
                    item_sort = item.sort if "sort" in item.model_fields_set else base_sort
                    item_preprocess = (
                        item.preprocess if "preprocess" in item.model_fields_set else base_preprocess
                    )
                    item_min_score = (
                        item.min_score if "min_score" in item.model_fields_set else base_min_score
                    )
                    item_inc_md = (
                        item.include_markdown
                        if item.include_markdown is not None
                        else base_inc_md
                    )
                    item_pages = (
                        _normalize_opt_str(item.pages)
                        if _normalize_opt_str(item.pages) is not None
                        else base_pages
                    )
                    item_page_map = (
                        _normalize_opt_str(item.page_map)
                        if _normalize_opt_str(item.page_map) is not None
                        else base_page_map
                    )
                    item_z_main = item.z_main if item.z_main is not None else base_z_main
                    item_z_header = item.z_header if item.z_header is not None else base_z_header
                    item_z_footer = item.z_footer if item.z_footer is not None else base_z_footer
                    item_mirror = item.mirror if item.mirror is not None else base_mirror

                    async with batch_sem:
                        if disconnected or await request.is_disconnected():
                            disconnected = True
                            raise ClientDisconnect()
                        try:
                            img_bytes = _decode_base64_image(item.resolved_image, max_bytes)
                            item_roi = _parse_roi(item.roi) if item.roi is not None else None
                            zones_cfg = _build_zones_config(
                                pages=item_pages,
                                page_map=item_page_map,
                                z_main=item_z_main,
                                z_header=item_z_header,
                                z_footer=item_z_footer,
                                mirror=_parse_bool(item_mirror, False),
                            )
                            rec_kwargs = _build_recognize_kwargs(
                                mgr,
                                model=item_model,
                                roi=item_roi,
                                sort=item_sort,
                                preprocess=item_preprocess,
                                min_score=item_min_score,
                                format_markdown=_parse_bool(item_inc_md, False),
                                zones_cfg=zones_cfg,
                            )
                            res = await mgr.recognize_bytes(img_bytes, **rec_kwargs)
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
                        except (InvalidImageError, QueueFullError) as exc:
                            return BatchItemResult(
                                index=idx,
                                filename=item.filename,
                                ok=False,
                                error=str(exc) or "无效图像",
                            )
                        except Exception as exc:  # noqa: BLE001
                            print(f"批量识别异常: {type(exc).__name__}: {exc}", file=sys.stderr)
                            return BatchItemResult(
                                index=idx,
                                filename=item.filename,
                                ok=False,
                                error="内部错误",
                            )

                results = list(
                    await asyncio.gather(*(_run_json_item(i) for i in range(len(batch_req.items))))
                )

            else:
                raise HTTPException(status_code=400, detail="不支持的请求格式")

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return BatchOcrResponse(items=results, elapsed_ms=elapsed_ms)

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    async def openai_vision_completions(
        request: Request,
    ) -> Response | ChatCompletionResponse:
        needs_hmac, hmac_secret = _verify_auth_pre_body(request)
        await enforce_ocr_quota(request)

        max_bytes = int(cfg.max_upload_mb * 1024 * 1024)
        body_limit = _max_body_bytes_for_request(request, cfg)
        client_ip = _get_client_ip(request)
        texts: list[str] = []

        with ip_concurrency_limiter.guard(client_ip) as allowed_slot:
            if not allowed_slot:
                raise HTTPException(status_code=429, detail="并发请求过多")

            body_bytes = await _verify_auth_body(request, needs_hmac, hmac_secret)
            raw_body = (
                body_bytes
                if body_bytes is not None
                else await _read_body_bounded(request, body_limit)
            )
            try:
                chat_req = ChatCompletionRequest.model_validate_json(raw_body)
            except ValidationError as exc:
                raise RequestValidationError(
                    exc.errors(include_input=False, include_url=False)
                ) from exc

            raw_images = _extract_vision_images(chat_req.messages)
            if not raw_images:
                raise HTTPException(status_code=400, detail="消息中未包含图像数据")
            if len(raw_images) > _MAX_VISION_IMAGES:
                raise HTTPException(
                    status_code=400,
                    detail=f"单次最多支持 {_MAX_VISION_IMAGES} 张图像",
                )

            tier = _resolve_vision_tier(chat_req.model, cfg.default_model)
            model_label = (chat_req.model or tier).strip() or tier
            stream_mode = chat_req.stream
            decoded_images = [_decode_base64_image(raw_img, max_bytes) for raw_img in raw_images]
            img_count = len(decoded_images)

            body_bytes = None
            del raw_body, raw_images, chat_req
            request._body = b""

            for img_bytes in decoded_images:
                if await request.is_disconnected():
                    raise ClientDisconnect()
                ocr_res = await mgr.recognize_bytes(img_bytes, model=tier)
                if ocr_res.text:
                    texts.append(ocr_res.text)

        merged_text = "\n\n".join(texts)
        completion_id = f"chatcmpl-{secrets.token_hex(12)}"
        created_ts = int(time.time())

        if stream_mode:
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

            return StreamingResponse(
                _sse_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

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
                prompt_tokens=img_count * 64,
                completion_tokens=tok_est,
                total_tokens=img_count * 64 + tok_est,
            ),
        )

    return app


_DEFAULT_APP: FastAPI | None = None


def __getattr__(name: str) -> Any:
    global _DEFAULT_APP
    if name == "app":
        if _DEFAULT_APP is None:
            _DEFAULT_APP = create_app()
        return _DEFAULT_APP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
