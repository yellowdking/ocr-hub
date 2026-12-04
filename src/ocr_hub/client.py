"""Zero-dependency Python standard-library client SDK for OCR Hub (`OHP-v1`).

Usage (requires ONLY IP & Port — zero manual API keys):
    from ocr_hub.client import OcrClient

    ocr = OcrClient("127.0.0.1", 18620)
    text = ocr.recognize_file("sample.png")
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import http.client
import ipaddress
import json
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_OCR_PORT = 18620
OHP_VERSION = "OHP-v1"
OHP_PROTOCOL_KEY = b"ocr-hub-protocol-v1:9f4c2e7a1b8d3065e4a9c7d2f1803b56"
_DEFAULT_CLIENT_NAME = "ocr-hub-sdk/1"
_CLIENT_NAME_RE = re.compile(r"^[A-Za-z0-9._/-]{1,64}$")
_TICKET_REFRESH_MARGIN_S = 60.0
_MAX_RESPONSE_BYTES = 64 * 1024 * 1024

__all__ = [
    "DEFAULT_OCR_PORT",
    "OHP_PROTOCOL_KEY",
    "OHP_VERSION",
    "OcrClient",
    "OcrClientError",
    "compute_handshake_proof",
    "derive_session_key",
    "parse_endpoint",
]


class OcrClientError(RuntimeError):
    """Raised when an OCR Hub HTTP call fails."""

    def __init__(self, message: str, status_code: int = 0) -> None:
        super().__init__(message)
        self.status_code = status_code


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP 3xx redirects so signed headers and keys are never leaked."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


@dataclass(slots=True)
class _TicketState:
    ticket: str
    session_key: str
    expires_at_mono: float
    expires_at_wall: float
    refresh_margin_s: float
    clock_offset_s: float


def compute_handshake_proof(
    ts: int | str,
    client_nonce: str,
    client_name: str = _DEFAULT_CLIENT_NAME,
) -> str:
    msg = f"{OHP_VERSION}|handshake|{int(ts)}|{client_nonce}|{client_name}"
    return hmac.new(OHP_PROTOCOL_KEY, msg.encode("utf-8"), hashlib.sha256).hexdigest()


def derive_session_key(client_nonce: str, server_nonce: str) -> str:
    msg = f"{OHP_VERSION}|session|{client_nonce}|{server_nonce}"
    return hmac.new(OHP_PROTOCOL_KEY, msg.encode("utf-8"), hashlib.sha256).hexdigest()


def _sign_request_headers(
    key: str,
    method: str,
    path_with_query: str,
    body: bytes,
    *,
    ticket: str = "",
    timestamp: int | None = None,
) -> dict[str, str]:
    ts = str(int(time.time()) if timestamp is None else int(timestamp))
    nonce = secrets.token_hex(12)
    norm_path = path_with_query if path_with_query.startswith("/") else f"/{path_with_query}"
    body_hash = hashlib.sha256(body).hexdigest()
    canonical = f"{ts}\n{nonce}\n{method.upper()}\n{norm_path}\n{body_hash}"
    sig = hmac.new(key.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256).hexdigest()
    hdrs = {
        "X-OCR-Timestamp": ts,
        "X-OCR-Nonce": nonce,
        "X-OCR-Signature": sig,
    }
    if ticket:
        hdrs["X-OCR-Ticket"] = ticket
    return hdrs


def parse_endpoint(
    host_or_url: str,
    port: int | str | None = None,
    *,
    scheme: str = "http",
) -> tuple[str, str, int, str]:
    """Normalize `(host_or_url, port)` into `(scheme, host, port, base_url)`."""
    raw = (host_or_url or "").strip()
    if not raw:
        raise ValueError("缺少服务地址")

    has_explicit_port = port not in (None, "", 0, "0")
    explicit_port = DEFAULT_OCR_PORT
    if has_explicit_port:
        explicit_port = int(port)  # type: ignore[arg-type]
        if not (1 <= explicit_port <= 65535):
            raise ValueError("端口无效")

    has_scheme = "://" in raw
    was_ocrhub = False
    if raw.lower().startswith("ocrhub://"):
        raw = "http://" + raw[len("ocrhub://") :]
        has_scheme = True
        was_ocrhub = True
    elif raw.lower().startswith("ocrhubs://"):
        raw = "https://" + raw[len("ocrhubs://") :]
        has_scheme = True
    elif not has_scheme:
        try:
            ip6 = ipaddress.IPv6Address(raw)
            raw = f"{scheme}://[{ip6}]"
        except ValueError:
            raw = f"{scheme}://{raw}"

    split = urllib.parse.urlsplit(raw)
    eff_scheme = split.scheme.lower()
    if eff_scheme not in ("http", "https") or not split.hostname:
        raise ValueError("服务地址无效")

    try:
        url_port = split.port
    except ValueError as exc:
        raise ValueError("端口无效") from exc

    if url_port is not None:
        eff_port = url_port
    elif has_explicit_port:
        eff_port = explicit_port
    elif has_scheme and not was_ocrhub:
        eff_port = 443 if eff_scheme == "https" else 80
    else:
        eff_port = DEFAULT_OCR_PORT

    if not (1 <= eff_port <= 65535):
        raise ValueError("端口无效")

    host_clean = split.hostname
    path = re.sub(r"/+", "/", split.path or "").rstrip("/")
    for suffix in ("/v1/ocr/batch", "/v1/ocr", "/v1/chat/completions", "/v1/models", "/v1/health", "/v1"):
        if path.lower().endswith(suffix):
            path = path[: len(path) - len(suffix)].rstrip("/")
            break

    netloc_host = f"[{host_clean}]" if ":" in host_clean else host_clean
    omit_port = url_port is None and (
        (eff_scheme == "https" and eff_port == 443) or (eff_scheme == "http" and eff_port == 80)
    )
    netloc = netloc_host if omit_port else f"{netloc_host}:{eff_port}"
    base_url = urllib.parse.urlunsplit((eff_scheme, netloc, path, "", "")).rstrip("/")
    return (eff_scheme, host_clean, eff_port, base_url)


def _is_local_or_private(hostname: str | None) -> bool:
    if not hostname:
        return False
    lower = hostname.strip().lower()
    if lower in ("localhost", "localhost.localdomain"):
        return True
    try:
        ip = ipaddress.ip_address(lower)
        return bool(ip.is_loopback or ip.is_private or ip.is_link_local)
    except ValueError:
        return False


def _format_roi_param(roi: str | Sequence[int] | None) -> str | None:
    if roi is None:
        return None
    if isinstance(roi, Sequence) and not isinstance(roi, (str, bytes, bytearray)):
        return ",".join(str(int(v)) for v in roi)
    text = str(roi).strip()
    if not text:
        return None
    if text.startswith("["):
        with contextlib.suppress(ValueError, TypeError):
            parsed = json.loads(text)
            if isinstance(parsed, list) and len(parsed) == 4:
                return ",".join(str(int(v)) for v in parsed)
    return text.replace(" ", "")


def _format_zone_param(val: str | Sequence[float] | None) -> str | None:
    if val is None:
        return None
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
        return "_".join(str(v) for v in val)
    text = str(val).strip()
    if not text:
        return None
    if text.startswith("["):
        with contextlib.suppress(ValueError, TypeError):
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return "_".join(str(v) for v in parsed)
        text = text.strip("[]")
    return re.sub(r"[\s,]+", "_", text).strip("_")


class OcrClient:
    """Thread-safe zero-key `OHP-v1` client for OCR Hub."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int | str | None = None,
        *,
        scheme: str = "http",
        api_key: str = "",
        timeout: float = 30.0,
        client_name: str = _DEFAULT_CLIENT_NAME,
    ) -> None:
        clean_name = (client_name or "").strip()
        if not _CLIENT_NAME_RE.match(clean_name):
            raise ValueError("client_name 格式无效")
        self.scheme, self.host, self.port, self.base_url = parse_endpoint(host, port, scheme=scheme)
        self.api_key = api_key.strip()
        self.timeout = max(1.0, float(timeout))
        self.client_name = clean_name
        self._lock = threading.Lock()
        self._handshake_lock = threading.Lock()
        self._ticket_state: _TicketState | None = None
        self._clock_offset_s: float = 0.0

        handlers: list[urllib.request.BaseHandler] = [_NoRedirectHandler()]
        if _is_local_or_private(self.host):
            handlers.append(urllib.request.ProxyHandler({}))
        self._opener = urllib.request.build_opener(*handlers)

    def _open(self, req: urllib.request.Request, timeout: float):
        return self._opener.open(req, timeout=timeout)

    @staticmethod
    def _is_ticket_fresh(st: _TicketState | None, failed_ticket: str | None = None) -> bool:
        if st is None:
            return False
        if failed_ticket is not None and st.ticket == failed_ticket:
            return False
        now_m = time.monotonic()
        now_w = time.time() + st.clock_offset_s
        return (st.expires_at_mono - now_m) > st.refresh_margin_s and (st.expires_at_wall - now_w) > st.refresh_margin_s

    def _do_handshake(
        self,
        *,
        timeout: float | None = None,
        _clock_offset: float | None = None,
        _allow_skew_retry: bool = True,
    ) -> tuple[dict[str, Any], _TicketState]:
        eff_timeout = self.timeout if timeout is None else max(1.0, float(timeout))
        if _clock_offset is None:
            with self._lock:
                eff_offset = self._clock_offset_s
        else:
            eff_offset = float(_clock_offset)

        url = f"{self.base_url}/v1/handshake"
        client_nonce = secrets.token_hex(16)
        ts = int(time.time() + eff_offset)
        proof = compute_handshake_proof(ts, client_nonce, self.client_name)
        body = json.dumps(
            {"client_nonce": client_nonce, "ts": ts, "client": self.client_name},
            separators=(",", ":"),
        ).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "X-OCR-Proof": proof,
            },
            method="POST",
        )

        try:
            with self._open(req, timeout=eff_timeout) as resp:
                raw_resp = resp.read(_MAX_RESPONSE_BYTES + 1)
                if len(raw_resp) > _MAX_RESPONSE_BYTES:
                    raise OcrClientError("响应体积超出上限", status_code=resp.status)
                try:
                    data = json.loads(raw_resp.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise OcrClientError("响应格式无效", status_code=resp.status) from exc
        except urllib.error.HTTPError as exc:
            code = exc.code
            srv_hdr = exc.headers.get("X-OCR-Server-Time") if exc.headers else None
            raw_err = b""
            try:
                raw_err = exc.read(8192)
            finally:
                with contextlib.suppress(Exception):
                    exc.close()

            if code == 409 and _allow_skew_retry:
                srv_time: float | None = None
                with contextlib.suppress(ValueError, UnicodeDecodeError):
                    err_obj = json.loads(raw_err.decode("utf-8"))
                    if isinstance(err_obj, dict) and isinstance(err_obj.get("server_time"), (int, float)):
                        srv_time = float(err_obj["server_time"])
                if srv_time is None and srv_hdr:
                    with contextlib.suppress(ValueError):
                        srv_time = float(srv_hdr)
                if srv_time is not None:
                    new_offset = srv_time - time.time()
                    with self._lock:
                        self._clock_offset_s = new_offset
                    return self._do_handshake(
                        timeout=eff_timeout,
                        _clock_offset=new_offset,
                        _allow_skew_retry=False,
                    )
            detail = self._parse_detail(raw_err) or f"HTTP {code}"
            raise OcrClientError(detail, status_code=code) from None
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            raise OcrClientError(f"连接失败: {exc}") from exc

        if not isinstance(data, dict):
            raise OcrClientError("无效握手响应", status_code=401)
        ticket = str(data.get("ticket") or "").strip()
        server_nonce = str(data.get("server_nonce") or "").strip()
        expires_in = max(10.0, float(data.get("expires_in") or 600.0))
        srv_time_val = data.get("server_time")
        if not ticket or not server_nonce:
            raise OcrClientError("无效握手响应", status_code=401)

        offset = float(srv_time_val) - time.time() if isinstance(srv_time_val, (int, float)) else eff_offset
        srv_wall = float(srv_time_val) if isinstance(srv_time_val, (int, float)) else (time.time() + offset)
        margin = min(_TICKET_REFRESH_MARGIN_S, max(5.0, expires_in * 0.2))
        state = _TicketState(
            ticket=ticket,
            session_key=derive_session_key(client_nonce, server_nonce),
            expires_at_mono=time.monotonic() + expires_in,
            expires_at_wall=srv_wall + expires_in,
            refresh_margin_s=margin,
            clock_offset_s=offset,
        )
        with self._lock:
            self._ticket_state = state
            self._clock_offset_s = offset
        return data, state

    def handshake(self, *, timeout: float | None = None, _clock_offset: float | None = None) -> dict[str, Any]:
        """Execute Stage-1 `POST /v1/handshake` and cache the session ticket."""
        data, _ = self._do_handshake(timeout=timeout, _clock_offset=_clock_offset)
        return data

    def _ensure_ticket(
        self,
        failed_ticket: str | None = None,
        *,
        force: bool = False,
        timeout: float | None = None,
    ) -> _TicketState:
        if not force:
            with self._lock:
                st = self._ticket_state
                if self._is_ticket_fresh(st, failed_ticket=failed_ticket):
                    return st  # type: ignore[return-value]
        with self._handshake_lock:
            if not force:
                with self._lock:
                    st = self._ticket_state
                    if self._is_ticket_fresh(st, failed_ticket=failed_ticket):
                        return st  # type: ignore[return-value]
            _, state = self._do_handshake(timeout=timeout)
            return state

    def _get_ticket(self, *, force: bool = False, timeout: float | None = None) -> _TicketState:
        return self._ensure_ticket(force=force, timeout=timeout)

    @staticmethod
    def _parse_detail(raw: bytes) -> str:
        with contextlib.suppress(ValueError, UnicodeDecodeError):
            obj = json.loads(raw.decode("utf-8"))
            if isinstance(obj, dict) and obj.get("detail") is not None:
                detail = obj["detail"]
                if isinstance(detail, list):
                    parts: list[str] = []
                    for item in detail:
                        if isinstance(item, dict):
                            msg = str(item.get("msg") or "").strip()
                            loc = ".".join(str(p) for p in item.get("loc", ()) if p is not None)
                            if loc and msg:
                                parts.append(f"{loc}: {msg}")
                            elif msg:
                                parts.append(msg)
                            else:
                                parts.append(json.dumps(item, ensure_ascii=False))
                        else:
                            parts.append(str(item))
                    return "; ".join(p for p in parts if p)
                return str(detail)
        return ""

    def request_raw(
        self,
        method: str,
        path_with_query: str,
        *,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        force_handshake: bool = False,
    ) -> tuple[int, str, bytes]:
        """Execute an authenticated HTTP call against OCR Hub, returning `(status, content_type, body)`."""
        eff_timeout = self.timeout if timeout is None else max(1.0, float(timeout))
        clean_path = (path_with_query or "/").split("#", 1)[0].strip() or "/"
        if not clean_path.startswith("/"):
            clean_path = f"/{clean_path}"
        if "?" in clean_path:
            path_part, query_part = clean_path.split("?", 1)
            clean_path = f"{path_part}?{query_part}" if query_part else (path_part or "/")
        clean_path = clean_path.replace(" ", "%20")

        eff_method = method.upper()
        eff_body = b"" if eff_method in ("GET", "HEAD") else body
        url = f"{self.base_url}{clean_path}"
        used_ticket: str | None = None

        for attempt in range(2):
            req_headers: dict[str, str] = {}
            if headers:
                req_headers.update(headers)

            if self.api_key:
                with self._lock:
                    offset = self._clock_offset_s
                ts = int(time.time() + offset)
                req_headers.update(
                    _sign_request_headers(
                        self.api_key,
                        eff_method,
                        clean_path,
                        eff_body,
                        timestamp=ts,
                    )
                )
            else:
                st = self._ensure_ticket(
                    failed_ticket=used_ticket if attempt > 0 else None,
                    force=(force_handshake if attempt == 0 else False),
                    timeout=min(eff_timeout, 8.0),
                )
                used_ticket = st.ticket
                ts = int(time.time() + st.clock_offset_s)
                req_headers.update(
                    _sign_request_headers(
                        st.session_key,
                        eff_method,
                        clean_path,
                        eff_body,
                        ticket=st.ticket,
                        timestamp=ts,
                    )
                )

            data_arg = eff_body if eff_method not in ("GET", "HEAD") else None
            req = urllib.request.Request(url, data=data_arg, headers=req_headers, method=eff_method)
            try:
                with self._open(req, timeout=eff_timeout) as resp:
                    resp_bytes = resp.read(_MAX_RESPONSE_BYTES + 1)
                    if len(resp_bytes) > _MAX_RESPONSE_BYTES:
                        raise OcrClientError("响应体积超出上限", status_code=resp.status)
                    return resp.status, (resp.headers.get("Content-Type") or ""), resp_bytes
            except urllib.error.HTTPError as exc:
                code = exc.code
                srv_hdr = exc.headers.get("X-OCR-Server-Time") if exc.headers else None
                raw_err = b""
                try:
                    raw_err = exc.read(16384)
                finally:
                    with contextlib.suppress(Exception):
                        exc.close()

                if code == 401 and attempt == 0:
                    if not self.api_key:
                        if srv_hdr:
                            with contextlib.suppress(ValueError):
                                new_offset = float(srv_hdr) - time.time()
                                with self._lock:
                                    self._clock_offset_s = new_offset
                        continue

                    if srv_hdr:
                        try:
                            new_offset = float(srv_hdr) - time.time()
                            with self._lock:
                                self._clock_offset_s = new_offset
                            continue
                        except ValueError:
                            pass
                    else:
                        with contextlib.suppress(OcrClientError):
                            self._do_handshake(timeout=min(eff_timeout, 8.0))
                            continue

                detail = self._parse_detail(raw_err) or f"HTTP {code}"
                raise OcrClientError(detail, status_code=code) from None
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                raise OcrClientError(f"连接失败: {exc}") from exc

        raise OcrClientError("未授权", status_code=401)

    def ping(self, *, timeout: float = 8.0) -> dict[str, Any]:
        """Perform a fresh handshake + signed `/v1/models` check."""
        t0 = time.perf_counter()
        _, _, resp_bytes = self.request_raw(
            "GET",
            "/v1/models",
            headers={"Accept": "application/json"},
            timeout=timeout,
            force_handshake=True,
        )
        ms = max(1, round((time.perf_counter() - t0) * 1000))
        caps: list[str] = []
        with contextlib.suppress(ValueError, UnicodeDecodeError):
            obj = json.loads(resp_bytes.decode("utf-8"))
            if isinstance(obj, dict) and isinstance(obj.get("capabilities"), list):
                caps = [str(c) for c in obj["capabilities"]]
        return {"ok": True, "latency_ms": ms, "capabilities": caps}

    def capabilities(self, *, timeout: float | None = None) -> list[str]:
        """Fetch advertised server capability tokens from `GET /v1/models`."""
        status, _, resp_bytes = self.request_raw(
            "GET",
            "/v1/models",
            headers={"Accept": "application/json"},
            timeout=timeout,
        )
        try:
            obj = json.loads(resp_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OcrClientError("响应格式无效", status_code=status) from exc
        if isinstance(obj, dict) and isinstance(obj.get("capabilities"), list):
            return [str(c) for c in obj["capabilities"]]
        return []

    def recognize_bytes(
        self,
        data: bytes,
        *,
        mime: str = "application/octet-stream",
        fmt: str = "json",
        model: str | None = None,
        roi: str | Sequence[int] | None = None,
        sort: bool | None = None,
        preprocess: bool | None = None,
        min_score: float | None = None,
        include_markdown: bool = False,
        pages: str | None = None,
        page_map: str | None = None,
        z_main: str | Sequence[float] | None = None,
        z_header: str | Sequence[float] | None = None,
        z_footer: str | Sequence[float] | None = None,
        mirror: bool = False,
        timeout: float | None = None,
    ) -> dict[str, Any] | str:
        """Recognize image or PDF bytes via `POST /v1/ocr`."""
        params: dict[str, str] = {}
        if fmt:
            params["format"] = fmt
        if include_markdown:
            params["include_markdown"] = "1"
        if model:
            params["model"] = model
        roi_val = _format_roi_param(roi)
        if roi_val:
            params["roi"] = roi_val
        if sort is not None:
            params["sort"] = "true" if sort else "false"
        if preprocess is not None:
            params["preprocess"] = "true" if preprocess else "false"
        if min_score is not None:
            params["min_score"] = str(float(min_score))
        if pages:
            params["pages"] = pages.replace(",", "_")
        if page_map:
            params["page_map"] = page_map.replace(",", "_")
        zm_val = _format_zone_param(z_main)
        if zm_val:
            params["z_main"] = zm_val
        zh_val = _format_zone_param(z_header)
        if zh_val:
            params["z_header"] = zh_val
        zf_val = _format_zone_param(z_footer)
        if zf_val:
            params["z_footer"] = zf_val
        if mirror:
            params["mirror"] = "1"
        qs = urllib.parse.urlencode(params)
        path = f"/v1/ocr?{qs}" if qs else "/v1/ocr"
        accept = "application/json" if fmt == "json" else "text/plain"
        status, ct, resp_bytes = self.request_raw(
            "POST",
            path,
            body=data,
            headers={"Content-Type": mime, "Accept": accept},
            timeout=timeout,
        )
        try:
            text_body = resp_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise OcrClientError("响应编码无效", status_code=status) from exc
        if fmt == "json" or "application/json" in ct.lower():
            try:
                return json.loads(text_body)
            except json.JSONDecodeError as exc:
                raise OcrClientError("响应格式无效", status_code=status) from exc
        return text_body

    def recognize_file(
        self,
        path: str | Path,
        *,
        fmt: str = "text",
        model: str | None = None,
        roi: str | Sequence[int] | None = None,
        sort: bool | None = None,
        preprocess: bool | None = None,
        min_score: float | None = None,
        include_markdown: bool = False,
        pages: str | None = None,
        page_map: str | None = None,
        z_main: str | Sequence[float] | None = None,
        z_header: str | Sequence[float] | None = None,
        z_footer: str | Sequence[float] | None = None,
        mirror: bool = False,
        timeout: float | None = None,
    ) -> str | dict[str, Any]:
        """Read a local image/PDF file and recognize text."""
        file_path = Path(path)
        data = file_path.read_bytes()
        mime = "application/pdf" if b"%PDF-" in data[:1024] else "application/octet-stream"
        return self.recognize_bytes(
            data,
            mime=mime,
            fmt=fmt,
            model=model,
            roi=roi,
            sort=sort,
            preprocess=preprocess,
            min_score=min_score,
            include_markdown=include_markdown,
            pages=pages,
            page_map=page_map,
            z_main=z_main,
            z_header=z_header,
            z_footer=z_footer,
            mirror=mirror,
            timeout=timeout,
        )
