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
import ipaddress
import json
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_OCR_PORT = 18620
OHP_VERSION = "OHP-v1"
OHP_PROTOCOL_KEY = b"ocr-hub-protocol-v1:9f4c2e7a1b8d3065e4a9c7d2f1803b56"
_DEFAULT_CLIENT_NAME = "ocr-hub-sdk/1"
_TICKET_REFRESH_MARGIN_S = 60.0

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


@dataclass(slots=True)
class _TicketState:
    ticket: str
    session_key: str
    expires_at_mono: float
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
    port: int | str | None = DEFAULT_OCR_PORT,
    *,
    scheme: str = "http",
) -> tuple[str, str, int, str]:
    """Normalize `(host_or_url, port)` into `(scheme, host, port, base_url)`."""
    raw = (host_or_url or "").strip()
    if not raw:
        raise ValueError("缺少服务地址")

    default_port = int(port) if port not in (None, "", 0, "0") else DEFAULT_OCR_PORT
    if not (1 <= default_port <= 65535):
        raise ValueError("端口无效")

    has_scheme = "://" in raw
    if raw.lower().startswith("ocrhub://"):
        raw = "http://" + raw[len("ocrhub://") :]
        has_scheme = True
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

    eff_port = split.port if split.port is not None else (
        443 if (has_scheme and eff_scheme == "https" and port in (None, "", 0, "0")) else default_port
    )
    if not (1 <= eff_port <= 65535):
        raise ValueError("端口无效")

    host_clean = split.hostname
    path = re.sub(r"/+", "/", split.path or "").rstrip("/")
    for suffix in ("/v1/ocr/batch", "/v1/ocr", "/v1/chat/completions", "/v1/models", "/v1/health", "/v1"):
        if path.lower().endswith(suffix):
            path = path[: len(path) - len(suffix)].rstrip("/")
            break

    netloc_host = f"[{host_clean}]" if ":" in host_clean else host_clean
    netloc = (
        netloc_host
        if (eff_scheme == "https" and eff_port == 443 and split.port is None)
        else f"{netloc_host}:{eff_port}"
    )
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
    return False


class OcrClient:
    """Thread-safe zero-key `OHP-v1` client for OCR Hub."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int | str = DEFAULT_OCR_PORT,
        *,
        scheme: str = "http",
        api_key: str = "",
        timeout: float = 30.0,
        client_name: str = _DEFAULT_CLIENT_NAME,
    ) -> None:
        self.scheme, self.host, self.port, self.base_url = parse_endpoint(host, port, scheme=scheme)
        self.api_key = api_key.strip()
        self.timeout = max(1.0, float(timeout))
        self.client_name = client_name
        self._lock = threading.Lock()
        self._ticket_state: _TicketState | None = None

    def _open(self, req: urllib.request.Request, timeout: float):
        if _is_local_or_private(self.host):
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            return opener.open(req, timeout=timeout)
        return urllib.request.urlopen(req, timeout=timeout)

    def handshake(self, *, timeout: float | None = None, _clock_offset: float = 0.0) -> dict[str, Any]:
        """Execute Stage-1 `POST /v1/handshake` and cache the 10-minute session ticket."""
        eff_timeout = self.timeout if timeout is None else max(1.0, float(timeout))
        url = f"{self.base_url}/v1/handshake"
        client_nonce = secrets.token_hex(16)
        ts = int(time.time() + _clock_offset)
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
                data = json.loads(resp.read(16384).decode("utf-8"))
        except urllib.error.HTTPError as exc:
            code = exc.code
            raw_err = b""
            try:
                raw_err = exc.read(8192)
            finally:
                with contextlib.suppress(Exception):
                    exc.close()

            if code == 409 and _clock_offset == 0.0:
                with contextlib.suppress(ValueError, UnicodeDecodeError):
                    err_obj = json.loads(raw_err.decode("utf-8"))
                    srv_time = err_obj.get("server_time")
                    if isinstance(srv_time, (int, float)):
                        return self.handshake(
                            timeout=eff_timeout,
                            _clock_offset=float(srv_time) - time.time(),
                        )
            detail = self._parse_detail(raw_err) or f"HTTP {code}"
            raise OcrClientError(detail, status_code=code) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OcrClientError(f"连接失败: {exc}") from exc

        ticket = str(data.get("ticket") or "").strip()
        server_nonce = str(data.get("server_nonce") or "").strip()
        expires_in = float(data.get("expires_in") or 600.0)
        srv_time = data.get("server_time")
        if not ticket or not server_nonce:
            raise OcrClientError("无效握手响应", status_code=401)

        offset = float(srv_time) - time.time() if isinstance(srv_time, (int, float)) else _clock_offset
        state = _TicketState(
            ticket=ticket,
            session_key=derive_session_key(client_nonce, server_nonce),
            expires_at_mono=time.monotonic() + max(30.0, expires_in),
            clock_offset_s=offset,
        )
        with self._lock:
            self._ticket_state = state
        return data

    def _get_ticket(self, *, force: bool = False, timeout: float | None = None) -> _TicketState:
        if not force:
            now_m = time.monotonic()
            with self._lock:
                st = self._ticket_state
                if st is not None and (st.expires_at_mono - now_m) > _TICKET_REFRESH_MARGIN_S:
                    return st
        self.handshake(timeout=timeout)
        with self._lock:
            assert self._ticket_state is not None
            return self._ticket_state

    @staticmethod
    def _parse_detail(raw: bytes) -> str:
        with contextlib.suppress(ValueError, UnicodeDecodeError):
            obj = json.loads(raw.decode("utf-8"))
            if isinstance(obj, dict) and obj.get("detail"):
                return str(obj["detail"])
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
        norm_path = path_with_query if path_with_query.startswith("/") else f"/{path_with_query}"
        url = f"{self.base_url}{norm_path}"

        for attempt in range(2):
            req_headers: dict[str, str] = {}
            if headers:
                req_headers.update(headers)

            if self.api_key:
                req_headers.update(_sign_request_headers(self.api_key, method, norm_path, body))
            else:
                st = self._get_ticket(
                    force=(force_handshake if attempt == 0 else True),
                    timeout=min(eff_timeout, 8.0),
                )
                ts = int(time.time() + st.clock_offset_s)
                req_headers.update(
                    _sign_request_headers(
                        st.session_key,
                        method,
                        norm_path,
                        body,
                        ticket=st.ticket,
                        timestamp=ts,
                    )
                )

            data_arg = body if method.upper() not in ("GET", "HEAD") else None
            req = urllib.request.Request(url, data=data_arg, headers=req_headers, method=method.upper())
            try:
                with self._open(req, timeout=eff_timeout) as resp:
                    return resp.status, (resp.headers.get("Content-Type") or ""), resp.read()
            except urllib.error.HTTPError as exc:
                code = exc.code
                raw_err = b""
                try:
                    raw_err = exc.read(16384)
                finally:
                    with contextlib.suppress(Exception):
                        exc.close()
                if code == 401 and not self.api_key and attempt == 0:
                    with self._lock:
                        self._ticket_state = None
                    continue
                detail = self._parse_detail(raw_err) or f"HTTP {code}"
                raise OcrClientError(detail, status_code=code) from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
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
        _, _, resp_bytes = self.request_raw(
            "GET",
            "/v1/models",
            headers={"Accept": "application/json"},
            timeout=timeout,
        )
        obj = json.loads(resp_bytes.decode("utf-8"))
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
        roi: str | None = None,
        include_markdown: bool = False,
        pages: str | None = None,
        page_map: str | None = None,
        z_main: str | None = None,
        z_header: str | None = None,
        z_footer: str | None = None,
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
        if roi:
            params["roi"] = roi
        if pages:
            params["pages"] = pages.replace(",", "_")
        if page_map:
            params["page_map"] = page_map.replace(",", "_")
        if z_main:
            params["z_main"] = z_main.replace(",", "_")
        if z_header:
            params["z_header"] = z_header.replace(",", "_")
        if z_footer:
            params["z_footer"] = z_footer.replace(",", "_")
        if mirror:
            params["mirror"] = "1"
        qs = urllib.parse.urlencode(params)
        path = f"/v1/ocr?{qs}" if qs else "/v1/ocr"
        accept = "application/json" if fmt == "json" else "text/plain"
        _, ct, resp_bytes = self.request_raw(
            "POST",
            path,
            body=data,
            headers={"Content-Type": mime, "Accept": accept},
            timeout=timeout,
        )
        text_body = resp_bytes.decode("utf-8", errors="replace")
        if fmt == "json" or "application/json" in ct.lower():
            return json.loads(text_body)
        return text_body

    def recognize_file(
        self,
        path: str | Path,
        *,
        fmt: str = "text",
        model: str | None = None,
        timeout: float | None = None,
    ) -> str | dict[str, Any]:
        """Read a local image/PDF file and recognize text."""
        file_path = Path(path)
        data = file_path.read_bytes()
        mime = "application/pdf" if data.startswith(b"%PDF-") else "application/octet-stream"
        return self.recognize_bytes(data, mime=mime, fmt=fmt, model=model, timeout=timeout)
