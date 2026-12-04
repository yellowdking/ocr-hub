"""Command-line interface for OCR Hub (`serve`, `preload`, `run`, `proxy`, `key`)."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import ipaddress
import json
import logging
import os
import re
import secrets
import socket
import sys
import threading
import urllib.parse
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ocr_hub.client import OcrClient, OcrClientError, parse_endpoint
from ocr_hub.config import ModelTier, Settings, get_settings
from ocr_hub.security import is_loopback_ip, resolve_auth_config

_MAX_PROXY_BODY_BYTES = 64 * 1024 * 1024
_MAX_CLI_FILE_BYTES = 256 * 1024 * 1024
_HEALTH_PROBE_LOG_RE = re.compile(
    r'"(?:GET|HEAD) /(?:health|healthz|v1/health)(?:\?[^"]*)? HTTP/[^"]+" 200\b'
)


class _HealthProbeFilter(logging.Filter):
    """Suppress routine 200 OK health probe noise on uvicorn.access."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not bool(_HEALTH_PROBE_LOG_RE.search(record.getMessage()))


class _ProxyBodyError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def _build_parser(settings: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ocr-hub", add_help=True)
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_p = subparsers.add_parser("serve", help="启动服务")
    serve_p.add_argument("--host", default=settings.host, help="监听地址")
    serve_p.add_argument("--port", type=int, default=settings.port, help="端口")
    serve_p.add_argument("--workers", type=int, default=1, help="进程数")
    serve_p.add_argument("--ssl-certfile", default="", help="证书路径")
    serve_p.add_argument("--ssl-keyfile", default="", help="私钥路径")

    subparsers.add_parser("key", help="查看鉴权状态")

    preload_p = subparsers.add_parser("preload", help="预载模型")
    preload_p.add_argument(
        "--model",
        choices=["fast", "accurate", "all"],
        default=settings.default_model,
        help="模型档位",
    )
    preload_p.add_argument("--all", action="store_true", help="预载全部模型")

    run_p = subparsers.add_parser("run", help="识别文件")
    run_p.add_argument("path", help="文件路径")
    run_p.add_argument("--host", default="", help="远程地址")
    run_p.add_argument("--port", type=int, default=None, help="远程端口")
    run_p.add_argument("--url", default="", help="服务地址")
    run_p.add_argument(
        "--model",
        choices=["fast", "accurate"],
        default=None,
        help="模型档位",
    )
    run_p.add_argument("--api-key", default="", help="可选私有密钥")
    run_p.add_argument("--sign", action="store_true", help="兼容保留参数")
    run_p.add_argument(
        "--format",
        choices=["text", "json", "markdown"],
        default="text",
        help="输出格式",
    )
    run_p.add_argument("--json", dest="as_json", action="store_true", help="输出 JSON")
    run_p.add_argument("--include-markdown", action="store_true", help="附带 Markdown")
    run_p.add_argument("--roi", default="", help="裁剪选区")
    run_p.add_argument("--pages", default="", help="页码范围")
    run_p.add_argument("--page-map", default="", help="原书真实页码映射")
    run_p.add_argument("--z-main", default="", help="正文选区")
    run_p.add_argument("--z-header", default="", help="页眉选区")
    run_p.add_argument("--z-footer", default="", help="页脚选区")
    run_p.add_argument("--mirror", action="store_true", help="偶数页镜像选区")
    run_p.add_argument("--timeout", type=float, default=None, help="请求超时")

    proxy_p = subparsers.add_parser("proxy", help="本地代理")
    proxy_p.add_argument("--remote", required=True, help="远端地址")
    proxy_p.add_argument("--listen", default="127.0.0.1:18621", help="监听地址")
    proxy_p.add_argument("--api-key", default="", help="可选私有密钥")
    proxy_p.add_argument("--timeout", type=float, default=120.0, help="请求超时")

    return parser


async def _run_local_ocr(
    data: bytes,
    *,
    settings: Settings,
    model: ModelTier | None,
    roi: list[int] | None = None,
    format_markdown: bool = False,
    zones_config: Any = None,
) -> tuple[dict[str, Any], str | None]:
    from ocr_hub.manager import OcrManager

    mgr = OcrManager(settings)
    await mgr.start()
    try:
        rec_kwargs: dict[str, Any] = {"model": model, "roi": roi}
        try:
            params = inspect.signature(mgr.recognize_bytes).parameters
            has_varkw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
            if "format_markdown" in params or has_varkw:
                rec_kwargs["format_markdown"] = format_markdown
            if zones_config is not None and ("zones_config" in params or has_varkw):
                rec_kwargs["zones_config"] = zones_config
        except (TypeError, ValueError):
            pass

        result = await mgr.recognize_bytes(data, **rec_kwargs)
        md_text: str | None = None
        if format_markdown:
            from ocr_hub.app import _format_markdown

            md_val = getattr(result, "markdown", None)
            md_text = str(md_val) if md_val is not None else _format_markdown(result)
        return result.model_dump(), md_text
    finally:
        await mgr.stop()


def _parse_listen_address(listen: str) -> tuple[str, int]:
    raw_listen = (listen or "").strip() or "127.0.0.1:18621"
    if raw_listen.startswith("["):
        if "]:" in raw_listen:
            host_part, port_part = raw_listen[1:].split("]:", 1)
            l_host = host_part.strip() or "::1"
            l_port = int(port_part)
        elif raw_listen.endswith("]"):
            l_host = raw_listen[1:-1].strip() or "::1"
            l_port = 18621
        else:
            raise ValueError("监听地址无效")
    else:
        try:
            ipaddress.ip_address(raw_listen)
            l_host, l_port = raw_listen, 18621
        except ValueError:
            if ":" in raw_listen:
                host_part, port_part = raw_listen.rsplit(":", 1)
                l_host = host_part.strip() or "127.0.0.1"
                l_port = int(port_part)
            else:
                l_host, l_port = raw_listen, 18621
    if not (0 <= l_port <= 65535):
        raise ValueError("监听端口无效")
    return l_host, l_port


def create_loopback_proxy_server(
    remote: str,
    listen: str = "127.0.0.1:18621",
    *,
    api_key: str = "",
    timeout: float = 120.0,
) -> ThreadingHTTPServer:
    """Create a local loopback HTTP server that forwards requests to remote OCR Hub via `OHP-v1`."""
    _, _, _, base_url = parse_endpoint(remote)
    client = OcrClient(base_url, port=None, api_key=api_key, timeout=timeout)
    l_host, l_port = _parse_listen_address(listen)
    conc_sem = threading.BoundedSemaphore(32)

    class _LoopbackProxyServer(ThreadingHTTPServer):
        daemon_threads = True
        block_on_close = False
        allow_reuse_address = True
        address_family = socket.AF_INET6 if ":" in l_host else socket.AF_INET

    class _BridgeHandler(BaseHTTPRequestHandler):
        timeout = 60

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Authorization, X-API-Key, Content-Type, Accept",
            )

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            body: bytes,
            *,
            head_only: bool = False,
        ) -> None:
            try:
                self.send_response(status)
                self._send_cors_headers()
                if content_type:
                    self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not head_only and body:
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                return

        def _send_json_error(self, status: int, detail: str, *, head_only: bool = False) -> None:
            err_bytes = json.dumps({"detail": detail}, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", err_bytes, head_only=head_only)

        def _read_request_body(self) -> bytes:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks: list[bytes] = []
                total = 0
                while True:
                    size_line = self.rfile.readline(4096)
                    if not size_line:
                        raise _ProxyBodyError(400, "分块请求不完整")
                    size_token = size_line.split(b";", 1)[0].strip()
                    try:
                        chunk_size = int(size_token, 16)
                    except ValueError as exc:
                        raise _ProxyBodyError(400, "无效分块长度") from exc
                    if chunk_size < 0:
                        raise _ProxyBodyError(400, "无效分块长度")
                    if chunk_size == 0:
                        for _ in range(64):
                            trailer = self.rfile.readline(4096)
                            if trailer in (b"\r\n", b"\n", b""):
                                break
                        break
                    if total + chunk_size > _MAX_PROXY_BODY_BYTES:
                        raise _ProxyBodyError(413, "请求体过大")
                    chunk = self.rfile.read(chunk_size)
                    if len(chunk) != chunk_size:
                        raise _ProxyBodyError(400, "分块请求不完整")
                    line_end = self.rfile.readline(4)
                    if line_end not in (b"\r\n", b"\n"):
                        raise _ProxyBodyError(400, "无效分块结束符")
                    chunks.append(chunk)
                    total += chunk_size
                return b"".join(chunks)

            raw_cl = self.headers.get("Content-Length")
            if raw_cl is None:
                return b""
            try:
                length = int(raw_cl.strip())
            except ValueError as exc:
                raise _ProxyBodyError(400, "无效 Content-Length") from exc
            if length < 0:
                raise _ProxyBodyError(400, "无效 Content-Length")
            if length > _MAX_PROXY_BODY_BYTES:
                raise _ProxyBodyError(413, "请求体过大")
            if length == 0:
                return b""
            body = self.rfile.read(length)
            if len(body) != length:
                raise _ProxyBodyError(400, "请求体不完整")
            return body

        def _forward(self, *, head_only: bool = False) -> None:
            split_req = urllib.parse.urlsplit(self.path or "/")
            norm_path = split_req.path or "/"
            if not norm_path.startswith("/"):
                norm_path = f"/{norm_path}"
            path_with_query = f"{norm_path}?{split_req.query}" if split_req.query else norm_path

            if norm_path in ("/health", "/healthz"):
                self._send_bytes(200, "application/json", b'{"status":"ok"}', head_only=head_only)
                return

            if not conc_sem.acquire(timeout=5.0):
                self._send_json_error(503, "代理并发繁忙", head_only=head_only)
                return
            try:
                try:
                    req_body = b"" if self.command in ("GET", "HEAD") else self._read_request_body()
                except _ProxyBodyError as exc:
                    self._send_json_error(exc.status_code, str(exc), head_only=head_only)
                    return

                fwd_headers: dict[str, str] = {}
                for hdr_name in ("Content-Type", "Accept"):
                    val = self.headers.get(hdr_name)
                    if val:
                        fwd_headers[hdr_name] = val

                try:
                    status, ct, resp_bytes = client.request_raw(
                        self.command,
                        path_with_query,
                        body=req_body,
                        headers=fwd_headers,
                    )
                    self._send_bytes(status, ct, resp_bytes, head_only=head_only)
                except OcrClientError as exc:
                    code = exc.status_code if exc.status_code >= 400 else 502
                    self._send_json_error(code, str(exc), head_only=head_only)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
                    return
                except Exception as exc:  # noqa: BLE001
                    self._send_json_error(502, f"代理错误: {exc}", head_only=head_only)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
                return
            finally:
                conc_sem.release()

        def do_OPTIONS(self) -> None:
            self._send_bytes(204, "", b"", head_only=True)

        def do_HEAD(self) -> None:
            self._forward(head_only=True)

        def do_GET(self) -> None:
            self._forward(head_only=False)

        def do_POST(self) -> None:
            self._forward(head_only=False)

    return _LoopbackProxyServer((l_host, l_port), _BridgeHandler)


def main(argv: Sequence[str] | None = None) -> int:
    settings = get_settings()
    parser = _build_parser(settings)
    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        os.environ.setdefault("OCR_INTERNAL_SERVER_SECRET", secrets.token_hex(32))
        access_logger = logging.getLogger("uvicorn.access")
        if not any(isinstance(flt, _HealthProbeFilter) for flt in access_logger.filters):
            access_logger.addFilter(_HealthProbeFilter())

        try:
            uvicorn.run(
                "ocr_hub.app:create_app",
                factory=True,
                host=args.host,
                port=args.port,
                workers=args.workers,
                server_header=False,
                date_header=False,
                ssl_certfile=args.ssl_certfile or settings.ssl_certfile or None,
                ssl_keyfile=args.ssl_keyfile or settings.ssl_keyfile or None,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        return 0

    if args.command == "key":
        mode, active_key, _, _ = resolve_auth_config(settings)
        if mode == "key" and active_key:
            print(active_key)
        elif mode == "none":
            print("未启用密钥")
        else:
            print("内置协议防护")
        return 0

    if args.command == "preload":
        from ocr_hub.manager import preload_model

        target = "all" if args.all else args.model
        try:
            preload_model(target, settings.model_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"预载失败: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.command == "proxy":
        try:
            srv = create_loopback_proxy_server(
                args.remote,
                args.listen,
                api_key=args.api_key,
                timeout=args.timeout,
            )
        except (ValueError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 1

        addr_h, addr_p = srv.server_address[:2]
        addr_disp = f"[{addr_h}]" if ":" in str(addr_h) else str(addr_h)
        print(f"已监听 http://{addr_disp}:{addr_p}", file=sys.stderr)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0

    if args.command == "run":
        file_path = Path(args.path)
        if not file_path.is_file():
            print(f"文件不存在: {args.path}", file=sys.stderr)
            return 1

        try:
            file_size = file_path.stat().st_size
            if file_size > _MAX_CLI_FILE_BYTES:
                print("文件过大", file=sys.stderr)
                return 1
            data = file_path.read_bytes()
        except OSError as exc:
            print(f"读取文件失败: {exc}", file=sys.stderr)
            return 1

        eff_fmt = "json" if args.as_json else args.format
        target_host = (args.url or args.host or "127.0.0.1").strip()
        has_scheme = "://" in target_host
        eff_port = args.port if args.port is not None else (None if has_scheme else settings.port)
        effective_key = args.api_key.strip() or settings.api_key.strip()
        eff_roi_str = (args.roi or "").strip() or None
        eff_include_md = bool(args.include_markdown)

        try:
            _, host_clean, _, base_url = parse_endpoint(target_host, eff_port)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1

        is_loopback = is_loopback_ip(host_clean) or host_clean.lower() in (
            "localhost",
            "localhost.localdomain",
        )
        is_remote_url = bool(args.url) and not is_loopback
        explicit_remote = bool(args.host or args.api_key or args.sign or is_remote_url)
        eff_timeout = args.timeout if args.timeout is not None else (60.0 if explicit_remote else 2.5)

        payload: dict[str, Any] | None = None
        md_output: str | None = None
        try:
            client = OcrClient(
                base_url,
                port=None,
                api_key=effective_key,
                timeout=eff_timeout,
            )
            res = client.recognize_bytes(
                data,
                mime="application/pdf" if b"%PDF-" in data[:1024] else "application/octet-stream",
                fmt="markdown" if eff_fmt == "markdown" else "json",
                model=args.model,
                roi=eff_roi_str,
                include_markdown=eff_include_md,
                pages=args.pages or None,
                page_map=args.page_map or None,
                z_main=args.z_main or None,
                z_header=args.z_header or None,
                z_footer=args.z_footer or None,
                mirror=bool(args.mirror),
            )
            if eff_fmt == "markdown":
                md_output = res if isinstance(res, str) else str(res.get("text", ""))
            else:
                assert isinstance(res, dict)
                payload = res
        except OcrClientError as exc:
            if explicit_remote or exc.status_code in (400, 401, 403, 413, 422, 429):
                print(str(exc), file=sys.stderr)
                return 1
        except Exception as exc:  # noqa: BLE001
            if explicit_remote:
                print(str(exc), file=sys.stderr)
                return 1

        if payload is None and md_output is None:
            try:
                from ocr_hub.app import _parse_roi
                from ocr_hub.zones import ZonesRequestConfig, parse_zone_box

                roi_list = _parse_roi(eff_roi_str)
                z_cfg = ZonesRequestConfig(
                    pages=args.pages or None,
                    page_map=args.page_map or None,
                    z_main=parse_zone_box(args.z_main or None, param_name="z_main"),
                    z_header=parse_zone_box(args.z_header or None, param_name="z_header"),
                    z_footer=parse_zone_box(args.z_footer or None, param_name="z_footer"),
                    mirror=bool(args.mirror),
                )
                payload, md_output = asyncio.run(
                    _run_local_ocr(
                        data,
                        settings=settings,
                        model=args.model,
                        roi=roi_list,
                        format_markdown=(eff_fmt == "markdown") or eff_include_md,
                        zones_config=z_cfg if z_cfg.is_active else None,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                print(str(exc), file=sys.stderr)
                return 1

        if eff_fmt == "json":
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        elif eff_fmt == "markdown":
            print(md_output or "")
        else:
            print((payload or {}).get("text", ""))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
