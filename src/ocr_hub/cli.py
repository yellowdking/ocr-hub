"""Command-line interface for OCR Hub (`serve`, `preload`, `run`, `proxy`, `key`)."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import sys
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ocr_hub.client import DEFAULT_OCR_PORT, OcrClient, OcrClientError, parse_endpoint
from ocr_hub.config import ModelTier, Settings, get_settings
from ocr_hub.security import resolve_auth_config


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
    run_p.add_argument("--host", default="", help="远程主机 IP 或域名")
    run_p.add_argument("--port", type=int, default=settings.port, help="远程端口")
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
    run_p.add_argument("--pages", default="", help="页码范围 (如 1-10)")
    run_p.add_argument("--page-map", default="", help="原书真实页码映射")
    run_p.add_argument("--z-main", default="", help="正文归一化选区 x_y_w_h")
    run_p.add_argument("--z-header", default="", help="页眉归一化选区 x_y_w_h")
    run_p.add_argument("--z-footer", default="", help="页脚归一化选区 x_y_w_h")
    run_p.add_argument("--mirror", action="store_true", help="偶数页镜像选区")

    proxy_p = subparsers.add_parser("proxy", help="本地回环免签桥接代理")
    proxy_p.add_argument("--remote", required=True, help="远端服务地址 (如 ip:18620)")
    proxy_p.add_argument("--listen", default="127.0.0.1:18621", help="本地回环监听地址")
    proxy_p.add_argument("--api-key", default="", help="可选私有密钥")

    return parser


async def _run_local_ocr(
    data: bytes,
    *,
    settings: Settings,
    model: ModelTier | None,
    format_markdown: bool = False,
    zones_config: Any = None,
) -> tuple[dict[str, Any], str | None]:
    from ocr_hub.manager import OcrManager

    mgr = OcrManager(settings)
    await mgr.start()
    try:
        rec_kwargs: dict[str, Any] = {"model": model}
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


def create_loopback_proxy_server(
    remote: str,
    listen: str = "127.0.0.1:18621",
    *,
    api_key: str = "",
) -> ThreadingHTTPServer:
    """Create a local loopback HTTP server that forwards requests to remote OCR Hub via `OHP-v1`."""
    scheme, r_host, r_port, _ = parse_endpoint(remote, DEFAULT_OCR_PORT)
    client = OcrClient(r_host, r_port, scheme=scheme, api_key=api_key)

    raw_listen = listen.strip() or "127.0.0.1:18621"
    if ":" in raw_listen:
        l_host, l_port_s = raw_listen.rsplit(":", 1)
        l_host = l_host.strip("[]") or "127.0.0.1"
        l_port = int(l_port_s)
    else:
        l_host, l_port = raw_listen, 18621

    class _BridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _forward(self) -> None:
            if self.path in ("/health", "/healthz"):
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            length = int(self.headers.get("Content-Length", "0"))
            req_body = self.rfile.read(length) if length > 0 else b""
            fwd_headers: dict[str, str] = {}
            for hdr_name in ("Content-Type", "Accept"):
                val = self.headers.get(hdr_name)
                if val:
                    fwd_headers[hdr_name] = val

            try:
                status, ct, resp_bytes = client.request_raw(
                    self.command,
                    self.path,
                    body=req_body,
                    headers=fwd_headers,
                )
                self.send_response(status)
                if ct:
                    self.send_header("Content-Type", ct)
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)
            except OcrClientError as exc:
                code = exc.status_code if exc.status_code >= 400 else 502
                err_bytes = json.dumps({"detail": str(exc)}, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)

        def do_GET(self) -> None:
            self._forward()

        def do_POST(self) -> None:
            self._forward()

    return ThreadingHTTPServer((l_host, l_port), _BridgeHandler)


def main(argv: Sequence[str] | None = None) -> int:
    settings = get_settings()
    parser = _build_parser(settings)
    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            "ocr_hub.app:app",
            host=args.host,
            port=args.port,
            workers=args.workers,
            server_header=False,
            date_header=False,
            ssl_certfile=args.ssl_certfile or settings.ssl_certfile or None,
            ssl_keyfile=args.ssl_keyfile or settings.ssl_keyfile or None,
        )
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
        preload_model(target, settings.model_dir)
        return 0

    if args.command == "proxy":
        srv = create_loopback_proxy_server(args.remote, args.listen, api_key=args.api_key)
        addr_h, addr_p = srv.server_address[:2]
        print(f"本地桥接已启动: http://{addr_h}:{addr_p} -> {args.remote}", file=sys.stderr)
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
            raise SystemExit(1)

        data = file_path.read_bytes()
        eff_fmt = "json" if args.as_json else args.format
        explicit_remote = bool(args.host or args.api_key or args.sign)
        target_host = args.url or args.host or "127.0.0.1"
        effective_key = args.api_key.strip() or settings.api_key.strip()

        payload: dict[str, Any] | None = None
        md_output: str | None = None
        try:
            scheme, host_clean, port_clean, _ = parse_endpoint(target_host, args.port)
            client = OcrClient(
                host_clean,
                port_clean,
                scheme=scheme,
                api_key=effective_key,
                timeout=30.0 if explicit_remote else 2.5,
            )
            res = client.recognize_bytes(
                data,
                mime="application/pdf" if data.startswith(b"%PDF-") else "application/octet-stream",
                fmt="markdown" if eff_fmt == "markdown" else "json",
                model=args.model,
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
            if explicit_remote or exc.status_code in (401, 403, 413, 429):
                print(str(exc), file=sys.stderr)
                raise SystemExit(1) from exc
        except Exception as exc:
            if explicit_remote:
                print(str(exc), file=sys.stderr)
                raise SystemExit(1) from exc

        if payload is None and md_output is None:
            try:
                from ocr_hub.zones import ZonesRequestConfig, parse_zone_box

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
                        format_markdown=(eff_fmt == "markdown"),
                        zones_config=z_cfg if z_cfg.is_active else None,
                    )
                )
            except Exception as exc:
                print(str(exc), file=sys.stderr)
                raise SystemExit(1) from exc

        if eff_fmt == "json":
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        elif eff_fmt == "markdown":
            print(md_output or "")
        else:
            print((payload or {}).get("text", ""))
        return 0

    return 0


if __name__ == "__main__":
    main()
