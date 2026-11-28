"""Command-line interface for OCR Hub."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from ocr_hub.config import ModelTier, Settings, get_settings
from ocr_hub.security import compute_hmac_signature, resolve_api_key


def _build_parser(settings: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ocr-hub", add_help=True)
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_p = subparsers.add_parser("serve", help="启动服务")
    serve_p.add_argument("--host", default=settings.host, help="监听地址")
    serve_p.add_argument("--port", type=int, default=settings.port, help="端口")
    serve_p.add_argument("--workers", type=int, default=1, help="进程数")
    serve_p.add_argument("--ssl-certfile", default="", help="证书路径")
    serve_p.add_argument("--ssl-keyfile", default="", help="私钥路径")

    subparsers.add_parser("key", help="查看密钥")

    preload_p = subparsers.add_parser("preload", help="预载模型")
    preload_p.add_argument(
        "--model",
        choices=["fast", "accurate"],
        default=settings.default_model,
        help="模型档位",
    )

    run_p = subparsers.add_parser("run", help="识别文件")
    run_p.add_argument("path", help="文件路径")
    run_p.add_argument(
        "--url",
        default=f"http://127.0.0.1:{settings.port}",
        help="服务地址",
    )
    run_p.add_argument(
        "--model",
        choices=["fast", "accurate"],
        default=None,
        help="模型档位",
    )
    run_p.add_argument("--api-key", default=None, help="访问密钥")
    run_p.add_argument("--sign", action="store_true", help="请求签名")
    run_p.add_argument("--json", dest="as_json", action="store_true", help="输出 JSON")

    return parser


def _resolve_cli_run_key(settings: Settings, explicit_key: str | None, *, sign: bool) -> str:
    if explicit_key is not None:
        return explicit_key.strip()
    if settings.api_key.strip() or settings.allow_anonymous:
        return resolve_api_key(settings)[0]
    key_dir = (
        Path(settings.model_dir.strip()).expanduser()
        if settings.model_dir.strip()
        else (Path.home() / ".cache" / "ocr-hub")
    )
    if (key_dir / ".api_key").is_file() or sign:
        return resolve_api_key(settings)[0]
    return ""


def _build_auth_headers(
    *,
    api_key: str,
    sign: bool,
    method: str,
    url: str,
    body: bytes,
) -> dict[str, str]:
    if not api_key:
        return {}
    if not sign:
        return {"X-API-Key": api_key}

    parsed = urllib.parse.urlsplit(url)
    path_with_query = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
    ts = str(int(time.time()))
    nonce = secrets.token_hex(16)
    sig = compute_hmac_signature(
        api_key,
        ts,
        nonce,
        method,
        path_with_query,
        body,
    )
    return {
        "X-OCR-Timestamp": ts,
        "X-OCR-Nonce": nonce,
        "X-OCR-Signature": sig,
    }


def _extract_http_error_detail(exc: urllib.error.HTTPError) -> str:
    detail = exc.reason
    try:
        with contextlib.suppress(ValueError, UnicodeDecodeError, OSError):
            err_body = json.loads(exc.read().decode("utf-8"))
            detail = err_body.get("detail", detail)
    finally:
        with contextlib.suppress(Exception):
            exc.close()
    return str(detail)


def _try_remote_ocr(
    data: bytes,
    *,
    base_url: str,
    model: ModelTier | None,
    api_key: str,
    sign: bool = False,
    explicit_auth: bool = False,
) -> dict | None:
    root = base_url.rstrip("/")
    health_url = f"{root}/v1/health"
    health_headers = _build_auth_headers(
        api_key=api_key,
        sign=sign,
        method="GET",
        url=health_url,
        body=b"",
    )
    health_req = urllib.request.Request(health_url, headers=health_headers, method="GET")
    try:
        with urllib.request.urlopen(health_req, timeout=1.5) as resp:
            if resp.status != 200:
                return None
    except urllib.error.HTTPError as exc:
        code = exc.code
        if explicit_auth and code in (401, 403, 429):
            raise RuntimeError(_extract_http_error_detail(exc)) from exc
        with contextlib.suppress(Exception):
            exc.close()
        return None
    except (urllib.error.URLError, TimeoutError, OSError):
        return None

    query = urllib.parse.urlencode({"model": model}) if model else ""
    ocr_url = f"{root}/v1/ocr?{query}" if query else f"{root}/v1/ocr"
    content_type = "application/pdf" if data.startswith(b"%PDF-") else "application/octet-stream"
    headers = {"Content-Type": content_type, "Accept": "application/json"}
    headers.update(
        _build_auth_headers(
            api_key=api_key,
            sign=sign,
            method="POST",
            url=ocr_url,
            body=data,
        )
    )

    req = urllib.request.Request(ocr_url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 401 and not explicit_auth:
            with contextlib.suppress(Exception):
                exc.close()
            return None
        raise RuntimeError(_extract_http_error_detail(exc)) from exc
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


async def _run_local_ocr(
    data: bytes,
    *,
    settings: Settings,
    model: ModelTier | None,
) -> dict:
    from ocr_hub.manager import OcrManager

    mgr = OcrManager(settings)
    await mgr.start()
    try:
        result = await mgr.recognize_bytes(data, model=model)
        return result.model_dump()
    finally:
        await mgr.stop()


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
        active_key, _, _ = resolve_api_key(settings)
        print(active_key if active_key else "未启用密钥")
        return 0

    if args.command == "preload":
        from ocr_hub.manager import preload_model

        preload_model(args.model, settings.model_dir)
        return 0

    if args.command == "run":
        file_path = Path(args.path)
        if not file_path.is_file():
            print(f"文件不存在: {args.path}", file=sys.stderr)
            raise SystemExit(1)

        effective_key = _resolve_cli_run_key(settings, args.api_key, sign=args.sign)
        if args.sign and not effective_key:
            print("缺少密钥", file=sys.stderr)
            raise SystemExit(1)

        data = file_path.read_bytes()
        try:
            payload = _try_remote_ocr(
                data,
                base_url=args.url,
                model=args.model,
                api_key=effective_key,
                sign=args.sign,
                explicit_auth=bool(args.sign or args.api_key is not None),
            )
            if payload is None:
                if args.sign:
                    raise RuntimeError("连接失败")
                payload = asyncio.run(
                    _run_local_ocr(data, settings=settings, model=args.model)
                )
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from exc

        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(payload.get("text", ""))
        return 0

    return 0


if __name__ == "__main__":
    main()
