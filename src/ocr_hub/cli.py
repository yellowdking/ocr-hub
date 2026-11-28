"""Command-line interface for OCR Hub."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from ocr_hub.config import ModelTier, Settings, get_settings


def _build_parser(settings: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ocr-hub", add_help=True)
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_p = subparsers.add_parser("serve", help="启动服务")
    serve_p.add_argument("--host", default=settings.host, help="监听地址")
    serve_p.add_argument("--port", type=int, default=settings.port, help="端口")
    serve_p.add_argument("--workers", type=int, default=1, help="进程数")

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
    run_p.add_argument("--json", dest="as_json", action="store_true", help="输出 JSON")

    return parser


def _try_remote_ocr(
    data: bytes,
    *,
    base_url: str,
    model: ModelTier | None,
    api_key: str,
) -> dict | None:
    root = base_url.rstrip("/")
    health_req = urllib.request.Request(f"{root}/v1/health", method="GET")
    try:
        with urllib.request.urlopen(health_req, timeout=0.8) as resp:
            if resp.status != 200:
                return None
    except (urllib.error.URLError, TimeoutError, OSError):
        return None

    query = urllib.parse.urlencode({"model": model}) if model else ""
    ocr_url = f"{root}/v1/ocr?{query}" if query else f"{root}/v1/ocr"
    content_type = "application/pdf" if data.startswith(b"%PDF-") else "application/octet-stream"
    headers = {"Content-Type": content_type, "Accept": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key

    req = urllib.request.Request(ocr_url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            return None
        detail = exc.reason
        with contextlib.suppress(ValueError, UnicodeDecodeError, OSError):
            err_body = json.loads(exc.read().decode("utf-8"))
            detail = err_body.get("detail", detail)
        raise RuntimeError(str(detail)) from exc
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
        )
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

        data = file_path.read_bytes()
        try:
            payload = _try_remote_ocr(
                data,
                base_url=args.url,
                model=args.model,
                api_key=settings.api_key,
            )
            if payload is None:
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
