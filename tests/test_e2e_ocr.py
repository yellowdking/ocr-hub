"""End-to-end real RapidOCR tests for mixed Chinese+English images, RGBA, ROI, multi-page PDF, OHP-v1 SDK, and proxy."""

from __future__ import annotations

import socket
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import uvicorn
from conftest import StubOcrManager, find_cjk_font_path, make_pdf_bytes, make_text_image_bytes
from fastapi.testclient import TestClient

from ocr_hub.app import create_app
from ocr_hub.cli import create_loopback_proxy_server
from ocr_hub.client import OcrClient, _format_roi_param, _format_zone_param, parse_endpoint
from ocr_hub.config import Settings
from ocr_hub.manager import OcrManager


def _start_uvicorn_bg(app) -> tuple[int, uvicorn.Server, threading.Thread]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    uvi_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(uvi_cfg)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    assert server.started
    return port, server, thread


def test_real_mixed_chinese_english_ocr(shared_real_manager: OcrManager) -> None:
    has_cjk = find_cjk_font_path() is not None
    line1 = "中文测试 OCR Hub 2026" if has_cjk else "OCR Hub Test 2026"
    line2 = "混合识别 Ready 9527" if has_cjk else "Mixed Ready 9527"
    png_bytes = make_text_image_bytes([line1, line2], width=820, height=240, font_size=44)

    app = create_app(settings=Settings(allow_anonymous=True), manager=shared_real_manager)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/ocr",
            files={"file": ("cn_en.png", png_bytes, "image/png")},
        )
        assert resp.status_code == 200
        data = resp.json()
        text = data["text"]
        assert "OCR" in text
        assert "2026" in text
        assert "9527" in text
        if has_cjk:
            assert "中文测试" in text
            assert "混合识别" in text

        assert len(data["lines"]) >= 2
        first_line = data["lines"][0]
        assert len(first_line["box"]) == 4
        assert len(first_line["rect"]) == 4
        assert first_line["score"] >= 0.5
        assert data["meta"]["model"] == "fast"
        assert data["meta"]["width"] == 820
        assert data["meta"]["height"] == 240


def test_real_rgba_transparent_and_roi_crop(shared_real_manager: OcrManager) -> None:
    # Transparent RGBA image with dark text
    rgba_bytes = make_text_image_bytes(
        ["Alpha Ready 8080"],
        width=680,
        height=180,
        bg=(0, 0, 0, 0),
        fg=(15, 15, 15, 255),
        mode="RGBA",
        font_size=44,
    )

    # Two-region image for ROI verification
    roi_img = make_text_image_bytes(
        ["NOISE TOP 1111", "TARGET BOTTOM 8899"],
        width=760,
        height=240,
        font_size=42,
    )

    app = create_app(settings=Settings(allow_anonymous=True), manager=shared_real_manager)
    with TestClient(app) as client:
        r_rgba = client.post("/v1/ocr?format=text", content=rgba_bytes)
        assert r_rgba.status_code == 200
        assert "8080" in r_rgba.text

        # Crop only bottom half y=90..240
        r_roi = client.post(
            "/v1/ocr?roi=0,90,760,150",
            content=roi_img,
            headers={"Content-Type": "image/png"},
        )
        assert r_roi.status_code == 200
        roi_data = r_roi.json()
        assert "8899" in roi_data["text"]
        assert "1111" not in roi_data["text"]
        assert roi_data["lines"][0]["rect"][1] >= 85


def test_real_multipage_pdf_ocr(shared_real_manager: OcrManager) -> None:
    has_cjk = find_cjk_font_path() is not None
    p1 = ["第一页 PageOne 101"] if has_cjk else ["PageOne 101"]
    p2 = ["第二页 PageTwo 202"] if has_cjk else ["PageTwo 202"]
    pdf_bytes = make_pdf_bytes([p1, p2])

    app = create_app(settings=Settings(allow_anonymous=True), manager=shared_real_manager)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/ocr",
            content=pdf_bytes,
            headers={"Content-Type": "application/pdf"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["meta"]["pages"] == 2
        assert "101" in data["text"]
        assert "202" in data["text"]
        if has_cjk:
            assert "第一页" in data["text"]
            assert "第二页" in data["text"]
        pages_seen = {line["page"] for line in data["lines"]}
        assert pages_seen == {1, 2}


def test_real_ohp_v1_ocr_client_recognize_file(
    shared_real_manager: OcrManager,
    tmp_path: Path,
) -> None:
    img_path = tmp_path / "ohp_sample.png"
    img_path.write_bytes(
        make_text_image_bytes(["TOP NOISE 1111", "OHP Client 7788"], width=760, height=240, font_size=42)
    )
    pdf_path = tmp_path / "ohp_sample.pdf"
    pdf_path.write_bytes(make_pdf_bytes([["PageOne 3344"], ["PageTwo 5566"]]))

    app = create_app(settings=Settings(), manager=shared_real_manager)
    port, server, thread = _start_uvicorn_bg(app)
    try:
        sdk = OcrClient("127.0.0.1", port)
        img_res = sdk.recognize_file(
            img_path,
            fmt="json",
            roi=(0, 90, 760, 150),
            include_markdown=True,
        )
        assert isinstance(img_res, dict)
        assert "7788" in img_res["text"]
        assert "1111" not in img_res["text"]

        pdf_res = sdk.recognize_file(
            pdf_path,
            fmt="json",
            pages="1-2",
            z_main="[0.0, 0.0, 1.0, 1.0]",
        )
        assert isinstance(pdf_res, dict)
        assert pdf_res["meta"]["pages"] == 2
        assert "3344" in pdf_res["text"]
        assert "5566" in pdf_res["text"]
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_ocr_client_parse_endpoint_and_canonicalization() -> None:
    assert parse_endpoint("https://ocr.example.com") == (
        "https",
        "ocr.example.com",
        443,
        "https://ocr.example.com",
    )
    assert parse_endpoint("http://ocr.example.com") == (
        "http",
        "ocr.example.com",
        80,
        "http://ocr.example.com",
    )
    assert parse_endpoint("https://ocr.example.com/edge/v1/ocr") == (
        "https",
        "ocr.example.com",
        443,
        "https://ocr.example.com/edge",
    )
    assert parse_endpoint("http://ocr.example.com/ocr-api/v1") == (
        "http",
        "ocr.example.com",
        80,
        "http://ocr.example.com/ocr-api",
    )
    assert parse_endpoint("ocr.example.com") == (
        "http",
        "ocr.example.com",
        18620,
        "http://ocr.example.com:18620",
    )
    assert parse_endpoint("ocrhub://ocr.example.com") == (
        "http",
        "ocr.example.com",
        18620,
        "http://ocr.example.com:18620",
    )
    assert parse_endpoint("ocrhubs://ocr.example.com/sub") == (
        "https",
        "ocr.example.com",
        443,
        "https://ocr.example.com/sub",
    )

    assert _format_zone_param("[0.05, 0.1, 0.9, 0.8]") == "0.05_0.1_0.9_0.8"
    assert _format_zone_param((0.1, 0.2, 0.7, 0.6)) == "0.1_0.2_0.7_0.6"
    assert _format_roi_param((0, 90, 760, 150)) == "0,90,760,150"
    assert _format_roi_param("[0, 90, 760, 150]") == "0,90,760,150"

    with pytest.raises(ValueError):
        OcrClient("127.0.0.1", client_name="Invalid Client Name!")


def test_ocr_client_api_key_clock_skew_recovery_and_get_canonicalization() -> None:
    secret = "e2e-clock-skew-secret"
    cfg = Settings(api_key=secret, require_signature=True, signature_ttl_seconds=60)
    app = create_app(settings=cfg, manager=StubOcrManager(cfg))
    port, server, thread = _start_uvicorn_bg(app)
    try:
        sdk = OcrClient("127.0.0.1", port, api_key=secret)
        sdk._clock_offset_s = -900.0
        status, _, raw_models = sdk.request_raw("GET", "/v1/models?#frag", body=b"ignored-on-get")
        assert status == 200
        assert b"fast" in raw_models
        assert abs(sdk._clock_offset_s) < 10.0

        res = sdk.recognize_bytes(
            make_text_image_bytes(["KeyModeSkew"]),
            mime="image/png",
            fmt="text",
            sort=False,
            preprocess=True,
            min_score=0.6,
        )
        assert res == "示例文本 Stub 123"
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_ocr_client_multithreaded_concurrent_handshake_no_429() -> None:
    cfg = Settings(rate_limit_rpm=200, rate_limit_burst=40, max_per_ip_inflight=32, handshake_rpm=20)
    app = create_app(settings=cfg, manager=StubOcrManager(cfg))
    port, server, thread = _start_uvicorn_bg(app)
    try:
        sdk = OcrClient("127.0.0.1", port)
        img = make_text_image_bytes(["Concurrent"])
        hs_calls = 0
        hs_lock = threading.Lock()
        orig_do_hs = sdk._do_handshake

        def _counting_hs(*args, **kwargs):
            nonlocal hs_calls
            with hs_lock:
                hs_calls += 1
            return orig_do_hs(*args, **kwargs)

        sdk._do_handshake = _counting_hs  # type: ignore[method-assign]

        def _worker(_idx: int) -> str:
            res = sdk.recognize_bytes(img, mime="image/png", fmt="text")
            assert isinstance(res, str)
            return res

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(_worker, range(16)))

        assert results == ["示例文本 Stub 123"] * 16
        assert hs_calls == 1
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_loopback_proxy_chunked_options_cors_and_clean_close() -> None:
    cfg = Settings(rate_limit_rpm=120, rate_limit_burst=20)
    app = create_app(settings=cfg, manager=StubOcrManager(cfg))
    api_port, server, thread = _start_uvicorn_bg(app)
    try:
        proxy_srv = create_loopback_proxy_server(f"127.0.0.1:{api_port}", "127.0.0.1:0")
        proxy_port = proxy_srv.server_address[1]
        proxy_thread = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
        proxy_thread.start()
        try:
            # 1. OPTIONS CORS preflight
            opt_req = urllib.request.Request(
                f"http://127.0.0.1:{proxy_port}/v1/ocr",
                method="OPTIONS",
            )
            with urllib.request.urlopen(opt_req, timeout=5) as opt_resp:
                assert opt_resp.status == 204
                assert opt_resp.headers.get("Access-Control-Allow-Origin") == "*"

            # 2. HEAD /health?ts=1
            head_req = urllib.request.Request(
                f"http://127.0.0.1:{proxy_port}/health?ts=1",
                method="HEAD",
            )
            with urllib.request.urlopen(head_req, timeout=5) as head_resp:
                assert head_resp.status == 200
                assert head_resp.headers.get("Access-Control-Allow-Origin") == "*"

            # 3. Chunked Transfer-Encoding upload over raw socket
            img = make_text_image_bytes(["ChunkedProxy"])
            mid = len(img) // 2
            c1, c2 = img[:mid], img[mid:]
            chunked_payload = (
                f"{len(c1):x}\r\n".encode("ascii")
                + c1
                + b"\r\n"
                + f"{len(c2):x}\r\n".encode("ascii")
                + c2
                + b"\r\n0\r\n\r\n"
            )
            raw_req = (
                b"POST /v1/ocr?format=text HTTP/1.1\r\n"
                + f"Host: 127.0.0.1:{proxy_port}\r\n".encode("ascii")
                + b"Content-Type: image/png\r\n"
                + b"Transfer-Encoding: chunked\r\n"
                + b"Connection: close\r\n\r\n"
                + chunked_payload
            )
            with socket.create_connection(("127.0.0.1", proxy_port), timeout=10) as sock:
                sock.sendall(raw_req)
                chunks: list[bytes] = []
                while buf := sock.recv(4096):
                    chunks.append(buf)
            raw_resp = b"".join(chunks).decode("utf-8")
            assert "200 OK" in raw_resp
            assert "Access-Control-Allow-Origin: *" in raw_resp
            assert raw_resp.endswith("示例文本 Stub 123")

            # 4. Malformed / oversized Content-Length -> 400 / 413
            bad_cl_req = (
                b"POST /v1/ocr HTTP/1.1\r\n"
                + f"Host: 127.0.0.1:{proxy_port}\r\n".encode("ascii")
                + b"Content-Length: 999999999\r\n"
                + b"Connection: close\r\n\r\n"
            )
            with socket.create_connection(("127.0.0.1", proxy_port), timeout=5) as sock:
                sock.sendall(bad_cl_req)
                err_resp = sock.recv(4096).decode("utf-8")
            assert "413" in err_resp
        finally:
            t0 = time.monotonic()
            proxy_srv.shutdown()
            proxy_srv.server_close()
            proxy_thread.join(timeout=2)
            assert (time.monotonic() - t0) < 2.0
    finally:
        server.should_exit = True
        thread.join(timeout=5)
