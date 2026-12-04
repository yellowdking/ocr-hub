"""HTTP API, authentication, Web UI copy rules, batch isolation, and CLI tests."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
from conftest import StubOcrManager, make_text_image_bytes
from fastapi.testclient import TestClient

from ocr_hub.app import create_app
from ocr_hub.cli import main as cli_main
from ocr_hub.config import Settings
from ocr_hub.manager import QueueFullError


def test_web_ui_served_and_minimalist_copy_rule() -> None:
    settings = Settings(allow_anonymous=True, web_ui=True)
    app = create_app(settings=settings, manager=StubOcrManager(settings))
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.text
        assert "<title>OCR</title>" in html
        assert "拖入或粘贴图片（支持 PDF）" in html
        assert "标准" in html
        assert "高精度" in html

        banned_terms = (
            "PP-OCR",
            "ONNX",
            "RapidOCR",
            "PaddleOCR",
            "神经网络",
            "深度学习",
            "硬件级",
            "协议版本",
        )
        for term in banned_terms:
            assert term.lower() not in html.lower(), f"Found banned fluff term in UI: {term}"


def test_auth_protection_and_public_health() -> None:
    settings = Settings(api_key="top-secret-key", web_ui=True)
    app = create_app(settings=settings, manager=StubOcrManager(settings))
    img = make_text_image_bytes(["Auth"])

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/v1/health").status_code == 200

        assert client.get("/v1/models").status_code == 401
        assert client.post("/v1/ocr", content=img).status_code == 401
        assert (
            client.post("/v1/ocr/batch", json={"items": [{"image_base64": "e30="}]}).status_code
            == 401
        )
        assert client.get("/v1/models", headers={"X-API-Key": "wrong"}).status_code == 401

        r_bearer = client.get("/v1/models", headers={"Authorization": "Bearer top-secret-key"})
        assert r_bearer.status_code == 200
        models_body = r_bearer.json()
        assert models_body["object"] == "list"
        assert [m["id"] for m in models_body["data"]] == ["fast", "accurate"]

        r_xkey = client.post(
            "/v1/ocr",
            content=img,
            headers={"X-API-Key": "top-secret-key", "Content-Type": "image/png"},
        )
        assert r_xkey.status_code == 200
        assert "Stub" in r_xkey.json()["text"]


def test_ocr_all_three_input_modes_and_plain_text() -> None:
    settings = Settings(allow_anonymous=True)
    stub = StubOcrManager(settings)
    app = create_app(settings=settings, manager=stub)
    img = make_text_image_bytes(["InputModes"])
    b64_raw = base64.b64encode(img).decode("ascii")
    b64_uri = f"data:image/png;base64,{b64_raw}"

    with TestClient(app) as client:
        # 1. Multipart form-data with string ROI & model
        r_mp = client.post(
            "/v1/ocr",
            files={"file": ("sample.png", img, "image/png")},
            data={"model": "accurate", "roi": "10,20,100,50", "sort": "false", "min_score": "0.7"},
        )
        assert r_mp.status_code == 200
        assert stub.calls[-1] == {
            "size": len(img),
            "model": "accurate",
            "roi": [10, 20, 100, 50],
            "sort": False,
            "preprocess": True,
            "min_score": 0.7,
        }

        # 2. Application/JSON with raw base64 and data URI
        r_json = client.post(
            "/v1/ocr",
            json={"image_base64": b64_raw, "roi": [5, 6, 70, 80], "preprocess": False},
        )
        assert r_json.status_code == 200
        assert stub.calls[-1]["roi"] == [5, 6, 70, 80]
        assert stub.calls[-1]["preprocess"] is False

        r_uri = client.post("/v1/ocr", json={"image_base64": b64_uri})
        assert r_uri.status_code == 200

        # 3. Raw binary + ?format=text and Accept: text/plain
        r_bin_txt = client.post(
            "/v1/ocr?format=text&roi=[1,2,50,40]",
            content=img,
            headers={"Content-Type": "image/png"},
        )
        assert r_bin_txt.status_code == 200
        assert r_bin_txt.headers["content-type"].startswith("text/plain")
        assert r_bin_txt.text == "示例文本 Stub 123"
        assert stub.calls[-1]["roi"] == [1, 2, 50, 40]

        r_accept_txt = client.post(
            "/v1/ocr",
            content=img,
            headers={"Content-Type": "application/octet-stream", "Accept": "text/plain"},
        )
        assert r_accept_txt.status_code == 200
        assert r_accept_txt.text == "示例文本 Stub 123"


def test_error_status_codes_400_413_429() -> None:
    settings = Settings(max_upload_mb=1, allow_anonymous=True)
    stub = StubOcrManager(settings)
    app = create_app(settings=settings, manager=stub)
    oversized = b"x" * (1024 * 1024 + 64)

    with TestClient(app) as client:
        # 400 invalid image / base64 / ROI
        assert client.post("/v1/ocr", content=b"CORRUPT_BYTES").status_code == 400
        assert client.post("/v1/ocr", json={"image_base64": "%%%bad%%%"}).status_code == 400
        assert client.post("/v1/ocr?roi=bad", content=b"valid").status_code == 400

        # 413 payload too large across all 3 modes
        assert client.post("/v1/ocr", content=oversized).status_code == 413
        assert (
            client.post(
                "/v1/ocr",
                files={"file": ("big.bin", oversized, "application/octet-stream")},
            ).status_code
            == 413
        )
        big_b64 = base64.b64encode(oversized).decode("ascii")
        assert client.post("/v1/ocr", json={"image_base64": big_b64}).status_code == 413

    # 429 queue full
    class _BusyManager(StubOcrManager):
        async def recognize_bytes(self, *_args: object, **_kwargs: object):  # type: ignore[override]
            raise QueueFullError("busy")

    busy_settings = Settings(allow_anonymous=True)
    busy_app = create_app(settings=busy_settings, manager=_BusyManager(busy_settings))
    with TestClient(busy_app) as client:
        assert client.post("/v1/ocr", content=b"img").status_code == 429


def test_batch_limits_and_partial_failure_isolation() -> None:
    settings = Settings(allow_anonymous=True)
    stub = StubOcrManager(settings)
    app = create_app(settings=settings, manager=stub)
    good = make_text_image_bytes(["BatchOK"])
    good_b64 = base64.b64encode(good).decode("ascii")
    bad_b64 = base64.b64encode(b"CORRUPT_DATA").decode("ascii")

    with TestClient(app) as client:
        # Empty & >16 items -> HTTP 400
        assert client.post("/v1/ocr/batch", json={"items": []}).status_code == 400
        too_many = [{"image_base64": good_b64} for _ in range(17)]
        assert client.post("/v1/ocr/batch", json={"items": too_many}).status_code == 400

        # JSON partial failure isolation
        r_batch = client.post(
            "/v1/ocr/batch",
            json={
                "model": "accurate",
                "items": [
                    {"filename": "ok.png", "image_base64": good_b64},
                    {"filename": "bad.png", "image_base64": bad_b64},
                    {"filename": "bad_b64.png", "image_base64": "!!!not_base64!!!"},
                ],
            },
        )
        assert r_batch.status_code == 200
        body = r_batch.json()
        assert len(body["items"]) == 3
        assert body["items"][0]["ok"] is True
        assert body["items"][0]["result"]["meta"]["model"] == "accurate"
        assert body["items"][1]["ok"] is False
        assert body["items"][1]["error"]
        assert body["items"][2]["ok"] is False

        # Multipart partial failure isolation
        r_mp = client.post(
            "/v1/ocr/batch",
            files=[
                ("files", ("a.png", good, "image/png")),
                ("files", ("b.png", b"CORRUPT", "image/png")),
            ],
        )
        assert r_mp.status_code == 200
        mp_items = r_mp.json()["items"]
        assert mp_items[0]["ok"] is True
        assert mp_items[1]["ok"] is False


def test_cli_preload_and_run_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OCR_MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("OCR_API_KEY", raising=False)

    called: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "ocr_hub.manager.preload_model",
        lambda tier, model_dir="": called.append((tier, model_dir)),
    )
    assert cli_main(["preload", "--model", "fast"]) == 0
    assert called and called[0][0] == "fast"
    assert cli_main(["preload", "--model", "all"]) == 0
    assert called[-1][0] == "all"
    assert cli_main(["preload", "--all"]) == 0
    assert called[-1][0] == "all"

    # CLI run fallback when remote URL is unreachable
    monkeypatch.setattr("ocr_hub.manager.OcrManager", StubOcrManager)
    img_file = tmp_path / "sample.png"
    img_file.write_bytes(make_text_image_bytes(["CLI"]))

    assert cli_main(["run", str(img_file), "--url", "http://127.0.0.1:1"]) == 0
    out_txt = capsys.readouterr().out.strip()
    assert out_txt == "示例文本 Stub 123"

    assert cli_main(["run", str(img_file), "--url", "http://127.0.0.1:1", "--format", "markdown"]) == 0
    out_md = capsys.readouterr().out.strip()
    assert out_md == "示例文本 Stub 123"

    assert cli_main(["run", str(img_file), "--url", "http://127.0.0.1:1", "--json"]) == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["text"] == "示例文本 Stub 123"

    assert (
        cli_main(["run", str(img_file), "--url", "http://127.0.0.1:1", "--format", "markdown", "--json"])
        == 0
    )
    out_override = json.loads(capsys.readouterr().out)
    assert out_override["text"] == "示例文本 Stub 123"


def test_universal_field_aliases_markdown_urlencoded_and_cors() -> None:
    settings = Settings(allow_anonymous=True)
    stub = StubOcrManager(settings)
    app = create_app(settings=settings, manager=stub)
    img = make_text_image_bytes(["Universal"])
    b64_raw = base64.b64encode(img).decode("ascii")
    b64_uri = f"data:image/png;base64,{b64_raw}"

    with TestClient(app) as client:
        # CORS preflight
        r_cors = client.options(
            "/v1/ocr",
            headers={
                "Origin": "https://app.example.com",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "X-OCR-Signature, Content-Type",
            },
        )
        assert r_cors.status_code == 200
        assert r_cors.headers.get("access-control-allow-origin") == "*"

        # ShareX / GoldenDict multipart `image` field
        r_sharex = client.post(
            "/v1/ocr?format=text",
            files={"image": ("clip.png", img, "image/png")},
        )
        assert r_sharex.status_code == 200
        assert r_sharex.text == "示例文本 Stub 123"

        # JSON `image` / `file` / `data` aliases + `format: markdown`
        for alias_key in ("image", "file", "data"):
            r_alias = client.post(
                "/v1/ocr",
                json={alias_key: b64_uri, "format": "markdown"},
            )
            assert r_alias.status_code == 200
            assert r_alias.headers["content-type"].startswith("text/markdown")
            assert r_alias.text == "示例文本 Stub 123"

        # application/x-www-form-urlencoded
        r_form = client.post(
            "/v1/ocr",
            data={"image": b64_raw, "format": "text", "model": "accurate"},
        )
        assert r_form.status_code == 200
        assert r_form.text == "示例文本 Stub 123"
        assert stub.calls[-1]["model"] == "accurate"


def test_openai_vision_chat_completions_sync_and_stream() -> None:
    settings = Settings(api_key="vision-key")
    stub = StubOcrManager(settings)
    app = create_app(settings=settings, manager=stub)
    img = make_text_image_bytes(["Vision"])
    b64_uri = "data:image/png;base64," + base64.b64encode(img).decode("ascii")
    auth = {"Authorization": "Bearer vision-key"}

    with TestClient(app) as client:
        # Reject unauthenticated
        assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 401

        # Non-streaming OpenAI Vision request (with unknown model alias auto-mapped)
        r_chat = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={
                "model": "gpt-4o-mini",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Extract text"},
                            {"type": "image_url", "image_url": {"url": b64_uri}},
                        ],
                    }
                ],
            },
        )
        assert r_chat.status_code == 200
        body = r_chat.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["content"] == "示例文本 Stub 123"
        assert stub.calls[-1]["model"] == "fast"

        # Streaming SSE OpenAI Vision request (`ocr-accurate` maps to `accurate`)
        r_stream = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={
                "model": "ocr-accurate",
                "stream": True,
                "messages": [
                    {"role": "user", "content": [{"type": "image_url", "image_url": b64_uri}]}
                ],
            },
        )
        assert r_stream.status_code == 200
        assert r_stream.headers["content-type"].startswith("text/event-stream")
        assert "示例文本 Stub 123" in r_stream.text
        assert "data: [DONE]" in r_stream.text
        assert stub.calls[-1]["model"] == "accurate"

        # Anti-SSRF: reject remote http(s) image_url
        r_ssrf = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "http://169.254.169.254/a.png"}}
                        ],
                    }
                ]
            },
        )
        assert r_ssrf.status_code == 400


def test_markdown_forwarding_and_multipage_fallback() -> None:
    from ocr_hub.schemas import LineResult, OcrMeta, OcrResponse

    class _MarkdownCapableStub(StubOcrManager):
        def __init__(self, settings: Settings) -> None:
            super().__init__(settings)
            self.format_flags: list[bool] = []
            self.custom_response: OcrResponse | None = None

        async def recognize_bytes(
            self,
            data: bytes,
            *,
            model=None,
            roi=None,
            sort: bool = True,
            preprocess: bool = True,
            min_score: float = 0.5,
            format_markdown: bool = False,
            zones_config=None,
        ) -> OcrResponse:
            self.format_flags.append(format_markdown)
            if self.custom_response is not None:
                return self.custom_response
            resp = await super().recognize_bytes(
                data,
                model=model,
                roi=roi,
                sort=sort,
                preprocess=preprocess,
                min_score=min_score,
                format_markdown=format_markdown,
                zones_config=zones_config,
            )
            if format_markdown:
                resp.markdown = "| col |\n| --- |\n| val |"
            return resp

    settings = Settings(allow_anonymous=True)
    stub = _MarkdownCapableStub(settings)
    app = create_app(settings=settings, manager=stub)
    img = make_text_image_bytes(["Table"])

    with TestClient(app) as client:
        r_md = client.post("/v1/ocr?format=markdown", content=img)
        assert r_md.status_code == 200
        assert r_md.headers["content-type"].startswith("text/markdown")
        assert r_md.text == "| col |\n| --- |\n| val |"
        assert stub.format_flags[-1] is True

        r_json = client.post("/v1/ocr", content=img)
        assert r_json.status_code == 200
        assert "markdown" not in r_json.json()
        assert stub.format_flags[-1] is False

        # Multi-page fallback when result.markdown is None
        stub.custom_response = OcrResponse(
            text="fallback",
            markdown=None,
            lines=[
                LineResult(
                    text="P2-Right",
                    score=0.95,
                    box=[[200, 10], [280, 10], [280, 34], [200, 34]],
                    rect=[200, 10, 80, 24],
                    page=2,
                ),
                LineResult(
                    text="P1-Only",
                    score=0.95,
                    box=[[10, 10], [100, 10], [100, 34], [10, 34]],
                    rect=[10, 10, 90, 24],
                    page=1,
                ),
                LineResult(
                    text="P2-Left",
                    score=0.95,
                    box=[[10, 12], [90, 12], [90, 36], [10, 36]],
                    rect=[10, 12, 80, 24],
                    page=2,
                ),
            ],
            meta=OcrMeta(model="fast", width=300, height=100, pages=2, elapsed_ms=5.0),
        )
        r_fallback = client.post("/v1/ocr", content=img, headers={"Accept": "text/markdown"})
        assert r_fallback.status_code == 200
        assert r_fallback.text == "P1-Only\n\n---\n\nP2-Left  P2-Right"


def test_multipart_large_base64_and_form_close_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    from starlette.datastructures import FormData

    close_calls = 0
    orig_close = FormData.close

    async def _tracked_close(self: FormData) -> None:
        nonlocal close_calls
        close_calls += 1
        await orig_close(self)

    monkeypatch.setattr(FormData, "close", _tracked_close)

    settings = Settings(max_upload_mb=2, allow_anonymous=True)
    stub = StubOcrManager(settings)
    app = create_app(settings=settings, manager=stub)
    # >900 KiB raw -> >1.2 MiB Base64 field (exceeds Starlette's 1 MiB default max_part_size)
    big_raw = make_text_image_bytes(["LargeMultipart"]) + (b"\x00" * (920 * 1024))
    b64_big = base64.b64encode(big_raw).decode("ascii")

    with TestClient(app) as client:
        r_b64 = client.post(
            "/v1/ocr",
            files={"image": (None, b64_big), "model": (None, "accurate")},
        )
        assert r_b64.status_code == 200
        assert stub.calls[-1]["size"] == len(big_raw)
        assert stub.calls[-1]["model"] == "accurate"

        big_file = b"\x89PNG\r\n\x1a\n" + (b"A" * (1024 * 1024 + 65536))
        r_file = client.post(
            "/v1/ocr",
            files={"file": ("big.png", big_file, "image/png")},
        )
        assert r_file.status_code == 200
        assert stub.calls[-1]["size"] == len(big_file)

    assert close_calls >= 2


def test_malformed_inputs_no_500_non_utf8_json_roi_overflow_and_client_disconnect() -> None:
    import asyncio

    settings = Settings(allow_anonymous=True)
    stub = StubOcrManager(settings)
    app = create_app(settings=settings, manager=stub)
    img = make_text_image_bytes(["Malformed"])
    b64_ok = base64.b64encode(img).decode("ascii")

    with TestClient(app) as client:
        # Non-UTF-8 JSON must return 422 without UnicodeDecodeError 500 or input echo
        bad_utf8 = b'\xff\xfe{"image_base64": "abc"}'
        for ep in ("/v1/ocr", "/v1/ocr/batch", "/v1/chat/completions"):
            r = client.post(ep, content=bad_utf8, headers={"Content-Type": "application/json"})
            assert r.status_code == 422

        # ROI float overflow & bool rejection -> 400 (not 500)
        assert client.post("/v1/ocr?roi=[1e400,0,10,10]", content=img).status_code == 400
        assert client.post("/v1/ocr?roi=[true,0,10,10]", content=img).status_code == 400
        assert (
            client.post(
                "/v1/ocr",
                json={"image_base64": b64_ok, "roi": "[true,0,10,10]"},
            ).status_code
            == 400
        )

    # Mid-upload ClientDisconnect -> 499 via exception handler
    async def _send_disconnect() -> int:
        status_code = 0
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/ocr",
            "raw_path": b"/v1/ocr",
            "query_string": b"",
            "headers": [(b"content-type", b"image/png")],
            "client": ("127.0.0.1", 50000),
            "server": ("127.0.0.1", 18620),
        }

        async def _receive():
            return {"type": "http.disconnect"}

        async def _send(msg):
            nonlocal status_code
            if msg["type"] == "http.response.start":
                status_code = msg["status"]

        await app(scope, _receive, _send)
        return status_code

    assert asyncio.run(_send_disconnect()) == 499


def test_batch_empty_item_isolation_zones_forwarding_and_internal_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _CrashItemStub(StubOcrManager):
        async def recognize_bytes(self, data: bytes, **kwargs: object):  # type: ignore[override]
            if data == b"SECRET_CRASH_TRIGGER":
                raise RuntimeError("secret-internal-path-/etc/shadow")
            return await super().recognize_bytes(data, **kwargs)  # type: ignore[arg-type]

    settings = Settings(allow_anonymous=True)
    stub = _CrashItemStub(settings)
    app = create_app(settings=settings, manager=stub)
    good = make_text_image_bytes(["BatchZones"])
    good_b64 = base64.b64encode(good).decode("ascii")
    crash_b64 = base64.b64encode(b"SECRET_CRASH_TRIGGER").decode("ascii")

    with TestClient(app) as client:
        r = client.post(
            "/v1/ocr/batch",
            json={
                "items": [
                    {
                        "filename": "ok.png",
                        "image_base64": good_b64,
                        "pages": "1",
                        "z_main": "0.1_0.1_0.8_0.8",
                        "include_markdown": True,
                    },
                    {"filename": "empty.png", "image_base64": ""},
                    {"filename": "crash.png", "image_base64": crash_b64},
                ]
            },
        )
        assert r.status_code == 200
        items = r.json()["items"]
        assert items[0]["ok"] is True
        assert items[1]["ok"] is False
        assert items[1]["error"]
        assert items[2]["ok"] is False
        assert items[2]["error"] == "内部错误"
        assert "/etc/shadow" not in items[2]["error"]
        assert stub.calls[-1].get("format_markdown") is True
        zones_0 = stub.calls[-1].get("zones_config")
        assert zones_0 is not None
        assert zones_0.pages == "1"
        assert zones_0.z_main is not None

        # Multipart batch forwards zones & format_markdown
        r_mp = client.post(
            "/v1/ocr/batch",
            files=[("files", ("z.png", good, "image/png"))],
            data={"z_main": "0.05_0.1_0.9_0.8", "include_markdown": "true"},
        )
        assert r_mp.status_code == 200
        assert r_mp.json()["items"][0]["ok"] is True
        assert stub.calls[-1].get("format_markdown") is True
        zones_mp = stub.calls[-1].get("zones_config")
        assert zones_mp is not None
        assert zones_mp.z_main is not None

    assert "secret-internal-path" in capsys.readouterr().err


def test_openai_vision_file_data_and_sse_headers() -> None:
    settings = Settings(api_key="vision-key")
    stub = StubOcrManager(settings)
    app = create_app(settings=settings, manager=stub)
    img = make_text_image_bytes(["VisionPDF"])
    b64_uri = "DATA:APPLICATION/PDF;BASE64," + base64.b64encode(img).decode("ascii")
    auth = {"Authorization": "Bearer vision-key"}

    with TestClient(app) as client:
        r_file = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={
                "stream": True,
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "file", "file": {"file_data": b64_uri}}],
                    }
                ],
            },
        )
        assert r_file.status_code == 200
        assert r_file.headers.get("cache-control") == "no-cache"
        assert r_file.headers.get("x-accel-buffering") == "no"
        assert "示例文本 Stub 123" in r_file.text


def test_lazy_app_and_web_ui_hardening() -> None:
    import ocr_hub.app as app_mod

    assert app_mod.app is not None
    settings = Settings(allow_anonymous=True, web_ui=True)
    app = create_app(settings=settings, manager=StubOcrManager(settings))
    with TestClient(app) as client:
        html = client.get("/").text
        assert 'fetch("/health")' in html
        assert "X-OCR-Signature" in html
        assert "AbortController" in html
        assert "authHeaders" not in html
        assert "拖入或粘贴图片（支持 PDF）" in html
