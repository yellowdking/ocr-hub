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
        assert len(r_bearer.json()) == 2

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

    # CLI run fallback when remote URL is unreachable
    monkeypatch.setattr("ocr_hub.manager.OcrManager", StubOcrManager)
    img_file = tmp_path / "sample.png"
    img_file.write_bytes(make_text_image_bytes(["CLI"]))

    assert cli_main(["run", str(img_file), "--url", "http://127.0.0.1:1"]) == 0
    out_txt = capsys.readouterr().out.strip()
    assert out_txt == "示例文本 Stub 123"

    assert cli_main(["run", str(img_file), "--url", "http://127.0.0.1:1", "--json"]) == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["text"] == "示例文本 Stub 123"
