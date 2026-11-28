"""End-to-end real RapidOCR tests for mixed Chinese+English images, RGBA, ROI, and multi-page PDF."""

from __future__ import annotations

from conftest import find_cjk_font_path, make_pdf_bytes, make_text_image_bytes
from fastapi.testclient import TestClient

from ocr_hub.app import create_app
from ocr_hub.config import Settings
from ocr_hub.manager import OcrManager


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
