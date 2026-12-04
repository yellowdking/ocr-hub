"""Tests for OCR Hub v0.6.0 multi-zone PDF/image OCR, `/Rotate` handling, crop-before-markdown, and cross-page stitching."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Sequence
from io import BytesIO

import pypdfium2 as pdfium
import pytest
import uvicorn
from conftest import find_cjk_font_path, load_test_font
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from ocr_hub import OcrClient, __version__
from ocr_hub.app import create_app
from ocr_hub.config import Settings
from ocr_hub.manager import OcrManager
from ocr_hub.preprocess import InvalidImageError
from ocr_hub.schemas import LineResult
from ocr_hub.zones import (
    PageZoneExtract,
    ZonesRequestConfig,
    assemble_zones_payload,
    deduplicate_headers,
    filter_footers,
    is_bare_page_number,
    parse_page_spec,
    parse_zone_box,
    transform_pdf_rect_to_upright_px,
)


def _build_positioned_vector_pdf(
    pages_spec: Sequence[tuple[tuple[int, int], int, Sequence[tuple[float, float, str]]]],
) -> bytes:
    """Build a multi-page Type1 vector PDF with custom `(media_w, media_h)`, `/Rotate`, and `(x, y, text)` items."""
    num_pages = len(pages_spec)
    # Object IDs: 1=Catalog, 2=Pages, 3=Font, then per page: (4 + 2*i)=Page, (5 + 2*i)=Contents
    kids_refs = " ".join(f"{4 + 2 * i} 0 R" for i in range(num_pages))
    objs: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_refs}] /Count {num_pages} >>\nendobj\n".encode("ascii"),
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    for i, ((mw, mh), rot, items) in enumerate(pages_spec):
        page_id = 4 + 2 * i
        content_id = 5 + 2 * i
        cmds: list[str] = []
        for x, y, txt in items:
            esc = txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            cmds.append(f"BT /F1 14 Tf 1 0 0 1 {x:.1f} {y:.1f} Tm ({esc}) Tj ET")
        stream = "\n".join(cmds).encode("latin-1")
        rot_entry = f" /Rotate {int(rot)}" if rot else ""
        objs.append(
            (
                f"{page_id} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {mw} {mh}]{rot_entry} "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\n"
                f"endobj\n"
            ).encode("ascii")
        )
        objs.append(
            f"{content_id} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        )

    buf = BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return buf.getvalue()


def test_version_and_models_capabilities() -> None:
    assert __version__ == "0.7.0"
    settings = Settings(allow_anonymous=True)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        r = client.get("/v1/models")
        assert r.status_code == 200
        body = r.json()
        assert body["capabilities"] == ["zones_v1", "pages_v1", "dual_markdown"]


def test_zone_and_page_spec_validation_errors() -> None:
    assert parse_page_spec("1-3_7_10-11") == [1, 2, 3, 7, 10, 11]
    assert parse_page_spec("2-4, 6, 3-5", max_page=5) == [2, 3, 4, 5]

    box = parse_zone_box("0.0500_0.0900_0.9000_0.8100")
    assert box is not None
    assert box.resolve_pixel_bounds(1000, 2000, p_orig=1, mirror=True) == (50, 180, 950, 1800)
    # Mirrored on even page (0.20 + 0.70 -> eff_x = 0.10..0.80)
    asym = parse_zone_box("0.20_0.10_0.70_0.80")
    assert asym is not None
    assert asym.resolve_pixel_bounds(1000, 2000, p_orig=2, mirror=True) == (100, 200, 800, 1800)
    # Landscape foldout page in portrait book (expect_portrait=True) skips mirror, while all-landscape (expect_portrait=False) mirrors!
    assert asym.resolve_pixel_bounds(2000, 1000, p_orig=2, mirror=True, expect_portrait=True) == (400, 100, 1800, 900)
    assert asym.resolve_pixel_bounds(2000, 1000, p_orig=2, mirror=True, expect_portrait=False) == (200, 100, 1600, 900)

    settings = Settings(allow_anonymous=True)
    app = create_app(settings=settings)
    pdf_1p = _build_positioned_vector_pdf([((600, 800), 0, [(80, 400, "Hello")])])
    with TestClient(app) as client:
        assert client.post("/v1/ocr?pages=10-5", content=pdf_1p).status_code == 400
        assert client.post("/v1/ocr?pages=99-100", content=pdf_1p).status_code == 400
        assert client.post("/v1/ocr?z_main=-0.5_0.1_0.5_0.5", content=pdf_1p).status_code == 400
        assert client.post("/v1/ocr?z_main=0.1_0.1_0.0_0.5", content=pdf_1p).status_code == 400


async def test_vector_pdf_rotate_0_90_180_270_zones() -> None:
    """Verify `/Rotate` 0, 90, 180, and 270 map unrotated PDF text rects into exact upright visual zones."""
    mgr = OcrManager(Settings(idle_unload_seconds=0))

    # Build 4 pages that visually (after /Rotate) all have:
    # - Header near visual top (y_norm ~ 0.05)
    # - Main body in visual middle (y_norm ~ 0.50)
    # - Footer near visual bottom (y_norm ~ 0.94)
    #
    # Recall PDF UserSpace (ux = x, uy = mh - y) -> upright (rx, ry):
    # rot=0   on (600, 800) -> upright (600, 800): rx = x,       ry = 800 - y
    # rot=90  on (800, 600) -> upright (600, 800): rx = y,       ry = x
    # rot=180 on (600, 800) -> upright (600, 800): rx = 600 - x, ry = y
    # rot=270 on (800, 600) -> upright (600, 800): rx = 600 - y, ry = 800 - x
    pages_spec = [
        (
            (600, 800),
            0,
            [(120, 760, "HdrRotZero"), (120, 400, "BodyRotZero."), (120, 45, "NoteRotZero")],
        ),
        (
            (800, 600),
            90,
            [(40, 200, "HdrRotNinety"), (400, 200, "BodyRotNinety."), (755, 200, "NoteRotNinety")],
        ),
        (
            (600, 800),
            180,
            [(420, 40, "HdrRotOneEighty"), (420, 400, "BodyRotOneEighty."), (420, 755, "NoteRotOneEighty")],
        ),
        (
            (800, 600),
            270,
            [(720, 380, "HdrRot270"), (420, 380, "BodyRotTwoSeventy."), (18, 380, "NoteRot270")],
        ),
    ]
    pdf_bytes = _build_positioned_vector_pdf(pages_spec)
    app = create_app(settings=Settings(allow_anonymous=True), manager=mgr)

    with TestClient(app) as client:
        r = client.post(
            "/v1/ocr?format=json&z_header=0.02_0.01_0.96_0.14&z_main=0.02_0.16_0.96_0.70&z_footer=0.02_0.87_0.96_0.12",
            content=pdf_bytes,
            headers={"Content-Type": "application/pdf"},
        )
        assert r.status_code == 200, r.text
        data = r.json()
        zones = data["zones"]

        for token in ("BodyRotZero.", "BodyRotNinety.", "BodyRotOneEighty.", "BodyRotTwoSeventy."):
            assert token in zones["main"]["text"]
            assert token not in zones["header"]["text"]
            assert token not in zones["footer"]["text"]

        for h_tok in ("HdrRotZero", "HdrRotNinety", "HdrRotOneEighty", "HdrRot270"):
            assert h_tok in zones["header"]["text"]
            assert h_tok not in zones["main"]["text"]

        for f_tok in ("NoteRotZero", "NoteRotNinety", "NoteRotOneEighty", "NoteRot270"):
            assert f_tok in zones["footer"]["text"]
            assert f_tok not in zones["main"]["text"]

        pw = data["meta"]["width"]
        ph = data["meta"]["height"]
        for line in data["lines"]:
            rx, ry, rw, rh = line["rect"]
            assert 0 <= rx < pw and 0 <= ry < ph
            assert rx + rw <= pw and ry + rh <= ph


def test_pages_beyond_20_and_sliced_subpdf_page_map_mirror() -> None:
    """Verify `max_pdf_pages=20` applies to `len(selected_pages)` (not `len(doc)`), plus `page_map` + `mirror=1`."""
    # 1. 30-page vector PDF -> select pages 24-28 (len=5 <= 20, indices > 20)
    thirty_pages = [
        (
            (600, 800),
            0,
            [
                (80, 760, "Chapter Seven"),
                (200 if (p % 2 == 1) else 60, 420, f"MainContentP{p}."),
                (280, 40, str(p)),
            ],
        )
        for p in range(1, 31)
    ]
    full_pdf = _build_positioned_vector_pdf(thirty_pages)

    # Add gutter marginalia on page 2 (x=490, right side) and page 3 (x=40, left side)
    # Odd canonical main box is x=0.22..0.95 (width=0.73), so on even pages mirror=1 flips to x=0.05..0.78!
    spread_pages = [
        # Page 1 (odd): gutter note at x=30 (0.05), main at x=180 (0.30)
        ((600, 800), 0, [(30, 420, "GutterOddNoise"), (180, 420, "BodyPageOne."), (180, 760, "Unit Two")]),
        # Page 2 (even): main at x=90 (0.15), outer/gutter noise at x=510 (0.85)
        ((600, 800), 0, [(90, 420, "BodyPageTwo."), (510, 420, "GutterEvenNoise"), (90, 760, "Unit Two")]),
        # Page 3 (odd): gutter note at x=30 (0.05), main at x=180 (0.30)
        ((600, 800), 0, [(30, 420, "GutterThreeNoise"), (180, 420, "BodyPageThree."), (180, 760, "Unit Two")]),
    ]
    spread_pdf = _build_positioned_vector_pdf(spread_pages)

    # Slice original pages 2-3 into a 2-page sub-PDF (where sub-doc page 1 is original EVEN page 2!)
    src_doc = pdfium.PdfDocument(spread_pdf)
    sub_doc = pdfium.PdfDocument.new()
    try:
        sub_doc.import_pages(src_doc, pages=[1, 2])  # 0-based -> original pages 2 and 3
        sub_buf = BytesIO()
        sub_doc.save(sub_buf)
        sliced_pdf = sub_buf.getvalue()
    finally:
        sub_doc.close()
        src_doc.close()

    app = create_app(settings=Settings(allow_anonymous=True, max_pdf_pages=20))
    with TestClient(app) as client:
        # Select pages 24-28 of 30-page PDF
        r_high = client.post(
            "/v1/ocr?format=json&pages=24-28&z_main=0.05_0.15_0.90_0.70&z_header=0.05_0.02_0.90_0.10&z_footer=0.05_0.88_0.90_0.10",
            content=full_pdf,
            headers={"Content-Type": "application/pdf"},
        )
        assert r_high.status_code == 200, r_high.text
        d_high = r_high.json()
        assert d_high["meta"]["pages"] == 5
        for p in range(24, 29):
            assert f"MainContentP{p}." in d_high["zones"]["main"]["text"]
        assert "MainContentP1." not in d_high["zones"]["main"]["text"]
        assert d_high["zones"]["header"]["text"] == "[P24-28] Chapter Seven"
        # Bare page numbers 24..28 in footer filtered out cleanly
        assert d_high["zones"]["footer"]["text"] == ""

        # Upload sliced 2-page sub-PDF (orig pages 2-3) with page_map=2-3 & mirror=1
        r_sub = client.post(
            "/v1/ocr?format=json&page_map=2-3&z_main=0.22_0.15_0.73_0.70&z_header=0.05_0.02_0.90_0.10&mirror=1",
            content=sliced_pdf,
            headers={"Content-Type": "application/pdf"},
        )
        assert r_sub.status_code == 200, r_sub.text
        d_sub = r_sub.json()
        assert "BodyPageTwo." in d_sub["zones"]["main"]["text"]
        assert "BodyPageThree." in d_sub["zones"]["main"]["text"]
        assert "GutterEvenNoise" not in d_sub["zones"]["main"]["text"]
        assert "GutterThreeNoise" not in d_sub["zones"]["main"]["text"]
        assert d_sub["zones"]["header"]["text"] == "[P2-3] Unit Two"


def test_cross_page_stitching_header_dedup_and_footer_filtering() -> None:
    def _mk_line(txt: str, x: int, y: int, w: int, h: int = 24) -> LineResult:
        return LineResult(
            text=txt,
            score=0.99,
            box=[[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            rect=[x, y, w, h],
        )

    # 1. CJK mid-sentence wrap (P1 -> P2) + English hyphenated wrap (P2 -> P3) + non-consecutive gap (P3 -> P5)
    extracts = [
        PageZoneExtract(
            page_orig=1,
            main_text="第一段完整结束。\n传输控制协议在拥塞控制阶段采用慢启动算",
            main_lines=[
                _mk_line("第一段完整结束。", 40, 100, 420),
                _mk_line("传输控制协议在拥塞控制阶段采用慢启动算", 40, 150, 500),
            ],
            main_zone_width=520,
            header_text="1 第三章 传输层",
            footer_text="- 1 -",
        ),
        PageZoneExtract(
            page_orig=2,
            main_text="法以探测可用带宽。\nModern distributed consensus algo-",
            main_lines=[
                _mk_line("法以探测可用带宽。", 40, 100, 460),
                _mk_line("Modern distributed consensus algo-", 40, 150, 490),
            ],
            main_zone_width=520,
            header_text="第三章 传输层 2",
            footer_text="① 参见 RFC 9293 第 3.1 节\n第 2 页",
        ),
        PageZoneExtract(
            page_orig=3,
            main_text="rithms guarantee safety across replicas",
            main_lines=[
                _mk_line("rithms guarantee safety across replicas", 40, 100, 480),
            ],
            main_zone_width=520,
            header_text="第三章 传输层",
            footer_text="Page 3 of 120",
        ),
        # Non-consecutive jump to P5 -> MUST NOT stitch P3 into P5 even without punctuation on P3!
        PageZoneExtract(
            page_orig=5,
            main_text="and liveness under partial synchrony.",
            main_lines=[
                _mk_line("and liveness under partial synchrony.", 40, 100, 470),
            ],
            main_zone_width=520,
            header_text="Chapter 3",
            footer_text="xii",
        ),
    ]

    zones = assemble_zones_payload(extracts, include_markdown=True)
    main_txt = zones["main"]["text"]
    assert "采用慢启动算法以探测可用带宽。" in main_txt
    assert "consensus algorithms guarantee safety across replicas" in main_txt
    assert "replicas\n\nand liveness" in main_txt

    # Header dedup preserves "Chapter 3" while collapsing P1-3 "第三章 传输层"
    assert zones["header"]["text"] == "[P1-3] 第三章 传输层\n[P5] Chapter 3"
    assert zones["footer"]["text"] == "[P2] ① 参见 RFC 9293 第 3.1 节"
    # Plain-text merged.text stays free of Markdown `> ` and `---` syntax
    assert zones["merged"]["text"].startswith("[P1-3] 第三章 传输层\n[P5] Chapter 3\n\n")
    assert "> " not in zones["merged"]["text"]
    assert "---" not in zones["merged"]["text"]
    assert "\n\n[P2] ① 参见 RFC 9293 第 3.1 节" in zones["merged"]["text"]
    # Markdown merged.markdown uses blockquote headers and `---\n\n` thematic break
    assert zones["merged"]["markdown"].startswith("> 第三章 传输层（P1-3）\n> Chapter 3（P5）\n\n")
    assert "\n\n---\n\n[P2] ① 参见 RFC 9293 第 3.1 节" in zones["merged"]["markdown"]

    # Section-numbered header "3 传输层" across P3..P10 and "3 章 传输层" must NOT strip "3" on P3
    sec_headers = [(p, "3 传输层") for p in range(3, 11)]
    assert deduplicate_headers(sec_headers) == [("P3-10", "3 传输层")]
    assert deduplicate_headers([(3, "3 传输层")]) == [("P3", "3 传输层")]
    assert deduplicate_headers([(3, "3 章 传输层")]) == [("P3", "3 章 传输层")]
    assert deduplicate_headers([(4, "4  传输层"), (5, "传输层  5")]) == [("P4-5", "传输层")]

    # Short heading line at bottom of page (width < 0.72 * median) or indented next paragraph -> NO stitch
    non_stitch = [
        PageZoneExtract(
            page_orig=10,
            main_text="这是一整行宽度正常的主体段落文字内容用于计算中位行宽\n3.4 流量控制",
            main_lines=[
                _mk_line("这是一整行宽度正常的主体段落文字内容用于计算中位行宽", 40, 100, 500),
                _mk_line("3.4 流量控制", 40, 160, 140),
            ],
            main_zone_width=520,
        ),
        PageZoneExtract(
            page_orig=11,
            main_text="流量控制用于防止发送方淹没接收方缓冲区。",
            main_lines=[_mk_line("流量控制用于防止发送方淹没接收方缓冲区。", 40, 100, 480)],
            main_zone_width=520,
        ),
    ]
    ns_out = assemble_zones_payload(non_stitch, include_markdown=False)
    assert "3.4 流量控制\n\n流量控制用于" in ns_out["main"]["text"]
    # When header & footer are empty, merged equals clean stitched main without extra markers
    assert ns_out["merged"]["text"] == ns_out["main"]["text"]

    # Direct unit checks on bare page-number detector
    for bare in ("12", "- 12 -", "Page 7", "P. 19", "第 8 页", "iv", "3 / 40"):
        assert is_bare_page_number(bare) is True, bare
    for real_note in ("① 参见文献", "[1] Lamport 1998", "* 单位：毫秒", "Chapter 3"):
        assert is_bare_page_number(real_note) is False, real_note
    assert deduplicate_headers([(1, "Chapter 3"), (2, "Chapter 3")]) == [("P1-2", "Chapter 3")]
    assert filter_footers([(1, "1"), (2, "* 注：测试样本")]) == [(2, "* 注：测试样本")]


def test_crop_before_markdown_prevents_header_border_false_table(shared_real_manager: OcrManager) -> None:
    """Verify boxed header/footer grids outside `z_main` do NOT wrap plain prose in `z_main` into a pipe table."""
    has_cjk = find_cjk_font_path() is not None
    width, height = 800, 1000
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = load_test_font(size=34)

    # Draw explicit 3-cell bordered grid box in HEADER (y=20..100) and FOOTER (y=890..970)
    for y_top in (20, 890):
        for x in (40, 280, 520, 760):
            draw.line([(x, y_top), (x, y_top + 80)], fill=(0, 0, 0), width=3)
        for y in (y_top, y_top + 80):
            draw.line([(40, y), (760, y)], fill=(0, 0, 0), width=3)

    hdr_label = "页眉章节 Header 01" if has_cjk else "Header Sec 01"
    body_l1 = "正文第一行纯文本 Alpha 100" if has_cjk else "Plain Body Line One Alpha 100"
    body_l2 = "正文第二行纯文本 Beta 200" if has_cjk else "Plain Body Line Two Beta 200"
    ftr_label = "脚注说明 Footer 99" if has_cjk else "Footnote Info 99"

    draw.text((56, 38), hdr_label, fill=(0, 0, 0), font=font)
    draw.text((60, 340), body_l1, fill=(0, 0, 0), font=font)
    draw.text((60, 410), body_l2, fill=(0, 0, 0), font=font)
    draw.text((56, 908), ftr_label, fill=(0, 0, 0), font=font)

    buf = BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    app = create_app(settings=Settings(allow_anonymous=True), manager=shared_real_manager)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/ocr?format=json&include_markdown=1&page_map=4"
            "&z_header=0.03_0.01_0.94_0.12&z_main=0.04_0.20_0.92_0.62&z_footer=0.03_0.87_0.94_0.12",
            content=png_bytes,
            headers={"Content-Type": "image/png"},
        )
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        assert "markdown" in payload
        assert "zones" in payload

        main_md = payload["zones"]["main"]["markdown"]
        assert "100" in main_md
        assert "200" in main_md
        # Strictly plain prose in z_main — zero false pipe-table lines caused by header/footer boxes!
        assert "| --- |" not in main_md
        assert not main_md.strip().startswith("|")
        assert "[P4]" in payload["zones"]["header"]["text"]
        assert "[P4]" in payload["zones"]["footer"]["text"]


def test_ohp_v1_signed_zones_query_end_to_end_sdk() -> None:
    """Verify RFC-3986 unreserved `v0.6.0` query params pass real `OHP-v1` HMAC verification over TCP."""
    cfg = Settings()  # auth_mode == "builtin" (strict OHP-v1)
    app = create_app(settings=cfg)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started, "uvicorn test server failed to start"

        sdk = OcrClient("127.0.0.1", port)
        ping_res = sdk.ping()
        assert ping_res["ok"] is True
        assert "zones_v1" in ping_res["capabilities"]
        assert sdk.capabilities() == ["zones_v1", "pages_v1", "dual_markdown"]

        pdf_bytes = _build_positioned_vector_pdf(
            [
                ((600, 800), 0, [(80, 760, "SDK Header"), (80, 420, "SDK Body Page2."), (290, 40, "2")]),
            ]
        )
        res = sdk.recognize_bytes(
            pdf_bytes,
            mime="application/pdf",
            fmt="json",
            include_markdown=True,
            pages="1",
            page_map="2",
            z_main="0.0500_0.1500_0.9000_0.7000",
            z_header="0.0500_0.0200_0.9000_0.1000",
            z_footer="0.0500_0.8800_0.9000_0.1000",
            mirror=True,
        )
        assert isinstance(res, dict)
        assert res["text"] == "SDK Body Page2."
        assert res["zones"]["header"]["text"] == "[P2] SDK Header"
        assert res["zones"]["footer"]["text"] == ""
        assert "> SDK Header（P2）" in res["zones"]["merged"]["markdown"]
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        sock.close()


def test_scanned_pdf_zones_with_whole_page_auto_orient(shared_real_manager: OcrManager) -> None:
    """Verify scanned raster PDF runs single-pass whole-page auto-orient + zone partitioning without strip misfire."""
    width, height = 760, 1000
    font = load_test_font(size=36)

    pages: list[Image.Image] = []
    for p_idx, body_word in ((1, "ScanAlpha111."), (2, "ScanBeta222.")):
        img = Image.new("RGB", (width, height), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((80, 40), "ScanChapFive", fill=(0, 0, 0), font=font)
        draw.text((80, 440), body_word, fill=(0, 0, 0), font=font)
        draw.text((340, 920), str(p_idx), fill=(0, 0, 0), font=font)
        if p_idx == 2:
            # Rotate scanned page 2 by 90 degrees so whole-page OrientationDetector restores upright before zoning
            img = img.transpose(Image.Transpose.ROTATE_270)
        pages.append(img)

    pdf_buf = BytesIO()
    pages[0].save(pdf_buf, format="PDF", save_all=True, append_images=pages[1:], resolution=150.0)
    scanned_pdf = pdf_buf.getvalue()

    app = create_app(settings=Settings(allow_anonymous=True), manager=shared_real_manager)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/ocr?format=json&z_header=0.04_0.01_0.92_0.14&z_main=0.04_0.20_0.92_0.65&z_footer=0.04_0.86_0.92_0.13",
            content=scanned_pdf,
            headers={"Content-Type": "application/pdf"},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert "111" in data["zones"]["main"]["text"]
        assert "222" in data["zones"]["main"]["text"]
        assert "[P1-2]" in data["zones"]["header"]["text"] or "[P1]" in data["zones"]["header"]["text"]
        assert data["zones"]["footer"]["text"] == ""


def test_large_pt_pdf_scale_clamp_and_native_markdown_fastpath() -> None:
    """Verify huge point-size PDFs (`3000x4000 pt`) clamp scale <=3840px and pure prose skips ONNX load."""
    isolated_mgr = OcrManager(Settings(idle_unload_seconds=0))
    giant_pdf = _build_positioned_vector_pdf(
        [
            ((3000, 4000), 0, [(300, 3700, "GiantSlideHeader"), (300, 2000, "GiantSlideBodyText.")]),
        ]
    )
    app = create_app(settings=Settings(allow_anonymous=True), manager=isolated_mgr)
    with TestClient(app) as client:
        r = client.post(
            "/v1/ocr?format=json&include_markdown=1&z_header=0.05_0.02_0.90_0.12&z_main=0.05_0.20_0.90_0.70",
            content=giant_pdf,
            headers={"Content-Type": "application/pdf"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        # Clamped cleanly to <= 3840px instead of 4000 * 4.167 = 16667px OOM!
        assert body["meta"]["height"] <= 3840
        assert body["meta"]["width"] <= 2880
        assert "GiantSlideBodyText." in body["zones"]["main"]["markdown"]
        assert "[P1] GiantSlideHeader" == body["zones"]["header"]["text"]
        # Pure single-column vector prose fast-path loaded ZERO ONNX engines or table formatters!
        assert isolated_mgr.get_health().model_loaded is False
        assert isolated_mgr._table_formatter.is_loaded is False


def test_all_landscape_mirror_vs_portrait_foldout_and_empty_z_main_markdown() -> None:
    """Verify all-landscape PDFs mirror on even pages, foldouts in portrait books skip, and blank z_main returns ''."""
    # 1. All-landscape 2-page deck (1000x600): odd z_main x=0.30..0.95 -> even P2 mirrors to x=0.05..0.70
    landscape_deck = _build_positioned_vector_pdf(
        [
            ((1000, 600), 0, [(400, 300, "SlideOddKeep."), (80, 300, "OddMarginNoise")]),
            ((1000, 600), 0, [(200, 300, "SlideEvenKeep."), (850, 300, "EvenMarginNoise")]),
        ]
    )
    # 2. Portrait-majority book (2 portrait 600x800 + 1 landscape foldout on P2 1000x600):
    # P2 is a landscape foldout -> MUST NOT mirror x=0.30..0.95!
    mixed_foldout_book = _build_positioned_vector_pdf(
        [
            ((600, 800), 0, [(240, 400, "PortraitP1Keep.")]),
            ((1000, 600), 0, [(450, 300, "FoldoutP2Keep."), (120, 300, "FoldoutLeftNoise")]),
            ((600, 800), 0, [(240, 400, "PortraitP3Keep.")]),
        ]
    )
    # 3. PDF where z_header has text ("TopOnlyHeader") and z_main is completely blank -> ?format=markdown must be ""
    header_only_pdf = _build_positioned_vector_pdf(
        [
            ((600, 800), 0, [(100, 760, "TopOnlyHeader")]),
        ]
    )

    app = create_app(settings=Settings(allow_anonymous=True))
    with TestClient(app) as client:
        r_land = client.post(
            "/v1/ocr?format=json&z_main=0.30_0.15_0.65_0.70&mirror=1",
            content=landscape_deck,
            headers={"Content-Type": "application/pdf"},
        )
        assert r_land.status_code == 200
        land_txt = r_land.json()["zones"]["main"]["text"]
        assert "SlideOddKeep." in land_txt
        assert "SlideEvenKeep." in land_txt
        assert "OddMarginNoise" not in land_txt
        assert "EvenMarginNoise" not in land_txt

        r_fold = client.post(
            "/v1/ocr?format=json&z_main=0.30_0.15_0.65_0.70&mirror=1",
            content=mixed_foldout_book,
            headers={"Content-Type": "application/pdf"},
        )
        assert r_fold.status_code == 200
        fold_txt = r_fold.json()["zones"]["main"]["text"]
        assert "PortraitP1Keep." in fold_txt
        assert "FoldoutP2Keep." in fold_txt
        assert "PortraitP3Keep." in fold_txt
        assert "FoldoutLeftNoise" not in fold_txt

        r_empty_md = client.post(
            "/v1/ocr?format=markdown&z_header=0.05_0.01_0.90_0.12&z_main=0.05_0.20_0.90_0.65",
            content=header_only_pdf,
            headers={"Content-Type": "application/pdf"},
        )
        assert r_empty_md.status_code == 200
        assert r_empty_md.text == ""


def test_zones_hardening_unicode_digits_page_map_drift_roman_headers_and_stitching() -> None:
    # 1. Unicode superscripts, deeply nested JSON, and cumulative >5000 pages raise InvalidImageError (HTTP 400)
    for bad_pages in ("²", "1-²", "1-3000,3001-6000"):
        with pytest.raises(InvalidImageError):
            parse_page_spec(bad_pages)

    with pytest.raises(InvalidImageError):
        parse_zone_box("[" * 3000)

    pdf_1p = _build_positioned_vector_pdf([((600, 800), 0, [(80, 400, "Hello")])])
    with TestClient(create_app(settings=Settings(allow_anonymous=True))) as client:
        assert client.post("/v1/ocr?pages=%C2%B2", content=pdf_1p).status_code == 400

    # 2. page_map pairs before clamping out-of-range pages (no drift!)
    plan = ZonesRequestConfig(pages="1,5,3", page_map="101,105,103").resolve_pdf_page_plan(
        total_pages=4,
        max_pdf_pages=20,
    )
    assert plan == [(0, 101), (2, 103)]

    # 3. Canonical case-homogeneous Roman numerals preserve real technical/word headers
    for hdr in ("LLM", "LCD", "DVD", "ML", "CLI", "VIM", "Civil", "Civic", "Vivid"):
        assert is_bare_page_number(hdr) is False, hdr
    for roman in ("i", "iv", "xii", "XLII", "xcix", "- xiv -"):
        assert is_bare_page_number(roman) is True, roman
    assert deduplicate_headers([(1, "LLM"), (2, "LLM"), (3, "CLI")]) == [("P1-2", "LLM"), ("P3", "CLI")]

    # 4. Wide bottom headings and ellipsis "…" do NOT false-stitch across pages
    extracts = [
        PageZoneExtract(
            page_orig=1,
            main_text="第一段正文内容足够长以建立宽度基线。\n3.4 流量控制与拥塞避免机制详细分析",
            main_zone_width=400,
        ),
        PageZoneExtract(
            page_orig=2,
            main_text="本节介绍滑动窗口协议…",
            main_zone_width=400,
        ),
        PageZoneExtract(
            page_orig=3,
            main_text="后续说明继续展开。",
            main_zone_width=400,
        ),
    ]
    stitched = assemble_zones_payload(extracts)["main"]["text"]
    assert "3.4 流量控制与拥塞避免机制详细分析\n\n本节介绍滑动窗口协议…\n\n后续说明继续展开。" in stitched

    # 5. Reversed PDF CropBox normalizes cleanly in transform_pdf_rect_to_upright_px
    x1, y1, x2, y2, pw, ph = transform_pdf_rect_to_upright_px(
        (100.0, 200.0, 300.0, 400.0),
        (600.0, 800.0, 0.0, 0.0),
        rotation_deg=0,
        scale=1.0,
    )
    assert (pw, ph) == (600, 800)
    assert x1 == 100.0 and x2 == 300.0 and y1 == 400.0 and y2 == 600.0
