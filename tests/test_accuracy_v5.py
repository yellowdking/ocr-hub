"""Accuracy and v0.5.0 pipeline tests: CJK joining, skew grouping, dark mode, auto-orient, slicing, hybrid PDF, table Markdown, and accurate cascade."""

from __future__ import annotations

import math
import re
from collections import Counter
from difflib import SequenceMatcher
from io import BytesIO
from unittest.mock import patch

import cv2
import numpy as np
from conftest import (
    find_cjk_font_path,
    load_test_font,
    make_mixed_pdf_bytes,
    make_text_image_bytes,
    make_vector_pdf_bytes,
    render_text_image,
)
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from ocr_hub.app import create_app
from ocr_hub.config import Settings
from ocr_hub.manager import OcrManager
from ocr_hub.orientation import _softmax, map_upright_box_to_original
from ocr_hub.preprocess import group_visual_lines, prepare_pil_image, sort_lines_reading_order
from ocr_hub.schemas import LineResult
from ocr_hub.table_markdown import (
    LayoutTableFormatter,
    _match_cells_and_build_html,
    html_table_to_markdown,
)


def _make_box_line(
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    angle_rad: float = 0.0,
) -> LineResult:
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    rot_box = [
        [
            round(px * cos_a - py * sin_a, 2),
            round(px * sin_a + py * cos_a, 2),
        ]
        for px, py in corners
    ]
    xs = [pt[0] for pt in rot_box]
    ys = [pt[1] for pt in rot_box]
    x_min = max(0, math.floor(min(xs)))
    y_min = max(0, math.floor(min(ys)))
    x_max = max(x_min + 1, math.ceil(max(xs)))
    y_max = max(y_min + 1, math.ceil(max(ys)))
    return LineResult(
        text=text,
        score=0.96,
        box=rot_box,
        rect=[x_min, y_min, x_max - x_min, y_max - y_min],
    )


def _make_bordered_table_bytes(rows: list[list[str]], *, font_size: int = 34) -> bytes:
    col_w = 260
    row_h = 84
    margin = 40
    cols = len(rows[0])
    width = margin * 2 + cols * col_w
    height = margin * 2 + len(rows) * row_h

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = load_test_font(size=font_size)

    for r_idx in range(len(rows) + 1):
        y = margin + r_idx * row_h
        draw.line([(margin, y), (width - margin, y)], fill=(20, 20, 20), width=3)
    for c_idx in range(cols + 1):
        x = margin + c_idx * col_w
        draw.line([(x, margin), (x, height - margin)], fill=(20, 20, 20), width=3)

    for r_idx, row in enumerate(rows):
        for c_idx, cell in enumerate(row):
            cx = margin + c_idx * col_w + 24
            cy = margin + r_idx * row_h + 22
            draw.text((cx, cy), cell, fill=(0, 0, 0), font=font)

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_cjk_aware_joining_and_skew_projected_grouping() -> None:
    # 1. CJK segments in same row join without bogus spaces; wide gaps get double space; English preserves single spaces
    cjk_row = [
        _make_box_line("请在", x=20, y=20, w=50, h=24),
        _make_box_line("2026年12月15日", x=76, y=20, w=150, h=24),
        _make_box_line("前完成", x=232, y=20, w=72, h=24),
    ]
    _, joined_cjk = sort_lines_reading_order(cjk_row)
    assert joined_cjk == "请在2026年12月15日前完成"

    en_row = [
        _make_box_line("Hello", x=20, y=20, w=60, h=24),
        _make_box_line("World", x=92, y=20, w=65, h=24),
        _make_box_line("2026", x=169, y=20, w=50, h=24),
    ]
    _, joined_en = sort_lines_reading_order(en_row)
    assert joined_en == "Hello World 2026"

    wide_gap_row = [
        _make_box_line("左栏", x=20, y=20, w=50, h=24),
        _make_box_line("右栏", x=140, y=20, w=50, h=24),  # gap=70 >= 1.8 * 24
    ]
    _, joined_wide = sort_lines_reading_order(wide_gap_row)
    assert joined_wide == "左栏  右栏"

    # 2. Skew-projected grouping: 8-degree tilted 4-row x 2-column table stays grouped into 4 rows
    theta = math.radians(8.0)
    tilted_lines: list[LineResult] = []
    for row_idx in range(4):
        y_base = 100.0 + row_idx * 80.0
        tilted_lines.append(_make_box_line(f"L{row_idx + 1}", x=80.0, y=y_base, w=220.0, h=24.0, angle_rad=theta))
        tilted_lines.append(_make_box_line(f"R{row_idx + 1}", x=920.0, y=y_base, w=220.0, h=24.0, angle_rad=theta))

    grouped = group_visual_lines(list(reversed(tilted_lines)))
    assert len(grouped) == 4
    assert [[seg.text for seg in row] for row in grouped] == [
        ["L1", "R1"],
        ["L2", "R2"],
        ["L3", "R3"],
        ["L4", "R4"],
    ]


async def test_dark_mode_ui_screenshot_auto_inversion_and_ocr(shared_real_manager: OcrManager) -> None:
    has_cjk = find_cjk_font_path() is not None
    lines = ["暗黑模式 DarkMode 2026", "界面文字 Contrast 8080"] if has_cjk else ["DarkMode UI 2026", "Contrast Ready 8080"]
    dark_pil = render_text_image(
        lines,
        width=820,
        height=240,
        bg=(30, 34, 42),  # #1e222a
        fg=(235, 240, 248),
        font_size=42,
    )
    prepared = prepare_pil_image(dark_pil, preprocess=True)
    # After auto-inversion, dark #1e222a background becomes light (>180)
    assert float(np.median(prepared.image)) > 180.0

    buf = BytesIO()
    dark_pil.save(buf, format="PNG")
    resp = await shared_real_manager.recognize_bytes(buf.getvalue())
    assert "DarkMode" in resp.text
    assert "2026" in resp.text
    assert "8080" in resp.text
    if has_cjk:
        assert "暗黑模式" in resp.text
        assert "界面文字" in resp.text


async def test_whole_page_rotated_90_180_270_ocr_and_bounds(shared_real_manager: OcrManager) -> None:
    has_cjk = find_cjk_font_path() is not None
    src_lines = (
        [
            "第一行 Alpha 101",
            "第二行 Beta 202",
            "第三行 Gamma 303",
            "第四行 Delta 404",
        ]
        if has_cjk
        else [
            "LineOne Alpha 101",
            "LineTwo Beta 202",
            "LineThree Gamma 303",
            "LineFour Delta 404",
        ]
    )
    upright_img = render_text_image(src_lines, width=820, height=380, font_size=42)
    expected_joined = "\n".join(src_lines)
    expected_compact = re.sub(r"\s+", "", expected_joined)

    rotations = [
        ("90_cw", Image.Transpose.ROTATE_270),
        ("180", Image.Transpose.ROTATE_180),
        ("270_cw", Image.Transpose.ROTATE_90),
    ]
    for label, transpose_op in rotations:
        rot_img = upright_img.transpose(transpose_op)
        rot_w, rot_h = rot_img.size
        buf = BytesIO()
        rot_img.save(buf, format="PNG")

        resp = await shared_real_manager.recognize_bytes(buf.getvalue())
        assert resp.meta.width == rot_w, label
        assert resp.meta.height == rot_h, label

        got_compact = re.sub(r"\s+", "", resp.text)
        ratio = SequenceMatcher(None, expected_compact, got_compact).ratio()
        assert ratio >= 0.95, f"{label} similarity {ratio:.3f} < 0.95; got={resp.text!r}"

        # Upright reading order preserved
        p1 = resp.text.find("101")
        p2 = resp.text.find("202")
        p3 = resp.text.find("303")
        p4 = resp.text.find("404")
        assert 0 <= p1 < p2 < p3 < p4, f"{label} reading order broken: {resp.text!r}"

        # Mapped boxes and rects strictly inside rotated (rot_w, rot_h) bounds
        for line in resp.lines:
            for px, py in line.box:
                assert 0.0 <= px <= float(rot_w), (label, line.box, rot_w)
                assert 0.0 <= py <= float(rot_h), (label, line.box, rot_h)
            rx, ry, rw, rh = line.rect
            assert rx >= 0 and ry >= 0
            assert rw > 0 and rh > 0
            assert rx + rw <= rot_w
            assert ry + rh <= rot_h


async def test_long_vertical_screenshot_slicing_without_seam_duplicates(
    shared_real_manager: OcrManager,
) -> None:
    has_cjk = find_cjk_font_path() is not None
    num_lines = 36
    width, height = 900, 5200
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = load_test_font(size=36)

    for idx in range(1, num_lines + 1):
        y = 50 + (idx - 1) * 140
        text = f"第{idx:02d}行 长图测试 SliceTag{idx:02d}" if has_cjk else f"Row{idx:02d} SliceTag{idx:02d}"
        draw.text((48, y), text, fill=(0, 0, 0), font=font)

    buf = BytesIO()
    img.save(buf, format="PNG")

    resp = await shared_real_manager.recognize_bytes(buf.getvalue())
    assert resp.meta.width == width
    assert resp.meta.height == height

    found_tokens = re.findall(r"SliceTag(\d{2})", resp.text)
    counts = Counter(found_tokens)
    unique_found = set(counts)

    # Full top-to-bottom coverage including slice boundary regions (~14-15 and ~27-28)
    assert len(unique_found) >= 34, f"Recognized only {len(unique_found)}/36 items: {sorted(unique_found)}"
    for must_have in ("01", "14", "15", "27", "28", "36"):
        assert must_have in unique_found, f"Missing item {must_have} in long slice output"
    # Seam deduplication: no duplicate SliceTagXX entries
    duplicates = {k: v for k, v in counts.items() if v > 1}
    assert not duplicates, f"Duplicate seam lines detected: {duplicates}"


async def test_hybrid_pdf_native_vector_and_scanned_fallback(shared_real_manager: OcrManager) -> None:
    # 1. Pure digital vector PDF: fast native text extraction without invoking ONNX OCR
    vec_lines = [
        "Native Vector Alpha 1001",
        "Digital Text Beta 2002",
        "Fast Path Gamma 3003",
    ]
    vec_pdf = make_vector_pdf_bytes(vec_lines)
    isolated_mgr = OcrManager(Settings(idle_unload_seconds=0))
    vec_resp = await isolated_mgr.recognize_bytes(vec_pdf)
    assert vec_resp.meta.pages == 1
    assert isolated_mgr.get_health().model_loaded is False
    for expected in vec_lines:
        assert expected in vec_resp.text
    for line in vec_resp.lines:
        rx, ry, rw, rh = line.rect
        assert rx >= 0 and ry >= 0
        assert rx + rw <= vec_resp.meta.width
        assert ry + rh <= vec_resp.meta.height

    # 2. Mixed 2-page PDF: page 1 vector native text + page 2 raster scan fallback (300 DPI)
    has_cjk = find_cjk_font_path() is not None
    p2_text = "扫描页 ScanTwo 4004" if has_cjk else "ScannedPage Two 4004"
    mixed_pdf = make_mixed_pdf_bytes(
        ["Vector PageOne 1111", "Native Layer 2222"],
        [[p2_text]],
    )
    mixed_resp = await shared_real_manager.recognize_bytes(mixed_pdf)
    assert mixed_resp.meta.pages == 2
    assert "1111" in mixed_resp.text
    assert "2222" in mixed_resp.text
    assert "4004" in mixed_resp.text
    if has_cjk:
        assert "扫描页" in mixed_resp.text
    assert {line.page for line in mixed_resp.lines} == {1, 2}


def test_bordered_table_markdown_endpoint(shared_real_manager: OcrManager) -> None:
    has_cjk = find_cjk_font_path() is not None
    rows = (
        [
            ["姓名", "部门", "城市"],
            ["张三", "研发", "北京"],
            ["李四", "测试", "上海"],
        ]
        if has_cjk
        else [
            ["Name", "Team", "City"],
            ["Alice", "Core", "Beijing"],
            ["Bob", "Test", "Shanghai"],
        ]
    )
    table_bytes = _make_bordered_table_bytes(rows)
    app = create_app(settings=Settings(allow_anonymous=True), manager=shared_real_manager)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/ocr?format=markdown",
            files={"file": ("table.png", table_bytes, "image/png")},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/markdown")
        md = resp.text
        pipe_lines = [ln for ln in md.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
        assert len(pipe_lines) >= 4, f"Expected markdown pipe table, got:\n{md}"
        assert any("---" in ln for ln in pipe_lines), f"Missing markdown table separator:\n{md}"
        for expected_row in rows:
            for cell in expected_row:
                assert cell in md, f"Missing cell {cell!r} in markdown:\n{md}"


async def test_accurate_tier_smart_cascade_smoke(shared_real_manager: OcrManager) -> None:
    has_cjk = find_cjk_font_path() is not None
    lines = [
        (f"高精度第{i:02d}行 Cascade {100 + i}" if has_cjk else f"AccurateLine{i:02d} Cascade {100 + i}")
        for i in range(1, 13)
    ]
    img_bytes = make_text_image_bytes(lines, width=860, height=780, font_size=36)
    resp = await shared_real_manager.recognize_bytes(img_bytes, model="accurate")
    assert resp.meta.model == "accurate"
    assert resp.meta.elapsed_ms < 60000.0
    for i in range(1, 13):
        assert str(100 + i) in resp.text
    if has_cjk:
        assert "高精度第01行" in resp.text
        assert "高精度第12行" in resp.text


def test_orientation_guards_and_rotated_chinese_accuracy(shared_real_manager: OcrManager) -> None:
    det = shared_real_manager._orientation
    det.ensure_loaded()

    # Fast-return on second ensure_loaded() does not re-hash model from disk
    with patch("ocr_hub.orientation.ensure_wheel_model", side_effect=AssertionError("should not re-hash")):
        p = det.ensure_loaded()
        assert p.is_file()

    # Guard checks: 2D gray, 4-ch BGRA, tall h/w > 5, wide w/h > 5
    for arr in (
        np.zeros((200, 200), dtype=np.uint8),
        np.zeros((200, 200, 4), dtype=np.uint8),
        np.zeros((600, 100, 3), dtype=np.uint8),
        np.zeros((100, 600, 3), dtype=np.uint8),
    ):
        out, angle = det.detect_and_orient(arr)
        assert angle == 0
        assert out is arr

    # _softmax NaN/Inf guard & map_upright_box_to_original edge clamping
    sm = _softmax(np.array([[1.0, np.nan, np.inf, -np.inf]], dtype=np.float32))
    assert bool(np.all(np.isfinite(sm)))
    _, rect = map_upright_box_to_original([[100.0, 80.0]] * 4, 0, 100, 80)
    assert rect == [99, 79, 1, 1]

    # Empirically verify 0/90/180/270 orientation accuracy on synthetic Chinese text image
    has_cjk = find_cjk_font_path() is not None
    lines = (
        ["第一行 中文方向测试 101", "第二行 文档识别验证 202", "第三行 精度基准测试 303", "第四行 自动旋转检测 404"]
        if has_cjk
        else ["First Line Orientation 101", "Second Line Verify 202", "Third Line Test 303", "Fourth Line Check 404"]
    )
    upright = render_text_image(lines, width=820, height=380, font_size=42)
    for transpose_op, expected_angle in (
        (None, 0),
        (Image.Transpose.ROTATE_270, 270),
        (Image.Transpose.ROTATE_180, 180),
        (Image.Transpose.ROTATE_90, 90),
    ):
        test_img = upright if transpose_op is None else upright.transpose(transpose_op)
        bgr = cv2.cvtColor(np.asarray(test_img), cv2.COLOR_RGB2BGR)
        _, angle = det.detect_and_orient(bgr)
        assert angle == expected_angle


def test_html_table_to_markdown_escaping_and_hardening() -> None:
    # 1. HTML escaping prevents < and & from corrupting cells or shifting columns
    tokens = ["<tr>", "<td></td>", "<td></td>", "</tr>", "<tr>", "<td></td>", "<td></td>", "</tr>"]
    bboxes = np.array(
        [
            [0, 0, 100, 40],
            [110, 0, 210, 40],
            [0, 50, 100, 90],
            [110, 50, 210, 90],
        ],
        dtype=np.float32,
    )
    ocr_lines = [
        _make_box_line("Expr", 5, 5, 80, 25),
        _make_box_line("Flag", 115, 5, 80, 25),
        _make_box_line("a<b & c", 5, 55, 80, 25),
        _make_box_line("&copy;", 115, 55, 80, 25),
    ]
    ocr_boxes = [[ln.rect[0], ln.rect[1], ln.rect[0] + ln.rect[2], ln.rect[1] + ln.rect[3]] for ln in ocr_lines]
    built_html = _match_cells_and_build_html(tokens, bboxes, ocr_boxes, ocr_lines)
    md, n_cells = html_table_to_markdown(built_html)
    assert n_cells == 4
    assert "| a<b & c | &copy; |" in md

    # 2. Unclosed <td> cells
    md_unclosed, cnt_unclosed = html_table_to_markdown("<table><tr><td>A<td>B</tr><tr><td>C<td>D</tr></table>")
    assert cnt_unclosed == 4
    assert md_unclosed == "| A | B |\n| --- | --- |\n| C | D |"

    # 3. <th>-only table
    md_th, cnt_th = html_table_to_markdown("<table><tr><th>Col1</th><th>Col2</th></tr></table>")
    assert cnt_th == 2
    assert md_th == "| Col1 | Col2 |\n| --- | --- |"

    # 4. Extreme colspan/rowspan capped cleanly & overhanging blank rows trimmed
    md_cap, cnt_cap = html_table_to_markdown(
        '<table><tr><td colspan="50000" rowspan="50000">Big</td><td>Right</td></tr></table>'
    )
    assert cnt_cap == 65  # 1 row * (64 + 1) cols after trimming overhanging blank rows
    assert "| Big |" in md_cap and "| Right |" in md_cap


def test_whole_page_table_fallback_preserves_headings_and_dark_mode_table(
    shared_real_manager: OcrManager,
) -> None:
    fmt: LayoutTableFormatter = shared_real_manager._table_formatter
    fmt.ensure_loaded()

    # Fast-return on second ensure_loaded()
    with patch("ocr_hub.table_markdown.ensure_model_from_url", side_effect=AssertionError("should not re-hash")):
        lp, tp = fmt.ensure_loaded()
        assert lp.is_file() and tp.is_file()

    # Build page with heading above, bordered 2x2 table in middle, paragraph below
    font = load_test_font(size=32)
    img = Image.new("RGB", (700, 620), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((40, 30), "Report Summary Header", fill=(0, 0, 0), font=font)
    for y in (160, 250, 340):
        draw.line([(60, y), (620, y)], fill=(0, 0, 0), width=3)
    for x in (60, 340, 620):
        draw.line([(x, 160), (x, 340)], fill=(0, 0, 0), width=3)
    draw.text((80, 185), "Key", fill=(0, 0, 0), font=font)
    draw.text((360, 185), "Val", fill=(0, 0, 0), font=font)
    draw.text((80, 275), "Alpha", fill=(0, 0, 0), font=font)
    draw.text((360, 275), "123", fill=(0, 0, 0), font=font)
    draw.text((40, 480), "Footer Note Below Table.", fill=(0, 0, 0), font=font)
    bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

    lines = [
        _make_box_line("Report Summary Header", 40, 30, 340, 40),
        _make_box_line("Key", 80, 185, 80, 40),
        _make_box_line("Val", 360, 185, 80, 40),
        _make_box_line("Alpha", 80, 275, 100, 40),
        _make_box_line("123", 360, 275, 80, 40),
        _make_box_line("Footer Note Below Table.", 40, 480, 360, 40),
    ]

    # Force whole-page grid fallback by returning [] from _detect_layout
    with patch.object(fmt, "_detect_layout", return_value=[]):
        md_out = fmt.format_page(bgr, lines)
    assert "Report Summary Header" in md_out
    assert "Footer Note Below Table." in md_out
    assert "| Key | Val |" in md_out or "| Alpha | 123 |" in md_out

    # Dark-mode bordered table auto-inverted inside format_page
    dark_bgr = 255 - bgr
    md_dark = fmt.format_page(dark_bgr, lines)
    assert "| --- |" in md_dark
    assert "Alpha" in md_dark and "123" in md_dark
