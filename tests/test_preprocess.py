"""Unit tests for image decoding, RGBA compositing, ROI mapping, scaling, and reading order."""

from __future__ import annotations

import warnings
from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ocr_hub.preprocess import (
    DEFAULT_PADDING_PX,
    InvalidImageError,
    PreparedImage,
    decode_image_bytes,
    group_visual_lines,
    prepare_image,
    prepare_pil_image,
    sniff_supported_magic,
    sort_lines_reading_order,
    sort_reading_order,
    validate_and_crop_roi,
)
from ocr_hub.schemas import LineResult


def _encode_pil(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_decode_corrupt_and_empty_bytes() -> None:
    with pytest.raises(InvalidImageError):
        decode_image_bytes(b"")
    with pytest.raises(InvalidImageError):
        decode_image_bytes(b"not-an-image-at-all")


def test_magic_byte_prefilter() -> None:
    img = Image.new("RGB", (16, 16), (255, 255, 255))
    for fmt in ("PNG", "JPEG", "WEBP", "BMP", "GIF", "TIFF"):
        assert sniff_supported_magic(_encode_pil(img, fmt=fmt)) is True
    assert sniff_supported_magic(b"%PDF-1.7\n...") is True
    assert sniff_supported_magic(b"") is False
    assert sniff_supported_magic(b"<html>not an image</html>") is False
    assert sniff_supported_magic(b"\x00\x01\x02\x03\x04\x05\x06\x07") is False


def test_rgba_transparent_composited_onto_white() -> None:
    rgba = Image.new("RGBA", (40, 30), (0, 0, 0, 0))
    rgba.putpixel((5, 5), (10, 20, 30, 255))
    decoded = decode_image_bytes(_encode_pil(rgba))
    assert decoded.mode == "RGB"
    assert decoded.getpixel((0, 0)) == (255, 255, 255)
    assert decoded.getpixel((5, 5)) == (10, 20, 30)


def test_dark_mode_light_strokes_on_transparent_auto_inverted() -> None:
    rgba = Image.new("RGBA", (60, 40), (0, 0, 0, 0))
    for x in range(10, 30):
        rgba.putpixel((x, 15), (245, 248, 246, 255))
    decoded = decode_image_bytes(_encode_pil(rgba))
    assert decoded.mode == "RGB"
    # Background becomes white and bright stroke becomes dark for high-contrast OCR
    assert decoded.getpixel((0, 0)) == (255, 255, 255)
    r, g, b = decoded.getpixel((15, 15))
    assert max(r, g, b) < 20


def test_palette_and_grayscale_conversion() -> None:
    gray = Image.new("L", (32, 32), 128)
    decoded = decode_image_bytes(_encode_pil(gray))
    assert decoded.mode == "RGB"
    assert decoded.getpixel((10, 10)) == (128, 128, 128)


def test_validate_and_crop_roi_errors() -> None:
    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    for bad_roi in (
        [-1, 0, 50, 50],
        [0, -5, 50, 50],
        [10, 10, 0, 20],
        [10, 10, 20, -3],
        [200, 10, 20, 20],
        [10, 100, 20, 20],
        [10, 20, 30],
        [True, 0, 20, 20],
    ):
        with pytest.raises(InvalidImageError):
            validate_and_crop_roi(bgr, bad_roi)  # type: ignore[arg-type]


def test_roi_crop_and_inverse_box_mapping() -> None:
    img = Image.new("RGB", (400, 300), (255, 255, 255))
    prepared = prepare_pil_image(img, roi=[100, 80, 150, 60], preprocess=True)
    assert prepared.crop_x == 100
    assert prepared.crop_y == 80
    assert prepared.pad_left == DEFAULT_PADDING_PX
    assert prepared.pad_top == DEFAULT_PADDING_PX

    pad = DEFAULT_PADDING_PX
    raw_box = [
        [pad + 10.0, pad + 5.0],
        [pad + 60.0, pad + 5.0],
        [pad + 60.0, pad + 25.0],
        [pad + 10.0, pad + 25.0],
    ]
    mapped_box, rect = prepared.map_box(raw_box)
    assert mapped_box[0] == [110.0, 85.0]
    assert mapped_box[2] == [160.0, 105.0]
    assert rect == [110, 85, 50, 20]


def test_small_image_upscale_and_map_back() -> None:
    small = Image.new("RGB", (120, 24), (255, 255, 255))
    prepared = prepare_image(_encode_pil(small), preprocess=True)
    assert prepared.scale_y == pytest.approx(2.0)
    assert prepared.scale_x == pytest.approx(2.0)
    expected_h = 24 * 2 + 2 * DEFAULT_PADDING_PX
    expected_w = 120 * 2 + 2 * DEFAULT_PADDING_PX
    assert prepared.image.shape[:2] == (expected_h, expected_w)

    pad = DEFAULT_PADDING_PX
    raw_box = [
        [pad + 20.0, pad + 4.0],
        [pad + 100.0, pad + 4.0],
        [pad + 100.0, pad + 40.0],
        [pad + 20.0, pad + 40.0],
    ]
    mapped_box, rect = prepared.map_box(raw_box)
    assert mapped_box[0] == [10.0, 2.0]
    assert mapped_box[2] == [50.0, 20.0]
    assert rect == [10, 2, 40, 18]


def test_oversized_image_downscale_and_no_preprocess_mode() -> None:
    large = Image.new("RGB", (1000, 500), (255, 255, 255))
    prep = prepare_pil_image(large, preprocess=True, max_image_side=500)
    assert prep.scale_x == pytest.approx(0.468)
    assert prep.scale_y == pytest.approx(0.468)
    assert max(prep.image.shape[:2]) <= 500

    raw_prep = prepare_pil_image(large, preprocess=False, max_image_side=500)
    assert raw_prep.pad_left == 0
    assert raw_prep.pad_top == 0
    assert raw_prep.scale_x == 1.0
    assert raw_prep.image.shape[:2] == (500, 1000)


def _make_line(text: str, x: float, y: float, w: float = 60.0, h: float = 24.0) -> LineResult:
    return LineResult(
        text=text,
        score=0.95,
        box=[[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
        rect=[int(x), int(y), int(w), int(h)],
    )


def test_reading_order_sorting_and_line_grouping() -> None:
    shuffled = [
        _make_line("Row2-Right", x=200, y=100),
        _make_line("Row1-Right", x=180, y=22),
        _make_line("Row2-Left", x=20, y=102),
        _make_line("Row1-Left", x=20, y=20),
    ]
    ordered = sort_reading_order(shuffled)
    assert [item.text for item in ordered] == [
        "Row1-Left",
        "Row1-Right",
        "Row2-Left",
        "Row2-Right",
    ]

    ordered2, joined = sort_lines_reading_order(shuffled)
    assert [item.text for item in ordered2] == [
        "Row1-Left",
        "Row1-Right",
        "Row2-Left",
        "Row2-Right",
    ]
    assert joined == "Row1-Left  Row1-Right\nRow2-Left  Row2-Right"


def test_decode_rejects_oversized_extreme_aspect_and_bomb_warning() -> None:
    # > 36 MP image (e.g. 7000x6000 = 42 MP) rejected before raw_img.load()
    over_mp = Image.new("1", (7000, 6000), 1)
    with pytest.raises(InvalidImageError, match="图像尺寸过大"):
        decode_image_bytes(_encode_pil(over_mp, fmt="PNG"))

    # Extreme aspect ratio > 32768 px (e.g. 1x40000) rejected
    thin_strip = Image.new("L", (1, 40000), 255)
    with pytest.raises(InvalidImageError, match="图像尺寸过大"):
        decode_image_bytes(_encode_pil(thin_strip, fmt="PNG"))

    # DecompressionBombWarning promoted to error (-Werror) must raise InvalidImageError
    huge = Image.new("1", (10000, 10000), 1)
    huge_bytes = _encode_pil(huge, fmt="PNG")
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with pytest.raises(InvalidImageError):
            decode_image_bytes(huge_bytes)


def test_light_mode_rgba_window_with_shadow_not_inverted() -> None:
    # 800x500 transparent canvas with centered 560x350 white dialog (~49% opaque) + black text
    rgba = Image.new("RGBA", (800, 500), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    draw.rectangle([120, 75, 680, 425], fill=(255, 255, 255, 255))
    draw.rectangle([160, 120, 420, 160], fill=(20, 20, 20, 255))

    decoded = decode_image_bytes(_encode_pil(rgba, fmt="PNG"))
    assert decoded.getpixel((400, 300)) == (255, 255, 255)
    assert max(decoded.getpixel((200, 140))) < 40

    # Even smaller dialog (<45% opaque) with dark ink must NOT invert
    small_dlg = Image.new("RGBA", (800, 500), (0, 0, 0, 0))
    draw2 = ImageDraw.Draw(small_dlg)
    draw2.rectangle([250, 150, 550, 350], fill=(255, 255, 255, 255))  # 300x200 = 15% opaque
    draw2.rectangle([280, 180, 460, 220], fill=(15, 15, 15, 255))
    decoded2 = decode_image_bytes(_encode_pil(small_dlg, fmt="PNG"))
    assert decoded2.getpixel((400, 280)) == (255, 255, 255)
    assert max(decoded2.getpixel((320, 200))) < 40


def test_16bit_png_with_trns_and_float32_tiff_inf_nan() -> None:
    # 16-bit grayscale PNG with tRNS chunk (transparency=65535) and dark text (4000)
    arr16 = np.full((64, 128), 65535, dtype=np.uint16)
    arr16[16:48, 24:104] = 4000
    img16 = Image.fromarray(arr16)
    buf16 = BytesIO()
    img16.save(buf16, format="PNG", transparency=65535)
    decoded16 = decode_image_bytes(buf16.getvalue())
    assert decoded16.getpixel((5, 5)) == (255, 255, 255)
    assert max(decoded16.getpixel((50, 32))) < 30

    # Float32 TIFF in [0.0, 1.0] with +Inf, -Inf, and NaN
    arr_f = np.ones((40, 80), dtype=np.float32)
    arr_f[10:20, 10:30] = 0.0
    arr_f[0, 0] = np.nan
    arr_f[0, 1] = np.inf
    arr_f[0, 2] = -np.inf
    img_f = Image.fromarray(arr_f, mode="F")
    buf_f = BytesIO()
    img_f.save(buf_f, format="TIFF")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        decoded_f = decode_image_bytes(buf_f.getvalue())
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert decoded_f.getpixel((60, 20)) == (255, 255, 255)
    assert decoded_f.getpixel((15, 15)) == (0, 0, 0)
    assert decoded_f.getpixel((0, 0)) == (255, 255, 255)
    assert decoded_f.getpixel((1, 0)) == (255, 255, 255)
    assert decoded_f.getpixel((2, 0)) == (0, 0, 0)


def test_roi_empty_array_and_map_box_clamping_and_polygon_fallback() -> None:
    with pytest.raises(InvalidImageError):
        validate_and_crop_roi(np.zeros((0, 10, 3), dtype=np.uint8), None)

    prep = PreparedImage(
        image=np.zeros((20, 20, 3), dtype=np.uint8),
        orig_width=100,
        orig_height=80,
        crop_x=0,
        crop_y=0,
        crop_width=100,
        crop_height=80,
        scale_x=1.0,
        scale_y=1.0,
        pad_top=0,
        pad_left=0,
    )
    # Border-clamped sub-pixel box yields 0 <= rx < orig_w and rw >= 1, rh >= 1
    _, rect_edge = prep.map_box([[100.0, 80.0], [100.0, 80.0], [100.0, 80.0], [100.0, 80.0]])
    assert rect_edge == [99, 79, 1, 1]

    # Non-4-point polygon falls back gracefully without ValueError
    mapped_poly, rect_poly = prep.map_box([[10, 10], [30, 10], [35, 20], [30, 30], [10, 30], [5, 20]])
    assert len(mapped_poly) == 4
    assert rect_poly == [5, 10, 30, 20]


def test_group_visual_lines_does_not_merge_rows_via_tall_stamp() -> None:
    lines = [
        _make_line("Stamp", x=10, y=15, w=50, h=110),
        _make_line("Row1", x=80, y=20, w=80, h=20),
        _make_line("Row2", x=80, y=90, w=80, h=20),
    ]
    grouped = group_visual_lines(lines)
    texts_per_row = [[seg.text for seg in row] for row in grouped]
    assert len(texts_per_row) == 3
    assert ["Row1"] in texts_per_row
    assert ["Row2"] in texts_per_row
    assert texts_per_row.index(["Row1"]) < texts_per_row.index(["Row2"])
