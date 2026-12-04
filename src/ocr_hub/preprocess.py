"""Image decoding, ROI cropping, adaptive preprocessing, and reading-order sorting."""

from __future__ import annotations

import contextlib
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ocr_hub.schemas import LineResult

__all__ = [
    "DEFAULT_PADDING_PX",
    "InvalidImageError",
    "PreparedImage",
    "decode_image_bytes",
    "group_visual_lines",
    "join_row_segments",
    "maybe_invert_dark_mode",
    "pil_to_bgr",
    "prepare_bgr_image",
    "prepare_image",
    "prepare_pil_image",
    "sniff_supported_magic",
    "sort_lines_reading_order",
    "sort_reading_order",
    "validate_and_crop_roi",
]

DEFAULT_PADDING_PX = 16
MIN_TARGET_HEIGHT_PX = 48
MAX_UPSCALE_FACTOR = 2.0
_SKEW_MIN_RAD = math.radians(0.75)
_SKEW_MAX_RAD = math.radians(20.0)


class InvalidImageError(ValueError):
    """Raised when input image/PDF bytes or ROI parameters are invalid."""


@dataclass(slots=True)
class PreparedImage:
    """Preprocessed BGR image together with inverse coordinate mapping metadata."""

    image: np.ndarray
    orig_width: int
    orig_height: int
    crop_x: int
    crop_y: int
    crop_width: int
    crop_height: int
    scale_x: float
    scale_y: float
    pad_top: int
    pad_left: int

    def map_box(self, raw_box: Sequence[Sequence[float]] | np.ndarray) -> tuple[list[list[float]], list[int]]:
        """Map a 4-point polygon from prepared image space back to original pixel space."""
        pts = np.asarray(raw_box, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
            raise InvalidImageError(f"Unexpected box shape: {pts.shape}")
        if pts.shape[0] != 4:
            min_x = float(np.min(pts[:, 0]))
            min_y = float(np.min(pts[:, 1]))
            max_x = float(np.max(pts[:, 0]))
            max_y = float(np.max(pts[:, 1]))
            pts = np.array(
                [[min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y]],
                dtype=np.float64,
            )

        mapped: list[list[float]] = []
        for px, py in pts:
            cx = (float(px) - self.pad_left) / self.scale_x
            cy = (float(py) - self.pad_top) / self.scale_y
            cx = min(max(0.0, cx), float(self.crop_width))
            cy = min(max(0.0, cy), float(self.crop_height))

            ox = min(max(0.0, cx + self.crop_x), float(self.orig_width))
            oy = min(max(0.0, cy + self.crop_y), float(self.orig_height))
            mapped.append([round(ox, 2), round(oy, 2)])

        xs = [pt[0] for pt in mapped]
        ys = [pt[1] for pt in mapped]
        x_min = max(0, min(max(0, self.orig_width - 1), math.floor(min(xs))))
        y_min = max(0, min(max(0, self.orig_height - 1), math.floor(min(ys))))
        x_max = max(x_min + 1, min(max(1, self.orig_width), math.ceil(max(xs))))
        y_max = max(y_min + 1, min(max(1, self.orig_height), math.ceil(max(ys))))
        rect = [x_min, y_min, x_max - x_min, y_max - y_min]
        return mapped, rect


def _composite_to_rgb(img: Image.Image) -> Image.Image:
    """Composite transparent images onto white RGB, auto-inverting pure light-ink-on-transparent sketches."""
    if img.mode.startswith(("I", "F")):
        arr_f = np.asarray(img, dtype=np.float32)
        trans_mask: np.ndarray | None = None
        trans_val = img.info.get("transparency")
        if isinstance(trans_val, (int, float)) and not isinstance(trans_val, bool):
            t_f = float(trans_val)
            if math.isfinite(t_f):
                trans_mask = arr_f == t_f

        finite_mask = np.isfinite(arr_f)
        if np.any(finite_mask):
            finite_vals = arr_f[finite_mask]
            min_v = float(np.min(finite_vals))
            max_v = float(np.max(finite_vals))
        else:
            min_v = 0.0
            max_v = 0.0

        arr_f = np.nan_to_num(arr_f, nan=255.0, posinf=255.0, neginf=0.0)
        if img.mode == "F" and 0.0 < max_v <= 1.0 and min_v >= 0.0:
            arr_f = np.where(finite_mask, arr_f * 255.0, arr_f)
        elif img.mode.startswith("I;16") and max_v <= 65535.0:
            arr_f = np.where(finite_mask, arr_f * (255.0 / 65535.0), arr_f)
        elif max_v > 255.0:
            arr_f = np.where(finite_mask, arr_f * (255.0 / max_v), arr_f)

        if trans_mask is not None:
            arr_f = np.where(trans_mask, 255.0, arr_f)
        arr_u8 = np.clip(arr_f, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(arr_u8, mode="L").convert("RGB")

    has_alpha = (
        img.mode in ("RGBA", "LA", "PA", "RGBa", "La")
        or "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.uint8)
        alpha = arr[:, :, 3]
        opaque_mask = alpha >= 32
        total_px = alpha.size
        opaque_px = int(np.count_nonzero(opaque_mask))

        # Detect light/white strokes drawn on a transparent dark-mode canvas
        if total_px > 0 and 0 < opaque_px < int(total_px * 0.45):
            fg_rgb = arr[:, :, :3][opaque_mask].astype(np.float32)
            lum = 0.299 * fg_rgb[:, 0] + 0.587 * fg_rgb[:, 1] + 0.114 * fg_rgb[:, 2]
            if (
                float(np.mean(lum)) > 215.0
                and float(np.percentile(lum, 10)) > 190.0
                and float(np.mean(lum < 100.0)) < 0.002
                and float(np.percentile(lum, 2)) > 150.0
            ):
                black_bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
                on_black = Image.alpha_composite(black_bg, rgba).convert("RGB")
                return ImageOps.invert(on_black)

        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white_bg, rgba).convert("RGB")

    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def sniff_supported_magic(data: bytes) -> bool:
    """Fast `<0.01ms` magic-byte header prefilter for supported image and PDF formats."""
    if len(data) < 4:
        return False
    if data.startswith(
        (
            b"\x89PNG\r\n\x1a\n",
            b"\xff\xd8\xff",
            b"GIF87a",
            b"GIF89a",
            b"BM",
            b"II*\x00",
            b"MM\x00*",
            b"%PDF-",
            b"\x00\x00\x01\x00",
            b"\x00\x00\x02\x00",
        )
    ):
        return True
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"


def decode_image_bytes(data: bytes) -> Image.Image:
    """Safely decode raw image bytes into an EXIF-oriented white-composited RGB PIL image."""
    if not data:
        raise InvalidImageError("Empty image data")
    if not sniff_supported_magic(data):
        raise InvalidImageError("不支持的图像格式")

    try:
        with Image.open(BytesIO(data)) as raw_img:
            if (
                raw_img.width <= 0
                or raw_img.height <= 0
                or max(raw_img.width, raw_img.height) > 32768
                or (raw_img.width * raw_img.height) > 36_000_000
            ):
                raise InvalidImageError("图像尺寸过大")
            raw_img.load()
            with contextlib.suppress(Exception):
                ImageOps.exif_transpose(raw_img, in_place=True)
            rgb = _composite_to_rgb(raw_img)
    except InvalidImageError:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        EOFError,
        OverflowError,
        ZeroDivisionError,
        struct.error,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise InvalidImageError(f"Failed to decode image bytes: {exc}") from exc

    if rgb.width <= 0 or rgb.height <= 0:
        raise InvalidImageError("Decoded image has non-positive dimensions")
    return rgb


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to a contiguous BGR uint8 numpy array expected by RapidOCR."""
    if img.width <= 0 or img.height <= 0:
        raise InvalidImageError("Image has non-positive dimensions")
    rgb = _composite_to_rgb(img)
    rgb_arr = np.asarray(rgb, dtype=np.uint8)
    return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)


def validate_and_crop_roi(
    bgr: np.ndarray,
    roi: Sequence[int] | None,
) -> tuple[np.ndarray, int, int]:
    """Validate optional [x, y, w, h] ROI and return (cropped_bgr, x, y)."""
    if bgr.ndim < 2:
        raise InvalidImageError("Image must have at least 2 dimensions")
    orig_h, orig_w = bgr.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        raise InvalidImageError("Image has non-positive dimensions")
    if roi is None:
        return bgr, 0, 0

    if isinstance(roi, (str, bytes)) or len(roi) != 4:
        raise InvalidImageError("ROI must contain exactly 4 integers: [x, y, w, h]")

    parsed: list[int] = []
    for val in roi:
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
            raise InvalidImageError("ROI coordinates must be integers")
        parsed.append(int(val))

    x, y, w, h = parsed
    if x < 0 or y < 0:
        raise InvalidImageError("ROI x and y must be non-negative")
    if w <= 0 or h <= 0:
        raise InvalidImageError("ROI width and height must be positive")
    if x >= orig_w or y >= orig_h:
        raise InvalidImageError("ROI origin lies outside image bounds")

    x2 = min(orig_w, x + w)
    y2 = min(orig_h, y + h)
    if x2 <= x or y2 <= y:
        raise InvalidImageError("ROI crop area is empty")

    cropped = np.ascontiguousarray(bgr[y:y2, x:x2])
    return cropped, x, y


def maybe_invert_dark_mode(bgr: np.ndarray) -> np.ndarray:
    """Invert opaque dark-background UI screenshots with light text before padding."""
    if bgr.ndim != 3 or bgr.shape[2] < 3 or bgr.size == 0:
        return bgr

    sample = bgr[::4, ::4] if (bgr.shape[0] >= 32 and bgr.shape[1] >= 32) else bgr
    luma = (
        0.114 * sample[:, :, 0].astype(np.float32)
        + 0.587 * sample[:, :, 1].astype(np.float32)
        + 0.299 * sample[:, :, 2].astype(np.float32)
    )
    median_luma = float(np.median(luma))
    if median_luma >= 75.0:
        return bgr

    p98_luma = float(np.percentile(luma, 98))
    if (p98_luma - median_luma) <= 65.0:
        return bgr

    dark_frac = float(np.mean(luma < 90.0))
    if dark_frac < 0.55:
        return bgr

    return np.ascontiguousarray(255 - bgr)


def prepare_bgr_image(
    bgr: np.ndarray,
    *,
    roi: Sequence[int] | None = None,
    preprocess: bool = True,
    max_image_side: int = 3840,
    invert_dark: bool = True,
) -> PreparedImage:
    """Apply optional ROI crop, dark-mode inversion, max-side clamping, and white padding."""
    cropped, crop_x, crop_y = validate_and_crop_roi(bgr, roi)
    orig_h, orig_w = bgr.shape[:2]
    crop_h, crop_w = cropped.shape[:2]

    if not preprocess:
        return PreparedImage(
            image=cropped,
            orig_width=orig_w,
            orig_height=orig_h,
            crop_x=crop_x,
            crop_y=crop_y,
            crop_width=crop_w,
            crop_height=crop_h,
            scale_x=1.0,
            scale_y=1.0,
            pad_top=0,
            pad_left=0,
        )

    work = maybe_invert_dark_mode(cropped) if invert_dark else cropped

    pad = DEFAULT_PADDING_PX
    max_padded_side = max(64, int(max_image_side))
    max_content_side = max(32, max_padded_side - 2 * pad)

    scale = 1.0
    if crop_h < MIN_TARGET_HEIGHT_PX:
        scale = min(MAX_UPSCALE_FACTOR, float(MIN_TARGET_HEIGHT_PX) / float(crop_h))
    if max(crop_w, crop_h) * scale > max_content_side:
        scale = float(max_content_side) / float(max(crop_w, crop_h))

    if abs(scale - 1.0) > 1e-6:
        new_w = min(max_content_side, max(1, round(crop_w * scale)))
        new_h = min(max_content_side, max(1, round(crop_h * scale)))
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(work, (new_w, new_h), interpolation=interp)
        scale_x = float(new_w) / float(crop_w)
        scale_y = float(new_h) / float(crop_h)
    else:
        resized = work
        scale_x = 1.0
        scale_y = 1.0

    padded = cv2.copyMakeBorder(
        resized,
        pad,
        pad,
        pad,
        pad,
        borderType=cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )

    return PreparedImage(
        image=padded,
        orig_width=orig_w,
        orig_height=orig_h,
        crop_x=crop_x,
        crop_y=crop_y,
        crop_width=crop_w,
        crop_height=crop_h,
        scale_x=scale_x,
        scale_y=scale_y,
        pad_top=pad,
        pad_left=pad,
    )


def prepare_pil_image(
    img: Image.Image,
    *,
    roi: Sequence[int] | None = None,
    preprocess: bool = True,
    max_image_side: int = 3840,
) -> PreparedImage:
    """Convert PIL image, crop optional ROI, and apply scaling + white padding when enabled."""
    bgr = pil_to_bgr(img)
    return prepare_bgr_image(
        bgr,
        roi=roi,
        preprocess=preprocess,
        max_image_side=max_image_side,
    )


def prepare_image(
    data: bytes,
    *,
    roi: Sequence[int] | None = None,
    preprocess: bool = True,
    max_image_side: int = 3840,
) -> PreparedImage:
    """Decode raw image bytes and run optional ROI crop + OCR preprocessing."""
    rgb = decode_image_bytes(data)
    return prepare_pil_image(
        rgb,
        roi=roi,
        preprocess=preprocess,
        max_image_side=max_image_side,
    )


def _line_corners(line: LineResult) -> list[tuple[float, float]]:
    if line.box and len(line.box) >= 4:
        return [(float(pt[0]), float(pt[1])) for pt in line.box[:4]]
    x, y, w, h = (float(line.rect[0]), float(line.rect[1]), float(line.rect[2]), float(line.rect[3]))
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def _estimate_skew_theta(lines: Sequence[LineResult]) -> float:
    """Estimate document skew angle (radians) from wide text boxes."""
    angles: list[float] = []
    for item in lines:
        if not item.box or len(item.box) < 4:
            continue
        p0, p1, _, p3 = item.box[:4]
        dx = float(p1[0]) - float(p0[0])
        dy = float(p1[1]) - float(p0[1])
        edge_w = math.hypot(dx, dy)
        edge_h = max(1e-6, math.hypot(float(p3[0]) - float(p0[0]), float(p3[1]) - float(p0[1])))
        if edge_w < 2.0 * edge_h:
            continue
        theta = math.atan2(dy, dx)
        if abs(theta) <= _SKEW_MAX_RAD:
            angles.append(theta)

    if len(angles) < 2:
        return 0.0
    med = float(np.median(angles))
    return med if abs(med) >= _SKEW_MIN_RAD else 0.0


def _projected_span(line: LineResult, theta: float) -> tuple[float, float, float, float, float]:
    """Return (x_left, x_right, y_top, y_bottom, height) in -theta-deskewed frame."""
    corners = _line_corners(line)
    if abs(theta) >= _SKEW_MIN_RAD:
        cos_t = math.cos(-theta)
        sin_t = math.sin(-theta)
        pts = [(x * cos_t - y * sin_t, x * sin_t + y * cos_t) for x, y in corners]
    else:
        pts = corners

    xs = [pt[0] for pt in pts]
    ys = [pt[1] for pt in pts]
    x_left = min(xs)
    x_right = max(xs)
    y_top = min(ys)
    y_bottom = max(ys)
    return x_left, x_right, y_top, y_bottom, max(1e-6, y_bottom - y_top)


def _is_cjk_or_fullwidth(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3000 <= code <= 0x303F  # CJK symbols and punctuation
        or 0x3040 <= code <= 0x30FF  # Hiragana / Katakana
        or 0x3400 <= code <= 0x4DBF  # CJK Ext A
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0xAC00 <= code <= 0xD7AF  # Hangul Syllables
        or 0xF900 <= code <= 0xFAFF  # CJK Compatibility Ideographs
        or 0xFF00 <= code <= 0xFFEF  # Halfwidth & Fullwidth Forms
        or 0x20000 <= code <= 0x2EBEF  # CJK Ext B+
        or code in (0x2014, 0x2026)
    )


def join_row_segments(row: Sequence[LineResult], *, skew_theta: float | None = None) -> str:
    """Join sorted intra-row segments using CJK-aware horizontal gap heuristics."""
    if not row:
        return ""
    if len(row) == 1:
        return row[0].text

    theta = _estimate_skew_theta(row) if skew_theta is None else float(skew_theta)
    spans = [_projected_span(seg, theta) for seg in row]
    median_h = max(1.0, float(np.median([s[4] for s in spans])))

    parts = [row[0].text]
    for idx in range(1, len(row)):
        prev_txt = row[idx - 1].text
        curr_txt = row[idx].text
        if not prev_txt or not curr_txt:
            parts.append(curr_txt)
            continue

        prev_right = spans[idx - 1][1]
        curr_left = spans[idx][0]
        gap = curr_left - prev_right

        if gap >= 1.8 * median_h:
            sep = "  "
        elif _is_cjk_or_fullwidth(prev_txt[-1]) or _is_cjk_or_fullwidth(curr_txt[0]):
            sep = "" if gap < 1.1 * median_h else " "
        else:
            sep = "" if gap < -0.15 * median_h else " "

        parts.append(sep + curr_txt)
    return "".join(parts)


@dataclass(slots=True)
class _VisualGroup:
    y_top: float
    y_bottom: float
    sum_top: float
    sum_bottom: float
    members: list[tuple[LineResult, float]]


def group_visual_lines(
    lines: Sequence[LineResult],
    *,
    skew_theta: float | None = None,
) -> list[list[LineResult]]:
    """Group LineResults into visual horizontal rows (>50% vertical overlap in deskewed frame)."""
    if not lines:
        return []

    theta = _estimate_skew_theta(lines) if skew_theta is None else float(skew_theta)
    indexed = [(item, *_projected_span(item, theta)) for item in lines]
    # Sort initially by projected vertical center, then projected left x
    indexed.sort(key=lambda t: (0.5 * (t[3] + t[4]), t[1]))

    groups: list[_VisualGroup] = []
    for item, x_left, _x_right, y_top, y_bottom, height in indexed:
        best_idx = -1
        best_ratio = 0.0
        for idx, grp in enumerate(groups):
            g_top = grp.y_top
            g_bottom = grp.y_bottom
            g_height = max(1e-6, g_bottom - g_top)
            min_h = min(g_height, height)
            if min_h <= 0.0 or max(g_height, height) > 3.0 * min_h:
                continue
            overlap = max(0.0, min(g_bottom, y_bottom) - max(g_top, y_top))
            ratio = overlap / min_h
            if ratio > 0.5 and ratio > best_ratio:
                best_ratio = ratio
                best_idx = idx

        if best_idx >= 0:
            grp = groups[best_idx]
            grp.members.append((item, x_left))
            grp.sum_top += y_top
            grp.sum_bottom += y_bottom
            n = float(len(grp.members))
            grp.y_top = grp.sum_top / n
            grp.y_bottom = grp.sum_bottom / n
        else:
            groups.append(
                _VisualGroup(
                    y_top=y_top,
                    y_bottom=y_bottom,
                    sum_top=y_top,
                    sum_bottom=y_bottom,
                    members=[(item, x_left)],
                )
            )

    groups.sort(key=lambda g: g.y_top)
    result: list[list[LineResult]] = []
    for grp in groups:
        grp.members.sort(key=lambda m: m[1])
        result.append([m[0] for m in grp.members])
    return result


def sort_reading_order(lines: Sequence[LineResult]) -> list[LineResult]:
    """Return LineResults sorted top-to-bottom across visual lines and left-to-right within lines."""
    return [seg for row in group_visual_lines(lines) for seg in row]


def sort_lines_reading_order(lines: Sequence[LineResult]) -> tuple[list[LineResult], str]:
    """Sort LineResults in reading order and build CJK-aware joined page text."""
    theta = _estimate_skew_theta(lines)
    grouped = group_visual_lines(lines, skew_theta=theta)
    ordered = [seg for row in grouped for seg in row]
    text = "\n".join(join_row_segments(row, skew_theta=theta) for row in grouped)
    return ordered, text
