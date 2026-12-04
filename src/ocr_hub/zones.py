"""Multi-zone PDF/image ROI parsing, page-range mapping, cross-page stitching, and header/footer formatting."""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ocr_hub.preprocess import InvalidImageError, group_visual_lines
from ocr_hub.schemas import LineResult

__all__ = [
    "CAPABILITIES_V6",
    "NormalizedZoneBox",
    "PageZoneExtract",
    "ZonesRequestConfig",
    "assemble_zones_payload",
    "deduplicate_headers",
    "filter_footers",
    "is_bare_page_number",
    "parse_page_spec",
    "parse_zone_box",
    "stitch_main_pages",
    "transform_pdf_rect_to_upright_px",
]

CAPABILITIES_V6: tuple[str, ...] = ("zones_v1", "pages_v1", "dual_markdown")

_MAX_SINGLE_RANGE_SPAN = 5000
_TERMINAL_END_CHARS = frozenset("。！？；：.!?;:”’\"')）)】』]|…")
_BLOCK_START_PREFIXES = ("#", "-", "*", ">", "|", "•", "·", "```")
_INDENT_START_PREFIXES = ("　　", "    ", "\t")
_ORDERED_LIST_START_RE = re.compile(
    r"^(?:\d{1,3}[.)、]|[（(]\d{1,3}[)）]|[一二三四五六七八九十]{1,3}[、.])"
)
_NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+)+\s+\S")
_EN_HYPHEN_END_RE = re.compile(r"[A-Za-z]-$")
_EN_ALPHA_START_RE = re.compile(r"^[A-Za-z]")
_CHAPTER_NUM_PREFIX_RE = re.compile(
    r"(?:chapter|chap\.?|section|sec\.?|part|vol\.?|volume|unit|lesson|appendix|fig\.?|table|第)\s*$",
    re.IGNORECASE,
)
_SECTION_UNIT_START_RE = re.compile(
    r"^(?:章|节|篇|部分|讲|课|单元|附录)(?:\b|[\s：:、.\d]|$)",
    re.IGNORECASE,
)
_ZH_EXPLICIT_CHAPTER_RE = re.compile(
    r"^第\s*[0-9一二三四五六七八九十百千零〇]+\s*[章节篇回讲课单元部分]"
)

_BARE_DIGITS_RE = re.compile(
    r"^[-—–―·•*~_=\[\]()（）<>《》\s]*\d{1,5}(?:\s*[/／|]\s*\d{1,5})?[-—–―·•*~_=\[\]()（）<>《》\s]*$"
)
_BARE_EN_PAGE_RE = re.compile(
    r"^(?:page|p\.?|pg\.?)\s*\d{1,5}(?:\s*(?:of|/|／)\s*\d{1,5})?$",
    re.IGNORECASE,
)
_BARE_ZH_PAGE_RE = re.compile(
    r"^第\s*[0-9一二三四五六七八九十百千零〇]{1,6}\s*页(?:\s*[/／共]\s*[0-9一二三四五六七八九十百千零〇]{1,6}\s*页?)?$"
)
_CANONICAL_ROMAN_UPPER = r"(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
_CANONICAL_ROMAN_LOWER = r"c{0,3}(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})"
_BARE_ROMAN_RE = re.compile(
    rf"^[-—–·\s]*(?:(?=[IVXL])(?:{_CANONICAL_ROMAN_UPPER})|(?=[ivxlc])(?:{_CANONICAL_ROMAN_LOWER}))[-—–·\s]*$"
)


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3000 <= code <= 0x303F
        or 0x3040 <= code <= 0x30FF
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xAC00 <= code <= 0xD7AF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFFEF
        or 0x20000 <= code <= 0x2EBEF
        or code in (0x2014, 0x2026)
    )


def _display_char_width(text: str) -> int:
    return sum(2 if _is_cjk_char(ch) else 1 for ch in text.strip())


@dataclass(slots=True, frozen=True)
class NormalizedZoneBox:
    """Normalized `[0..1]` upright visual bounding box `(x, y, w, h)` in odd-page canonical coords."""

    x: float
    y: float
    w: float
    h: float

    def to_query_token(self) -> str:
        return f"{self.x:.4f}_{self.y:.4f}_{self.w:.4f}_{self.h:.4f}"

    def resolve_pixel_bounds(
        self,
        pw: int,
        ph: int,
        *,
        p_orig: int = 1,
        mirror: bool = False,
        expect_portrait: bool = True,
    ) -> tuple[int, int, int, int]:
        """Convert normalized box to upright pixel bounds `(x1, y1, x2, y2)` on a `(pw, ph)` page."""
        is_landscape_foldout = bool(expect_portrait) and (pw > ph * 1.05)
        should_mirror = bool(mirror) and (int(p_orig) % 2 == 0) and not is_landscape_foldout
        eff_x = max(0.0, min(1.0 - self.w, 1.0 - self.x - self.w)) if should_mirror else self.x

        rx1 = max(0, min(max(0, pw - 1), math.floor(eff_x * float(pw) + 1e-9)))
        ry1 = max(0, min(max(0, ph - 1), math.floor(self.y * float(ph) + 1e-9)))
        rx2 = max(rx1 + 1, min(max(1, pw), math.ceil((eff_x + self.w) * float(pw) - 1e-9)))
        ry2 = max(ry1 + 1, min(max(1, ph), math.ceil((self.y + self.h) * float(ph) - 1e-9)))
        return rx1, ry1, rx2, ry2


def parse_zone_box(
    raw: str | Sequence[float] | None,
    *,
    param_name: str = "zone",
) -> NormalizedZoneBox | None:
    """Parse RFC-3986 unreserved `x_y_w_h` (or `x,y,w,h` / `[x,y,w,h]`) normalized `[0..1]` box."""
    if raw is None:
        return None

    parts_raw: list[Any]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if text.startswith("["):
            try:
                loaded = json.loads(text)
            except (ValueError, RecursionError) as exc:
                raise InvalidImageError(f"无效选区参数 {param_name}") from exc
            if not isinstance(loaded, list):
                raise InvalidImageError(f"无效选区参数 {param_name}")
            parts_raw = loaded
        else:
            parts_raw = [tok for tok in re.split(r"[_,]+", text) if tok != ""]
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        parts_raw = list(raw)
    else:
        raise InvalidImageError(f"无效选区参数 {param_name}")

    if len(parts_raw) != 4:
        raise InvalidImageError(f"选区参数 {param_name} 需包含 4 个归一化数值 x_y_w_h")

    vals: list[float] = []
    for item in parts_raw:
        if isinstance(item, bool):
            raise InvalidImageError(f"无效选区参数 {param_name}")
        try:
            fval = float(item)
        except (TypeError, ValueError) as exc:
            raise InvalidImageError(f"无效选区参数 {param_name}") from exc
        if not math.isfinite(fval):
            raise InvalidImageError(f"无效选区参数 {param_name}")
        vals.append(fval)

    x, y, w, h = vals
    if x < -1e-4 or y < -1e-4 or x >= 1.0 or y >= 1.0:
        raise InvalidImageError(f"选区起点超出 [0, 1) 范围: {param_name}")
    if w <= 0.0 or h <= 0.0 or (x + w) > 1.05 or (y + h) > 1.05:
        raise InvalidImageError(f"选区宽高超出有效范围: {param_name}")

    cx = max(0.0, min(x, 0.9999))
    cy = max(0.0, min(y, 0.9999))
    cw = min(w, 1.0 - cx)
    ch = min(h, 1.0 - cy)
    if cw <= 1e-5 or ch <= 1e-5:
        raise InvalidImageError(f"选区面积为空: {param_name}")

    return NormalizedZoneBox(x=cx, y=cy, w=cw, h=ch)


def parse_page_spec(
    raw: str | None,
    *,
    max_page: int | None = None,
    param_name: str = "pages",
) -> list[int]:
    """Parse 1-based page list/ranges separated by `_` or `,` (e.g. `1-5_8_12-15`)."""
    if raw is None:
        return []
    text = raw.strip()
    if not text:
        return []

    tokens = [tok.strip() for tok in re.split(r"[_,]+", text) if tok.strip()]
    if not tokens:
        raise InvalidImageError(f"无效页码参数 {param_name}")

    pages: list[int] = []
    seen: set[int] = set()
    for tok in tokens:
        if "-" in tok:
            bounds = tok.split("-")
            if len(bounds) != 2:
                raise InvalidImageError(f"无效页码范围 {param_name}: {tok}")
            b0, b1 = bounds[0].strip(), bounds[1].strip()
            if not (b0.isascii() and b0.isdigit()) or not (b1.isascii() and b1.isdigit()):
                raise InvalidImageError(f"无效页码范围 {param_name}: {tok}")
            start = int(b0)
            end = int(b1)
            if start < 1 or end < start:
                raise InvalidImageError(f"无效页码范围 {param_name}: {tok}")
            if (end - start + 1) > _MAX_SINGLE_RANGE_SPAN:
                raise InvalidImageError(f"页码跨度过大 {param_name}: {tok}")
            for p in range(start, end + 1):
                if p not in seen:
                    if len(pages) >= _MAX_SINGLE_RANGE_SPAN:
                        raise InvalidImageError(f"页码总数过大 {param_name}")
                    seen.add(p)
                    pages.append(p)
        else:
            if not (tok.isascii() and tok.isdigit()):
                raise InvalidImageError(f"无效页码 {param_name}: {tok}")
            p = int(tok)
            if p < 1:
                raise InvalidImageError(f"页码需从 1 开始: {param_name}")
            if p not in seen:
                if len(pages) >= _MAX_SINGLE_RANGE_SPAN:
                    raise InvalidImageError(f"页码总数过大 {param_name}")
                seen.add(p)
                pages.append(p)

    if max_page is not None:
        clamped = [p for p in pages if p <= max_page]
        if pages and not clamped:
            raise InvalidImageError(f"所选页码超出文档总页数 ({max_page})")
        return clamped

    return pages


@dataclass(slots=True, frozen=True)
class ZonesRequestConfig:
    """Parsed `v0.6.0` page selection and multi-zone configuration for `POST /v1/ocr`."""

    pages: str | None = None
    page_map: str | None = None
    z_main: NormalizedZoneBox | None = None
    z_header: NormalizedZoneBox | None = None
    z_footer: NormalizedZoneBox | None = None
    mirror: bool = False

    @property
    def has_zones(self) -> bool:
        return self.z_main is not None or self.z_header is not None or self.z_footer is not None

    @property
    def is_active(self) -> bool:
        return (
            self.has_zones
            or bool(self.pages and self.pages.strip())
            or bool(self.page_map and self.page_map.strip())
        )

    def resolve_pdf_page_plan(self, total_pages: int, max_pdf_pages: int) -> list[tuple[int, int]]:
        """Return `[(doc_zero_idx, p_orig_one_based), ...]` capped at `max_pdf_pages`."""
        limit = max(1, int(max_pdf_pages))
        mapped = (
            parse_page_spec(self.page_map, max_page=None, param_name="page_map")
            if (self.page_map and self.page_map.strip())
            else None
        )

        if self.pages and self.pages.strip():
            raw_selected = parse_page_spec(self.pages, max_page=None, param_name="pages")
            if mapped is None:
                paired = [(doc_p, doc_p) for doc_p in raw_selected if doc_p <= total_pages]
                if raw_selected and not paired:
                    raise InvalidImageError(f"所选页码超出文档总页数 ({total_pages})")
            elif len(mapped) >= len(raw_selected):
                paired_unclamped = list(zip(raw_selected, mapped))
                paired = [(doc_p, orig_p) for doc_p, orig_p in paired_unclamped if doc_p <= total_pages]
                if raw_selected and not paired:
                    raise InvalidImageError(f"所选页码超出文档总页数 ({total_pages})")
            else:
                clamped_docs = [doc_p for doc_p in raw_selected if doc_p <= total_pages][:limit]
                if raw_selected and not clamped_docs:
                    raise InvalidImageError(f"所选页码超出文档总页数 ({total_pages})")
                if len(mapped) < len(clamped_docs):
                    raise InvalidImageError("page_map 页数少于待识别页数")
                paired = list(zip(clamped_docs, mapped[: len(clamped_docs)]))
            return [(doc_p - 1, orig_p) for doc_p, orig_p in paired[:limit]]

        if mapped is not None:
            count = min(total_pages, len(mapped), limit)
            selected = list(range(1, count + 1))
            return [(doc_p - 1, orig_p) for doc_p, orig_p in zip(selected, mapped[:count])]

        selected = list(range(1, min(total_pages, limit) + 1))
        return [(doc_p - 1, doc_p) for doc_p in selected]

    def resolve_image_orig_page(self) -> int:
        """Resolve 1-based original book page number for a single uploaded image."""
        if self.page_map and self.page_map.strip():
            parsed = parse_page_spec(self.page_map, max_page=None, param_name="page_map")
            if parsed:
                return parsed[0]
        if self.pages and self.pages.strip():
            parsed = parse_page_spec(self.pages, max_page=None, param_name="pages")
            if parsed:
                return parsed[0]
        return 1


def transform_pdf_rect_to_upright_px(
    rect_lbrt: tuple[float, float, float, float],
    bbox_lbrt: tuple[float, float, float, float],
    *,
    rotation_deg: int,
    scale: float,
) -> tuple[float, float, float, float, int, int]:
    """Transform unrotated PDF UserSpace `(l, b, r, t)` into upright rendered pixel `(x1, y1, x2, y2, pw, ph)`."""
    l, b, r, t = (float(v) for v in rect_lbrt)
    raw_bx0, raw_by0, raw_bx1, raw_by1 = (float(v) for v in bbox_lbrt)
    bx0, bx1 = min(raw_bx0, raw_bx1), max(raw_bx0, raw_bx1)
    by0, by1 = min(raw_by0, raw_by1), max(raw_by0, raw_by1)
    uw = max(1e-6, bx1 - bx0)
    uh = max(1e-6, by1 - by0)
    rot = int(rotation_deg or 0) % 360

    rot_w_pt = uh if rot in (90, 270) else uw
    rot_h_pt = uw if rot in (90, 270) else uh
    pw = max(1, round(rot_w_pt * scale))
    ph = max(1, round(rot_h_pt * scale))

    corners_user = ((l, t), (r, t), (r, b), (l, b))
    xs: list[float] = []
    ys: list[float] = []
    for x_u, y_u in corners_user:
        ux = x_u - bx0
        uy = by1 - y_u
        if rot == 90:
            rx_pt, ry_pt = uh - uy, ux
        elif rot == 180:
            rx_pt, ry_pt = uw - ux, uh - uy
        elif rot == 270:
            rx_pt, ry_pt = uy, uw - ux
        else:
            rx_pt, ry_pt = ux, uy
        xs.append(min(max(0.0, rx_pt * scale), float(pw)))
        ys.append(min(max(0.0, ry_pt * scale), float(ph)))

    x1 = min(xs)
    x2 = max(x1, max(xs))
    y1 = min(ys)
    y2 = max(y1, max(ys))
    return x1, y1, x2, y2, pw, ph


def is_bare_page_number(text: str) -> bool:
    """Return True if `text` is only a page number / Roman numeral / 'Page X' marker."""
    cleaned = text.strip()
    if not cleaned:
        return True
    return bool(
        _BARE_DIGITS_RE.match(cleaned)
        or _BARE_EN_PAGE_RE.match(cleaned)
        or _BARE_ZH_PAGE_RE.match(cleaned)
        or _BARE_ROMAN_RE.match(cleaned)
    )


def _normalize_header_line(
    raw_header: str,
    p_orig: int,
    *,
    repeated_literals: set[str] | None = None,
) -> tuple[str, str]:
    """Return `(norm_key, display_text)` for a single page's header, or `('', '')` if empty/page-num."""
    collapsed = " ".join(raw_header.split()).strip()
    if not collapsed or is_bare_page_number(collapsed):
        return "", ""

    if repeated_literals and collapsed.lower() in repeated_literals:
        return collapsed.lower(), collapsed

    # Strip isolated edge page numbers while guarding numbered section prefixes like "3 传输层" or "3 章 ..."
    p_str = str(int(p_orig))
    disp = collapsed
    m_lead = re.match(r"^(\d{1,4})\s+(.+)$", disp)
    if m_lead:
        candidate = m_lead.group(2).strip()
        has_wide_lead_gap = bool(re.match(r"^\s*\d{1,4}\s{2,}", raw_header))
        is_explicit_chapter = bool(_ZH_EXPLICIT_CHAPTER_RE.match(candidate))
        if (
            candidate
            and not is_bare_page_number(candidate)
            and not _SECTION_UNIT_START_RE.match(candidate)
            and (has_wide_lead_gap or (m_lead.group(1) == p_str and is_explicit_chapter))
        ):
            disp = candidate

    m_trail = re.match(r"^(.+?)\s+(\d{1,4})$", disp)
    if (
        m_trail
        and not _CHAPTER_NUM_PREFIX_RE.search(m_trail.group(1))
        and (m_trail.group(2) == p_str or re.search(r"\s{2,}\d{1,4}\s*$", raw_header))
    ):
        candidate = m_trail.group(1).strip()
        if candidate and not is_bare_page_number(candidate):
            disp = candidate

    norm_key = re.sub(r"\s+", " ", disp).strip().lower()
    return norm_key, disp


def deduplicate_headers(page_headers: Sequence[tuple[int, str]]) -> list[tuple[str, str]]:
    """Deduplicate identical headers across consecutive original pages into `(range_label, text)`."""
    literal_counts: dict[str, int] = {}
    for _p, raw_txt in page_headers:
        c = " ".join(raw_txt.split()).strip().lower()
        if c:
            literal_counts[c] = literal_counts.get(c, 0) + 1
    repeated_literals = {k for k, cnt in literal_counts.items() if cnt >= 2}

    runs: list[list[Any]] = []
    for p_orig, raw_text in page_headers:
        norm_key, disp = _normalize_header_line(
            raw_text,
            p_orig,
            repeated_literals=repeated_literals,
        )
        if not norm_key:
            continue
        if runs and runs[-1][2] == norm_key and int(p_orig) == int(runs[-1][1]) + 1:
            runs[-1][1] = int(p_orig)
        else:
            runs.append([int(p_orig), int(p_orig), norm_key, disp])

    formatted: list[tuple[str, str]] = []
    for p_start, p_end, _key, disp in runs:
        label = f"P{p_start}" if p_start == p_end else f"P{p_start}-{p_end}"
        formatted.append((label, disp))
    return formatted


def filter_footers(page_footers: Sequence[tuple[int, str]]) -> list[tuple[int, str]]:
    """Drop bare page-number lines from footers and keep substantive footnotes as `(p_orig, text)`."""
    kept: list[tuple[int, str]] = []
    for p_orig, raw_footer in page_footers:
        if not raw_footer or not raw_footer.strip():
            continue
        surviving_lines: list[str] = []
        for raw_ln in raw_footer.splitlines():
            ln = " ".join(raw_ln.split()).strip()
            if ln and not is_bare_page_number(ln):
                surviving_lines.append(ln)
        if surviving_lines:
            kept.append((int(p_orig), " ".join(surviving_lines)))
    return kept


def _last_line_width_meets_threshold(
    lines: Sequence[LineResult] | None,
    raw_text: str,
    zone_pixel_width: int = 0,
) -> bool:
    if lines:
        rows = group_visual_lines(lines)
        row_widths = [
            max(float(seg.rect[0] + seg.rect[2]) for seg in row) - min(float(seg.rect[0]) for seg in row)
            for row in rows
            if row
        ]
        if len(row_widths) >= 2:
            med_w = float(statistics.median(row_widths))
            if med_w > 0.0:
                return row_widths[-1] >= 0.72 * med_w
        elif len(row_widths) == 1 and zone_pixel_width > 0:
            return row_widths[0] >= 0.72 * float(zone_pixel_width)

    non_empty = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not non_empty:
        return False
    char_widths = [_display_char_width(ln) for ln in non_empty]
    if len(char_widths) >= 2:
        med_cw = float(statistics.median(char_widths))
        return float(char_widths[-1]) >= 0.72 * max(1.0, med_cw)
    return char_widths[0] >= 24


def _can_stitch_boundary(
    prev_page: int,
    prev_text: str,
    prev_lines: Sequence[LineResult] | None,
    prev_zone_w: int,
    next_page: int,
    next_text: str,
) -> bool:
    if int(next_page) != int(prev_page) + 1:
        return False

    prev_raw_lines = [ln.rstrip() for ln in prev_text.splitlines() if ln.strip()]
    next_raw_lines = [ln for ln in next_text.splitlines() if ln.strip()]
    if not prev_raw_lines or not next_raw_lines:
        return False

    last_ln = prev_raw_lines[-1]
    last_stripped = last_ln.lstrip()
    if last_stripped.startswith(("#", "|", "```")):
        return False
    if (
        _ZH_EXPLICIT_CHAPTER_RE.match(last_stripped)
        or _ORDERED_LIST_START_RE.match(last_stripped)
        or _NUMBERED_HEADING_RE.match(last_stripped)
    ):
        return False
    if last_ln[-1] in _TERMINAL_END_CHARS:
        return False
    if not _last_line_width_meets_threshold(prev_lines, prev_text, prev_zone_w):
        return False

    first_raw = next_raw_lines[0]
    if first_raw.startswith(_INDENT_START_PREFIXES):
        return False
    first_stripped = first_raw.lstrip()
    if first_stripped.startswith(_BLOCK_START_PREFIXES):
        return False
    return _ORDERED_LIST_START_RE.match(first_stripped) is None


def _join_stitched_pair(left_block: str, right_block: str) -> str:
    left = left_block.rstrip()
    right = right_block.lstrip()
    if not left:
        return right
    if not right:
        return left
    if _EN_HYPHEN_END_RE.search(left) and _EN_ALPHA_START_RE.match(right):
        return left[:-1] + right
    if _is_cjk_char(left[-1]) or _is_cjk_char(right[0]):
        return left + right
    return f"{left} {right}"


@dataclass(slots=True)
class PageZoneExtract:
    """Extracted zone outputs for a single page `p_orig`."""

    page_orig: int
    main_text: str = ""
    main_markdown: str | None = None
    main_lines: list[LineResult] | None = None
    main_zone_width: int = 0
    header_text: str = ""
    footer_text: str = ""


def stitch_main_pages(
    pages: Sequence[PageZoneExtract],
    *,
    use_markdown: bool = False,
) -> str:
    """Continuously stitch `main` across consecutive book pages (`p_next == p_prev + 1`)."""
    active: list[PageZoneExtract] = []
    for item in pages:
        content = (item.main_markdown if (use_markdown and item.main_markdown is not None) else item.main_text) or ""
        if content.strip():
            active.append(item)

    if not active:
        return ""

    first_val = (
        active[0].main_markdown if (use_markdown and active[0].main_markdown is not None) else active[0].main_text
    )
    acc = (first_val or "").strip()

    for idx in range(1, len(active)):
        prev_item = active[idx - 1]
        curr_item = active[idx]
        curr_val = (
            curr_item.main_markdown
            if (use_markdown and curr_item.main_markdown is not None)
            else curr_item.main_text
        ) or ""
        curr_clean = curr_val.strip()
        if not curr_clean:
            continue

        prev_check_txt = (
            prev_item.main_markdown
            if (use_markdown and prev_item.main_markdown is not None)
            else prev_item.main_text
        ) or ""
        if _can_stitch_boundary(
            prev_item.page_orig,
            prev_check_txt,
            prev_item.main_lines,
            prev_item.main_zone_width,
            curr_item.page_orig,
            curr_clean,
        ):
            acc = _join_stitched_pair(acc, curr_clean)
        else:
            acc = f"{acc}\n\n{curr_clean}"

    return acc


def assemble_zones_payload(
    pages: Sequence[PageZoneExtract],
    *,
    include_markdown: bool = False,
) -> dict[str, Any]:
    """Build the structured `OcrResponse.zones` payload (`main`, `header`, `footer`, `merged`)."""
    main_text = stitch_main_pages(pages, use_markdown=False)
    main_md = stitch_main_pages(pages, use_markdown=True) if include_markdown else None

    header_runs = deduplicate_headers([(p.page_orig, p.header_text) for p in pages])
    kept_footers = filter_footers([(p.page_orig, p.footer_text) for p in pages])

    header_text = "\n".join(f"[{rng}] {txt}" for rng, txt in header_runs)
    footer_text = "\n".join(f"[P{p_no}] {txt}" for p_no, txt in kept_footers)

    if not header_runs and not kept_footers:
        merged_text = main_text
        merged_md = main_md if include_markdown else None
    else:
        txt_parts = [part for part in (header_text, main_text, footer_text) if part]
        merged_text = "\n\n".join(txt_parts)

        if include_markdown:
            hdr_md_block = "\n".join(f"> {txt}（{rng}）" for rng, txt in header_runs)
            ftr_md_block = (
                "---\n\n" + "\n".join(f"[P{p_no}] {txt}" for p_no, txt in kept_footers)
                if kept_footers
                else ""
            )
            md_parts = [part for part in (hdr_md_block, main_md or "", ftr_md_block) if part]
            merged_md = "\n\n".join(md_parts)
        else:
            merged_md = None

    main_pages: list[dict[str, Any]] = []
    header_pages: list[dict[str, Any]] = []
    footer_pages: list[dict[str, Any]] = []
    for p in pages:
        m_entry: dict[str, Any] = {"page": p.page_orig, "text": p.main_text.strip()}
        if include_markdown:
            m_entry["markdown"] = (p.main_markdown if p.main_markdown is not None else p.main_text).strip()
        main_pages.append(m_entry)
        if p.header_text.strip():
            header_pages.append({"page": p.page_orig, "text": " ".join(p.header_text.split()).strip()})
        if p.footer_text.strip():
            footer_pages.append({"page": p.page_orig, "text": p.footer_text.strip()})

    main_obj: dict[str, Any] = {"text": main_text, "pages": main_pages}
    merged_obj: dict[str, Any] = {"text": merged_text}
    if include_markdown:
        main_obj["markdown"] = main_md or ""
        merged_obj["markdown"] = merged_md or ""

    return {
        "main": main_obj,
        "header": {"text": header_text, "pages": header_pages},
        "footer": {"text": footer_text, "pages": footer_pages},
        "merged": merged_obj,
    }
