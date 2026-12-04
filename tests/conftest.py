"""Shared pytest fixtures and synthetic image/PDF generators."""

from __future__ import annotations

import contextlib
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageDraw, ImageFont

from ocr_hub import __version__
from ocr_hub.config import ModelTier, Settings
from ocr_hub.manager import InvalidImageError, OcrManager
from ocr_hub.schemas import HealthResponse, LineResult, ModelInfo, OcrMeta, OcrResponse
from ocr_hub.zones import ZonesRequestConfig

_CJK_FONT_CANDIDATES = (
    # Windows
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "C:/Windows/Fonts/deng.ttf",
    # Ubuntu / Debian (fonts-noto-cjk)
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
)


def find_cjk_font_path() -> str | None:
    for candidate in _CJK_FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate

    if shutil.which("fc-match"):
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            proc = subprocess.run(
                ["fc-match", "-f", "%{file}", ":lang=zh"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            matched = proc.stdout.strip()
            if matched and Path(matched).is_file():
                return matched
    return None


@lru_cache(maxsize=16)
def load_test_font(size: int = 42) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = find_cjk_font_path()
    if font_path:
        return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default(size=size)


def render_text_image(
    lines: Sequence[str],
    *,
    width: int = 760,
    height: int = 220,
    bg: tuple[int, ...] = (255, 255, 255),
    fg: tuple[int, ...] = (0, 0, 0),
    mode: str = "RGB",
    font_size: int = 42,
) -> Image.Image:
    img = Image.new(mode, (width, height), bg)
    draw = ImageDraw.Draw(img)
    font = load_test_font(size=font_size)
    y = 32
    line_step = int(font_size * 1.55)
    for text in lines:
        draw.text((36, y), text, fill=fg, font=font)
        y += line_step
    return img


def make_text_image_bytes(
    lines: Sequence[str],
    *,
    width: int = 760,
    height: int = 220,
    bg: tuple[int, ...] = (255, 255, 255),
    fg: tuple[int, ...] = (0, 0, 0),
    mode: str = "RGB",
    fmt: str = "PNG",
    font_size: int = 42,
) -> bytes:
    img = render_text_image(
        lines,
        width=width,
        height=height,
        bg=bg,
        fg=fg,
        mode=mode,
        font_size=font_size,
    )
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def make_pdf_bytes(page_lines: Sequence[Sequence[str]]) -> bytes:
    pages = [
        render_text_image(lines, width=900, height=320, font_size=44).convert("RGB")
        for lines in page_lines
    ]
    buf = BytesIO()
    pages[0].save(
        buf,
        format="PDF",
        save_all=True,
        append_images=pages[1:],
        resolution=200.0,
    )
    return buf.getvalue()


def make_vector_pdf_bytes(lines: Sequence[str]) -> bytes:
    """Build a minimal valid Type1/Helvetica vector PDF with native extractable text."""
    stream_lines = ["BT", "/F1 16 Tf", "50 740 Td"]
    for idx, text in enumerate(lines):
        if idx > 0:
            stream_lines.append("0 -28 Td")
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_lines.append(f"({escaped}) Tj")
    stream_lines.append("ET")
    stream = "\n".join(stream_lines).encode("latin-1")

    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
        + stream
        + b"\nendstream\nendobj\n",
    ]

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
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return buf.getvalue()


def make_mixed_pdf_bytes(
    vector_lines: Sequence[str],
    raster_pages: Sequence[Sequence[str]],
) -> bytes:
    """Create a multi-page PDF with page 1 as vector text and subsequent pages as raster scans."""
    with contextlib.ExitStack() as stack:
        merged = pdfium.PdfDocument.new()
        stack.callback(merged.close)
        vec_doc = pdfium.PdfDocument(make_vector_pdf_bytes(vector_lines))
        stack.callback(vec_doc.close)
        ras_doc = pdfium.PdfDocument(make_pdf_bytes(raster_pages))
        stack.callback(ras_doc.close)
        merged.import_pages(vec_doc)
        merged.import_pages(ras_doc)
        out = BytesIO()
        merged.save(out)
        return out.getvalue()


class StubOcrManager(OcrManager):
    """Deterministic fast fake manager for HTTP/API unit tests."""

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(settings=settings or Settings())
        self.started = False
        self.stopped = False
        self.calls: list[dict[str, Any]] = []
        self.markdown_flags: list[bool] = []
        self.zone_calls: list[ZonesRequestConfig | None] = []

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    async def recognize_bytes(
        self,
        data: bytes,
        *,
        model: ModelTier | None = None,
        roi: list[int] | tuple[int, int, int, int] | None = None,
        sort: bool = True,
        preprocess: bool = True,
        min_score: float = 0.5,
        format_markdown: bool = False,
        zones_config: ZonesRequestConfig | None = None,
    ) -> OcrResponse:
        if not data or data.startswith(b"CORRUPT"):
            raise InvalidImageError("损坏图像")
        tier = model or self.settings.default_model
        self.markdown_flags.append(format_markdown)
        self.zone_calls.append(zones_config)
        entry: dict[str, Any] = {
            "size": len(data),
            "model": tier,
            "roi": list(roi) if roi is not None else None,
            "sort": sort,
            "preprocess": preprocess,
            "min_score": min_score,
        }
        if format_markdown:
            entry["format_markdown"] = format_markdown
        if zones_config is not None:
            entry["zones_config"] = zones_config
        self.calls.append(entry)
        return OcrResponse(
            text="示例文本 Stub 123",
            lines=[
                LineResult(
                    text="示例文本 Stub 123",
                    score=0.98,
                    box=[[10.0, 12.0], [210.0, 12.0], [210.0, 48.0], [10.0, 48.0]],
                    rect=[10, 12, 200, 36],
                    page=1,
                )
            ],
            meta=OcrMeta(
                model=tier,
                width=320,
                height=120,
                pages=1,
                elapsed_ms=12.5,
            ),
        )

    def get_health(self) -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            model_loaded=True,
            active_models=["fast"],
            queue_depth=0,
            uptime_s=1.2,
        )

    def list_models(self) -> list[ModelInfo]:
        return [
            ModelInfo(name="fast", loaded=True),
            ModelInfo(name="accurate", loaded=False),
        ]


@pytest.fixture(scope="session")
def shared_real_manager() -> Iterator[OcrManager]:
    mgr = OcrManager(Settings(idle_unload_seconds=600))
    yield mgr
    mgr.unload_idle(force=True)
