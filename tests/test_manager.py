"""Unit tests for OcrManager lifecycle, concurrency, PDF bounds, and LTS hardening."""

from __future__ import annotations

import asyncio
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import make_pdf_bytes, make_text_image_bytes
from PIL import Image
from rapidocr.ch_ppocr_cls import TextClsOutput
from rapidocr.ch_ppocr_rec import TextRecOutput
from rapidocr.main import RapidOCRError

import ocr_hub.manager as manager_mod
from ocr_hub.config import Settings, sync_builtin_models
from ocr_hub.manager import InvalidImageError, OcrManager, QueueFullError, _build_rapidocr_params
from ocr_hub.zones import ZonesRequestConfig, parse_zone_box


class _FakeEngine:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.calls = 0

    def __call__(self, _img: np.ndarray, text_score: float = 0.5) -> SimpleNamespace:
        self.calls += 1
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        return SimpleNamespace(
            boxes=np.array([[[20.0, 20.0], [120.0, 20.0], [120.0, 56.0], [20.0, 56.0]]]),
            txts=("测试文本",),
            scores=(max(0.92, text_score),),
        )


def _build_pdf_with_mediabox(width_pt: int, height_pt: int) -> bytes:
    """Build a minimal 1-page valid PDF with no text layer and the given MediaBox."""
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width_pt} {height_pt}] "
            f"/Contents 4 0 R >>\nendobj\n"
        ).encode("ascii"),
        b"4 0 obj\n<< /Length 0 >>\nstream\n\nendstream\nendobj\n",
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


def _build_strip_scanned_pdf_with_stamp(stamp_text: str) -> bytes:
    """Build a PDF with 3 horizontal raster strips covering >=60% of page + a small text stamp."""
    strip = Image.new("RGB", (400, 120), (240, 240, 240))
    strip_buf = BytesIO()
    strip.save(strip_buf, format="JPEG")
    jpeg_bytes = strip_buf.getvalue()

    stream = (
        "q 500 0 0 180 50 560 cm /Im1 Do Q\n"
        "q 500 0 0 180 50 360 cm /Im1 Do Q\n"
        "q 500 0 0 180 50 160 cm /Im1 Do Q\n"
        f"BT /F1 12 Tf 50 760 Td ({stamp_text}) Tj ET"
    ).encode("latin-1")

    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] "
            b"/Resources << /Font << /F1 4 0 R >> /XObject << /Im1 6 0 R >> >> "
            b"/Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
        + stream
        + b"\nendstream\nendobj\n",
        (
            f"6 0 obj\n<< /Type /XObject /Subtype /Image /Width 400 /Height 120 "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(jpeg_bytes)} >>\n"
            "stream\n"
        ).encode("ascii")
        + jpeg_bytes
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


async def test_lazy_load_and_idle_unload(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[str] = []

    def _fake_create(tier: str, **_kwargs: object) -> _FakeEngine:
        created.append(tier)
        return _FakeEngine()

    monkeypatch.setattr(manager_mod, "_create_loaded_engine", _fake_create)

    mgr = OcrManager(Settings(idle_unload_seconds=1, preload_default=False, auto_orient=False))
    await mgr.start()
    try:
        assert mgr.get_health().model_loaded is False
        assert mgr.list_models()[0].loaded is False

        img_bytes = make_text_image_bytes(["Hello"])
        resp = await mgr.recognize_bytes(img_bytes)
        assert resp.text == "测试文本"
        assert created == ["fast"]
        assert mgr.get_health().model_loaded is True
        assert mgr.get_health().active_models == ["fast"]

        assert mgr.unload_idle(force=False) == []
        mgr._last_used["fast"] = time.monotonic() - 5.0
        unloaded = mgr.unload_idle(force=False)
        assert unloaded == ["fast"]
        assert mgr.get_health().model_loaded is False
    finally:
        await mgr.stop()


async def test_preload_default_on_start(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[str] = []
    monkeypatch.setattr(
        manager_mod,
        "_create_loaded_engine",
        lambda tier, **_kw: (loaded.append(tier), _FakeEngine())[1],
    )
    mgr = OcrManager(
        Settings(
            preload_default=True,
            default_model="accurate",
            idle_unload_seconds=0,
            auto_orient=False,
        )
    )
    await mgr.start()
    try:
        assert loaded == ["accurate"]
        assert mgr.get_health().active_models == ["accurate"]
    finally:
        await mgr.stop()
    assert mgr.get_health().model_loaded is False


async def test_queue_full_raises_429_source_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        manager_mod,
        "_create_loaded_engine",
        lambda _tier, **_kw: _FakeEngine(delay_s=0.25),
    )
    mgr = OcrManager(Settings(max_concurrency=1, max_queue=1, idle_unload_seconds=0, auto_orient=False))
    img_bytes = make_text_image_bytes(["Queue"])

    t1 = asyncio.create_task(mgr.recognize_bytes(img_bytes))
    await asyncio.sleep(0.04)
    t2 = asyncio.create_task(mgr.recognize_bytes(img_bytes))
    await asyncio.sleep(0.02)

    with pytest.raises(QueueFullError):
        await mgr.recognize_bytes(img_bytes)

    r1, r2 = await asyncio.gather(t1, t2)
    assert r1.text == "测试文本"
    assert r2.text == "测试文本"


async def test_invalid_inputs_and_corrupt_pdf() -> None:
    mgr = OcrManager(Settings(idle_unload_seconds=0, auto_orient=False))
    with pytest.raises(InvalidImageError):
        await mgr.recognize_bytes(b"")
    with pytest.raises(InvalidImageError):
        await mgr.recognize_bytes(b"%PDF-corrupt-content")
    with pytest.raises(ValueError):
        await mgr.recognize_bytes(b"abc", model="invalid")  # type: ignore[arg-type]

    pdf_bytes = _build_pdf_with_mediabox(600, 800)
    with pytest.raises(InvalidImageError):
        await mgr.recognize_bytes(pdf_bytes, roi=[-5, 0, 10, 10])
    with pytest.raises(InvalidImageError):
        await mgr.recognize_bytes(pdf_bytes, roi=[10, 20])  # type: ignore[arg-type]


async def test_concurrent_pdf_pdfium_lock_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        manager_mod,
        "_create_loaded_engine",
        lambda _tier, **_kw: _FakeEngine(delay_s=0.01),
    )
    mgr = OcrManager(Settings(max_concurrency=4, idle_unload_seconds=0, auto_orient=False))
    pdf_bytes = make_pdf_bytes([["Page 1"], ["Page 2"], ["Page 3"]])

    results = await asyncio.gather(*(mgr.recognize_bytes(pdf_bytes) for _ in range(6)))
    assert len(results) == 6
    for res in results:
        assert res.meta.pages == 3
        assert "测试文本" in res.text


async def test_huge_mediabox_pdf_scale_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        manager_mod,
        "_create_loaded_engine",
        lambda _tier, **_kw: _FakeEngine(),
    )
    mgr = OcrManager(Settings(max_image_side=3840, idle_unload_seconds=0, auto_orient=False))
    huge_pdf = _build_pdf_with_mediabox(2_000_000, 2_000_000)

    res = await mgr.recognize_bytes(huge_pdf)
    assert res.meta.pages == 1
    assert res.meta.width <= 3840
    assert res.meta.height <= 3840
    assert (res.meta.width * res.meta.height) <= 36_000_000


async def test_cancelled_task_keeps_semaphore_until_worker_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    worker_started = threading.Event()
    allow_finish = threading.Event()
    observed_cancel_events: list[threading.Event | None] = []

    def _slow_sync(
        _self: OcrManager,
        _data: bytes,
        *,
        cancel_event: threading.Event | None = None,
        **_kwargs: object,
    ) -> object:
        observed_cancel_events.append(cancel_event)
        worker_started.set()
        allow_finish.wait(timeout=5.0)
        raise manager_mod._CancelledOcrError("cancelled")

    monkeypatch.setattr(OcrManager, "_recognize_sync", _slow_sync)
    mgr = OcrManager(Settings(max_concurrency=1, max_queue=2, idle_unload_seconds=0, auto_orient=False))
    img_bytes = make_text_image_bytes(["CancelTest"])

    task = asyncio.create_task(mgr.recognize_bytes(img_bytes))
    await asyncio.to_thread(worker_started.wait, 2.0)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert observed_cancel_events and observed_cancel_events[0] is not None
    assert observed_cancel_events[0].is_set() is True
    # Semaphore MUST stay held while OS thread has not exited yet
    assert mgr._semaphore.locked() is True

    allow_finish.set()
    for _ in range(50):
        if not mgr._semaphore.locked():
            break
        await asyncio.sleep(0.01)
    assert mgr._semaphore.locked() is False


def test_auxiliary_idle_unload_lock_and_missing_timestamp() -> None:
    mgr = OcrManager(Settings(idle_unload_seconds=60, auto_orient=True))
    # Simulate loaded orientation session with missing _aux_last_used entry
    mgr._orientation._session = object()  # type: ignore[assignment]
    assert mgr.get_health().model_loaded is True
    assert "orientation" in mgr.get_health().active_models

    # While lock is held by active inference, non-blocking unload_idle(force=False) skips it
    assert mgr._aux_locks["orientation"].acquire(blocking=False)
    try:
        assert mgr.unload_idle(force=False) == []
        assert mgr._orientation.is_loaded is True
    finally:
        mgr._aux_locks["orientation"].release()

    # Once released, missing _aux_last_used defaults to 0.0 (never `now`) so idle unload reclaims it
    unloaded = mgr.unload_idle(force=False)
    assert unloaded == ["orientation"]
    assert mgr._orientation.is_loaded is False
    assert mgr.get_health().model_loaded is False


def test_accurate_cascade_error_and_whitespace_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    n_crops = 12

    class _MockCascadeEngine:
        use_det = True
        use_cls = False

        def __init__(self, *, mode: str) -> None:
            self.mode = mode
            self.rec_calls: list[int] = []

        def update_params(self, **_kwargs: object) -> None:
            return None

        def load_img(self, img: np.ndarray) -> np.ndarray:
            return img

        def preprocess_img(self, img: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
            return img, {}

        def detect_and_crop(self, _img: np.ndarray, _op: dict[str, object]) -> tuple[list[np.ndarray], object]:
            crops = [np.zeros((16, 48, 3), dtype=np.uint8) for _ in range(n_crops)]
            return crops, object()

        def cls_and_rotate(self, crops: list[np.ndarray]) -> tuple[list[np.ndarray], TextClsOutput]:
            return crops, TextClsOutput()

        def recognize_txt(self, crops: list[np.ndarray]) -> TextRecOutput:
            self.rec_calls.append(len(crops))
            if self.mode == "fast_error":
                raise RapidOCRError("empty fast")
            if self.mode == "fast_blank":
                txts = ["   " if i == 0 else f"fast_{i}" for i in range(len(crops))]
                scores = [0.99 if i == 0 else 0.98 for i in range(len(crops))]
                return TextRecOutput(imgs=crops, txts=tuple(txts), scores=scores, word_results=(), elapse=0.01)  # type: ignore[arg-type]
            # accurate engine
            txts = [f"acc_{i}" for i in range(len(crops))]
            scores = [0.91 for _ in range(len(crops))]
            return TextRecOutput(imgs=crops, txts=tuple(txts), scores=scores, word_results=(), elapse=0.02)  # type: ignore[arg-type]

        def build_final_output(
            self,
            _ori: np.ndarray,
            _det: object,
            _cls: object,
            rec_res: TextRecOutput,
            _crops: list[np.ndarray],
            _op: dict[str, object],
        ) -> SimpleNamespace:
            return SimpleNamespace(txts=rec_res.txts, scores=rec_res.scores)

    # 1. fast_engine raises RapidOCRError -> falls back to accurate engine
    mgr = OcrManager(Settings(idle_unload_seconds=0, auto_orient=False))
    acc_eng = _MockCascadeEngine(mode="accurate")
    fast_err_eng = _MockCascadeEngine(mode="fast_error")
    mgr._engines["accurate"] = acc_eng  # type: ignore[assignment]
    mgr._engines["fast"] = fast_err_eng  # type: ignore[assignment]
    out1 = mgr._run_accurate_cascade(acc_eng, np.zeros((100, 100, 3), dtype=np.uint8), min_score=0.5)  # type: ignore[arg-type]
    assert out1 is not None
    assert len(out1.txts) == n_crops
    assert out1.txts[0] == "acc_0"
    assert acc_eng.rec_calls == [n_crops]

    # 2. fast_engine returns high-score whitespace -> re-run by accurate engine and replaced
    acc_eng2 = _MockCascadeEngine(mode="accurate")
    fast_blank_eng = _MockCascadeEngine(mode="fast_blank")
    mgr._engines["accurate"] = acc_eng2  # type: ignore[assignment]
    mgr._engines["fast"] = fast_blank_eng  # type: ignore[assignment]
    out2 = mgr._run_accurate_cascade(acc_eng2, np.zeros((100, 100, 3), dtype=np.uint8), min_score=0.5)  # type: ignore[arg-type]
    assert out2 is not None
    assert out2.txts[0] == "acc_0"
    assert out2.txts[1] == "fast_1"
    assert acc_eng2.rec_calls == [1]


def test_direct_builtin_dir_ort_threads_and_sync_self_heal(tmp_path: Path) -> None:
    builtin_dir = tmp_path / "builtin"
    builtin_dir.mkdir()
    cache_dir = tmp_path / "cache"

    for fname in (
        "PP-OCRv6_det_small.onnx",
        "PP-OCRv6_rec_small.onnx",
        "ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx",
    ):
        (builtin_dir / fname).write_bytes(b"valid-model-bytes-" + fname.encode("ascii"))

    params = _build_rapidocr_params(
        "fast",
        model_dir=str(cache_dir),
        builtin_model_dir=str(builtin_dir),
        intra_threads=0,
    )
    assert params["Global.model_root_dir"] == str(builtin_dir.resolve())
    assert not cache_dir.exists()
    assert params["EngineConfig.onnxruntime.intra_op_num_threads"] >= 1
    assert params["EngineConfig.onnxruntime.inter_op_num_threads"] == 1

    # sync_builtin_models overwrites truncated or corrupted non-empty files
    cache_dir.mkdir()
    corrupt_target = cache_dir / "PP-OCRv6_det_small.onnx"
    corrupt_target.write_bytes(b"bad")
    sync_builtin_models(cache_dir, str(builtin_dir))
    assert corrupt_target.read_bytes() == (builtin_dir / "PP-OCRv6_det_small.onnx").read_bytes()


async def test_hybrid_pdf_strip_scan_triggers_raster_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeEngine()
    monkeypatch.setattr(manager_mod, "_create_loaded_engine", lambda _tier, **_kw: fake)

    mgr = OcrManager(Settings(idle_unload_seconds=0, auto_orient=False))
    strip_pdf = _build_strip_scanned_pdf_with_stamp("P.01")
    res = await mgr.recognize_bytes(strip_pdf)
    assert fake.calls == 1
    assert res.text == "测试文本"


async def test_roi_combined_with_zones_crops_and_offsets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(manager_mod, "_create_loaded_engine", lambda _tier, **_kw: _FakeEngine())
    mgr = OcrManager(Settings(idle_unload_seconds=0, auto_orient=False))
    img_bytes = make_text_image_bytes(["ROI Zone"], width=400, height=300)
    z_cfg = ZonesRequestConfig(z_main=parse_zone_box("0.0_0.0_1.0_1.0"))

    res = await mgr.recognize_bytes(
        img_bytes,
        roi=[50, 40, 200, 150],
        preprocess=False,
        zones_config=z_cfg,
    )
    assert res.lines
    # FakeEngine returns box at x=20..120, y=20..56 inside crop -> shifted by (+50, +40) in orig image
    assert res.lines[0].rect[0] == 70
    assert res.lines[0].rect[1] == 60
