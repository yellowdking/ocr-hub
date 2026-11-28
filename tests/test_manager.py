"""Unit tests for OcrManager lifecycle, lazy loading, idle unload, and queue bounding."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import make_text_image_bytes

import ocr_hub.manager as manager_mod
from ocr_hub.config import Settings
from ocr_hub.manager import InvalidImageError, OcrManager, QueueFullError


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


async def test_lazy_load_and_idle_unload(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[str] = []

    def _fake_create(tier: str, **_kwargs: object) -> _FakeEngine:
        created.append(tier)
        return _FakeEngine()

    monkeypatch.setattr(manager_mod, "_create_loaded_engine", _fake_create)

    mgr = OcrManager(Settings(idle_unload_seconds=1, preload_default=False))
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
    mgr = OcrManager(Settings(preload_default=True, default_model="accurate", idle_unload_seconds=0))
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
    mgr = OcrManager(Settings(max_concurrency=1, max_queue=1, idle_unload_seconds=0))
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
    mgr = OcrManager(Settings(idle_unload_seconds=0))
    with pytest.raises(InvalidImageError):
        await mgr.recognize_bytes(b"")
    with pytest.raises(InvalidImageError):
        await mgr.recognize_bytes(b"%PDF-corrupt-content")
    with pytest.raises(ValueError):
        await mgr.recognize_bytes(b"abc", model="invalid")  # type: ignore[arg-type]
