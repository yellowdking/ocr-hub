"""OCR engine lifecycle, concurrency/queue control, and image/PDF inference."""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import gc
import math
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from rapidocr import EngineType, LangCls, LangDet, LangRec, ModelType, OCRVersion, RapidOCR
from rapidocr.ch_ppocr_cls import TextClsOutput
from rapidocr.ch_ppocr_rec import TextRecOutput
from rapidocr.main import RapidOCRError

from ocr_hub import __version__
from ocr_hub.config import (
    ModelTier,
    Settings,
    get_settings,
    resolve_effective_model_dir,
    sync_builtin_models,
)
from ocr_hub.orientation import OrientationDetector, map_upright_box_to_original
from ocr_hub.preprocess import (
    InvalidImageError,
    PreparedImage,
    decode_image_bytes,
    group_visual_lines,
    maybe_invert_dark_mode,
    pil_to_bgr,
    prepare_bgr_image,
    sniff_supported_magic,
    sort_lines_reading_order,
    validate_and_crop_roi,
)
from ocr_hub.schemas import HealthResponse, LineResult, ModelInfo, OcrMeta, OcrResponse
from ocr_hub.table_markdown import LayoutTableFormatter
from ocr_hub.zones import (
    PageZoneExtract,
    ZonesRequestConfig,
    assemble_zones_payload,
    transform_pdf_rect_to_upright_px,
)

__all__ = [
    "InvalidImageError",
    "OcrManager",
    "QueueFullError",
    "preload_model",
]

PDF_POINTS_PER_INCH = 72.0
VALID_TIERS: tuple[ModelTier, ...] = ("fast", "accurate")
_SLICE_WINDOW = 2048
_SLICE_OVERLAP = 256
_SLICE_STEP = _SLICE_WINDOW - _SLICE_OVERLAP
_SLICE_MAX_SHORT_SIDE = 1920
_CASCADE_CROP_THRESHOLD = 10
_CASCADE_REC_CONF_THRESHOLD = 0.96


class QueueFullError(RuntimeError):
    """Raised when the number of waiting OCR tasks reaches max_queue."""


@dataclass(slots=True)
class _SliceCandidate:
    xyxy: tuple[float, float, float, float]
    box: list[list[float]]
    text: str
    score: float
    edge_dist: float
    slice_idx: int


def _build_rapidocr_params(
    tier: ModelTier,
    *,
    model_dir: str = "",
    builtin_model_dir: str = "",
    max_image_side: int = 3840,
    intra_threads: int = 0,
) -> dict[str, Any]:
    """Construct verified RapidOCR v3 configuration overrides for the requested tier."""
    if tier not in VALID_TIERS:
        raise ValueError(f"Unsupported model tier: {tier!r}")

    rec_det_model_type = ModelType.SMALL if tier == "fast" else ModelType.MEDIUM
    effective_dir = resolve_effective_model_dir(model_dir)
    effective_dir.mkdir(parents=True, exist_ok=True)
    sync_builtin_models(effective_dir, builtin_model_dir)

    params: dict[str, Any] = {
        "Global.use_preprocess_img": False,
        "Global.text_score": 0.0,
        "Global.max_side_len": max(736, int(max_image_side)),
        "Global.log_level": "warning",
        "Global.model_root_dir": str(effective_dir),
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Det.lang_type": LangDet.CH,
        "Det.model_type": rec_det_model_type,
        "Det.limit_type": "max",
        "Det.limit_side_len": 1920 if tier == "fast" else 1600,
        "Det.unclip_ratio": 1.8,
        "Cls.engine_type": EngineType.ONNXRUNTIME,
        "Cls.ocr_version": OCRVersion.PPOCRV5,
        "Cls.lang_type": LangCls.CH,
        "Cls.model_type": ModelType.MOBILE,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Rec.lang_type": LangRec.CH,
        "Rec.model_type": rec_det_model_type,
        "Rec.rec_batch_num": 6 if tier == "fast" else 1,
    }

    if intra_threads > 0:
        cpu_limit = os.cpu_count() or intra_threads
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = max(1, min(int(intra_threads), cpu_limit))

    return params


def _create_loaded_engine(
    tier: ModelTier,
    *,
    model_dir: str = "",
    builtin_model_dir: str = "",
    max_image_side: int = 3840,
    intra_threads: int = 0,
) -> RapidOCR:
    """Create a RapidOCR instance and eagerly load det, cls, and rec ONNX sessions."""
    params = _build_rapidocr_params(
        tier,
        model_dir=model_dir,
        builtin_model_dir=builtin_model_dir,
        max_image_side=max_image_side,
        intra_threads=intra_threads,
    )
    engine = RapidOCR(params=params)
    engine._load_det_model()
    engine._load_cls_model()
    engine._load_rec_model()
    return engine


def preload_model(tier: str = "fast", model_dir: str = "") -> None:
    """Pre-download and validate ONNX model weights for 'fast', 'accurate', or 'all'."""
    if tier not in ("fast", "accurate", "all"):
        raise ValueError(f"Unsupported preload target: {tier!r}")

    settings = get_settings()
    effective_dir = (model_dir or settings.model_dir).strip()
    builtin_dir = settings.builtin_model_dir

    tiers: tuple[ModelTier, ...] = VALID_TIERS if tier == "all" else (tier,)  # type: ignore[assignment]
    for target_tier in tiers:
        engine = _create_loaded_engine(
            target_tier,
            model_dir=effective_dir,
            builtin_model_dir=builtin_dir,
            max_image_side=settings.max_image_side,
            intra_threads=1,
        )
        del engine

    if tier == "all":
        ori = OrientationDetector(
            model_dir=effective_dir,
            builtin_model_dir=builtin_dir,
            intra_threads=1,
        )
        ori.ensure_loaded()
        ori.unload()

        fmt = LayoutTableFormatter(
            model_dir=effective_dir,
            builtin_model_dir=builtin_dir,
            intra_threads=1,
        )
        fmt.ensure_loaded()
        fmt.unload()

    gc.collect()


def _box_xyxy(box: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    xs = [float(pt[0]) for pt in box]
    ys = [float(pt[1]) for pt in box]
    return min(xs), min(ys), max(xs), max(ys)


def _xyxy_to_rect(xyxy: Sequence[float], max_w: int, max_h: int) -> list[int]:
    x1 = max(0, min(max_w, math.floor(xyxy[0])))
    y1 = max(0, min(max_h, math.floor(xyxy[1])))
    x2 = max(x1, min(max_w, math.ceil(xyxy[2])))
    y2 = max(y1, min(max_h, math.ceil(xyxy[3])))
    return [x1, y1, x2 - x1, y2 - y1]


def _deduplicate_seam_candidates(
    candidates: list[_SliceCandidate],
    *,
    cuts: list[float],
    vertical: bool,
) -> list[_SliceCandidate]:
    """Deduplicate overlapping OCR boxes in [cut - 256, cut + 256] slice seam bands."""
    if len(candidates) <= 1 or not cuts:
        return candidates

    def _in_seam(xyxy: tuple[float, float, float, float]) -> bool:
        c_axis = 0.5 * (xyxy[1] + xyxy[3]) if vertical else 0.5 * (xyxy[0] + xyxy[2])
        return any(abs(c_axis - cut) <= float(_SLICE_OVERLAP) for cut in cuts)

    # Prefer boxes farther from interior slice edges, then higher score, then longer text
    ordered = sorted(
        candidates,
        key=lambda c: (-c.edge_dist, -c.score, -len(c.text)),
    )
    kept: list[_SliceCandidate] = []
    for cand in ordered:
        ax1, ay1, ax2, ay2 = cand.xyxy
        area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
        cand_in_seam = _in_seam(cand.xyxy)
        duplicate = False

        for prev in kept:
            if prev.slice_idx == cand.slice_idx:
                continue
            if not (cand_in_seam or _in_seam(prev.xyxy)):
                continue

            bx1, by1, bx2, by2 = prev.xyxy
            ix1 = max(ax1, bx1)
            iy1 = max(ay1, by1)
            ix2 = min(ax2, bx2)
            iy2 = min(ay2, by2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue

            inter = (ix2 - ix1) * (iy2 - iy1)
            area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
            iou = inter / (area_a + area_b - inter)
            cont = inter / min(area_a, area_b)

            y_ov = (iy2 - iy1) / max(1e-6, min(ay2 - ay1, by2 - by1))
            x_ov = (ix2 - ix1) / max(1e-6, min(ax2 - ax1, bx2 - bx1))
            span_ov = y_ov if vertical else x_ov
            txt_sim = difflib.SequenceMatcher(None, cand.text, prev.text).ratio()

            if iou > 0.45 or (cont > 0.65 and (span_ov > 0.5 or txt_sim >= 0.6)):
                duplicate = True
                break

        if not duplicate:
            kept.append(cand)

    return kept


def _validate_roi_bounds(
    roi: Sequence[int] | None,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Validate [x, y, w, h] ROI against (width, height) and return clipped (x, y, x2, y2)."""
    if roi is None:
        return None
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
    if x >= width or y >= height:
        raise InvalidImageError("ROI origin lies outside image bounds")
    x2 = min(width, x + w)
    y2 = min(height, y + h)
    if x2 <= x or y2 <= y:
        raise InvalidImageError("ROI crop area is empty")
    return x, y, x2, y2


def _render_pdf_page_bgr(page: pdfium.PdfPage, scale: float) -> np.ndarray:
    """Render a PDFium page at `scale`, closing `bitmap` and freeing intermediate PIL image immediately."""
    bitmap = page.render(scale=scale)
    try:
        pil_img = bitmap.to_pil()
    finally:
        bitmap.close()
    bgr = pil_to_bgr(pil_img)
    del pil_img
    return bgr


def _pdf_page_upright_pts(page: pdfium.PdfPage) -> tuple[float, float]:
    bx0, by0, bx1, by1 = page.get_bbox()
    uw = max(1e-6, float(bx1 - bx0))
    uh = max(1e-6, float(by1 - by0))
    rot = int(page.get_rotation() or 0) % 360
    if rot in (90, 270):
        return uh, uw
    return uw, uh


class OcrManager:
    """Manages ONNX OCR sessions, concurrency/queueing, idle unload, and inference."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._started_at = time.monotonic()
        self._engines: dict[ModelTier, RapidOCR] = {}
        self._last_used: dict[ModelTier, float] = {}
        self._aux_last_used: dict[str, float] = {}
        self._model_locks: dict[ModelTier, threading.Lock] = {
            "fast": threading.Lock(),
            "accurate": threading.Lock(),
        }
        self._state_lock = threading.Lock()
        self._semaphore = asyncio.Semaphore(max(1, self.settings.max_concurrency))
        self._waiting_count = 0
        self._idle_task: asyncio.Task[None] | None = None

        self._orientation = OrientationDetector(
            model_dir=self.settings.model_dir,
            builtin_model_dir=self.settings.builtin_model_dir,
            intra_threads=self.settings.intra_threads,
        )
        self._table_formatter = LayoutTableFormatter(
            model_dir=self.settings.model_dir,
            builtin_model_dir=self.settings.builtin_model_dir,
            intra_threads=self.settings.intra_threads,
        )

    async def start(self) -> None:
        """Start background idle-unload monitor and optionally preload default model."""
        if self.settings.preload_default:
            await asyncio.to_thread(self._get_or_load_engine, self.settings.default_model)

        if self.settings.idle_unload_seconds > 0 and self._idle_task is None:
            self._idle_task = asyncio.create_task(self._idle_monitor_loop())

    async def stop(self) -> None:
        """Stop background tasks and release all loaded models."""
        if self._idle_task is not None:
            self._idle_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._idle_task
            self._idle_task = None

        await asyncio.to_thread(self.unload_idle, True)

    async def _idle_monitor_loop(self) -> None:
        interval = min(15.0, max(1.0, float(self.settings.idle_unload_seconds) / 2.0))
        while True:
            await asyncio.sleep(interval)
            await asyncio.to_thread(self.unload_idle, False)

    def _get_or_load_engine(self, tier: ModelTier) -> RapidOCR:
        if tier not in VALID_TIERS:
            raise ValueError(f"Unsupported model tier: {tier!r}")

        with self._state_lock:
            existing = self._engines.get(tier)
            if existing is not None:
                self._last_used[tier] = time.monotonic()
                return existing

        engine = _create_loaded_engine(
            tier,
            model_dir=self.settings.model_dir,
            builtin_model_dir=self.settings.builtin_model_dir,
            max_image_side=self.settings.max_image_side,
            intra_threads=self.settings.intra_threads,
        )
        with self._state_lock:
            self._engines[tier] = engine
            self._last_used[tier] = time.monotonic()
        return engine

    def _run_accurate_cascade(
        self,
        engine: RapidOCR,
        img_bgr: np.ndarray,
        *,
        min_score: float,
    ) -> Any:
        """Run accurate Det + Cls, cascading Rec from fast->accurate when >10 crops."""
        engine.update_params(text_score=min_score)
        ori_img = engine.load_img(img_bgr)
        img, op_record = engine.preprocess_img(ori_img)

        if engine.use_det:
            try:
                cropped_img_list, det_res = engine.detect_and_crop(img, op_record)
            except RapidOCRError:
                return None
        else:
            return engine(img_bgr, text_score=min_score)

        if engine.use_cls:
            try:
                cls_img_list, cls_res = engine.cls_and_rotate(cropped_img_list)
            except RapidOCRError:
                return None
        else:
            cls_img_list = cropped_img_list
            cls_res = TextClsOutput()

        if not cls_img_list:
            return None

        if len(cls_img_list) <= _CASCADE_CROP_THRESHOLD:
            try:
                rec_res = engine.recognize_txt(cls_img_list)
            except RapidOCRError:
                return None
        else:
            with self._model_locks["fast"]:
                fast_engine = self._get_or_load_engine("fast")
                try:
                    fast_rec = fast_engine.recognize_txt(cls_img_list)
                except RapidOCRError:
                    return None
                with self._state_lock:
                    self._last_used["fast"] = time.monotonic()

            low_idxs = [
                i
                for i, sc in enumerate(fast_rec.scores or ())
                if float(sc) < _CASCADE_REC_CONF_THRESHOLD
            ]
            if not low_idxs:
                rec_res = fast_rec
            else:
                sub_imgs = [cls_img_list[i] for i in low_idxs]
                try:
                    acc_rec = engine.recognize_txt(sub_imgs)
                except RapidOCRError:
                    acc_rec = None

                if acc_rec is not None and acc_rec.txts is not None:
                    merged_txts = list(fast_rec.txts or ())
                    merged_scores = list(fast_rec.scores or ())
                    merged_words = list(fast_rec.word_results or ())
                    acc_words = list(acc_rec.word_results or ())
                    for k, orig_i in enumerate(low_idxs):
                        if k >= len(acc_rec.txts):
                            break
                        if float(acc_rec.scores[k]) >= float(merged_scores[orig_i]):
                            merged_txts[orig_i] = acc_rec.txts[k]
                            merged_scores[orig_i] = acc_rec.scores[k]
                            if k < len(acc_words) and orig_i < len(merged_words):
                                merged_words[orig_i] = acc_words[k]
                    rec_res = TextRecOutput(
                        imgs=cls_img_list,
                        txts=tuple(merged_txts),  # type: ignore[arg-type]
                        scores=merged_scores,
                        word_results=tuple(merged_words),  # type: ignore[arg-type]
                        elapse=(fast_rec.elapse or 0.0) + (acc_rec.elapse or 0.0),
                    )
                else:
                    rec_res = fast_rec

        return engine.build_final_output(ori_img, det_res, cls_res, rec_res, cropped_img_list, op_record)

    def _run_engine_on_prepared(
        self,
        prepared: PreparedImage,
        *,
        tier: ModelTier,
        min_score: float,
    ) -> Any:
        lock = self._model_locks[tier]
        with lock:
            engine = self._get_or_load_engine(tier)
            if (
                tier == "accurate"
                and hasattr(engine, "detect_and_crop")
                and hasattr(engine, "cls_and_rotate")
                and hasattr(engine, "recognize_txt")
                and hasattr(engine, "build_final_output")
            ):
                output = self._run_accurate_cascade(engine, prepared.image, min_score=min_score)
            else:
                output = engine(prepared.image, text_score=min_score)
            with self._state_lock:
                self._last_used[tier] = time.monotonic()
        return output

    def _infer_prepared_to_lines(
        self,
        prepared: PreparedImage,
        *,
        tier: ModelTier,
        min_score: float,
        page_num: int,
    ) -> list[LineResult]:
        output = self._run_engine_on_prepared(prepared, tier=tier, min_score=min_score)
        if (
            output is None
            or getattr(output, "boxes", None) is None
            or getattr(output, "txts", None) is None
            or getattr(output, "scores", None) is None
            or len(output.txts) == 0
        ):
            return []

        lines: list[LineResult] = []
        for raw_box, txt, score in zip(output.boxes, output.txts, output.scores):
            score_val = float(score)
            if score_val < min_score:
                continue
            clean_txt = str(txt).strip()
            if not clean_txt:
                continue
            box, rect = prepared.map_box(raw_box)
            lines.append(
                LineResult(
                    text=clean_txt,
                    score=round(score_val, 4),
                    box=box,
                    rect=rect,
                    page=page_num,
                )
            )
        return lines

    def _infer_prepared_page(
        self,
        prepared: PreparedImage,
        *,
        tier: ModelTier,
        sort: bool,
        min_score: float,
        page_num: int,
    ) -> tuple[list[LineResult], str]:
        """Run OCR on a prepared image and optionally sort into reading order."""
        raw_lines = self._infer_prepared_to_lines(
            prepared,
            tier=tier,
            min_score=min_score,
            page_num=page_num,
        )
        if not raw_lines:
            return [], ""
        if sort:
            return sort_lines_reading_order(raw_lines)
        return raw_lines, "\n".join(item.text for item in raw_lines)

    def _infer_sliced_bgr(
        self,
        work_bgr: np.ndarray,
        *,
        tier: ModelTier,
        min_score: float,
        page_num: int,
    ) -> list[LineResult]:
        """Run sliding-window OCR on long screenshots and deduplicate seam overlaps."""
        work_for_ocr = maybe_invert_dark_mode(work_bgr)
        orig_h, orig_w = work_for_ocr.shape[:2]
        vertical = orig_h >= orig_w
        short_dim = orig_w if vertical else orig_h

        if short_dim > _SLICE_MAX_SHORT_SIDE:
            scale = float(_SLICE_MAX_SHORT_SIDE) / float(short_dim)
            scaled_w = max(1, round(orig_w * scale))
            scaled_h = max(1, round(orig_h * scale))
            scaled = cv2.resize(work_for_ocr, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
            sx = float(scaled_w) / float(orig_w)
            sy = float(scaled_h) / float(orig_h)
        else:
            scaled = work_for_ocr
            scaled_h, scaled_w = orig_h, orig_w
            sx, sy = 1.0, 1.0

        axis_len = scaled_h if vertical else scaled_w
        intervals: list[tuple[int, int]] = []
        pos = 0
        while pos < axis_len:
            end = min(axis_len, pos + _SLICE_WINDOW)
            intervals.append((pos, end))
            if end >= axis_len:
                break
            pos += _SLICE_STEP

        cuts = [0.5 * float(intervals[i + 1][0] + intervals[i][1]) for i in range(len(intervals) - 1)]

        candidates: list[_SliceCandidate] = []
        for slice_idx, (s_start, s_end) in enumerate(intervals):
            slice_bgr = (
                np.ascontiguousarray(scaled[s_start:s_end, :])
                if vertical
                else np.ascontiguousarray(scaled[:, s_start:s_end])
            )
            prepared_sl = prepare_bgr_image(
                slice_bgr,
                roi=None,
                preprocess=True,
                max_image_side=self.settings.max_image_side,
                invert_dark=False,
            )
            sl_lines = self._infer_prepared_to_lines(
                prepared_sl,
                tier=tier,
                min_score=min_score,
                page_num=page_num,
            )
            for item in sl_lines:
                shifted_box = [
                    [
                        pt[0] if vertical else pt[0] + float(s_start),
                        pt[1] + float(s_start) if vertical else pt[1],
                    ]
                    for pt in item.box
                ]
                xyxy = _box_xyxy(shifted_box)
                c_axis = 0.5 * (xyxy[1] + xyxy[3]) if vertical else 0.5 * (xyxy[0] + xyxy[2])
                d_left = (c_axis - float(s_start)) if slice_idx > 0 else float("inf")
                d_right = (float(s_end) - c_axis) if (slice_idx + 1) < len(intervals) else float("inf")
                edge_dist = min(d_left, d_right)
                candidates.append(
                    _SliceCandidate(
                        xyxy=xyxy,
                        box=shifted_box,
                        text=item.text,
                        score=item.score,
                        edge_dist=edge_dist,
                        slice_idx=slice_idx,
                    )
                )

        deduped = _deduplicate_seam_candidates(candidates, cuts=cuts, vertical=vertical)
        final_lines: list[LineResult] = []
        for cand in deduped:
            orig_box = [
                [
                    round(min(max(0.0, pt[0] / sx), float(orig_w)), 2),
                    round(min(max(0.0, pt[1] / sy), float(orig_h)), 2),
                ]
                for pt in cand.box
            ]
            orig_xyxy = _box_xyxy(orig_box)
            final_lines.append(
                LineResult(
                    text=cand.text,
                    score=cand.score,
                    box=orig_box,
                    rect=_xyxy_to_rect(orig_xyxy, orig_w, orig_h),
                    page=page_num,
                )
            )
        return final_lines

    def _orient_bgr(self, bgr: np.ndarray) -> tuple[np.ndarray, int]:
        if not self.settings.auto_orient:
            return bgr, 0
        oriented, angle = self._orientation.detect_and_orient(bgr)
        if self._orientation.is_loaded:
            with self._state_lock:
                self._aux_last_used["orientation"] = time.monotonic()
        return oriented, angle

    def _format_page_markdown(self, bgr: np.ndarray, lines: Sequence[LineResult]) -> str:
        md = self._table_formatter.format_page(bgr, lines)
        if self._table_formatter.is_loaded:
            with self._state_lock:
                self._aux_last_used["table_markdown"] = time.monotonic()
        return md

    def _crop_and_format_markdown(
        self,
        full_bgr: np.ndarray,
        lines: Sequence[LineResult],
        crop_bounds: tuple[int, int, int, int] | None = None,
    ) -> str:
        """Crop `full_bgr` and shift `lines` into crop-local coordinates before table/layout formatting."""
        if not lines:
            return ""
        if crop_bounds is None:
            return self._format_page_markdown(full_bgr, lines)

        bh, bw = full_bgr.shape[:2]
        rx1 = max(0, min(bw - 1, int(crop_bounds[0])))
        ry1 = max(0, min(bh - 1, int(crop_bounds[1])))
        rx2 = max(rx1 + 1, min(bw, int(crop_bounds[2])))
        ry2 = max(ry1 + 1, min(bh, int(crop_bounds[3])))
        if rx1 == 0 and ry1 == 0 and rx2 == bw and ry2 == bh:
            return self._format_page_markdown(full_bgr, lines)

        sub_bgr = np.ascontiguousarray(full_bgr[ry1:ry2, rx1:rx2])
        cw = rx2 - rx1
        ch = ry2 - ry1
        shifted: list[LineResult] = []
        for ln in lines:
            s_box = [
                [
                    round(min(max(0.0, float(pt[0]) - float(rx1)), float(cw)), 2),
                    round(min(max(0.0, float(pt[1]) - float(ry1)), float(ch)), 2),
                ]
                for pt in ln.box
            ]
            s_xyxy = _box_xyxy(s_box)
            shifted.append(
                LineResult(
                    text=ln.text,
                    score=ln.score,
                    box=s_box,
                    rect=_xyxy_to_rect(s_xyxy, cw, ch),
                    page=ln.page,
                )
            )
        return self._format_page_markdown(sub_bgr, shifted)

    def _format_native_pdf_markdown(
        self,
        page: pdfium.PdfPage,
        lines: Sequence[LineResult],
        *,
        eff_scale: float,
        rot_w_pt: float,
        rot_h_pt: float,
        fallback_text: str,
        crop_bounds: tuple[int, int, int, int] | None = None,
    ) -> str:
        """Fast-path single-column native PDF prose; otherwise render at `<=1280px` for table formatting."""
        if not lines:
            return ""

        rows = group_visual_lines(lines)
        if all(len(r) == 1 for r in rows):
            return fallback_text

        md_scale = min(eff_scale, 1280.0 / max(rot_w_pt, rot_h_pt, 1.0))
        md_bgr = _render_pdf_page_bgr(page, md_scale)
        mh, mw = md_bgr.shape[:2]
        ratio = md_scale / max(1e-6, eff_scale)

        if abs(ratio - 1.0) <= 1e-4:
            scaled_lines = list(lines)
            scaled_crop = crop_bounds
        else:
            scaled_lines = []
            for ln in lines:
                s_box = [
                    [
                        round(min(max(0.0, float(pt[0]) * ratio), float(mw)), 2),
                        round(min(max(0.0, float(pt[1]) * ratio), float(mh)), 2),
                    ]
                    for pt in ln.box
                ]
                s_xyxy = _box_xyxy(s_box)
                scaled_lines.append(
                    LineResult(
                        text=ln.text,
                        score=ln.score,
                        box=s_box,
                        rect=_xyxy_to_rect(s_xyxy, mw, mh),
                        page=ln.page,
                    )
                )
            scaled_crop = (
                (
                    max(0, min(mw - 1, math.floor(crop_bounds[0] * ratio))),
                    max(0, min(mh - 1, math.floor(crop_bounds[1] * ratio))),
                    max(1, min(mw, math.ceil(crop_bounds[2] * ratio))),
                    max(1, min(mh, math.ceil(crop_bounds[3] * ratio))),
                )
                if crop_bounds is not None
                else None
            )

        out_md = self._crop_and_format_markdown(md_bgr, scaled_lines, scaled_crop)
        del md_bgr
        return out_md

    @staticmethod
    def _order_zone_bucket(
        bucket: list[LineResult],
        *,
        sort: bool,
    ) -> tuple[list[LineResult], str]:
        if not bucket:
            return [], ""
        if sort:
            return sort_lines_reading_order(bucket)
        return bucket, "\n".join(item.text for item in bucket)

    def _partition_upright_lines_by_zones(
        self,
        upright_lines: Sequence[LineResult],
        *,
        pw: int,
        ph: int,
        p_orig: int,
        zones_cfg: ZonesRequestConfig,
        sort: bool,
        expect_portrait: bool = True,
    ) -> tuple[
        list[LineResult],
        str,
        tuple[int, int, int, int] | None,
        list[LineResult],
        str,
        list[LineResult],
        str,
    ]:
        r_main = (
            zones_cfg.z_main.resolve_pixel_bounds(
                pw,
                ph,
                p_orig=p_orig,
                mirror=zones_cfg.mirror,
                expect_portrait=expect_portrait,
            )
            if zones_cfg.z_main is not None
            else None
        )
        r_hdr = (
            zones_cfg.z_header.resolve_pixel_bounds(
                pw,
                ph,
                p_orig=p_orig,
                mirror=zones_cfg.mirror,
                expect_portrait=expect_portrait,
            )
            if zones_cfg.z_header is not None
            else None
        )
        r_ftr = (
            zones_cfg.z_footer.resolve_pixel_bounds(
                pw,
                ph,
                p_orig=p_orig,
                mirror=zones_cfg.mirror,
                expect_portrait=expect_portrait,
            )
            if zones_cfg.z_footer is not None
            else None
        )

        def _in_rect(rect_b: tuple[int, int, int, int] | None, cx: float, cy: float) -> bool:
            return rect_b is not None and rect_b[0] <= cx <= rect_b[2] and rect_b[1] <= cy <= rect_b[3]

        b_main: list[LineResult] = []
        b_hdr: list[LineResult] = []
        b_ftr: list[LineResult] = []
        for ln in upright_lines:
            x1, y1, x2, y2 = _box_xyxy(ln.box)
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            if _in_rect(r_main, cx, cy):
                b_main.append(ln)
            elif _in_rect(r_hdr, cx, cy):
                b_hdr.append(ln)
            elif _in_rect(r_ftr, cx, cy):
                b_ftr.append(ln)

        ord_main, txt_main = self._order_zone_bucket(b_main, sort=sort)
        ord_hdr, txt_hdr = self._order_zone_bucket(b_hdr, sort=sort)
        ord_ftr, txt_ftr = self._order_zone_bucket(b_ftr, sort=sort)
        return ord_main, txt_main, r_main, ord_hdr, txt_hdr, ord_ftr, txt_ftr

    def _infer_upright_work_bgr(
        self,
        work_bgr: np.ndarray,
        *,
        tier: ModelTier,
        preprocess: bool,
        min_score: float,
        page_num: int,
    ) -> list[LineResult]:
        work_h, work_w = work_bgr.shape[:2]
        long_side = max(work_h, work_w)
        short_side = max(1, min(work_h, work_w))
        should_slice = (
            preprocess
            and self.settings.enable_slice
            and long_side > 2560
            and (float(long_side) / float(short_side)) >= 2.8
        )
        if should_slice:
            return self._infer_sliced_bgr(
                work_bgr,
                tier=tier,
                min_score=min_score,
                page_num=page_num,
            )
        prepared = prepare_bgr_image(
            work_bgr,
            roi=None,
            preprocess=preprocess,
            max_image_side=self.settings.max_image_side,
        )
        return self._infer_prepared_to_lines(
            prepared,
            tier=tier,
            min_score=min_score,
            page_num=page_num,
        )

    def _process_bgr_page_zones(
        self,
        orig_bgr: np.ndarray,
        *,
        tier: ModelTier,
        zones_cfg: ZonesRequestConfig,
        sort: bool,
        preprocess: bool,
        min_score: float,
        p_orig: int,
        format_markdown: bool,
        expect_portrait: bool | None = None,
    ) -> tuple[list[LineResult], PageZoneExtract, int, int]:
        """Single-pass whole-page orient + single-pass OCR + multi-zone partitioning."""
        orig_h, orig_w = orig_bgr.shape[:2]
        work_bgr, angle_applied = self._orient_bgr(orig_bgr)
        work_h, work_w = work_bgr.shape[:2]
        eff_expect_portrait = (work_w <= work_h * 1.05) if expect_portrait is None else bool(expect_portrait)

        active_rects: list[tuple[int, int, int, int]] = []
        for z_box in (zones_cfg.z_main, zones_cfg.z_header, zones_cfg.z_footer):
            if z_box is not None:
                active_rects.append(
                    z_box.resolve_pixel_bounds(
                        work_w,
                        work_h,
                        p_orig=p_orig,
                        mirror=zones_cfg.mirror,
                        expect_portrait=eff_expect_portrait,
                    )
                )

        if not active_rects:
            empty_ext = PageZoneExtract(page_orig=p_orig, main_markdown="" if format_markdown else None)
            return [], empty_ext, orig_w, orig_h

        ux1 = min(r[0] for r in active_rects)
        uy1 = min(r[1] for r in active_rects)
        ux2 = max(r[2] for r in active_rects)
        uy2 = max(r[3] for r in active_rects)
        uw = ux2 - ux1
        uh = uy2 - uy1

        # Crop to union bbox only when safe from narrow-strip slice/upscale misfires
        use_union_crop = (
            (uw * uh) <= int(0.90 * work_w * work_h)
            and min(uw, uh) >= 160
            and (float(max(uw, uh)) / float(max(1, min(uw, uh)))) < 2.8
        )
        if use_union_crop:
            infer_bgr = np.ascontiguousarray(work_bgr[uy1:uy2, ux1:ux2])
            ox, oy = ux1, uy1
        else:
            infer_bgr = work_bgr
            ox, oy = 0, 0

        raw_lines = self._infer_upright_work_bgr(
            infer_bgr,
            tier=tier,
            preprocess=preprocess,
            min_score=min_score,
            page_num=p_orig,
        )
        if ox != 0 or oy != 0:
            upright_lines: list[LineResult] = []
            for ln in raw_lines:
                shifted_box = [
                    [
                        round(min(max(0.0, float(pt[0]) + float(ox)), float(work_w)), 2),
                        round(min(max(0.0, float(pt[1]) + float(oy)), float(work_h)), 2),
                    ]
                    for pt in ln.box
                ]
                s_xyxy = _box_xyxy(shifted_box)
                upright_lines.append(
                    LineResult(
                        text=ln.text,
                        score=ln.score,
                        box=shifted_box,
                        rect=_xyxy_to_rect(s_xyxy, work_w, work_h),
                        page=p_orig,
                    )
                )
        else:
            upright_lines = raw_lines

        ord_main, txt_main, r_main, ord_hdr, txt_hdr, ord_ftr, txt_ftr = (
            self._partition_upright_lines_by_zones(
                upright_lines,
                pw=work_w,
                ph=work_h,
                p_orig=p_orig,
                zones_cfg=zones_cfg,
                sort=sort,
                expect_portrait=eff_expect_portrait,
            )
        )

        md_main: str | None = None
        if format_markdown:
            md_main = (
                self._crop_and_format_markdown(work_bgr, ord_main, r_main)
                if (ord_main and r_main is not None)
                else txt_main
            )

        primary_upright = ord_main if zones_cfg.z_main is not None else [*ord_hdr, *ord_ftr]
        if angle_applied == 0:
            mapped_lines = list(primary_upright)
        else:
            mapped_lines = []
            for ln in primary_upright:
                m_box, m_rect = map_upright_box_to_original(ln.box, angle_applied, orig_w, orig_h)
                mapped_lines.append(
                    LineResult(
                        text=ln.text,
                        score=ln.score,
                        box=m_box,
                        rect=m_rect,
                        page=p_orig,
                    )
                )

        extract = PageZoneExtract(
            page_orig=p_orig,
            main_text=txt_main,
            main_markdown=md_main,
            main_lines=ord_main,
            main_zone_width=(r_main[2] - r_main[0]) if r_main is not None else 0,
            header_text=txt_hdr,
            footer_text=txt_ftr,
        )
        return mapped_lines, extract, orig_w, orig_h

    def _process_bgr_page(
        self,
        orig_bgr: np.ndarray,
        *,
        tier: ModelTier,
        roi: Sequence[int] | None,
        sort: bool,
        preprocess: bool,
        min_score: float,
        page_num: int,
        format_markdown: bool,
    ) -> tuple[list[LineResult], str, str | None, int, int]:
        """Run orientation, slicing or standard prep, OCR, reading order, and box un-mapping."""
        orig_h, orig_w = orig_bgr.shape[:2]
        cropped_bgr, crop_x, crop_y = validate_and_crop_roi(orig_bgr, roi)
        crop_h, crop_w = cropped_bgr.shape[:2]

        work_bgr, angle_applied = self._orient_bgr(cropped_bgr)
        work_h, work_w = work_bgr.shape[:2]

        long_side = max(work_h, work_w)
        short_side = max(1, min(work_h, work_w))
        should_slice = (
            preprocess
            and self.settings.enable_slice
            and long_side > 2560
            and (float(long_side) / float(short_side)) >= 2.8
        )

        if should_slice:
            upright_lines = self._infer_sliced_bgr(
                work_bgr,
                tier=tier,
                min_score=min_score,
                page_num=page_num,
            )
        else:
            prepared = prepare_bgr_image(
                work_bgr,
                roi=None,
                preprocess=preprocess,
                max_image_side=self.settings.max_image_side,
            )
            upright_lines = self._infer_prepared_to_lines(
                prepared,
                tier=tier,
                min_score=min_score,
                page_num=page_num,
            )

        if not upright_lines:
            return [], "", ("" if format_markdown else None), orig_w, orig_h

        if sort:
            ordered_upright, page_text = sort_lines_reading_order(upright_lines)
        else:
            ordered_upright = upright_lines
            page_text = "\n".join(item.text for item in ordered_upright)

        page_md = self._format_page_markdown(work_bgr, ordered_upright) if format_markdown else None

        if angle_applied == 0 and crop_x == 0 and crop_y == 0:
            return ordered_upright, page_text, page_md, orig_w, orig_h

        mapped_lines: list[LineResult] = []
        for line in ordered_upright:
            if angle_applied != 0:
                box, rect = map_upright_box_to_original(line.box, angle_applied, crop_w, crop_h)
            else:
                box = [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in line.box]
                rect = list(line.rect)

            if crop_x != 0 or crop_y != 0:
                box = [
                    [
                        round(min(max(0.0, pt[0] + float(crop_x)), float(orig_w)), 2),
                        round(min(max(0.0, pt[1] + float(crop_y)), float(orig_h)), 2),
                    ]
                    for pt in box
                ]
                rect = _xyxy_to_rect(_box_xyxy(box), orig_w, orig_h)

            mapped_lines.append(
                LineResult(
                    text=line.text,
                    score=line.score,
                    box=box,
                    rect=rect,
                    page=line.page,
                )
            )

        return mapped_lines, page_text, page_md, orig_w, orig_h

    def _recognize_sync(
        self,
        data: bytes,
        *,
        tier: ModelTier,
        roi: list[int] | tuple[int, int, int, int] | None,
        sort: bool,
        preprocess: bool,
        min_score: float,
        format_markdown: bool = False,
        zones_config: ZonesRequestConfig | None = None,
    ) -> OcrResponse:
        t0 = time.perf_counter()
        if not data:
            raise InvalidImageError("Empty input bytes")
        if not sniff_supported_magic(data):
            raise InvalidImageError("不支持的文件格式")

        effective_min_score = max(0.0, min(1.0, float(min_score)))
        zones_payload: dict[str, Any] | None = None

        if data[:5] == b"%PDF-":
            lines, text, md_text, zones_payload, orig_w, orig_h, pages = self._recognize_pdf_sync(
                data,
                tier=tier,
                roi=roi,
                sort=sort,
                preprocess=preprocess,
                min_score=effective_min_score,
                format_markdown=format_markdown,
                zones_config=zones_config,
            )
        else:
            rgb = decode_image_bytes(data)
            orig_bgr = pil_to_bgr(rgb)
            if zones_config is not None and zones_config.has_zones:
                p_orig = zones_config.resolve_image_orig_page()
                lines, page_ext, orig_w, orig_h = self._process_bgr_page_zones(
                    orig_bgr,
                    tier=tier,
                    zones_cfg=zones_config,
                    sort=sort,
                    preprocess=preprocess,
                    min_score=effective_min_score,
                    p_orig=p_orig,
                    format_markdown=format_markdown,
                )
                zones_payload = assemble_zones_payload([page_ext], include_markdown=format_markdown)
                if zones_config.z_main is not None:
                    text = str(zones_payload["main"]["text"])
                    md_text = str(zones_payload["main"].get("markdown", "")) if format_markdown else None
                else:
                    text = str(zones_payload["merged"]["text"])
                    md_text = str(zones_payload["merged"].get("markdown", "")) if format_markdown else None
            else:
                p_orig = zones_config.resolve_image_orig_page() if zones_config is not None else 1
                lines, text, md_text, orig_w, orig_h = self._process_bgr_page(
                    orig_bgr,
                    tier=tier,
                    roi=roi,
                    sort=sort,
                    preprocess=preprocess,
                    min_score=effective_min_score,
                    page_num=p_orig,
                    format_markdown=format_markdown,
                )
            pages = 1

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        resp_kwargs: dict[str, Any] = {
            "text": text,
            "lines": lines,
            "meta": OcrMeta(
                model=tier,
                width=orig_w,
                height=orig_h,
                pages=pages,
                elapsed_ms=elapsed_ms,
            ),
        }
        if "markdown" in OcrResponse.model_fields:
            resp_kwargs["markdown"] = (md_text if md_text is not None else "") if format_markdown else None
        if "zones" in OcrResponse.model_fields and zones_payload is not None:
            resp_kwargs["zones"] = zones_payload
        return OcrResponse(**resp_kwargs)

    def _try_extract_pdf_native_page(
        self,
        page: pdfium.PdfPage,
        *,
        page_num: int,
        scale: float,
        roi: Sequence[int] | None,
        sort: bool,
    ) -> tuple[bool, list[LineResult], str, int, int]:
        """Inspect PDF text layer and image objects; return upright native lines when non-scanned."""
        bx0, by0, bx1, by1 = page.get_bbox()
        bbox_w_pt = max(1e-6, float(bx1 - bx0))
        bbox_h_pt = max(1e-6, float(by1 - by0))
        rot = int(page.get_rotation() or 0) % 360
        rot_w_pt = bbox_h_pt if rot in (90, 270) else bbox_w_pt
        rot_h_pt = bbox_w_pt if rot in (90, 270) else bbox_h_pt
        page_px_w = max(1, round(rot_w_pt * scale))
        page_px_h = max(1, round(rot_h_pt * scale))

        roi_bounds = _validate_roi_bounds(roi, page_px_w, page_px_h)

        tp = page.get_textpage()
        try:
            full_text = tp.get_text_bounded() or ""
            non_ws = [ch for ch in full_text if not ch.isspace()]
            n_chars = len(non_ws)
            if n_chars == 0:
                return False, [], "", page_px_w, page_px_h

            garbled = sum(
                1
                for ch in non_ws
                if ch == "\ufffd"
                or ("\ue000" <= ch <= "\uf8ff")
                or (ord(ch) < 32 and ch not in ("\t", "\n", "\r"))
            )
            garbled_ratio = float(garbled) / float(max(1, n_chars))
            if garbled_ratio >= 0.05:
                return False, [], "", page_px_w, page_px_h

            page_area = bbox_w_pt * bbox_h_pt
            max_img_area_ratio = 0.0
            for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
                ol, ob, or_, ot = obj.get_bounds()
                iw = max(0.0, min(float(bx1), float(or_)) - max(float(bx0), float(ol)))
                ih = max(0.0, min(float(by1), float(ot)) - max(float(by0), float(ob)))
                max_img_area_ratio = max(max_img_area_ratio, (iw * ih) / page_area)

            if not ((max_img_area_ratio < 0.45 and n_chars >= 4) or n_chars >= 80):
                return False, [], "", page_px_w, page_px_h

            n_rects = tp.count_rects()
            has_any_native_rect = False
            native_lines: list[LineResult] = []
            bbox_tuple = (float(bx0), float(by0), float(bx1), float(by1))
            for r_idx in range(n_rects):
                l, b, r, t = tp.get_rect(r_idx)
                raw_seg = tp.get_text_bounded(l, b, r, t)
                seg_txt = " ".join(raw_seg.splitlines()).strip()
                if not seg_txt:
                    continue
                has_any_native_rect = True

                x1, y1, x2, y2, _, _ = transform_pdf_rect_to_upright_px(
                    (float(l), float(b), float(r), float(t)),
                    bbox_tuple,
                    rotation_deg=rot,
                    scale=scale,
                )

                if roi_bounds is not None:
                    rx1, ry1, rx2, ry2 = roi_bounds
                    cx = 0.5 * (x1 + x2)
                    cy = 0.5 * (y1 + y2)
                    if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
                        continue

                box = [
                    [round(x1, 2), round(y1, 2)],
                    [round(x2, 2), round(y1, 2)],
                    [round(x2, 2), round(y2, 2)],
                    [round(x1, 2), round(y2, 2)],
                ]
                native_lines.append(
                    LineResult(
                        text=seg_txt,
                        score=1.0,
                        box=box,
                        rect=_xyxy_to_rect((x1, y1, x2, y2), page_px_w, page_px_h),
                        page=page_num,
                    )
                )

            if not has_any_native_rect:
                return False, [], "", page_px_w, page_px_h
            if not native_lines:
                return True, [], "", page_px_w, page_px_h

            if sort:
                ordered, p_text = sort_lines_reading_order(native_lines)
            else:
                ordered = native_lines
                p_text = "\n".join(item.text for item in ordered)
            return True, ordered, p_text, page_px_w, page_px_h
        finally:
            with contextlib.suppress(Exception):
                tp.close()

    def _recognize_pdf_sync(
        self,
        data: bytes,
        *,
        tier: ModelTier,
        roi: list[int] | tuple[int, int, int, int] | None,
        sort: bool,
        preprocess: bool,
        min_score: float,
        format_markdown: bool = False,
        zones_config: ZonesRequestConfig | None = None,
    ) -> tuple[list[LineResult], str, str | None, dict[str, Any] | None, int, int, int]:
        try:
            doc = pdfium.PdfDocument(data)
        except Exception as exc:
            raise InvalidImageError(f"Failed to open PDF document: {exc}") from exc

        try:
            total_pages = len(doc)
            if total_pages <= 0:
                raise InvalidImageError("PDF document has no pages")

            if zones_config is not None and zones_config.is_active:
                page_plan = zones_config.resolve_pdf_page_plan(total_pages, self.settings.max_pdf_pages)
            else:
                num_default = min(total_pages, max(1, self.settings.max_pdf_pages))
                page_plan = [(i, i + 1) for i in range(num_default)]

            use_zones = zones_config is not None and zones_config.has_zones
            dpi = max(72.0, float(self.settings.pdf_dpi))
            scale = dpi / PDF_POINTS_PER_INCH
            max_side_cap = float(max(self.settings.max_image_side, 3840))

            # Pre-inspect upright page dimensions across selected pages for portrait-majority detection
            plan_upright_pts: list[tuple[float, float]] = []
            for doc_idx, _p_orig in page_plan:
                try:
                    probe_p = doc[doc_idx]
                except Exception as exc:
                    raise InvalidImageError(f"Failed to open PDF page {doc_idx + 1}: {exc}") from exc
                try:
                    plan_upright_pts.append(_pdf_page_upright_pts(probe_p))
                finally:
                    with contextlib.suppress(Exception):
                        probe_p.close()

            portrait_votes = sum(1 for rw, rh in plan_upright_pts if rw <= rh * 1.05)
            expect_portrait = portrait_votes > (len(page_plan) / 2.0)

            all_lines: list[LineResult] = []
            page_texts: list[str] = []
            page_markdowns: list[str] = []
            zone_extracts: list[PageZoneExtract] = []
            first_w = 0
            first_h = 0

            for plan_idx, (doc_idx, p_orig) in enumerate(page_plan):
                rot_w_pt, rot_h_pt = plan_upright_pts[plan_idx]
                long_pt = max(rot_w_pt, rot_h_pt, 1.0)
                short_pt = max(1e-6, min(rot_w_pt, rot_h_pt))
                if (long_pt / short_pt) >= 2.8:
                    eff_scale = min(scale, float(_SLICE_MAX_SHORT_SIDE) / short_pt, 16384.0 / long_pt)
                else:
                    eff_scale = min(scale, max_side_cap / long_pt)
                eff_scale = max(0.05, eff_scale)

                eff_roi: list[int] | tuple[int, int, int, int] | None = roi
                if roi is not None and not use_zones and abs(eff_scale - scale) > 1e-6:
                    s_factor = eff_scale / scale
                    eff_roi = [
                        max(0, round(float(roi[0]) * s_factor)),
                        max(0, round(float(roi[1]) * s_factor)),
                        max(1, round(float(roi[2]) * s_factor)),
                        max(1, round(float(roi[3]) * s_factor)),
                    ]

                try:
                    page = doc[doc_idx]
                except Exception as exc:
                    raise InvalidImageError(f"Failed to open PDF page {doc_idx + 1}: {exc}") from exc

                try:
                    used_native = False
                    if self.settings.pdf_native_text:
                        used_native, p_lines, p_text, pw, ph = self._try_extract_pdf_native_page(
                            page,
                            page_num=p_orig,
                            scale=eff_scale,
                            roi=None if use_zones else eff_roi,
                            sort=False if use_zones else sort,
                        )
                        if used_native:
                            if plan_idx == 0:
                                first_w = pw
                                first_h = ph
                            if use_zones and zones_config is not None:
                                ord_main, txt_main, r_main, ord_hdr, txt_hdr, ord_ftr, txt_ftr = (
                                    self._partition_upright_lines_by_zones(
                                        p_lines,
                                        pw=pw,
                                        ph=ph,
                                        p_orig=p_orig,
                                        zones_cfg=zones_config,
                                        sort=sort,
                                        expect_portrait=expect_portrait,
                                    )
                                )
                                md_main: str | None = None
                                if format_markdown:
                                    if ord_main and r_main is not None:
                                        md_main = self._format_native_pdf_markdown(
                                            page,
                                            ord_main,
                                            eff_scale=eff_scale,
                                            rot_w_pt=rot_w_pt,
                                            rot_h_pt=rot_h_pt,
                                            fallback_text=txt_main,
                                            crop_bounds=r_main,
                                        )
                                    else:
                                        md_main = txt_main

                                primary_lines = (
                                    ord_main if zones_config.z_main is not None else [*ord_hdr, *ord_ftr]
                                )
                                all_lines.extend(primary_lines)
                                zone_extracts.append(
                                    PageZoneExtract(
                                        page_orig=p_orig,
                                        main_text=txt_main,
                                        main_markdown=md_main,
                                        main_lines=ord_main,
                                        main_zone_width=(r_main[2] - r_main[0]) if r_main is not None else 0,
                                        header_text=txt_hdr,
                                        footer_text=txt_ftr,
                                    )
                                )
                            else:
                                all_lines.extend(p_lines)
                                if p_text:
                                    page_texts.append(p_text)
                                if format_markdown and p_lines:
                                    roi_px = _validate_roi_bounds(eff_roi, pw, ph)
                                    p_md = self._format_native_pdf_markdown(
                                        page,
                                        p_lines,
                                        eff_scale=eff_scale,
                                        rot_w_pt=rot_w_pt,
                                        rot_h_pt=rot_h_pt,
                                        fallback_text=p_text,
                                        crop_bounds=roi_px,
                                    )
                                    if p_md:
                                        page_markdowns.append(p_md)

                    if not used_native:
                        page_bgr = _render_pdf_page_bgr(page, eff_scale)

                        if use_zones and zones_config is not None:
                            p_lines, ext, pw, ph = self._process_bgr_page_zones(
                                page_bgr,
                                tier=tier,
                                zones_cfg=zones_config,
                                sort=sort,
                                preprocess=preprocess,
                                min_score=min_score,
                                p_orig=p_orig,
                                format_markdown=format_markdown,
                                expect_portrait=expect_portrait,
                            )
                            del page_bgr
                            if plan_idx == 0:
                                first_w = pw
                                first_h = ph
                            all_lines.extend(p_lines)
                            zone_extracts.append(ext)
                        else:
                            p_lines, p_text, p_md, pw, ph = self._process_bgr_page(
                                page_bgr,
                                tier=tier,
                                roi=eff_roi,
                                sort=sort,
                                preprocess=preprocess,
                                min_score=min_score,
                                page_num=p_orig,
                                format_markdown=format_markdown,
                            )
                            del page_bgr
                            if plan_idx == 0:
                                first_w = pw
                                first_h = ph
                            all_lines.extend(p_lines)
                            if p_text:
                                page_texts.append(p_text)
                            if format_markdown and p_md:
                                page_markdowns.append(p_md)
                except InvalidImageError:
                    raise
                except Exception as exc:
                    raise InvalidImageError(f"Failed to render PDF page {doc_idx + 1}: {exc}") from exc
                finally:
                    with contextlib.suppress(Exception):
                        page.close()

            num_processed = len(page_plan)
            if use_zones and zones_config is not None:
                zones_payload = assemble_zones_payload(zone_extracts, include_markdown=format_markdown)
                if zones_config.z_main is not None:
                    top_text = str(zones_payload["main"]["text"])
                    top_md = str(zones_payload["main"].get("markdown", "")) if format_markdown else None
                else:
                    top_text = str(zones_payload["merged"]["text"])
                    top_md = str(zones_payload["merged"].get("markdown", "")) if format_markdown else None
                return all_lines, top_text, top_md, zones_payload, first_w, first_h, num_processed

            joined_md = "\n\n---\n\n".join(page_markdowns) if format_markdown else None
            return all_lines, "\n\n".join(page_texts), joined_md, None, first_w, first_h, num_processed
        finally:
            with contextlib.suppress(Exception):
                doc.close()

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
        """Run OCR on image or PDF bytes with queue bounding and concurrency limiting."""
        tier: ModelTier = model if model is not None else self.settings.default_model
        if tier not in VALID_TIERS:
            raise ValueError(f"Unsupported model tier: {tier!r}")
        if not data:
            raise InvalidImageError("Empty input bytes")
        if not sniff_supported_magic(data):
            raise InvalidImageError("不支持的文件格式")

        needs_queue = self._semaphore.locked() or self._waiting_count > 0
        if needs_queue:
            if self._waiting_count >= self.settings.max_queue:
                raise QueueFullError("OCR request queue is full")
            self._waiting_count += 1
            try:
                await self._semaphore.acquire()
            except BaseException:
                self._waiting_count -= 1
                raise
            self._waiting_count -= 1
        else:
            await self._semaphore.acquire()

        try:
            return await asyncio.to_thread(
                self._recognize_sync,
                data,
                tier=tier,
                roi=roi,
                sort=sort,
                preprocess=preprocess,
                min_score=min_score,
                format_markdown=format_markdown,
                zones_config=zones_config,
            )
        finally:
            self._semaphore.release()

    def unload_idle(self, force: bool = False) -> list[str]:
        """Unload models idle for >= idle_unload_seconds (or all idle models if force=True)."""
        unloaded: list[str] = []
        now = time.monotonic()

        for tier in VALID_TIERS:
            lock = self._model_locks[tier]
            acquired = lock.acquire(blocking=force)
            if not acquired:
                continue
            try:
                with self._state_lock:
                    if tier not in self._engines:
                        continue
                    last_used = self._last_used.get(tier, now)
                    if not force and (now - last_used) < float(self.settings.idle_unload_seconds):
                        continue
                    self._engines.pop(tier, None)
                    self._last_used.pop(tier, None)
                    unloaded.append(tier)
            finally:
                lock.release()

        if self._orientation.is_loaded:
            with self._state_lock:
                ori_last = self._aux_last_used.get("orientation", now)
            if (force or (now - ori_last) >= float(self.settings.idle_unload_seconds)) and self._orientation.unload():
                with self._state_lock:
                    self._aux_last_used.pop("orientation", None)
                unloaded.append("orientation")

        if self._table_formatter.is_loaded:
            with self._state_lock:
                tbl_last = self._aux_last_used.get("table_markdown", now)
            if (force or (now - tbl_last) >= float(self.settings.idle_unload_seconds)) and self._table_formatter.unload():
                with self._state_lock:
                    self._aux_last_used.pop("table_markdown", None)
                unloaded.append("table_markdown")

        if unloaded or force:
            gc.collect()
        return unloaded

    def get_health(self) -> HealthResponse:
        """Return current service health, loaded models, and queue depth."""
        with self._state_lock:
            active = [tier for tier in VALID_TIERS if tier in self._engines]
        uptime = round(max(0.0, time.monotonic() - self._started_at), 2)
        return HealthResponse(
            status="ok",
            version=__version__,
            model_loaded=bool(active),
            active_models=list(active),
            queue_depth=self._waiting_count,
            uptime_s=uptime,
        )

    def list_models(self) -> list[ModelInfo]:
        """List supported model tiers and whether each is currently resident in memory."""
        with self._state_lock:
            return [ModelInfo(name=tier, loaded=tier in self._engines) for tier in VALID_TIERS]
