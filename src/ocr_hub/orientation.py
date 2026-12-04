"""Whole-page 0/90/180/270 orientation detection and coordinate inverse mapping."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ocr_hub.config import ensure_wheel_model, make_ort_session

__all__ = [
    "ORIENTATION_CONF_THRESHOLD",
    "ORIENTATION_MODEL_FILENAME",
    "OrientationDetector",
    "map_upright_box_to_original",
]

ORIENTATION_MODEL_FILENAME = "rapid_orientation.onnx"
ORIENTATION_WHEEL_MEMBER = "rapid_orientation/models/rapid_orientation.onnx"
ORIENTATION_SHA256 = "2f62c9bfb830a0b417241269fde7ef2d0ad5446c0ed2b8af33b1f6543545e8e2"
ORIENTATION_PYPI_JSON_URLS = (
    "https://pypi.org/pypi/rapid-orientation/0.0.11/json",
    "https://mirrors.aliyun.com/pypi/web/json/rapid-orientation",
)
ORIENTATION_CONF_THRESHOLD = 0.72
_DEFAULT_LABELS = ("0", "90", "180", "270")
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def _softmax(logits: np.ndarray) -> np.ndarray:
    finite_logits = np.where(np.isfinite(logits), logits, -1e9)
    shifted = finite_logits - np.max(finite_logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    denom = np.sum(exp, axis=1, keepdims=True)
    denom = np.where(denom > 0.0, denom, 1.0)
    return exp / denom


def _to_probabilities(raw: np.ndarray) -> np.ndarray:
    """Return per-crop probabilities whether the ONNX head emits probabilities or logits."""
    if raw.ndim != 2 or raw.shape[0] == 0:
        raise ValueError(f"Unexpected orientation output shape: {raw.shape}")
    if (
        bool(np.all(np.isfinite(raw)))
        and bool(np.all(raw >= 0.0))
        and bool(np.allclose(raw.sum(axis=1), 1.0, atol=1e-2))
    ):
        return raw.astype(np.float32, copy=False)
    return _softmax(raw.astype(np.float32, copy=False))


def map_upright_box_to_original(
    box: Sequence[Sequence[float]],
    angle_applied: int,
    orig_w: int,
    orig_h: int,
) -> tuple[list[list[float]], list[int]]:
    """Map an upright-space 4-point box back to original (orig_w, orig_h) pixel coords.

    `angle_applied` is the clockwise rotation (0, 90, 180, 270 degrees) that was
    applied to the original image to make it upright.
    """
    angle = int(angle_applied) % 360
    mapped: list[list[float]] = []

    for pt in box:
        xu = float(pt[0])
        yu = float(pt[1])
        if angle == 0:
            xo, yo = xu, yu
        elif angle == 90:
            # Upright was produced via cv2.ROTATE_90_CLOCKWISE (90° CW):
            # (x_up, y_up) = (orig_h - y_orig, x_orig) -> (x_orig, y_orig) = (y_up, orig_h - x_up)
            xo, yo = yu, float(orig_h) - xu
        elif angle == 180:
            xo, yo = float(orig_w) - xu, float(orig_h) - yu
        elif angle == 270:
            # Upright was produced via cv2.ROTATE_90_COUNTERCLOCKWISE (270° CW):
            # (x_up, y_up) = (y_orig, orig_w - x_orig) -> (x_orig, y_orig) = (orig_w - y_up, x_up)
            xo, yo = float(orig_w) - yu, xu
        else:
            raise ValueError(f"Unsupported angle_applied: {angle_applied}")

        xo = min(max(0.0, xo), float(orig_w))
        yo = min(max(0.0, yo), float(orig_h))
        mapped.append([round(xo, 2), round(yo, 2)])

    xs = [pt[0] for pt in mapped]
    ys = [pt[1] for pt in mapped]
    x_min = max(0, min(max(0, orig_w - 1), math.floor(min(xs))))
    y_min = max(0, min(max(0, orig_h - 1), math.floor(min(ys))))
    x_max = max(x_min + 1, min(max(1, orig_w), math.ceil(max(xs))))
    y_max = max(y_min + 1, min(max(1, orig_h), math.ceil(max(ys))))
    rect = [x_min, y_min, x_max - x_min, y_max - y_min]
    return mapped, rect


class OrientationDetector:
    """Thread-safe direct ONNX Runtime wrapper for whole-page 0/90/180/270 orientation."""

    def __init__(
        self,
        *,
        model_dir: str = "",
        builtin_model_dir: str = "",
        intra_threads: int = 0,
        conf_threshold: float = ORIENTATION_CONF_THRESHOLD,
    ) -> None:
        self.model_dir = model_dir
        self.builtin_model_dir = builtin_model_dir
        self.intra_threads = intra_threads
        self.conf_threshold = float(conf_threshold)
        self._lock = threading.Lock()
        self._session: ort.InferenceSession | None = None
        self._model_path: Path | None = None
        self._input_name = "x"
        self._output_names: list[str] = []
        self._labels: tuple[str, ...] = _DEFAULT_LABELS

    @property
    def is_loaded(self) -> bool:
        """Return whether the ONNX session is currently resident in memory."""
        return self._session is not None

    def _ensure_loaded_locked(self) -> Path:
        if self._session is not None and self._model_path is not None:
            return self._model_path
        model_path = ensure_wheel_model(
            ORIENTATION_MODEL_FILENAME,
            ORIENTATION_WHEEL_MEMBER,
            ORIENTATION_PYPI_JSON_URLS,
            version="0.0.11",
            expected_sha256=ORIENTATION_SHA256,
            model_dir=self.model_dir,
            builtin_model_dir=self.builtin_model_dir,
        )
        if self._session is None:
            sess = make_ort_session(model_path, intra_threads=self.intra_threads)
            self._input_name = sess.get_inputs()[0].name
            self._output_names = [out.name for out in sess.get_outputs()]
            meta = sess.get_modelmeta().custom_metadata_map
            if "character" in meta and meta["character"].strip():
                self._labels = tuple(line.strip() for line in meta["character"].splitlines() if line.strip())
            self._session = sess
        self._model_path = model_path
        return model_path

    def ensure_loaded(self) -> Path:
        """Ensure rapid_orientation.onnx is cached/verified and loaded into ONNX Runtime."""
        with self._lock:
            return self._ensure_loaded_locked()

    def unload(self) -> bool:
        """Release the ONNX session from memory."""
        with self._lock:
            if self._session is None:
                return False
            self._session = None
            self._model_path = None
            return True

    @staticmethod
    def _preprocess_three_crops(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Extract 3 SxS squares along the long axis, resize each to 256x256, and center-crop 224x224."""
        h, w = bgr.shape[:2]
        s = min(w, h)
        if w >= h:
            xs = [0, max(0, (w - s) // 2), max(0, w - s)]
            squares = [bgr[0:s, x0 : x0 + s] for x0 in xs]
        else:
            ys = [0, max(0, (h - s) // 2), max(0, h - s)]
            squares = [bgr[y0 : y0 + s, 0:s] for y0 in ys]

        crops: list[np.ndarray] = []
        for sq in squares:
            sq_256 = cv2.resize(sq, (256, 256), interpolation=cv2.INTER_LANCZOS4)
            crops.append(sq_256[16:240, 16:240])

        stds = np.array([float(np.std(crop)) for crop in crops], dtype=np.float32)
        batch = []
        for crop in crops:
            rgb_crop = crop[:, :, ::-1]
            norm = (rgb_crop.astype(np.float32) * (1.0 / 255.0) - _MEAN) / _STD
            batch.append(norm.transpose((2, 0, 1)))
        return np.stack(batch, axis=0).astype(np.float32, copy=False), stds

    def detect_and_orient(self, bgr: np.ndarray) -> tuple[np.ndarray, int]:
        """Detect whole-page orientation and rotate upright when confidence >= threshold.

        Returns `(upright_bgr, angle_applied)` where `angle_applied` is the CW rotation
        in degrees applied to `bgr` (`0`, `90`, `180`, or `270`).
        """
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            return bgr, 0
        h, w = bgr.shape[:2]
        if min(h, w) < 96 or (float(max(w, h)) / float(min(w, h))) > 5.0:
            return bgr, 0

        self.ensure_loaded()
        batch, crop_stds = self._preprocess_three_crops(bgr)

        with self._lock:
            if self._session is None:
                self._ensure_loaded_locked()
            sess = self._session
            if sess is None:
                return bgr, 0
            raw = sess.run(self._output_names, {self._input_name: batch})[0]
            labels = self._labels

        probs = _to_probabilities(raw)
        informative = (crop_stds >= 8.0) & (probs.max(axis=1) >= 0.45)
        active_probs = probs[informative] if bool(np.any(informative)) else probs
        mean_probs = active_probs.mean(axis=0)
        best_idx = int(np.argmax(mean_probs))
        best_prob = float(mean_probs[best_idx])
        best_label = labels[best_idx] if best_idx < len(labels) else "0"

        if (
            not math.isfinite(best_prob)
            or best_prob < self.conf_threshold
            or best_label not in ("90", "180", "270")
        ):
            return bgr, 0

        if best_label == "90":
            # Image was rotated 90° CW -> restore upright via 90° CCW (270° CW)
            return np.ascontiguousarray(cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)), 270
        if best_label == "180":
            return np.ascontiguousarray(cv2.rotate(bgr, cv2.ROTATE_180)), 180
        # Image was rotated 270° CW -> restore upright via 90° CW
        return np.ascontiguousarray(cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)), 90
