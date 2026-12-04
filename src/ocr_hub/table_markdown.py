"""Pure ONNX Runtime document layout analysis and table-to-Markdown formatter."""

from __future__ import annotations

import html as _html
import math
import re
import threading
from collections.abc import Sequence
from html.parser import HTMLParser
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ocr_hub.config import ensure_model_from_url, make_ort_session
from ocr_hub.preprocess import (
    group_visual_lines,
    join_row_segments,
    maybe_invert_dark_mode,
    sort_lines_reading_order,
)
from ocr_hub.schemas import LineResult

__all__ = [
    "LAYOUT_MODEL_FILENAME",
    "TABLE_MODEL_FILENAME",
    "LayoutTableFormatter",
    "html_table_to_markdown",
]

LAYOUT_MODEL_FILENAME = "layout_cdla.onnx"
LAYOUT_MODEL_URL = "https://www.modelscope.cn/models/RapidAI/RapidLayout/resolve/v1.2.0/onnx/pp_layout/layout_cdla.onnx"
LAYOUT_MODEL_SHA256 = "25b1f27ec56aa932a48f30cbd6293c358a156280f4b20b0a973bab210c39f62c"

TABLE_MODEL_FILENAME = "slanet-plus.onnx"
TABLE_MODEL_URL = "https://www.modelscope.cn/models/RapidAI/RapidTable/resolve/v2.0.0/slanet-plus.onnx"
TABLE_MODEL_SHA256 = "d57a942af6a2f57d6a4a0372573c696a2379bf5857c45e2ac69993f3b334514b"

_LAYOUT_IMG_SIZE = (800, 608)  # (H, W)
_LAYOUT_STRIDES = (8, 16, 32, 64)
_DEFAULT_LAYOUT_LABELS = (
    "text",
    "title",
    "figure",
    "figure_caption",
    "table",
    "table_caption",
    "header",
    "footer",
    "reference",
    "equation",
)
_TABLE_MAX_LEN = 488
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.amax(x, axis=axis, keepdims=True)
    x_max = np.where(np.isfinite(x_max), x_max, 0.0)
    exp = np.exp(x - x_max)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _box_iou_xyxy(box_a: np.ndarray, boxes_b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    lt = np.maximum(box_a[:2], boxes_b[:, :2])
    rb = np.minimum(box_a[2:], boxes_b[:, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[:, 0] * wh[:, 1]
    area_a = max(0.0, float((box_a[2] - box_a[0]) * (box_a[3] - box_a[1])))
    area_b = np.clip(boxes_b[:, 2] - boxes_b[:, 0], 0.0, None) * np.clip(
        boxes_b[:, 3] - boxes_b[:, 1], 0.0, None
    )
    return inter / (area_a + area_b - inter + eps)


def _hard_nms(box_scores: np.ndarray, iou_thres: float, top_k: int = 100) -> np.ndarray:
    if len(box_scores) == 0:
        return box_scores
    scores = box_scores[:, -1]
    boxes = box_scores[:, :-1]
    order = np.argsort(scores)[-200:]
    picked: list[int] = []
    while len(order) > 0:
        cur = int(order[-1])
        picked.append(cur)
        if (0 < top_k == len(picked)) or len(order) == 1:
            break
        order = order[:-1]
        ious = _box_iou_xyxy(boxes[cur], boxes[order])
        order = order[ious <= iou_thres]
    return box_scores[picked]


def _decode_pp_layout(
    ori_h: int,
    ori_w: int,
    preds: list[np.ndarray],
    labels: tuple[str, ...],
    conf_thres: float = 0.45,
    iou_thres: float = 0.5,
) -> list[tuple[list[float], float, str]]:
    """Decode PaddleDetection PicoDet/PP-Layout outputs to [x1, y1, x2, y2], score, label."""
    num_outs = len(preds) // 2
    if num_outs == 0:
        return []
    score_outs = preds[:num_outs]
    box_outs = preds[num_outs:]
    reg_max = int(box_outs[0].shape[-1] // 4 - 1)
    reg_range = np.arange(reg_max + 1, dtype=np.float32)

    in_h, in_w = _LAYOUT_IMG_SIZE
    im_scale_y = float(in_h) / float(max(1, ori_h))
    im_scale_x = float(in_w) / float(max(1, ori_w))

    decode_boxes_list: list[np.ndarray] = []
    select_scores_list: list[np.ndarray] = []
    for stride, box_dist, score_map in zip(_LAYOUT_STRIDES, box_outs, score_outs):
        box_dist = box_dist[0]
        score_map = score_map[0]
        fm_h = math.ceil(in_h / stride)
        fm_w = math.ceil(in_w / stride)
        ww, hh = np.meshgrid(np.arange(fm_w), np.arange(fm_h))
        ct_row = (hh.reshape(-1) + 0.5) * stride
        ct_col = (ww.reshape(-1) + 0.5) * stride
        center = np.stack((ct_col, ct_row, ct_col, ct_row), axis=1)

        dist = box_dist.reshape((-1, reg_max + 1))
        dist = _softmax(dist, axis=1) * reg_range[None, :]
        dist = np.sum(dist, axis=1).reshape((-1, 4)) * stride

        topk_idx = np.argsort(score_map.max(axis=1))[::-1][:1000]
        center = center[topk_idx]
        score_map = score_map[topk_idx]
        dist = dist[topk_idx]

        decoded = center + np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float32) * dist
        decode_boxes_list.append(decoded)
        select_scores_list.append(score_map)

    bboxes = np.concatenate(decode_boxes_list, axis=0)
    confidences = np.concatenate(select_scores_list, axis=0)

    results: list[tuple[list[float], float, str]] = []
    for cls_idx in range(confidences.shape[1]):
        probs = confidences[:, cls_idx]
        mask = probs > conf_thres
        if not np.any(mask):
            continue
        cls_boxes = bboxes[mask]
        cls_probs = probs[mask].reshape(-1, 1)
        kept = _hard_nms(np.concatenate([cls_boxes, cls_probs], axis=1), iou_thres=iou_thres, top_k=100)
        label = labels[cls_idx] if cls_idx < len(labels) else f"class_{cls_idx}"
        for row in kept:
            x1 = float(np.clip(row[0] / im_scale_x, 0.0, float(ori_w)))
            y1 = float(np.clip(row[1] / im_scale_y, 0.0, float(ori_h)))
            x2 = float(np.clip(row[2] / im_scale_x, 0.0, float(ori_w)))
            y2 = float(np.clip(row[3] / im_scale_y, 0.0, float(ori_h)))
            if x2 > x1 and y2 > y1:
                results.append(([x1, y1, x2, y2], float(row[4]), label))

    results.sort(key=lambda item: (item[0][1], item[0][0]))
    return results


def _match_cells_with_indices(
    structure_tokens: list[str],
    cell_bboxes: np.ndarray,
    ocr_boxes_xyxy: list[list[float]],
    ocr_lines: Sequence[LineResult],
) -> tuple[str, set[int]]:
    """Match OCR boxes in table-local coords to slanet-plus td cells and assemble HTML table."""
    if cell_bboxes.size == 0 or not ocr_boxes_xyxy:
        return "", set()

    if cell_bboxes.ndim == 2 and cell_bboxes.shape[1] >= 8:
        xs = cell_bboxes[:, 0:8:2]
        ys = cell_bboxes[:, 1:8:2]
        pred_rects = np.stack(
            [xs.min(axis=1), ys.min(axis=1), xs.max(axis=1), ys.max(axis=1)],
            axis=1,
        ).astype(np.float64)
    else:
        pred_rects = cell_bboxes[:, :4].astype(np.float64)

    valid_cells = (pred_rects[:, 2] > pred_rects[:, 0]) & (pred_rects[:, 3] > pred_rects[:, 1])
    if not np.any(valid_cells):
        return "", set()

    valid_rects = pred_rects[valid_cells]
    x_min_table = float(np.min(valid_rects[:, 0]))
    y_min_table = float(np.min(valid_rects[:, 1]))
    x_max_table = float(np.max(valid_rects[:, 2]))
    y_max_table = float(np.max(valid_rects[:, 3]))

    gt_arr = np.asarray(ocr_boxes_xyxy, dtype=np.float64)
    lt = np.maximum(gt_arr[:, None, :2], pred_rects[None, :, :2])
    rb = np.minimum(gt_arr[:, None, 2:], pred_rects[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_gt = np.clip(gt_arr[:, 2] - gt_arr[:, 0], 0.0, None) * np.clip(
        gt_arr[:, 3] - gt_arr[:, 1], 0.0, None
    )
    area_pred = np.clip(pred_rects[:, 2] - pred_rects[:, 0], 0.0, None) * np.clip(
        pred_rects[:, 3] - pred_rects[:, 1], 0.0, None
    )
    union = area_gt[:, None] + area_pred[None, :] - inter
    iou_mat = np.where((union > 0.0) & valid_cells[None, :], inter / np.maximum(union, 1e-12), 0.0)

    diff = np.abs(pred_rects[None, :, :] - gt_arr[:, None, :])
    dis_tl = diff[:, :, 0] + diff[:, :, 1]
    dis_br = diff[:, :, 2] + diff[:, :, 3]
    l1_mat = dis_tl + dis_br + np.minimum(dis_tl, dis_br)

    valid_cell_idxs = np.flatnonzero(valid_cells)
    matched: dict[int, list[int]] = {}
    matched_ocr_indices: set[int] = set()

    for ocr_idx in range(len(ocr_boxes_xyxy)):
        gx1, gy1, gx2, gy2 = gt_arr[ocr_idx]
        if (
            gy2 < y_min_table - 4.0
            or gy1 > y_max_table + 4.0
            or gx2 < x_min_table - 4.0
            or gx1 > x_max_table + 4.0
        ):
            continue

        ious = iou_mat[ocr_idx]
        cand = np.flatnonzero(ious > 1e-8)
        best_cell = -1
        if cand.size > 0:
            order = np.lexsort((l1_mat[ocr_idx, cand], -ious[cand]))
            best_cell = int(cand[order[0]])
        else:
            cx = 0.5 * (gx1 + gx2)
            cy = 0.5 * (gy1 + gy2)
            if x_min_table <= cx <= x_max_table and y_min_table <= cy <= y_max_table:
                best_cell = int(valid_cell_idxs[np.argmin(l1_mat[ocr_idx, valid_cell_idxs])])

        if best_cell >= 0:
            matched.setdefault(best_cell, []).append(ocr_idx)
            matched_ocr_indices.add(ocr_idx)

    def _cell_html_text(cell_idx: int) -> str:
        if cell_idx not in matched:
            return ""
        cell_lines = [ocr_lines[i] for i in matched[cell_idx]]
        if len(cell_lines) == 1:
            raw_txt = cell_lines[0].text
        else:
            _, raw_txt = sort_lines_reading_order(cell_lines)
        return _html.escape(raw_txt, quote=False)

    parts: list[str] = ["<table>"]
    next_bbox_idx = 0
    in_open_td = False
    open_td_idx = -1

    for tag in structure_tokens:
        if tag in ("<thead>", "</thead>", "<tbody>", "</tbody>"):
            continue
        if tag == "<td></td>":
            if in_open_td:
                parts.append(f"{_cell_html_text(open_td_idx)}</td>")
                in_open_td = False
                open_td_idx = -1
            cell_idx = next_bbox_idx
            next_bbox_idx += 1
            parts.append(f"<td>{_cell_html_text(cell_idx)}</td>")
        elif tag in ("<td", "<td>"):
            if in_open_td:
                parts.append(f"{_cell_html_text(open_td_idx)}</td>")
            open_td_idx = next_bbox_idx
            next_bbox_idx += 1
            in_open_td = True
            parts.append(tag)
        elif "</td>" in tag:
            if in_open_td:
                parts.append(f"{_cell_html_text(open_td_idx)}{tag}")
                in_open_td = False
                open_td_idx = -1
        elif tag in ("</tr>", "</table>"):
            if in_open_td:
                parts.append(f"{_cell_html_text(open_td_idx)}</td>")
                in_open_td = False
                open_td_idx = -1
            parts.append(tag)
        else:
            parts.append(tag)

    if in_open_td:
        parts.append(f"{_cell_html_text(open_td_idx)}</td>")

    parts.append("</table>")
    return "".join(parts), matched_ocr_indices


def _match_cells_and_build_html(
    structure_tokens: list[str],
    cell_bboxes: np.ndarray,
    ocr_boxes_xyxy: list[list[float]],
    ocr_lines: Sequence[LineResult],
) -> str:
    """Match OCR boxes in table-local coords to slanet-plus td cells and assemble HTML table."""
    html_str, _ = _match_cells_with_indices(structure_tokens, cell_bboxes, ocr_boxes_xyxy, ocr_lines)
    return html_str


class _HtmlTableGridParser(HTMLParser):
    """Parse an HTML <table> into a dense 2D cell grid honoring colspan and rowspan."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.grid: list[list[str]] = []
        self._occupied: set[tuple[int, int]] = set()
        self._row_idx = -1
        self._col_idx = 0
        self._in_td = False
        self._td_buf: list[str] = []
        self._td_colspan = 1
        self._td_rowspan = 1

    def _ensure_cell(self, r: int, c: int) -> None:
        while len(self.grid) <= r:
            self.grid.append([])
        while len(self.grid[r]) <= c:
            self.grid[r].append("")

    def _flush_td(self) -> None:
        if not self._in_td:
            return
        self._row_idx = max(self._row_idx, 0)
        while (self._row_idx, self._col_idx) in self._occupied:
            self._col_idx += 1
        raw = "".join(self._td_buf)
        clean = re.sub(r"\s+", " ", raw).strip().replace("|", r"\|")
        r0, c0 = self._row_idx, self._col_idx
        for dr in range(self._td_rowspan):
            for dc in range(self._td_colspan):
                self._ensure_cell(r0 + dr, c0 + dc)
                self._occupied.add((r0 + dr, c0 + dc))
        self.grid[r0][c0] = clean
        self._col_idx += self._td_colspan
        self._in_td = False
        self._td_buf = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._flush_td()
            self._row_idx += 1
            self._col_idx = 0
        elif t in ("td", "th"):
            self._flush_td()
            if self._row_idx < 0:
                self._row_idx = 0
                self._col_idx = 0
            while (self._row_idx, self._col_idx) in self._occupied:
                self._col_idx += 1
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            try:
                self._td_colspan = min(64, max(1, int(attr_map.get("colspan", "1"))))
            except ValueError:
                self._td_colspan = 1
            try:
                self._td_rowspan = min(128, max(1, int(attr_map.get("rowspan", "1"))))
            except ValueError:
                self._td_rowspan = 1
            self._in_td = True
            self._td_buf = []
        elif t == "br" and self._in_td:
            self._td_buf.append(" ")

    def handle_data(self, data: str) -> None:
        if self._in_td:
            self._td_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th", "tr", "table"):
            self._flush_td()

    def close(self) -> None:
        super().close()
        self._flush_td()


def html_table_to_markdown(html: str) -> tuple[str, int]:
    """Convert an HTML <table> string to a GFM Markdown pipe table and total cell count."""
    if not html:
        return "", 0
    low = html.lower()
    if "<td" not in low and "<th" not in low:
        return "", 0

    parser = _HtmlTableGridParser()
    parser.feed(html)
    parser.close()

    max_rows = parser._row_idx + 1
    trimmed_grid = parser.grid[:max_rows] if max_rows > 0 else parser.grid
    rows = [r for r in trimmed_grid if r]
    if not rows:
        return "", 0

    n_cols = max(len(r) for r in rows)
    total_cells = len(rows) * n_cols
    if n_cols < 1 or total_cells < 2:
        return "", total_cells

    normalized = [r + [""] * (n_cols - len(r)) for r in rows]
    non_empty_cells = sum(1 for r in normalized for c in r if c)
    if non_empty_cells == 0:
        return "", 0

    md_lines = ["| " + " | ".join(normalized[0]) + " |", "| " + " | ".join(["---"] * n_cols) + " |"]
    for row in normalized[1:]:
        md_lines.append("| " + " | ".join(row) + " |")
    return "\n".join(md_lines), total_cells


def _has_explicit_table_grid(bgr_img: np.ndarray) -> bool:
    """Detect whether an image contains explicit horizontal + vertical table grid lines."""
    h, w = bgr_img.shape[:2]
    if h < 64 or w < 64:
        return False
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(
        255 - gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        15,
        -4,
    )
    horiz_len = max(25, w // 12)
    vert_len = max(25, h // 12)
    horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1)))
    vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len)))

    n_h, _ = cv2.connectedComponents(horiz)
    n_v, _ = cv2.connectedComponents(vert)
    intersections = cv2.bitwise_and(horiz, vert)
    n_pts = int(np.count_nonzero(intersections))
    return (n_h - 1) >= 2 and (n_v - 1) >= 2 and n_pts >= 4


def _line_xyxy(line: LineResult) -> list[float]:
    if line.box and len(line.box) >= 4:
        xs = [float(p[0]) for p in line.box]
        ys = [float(p[1]) for p in line.box]
        return [min(xs), min(ys), max(xs), max(ys)]
    x, y, w, h = line.rect
    return [float(x), float(y), float(x + w), float(y + h)]


def _center_in_box(line_box: Sequence[float], region_box: Sequence[float], pad: float = 4.0) -> bool:
    cx = 0.5 * (line_box[0] + line_box[2])
    cy = 0.5 * (line_box[1] + line_box[3])
    return (
        (region_box[0] - pad) <= cx <= (region_box[2] + pad)
        and (region_box[1] - pad) <= cy <= (region_box[3] + pad)
    )


class LayoutTableFormatter:
    """Pure ONNX Runtime layout + table structure recognizer producing GFM Markdown."""

    def __init__(
        self,
        *,
        model_dir: str = "",
        builtin_model_dir: str = "",
        intra_threads: int = 0,
    ) -> None:
        self.model_dir = model_dir
        self.builtin_model_dir = builtin_model_dir
        self.intra_threads = intra_threads
        self._lock = threading.Lock()
        self._layout_sess: ort.InferenceSession | None = None
        self._layout_path: Path | None = None
        self._layout_in = "image"
        self._layout_outs: list[str] = []
        self._layout_labels: tuple[str, ...] = _DEFAULT_LAYOUT_LABELS
        self._table_sess: ort.InferenceSession | None = None
        self._table_path: Path | None = None
        self._table_in = "x"
        self._table_outs: list[str] = []
        self._table_chars: list[str] = []

    @property
    def is_loaded(self) -> bool:
        """Return whether layout or table ONNX sessions are loaded."""
        return self._layout_sess is not None or self._table_sess is not None

    def _ensure_loaded_locked(self) -> tuple[Path, Path]:
        if (
            self._layout_sess is not None
            and self._table_sess is not None
            and self._layout_path is not None
            and self._table_path is not None
        ):
            return self._layout_path, self._table_path

        layout_path = self._layout_path or ensure_model_from_url(
            LAYOUT_MODEL_FILENAME,
            LAYOUT_MODEL_URL,
            LAYOUT_MODEL_SHA256,
            model_dir=self.model_dir,
            builtin_model_dir=self.builtin_model_dir,
        )
        table_path = self._table_path or ensure_model_from_url(
            TABLE_MODEL_FILENAME,
            TABLE_MODEL_URL,
            TABLE_MODEL_SHA256,
            model_dir=self.model_dir,
            builtin_model_dir=self.builtin_model_dir,
        )

        if self._layout_sess is None:
            lsess = make_ort_session(layout_path, intra_threads=self.intra_threads)
            self._layout_in = lsess.get_inputs()[0].name
            self._layout_outs = [o.name for o in lsess.get_outputs()]
            meta = lsess.get_modelmeta().custom_metadata_map
            if "character" in meta and meta["character"].strip():
                self._layout_labels = tuple(
                    line.strip() for line in meta["character"].splitlines() if line.strip()
                )
            self._layout_sess = lsess

        if self._table_sess is None:
            tsess = make_ort_session(table_path, intra_threads=self.intra_threads)
            self._table_in = tsess.get_inputs()[0].name
            self._table_outs = [o.name for o in tsess.get_outputs()]
            tmeta = tsess.get_modelmeta().custom_metadata_map
            chars = [line for line in tmeta.get("character", "").splitlines() if line != ""]
            if "<td></td>" not in chars:
                chars.append("<td></td>")
            if "<td>" in chars:
                chars.remove("<td>")
            self._table_chars = ["sos", *chars, "eos"]
            self._table_sess = tsess

        self._layout_path = layout_path
        self._table_path = table_path
        return layout_path, table_path

    def ensure_loaded(self) -> tuple[Path, Path]:
        """Ensure layout_cdla.onnx and slanet-plus.onnx are downloaded, verified, and loaded."""
        with self._lock:
            return self._ensure_loaded_locked()

    def unload(self) -> bool:
        """Release layout and table ONNX sessions from memory."""
        with self._lock:
            had_any = self._layout_sess is not None or self._table_sess is not None
            self._layout_sess = None
            self._layout_path = None
            self._table_sess = None
            self._table_path = None
            return had_any

    def _detect_layout(self, bgr_img: np.ndarray) -> list[tuple[list[float], float, str]]:
        ori_h, ori_w = bgr_img.shape[:2]
        in_h, in_w = _LAYOUT_IMG_SIZE
        resized = cv2.resize(bgr_img, (in_w, in_h))
        rgb_resized = resized[:, :, ::-1]
        norm = (rgb_resized.astype(np.float32) * (1.0 / 255.0) - _MEAN) / _STD
        inp = norm.transpose((2, 0, 1))[None, ...].astype(np.float32, copy=False)

        with self._lock:
            if self._layout_sess is None:
                self._ensure_loaded_locked()
            sess = self._layout_sess
            if sess is None:
                return []
            preds = sess.run(self._layout_outs, {self._layout_in: inp})
            labels = self._layout_labels

        return _decode_pp_layout(ori_h, ori_w, preds, labels, conf_thres=0.45, iou_thres=0.5)

    def _infer_table_markdown_with_matches(
        self,
        table_crop_bgr: np.ndarray,
        local_ocr_boxes: list[list[float]],
        local_lines: Sequence[LineResult],
    ) -> tuple[str, int, set[int]]:
        ch, cw = table_crop_bgr.shape[:2]
        if ch < 8 or cw < 8 or not local_lines:
            return "", 0, set()

        ratio = float(_TABLE_MAX_LEN) / float(max(ch, cw))
        rw = max(1, int(cw * ratio))
        rh = max(1, int(ch * ratio))
        resized = cv2.resize(table_crop_bgr, (rw, rh))
        norm = (resized.astype(np.float32) * (1.0 / 255.0) - _MEAN) / _STD
        padded = np.zeros((_TABLE_MAX_LEN, _TABLE_MAX_LEN, 3), dtype=np.float32)
        padded[:rh, :rw, :] = norm
        inp = padded.transpose((2, 0, 1))[None, ...].astype(np.float32, copy=False)

        with self._lock:
            if self._table_sess is None:
                self._ensure_loaded_locked()
            sess = self._table_sess
            if sess is None:
                return "", 0, set()
            bbox_preds, struct_probs = sess.run(self._table_outs, {self._table_in: inp})
            chars = self._table_chars

        end_idx = chars.index("eos")
        struct_idxs = struct_probs.argmax(axis=2)[0]
        tokens: list[str] = []
        raw_bboxes: list[np.ndarray] = []

        inv_scale = float(_TABLE_MAX_LEN) / ratio
        for step_idx, char_idx_val in enumerate(struct_idxs):
            char_idx = int(char_idx_val)
            if step_idx > 0 and char_idx == end_idx:
                break
            if char_idx in (0, end_idx) or char_idx >= len(chars):
                continue
            tok = chars[char_idx]
            tokens.append(tok)
            if tok in ("<td>", "<td", "<td></td>"):
                bbox = bbox_preds[0, step_idx].copy()
                bbox[0::2] *= inv_scale
                bbox[1::2] *= inv_scale
                raw_bboxes.append(bbox)

        valid_count = sum(1 for b in raw_bboxes if not np.all(b == 0))
        if len(raw_bboxes) < 2 or valid_count < 2:
            return "", valid_count, set()

        cell_bboxes = np.stack(raw_bboxes, axis=0)
        html_str, matched_local = _match_cells_with_indices(
            tokens, cell_bboxes, local_ocr_boxes, local_lines
        )
        md_table, n_cells = html_table_to_markdown(html_str)
        return md_table, n_cells, matched_local

    def _infer_table_markdown(
        self,
        table_crop_bgr: np.ndarray,
        local_ocr_boxes: list[list[float]],
        local_lines: Sequence[LineResult],
    ) -> tuple[str, int]:
        md_table, n_cells, _ = self._infer_table_markdown_with_matches(
            table_crop_bgr, local_ocr_boxes, local_lines
        )
        return md_table, n_cells

    def format_page(self, bgr_img: np.ndarray, lines: Sequence[LineResult]) -> str:
        """Format a single upright page into Markdown with detected headings and pipe tables."""
        if not lines:
            return ""

        work_bgr = maybe_invert_dark_mode(bgr_img)
        self.ensure_loaded()
        layout_regions = self._detect_layout(work_bgr)
        table_boxes = [box for box, _sc, lbl in layout_regions if lbl == "table"]
        title_boxes = [box for box, _sc, lbl in layout_regions if lbl == "title"]

        line_boxes = [_line_xyxy(line) for line in lines]
        h, w = work_bgr.shape[:2]

        # Fallback to whole page if layout missed an explicit bordered table
        used_grid_fallback = False
        if not table_boxes and _has_explicit_table_grid(work_bgr):
            # Bounding box spanning detected lines with small margin, or whole image
            x1 = max(0.0, min(b[0] for b in line_boxes) - 16.0)
            y1 = max(0.0, min(b[1] for b in line_boxes) - 16.0)
            x2 = min(float(w), max(b[2] for b in line_boxes) + 16.0)
            y2 = min(float(h), max(b[3] for b in line_boxes) + 16.0)
            if (x2 - x1) >= 32.0 and (y2 - y1) >= 32.0:
                table_boxes = [[x1, y1, x2, y2]]
                used_grid_fallback = True

        consumed_indices: set[int] = set()
        blocks: list[tuple[float, str, str]] = []

        for tbox in table_boxes:
            tx1 = max(0, int(np.floor(tbox[0])))
            ty1 = max(0, int(np.floor(tbox[1])))
            tx2 = min(w, int(np.ceil(tbox[2])))
            ty2 = min(h, int(np.ceil(tbox[3])))
            if tx2 <= tx1 or ty2 <= ty1:
                continue

            member_indices = [
                idx for idx, lbox in enumerate(line_boxes) if idx not in consumed_indices and _center_in_box(lbox, tbox)
            ]
            if len(member_indices) < 2:
                continue

            crop = np.ascontiguousarray(work_bgr[ty1:ty2, tx1:tx2])
            local_boxes = [
                [
                    line_boxes[i][0] - tx1,
                    line_boxes[i][1] - ty1,
                    line_boxes[i][2] - tx1,
                    line_boxes[i][3] - ty1,
                ]
                for i in member_indices
            ]
            local_lines = [lines[i] for i in member_indices]
            md_table, n_cells, matched_local = self._infer_table_markdown_with_matches(
                crop, local_boxes, local_lines
            )
            if md_table and n_cells >= 2:
                if used_grid_fallback:
                    consumed_indices.update(member_indices[loc_i] for loc_i in matched_local)
                else:
                    consumed_indices.update(member_indices)
                blocks.append((float(ty1), "table", md_table))

        remaining_lines = [line for idx, line in enumerate(lines) if idx not in consumed_indices]
        if remaining_lines:
            grouped_rows = group_visual_lines(remaining_lines)
            for row in grouped_rows:
                row_text = join_row_segments(row)
                if not row_text:
                    continue
                row_boxes = [_line_xyxy(seg) for seg in row]
                y_top = min(b[1] for b in row_boxes)
                is_title = any(
                    _center_in_box(rb, tbox)
                    for rb in row_boxes
                    for tbox in title_boxes
                )
                if is_title and not row_text.lstrip().startswith("#"):
                    blocks.append((y_top, "heading", f"# {row_text}"))
                else:
                    blocks.append((y_top, "text", row_text))

        if not blocks:
            _, fallback = sort_lines_reading_order(lines)
            return fallback

        blocks.sort(key=lambda b: b[0])
        out_parts: list[str] = []
        prev_kind: str | None = None
        for _, kind, content in blocks:
            if not out_parts:
                out_parts.append(content)
            elif kind == "text" and prev_kind == "text":
                out_parts.append("\n" + content)
            else:
                out_parts.append("\n\n" + content)
            prev_kind = kind
        return "".join(out_parts)
