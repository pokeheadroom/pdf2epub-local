"""Permissive ONNX layout detection & image-masked text/figure separation (v0.3.0).

Uses `rapid-layout` with Apache-2.0 `PP_DOC_LAYOUTV3` ONNX weights (zero LLM!) to:
1. Separate photographs/plates from essay columns on flattened/scanned pages
2. Expand framed advertisements/illustrations to their enclosing printed border
   so embedded ad copy stays inside the figure image instead of leaking into prose
3. Merge multi-photo historical reproductions (e.g., reproduced newspaper pages)
   into a single archival plate while preserving outside commentary columns intact
4. Paint figure bboxes pure white before running high-contrast Tesseract 5 OCR so
   stamped/interior text inside photos never pollutes extracted prose, while faint
   gray commentary paragraphs outside photos are recovered cleanly
5. Detect and stitch facing panoramic double-page photo spreads (`even` -> `odd`).
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytesseract
from PIL import Image

from .diagnostics import install_silent_pytesseract, load_jsonl_cache_records, record_pipeline_error

install_silent_pytesseract()
from .ocr import LineBox
from .vision import normalize_background_gray

_LAYOUT_ENGINE: Any = None
_LAYOUT_CHECKED = False


def get_optional_layout_engine() -> Any | None:
    """Lazily load `rapid-layout` `PP_DOC_LAYOUTV3` (Apache-2.0 ONNX) with optional CUDA/DirectML acceleration."""
    global _LAYOUT_ENGINE, _LAYOUT_CHECKED
    if _LAYOUT_CHECKED:
        return _LAYOUT_ENGINE
    _LAYOUT_CHECKED = True
    try:
        from rapid_layout import ModelType, RapidLayout, RapidLayoutInput  # type: ignore
        from .bootstrap import find_local_model_path, record_tool_event
        from .ocr import detect_onnx_execution_providers

        managed_model = find_local_model_path("pp_doc_layoutv3.onnx", pkg_fallback=None)
        model_kw: dict[str, Any] = {"model_type": ModelType.PP_DOC_LAYOUTV3}
        if managed_model is not None:
            model_kw["model_dir_or_path"] = str(managed_model)

        providers = detect_onnx_execution_providers()
        use_cuda = "CUDAExecutionProvider" in providers
        use_dml = (not use_cuda) and ("DmlExecutionProvider" in providers)
        if use_cuda or use_dml:
            try:
                engine_cfg: dict[str, Any] = {"use_cuda": True} if use_cuda else {"use_dml": True}
                cfg_gpu = RapidLayoutInput(**model_kw, engine_cfg=engine_cfg)
                _LAYOUT_ENGINE = RapidLayout(cfg=cfg_gpu)
                record_tool_event("pp_doc_layoutv3", "info", "runtime_loaded", f"Loaded with {'CUDA' if use_cuda else 'DirectML'} ({'toolset' if managed_model else 'package_cache'})")
                return _LAYOUT_ENGINE
            except Exception as exc:
                record_tool_event("pp_doc_layoutv3", "warn", "gpu_fallback", f"{'CUDA' if use_cuda else 'DirectML'} init failed: {exc}")
                record_pipeline_error("pp_doc_layoutv3", "gpu_fallback", exc, level="warn", extra={"provider": "CUDA" if use_cuda else "DirectML"})
                warnings.warn(
                    f"RapidLayout GPU provider init ({'CUDA' if use_cuda else 'DirectML'}) failed; falling back to CPU: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        cfg = RapidLayoutInput(**model_kw)
        _LAYOUT_ENGINE = RapidLayout(cfg=cfg)
        record_tool_event("pp_doc_layoutv3", "info", "runtime_loaded", f"Loaded on CPU ({'toolset' if managed_model else 'package_cache'})")
    except Exception as exc:
        from .bootstrap import record_tool_event

        record_tool_event("pp_doc_layoutv3", "error", "runtime_load_failed", str(exc))
        record_pipeline_error("pp_doc_layoutv3", "runtime_load_failed", exc, level="error")
        _LAYOUT_ENGINE = None
    return _LAYOUT_ENGINE


def is_layout_engine_available() -> bool:
    try:
        import rapid_layout  # noqa: F401

        return True
    except ImportError as exc:
        record_pipeline_error("pp_doc_layoutv3", "availability_check_failed", exc, level="info")
        return False


@dataclass
class ExtractedFigure:
    fig_id: str
    filename: str
    bbox_px: list[int]  # [x0, y0, x1, y1]
    width: int
    height: int
    is_panorama: bool = False
    is_full_bleed: bool = False
    caption: str = ""
    pdf_pages: list[int] = field(default_factory=list)
    content_hash: str = ""


@dataclass
class HybridPageResult:
    pdf_page: int
    width_pt: float
    height_pt: float
    img_w: int
    img_h: int
    is_two_col: bool
    figures: list[ExtractedFigure] = field(default_factory=list)
    raw_caption_boxes: list[list[float]] = field(default_factory=list)
    lines: list[LineBox] = field(default_factory=list)
    layer_mode: str = "flattened_raster"
    recovery_event: dict[str, Any] | None = None
    tables: list[dict[str, Any]] = field(default_factory=list)


def _cluster_line_positions(idxs: np.ndarray, gap: int = 8) -> list[int]:
    """Return cluster center coordinates for 1-D pixel index runs."""
    if len(idxs) == 0:
        return []
    centers: list[int] = []
    start = int(idxs[0])
    prev = start
    for v in idxs[1:]:
        iv = int(v)
        if iv - prev > gap:
            centers.append((start + prev) // 2)
            start = iv
        prev = iv
    centers.append((start + prev) // 2)
    return centers


def detect_bordered_tables(
    rgb: np.ndarray,
    *,
    layout_boxes: Any = None,
    layout_classes: Any = None,
    layout_scores: Any = None,
) -> list[list[float]]:
    """Detect ruled/bordered tables via OpenCV morphological grid extraction + optional ONNX table boxes.

    100% general across languages and layouts: finds rectangular grids with >=3 horizontal rules,
    >=3 vertical rules, and >=6 grid intersections covering >=3% of page area, plus high-confidence
    PP-DocLayoutV3 `table` detections.
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(255 - gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -3)
    h_pre = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    v_pre = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    h_len = max(32, int(w * 0.18))
    v_len = max(24, int(h * 0.045))
    h_lines = cv2.morphologyEx(h_pre, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))
    v_lines = cv2.morphologyEx(v_pre, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))
    h_d = cv2.dilate(h_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    v_d = cv2.dilate(v_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    grid = cv2.bitwise_or(h_d, v_d)
    inter = cv2.bitwise_and(h_d, v_d)
    num_l, _labels, stats, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)

    boxes: list[list[float]] = []
    for lbl in range(1, num_l):
        x, y, bw_c, bh_c, _area = stats[lbl]
        if bw_c < w * 0.32 or bh_c < h * 0.055:
            continue
        if (bw_c * bh_c) / max(1.0, float(w * h)) < 0.03:
            continue
        sub_inter = inter[y : y + bh_c, x : x + bw_c]
        n_int, _, _, _ = cv2.connectedComponentsWithStats(sub_inter, connectivity=8)
        n_inter = n_int - 1
        h_proj = np.sum(h_lines[y : y + bh_c, x : x + bw_c] > 0, axis=1)
        v_proj = np.sum(v_lines[y : y + bh_c, x : x + bw_c] > 0, axis=0)
        nh = len(_cluster_line_positions(np.where(h_proj > bw_c * 0.28)[0]))
        nv = len(_cluster_line_positions(np.where(v_proj > bh_c * 0.28)[0]))
        if n_inter >= 6 and nh >= 3 and nv >= 3:
            boxes.append([float(x), float(y), float(x + bw_c), float(y + bh_c)])

    if layout_boxes is not None and layout_classes is not None and layout_scores is not None:
        for tb_raw, t_cls, t_sc in zip(layout_boxes, layout_classes, layout_scores):
            if str(t_cls).lower() != "table" or float(t_sc) < 0.55:
                continue
            bx0, by0, bx1, by1 = [float(v) for v in tb_raw]
            area_f = ((bx1 - bx0) * (by1 - by0)) / max(1.0, float(w * h))
            if area_f < 0.035 or (bx1 - bx0) < w * 0.30 or (by1 - by0) < h * 0.06:
                continue
            # Deduplicate against already-found OpenCV grid boxes
            dup = False
            for eb in boxes:
                ix0, iy0 = max(bx0, eb[0]), max(by0, eb[1])
                ix1, iy1 = min(bx1, eb[2]), min(by1, eb[3])
                if ix1 > ix0 and iy1 > iy0:
                    inter_a = (ix1 - ix0) * (iy1 - iy0)
                    min_a = min((bx1 - bx0) * (by1 - by0), (eb[2] - eb[0]) * (eb[3] - eb[1]))
                    if inter_a / max(1.0, min_a) >= 0.35:
                        dup = True
                        break
            if not dup:
                boxes.append([bx0, by0, bx1, by1])

    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def extract_scanned_table_item(
    rgb_hi: np.ndarray,
    bbox_px_ref: list[float],
    ref_w: int,
    ref_h: int,
    width_pt: float,
    height_pt: float,
    fig_dir: Path,
    pno: int,
    table_idx: int,
    *,
    lang: str = "spa",
    jpeg_quality: int = 86,
) -> dict[str, Any]:
    """Extract a detected table on a scanned page as a crisp table figure crop with OCR alt text
    (or semantic HTML <table> when a clean <=4-col grid achieves high cell-OCR confidence).
    """
    import html as _html

    hh, hw = rgb_hi.shape[:2]
    sx = hw / max(1.0, float(ref_w))
    sy = hh / max(1.0, float(ref_h))
    # Tight outer padding avoids slicing descenders of table titles immediately above the top border
    pad = max(2, int(round(min(hw, hh) * 0.002)))
    x0 = max(0, int(round(bbox_px_ref[0] * sx)) - pad)
    y0 = max(0, int(round(bbox_px_ref[1] * sy)) - pad)
    x1 = min(hw, int(round(bbox_px_ref[2] * sx)) + pad)
    y1 = min(hh, int(round(bbox_px_ref[3] * sy)) + pad)
    crop = rgb_hi[y0:y1, x0:x1]
    bbox_pt = [
        round(bbox_px_ref[0] * width_pt / max(1.0, float(ref_w)), 1),
        round(bbox_px_ref[1] * height_pt / max(1.0, float(ref_h)), 1),
        round(bbox_px_ref[2] * width_pt / max(1.0, float(ref_w)), 1),
        round(bbox_px_ref[3] * height_pt / max(1.0, float(ref_h)), 1),
    ]

    # Try clean cell-by-cell grid HTML reconstruction for simple 2-4 column bordered tables
    ch, cw = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(255 - gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -3)
    h_lines = cv2.morphologyEx(
        cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(24, int(cw * 0.25)), 1)),
    )
    v_lines = cv2.morphologyEx(
        cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, int(ch * 0.20)))),
    )
    # Use 0.25 coverage + gap=6 so slightly skewed/thin top header borders are never missed
    row_ys = _cluster_line_positions(np.where(np.sum(h_lines > 0, axis=1) > cw * 0.25)[0], gap=6)
    col_xs = _cluster_line_positions(np.where(np.sum(v_lines > 0, axis=0) > ch * 0.25)[0], gap=6)

    n_rows = max(0, len(row_ys) - 1)
    n_cols = max(0, len(col_xs) - 1)
    outer_borders_ok = (
        len(row_ys) >= 3
        and len(col_xs) >= 3
        and row_ys[0] <= ch * 0.08
        and (ch - row_ys[-1]) <= ch * 0.08
        and col_xs[0] <= cw * 0.08
        and (cw - col_xs[-1]) <= cw * 0.08
    )
    html_tbl = ""
    alt_parts: list[str] = []

    if outer_borders_ok and 2 <= n_cols <= 4 and 2 <= n_rows <= 16:
        cell_confs: list[float] = []
        grid_texts: list[list[str]] = []
        grid_complete = True
        bullet_noise_hits = 0
        junk_tok_hits = 0
        norm_gray = normalize_background_gray(gray, sigma=25.0, suppress_bleed=True, bleed_strength="soft")
        for r_i in range(n_rows):
            ry0, ry1 = row_ys[r_i] + 5, row_ys[r_i + 1] - 5
            if ry1 - ry0 < 12:
                # Never silently skip a row band (which drops Row 1 or promotes Row 2 to <thead>)
                grid_complete = False
                break
            row_cells: list[str] = []
            for c_i in range(n_cols):
                cx0, cx1 = col_xs[c_i] + 5, col_xs[c_i + 1] - 5
                if cx1 - cx0 < 12:
                    grid_complete = False
                    break
                cell_img = norm_gray[ry0:ry1, cx0:cx1]
                # Upscale compact table cells before Tesseract so 7-9pt serif glyphs meet optimal cap height
                if cell_img.shape[0] < 160:
                    cell_img = cv2.resize(cell_img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                # Pad cell with white border so Tesseract does not clip edge letters
                cell_pad = cv2.copyMakeBorder(cell_img, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
                try:
                    tsv = pytesseract.image_to_data(
                        cell_pad, lang=lang, config="--oem 1 --psm 6", output_type=pytesseract.Output.DICT
                    )
                    w_toks: list[str] = []
                    for wi in range(len(tsv["text"])):
                        wt = (tsv["text"][wi] or "").strip()
                        wc = float(tsv["conf"][wi])
                        if wt and wc >= 0:
                            wt = wt.strip("|¦‖")
                            if wt:
                                w_toks.append(wt)
                                cell_confs.append(wc)
                    c_txt = re.sub(r"\s+", " ", " ".join(w_toks)).strip()
                    from .normalize import repair_smallcaps_mixed_case as _rsc
                    c_txt, _ = _rsc(c_txt)
                except Exception as exc:
                    record_pipeline_error(
                        "layout_onnx",
                        "table_cell_ocr_failed",
                        exc,
                        level="warn",
                        extra={"pdf_page": pno, "row": r_i, "col": c_i},
                    )
                    c_txt = ""
                if c_txt:
                    # Detect OCR-corrupted bullet prefixes (`"Secretario`, `‘Mayordomo`, `:•Aguador`, `«Danza`)
                    if re.search(r'(?:^|\s)[:;«»]•|(?:^|\s)["«»]\s*[A-ZÁÉÍÓÚÜÑ]', c_txt) and c_txt.count('"') % 2 == 1:
                        bullet_noise_hits += 1
                    if re.search(r"(?:^|\s)[‘’'](?=[A-ZÁÉÍÓÚÜÑ])", c_txt) and c_txt.count("'") % 2 == 0:
                        bullet_noise_hits += 1
                    bullet_noise_hits += len(re.findall(r"(?:^|\s)[:;][•·-]?[A-ZÁÉÍÓÚÜÑ]", c_txt))
                    if re.search(r"_{3,}|[¢§~]|(?<![\w])[‘’']\s*[A-ZÁÉÍÓÚÜÑ]{2,}", c_txt):
                        junk_tok_hits += 1
                row_cells.append(c_txt)
                if c_txt:
                    alt_parts.append(c_txt)
            if not grid_complete:
                break
            grid_texts.append(row_cells)

        mean_c = (sum(cell_confs) / len(cell_confs)) if cell_confs else 0.0
        non_empty = sum(1 for r in grid_texts for c in r if c)
        total_cells = max(1, sum(len(r) for r in grid_texts))
        if (
            grid_complete
            and len(grid_texts) == n_rows
            and len(grid_texts) >= 2
            and mean_c >= 84.0
            and (non_empty / total_cells) >= 0.55
            and bullet_noise_hits < 2
            and junk_tok_hits == 0
        ):
            rows_h: list[str] = ['<div class="table-wrap"><table class="extracted-table">']
            rows_h.append("<thead><tr>" + "".join(f"<th>{_html.escape(c)}</th>" for c in grid_texts[0]) + "</tr></thead>")
            rows_h.append("<tbody>")
            for r_cells in grid_texts[1:]:
                rows_h.append("<tr>" + "".join(f"<td>{_html.escape(c)}</td>" for c in r_cells) + "</tr>")
            rows_h.append("</tbody></table></div>")
            html_tbl = "\n".join(rows_h)

    if html_tbl:
        return {
            "bbox_pt": bbox_pt,
            "html": html_tbl,
            "img_file": "",
            "alt_text": " ".join(alt_parts)[:800],
        }

    # Fallback: crisp cropped table figure JPEG + accessible OCR alt text
    fig_dir.mkdir(parents=True, exist_ok=True)
    tfname = f"table_{pno:03d}_{table_idx}.jpg"
    # Snap crop cleanly to detected outer table rules when present so title descenders above never bleed in
    save_crop = crop
    if outer_borders_ok:
        sx0 = max(0, x0 + col_xs[0] - 2)
        sy0 = max(0, y0 + row_ys[0] - 2)
        sx1 = min(hw, x0 + col_xs[-1] + 2)
        sy1 = min(hh, y0 + row_ys[-1] + 2)
        if (sx1 - sx0) >= 60 and (sy1 - sy0) >= 40:
            save_crop = rgb_hi[sy0:sy1, sx0:sx1]
    Image.fromarray(save_crop).save(str(fig_dir / tfname), format="JPEG", quality=jpeg_quality, optimize=True, progressive=True)
    if not alt_parts:
        try:
            raw_alt = pytesseract.image_to_string(
                normalize_background_gray(gray, sigma=25.0, suppress_bleed=True, bleed_strength="soft"),
                lang=lang,
                config="--oem 1 --psm 6",
            )
            alt_text = re.sub(r"\s+", " ", raw_alt or "").strip()[:800]
        except Exception as exc:
            record_pipeline_error(
                "layout_onnx",
                "table_alt_ocr_failed",
                exc,
                level="warn",
                extra={"pdf_page": pno, "table_idx": table_idx},
            )
            alt_text = ""
    else:
        alt_text = " ".join(alt_parts)[:800]
    return {
        "bbox_pt": bbox_pt,
        "html": "",
        "img_file": tfname,
        "width": int(cw),
        "height": int(ch),
        "alt_text": alt_text,
    }


def expand_to_enclosing_frame(rgb: np.ndarray, box: list[float]) -> list[float]:
    """Expand an image bbox to its tight enclosing rectangular printed border, if present.

    Keeps framed ads/illustrations (e.g., portrait + product copy inside one black rule)
    together as a single figure instead of leaking interior ad copy into body prose.
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    bx0, by0, bx1, by1 = [float(v) for v in box]
    b_area = max(1.0, (bx1 - bx0) * (by1 - by0))
    best = [bx0, by0, bx1, by1]
    best_area = float(h * w)

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = float(cw * ch)
        if area < b_area * 1.12 or area > b_area * 2.6 or area > h * w * 0.72:
            continue
        if x <= bx0 + 18 and y <= by0 + 18 and x + cw >= bx1 - 18 and y + ch >= by1 - 18:
            roi_e = edges[y : y + ch, x : x + cw]
            top_hit = float(roi_e[:4, :].max(axis=0).mean()) / 255.0
            bot_hit = float(roi_e[-4:, :].max(axis=0).mean()) / 255.0
            lft_hit = float(roi_e[:, :4].max(axis=1).mean()) / 255.0
            rgt_hit = float(roi_e[:, -4:].max(axis=1).mean()) / 255.0
            if sum(1 for s in (top_hit, bot_hit, lft_hit, rgt_hit) if s >= 0.72) >= 3 and area < best_area:
                best = [float(x), float(y), float(x + cw), float(y + ch)]
                best_area = area
    return best


def merge_nested_photo_plate(
    rgb: np.ndarray,
    boxes: Any,
    classes: Any,
    scores: Any,
    min_img_conf: float = 0.45,
) -> list[list[float]]:
    """Merge clustered multi-photo reproductions (e.g., newspaper pages) into one plate.

    Never crosses into horizontally disjoint commentary/body text columns outside the plate.
    """
    h, w = rgb.shape[:2]
    img_boxes = [
        [float(v) for v in b]
        for b, c, s in zip(boxes, classes, scores)
        if c == "image" and float(s) >= min_img_conf
    ]
    if not img_boxes:
        return []
    if len(img_boxes) == 1:
        return [expand_to_enclosing_frame(rgb, img_boxes[0])]

    union = [
        min(b[0] for b in img_boxes),
        min(b[1] for b in img_boxes),
        max(b[2] for b in img_boxes),
        max(b[3] for b in img_boxes),
    ]
    u_area = ((union[2] - union[0]) * (union[3] - union[1])) / max(1.0, float(w * h))

    outside_text: list[list[float]] = []
    for b, c, s in zip(boxes, classes, scores):
        if c in ("image", "header", "footer", "number") or float(s) < 0.40:
            continue
        bf = [float(v) for v in b]
        overlap_x = min(bf[2], union[2]) - max(bf[0], union[0])
        if overlap_x <= 0.15 * max(1.0, bf[2] - bf[0]):
            outside_text.append(bf)

    # Dense collage / reproduced newspaper plate (>=3 sub-images spanning >=25% of page)
    if len(img_boxes) >= 3 and u_area >= 0.25:
        ux0, uy0, ux1, uy1 = union
        for b, c, s in zip(boxes, classes, scores):
            if c in ("footer", "number", "image") or float(s) < 0.45:
                continue
            bf = [float(v) for v in b]
            if bf[0] >= ux0 - 40 and bf[2] <= ux1 + 40 and bf[1] >= uy0 - 170 and bf[3] <= uy1 + 60:
                ux0 = min(ux0, bf[0])
                uy0 = min(uy0, bf[1])
                ux1 = max(ux1, bf[2])
                uy1 = max(uy1, bf[3])
        for ob in outside_text:
            if ob[0] > union[2] - 20:
                ux1 = min(ux1, ob[0] - 12.0)
            elif ob[2] < union[0] + 20:
                ux0 = max(ux0, ob[2] + 12.0)
        return [[max(0.0, ux0 - 14.0), max(0.0, uy0 - 14.0), min(float(w), ux1 + 14.0), min(float(h), uy1 + 14.0)]]

    # Otherwise keep distinct photos separate (expanding framed ads and deduplicating nested overlaps)
    expanded = [expand_to_enclosing_frame(rgb, b) for b in img_boxes]
    kept: list[list[float]] = []
    for cand in sorted(expanded, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        cx0, cy0, cx1, cy1 = cand
        c_area = max(1.0, (cx1 - cx0) * (cy1 - cy0))
        contained = False
        for k in kept:
            ix0, iy0 = max(cx0, k[0]), max(cy0, k[1])
            ix1, iy1 = min(cx1, k[2]), min(cy1, k[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if inter / c_area >= 0.72:
                contained = True
                break
        if not contained:
            kept.append(cand)
    # Sort top-to-bottom, left-to-right
    kept.sort(key=lambda b: (b[1], b[0]))
    return kept


def _ocr_masked_page_tsv(
    gray: np.ndarray,
    pw_pt: float,
    ph_pt: float,
    lang: str = "spa",
    psm: int = 3,
) -> list[LineBox]:
    gh, gw = gray.shape[:2]
    sx = pw_pt / max(1, gw)
    sy = ph_pt / max(1, gh)
    config = f"--psm {psm} --oem 1 -c preserve_interword_spaces=0"
    tsv = pytesseract.image_to_data(gray, lang=lang, config=config, output_type=pytesseract.Output.DICT)
    grouped: dict[tuple[int, int, int], list[int]] = {}
    for i in range(len(tsv["text"])):
        if int(tsv["level"][i]) != 5:
            continue
        word = (tsv["text"][i] or "").strip()
        if not word:
            continue
        if float(tsv["conf"][i]) < 0:
            continue
        key = (int(tsv["block_num"][i]), int(tsv["par_num"][i]), int(tsv["line_num"][i]))
        grouped.setdefault(key, []).append(i)

    lines: list[LineBox] = []
    for (blk, par, _ln), idxs in grouped.items():
        words = [tsv["text"][i].strip() for i in idxs]
        confs = [float(tsv["conf"][i]) for i in idxs]
        avg_conf = sum(confs) / max(1, len(confs))
        if avg_conf < 22.0 and len("".join(words)) <= 4:
            continue
        x0 = min(int(tsv["left"][i]) for i in idxs) * sx
        y0 = min(int(tsv["top"][i]) for i in idxs) * sy
        x1 = max(int(tsv["left"][i]) + int(tsv["width"][i]) for i in idxs) * sx
        y1 = max(int(tsv["top"][i]) + int(tsv["height"][i]) for i in idxs) * sy
        lines.append(
            LineBox(
                x0=round(x0, 1),
                y0=round(y0, 1),
                x1=round(x1, 1),
                y1=round(y1, 1),
                text=" ".join(words),
                conf=round(avg_conf, 1),
                block_id=blk,
                par_id=par,
                font_size=round(max(4.0, (y1 - y0) * 0.78), 1),
            )
        )
    return lines


def _enhance_faint_gray_text(gray: np.ndarray) -> np.ndarray:
    """Gentle contrast lift for light-gray book captions without dropping faint lines."""
    ink_dark = float((gray < 120).mean())
    ink_mid = float(((gray >= 120) & (gray < 215)).mean())
    if ink_dark < 0.008 and ink_mid > 0.005:
        stretched = np.clip((gray.astype(np.float32) - 85.0) / (236.0 - 85.0) * 255.0, 0.0, 255.0)
        return np.clip(0.35 * gray.astype(np.float32) + 0.65 * stretched, 0.0, 255.0).astype(np.uint8)
    return gray


def ocr_masked_canvas(
    rgb_ocr: np.ndarray,
    fig_boxes_ref: list[list[float]],
    ref_w: int,
    ref_h: int,
    width_pt: float,
    height_pt: float,
    *,
    lang: str = "spa",
    is_narrow_side_col: bool = False,
) -> list[LineBox]:
    """Mask figure bboxes white on a high-DPI render (e.g. 240 DPI) and run Tesseract 5 TSV."""
    oh, ow = rgb_ocr.shape[:2]
    sx = ow / max(1.0, float(ref_w))
    sy = oh / max(1.0, float(ref_h))
    masked = rgb_ocr.copy()
    masked_area = 0.0
    for fb in fig_boxes_ref:
        x0 = max(0, int(round(fb[0] * sx)))
        y0 = max(0, int(round(fb[1] * sy)))
        x1 = min(ow, int(round(fb[2] * sx)))
        y1 = min(oh, int(round(fb[3] * sy)))
        if x1 > x0 and y1 > y0:
            masked[y0:y1, x0:x1] = 255
            masked_area += float((x1 - x0) * (y1 - y0))
    rem_frac = 1.0 - masked_area / max(1.0, float(ow * oh))
    if rem_frac < 0.08:
        return []
    norm = normalize_background_gray(masked, sigma=31.0, suppress_bleed=True, bleed_strength="soft")
    norm = _enhance_faint_gray_text(norm)
    psm = 6 if (is_narrow_side_col or (fig_boxes_ref and rem_frac < 0.35)) else 3
    return _ocr_masked_page_tsv(norm, width_pt, height_pt, lang=lang, psm=psm)


def segment_and_ocr_hybrid_page(
    rgb: np.ndarray,
    pdf_page: int,
    width_pt: float,
    height_pt: float,
    fig_dir: Path,
    layout_engine: Any,
    *,
    rgb_ocr: np.ndarray | None = None,
    lang: str = "spa",
    jpeg_quality: int = 84,
) -> HybridPageResult:
    """Detect figures on `rgb` (~1280px), crop figures cleanly, and run high-DPI masked OCR."""
    h, w = rgb.shape[:2]
    res = layout_engine(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    fig_boxes = merge_nested_photo_plate(rgb, res.boxes, res.class_names, res.scores)
    cap_boxes = [
        [float(v) for v in b]
        for b, c, s in zip(res.boxes, res.class_names, res.scores)
        if c in ("figure_title", "vision_footnote") and float(s) >= 0.45
    ]
    text_boxes = [
        [float(v) for v in b]
        for b, c, s in zip(res.boxes, res.class_names, res.scores)
        if c == "text" and float(s) >= 0.45
    ]
    left_t = sum(1 for b in text_boxes if 0.5 * (b[0] + b[2]) < w * 0.48 and (b[2] - b[0]) < w * 0.52)
    right_t = sum(1 for b in text_boxes if 0.5 * (b[0] + b[2]) > w * 0.52 and (b[2] - b[0]) < w * 0.52)
    is_two_col = (left_t >= 1 and right_t >= 1 and not fig_boxes) or (left_t >= 2 and right_t >= 1)
    is_narrow_side_col = bool(fig_boxes) and bool(text_boxes) and max((b[2] - b[0]) / max(1.0, w) for b in text_boxes) < 0.36

    figures: list[ExtractedFigure] = []
    used_boxes: list[list[float]] = []
    fig_dir.mkdir(parents=True, exist_ok=True)
    for idx, fb in enumerate(fig_boxes, start=1):
        x0 = max(0, int(round(fb[0])))
        y0 = max(0, int(round(fb[1])))
        x1 = min(w, int(round(fb[2])))
        y1 = min(h, int(round(fb[3])))
        if x1 - x0 < 60 or y1 - y0 < 60:
            continue
        area_frac = ((x1 - x0) * (y1 - y0)) / max(1.0, float(w * h))
        if area_frac < 0.02:
            continue
        fname = f"fig_{pdf_page:03d}_{idx}.jpg"
        crop = rgb[y0:y1, x0:x1]
        Image.fromarray(crop).save(str(fig_dir / fname), format="JPEG", quality=jpeg_quality, optimize=True, progressive=True)
        figures.append(
            ExtractedFigure(
                fig_id=f"fig-{pdf_page:03d}-{idx}",
                filename=fname,
                bbox_px=[x0, y0, x1, y1],
                width=x1 - x0,
                height=y1 - y0,
                is_full_bleed=(area_frac >= 0.72),
                pdf_pages=[pdf_page],
            )
        )
        used_boxes.append([float(x0), float(y0), float(x1), float(y1)])

    ocr_img = rgb_ocr if rgb_ocr is not None else rgb
    lines = ocr_masked_canvas(
        ocr_img,
        used_boxes,
        w,
        h,
        width_pt,
        height_pt,
        lang=lang,
        is_narrow_side_col=is_narrow_side_col,
    )

    return HybridPageResult(
        pdf_page=pdf_page,
        width_pt=round(width_pt, 1),
        height_pt=round(height_pt, 1),
        img_w=w,
        img_h=h,
        is_two_col=is_two_col,
        figures=figures,
        raw_caption_boxes=cap_boxes,
        lines=lines,
    )


def can_stitch_panoramic_pair(even_res: HybridPageResult, odd_res: HybridPageResult) -> bool:
    """Detect facing even->odd spreads sharing one continuous panoramic photograph."""
    if even_res.pdf_page % 2 != 0 or odd_res.pdf_page != even_res.pdf_page + 1:
        return False
    if len(even_res.figures) != 1 or len(odd_res.figures) != 1:
        return False
    ef = even_res.figures[0]
    of = odd_res.figures[0]
    ew, eh = even_res.img_w, even_res.img_h
    ow, oh = odd_res.img_w, odd_res.img_h
    touches_right = ef.bbox_px[2] >= ew * 0.96
    touches_left = of.bbox_px[0] <= ow * 0.04
    # Must span most of the height on both facing pages
    ev_h_frac = (ef.bbox_px[3] - ef.bbox_px[1]) / max(1.0, float(eh))
    od_h_frac = (of.bbox_px[3] - of.bbox_px[1]) / max(1.0, float(oh))
    # Right page should be mostly photo (full-bleed continuation)
    return bool(touches_right and touches_left and ev_h_frac >= 0.72 and od_h_frac >= 0.72 and of.is_full_bleed)


def equalize_panorama_seam(left_bgr: np.ndarray, right_bgr: np.ndarray, blend_px: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Halo-free row-wise vertical low-pass gutter equalization for facing panoramic spreads (KI-05).

    1. Lifts non-uniform curved inner-fold scanner shadows (`gain >= 1.0`) against an outer
       reference band so bright sky is never darkened by shadow compensation.
    2. Matches row-wise exposure across the seam using edge-preserving vertical smoothing
       (preventing dark foreground subjects from bleeding into adjacent bright sky) with a
       strict darkening floor (`min_gain = 0.94`, max sky drop <= ~15/255) while compensating
       the darker side toward the clamped brighter side and attenuating mismatched dark/bright
       foreground boundaries across the fold.
    """
    h, wl = left_bgr.shape[:2]
    wr = right_bgr.shape[1]
    blend = max(24, min(blend_px, wl // 2, wr // 2))
    sample_w = max(6, min(20, blend // 5))
    ref_w = max(12, min(40, wl // 6, wr // 6))

    lf = left_bgr.astype(np.float32)
    rf = right_bgr.astype(np.float32)

    ky = max(15, int(round(h * 0.12)) | 1)
    sigma_y = max(5.0, ky / 3.0)

    def _smooth_vertical(strip: np.ndarray) -> np.ndarray:
        prof = strip.mean(axis=1, keepdims=True)
        return cv2.GaussianBlur(prof, (1, ky), sigmaX=0.0, sigmaY=sigma_y, borderType=cv2.BORDER_REFLECT)

    # C1-continuous cosine feathering from 0 (outer edge of blend) to 1 (at seam)
    t_l = np.linspace(0.0, 1.0, blend, dtype=np.float32)
    l_ramp = (0.5 * (1.0 - np.cos(np.pi * t_l)))[None, :, None]
    r_ramp = l_ramp[:, ::-1, :]

    # Step 1: Curved spine-shadow lift (strictly brightening: gain >= 1.0, never darkens sky!)
    l_ref_start = max(0, wl - blend - ref_w)
    l_ref_end = max(l_ref_start + 1, wl - blend)
    r_ref_start = min(wr - 1, blend)
    r_ref_end = min(wr, blend + ref_w)

    l_outer = _smooth_vertical(lf[:, l_ref_start:l_ref_end, :])
    r_outer = _smooth_vertical(rf[:, r_ref_start:r_ref_end, :])

    l_strip_lp = cv2.GaussianBlur(lf[:, -blend:, :], (1, ky), sigmaX=0.0, sigmaY=sigma_y, borderType=cv2.BORDER_REFLECT)
    r_strip_lp = cv2.GaussianBlur(rf[:, :blend, :], (1, ky), sigmaX=0.0, sigmaY=sigma_y, borderType=cv2.BORDER_REFLECT)
    kx = max(7, (blend // 6) | 1)
    l_strip_lp = cv2.GaussianBlur(l_strip_lp, (kx, 1), sigmaX=kx / 3.0, sigmaY=0.0, borderType=cv2.BORDER_REPLICATE)
    r_strip_lp = cv2.GaussianBlur(r_strip_lp, (kx, 1), sigmaX=kx / 3.0, sigmaY=0.0, borderType=cv2.BORDER_REPLICATE)

    l_shadow_ratio = np.clip(l_outer / np.maximum(l_strip_lp, 16.0), 1.0, 1.35)
    r_shadow_ratio = np.clip(r_outer / np.maximum(r_strip_lp, 16.0), 1.0, 1.35)

    lf[:, -blend:, :] *= 1.0 + 0.55 * (l_shadow_ratio - 1.0) * l_ramp
    rf[:, :blend, :] *= 1.0 + 0.55 * (r_shadow_ratio - 1.0) * r_ramp

    # Step 2: Edge-preserving row-wise seam exposure matching (halo-free in bright sky)
    # Bilateral filter preserves sharp sky/foreground transitions while smoothing noise along y
    l_edge_u8 = np.clip(lf[:, -sample_w:, :], 0, 255).astype(np.uint8)
    r_edge_u8 = np.clip(rf[:, :sample_w, :], 0, 255).astype(np.uint8)
    l_bf = cv2.bilateralFilter(l_edge_u8, d=11, sigmaColor=24, sigmaSpace=24).astype(np.float32)
    r_bf = cv2.bilateralFilter(r_edge_u8, d=11, sigmaColor=24, sigmaSpace=24).astype(np.float32)
    l_seam = l_bf.mean(axis=1, keepdims=True)  # (H, 1, 3)
    r_seam = r_bf.mean(axis=1, keepdims=True)  # (H, 1, 3)

    # Mild vertical smoothing (small kernel) so row-to-row gain is smooth without sky bleed
    k_small = max(5, int(round(h * 0.02)) | 1)
    l_seam = cv2.GaussianBlur(l_seam, (1, k_small), sigmaX=0.0, sigmaY=k_small / 3.0, borderType=cv2.BORDER_REFLECT)
    r_seam = cv2.GaussianBlur(r_seam, (1, k_small), sigmaX=0.0, sigmaY=k_small / 3.0, borderType=cv2.BORDER_REFLECT)

    # Strict darkening floor (0.94 -> max drop <= 15.3/255 on white sky) + asymmetric lift on darker side
    min_gain = 0.94
    max_gain = 1.38
    target = 0.5 * (l_seam + r_seam)
    # Where one side hits the darkening floor, lift the opposite side toward the clamped brighter edge
    l_clamped_target = np.maximum(target, l_seam * min_gain)
    r_clamped_target = np.maximum(target, r_seam * min_gain)
    eff_target = np.maximum(l_clamped_target, r_clamped_target)

    l_gain = np.clip(eff_target / np.maximum(l_seam, 10.0), min_gain, max_gain)
    r_gain = np.clip(eff_target / np.maximum(r_seam, 10.0), min_gain, max_gain)

    # Attenuate matching on extreme foreground-vs-sky step edges (|l - r| > 90) to prevent halos
    seam_lum_diff = np.abs(l_seam.mean(axis=2, keepdims=True) - r_seam.mean(axis=2, keepdims=True))
    edge_weight = np.clip(1.0 - np.maximum(0.0, seam_lum_diff - 55.0) / 85.0, 0.25, 1.0)
    l_gain = 1.0 + (l_gain - 1.0) * edge_weight
    r_gain = 1.0 + (r_gain - 1.0) * edge_weight

    lf[:, -blend:, :] *= 1.0 + (l_gain - 1.0) * l_ramp
    rf[:, :blend, :] *= 1.0 + (r_gain - 1.0) * r_ramp
    return np.clip(lf, 0, 255).astype(np.uint8), np.clip(rf, 0, 255).astype(np.uint8)


def stitch_panoramic_pair(
    even_fig: ExtractedFigure,
    odd_fig: ExtractedFigure,
    fig_dir: Path,
    *,
    jpeg_quality: int = 84,
    feather_seam: bool = True,
) -> ExtractedFigure | None:
    """Horizontally join two facing panoramic crop images with optional feathered seam matching."""
    p_l = fig_dir / even_fig.filename
    p_r = fig_dir / odd_fig.filename
    if not p_l.exists() or not p_r.exists():
        return None
    l_arr = cv2.imread(str(p_l))
    r_arr = cv2.imread(str(p_r))
    if l_arr is None or r_arr is None:
        return None
    target_h = min(l_arr.shape[0], r_arr.shape[0])
    l_res = cv2.resize(l_arr, (int(round(l_arr.shape[1] * target_h / l_arr.shape[0])), target_h), interpolation=cv2.INTER_AREA)
    r_res = cv2.resize(r_arr, (int(round(r_arr.shape[1] * target_h / r_arr.shape[0])), target_h), interpolation=cv2.INTER_AREA)
    if feather_seam:
        l_res, r_res = equalize_panorama_seam(l_res, r_res, blend_px=120)
    pano_bgr = np.hstack([l_res, r_res])
    # Cap max panoramic width so EPUB remains responsive on e-ink / mobile readers
    if pano_bgr.shape[1] > 2000:
        scale = 2000.0 / pano_bgr.shape[1]
        pano_bgr = cv2.resize(pano_bgr, (2000, int(round(pano_bgr.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    fname = f"pano_{even_fig.pdf_pages[0]:03d}_{odd_fig.pdf_pages[0]:03d}.jpg"
    pano_rgb = cv2.cvtColor(pano_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(pano_rgb).save(str(fig_dir / fname), format="JPEG", quality=jpeg_quality, optimize=True, progressive=True)
    return ExtractedFigure(
        fig_id=f"pano-{even_fig.pdf_pages[0]:03d}-{odd_fig.pdf_pages[0]:03d}",
        filename=fname,
        bbox_px=[0, 0, pano_rgb.shape[1], pano_rgb.shape[0]],
        width=int(pano_rgb.shape[1]),
        height=int(pano_rgb.shape[0]),
        is_panorama=True,
        is_full_bleed=False,
        pdf_pages=[even_fig.pdf_pages[0], odd_fig.pdf_pages[0]],
    )


def save_hybrid_cache_line(cache_path: Path, res: HybridPageResult) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        **asdict(res),
        "figures": [asdict(f) for f in res.figures],
        "lines": [asdict(l) for l in res.lines],
    }
    with cache_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_hybrid_cache(cache_path: Path) -> dict[int, HybridPageResult]:
    out: dict[int, HybridPageResult] = {}
    records = load_jsonl_cache_records(cache_path, "pdf_page", component="hybrid_cache")
    for pno, rec in records.items():
        try:
            out[pno] = HybridPageResult(
                pdf_page=int(rec["pdf_page"]),
                width_pt=float(rec["width_pt"]),
                height_pt=float(rec["height_pt"]),
                img_w=int(rec["img_w"]),
                img_h=int(rec["img_h"]),
                is_two_col=bool(rec["is_two_col"]),
                figures=[ExtractedFigure(**f) for f in rec.get("figures", [])],
                raw_caption_boxes=rec.get("raw_caption_boxes", []),
                lines=[LineBox(**l) for l in rec.get("lines", [])],
                layer_mode=rec.get("layer_mode", "flattened_raster"),
                recovery_event=rec.get("recovery_event"),
                tables=list(rec.get("tables", [])),
            )
        except (KeyError, TypeError, ValueError) as exc:
            record_pipeline_error("hybrid_cache", "decode_record_failed", exc, level="warn", extra={"pdf_page": pno})
    return out
