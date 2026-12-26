"""Upstream horizontal 2-page-spread detector and splitter.

Detects PDFs whose landscape sheets actually contain two vertical book pages
side-by-side (both born-digital vector PDFs and scanned image-only PDFs),
and materializes a cached single-page `despread.pdf` in `work_dir` *before*
forensics, OCR, layout, folio tracking, TOC parsing, and figure extraction.

Design invariants:
- Zero book-specific rules; works purely from geometry, ink/vertical-transition
  gutter cues, and document-level consensus.
- Portrait PDFs and genuine single-page landscape PDFs (slides, charts, wide
  photos with no consistent center gutter) are returned untouched.
- Born-digital vector spreads are split losslessly via PDFium `CropBox`
  (`pdf_backend.py` clips text, links, and native images to the active CropBox).
- Scanned image-only spreads are rendered upright at native embedded-image
  resolution (applying `/Rotate`), split at the detected per-sheet center gutter
  (with narrow dark-crease shaving and median fallback for one-sided sheets),
  and written cleanly with blank outer halves dropped.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdf_raw
from PIL import Image

from .diagnostics import record_pipeline_error
from .pdf_backend import extract_page_words_and_text, open_pdf

SPREAD_SPLIT_SCHEMA_VER = "1.0.0"

# Aspect ratio floor catches octavo/digest spreads like 790x616 (1.28) and
# standard letter/A4 spreads like 1224x792 (1.55) while ignoring portrait/square.
MIN_SPREAD_ASPECT = 1.18
GUTTER_SEARCH_LO = 0.43
GUTTER_SEARCH_HI = 0.57
MIN_SPREAD_SHEET_FRAC = 0.40
MIN_ONE_SIDE_INK = 0.018
BLANK_HALF_INK_MAX = 0.0045
MAX_CREASE_SHAVE_FRAC = 0.010


@dataclass
class SpreadSplitResult:
    source_pdf: str
    active_pdf: str
    applied: bool
    mode: str  # "none" | "vector_cropbox" | "raster_split"
    input_pages: int
    output_pages: int
    spreads_split: int
    portrait_kept: int
    dropped_blanks: int
    median_split_x: float
    cache_hit: bool = False
    schema_ver: str = SPREAD_SPLIT_SCHEMA_VER


def _quick_pdf_fingerprint(pdf_path: Path) -> str:
    st = pdf_path.stat()
    h = hashlib.sha256()
    h.update(f"{SPREAD_SPLIT_SCHEMA_VER}|{st.st_size}|{st.st_mtime_ns}".encode("ascii"))
    with pdf_path.open("rb") as fh:
        h.update(fh.read(65536))
        if st.st_size > 131072:
            fh.seek(-65536, 2)
            h.update(fh.read(65536))
    return h.hexdigest()[:24]


def _page_native_dpi(page: Any, width_pt: float) -> float:
    """Estimate native raster DPI for an image-only spread page (clamped [180, 320])."""
    if width_pt <= 0:
        return 220.0
    max_dim = 0
    try:
        n_obj = int(pdf_raw.FPDFPage_CountObjects(page.raw) or 0)
        for oi in range(n_obj):
            obj = pdf_raw.FPDFPage_GetObject(page.raw, oi)
            if pdf_raw.FPDFPageObj_GetType(obj) == pdf_raw.FPDF_PAGEOBJ_IMAGE:
                iw, ih = ctypes.c_uint(0), ctypes.c_uint(0)
                pdf_raw.FPDFImageObj_GetImagePixelSize(obj, ctypes.byref(iw), ctypes.byref(ih))
                max_dim = max(max_dim, int(iw.value), int(ih.value))
    except Exception:
        return 220.0
    if max_dim <= 0:
        return 220.0
    # PDF points are 1/72 inch; match max image dimension to the larger rendered page axis
    h_pt = float(page.get_height() or 0.0)
    span_in = max(width_pt, h_pt) / 72.0
    if span_in <= 0.1:
        return 220.0
    return float(max(180.0, min(320.0, round(max_dim / span_in, 1))))


def detect_visual_gutter(gray: np.ndarray) -> dict[str, Any]:
    """Locate a center vertical book-spine gutter on a grayscale horizontal spread.

    Combines two physical cues so both dark spine shadows and clean white flatbed
    gutters are found reliably while rejecting single-page landscape charts/photos:
    1. Low vertical-transition corridor: text lines alternate ink/paper vertically,
       whereas both white margins and uniform vertical spine shadows stay smooth.
    2. Dark crease valley inside or near that corridor (tracks hand-scan drift).
    """
    h, w = gray.shape
    if h < 40 or w < 60:
        return {
            "has_gutter": False,
            "two_sided": False,
            "split_x_frac": 0.5,
            "crease_half_frac": 0.0,
            "left_ink": 0.0,
            "right_ink": 0.0,
            "confidence": 0.0,
        }

    # Crop outer top/bottom margin noise (running edges)
    y0, y1 = int(h * 0.08), int(h * 0.92)
    band = gray[y0:y1, :].astype(np.float32)

    # Ink fraction relative to page background percentile (handles warm/gray paper scans)
    paper_lum = float(np.percentile(band, 90))
    ink_thr = min(210.0, max(120.0, paper_lum - 38.0))
    ink = band < ink_thr

    left_ink = float(ink[:, int(w * 0.05):int(w * 0.41)].mean())
    right_ink = float(ink[:, int(w * 0.59):int(w * 0.95)].mean())
    two_sided = left_ink >= MIN_ONE_SIDE_INK and right_ink >= MIN_ONE_SIDE_INK

    # Vertical transition density per column (high on text rows, low on margin OR uniform crease)
    dy = np.abs(np.diff(band, axis=0))
    col_trans = (dy > 18.0).mean(axis=0)
    # Also track row-level luminance mean per column to find spine crease valleys
    col_mean = band.mean(axis=0)
    col_ink = ink.mean(axis=0)

    # Smooth gently to suppress 1px speckles while preserving inner page margins and spine crease
    k = max(3, int(round(w * 0.008)) | 1)
    ker = np.ones(k, dtype=np.float32) / float(k)
    trans_s = np.convolve(col_trans, ker, mode="same")
    mean_s = np.convolve(col_mean, ker, mode="same")
    ink_s = np.convolve(col_ink, ker, mode="same")

    # Compare against flanking body regions (proves there is text/content on both sides)
    l_trans = float(np.percentile(trans_s[int(w * 0.10):int(w * 0.41)], 75))
    r_trans = float(np.percentile(trans_s[int(w * 0.59):int(w * 0.90)], 75))
    body_trans = min(l_trans, r_trans)

    sx0 = int(w * GUTTER_SEARCH_LO)
    sx1 = int(w * GUTTER_SEARCH_HI)
    sub_trans = trans_s[sx0:sx1]
    sub_mean = mean_s[sx0:sx1]
    sub_ink = ink_s[sx0:sx1]

    # Low-transition corridor columns (pure white gutter)
    trans_thr = max(0.028, body_trans * 0.30) if body_trans > 0.01 else 0.03
    low_t = sub_trans <= trans_thr
    best_run = (0, 0)
    cur_s = None
    for i, flag in enumerate(low_t):
        if flag and cur_s is None:
            cur_s = i
        elif not flag and cur_s is not None:
            if (i - cur_s) > (best_run[1] - best_run[0]):
                best_run = (cur_s, i)
            cur_s = None
    if cur_s is not None and (len(low_t) - cur_s) > (best_run[1] - best_run[0]):
        best_run = (cur_s, len(low_t))
    run_len = best_run[1] - best_run[0]
    run_frac = run_len / float(w)

    # Dark vertical spine crease (works even when the scanned crease is speckled/halftoned!).
    raw_center = col_mean[sx0:sx1]
    min_rel = int(np.argmin(raw_center))
    min_s_rel = int(np.argmin(sub_mean))
    min_x_abs = sx0 + min_s_rel
    min_lum = float(raw_center[min_rel])
    min_s_lum = float(sub_mean[min_s_rel])

    # Measure inner margins on *each* side of the candidate crease (handles ±7% scan drift)
    m_span = max(8, int(w * 0.07))
    l_flank = col_mean[max(0, min_x_abs - m_span):max(1, min_x_abs - 1)]
    r_flank = col_mean[min(w - 1, min_x_abs + 2):min(w, min_x_abs + m_span)]
    sh_l = float(np.max(l_flank)) if l_flank.size > 0 else paper_lum
    sh_r = float(np.max(r_flank)) if r_flank.size > 0 else paper_lum
    shoulder_lum = max(sh_l, sh_r, 1.0)
    # Allow slightly shaded inner margins on tight curved paperback scans (e.g. 220 vs 255 paper)
    both_margins = bool(sh_l >= paper_lum - 40.0 and sh_r >= paper_lum - 40.0)
    crease_drop = shoulder_lum - min_lum
    crease_s_drop = min(sh_l, sh_r) - min_s_lum

    # Body luminance distinguishes real text pages from solid dark bands/wide photos
    l_body_mean = float(col_mean[int(w * 0.10):int(w * 0.40)].mean())
    r_body_mean = float(col_mean[int(w * 0.60):int(w * 0.90)].mean())
    body_floor = min(l_body_mean, r_body_mean)
    # True spine valley is narrower than the search window relative to the surrounding text body
    dark_rel_body_frac = float((sub_mean < (body_floor - 10.0)).mean())
    has_spine_valley = bool(
        both_margins
        and crease_drop >= 24.0
        and crease_s_drop >= 12.0
        and dark_rel_body_frac <= 0.60
    )
    has_blank_corridor = bool(
        run_frac >= 0.012
        and (float(sub_ink[best_run[0]:best_run[1]].min()) < 0.04 or crease_drop >= 14.0)
        and sh_l >= paper_lum - 18.0
        and sh_r >= paper_lum - 18.0
    )

    if has_spine_valley:
        dark_thr = min(shoulder_lum - 12.0, min_s_lum + max(18.0, (shoulder_lum - min_s_lum) * 0.40))
        dl = min_s_rel
        while dl > 0 and float(sub_mean[dl - 1]) <= dark_thr:
            dl -= 1
        dr = min_s_rel
        while dr + 1 < len(sub_mean) and float(sub_mean[dr + 1]) <= dark_thr:
            dr += 1
        split_x = (sx0 + 0.5 * (dl + dr)) / float(w)
        crease_half = min(MAX_CREASE_SHAVE_FRAC, ((dr - dl + 1) * 0.5) / float(w))
    elif run_len >= 3:
        c_lo = (sx0 + best_run[0]) / float(w)
        c_hi = (sx0 + best_run[1]) / float(w)
        if c_lo <= 0.5 <= c_hi:
            split_x = 0.5
        else:
            split_x = 0.5 * (c_lo + c_hi)
        crease_half = 0.0
    else:
        split_x = 0.5
        crease_half = 0.0

    has_gutter = bool(two_sided and body_trans >= 0.02 and (has_spine_valley or has_blank_corridor))
    conf = 0.0
    if has_gutter:
        conf = min(1.0, (0.55 if has_spine_valley else 0.0) + (0.45 if has_blank_corridor else 0.0) + min(0.2, crease_s_drop / 120.0))
    return {
        "has_gutter": has_gutter,
        "two_sided": two_sided,
        "split_x_frac": float(max(GUTTER_SEARCH_LO, min(GUTTER_SEARCH_HI, split_x))),
        "crease_half_frac": float(crease_half),
        "left_ink": left_ink,
        "right_ink": right_ink,
        "confidence": float(conf),
    }


def detect_text_gutter(words: list[Any], pw: float, ph: float) -> dict[str, Any]:
    """Locate a center vertical gutter from extracted word boxes on a digital spread."""
    if ph <= 0 or pw < ph * MIN_SPREAD_ASPECT or len(words) < 6:
        return {"has_gutter": False, "two_sided": False, "split_x_frac": 0.5}

    mid_lo = pw * GUTTER_SEARCH_LO
    mid_hi = pw * GUTTER_SEARCH_HI
    # Exclude page-level wide whitespace/junk words
    good = [w for w in words if (w.text or "").strip() and (w.x1 - w.x0) < pw * 0.45]
    if len(good) < 6:
        return {"has_gutter": False, "two_sided": False, "split_x_frac": 0.5}

    left_n = sum(1 for w in good if 0.5 * (w.x0 + w.x1) < pw * 0.5)
    right_n = sum(1 for w in good if 0.5 * (w.x0 + w.x1) >= pw * 0.5)
    two_sided = left_n >= 2 and right_n >= 2

    # Check crossing words around the exact candidate gutter, sweeping intervals
    intervals = sorted((float(w.x0), float(w.x1)) for w in good)
    merged: list[tuple[float, float]] = []
    for a, b in intervals:
        if not merged or a > merged[-1][1]:
            merged.append((a, b))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))

    # Largest empty gap overlapping [mid_lo, mid_hi]; pick point closest to 0.5*pw inside it
    best_gap = (0.0, 0.5 * pw, 0.5 * pw, 0.5 * pw)
    for idx in range(len(merged) - 1):
        g0 = merged[idx][1]
        g1 = merged[idx + 1][0]
        if g1 <= g0:
            continue
        ov0 = max(g0, mid_lo)
        ov1 = min(g1, mid_hi)
        if ov1 <= ov0:
            continue
        gap_w = g1 - g0
        if gap_w > best_gap[0]:
            target_x = 0.5 * pw
            chosen = target_x if (g0 <= target_x <= g1) else 0.5 * (ov0 + ov1)
            best_gap = (gap_w, chosen, g0, g1)

    gap_frac = best_gap[0] / pw
    split_x = max(mid_lo, min(mid_hi, best_gap[1]))
    cross = sum(1 for w in good if w.x0 < split_x - pw * 0.008 and w.x1 > split_x + pw * 0.008)
    cross_ok = cross <= max(0, int(len(good) * 0.02))
    has_gutter = bool(two_sided and cross_ok and gap_frac >= 0.022)
    return {
        "has_gutter": has_gutter,
        "two_sided": two_sided,
        "split_x_frac": float(split_x / pw),
    }


def _nudge_split_off_ink(gray: np.ndarray, sx_frac: float, max_nudge_frac: float = 0.04) -> float:
    """Nudge a candidate split line off active text ink to the nearest clean white corridor."""
    h, w = gray.shape
    if w < 80 or h < 40:
        return sx_frac
    band = gray[int(h * 0.08):int(h * 0.92), :].astype(np.float32)
    paper_lum = float(np.percentile(band, 90))
    thr = min(210.0, max(120.0, paper_lum - 38.0))
    col_ink = (band < thr).mean(axis=0)
    mid = int(round(w * sx_frac))
    # Already in a clean zero-ink corridor
    if mid < 0 or mid >= w or float(col_ink[max(0, mid - 5):min(w, mid + 6)].max()) <= 0.018:
        return sx_frac
    rad = int(round(w * max_nudge_frac))
    lo = max(int(w * GUTTER_SEARCH_LO), mid - rad)
    hi = min(int(w * GUTTER_SEARCH_HI), mid + rad)
    best_x = mid
    best_val = float(col_ink[max(0, mid - 2):min(w, mid + 3)].mean())
    for x in range(lo, hi):
        win = float(col_ink[max(0, x - 3):min(w, x + 4)].mean())
        if win < best_val - 0.004 or (abs(win - best_val) <= 0.004 and abs(x - mid) < abs(best_x - mid)):
            best_val = win
            best_x = x
    if best_val <= 0.02 or best_val < float(col_ink[max(0, mid - 2):min(w, mid + 3)].mean()) - 0.015:
        return float(best_x / float(w))
    return sx_frac


def _half_ink_density(gray_half: np.ndarray) -> float:
    h, w = gray_half.shape
    if h < 16 or w < 16:
        return 0.0
    # Ignore extreme outer 2% border noise from scanner edges
    inner = gray_half[int(h * 0.02):int(h * 0.98), int(w * 0.02):int(w * 0.98)]
    if inner.size == 0:
        return 0.0
    paper_lum = float(np.percentile(inner, 90))
    thr = min(210.0, max(120.0, paper_lum - 38.0))
    return float((inner < thr).mean())


def _is_color_rgb(rgb: np.ndarray) -> bool:
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return False
    # Fast chroma estimate (avoid full HSV conversion)
    diff = np.maximum(np.maximum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2]).astype(np.int16) - np.minimum(
        np.minimum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2]
    ).astype(np.int16)
    return float(diff.mean()) > 4.5


def maybe_split_horizontal_spreads(
    pdf_path: Path,
    work_dir: Path,
    *,
    use_cache: bool = True,
) -> SpreadSplitResult:
    """Detect whether `pdf_path` is a horizontal 2-page-spread book and split upstream.

    Returns a `SpreadSplitResult` whose `active_pdf` is either the original `pdf_path`
    (when not a spread book) or `work_dir / "despread.pdf"` (when split).
    """
    pdf_path = Path(pdf_path)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    meta_path = work_dir / "despread_meta.json"
    out_pdf = work_dir / "despread.pdf"
    fp = _quick_pdf_fingerprint(pdf_path)

    if use_cache and meta_path.exists():
        try:
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
            if cached.get("fingerprint") == fp and cached.get("schema_ver") == SPREAD_SPLIT_SCHEMA_VER:
                active = Path(cached.get("active_pdf", ""))
                if not cached.get("applied"):
                    return SpreadSplitResult(
                        source_pdf=str(pdf_path),
                        active_pdf=str(pdf_path),
                        applied=False,
                        mode="none",
                        input_pages=int(cached.get("input_pages", 0)),
                        output_pages=int(cached.get("output_pages", 0)),
                        spreads_split=0,
                        portrait_kept=int(cached.get("portrait_kept", 0)),
                        dropped_blanks=0,
                        median_split_x=float(cached.get("median_split_x", 0.5)),
                        cache_hit=True,
                    )
                if active.exists() and active.stat().st_size > 100:
                    return SpreadSplitResult(
                        source_pdf=str(pdf_path),
                        active_pdf=str(active),
                        applied=True,
                        mode=str(cached.get("mode", "raster_split")),
                        input_pages=int(cached.get("input_pages", 0)),
                        output_pages=int(cached.get("output_pages", 0)),
                        spreads_split=int(cached.get("spreads_split", 0)),
                        portrait_kept=int(cached.get("portrait_kept", 0)),
                        dropped_blanks=int(cached.get("dropped_blanks", 0)),
                        median_split_x=float(cached.get("median_split_x", 0.5)),
                        cache_hit=True,
                    )
        except Exception as exc:
            record_pipeline_error("spread_split", "cache_read_failed", exc, work_dir=work_dir)

    doc = open_pdf(pdf_path)
    try:
        n_pages = len(doc)
        if n_pages == 0:
            return SpreadSplitResult(str(pdf_path), str(pdf_path), False, "none", 0, 0, 0, 0, 0, 0.5)

        dims: list[tuple[float, float, int]] = []
        landscape_idxs: list[int] = []
        for idx in range(n_pages):
            pg = doc[idx]
            try:
                w, h = float(pg.get_width()), float(pg.get_height())
                rot = int(pg.get_rotation() or 0) % 360
            finally:
                pg.close()
            dims.append((w, h, rot))
            if h > 0 and w >= h * MIN_SPREAD_ASPECT:
                landscape_idxs.append(idx)

        if not landscape_idxs or len(landscape_idxs) < max(1, int(n_pages * 0.25)):
            payload = {
                "fingerprint": fp,
                "schema_ver": SPREAD_SPLIT_SCHEMA_VER,
                "applied": False,
                "mode": "none",
                "input_pages": n_pages,
                "output_pages": n_pages,
                "portrait_kept": n_pages - len(landscape_idxs),
                "median_split_x": 0.5,
            }
            meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return SpreadSplitResult(str(pdf_path), str(pdf_path), False, "none", n_pages, n_pages, 0, n_pages - len(landscape_idxs), 0, 0.5)

        # Sample up to 24 evenly spaced landscape sheets to decide document-level spread consensus
        if len(landscape_idxs) <= 24:
            sample_idxs = list(landscape_idxs)
        else:
            sample_idxs = [landscape_idxs[int(round(i * (len(landscape_idxs) - 1) / 23.0))] for i in range(24)]

        text_pages = 0
        text_gutter_hits = 0
        vis_gutter_hits = 0
        split_xs: list[float] = []
        has_nonzero_rot = any(dims[i][2] != 0 for i in landscape_idxs)

        for idx in sample_idxs:
            pw, ph, _rot = dims[idx]
            _w, _h, _r, txt, words = extract_page_words_and_text(doc, idx)
            if len((txt or "").strip()) >= 40 and len(words) >= 6:
                text_pages += 1
                tg = detect_text_gutter(words, pw, ph)
                if tg["has_gutter"]:
                    text_gutter_hits += 1
                    split_xs.append(float(tg["split_x_frac"]))
                    continue
            # Visual fallback (covers image-only scans and text spreads with sparse lines)
            pg = doc[idx]
            try:
                scale = min(1.0, 420.0 / max(1.0, pw))
                g = np.asarray(pg.render(scale=scale).to_pil().convert("L"), dtype=np.uint8)
            finally:
                pg.close()
            vg = detect_visual_gutter(g)
            if vg["has_gutter"]:
                vis_gutter_hits += 1
                split_xs.append(float(vg["split_x_frac"]))

        total_hits = text_gutter_hits + vis_gutter_hits
        min_hits = 1 if len(sample_idxs) == 1 else max(2, int(np.ceil(len(sample_idxs) * MIN_SPREAD_SHEET_FRAC)))
        if total_hits < min_hits:
            payload = {
                "fingerprint": fp,
                "schema_ver": SPREAD_SPLIT_SCHEMA_VER,
                "applied": False,
                "mode": "none",
                "input_pages": n_pages,
                "output_pages": n_pages,
                "portrait_kept": n_pages - len(landscape_idxs),
                "median_split_x": 0.5,
            }
            meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return SpreadSplitResult(str(pdf_path), str(pdf_path), False, "none", n_pages, n_pages, 0, n_pages - len(landscape_idxs), 0, 0.5)

        med_split_x = float(np.median(split_xs)) if split_xs else 0.5
        use_vector_crop = (text_pages >= max(1, int(len(sample_idxs) * 0.6))) and (not has_nonzero_rot)

        tmp_pdf = work_dir / "despread.tmp.pdf"
        spreads_split = 0
        portrait_kept = 0
        dropped_blanks = 0
        out_pages = 0

        if use_vector_crop:
            dst = pdfium.PdfDocument.new()
            try:
                for idx in range(n_pages):
                    pw, ph, _rot = dims[idx]
                    is_land = ph > 0 and pw >= ph * MIN_SPREAD_ASPECT
                    if not is_land:
                        dst.import_pages(doc, pages=[idx])
                        portrait_kept += 1
                        out_pages += 1
                        continue
                    # Per-sheet text gutter refinement, falling back to book median on sparse covers/blanks
                    _w, _h, _r, txt, words = extract_page_words_and_text(doc, idx)
                    tg = detect_text_gutter(words, pw, ph) if len(words) >= 6 else {"has_gutter": False}
                    sx_frac = float(tg["split_x_frac"]) if tg["has_gutter"] else med_split_x
                    sx_pt = round(pw * sx_frac, 2)

                    # Check whether either half is completely empty (skip blank halves on vector spreads)
                    left_words = sum(1 for wd in words if 0.5 * (wd.x0 + wd.x1) < sx_pt)
                    right_words = sum(1 for wd in words if 0.5 * (wd.x0 + wd.x1) >= sx_pt)
                    keep_left = True
                    keep_right = True
                    if left_words == 0 or right_words == 0:
                        pg = doc[idx]
                        try:
                            sc = min(1.0, 320.0 / max(1.0, pw))
                            g = np.asarray(pg.render(scale=sc).to_pil().convert("L"), dtype=np.uint8)
                        finally:
                            pg.close()
                        mid_px = int(round(g.shape[1] * sx_frac))
                        if left_words == 0 and _half_ink_density(g[:, :mid_px]) < BLANK_HALF_INK_MAX:
                            keep_left = False
                        if right_words == 0 and _half_ink_density(g[:, mid_px:]) < BLANK_HALF_INK_MAX:
                            keep_right = False
                    if not keep_left and not keep_right:
                        keep_left = True

                    if keep_left:
                        dst.import_pages(doc, pages=[idx])
                        dst[out_pages].set_cropbox(0.0, 0.0, sx_pt, ph)
                        out_pages += 1
                    else:
                        dropped_blanks += 1
                    if keep_right:
                        dst.import_pages(doc, pages=[idx])
                        dst[out_pages].set_cropbox(sx_pt, 0.0, pw, ph)
                        out_pages += 1
                    else:
                        dropped_blanks += 1
                    spreads_split += 1
                dst.save(str(tmp_pdf))
            finally:
                dst.close()
            mode = "vector_cropbox"
        else:
            # Scanned image-only spreads: render upright at native DPI, split at per-sheet gutter, save cleanly.
            pil_pages: list[Image.Image] = []
            # Estimate native DPI from first landscape sheet (avoid per-page probing overhead when uniform)
            first_pg = doc[landscape_idxs[0]]
            try:
                nat_dpi = _page_native_dpi(first_pg, dims[landscape_idxs[0]][0])
            finally:
                first_pg.close()
            render_scale = nat_dpi / 72.0

            # Sample chroma across 5 pages to pick crisp grayscale vs RGB
            is_color = False
            chroma_idxs = sample_idxs[:: max(1, len(sample_idxs) // 5)][:5]
            for cidx in chroma_idxs:
                pg = doc[cidx]
                try:
                    rgb_s = np.asarray(pg.render(scale=0.35).to_pil().convert("RGB"), dtype=np.uint8)
                finally:
                    pg.close()
                if _is_color_rgb(rgb_s):
                    is_color = True
                    break

            for idx in range(n_pages):
                pw, ph, _rot = dims[idx]
                pg = doc[idx]
                try:
                    pil_full = pg.render(scale=render_scale).to_pil()
                finally:
                    pg.close()
                pil_full = pil_full.convert("RGB" if is_color else "L")
                arr = np.asarray(pil_full, dtype=np.uint8)
                gray = np.asarray(pil_full.convert("L"), dtype=np.uint8) if is_color else arr

                is_land = ph > 0 and pw >= ph * MIN_SPREAD_ASPECT
                if not is_land:
                    pil_pages.append(pil_full)
                    portrait_kept += 1
                    out_pages += 1
                    continue

                vg = detect_visual_gutter(gray)
                orig_sx = float(vg["split_x_frac"]) if vg["has_gutter"] else med_split_x
                # Always ensure the cut never slices through active text ink (e.g. shifted one-sided sheets)
                sx_frac = _nudge_split_off_ink(gray, orig_sx)
                shave_frac = float(vg["crease_half_frac"]) if (vg["has_gutter"] and abs(sx_frac - orig_sx) < 0.003) else 0.0
                full_w = arr.shape[1]
                mid_px = int(round(full_w * sx_frac))
                shave_px = int(round(full_w * shave_frac))
                lx1 = max(20, mid_px - shave_px)
                rx0 = min(full_w - 20, mid_px + shave_px)

                l_gray = gray[:, :lx1]
                r_gray = gray[:, rx0:]
                keep_left = _half_ink_density(l_gray) >= BLANK_HALF_INK_MAX
                keep_right = _half_ink_density(r_gray) >= BLANK_HALF_INK_MAX
                if not keep_left and not keep_right:
                    keep_left = True

                if keep_left:
                    pil_pages.append(Image.fromarray(arr[:, :lx1]))
                    out_pages += 1
                else:
                    dropped_blanks += 1
                if keep_right:
                    pil_pages.append(Image.fromarray(arr[:, rx0:]))
                    out_pages += 1
                else:
                    dropped_blanks += 1
                spreads_split += 1

            if pil_pages:
                pil_pages[0].save(
                    str(tmp_pdf),
                    format="PDF",
                    resolution=nat_dpi,
                    save_all=True,
                    append_images=pil_pages[1:],
                    quality=92,
                    title="",
                )
            for im in pil_pages:
                im.close()
            mode = "raster_split"

        tmp_pdf.replace(out_pdf)
        res = SpreadSplitResult(
            source_pdf=str(pdf_path),
            active_pdf=str(out_pdf),
            applied=True,
            mode=mode,
            input_pages=n_pages,
            output_pages=out_pages,
            spreads_split=spreads_split,
            portrait_kept=portrait_kept,
            dropped_blanks=dropped_blanks,
            median_split_x=round(med_split_x, 4),
            cache_hit=False,
        )
        payload = asdict(res)
        payload["fingerprint"] = fp
        meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return res
    finally:
        doc.close()
