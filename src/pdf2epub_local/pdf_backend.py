"""Permissive PDF inspection and rendering backend (pypdfium2 + pdfminer.six).

Replaces AGPL-licensed PDF bindings so the core package stays MIT-licensed:
- pypdfium2 (Apache-2.0 / BSD-3-Clause): fast page rendering, metadata, text & bbox extraction
- pdfminer.six (MIT): raw XObject SMask, BaseFont (GlyphLessFont), invisible text
  render mode (`3 Tr`), and outline inspection without running expensive layout analysis
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pypdfium2 as pdfium
from pdfminer.pdfdocument import PDFDocument
from pdfminer.pdfpage import PDFPage
from pdfminer.pdfparser import PDFParser
from pdfminer.pdftypes import resolve1


@dataclass
class RawWordBox:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    is_bold: bool = False
    is_italic: bool = False
    font_size: float = 0.0
    runs: list[tuple[str, bool, bool]] | None = None
    color_hex: str = ""


@dataclass
class RawLineBox:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    block_id: int = 0
    par_id: int = 0
    font_size: float = 10.0
    is_bold: bool = False
    is_italic: bool = False
    style_runs: list[tuple[str, bool, bool]] | None = None
    color_hex: str = ""


@dataclass
class PdfStructureProbe:
    pages_with_smask: set[int]
    pages_with_glyphless: set[int]
    pages_with_invisible_text: set[int]
    pages_image_count: dict[int, int]
    has_outlines: bool
    outline_titles: list[tuple[int, str]]


def probe_pdf_structure(pdf_path: Path) -> PdfStructureProbe:
    """Fast raw-object scan via pdfminer.six (no layout tree evaluation)."""
    smask_pages: set[int] = set()
    glyphless_pages: set[int] = set()
    invisible_pages: set[int] = set()
    img_counts: dict[int, int] = {}
    has_outlines = False
    outline_titles: list[tuple[int, str]] = []

    with Path(pdf_path).open("rb") as fh:
        parser = PDFParser(fh)
        pdoc = PDFDocument(parser)
        try:
            for item in pdoc.get_outlines():
                has_outlines = True
                lvl, title = item[0], item[1]
                if title:
                    outline_titles.append((int(lvl), str(title)))
                if len(outline_titles) >= 500:
                    break
        except Exception:
            pass

        for idx, page in enumerate(PDFPage.create_pages(pdoc)):
            pno = idx + 1
            try:
                res = resolve1(page.resources) or {}
                xobjs = resolve1(res.get("XObject")) or {}
                n_img = 0
                has_sm = False
                for val in xobjs.values():
                    xv = resolve1(val)
                    attrs = getattr(xv, "attrs", None)
                    if isinstance(attrs, dict):
                        subtype = str(attrs.get("Subtype", ""))
                        if "Image" in subtype:
                            n_img += 1
                            if attrs.get("SMask"):
                                has_sm = True
                img_counts[pno] = n_img
                if has_sm:
                    smask_pages.add(pno)

                fonts = resolve1(res.get("Font")) or {}
                for fv in fonts.values():
                    fobj = resolve1(fv)
                    if isinstance(fobj, dict):
                        bf = str(fobj.get("BaseFont", ""))
                        if "glyphless" in bf.lower():
                            glyphless_pages.add(pno)
                            break

                # Sample raw content stream for `3 Tr` (invisible OCR layer)
                if n_img > 0 and pno not in glyphless_pages:
                    cnt = resolve1(page.contents)
                    streams = cnt if isinstance(cnt, list) else ([cnt] if cnt is not None else [])
                    for st in streams[:2]:
                        st_obj = resolve1(st)
                        if hasattr(st_obj, "get_data"):
                            try:
                                raw = st_obj.get_data()
                                if b"3 Tr" in raw:
                                    invisible_pages.add(pno)
                                    break
                            except Exception:
                                continue
            except Exception:
                img_counts.setdefault(pno, 0)

    return PdfStructureProbe(
        pages_with_smask=smask_pages,
        pages_with_glyphless=glyphless_pages,
        pages_with_invisible_text=invisible_pages,
        pages_image_count=img_counts,
        has_outlines=has_outlines,
        outline_titles=outline_titles,
    )


def get_pdf_metadata(doc: pdfium.PdfDocument) -> dict[str, str]:
    keys = ("Title", "Author", "Subject", "Keywords", "Creator", "Producer", "CreationDate", "ModDate")
    out: dict[str, str] = {}
    for k in keys:
        try:
            out[k.lower()] = str(doc.get_metadata_value(k) or "")
        except Exception:
            out[k.lower()] = ""
    return out


def render_page_rgb_from_doc(doc: pdfium.PdfDocument, page_index: int, dpi: int = 200) -> np.ndarray:
    """Render a PDF page to an HxWx3 uint8 RGB numpy array via PDFium."""
    page = doc[page_index]
    try:
        scale = float(dpi) / 72.0
        bitmap = page.render(scale=scale)
        try:
            arr = bitmap.to_numpy()
            mode = getattr(bitmap, "mode", "BGR")
            if mode == "BGR":
                return arr[:, :, ::-1].copy()
            if mode == "BGRA":
                return arr[:, :, 2::-1].copy()
            if mode == "RGB":
                return arr[:, :, :3].copy()
            if mode == "RGBA":
                return arr[:, :, :3].copy()
            if arr.ndim == 2:
                return np.repeat(arr[:, :, None], 3, axis=2)
            return arr[:, :, :3].copy()
        finally:
            bitmap.close()
    finally:
        page.close()


def _char_style_from_pdfium(tp_raw: Any, idx: int, font_buf: Any, flags_c: Any) -> tuple[bool, bool, float]:
    """Query font bold/italic flags and point size for a single character index in PDFium.

    Checks explicit font-name weight descriptors *before* `FPDFText_GetFontWeight()` because
    some subsetted sans-serif fonts (e.g., `Amiko-Regular`) report bogus weights >= 600
    (even 1400+) while italic/bold variants report 545.
    """
    import ctypes
    import pypdfium2.raw as pdf_raw

    is_bold = False
    is_italic = False
    fsize = 0.0
    try:
        pdf_raw.FPDFText_GetFontInfo(tp_raw, idx, font_buf, 256, ctypes.byref(flags_c))
        fname = font_buf.value.decode("utf-8", "ignore").lower()
        fl = int(flags_c.value)
        wt = int(pdf_raw.FPDFText_GetFontWeight(tp_raw, idx)) if hasattr(pdf_raw, "FPDFText_GetFontWeight") else 400
        fsize = float(pdf_raw.FPDFText_GetFontSize(tp_raw, idx) or 0.0)
        if any(k in fname for k in ("bold", "black", "heavy", "semibold", "demi", "extrab", "ultrab")):
            is_bold = True
        elif any(k in fname for k in ("regular", "normal", "book", "roman", "light", "thin", "extralight", "ultralight", "medium")):
            is_bold = False
        else:
            is_bold = wt >= 600
        is_italic = bool(fl & 0x40) or any(k in fname for k in ("italic", "oblique", "slant"))
    except Exception:
        pass
    return is_bold, is_italic, fsize


def _assemble_words_from_charboxes(
    tp: Any,
    page_h: float,
    *,
    include_styles: bool = False,
) -> tuple[str, list[RawWordBox]] | None:
    """Assemble whole-word boxes from PDFium per-char boxes (avoids overlapping rect bigrams & 1-char splits)."""
    import ctypes

    n_chars = int(tp.count_chars() or 0)
    if n_chars <= 0:
        return "", []
    full_txt = tp.get_text_range(0, n_chars) or ""
    if len(full_txt) != n_chars:
        return None

    font_buf = ctypes.create_string_buffer(256) if include_styles else None
    flags_c = ctypes.c_int(0) if include_styles else None
    rc_c = ctypes.c_uint(0) if include_styles else None
    gc_c = ctypes.c_uint(0) if include_styles else None
    bc_c = ctypes.c_uint(0) if include_styles else None
    ac_c = ctypes.c_uint(0) if include_styles else None
    import pypdfium2.raw as _pdf_raw_col

    words: list[RawWordBox] = []
    cur_chars: list[str] = []
    cur_runs: list[list[Any]] = []
    cur_colors: list[str] = []
    cur_x0 = cur_y0 = cur_x1 = cur_y1 = 0.0
    cur_bold = False
    cur_italic = False
    cur_fsize = 0.0
    prev_ch = ""
    prev_x0 = prev_y0 = prev_x1 = prev_yc = 0.0
    prev_h = 8.0

    def _flush() -> None:
        nonlocal cur_chars, cur_runs, cur_colors, cur_bold, cur_italic, cur_fsize
        if not cur_chars:
            return
        w_txt = "".join(cur_chars).strip()
        if w_txt:
            runs_out = None
            dom_col = ""
            if include_styles and cur_runs:
                runs_out = [(r[0], bool(r[1]), bool(r[2])) for r in cur_runs if r[0]]
                # Keep majority bold/italic on the word box itself
                if len(runs_out) > 1:
                    tot_a = sum(max(1, sum(1 for c in t if c.isalpha())) for t, _b, _i in runs_out if any(c.isalpha() for c in t))
                    if tot_a > 0:
                        cur_bold = (sum(sum(1 for c in t if c.isalpha()) for t, b, _i in runs_out if b) / tot_a) >= 0.55
                        cur_italic = (sum(sum(1 for c in t if c.isalpha()) for t, _b, it in runs_out if it) / tot_a) >= 0.55
            if include_styles and cur_colors:
                sat_cols = [c for c in cur_colors if c]
                if sat_cols and len(sat_cols) >= len(cur_colors) * 0.5:
                    from collections import Counter as _Ctr
                    dom_col = _Ctr(sat_cols).most_common(1)[0][0]
            words.append(
                RawWordBox(
                    x0=cur_x0,
                    y0=cur_y0,
                    x1=cur_x1,
                    y1=cur_y1,
                    text=w_txt,
                    is_bold=cur_bold,
                    is_italic=cur_italic,
                    font_size=round(cur_fsize, 1),
                    runs=runs_out,
                    color_hex=dom_col,
                )
            )
        cur_chars = []
        cur_runs = []
        cur_colors = []
        cur_bold = False
        cur_italic = False
        cur_fsize = 0.0

    for i in range(n_chars):
        ch = full_txt[i]
        if ch == "\ufffe":
            ch = "-"
        if ch in ("\r", "\n", "\t", "\x00", "\u200b", "\ufeff") or ch.isspace():
            _flush()
            continue
        try:
            left, bottom, right, top = tp.get_charbox(i)
        except Exception:
            continue
        y0 = max(0.0, float(page_h) - float(top))
        y1 = max(y0, float(page_h) - float(bottom))
        x0 = max(0.0, float(left))
        x1 = max(x0, float(right))
        if (x1 - x0) <= 0.0 and (y1 - y0) <= 0.0 and ord(ch) < 32:
            continue

        # Skip fake-bold duplicate glyph drawn on top of the exact same coordinates
        if cur_chars and ch == prev_ch and abs(x0 - prev_x0) <= 0.8 and abs(y0 - prev_y0) <= 0.8:
            continue

        yc = 0.5 * (y0 + y1)
        ch_h = max(4.0, y1 - y0)
        if cur_chars:
            cur_yc = 0.5 * (cur_y0 + cur_y1)
            cur_h = max(4.0, cur_y1 - cur_y0, prev_h, ch_h)
            vert_inside = (y0 >= cur_y0 - 3.0 and y1 <= cur_y1 + 3.0)
            # Small upper/lower punctuation (e.g. curly apostrophe `’` after descender `y`) stays in word band
            is_tiny_punct = (ch in ("'", "’", "‘", '"', "“", "”", "-", "–", "—", ".", ",", ";", ":", "°", "ª", "º")) or (
                prev_ch in ("'", "’", "‘", '"', "“", "”")
            )
            line_break = (not vert_inside) and (
                abs(yc - cur_yc) > max(4.5, cur_h * (0.75 if is_tiny_punct else 0.58))
            )
            gap_x = x0 - prev_x1
            narrow_sidebearing = (prev_ch in ("1", "i", "l", "I", "t", "f", "r", ".", ",", "/")) or (ch in ("1", ".", ",", "/"))
            gap_mult = 0.54 if narrow_sidebearing else 0.42
            word_gap = gap_x > max(2.6 if narrow_sidebearing else 2.2, cur_h * gap_mult)
            if line_break or word_gap:
                _flush()

        ch_b = ch_i = False
        ch_fs = 0.0
        ch_col = ""
        if include_styles:
            ch_b, ch_i, ch_fs = _char_style_from_pdfium(tp.raw, i, font_buf, flags_c)
            if hasattr(_pdf_raw_col, "FPDFText_GetFillColor"):
                try:
                    if _pdf_raw_col.FPDFText_GetFillColor(
                        tp.raw, i, ctypes.byref(rc_c), ctypes.byref(gc_c), ctypes.byref(bc_c), ctypes.byref(ac_c)
                    ):
                        rr, gg, bb = int(rc_c.value), int(gc_c.value), int(bc_c.value)
                        if (max(rr, gg, bb) - min(rr, gg, bb)) >= 45 and min(rr, gg, bb) <= 220:
                            ch_col = f"#{rr:02x}{gg:02x}{bb:02x}"
                except Exception:
                    ch_col = ""

        if not cur_chars:
            cur_chars = [ch]
            cur_x0, cur_y0, cur_x1, cur_y1 = x0, y0, x1, y1
            if include_styles:
                cur_bold, cur_italic, cur_fsize = ch_b, ch_i, ch_fs
                cur_runs = [[ch, ch_b, ch_i]]
                if ch.isalnum():
                    cur_colors = [ch_col]
        else:
            cur_chars.append(ch)
            cur_x0 = min(cur_x0, x0)
            cur_y0 = min(cur_y0, y0)
            cur_x1 = max(cur_x1, x1)
            cur_y1 = max(cur_y1, y1)
            if include_styles:
                if ch_fs > cur_fsize and ch.isalpha():
                    cur_fsize = ch_fs
                if cur_runs and cur_runs[-1][1] == ch_b and cur_runs[-1][2] == ch_i:
                    cur_runs[-1][0] += ch
                else:
                    cur_runs.append([ch, ch_b, ch_i])
                if ch.isalnum():
                    cur_colors.append(ch_col)

        prev_ch = ch
        prev_x0, prev_y0, prev_x1, prev_yc, prev_h = x0, y0, x1, yc, ch_h

    _flush()
    return full_txt.replace("\ufffe", "-"), words


def _get_page_crop_x_window(page: Any) -> tuple[float, float] | None:
    """Return `(cb_left, cb_right)` when a page's CropBox restricts MediaBox horizontally."""
    try:
        mb = page.get_mediabox()
        cb = page.get_cropbox()
        if not mb or not cb:
            return None
        mb_l, _mb_b, mb_r, _mb_t = [float(v) for v in mb]
        cb_l, _cb_b, cb_r, _cb_t = [float(v) for v in cb]
        if (cb_r - cb_l) > 10.0 and ((cb_r - cb_l) < (mb_r - mb_l) - 1.0 or cb_l > mb_l + 1.0):
            return cb_l, cb_r
    except Exception:
        return None
    return None


def _clip_words_to_crop_x(words: list[RawWordBox], crop_win: tuple[float, float]) -> list[RawWordBox]:
    cb_l, cb_r = crop_win
    max_w = max(1.0, cb_r - cb_l)
    kept: list[RawWordBox] = []
    for wd in words:
        xc = 0.5 * (wd.x0 + wd.x1)
        if xc < cb_l - 0.5 or xc > cb_r + 0.5:
            continue
        x0 = max(0.0, min(max_w, wd.x0 - cb_l))
        x1 = max(x0, min(max_w, wd.x1 - cb_l))
        kept.append(
            RawWordBox(
                x0=x0, y0=wd.y0, x1=x1, y1=wd.y1, text=wd.text,
                is_bold=wd.is_bold, is_italic=wd.is_italic,
                font_size=wd.font_size, runs=wd.runs, color_hex=wd.color_hex,
            )
        )
    return kept


def extract_page_words_and_text(
    doc: pdfium.PdfDocument,
    page_index: int,
    *,
    include_styles: bool = False,
) -> tuple[float, float, int, str, list[RawWordBox]]:
    """Return `(width_pt, height_pt, rotation_deg, plain_text, word_boxes)` with top-left origin.

    Uses per-character PDFium boxes (`get_charbox`) to assemble whole words directly, preventing
    kerning-overlapping duplicate bigrams (`Wh Wh`, `Yo Yo`, `aj aj`) and 1-char word shredding
    caused by `get_rect()` + `get_text_bounded()`. Falls back to bounded rects only if char indices
    diverge from `get_text_range()`. When a virtual CropBox restricts MediaBox horizontally
    (from upstream 2-page spread splitting), words and text are clipped and shifted to `[0..width_pt]`.
    """
    page = doc[page_index]
    try:
        w, h = page.get_size()
        rot = int(page.get_rotation() or 0) % 360
        crop_win = _get_page_crop_x_window(page) if rot == 0 else None
        tp = page.get_textpage()
        try:
            assembled = _assemble_words_from_charboxes(tp, float(h), include_styles=include_styles)
            if assembled is not None:
                txt, words = assembled
                if crop_win is not None:
                    words = _clip_words_to_crop_x(words, crop_win)
                    txt = "\n".join(ln.text for ln in group_words_into_lines(words))
                return float(w), float(h), rot, txt, words

            txt = (tp.get_text_range() or "").replace("\ufffe", "-")
            n_rects = int(tp.count_rects() or 0)
            words = []
            for i in range(n_rects):
                left, bottom, right, top = tp.get_rect(i)
                piece = (tp.get_text_bounded(left, bottom, right, top) or "").strip()
                if not piece:
                    continue
                # Convert PDF bottom-left origin -> standard top-left origin
                y0 = max(0.0, float(h) - float(top))
                y1 = max(y0, float(h) - float(bottom))
                x0 = max(0.0, float(left))
                x1 = max(x0, float(right))
                words.append(RawWordBox(x0=x0, y0=y0, x1=x1, y1=y1, text=re.sub(r"\s+", " ", piece)))
            if crop_win is not None:
                words = _clip_words_to_crop_x(words, crop_win)
                txt = "\n".join(ln.text for ln in group_words_into_lines(words))
            return float(w), float(h), rot, txt, words
        finally:
            tp.close()
    finally:
        page.close()


def _dedup_overlapping_word_boxes(row: list[RawWordBox]) -> list[RawWordBox]:
    """Drop duplicate/overlapping identical or fake-bold word boxes along the same baseline."""
    if len(row) <= 1:
        return row
    ordered = sorted(row, key=lambda wd: (wd.x0, -(wd.x1 - wd.x0)))
    kept: list[RawWordBox] = []
    for wd in ordered:
        txt_w = wd.text.strip()
        if not txt_w:
            continue
        is_dup = False
        for k_idx in range(len(kept) - 1, max(-1, len(kept) - 5), -1):
            prev = kept[k_idx]
            y_ov = min(wd.y1, prev.y1) - max(wd.y0, prev.y0)
            min_h = max(1.0, min(wd.y1 - wd.y0, prev.y1 - prev.y0))
            if y_ov < 0.45 * min_h:
                continue
            x_ov = min(wd.x1, prev.x1) - max(wd.x0, prev.x0)
            min_w = max(0.5, min(wd.x1 - wd.x0, prev.x1 - prev.x0))
            txt_p = prev.text.strip()
            if txt_w == txt_p and (x_ov >= 0.05 * min_w or abs(wd.x0 - prev.x1) <= 1.2):
                # Same token emitted twice back-to-back from overlapping kerning rects (e.g. `Wh` + `Wh`)
                if len(txt_w) <= 2 or x_ov >= 0.50 * min_w:
                    # Preserve full union span so the next glyph's kerning gap stays accurate
                    kept[k_idx] = RawWordBox(
                        x0=min(prev.x0, wd.x0),
                        y0=min(prev.y0, wd.y0),
                        x1=max(prev.x1, wd.x1),
                        y1=max(prev.y1, wd.y1),
                        text=prev.text,
                    )
                    is_dup = True
                    break
        if not is_dup:
            kept.append(wd)
    return kept


def _join_segment_boxes(seg: list[RawWordBox], avg_h: float, fragmented_row: bool) -> str:
    """Join word boxes in a line segment, gluing tightly spaced single-char fragments without spaces."""
    parts: list[str] = []
    prev_wd: RawWordBox | None = None
    for wd in seg:
        piece = wd.text.strip()
        if not piece:
            continue
        if prev_wd is None:
            parts.append(piece)
        else:
            gap = wd.x0 - prev_wd.x1
            prev_t = parts[-1]
            # Glue adjacent 1-char (or kerning-split) glyph boxes only on truly fragmented rows or near-touching kerning,
            # never fusing standalone Romance 1-letter words (`y`, `e`, `o`, `u`, `a`) onto neighboring words!
            _standalone_1ch = {"y", "e", "o", "u", "a", "Y", "E", "O", "U", "A"}
            glue_thr = max(1.8, avg_h * 0.28) if fragmented_row else max(0.6, avg_h * 0.06)
            is_short_frag = (len(prev_t) == 1 and prev_t.isalpha() and prev_t not in _standalone_1ch) or (
                len(piece) == 1 and piece.isalpha() and piece not in _standalone_1ch
            )
            if (fragmented_row or is_short_frag) and gap <= glue_thr:
                # Trim overlapping duplicate suffix/prefix char from bounded-rect kerning pairs
                if len(prev_t) >= 2 and len(piece) >= 1 and prev_t[-1] == piece[0] and gap <= 0.5:
                    parts[-1] = prev_t + piece[1:]
                else:
                    parts[-1] = prev_t + piece
            else:
                parts.append(piece)
        prev_wd = wd
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def _detect_word_column_gutter(
    words: list[RawWordBox],
    med_h: float,
) -> float | None:
    """Detect a persistent vertical whitespace gutter dividing two side-by-side columns."""
    if len(words) < 20:
        return None
    x_min = min(wd.x0 for wd in words)
    x_max = max(wd.x1 for wd in words)
    span = x_max - x_min
    if span < 180.0:
        return None
    n_bins = 120
    occ = [0] * n_bins
    # Ignore very wide spanning words (titles, headers) when locating the column gutter
    for wd in words:
        ww = wd.x1 - wd.x0
        if ww >= span * 0.46:
            continue
        b0 = max(0, min(n_bins - 1, int((wd.x0 - x_min) / span * n_bins)))
        b1 = max(b0 + 1, min(n_bins, int((wd.x1 - x_min) / span * n_bins) + 1))
        for bi in range(b0, b1):
            occ[bi] += 1
    lo_b = int(n_bins * 0.34)
    hi_b = int(n_bins * 0.66)
    left_avg = sum(occ[int(n_bins * 0.10) : int(n_bins * 0.34)]) / max(1, int(n_bins * 0.24))
    right_avg = sum(occ[int(n_bins * 0.66) : int(n_bins * 0.90)]) / max(1, int(n_bins * 0.24))
    if left_avg < 1.5 or right_avg < 1.5:
        return None
    max_gutter_occ = max(1, int(0.10 * min(left_avg, right_avg)))
    # Find widest contiguous low-density valley in [34%, 66%]
    best_len = 0
    best_start = -1
    cur_start = -1
    for bi in range(lo_b, hi_b):
        if occ[bi] <= max_gutter_occ:
            if cur_start < 0:
                cur_start = bi
        else:
            if cur_start >= 0 and (bi - cur_start) > best_len:
                best_len = bi - cur_start
                best_start = cur_start
            cur_start = -1
    if cur_start >= 0 and (hi_b - cur_start) > best_len:
        best_len = hi_b - cur_start
        best_start = cur_start
    valley_w = (best_len / float(n_bins)) * span
    if best_start < 0 or valley_w < max(16.0, med_h * 1.8):
        return None
    # Verify words actually sit on both sides of the gutter
    gutter_x = x_min + ((best_start + 0.5 * best_len) / float(n_bins)) * span
    left_cnt = sum(1 for wd in words if wd.x1 <= gutter_x + 2.0)
    right_cnt = sum(1 for wd in words if wd.x0 >= gutter_x - 2.0)
    if left_cnt < 8 or right_cnt < 8:
        return None
    return gutter_x


def _cluster_column_words_into_lines(
    words: list[RawWordBox],
    med_h: float,
    *,
    is_col_scoped: bool = False,
) -> list[list[RawWordBox]]:
    """Cluster words into visual lines using `~0.35x` median line-height tolerance, sorted left-to-right."""
    if not words:
        return []
    ordered = sorted(words, key=lambda wd: (0.5 * (wd.y0 + wd.y1), wd.x0))
    rows: list[list[RawWordBox]] = []
    # Vertical tolerance tuned to ~0.38x median line height (handles justified baseline jitter without mixing rows)
    v_tol = max(2.8, med_h * 0.38)
    for wd in ordered:
        yc = 0.5 * (wd.y0 + wd.y1)
        if not rows:
            rows.append([wd])
            continue
        prev_row = rows[-1]
        ycs = sorted(0.5 * (x.y0 + x.y1) for x in prev_row)
        prev_yc = ycs[len(ycs) // 2]
        row_y0 = min(x.y0 for x in prev_row)
        row_y1 = max(x.y1 for x in prev_row)
        wd_h = max(2.0, wd.y1 - wd.y0)
        row_h = max(2.0, float(np.median([max(2.0, x.y1 - x.y0) for x in prev_row])))
        local_h = max(med_h, wd_h, row_h)
        y_ov = min(wd.y1, row_y1) - max(wd.y0, row_y0)
        x_collides = any(min(wd.x1, x.x1) - max(wd.x0, x.x0) > 1.5 for x in prev_row)
        inside_row_band = (
            (wd.y0 >= row_y0 - 2.0 and wd.y1 <= row_y1 + 2.0)
            and (len(wd.text.strip()) <= 2 or wd_h < med_h * 0.72)
        ) or (
            (row_y0 >= wd.y0 - 2.0 and row_y1 <= wd.y1 + 2.0)
            and all(len(x.text.strip()) <= 2 for x in prev_row)
        )
        # Allow descender words (`que`, `por`, `muy`) on larger display/quote lines to stay on their true line
        descender_band = (not x_collides) and (y_ov >= 0.55 * min(wd_h, row_h))
        # Allow slightly larger baseline jitter for short ascender-less words (`para`, `sus`, `e`) inside the same line
        short_word_band = (wd_h < med_h * 0.78) and (abs(yc - prev_yc) <= med_h * 0.52)
        if abs(yc - prev_yc) <= max(2.8, local_h * 0.38) or inside_row_band or descender_band or short_word_band:
            prev_row.append(wd)
        else:
            rows.append([wd])

    out_segs: list[list[RawWordBox]] = []
    for row in rows:
        # Sort strictly left-to-right by x0 BEFORE evaluating horizontal splits
        row = _dedup_overlapping_word_boxes(sorted(row, key=lambda wd: (wd.x0, wd.y0)))
        if not row:
            continue
        # Within a pre-partitioned column, justified word-stretch gaps (16..38pt) must NOT split a line!
        # Only split on true extreme gaps (multi-column tables / far margin badges).
        gap_thr = max(48.0, med_h * 5.0) if is_col_scoped else max(18.0, med_h * 2.4)
        segments: list[list[RawWordBox]] = [[row[0]]]
        for wd in row[1:]:
            prev_wd = segments[-1][-1]
            gap = wd.x0 - prev_wd.x1
            is_outer_folio = (
                is_col_scoped
                and gap >= max(16.0, med_h * 1.8)
                and wd.text.strip().isdigit()
                and len(wd.text.strip()) <= 4
                and wd is row[-1]
            )
            style_col_split = (
                gap >= max(14.0, med_h * 1.0)
                and (
                    (bool(prev_wd.color_hex or wd.color_hex) and prev_wd.color_hex != wd.color_hex)
                    or (prev_wd.font_size > 0 and wd.font_size > 0 and abs(wd.font_size - prev_wd.font_size) >= 3.0)
                )
            )
            if gap > gap_thr or is_outer_folio or style_col_split:
                segments.append([wd])
            else:
                segments[-1].append(wd)
        # Merge single-word justified bursts if they span <= column width with even spacing
        if len(segments) >= 3 and all(len(s) == 1 for s in segments):
            gaps = [segments[k + 1][0].x0 - segments[k][-1].x1 for k in range(len(segments) - 1)]
            span_w = segments[-1][-1].x1 - segments[0][0].x0
            if max(gaps) <= max(36.0, med_h * 4.2) and max(gaps) <= min(gaps) * 2.1 + 8.0 and span_w <= 300.0:
                segments = [[wd for s in segments for wd in s]]
        out_segs.extend(segments)
    return out_segs


def group_words_into_lines(words: list[RawWordBox]) -> list[RawLineBox]:
    """Cluster top-left-origin word boxes into column-scoped, left-to-right horizontal lines.

    1. Estimates robust median line height (immune to short ascender-less words like `sus`/`e`).
    2. Detects persistent vertical column gutters and partitions words by column boundary FIRST
       so justified word-stretch inside column 1 never collides with column 2 or sorts out of order.
    3. Clusters tokens per column using `~0.38x` median line-height tolerance and sorts strictly
       left-to-right by `x0` before evaluating horizontal splits or paragraph breaks.
    """
    if not words:
        return []
    alpha_heights = sorted(max(2.0, wd.y1 - wd.y0) for wd in words if any(c.isalpha() for c in wd.text))
    all_heights = alpha_heights if alpha_heights else sorted(max(2.0, wd.y1 - wd.y0) for wd in words)
    # Use 60th percentile so tall lowercase/uppercase words reflect true body line height (not `sus`/`e`)
    med_h = max(5.0, float(all_heights[min(len(all_heights) - 1, int(len(all_heights) * 0.6))]))

    gutter_x = _detect_word_column_gutter(words, med_h)
    raw_segments: list[tuple[int, list[RawWordBox]]] = []
    if gutter_x is not None:
        # First detect horizontal visual rows that clearly span across the gutter (titles/abstracts/headers)
        all_rows_tmp = _cluster_column_words_into_lines(words, med_h, is_col_scoped=False)
        spanning_ids: set[int] = set()
        for seg in all_rows_tmp:
            sx0 = min(w.x0 for w in seg)
            sx1 = max(w.x1 for w in seg)
            if sx0 < gutter_x - 8.0 and sx1 > gutter_x + 8.0:
                for w in seg:
                    spanning_ids.add(id(w))
        # Also include standalone top-band lines when above the first 2-column row
        left_pool = [w for w in words if id(w) not in spanning_ids and 0.5 * (w.x0 + w.x1) < gutter_x]
        right_pool = [w for w in words if id(w) not in spanning_ids and 0.5 * (w.x0 + w.x1) >= gutter_x]
        span_pool = [w for w in words if id(w) in spanning_ids]
        for s in _cluster_column_words_into_lines(span_pool, med_h, is_col_scoped=False):
            raw_segments.append((0, s))
        for s in _cluster_column_words_into_lines(left_pool, med_h, is_col_scoped=True):
            raw_segments.append((1, s))
        for s in _cluster_column_words_into_lines(right_pool, med_h, is_col_scoped=True):
            raw_segments.append((2, s))
    else:
        for s in _cluster_column_words_into_lines(words, med_h, is_col_scoped=False):
            raw_segments.append((0, s))

    # Order lines by top-to-bottom row band, then column index, then x0
    raw_segments.sort(key=lambda item: (round(min(w.y0 for w in item[1]) / max(2.5, med_h * 0.35)), item[0], min(w.x0 for w in item[1])))

    lines: list[RawLineBox] = []
    for row_idx, (seg_col, seg) in enumerate(raw_segments):
        if not seg:
            continue
        seg = sorted(seg, key=lambda wd: (wd.x0, wd.y0))
        avg_h = max(4.0, sum(max(2.0, wd.y1 - wd.y0) for wd in seg) / len(seg))
        single_alpha_frac = sum(1 for wd in seg if len(wd.text.strip()) <= 2 and wd.text.strip().isalpha()) / len(seg)
        fragmented_row = len(seg) >= 5 and single_alpha_frac >= 0.55
        if True:
            seg_idx = seg_col
            txt = _join_segment_boxes(seg, avg_h, fragmented_row)
            if not txt:
                continue
            x0 = min(wd.x0 for wd in seg)
            y0 = min(wd.y0 for wd in seg)
            x1 = max(wd.x1 for wd in seg)
            y1 = max(wd.y1 for wd in seg)
            alpha_w = [(wd, max(1, sum(1 for c in wd.text if c.isalpha()))) for wd in seg if any(c.isalpha() for c in wd.text)]
            if alpha_w:
                tot_a = sum(cnt for _w, cnt in alpha_w)
                ln_bold = (sum(cnt for w, cnt in alpha_w if w.is_bold) / tot_a) >= 0.55
                ln_italic = (sum(cnt for w, cnt in alpha_w if w.is_italic) / tot_a) >= 0.55
            else:
                ln_bold = False
                ln_italic = False
            fs_vals = [w.font_size for w in seg if w.font_size > 0]
            if fs_vals:
                ln_fs = float(np.median(fs_vals))
            else:
                ln_fs = max(4.0, (y1 - y0) * 0.80)
            # Coalesce inline style runs across words only when mixed bold/italic styles exist on the line
            line_runs: list[tuple[str, bool, bool]] | None = None
            raw_seg_runs: list[list[Any]] = []
            has_style_data = any(w.runs for w in seg)
            if has_style_data:
                for w_i, wd in enumerate(seg):
                    w_runs = wd.runs if wd.runs else [(wd.text, wd.is_bold, wd.is_italic)]
                    for r_i, (r_t, r_b, r_it) in enumerate(w_runs):
                        piece = ((" " if (w_i > 0 and r_i == 0) else "") + r_t)
                        if not piece:
                            continue
                        if raw_seg_runs and raw_seg_runs[-1][1] == r_b and raw_seg_runs[-1][2] == r_it:
                            raw_seg_runs[-1][0] += piece
                        else:
                            # Attach separating space to adjacent matching style cleanly (never orphan spaces in <em>)
                            if w_i > 0 and r_i == 0 and piece.startswith(" ") and raw_seg_runs:
                                raw_seg_runs[-1][0] += " "
                                piece = piece[1:]
                            if piece:
                                raw_seg_runs.append([piece, r_b, r_it])
                styles_seen = {(bool(r[1]), bool(r[2])) for r in raw_seg_runs if r[0].strip()}
                if len(styles_seen) > 1:
                    line_runs = [(str(r[0]), bool(r[1]), bool(r[2])) for r in raw_seg_runs]
            ln_col = ""
            col_votes = [w.color_hex for w in seg if w.color_hex and any(c.isalnum() for c in w.text)]
            alpha_cnt_all = sum(1 for w in seg if any(c.isalnum() for c in w.text))
            if col_votes and alpha_cnt_all > 0 and len(col_votes) >= alpha_cnt_all * 0.55:
                from collections import Counter as _LCtr
                ln_col = _LCtr(col_votes).most_common(1)[0][0]
            lines.append(
                RawLineBox(
                    x0=round(x0, 1),
                    y0=round(y0, 1),
                    x1=round(x1, 1),
                    y1=round(y1, 1),
                    text=txt,
                    block_id=row_idx,
                    par_id=seg_idx,
                    font_size=round(ln_fs, 1),
                    is_bold=ln_bold,
                    is_italic=ln_italic,
                    style_runs=line_runs,
                    color_hex=ln_col,
                )
            )
    return lines


def extract_pdfminer_lines(pdf_path: Path | str, page_index: int) -> list[RawLineBox]:
    """Fallback single-page line extractor using `pdfminer.six` LAParams (MIT)."""
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LAParams, LTTextContainer, LTTextLine

    crop_win: tuple[float, float] | None = None
    try:
        d_chk = open_pdf(pdf_path)
        try:
            pg_chk = d_chk[page_index]
            try:
                if (int(pg_chk.get_rotation() or 0) % 360) == 0:
                    crop_win = _get_page_crop_x_window(pg_chk)
            finally:
                pg_chk.close()
        finally:
            d_chk.close()
    except Exception:
        crop_win = None

    out: list[RawLineBox] = []
    for layout in extract_pages(str(pdf_path), page_numbers=[page_index], laparams=LAParams()):
        page_h = float(layout.height)
        blk_id = 0
        for elem in layout:
            if not isinstance(elem, LTTextContainer):
                continue
            blk_id += 1
            par_id = 0
            for ln in elem:
                if not isinstance(ln, LTTextLine):
                    continue
                txt = re.sub(r"\s+", " ", (ln.get_text() or "").replace("\ufffe", "-")).strip()
                if not txt:
                    continue
                x0, y0_b, x1, y1_b = [float(v) for v in ln.bbox]
                if crop_win is not None:
                    cb_l, cb_r = crop_win
                    xc = 0.5 * (x0 + x1)
                    if xc < cb_l - 1.0 or xc > cb_r + 1.0:
                        continue
                    max_w = max(1.0, cb_r - cb_l)
                    x0 = max(0.0, min(max_w, x0 - cb_l))
                    x1 = max(x0, min(max_w, x1 - cb_l))
                par_id += 1
                y0 = max(0.0, page_h - y1_b)
                y1 = max(y0, page_h - y0_b)
                out.append(
                    RawLineBox(
                        x0=round(x0, 1),
                        y0=round(y0, 1),
                        x1=round(x1, 1),
                        y1=round(y1, 1),
                        text=txt,
                        block_id=blk_id,
                        par_id=par_id,
                        font_size=round(max(4.0, (y1 - y0) * 0.80), 1),
                    )
                )
        break
    return out


def extract_page_lines_from_doc(doc: pdfium.PdfDocument, page_index: int) -> tuple[float, float, list[RawLineBox]]:
    w, h, _rot, _txt, words = extract_page_words_and_text(doc, page_index, include_styles=True)
    return w, h, group_words_into_lines(words)


def extract_pdf_bookmarks(doc: pdfium.PdfDocument) -> list[tuple[int, str, int]]:
    """Extract embedded PDF outline bookmarks as `(level_1based, title, pdf_page_1based)`."""
    out: list[tuple[int, str, int]] = []
    n_pages = len(doc)
    try:
        for item in doc.get_toc():
            title = re.sub(r"\s+", " ", (item.get_title() or "")).strip()
            if not title:
                continue
            dest = item.get_dest()
            if dest is None:
                continue
            pidx = dest.get_index()
            if pidx is None or pidx < 0 or pidx >= n_pages:
                continue
            lvl = max(1, int(getattr(item, "level", 0) or 0) + 1)
            out.append((lvl, title, int(pidx) + 1))
    except Exception:
        return []
    return out


def extract_page_links(doc: pdfium.PdfDocument, page_index: int) -> list[dict[str, Any]]:
    """Extract PDF internal GoTo/Dest and external URI link annotations for a single page."""
    import ctypes
    import pypdfium2.raw as pdf_raw

    out: list[dict[str, Any]] = []
    page = doc[page_index]
    try:
        _w, h = page.get_size()
        crop_win = _get_page_crop_x_window(page) if (int(page.get_rotation() or 0) % 360) == 0 else None
        tp = page.get_textpage()
        try:
            pos = ctypes.c_int(0)
            annot = pdf_raw.FPDF_LINK()
            while pdf_raw.FPDFLink_Enumerate(page.raw, ctypes.byref(pos), ctypes.byref(annot)):
                rect = pdf_raw.FS_RECTF()
                if not pdf_raw.FPDFLink_GetAnnotRect(annot, ctypes.byref(rect)):
                    continue
                rl, rr = float(rect.left), float(rect.right)
                if crop_win is not None:
                    cb_l, cb_r = crop_win
                    xc = 0.5 * (rl + rr)
                    if xc < cb_l - 1.0 or xc > cb_r + 1.0:
                        continue
                    max_w = max(1.0, cb_r - cb_l)
                    rl = max(0.0, min(max_w, rl - cb_l))
                    rr = max(rl, min(max_w, rr - cb_l))
                dest = pdf_raw.FPDFLink_GetDest(doc.raw, annot)
                dest_idx = int(pdf_raw.FPDFDest_GetDestPageIndex(doc.raw, dest)) if dest else -1
                uri_str = ""
                act = pdf_raw.FPDFLink_GetAction(annot)
                if act:
                    atype = int(pdf_raw.FPDFAction_GetType(act))
                    if atype == pdf_raw.PDFACTION_URI:
                        ulen = int(pdf_raw.FPDFAction_GetURIPath(doc.raw, act, None, 0) or 0)
                        if ulen > 0:
                            ub = ctypes.create_string_buffer(ulen)
                            pdf_raw.FPDFAction_GetURIPath(doc.raw, act, ub, ulen)
                            uri_str = ub.value.decode("utf-8", "ignore").strip()
                    elif atype == pdf_raw.PDFACTION_GOTO and dest_idx < 0:
                        d2 = pdf_raw.FPDFAction_GetDest(doc.raw, act)
                        if d2:
                            dest_idx = int(pdf_raw.FPDFDest_GetDestPageIndex(doc.raw, d2))
                covered = (tp.get_text_bounded(rect.left, rect.bottom, rect.right, rect.top) or "").strip()
                covered = re.sub(r"\s+", " ", covered)
                dest_p1 = (dest_idx + 1) if dest_idx >= 0 else None
                if dest_p1 is not None or uri_str:
                    out.append({
                        "rect_tl": [
                            round(rl, 1),
                            round(max(0.0, float(h) - float(rect.top)), 1),
                            round(rr, 1),
                            round(max(0.0, float(h) - float(rect.bottom)), 1),
                        ],
                        "dest_page": dest_p1,
                        "uri": uri_str,
                        "text": covered,
                    })
        finally:
            tp.close()
    except Exception:
        return []
    finally:
        page.close()
    return out


def open_pdf(pdf_path: Path | str) -> pdfium.PdfDocument:
    return pdfium.PdfDocument(str(pdf_path))


def page_has_full_image(doc: pdfium.PdfDocument, page_index: int) -> bool:
    """Check if a page carries a visible raster image covering >= 85% of the CropBox area."""
    page = doc[page_index]
    try:
        cb = page.get_cropbox() or page.get_mediabox()
        if cb and (float(cb[2]) - float(cb[0])) > 10.0 and (float(cb[3]) - float(cb[1])) > 10.0:
            vx0, vy0, vx1, vy1 = [float(v) for v in cb]
        else:
            pw, ph = page.get_size()
            vx0, vy0, vx1, vy1 = 0.0, 0.0, float(pw), float(ph)
        parea = max(1.0, (vx1 - vx0) * (vy1 - vy0))
        for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]):
            left, bottom, right, top = obj.get_bounds()
            # Clamp to visible CropBox so off-page/spread-clipped objects never fake a full-page scan
            ix0 = max(vx0, float(left))
            iy0 = max(vy0, float(bottom))
            ix1 = min(vx1, float(right))
            iy1 = min(vy1, float(top))
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            area = (ix1 - ix0) * (iy1 - iy0)
            if area / parea >= 0.85:
                return True
        return False
    except Exception:
        return False


def get_page_image_bounds_ok(res: Any) -> bool:
    return bool(res)


def _apply_pdf_smask(pil_rgb: Any, attrs: dict[str, Any]) -> Any:
    """Composite an Image XObject's `/SMask` soft-alpha stream onto a white background."""
    from io import BytesIO
    from PIL import Image

    smask_ref = attrs.get("SMask")
    if smask_ref is None:
        return pil_rgb
    smask_obj = resolve1(smask_ref)
    if smask_obj is None or not hasattr(smask_obj, "get_data"):
        return pil_rgb
    try:
        sm_raw = smask_obj.get_data()
        sm_attrs = getattr(smask_obj, "attrs", {}) or {}
        sw = int(resolve1(sm_attrs.get("Width", 0)) or 0)
        sh = int(resolve1(sm_attrs.get("Height", 0)) or 0)
        if not sm_raw or sw <= 0 or sh <= 0:
            return pil_rgb
        alpha = None
        if sm_raw[:3] == b"\xff\xd8\xff" or sm_raw[:8] == b"\x89PNG\r\n\x1a\n" or sm_raw[:4] == b"jP  ":
            alpha = Image.open(BytesIO(sm_raw)).convert("L")
        elif len(sm_raw) == sw * sh:
            alpha = Image.frombytes("L", (sw, sh), sm_raw)
        if alpha is None:
            return pil_rgb
        if alpha.size != pil_rgb.size:
            alpha = alpha.resize(pil_rgb.size, Image.Resampling.BILINEAR)
        white_bg = Image.new("RGB", pil_rgb.size, (255, 255, 255))
        return Image.composite(pil_rgb, white_bg, alpha)
    except Exception:
        return pil_rgb


def _decode_pdf_image_stream(stream: Any, w: int, h: int, fallback_cs: Any = None) -> Any | None:
    """Decode Flate/DCT/JPX/PNG/CMYK/Indexed Image XObject streams into a PIL RGB image."""
    from io import BytesIO
    from PIL import Image, ImageChops

    try:
        raw = stream.get_data()
    except Exception:
        return None
    if not raw:
        return None

    attrs = getattr(stream, "attrs", {}) or {}
    cs_raw = resolve1(attrs.get("ColorSpace")) or fallback_cs
    cs_str = str(cs_raw or "").lower()
    decode_arr = resolve1(attrs.get("Decode"))

    pil_img = None
    # 1. Direct encoded JPEG / JPEG2000 / PNG byte stream
    if raw[:3] == b"\xff\xd8\xff" or raw[:8] == b"\x89PNG\r\n\x1a\n" or raw[:4] in (b"jP  ", b"\x00\x00\x00\x0c"):
        try:
            opened = Image.open(BytesIO(raw))
            if opened.mode == "CMYK":
                # Adobe CMYK JPEGs often specify `/Decode [1 0 1 0 1 0 1 0]`
                if isinstance(decode_arr, list) and len(decode_arr) >= 8 and decode_arr[0] == 1 and decode_arr[1] == 0:
                    opened = ImageChops.invert(opened)
                pil_img = opened.convert("RGB")
            elif opened.mode in ("RGBA", "LA"):
                white_bg = Image.new("RGB", opened.size, (255, 255, 255))
                rgba = opened.convert("RGBA")
                white_bg.paste(rgba, mask=rgba.split()[-1])
                pil_img = white_bg
            else:
                pil_img = opened.convert("RGB")
        except Exception:
            pil_img = None

    # 2. Indexed palette color space (`[/Indexed /DeviceRGB maxval lookup_bytes]`)
    if pil_img is None and isinstance(cs_raw, list) and len(cs_raw) >= 4 and "indexed" in str(cs_raw[0]).lower():
        try:
            lookup = resolve1(cs_raw[3])
            pal_bytes = lookup.get_data() if hasattr(lookup, "get_data") else bytes(lookup)
            if len(raw) == w * h and pal_bytes:
                pal_img = Image.frombytes("P", (w, h), raw)
                pal_list = list(pal_bytes[:768])
                if len(pal_list) < 768:
                    pal_list.extend([0] * (768 - len(pal_list)))
                pal_img.putpalette(pal_list)
                pil_img = pal_img.convert("RGB")
        except Exception:
            pil_img = None

    # 3. Uncompressed / Flate-decoded raw pixel buffers (RGB, Gray, CMYK)
    if pil_img is None:
        try:
            if len(raw) == w * h * 3:
                pil_img = Image.frombytes("RGB", (w, h), raw)
            elif len(raw) == w * h:
                pil_img = Image.frombytes("L", (w, h), raw).convert("RGB")
            elif len(raw) == w * h * 4 and ("cmyk" in cs_str or "iccbased" in cs_str or not cs_str):
                cmyk_img = Image.frombytes("CMYK", (w, h), raw)
                if isinstance(decode_arr, list) and len(decode_arr) >= 8 and decode_arr[0] == 1 and decode_arr[1] == 0:
                    cmyk_img = ImageChops.invert(cmyk_img)
                pil_img = cmyk_img.convert("RGB")
        except Exception:
            pil_img = None

    if pil_img is None:
        return None
    return _apply_pdf_smask(pil_img, attrs)


def extract_native_page_images(
    pdf_path: Path | str,
    page_index: int,
    out_dir: Path,
    *,
    min_px: int = 80,
) -> list[dict[str, Any]]:
    """Losslessly extract discrete embedded Image XObjects from a `native_separated` PDF page.

    Uses `pdfminer.six` (MIT) to inspect `Do` placements via the page interpreter state
    so born-digital illustrated PDFs avoid ML layout segmentation altogether.
    Supports Flate/DCT/JPX/PNG streams, DeviceRGB/DeviceGray/DeviceCMYK/Indexed colorspaces,
    Adobe CMYK `/Decode` inversion, and `/SMask` soft-mask alpha compositing onto white.
    Returns list of `{filename, bbox_pt, width, height}`.
    """
    from hashlib import sha256 as _sha256
    from pdfminer.converter import PDFPageAggregator
    from pdfminer.layout import LTFigure, LTImage

    out_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[dict[str, Any]] = []

    def _walk_images(obj: Any, page_h: float, crop_win: tuple[float, float] | None = None) -> None:
        if isinstance(obj, LTImage):
            x0, y0_b, x1, y1_b = [float(v) for v in obj.bbox]
            if crop_win is not None:
                cb_l, cb_r = crop_win
                # Skip images entirely outside the active half-page CropBox
                if x1 <= cb_l + 2.0 or x0 >= cb_r - 2.0:
                    return
                max_w = max(1.0, cb_r - cb_l)
                # Keep images that lie substantially inside this half (or span full spread)
                x0_c = max(0.0, min(max_w, x0 - cb_l))
                x1_c = max(x0_c, min(max_w, x1 - cb_l))
                if (x1_c - x0_c) < 0.15 * max(1.0, x1 - x0):
                    return
                x0, x1 = x0_c, x1_c
            stream = obj.stream
            try:
                w, h = int(obj.srcsize[0]), int(obj.srcsize[1])
            except Exception:
                w, h = 0, 0
            if w < min_px or h < min_px:
                return
            # Skip images clipped outside the visible vertical bounds, thin decorative sidebars, or full-page wallpapers
            if y1_b <= 2.0 or y0_b >= page_h - 2.0:
                return
            w_pt = max(0.0, x1 - x0)
            h_pt = max(0.0, min(page_h, y1_b) - max(0.0, y0_b))
            min_pt = min(w_pt, h_pt)
            max_pt = max(1.0, max(w_pt, h_pt))
            if min_pt < 44.0 and (min_pt / max_pt) < 0.22:
                return
            page_w_est = (crop_win[1] - crop_win[0]) if crop_win is not None else max(612.0, x1)
            if (w_pt * h_pt) / max(1.0, page_w_est * page_h) >= 0.88:
                return
            pil_img = _decode_pdf_image_stream(stream, w, h, fallback_cs=getattr(obj, "colorspace", None))
            if pil_img is None:
                return
            c_hash = _sha256(f"{pil_img.width}x{pil_img.height}:".encode("ascii") + pil_img.convert("RGB").tobytes()).hexdigest()[:20]
            idx = len(extracted) + 1
            fname = f"native_{page_index + 1:03d}_{idx}.jpg"
            pil_img.save(str(out_dir / fname), format="JPEG", quality=88, optimize=True, progressive=True)
            extracted.append({
                "filename": fname,
                "bbox_pt": [round(x0, 1), round(max(0.0, page_h - y1_b), 1), round(x1, 1), round(max(0.0, page_h - y0_b), 1)],
                "width": int(pil_img.width),
                "height": int(pil_img.height),
                "content_hash": c_hash,
            })
        elif isinstance(obj, LTFigure):
            for child in obj:
                _walk_images(child, page_h, crop_win)

    crop_win_p: tuple[float, float] | None = None
    try:
        d_chk = open_pdf(pdf_path)
        try:
            pg_chk = d_chk[page_index]
            try:
                if (int(pg_chk.get_rotation() or 0) % 360) == 0:
                    crop_win_p = _get_page_crop_x_window(pg_chk)
            finally:
                pg_chk.close()
        finally:
            d_chk.close()
    except Exception:
        crop_win_p = None

    with Path(pdf_path).open("rb") as fh:
        from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager

        pdoc = PDFDocument(PDFParser(fh))
        rsrcmgr = PDFResourceManager()
        device = PDFPageAggregator(rsrcmgr)
        interpreter = PDFPageInterpreter(rsrcmgr, device)
        for idx, page in enumerate(PDFPage.create_pages(pdoc)):
            if idx != page_index:
                continue
            interpreter.process_page(page)
            layout = device.get_result()
            page_h = float(layout.height)
            for item in layout:
                _walk_images(item, page_h, crop_win_p)
            break
    return extracted
