"""Deterministic editorial-design complexity classifier (zero-LLM, zero-OCR, MIT/Apache-2.0).

Scores PDFs on how far their visual design exceeds standard reflowable EPUB3:
- `reflowable` (`score < 35`): prose novels, essays, history books, standard academic texts, MRC scans
- `hybrid_rich` (`35 <= score < 60`): illustrated books/manuals well served by hybrid reflowable EPUB3
- `designed_editorial` (`score >= 60`): heavily designed magazines, workbooks, brochures, and manuals
  with multi-accent typography, display badges, side-by-side offset boxes, and complex graphic schemas
  that are best exported as **standalone HTML** or **EPUB3 Fixed-Layout (`pre-paginated`)**.
"""

from __future__ import annotations

import colorsys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .diagnostics import record_pipeline_error
from .pdf_backend import open_pdf, extract_page_lines_from_doc, render_page_rgb_from_doc


@dataclass
class LayoutComplexityReport:
    score: float = 0.0
    classification: str = "reflowable"  # "reflowable" | "hybrid_rich" | "designed_editorial"
    recommended_output: str = "epub_reflow"  # "epub_reflow" | "epub_hybrid" | "epub_hybrid_design"
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def _hue_bucket(hex_color: str) -> int | None:
    s = (hex_color or "").strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        r, g, b = int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0
    except ValueError:
        return None
    h, sat, val = colorsys.rgb_to_hsv(r, g, b)
    if sat < 0.25 or val < 0.22:
        return None
    return int(round(h * 12.0)) % 12  # 30-degree hue bins


def assess_layout_complexity(
    pdf_path: Path | str,
    *,
    forensics: Any | None = None,
    max_sample_pages: int = 16,
) -> LayoutComplexityReport:
    """Measure layout/design complexity in ~0.5–1.5s without OCR or ML inference."""
    p = Path(pdf_path)
    if not p.is_file():
        return LayoutComplexityReport()
    try:
        doc = open_pdf(p)
    except Exception as exc:
        record_pipeline_error("complexity", "open_pdf_failed", exc, level="warn")
        return LayoutComplexityReport()

    try:
        n = len(doc)
        if n == 0:
            return LayoutComplexityReport()
        step = max(1, n // max_sample_pages)
        idxs = list(range(0, n, step))[:max_sample_pages]

        born_sampled = 0
        hue_counts: Counter[int] = Counter()
        display_jump_pages = 0
        nonlinear_zone_pages = 0
        graphic_chrome_pages = 0
        discrete_img_pages = 0
        all_body_fs: list[float] = []
        per_page_lines: list[tuple[float, float, list[Any]]] = []

        for idx in idxs:
            page_f = None
            if forensics is not None and idx < len(getattr(forensics, "pages", [])):
                page_f = forensics.pages[idx]
                if getattr(page_f, "layer_mode", "") == "native_separated":
                    discrete_img_pages += 1

            pw, ph, lines = extract_page_lines_from_doc(doc, idx)
            body_lines = [
                ln for ln in lines
                if ph > 0 and 0.08 * ph <= 0.5 * (ln.y0 + ln.y1) <= 0.92 * ph and (ln.text or "").strip()
            ]
            # Treat page as born-digital typography sample only if visible non-OCR text exists
            is_ocr_ov = bool(page_f is not None and not getattr(page_f, "born_digital_text", True))
            if (not is_ocr_ov) and len(body_lines) >= 4:
                born_sampled += 1
                per_page_lines.append((pw, ph, body_lines))
                for ln in body_lines:
                    if ln.font_size and ln.font_size > 0 and len(ln.text.strip()) >= 20:
                        all_body_fs.append(float(ln.font_size))
                    hb = _hue_bucket(getattr(ln, "color_hex", ""))
                    if hb is not None:
                        hue_counts[hb] += 1

            # Sample tiny RGB thumbnail for colored callout boxes / accent bars (works even on graphics)
            try:
                rgb = render_page_rgb_from_doc(doc, idx, dpi=28)
                arr = rgb.astype(np.int16)
                mx = arr.max(axis=2)
                mn = arr.min(axis=2)
                sat_mask = (mx - mn) >= 68
                sat_frac = float(sat_mask.mean())
                # Editorial accent chrome sits in ~1.2%..45% of page area (excludes pure B&W prose and full photos)
                if 0.012 <= sat_frac <= 0.45 and (not is_ocr_ov):
                    graphic_chrome_pages += 1
            except Exception:
                pass

        med_fs = float(np.median(all_body_fs)) if all_body_fs else 11.0
        for pw, ph, blines in per_page_lines:
            # Mid-page display font jumps (e.g. `ACTIVIDAD 40pt`, `CONSEJO DE ORO 30pt`, `EN RESUMEN 20pt`)
            has_display = any(
                float(getattr(ln, "font_size", 0.0) or 0.0) >= med_fs * 1.65
                and ph * 0.12 <= 0.5 * (ln.y0 + ln.y1) <= ph * 0.88
                and len((ln.text or "").strip()) >= 3
                for ln in blines
            )
            if has_display:
                display_jump_pages += 1

            # Disjoint side-by-side styled zones (quote + side attribution, icon + callout header + body card)
            found_nl = False
            for a_i in range(len(blines)):
                la = blines[a_i]
                ca = getattr(la, "color_hex", "") or ""
                fsa = float(getattr(la, "font_size", 0.0) or 0.0)
                for b_i in range(a_i + 1, min(len(blines), a_i + 12)):
                    lb = blines[b_i]
                    if lb.y0 > la.y1 + 6.0:
                        break
                    ov_y = min(la.y1, lb.y1) - max(la.y0, lb.y0)
                    if ov_y <= 2.0:
                        continue
                    disjoint_x = (lb.x0 >= la.x1 + 10.0) or (la.x0 >= lb.x1 + 10.0)
                    if not disjoint_x:
                        continue
                    cb = getattr(lb, "color_hex", "") or ""
                    fsb = float(getattr(lb, "font_size", 0.0) or 0.0)
                    if ((ca or cb) and ca != cb) or abs(fsa - fsb) >= 3.0:
                        found_nl = True
                        break
                if found_nl:
                    break
            if found_nl:
                nonlinear_zone_pages += 1

        # Incorporate whole-book forensics ratios when provided
        n_sampled = max(1, len(idxs))
        n_born = max(1, born_sampled)
        if forensics is not None:
            lc = dict(getattr(forensics, "layer_summary", {}).get("page_layer_counts", {}))
            tot_p = max(1, int(getattr(forensics, "n_pages", n) or n))
            nat_sep_frac = float(lc.get("native_separated", 0)) / tot_p
            mixed_frac = float(getattr(forensics, "stats", {}).get("mixed_spread_pages", 0)) / tot_p
        else:
            nat_sep_frac = float(discrete_img_pages) / n_sampled
            mixed_frac = 0.0

        # Distinct saturated text hue families (appearing on >= 3 sampled lines)
        significant_hues = [hb for hb, cnt in hue_counts.items() if cnt >= 3]
        hue_count = len(significant_hues)
        disp_frac = float(display_jump_pages) / n_born if born_sampled > 0 else 0.0
        nl_frac = float(nonlinear_zone_pages) / n_born if born_sampled > 0 else 0.0
        chrome_frac = float(graphic_chrome_pages) / n_sampled if born_sampled > 0 else 0.0

        # Weighted 0..100 score
        pts_hue = min(25.0, hue_count * 12.5) if hue_count >= 2 else (8.0 if hue_count == 1 else 0.0)
        pts_disp = min(20.0, disp_frac * 48.0)
        pts_nl = min(20.0, nl_frac * 55.0)
        pts_img = min(20.0, (nat_sep_frac * 55.0) + (mixed_frac * 40.0))
        pts_chrome = min(15.0, chrome_frac * 28.0)

        score = round(min(100.0, pts_hue + pts_disp + pts_nl + pts_img + pts_chrome), 1)

        # Vintage scans / MRC photo books stay routed to their existing pipelines unless born-digital editorial
        is_scanned = bool(forensics is not None and getattr(forensics, "is_mrc_pdf", False))
        if is_scanned and born_sampled == 0:
            score = min(score, 20.0)

        reasons: list[str] = []
        if hue_count >= 2:
            reasons.append(f"{hue_count} distinct saturated text accent hue families detected")
        elif hue_count == 1:
            reasons.append("1 saturated text accent color detected")
        if disp_frac >= 0.15:
            reasons.append(f"Mid-page display typography jumps on {display_jump_pages}/{born_sampled} sampled pages")
        if nl_frac >= 0.12:
            reasons.append(f"Side-by-side styled multi-zone layout on {nonlinear_zone_pages}/{born_sampled} sampled pages")
        if nat_sep_frac >= 0.15:
            reasons.append(f"High discrete graphic density ({nat_sep_frac*100:.0f}% native-separated pages)")
        elif mixed_frac >= 0.08:
            reasons.append(f"Mixed illustrated spreads ({mixed_frac*100:.0f}% of pages)")
        if chrome_frac >= 0.25:
            reasons.append(f"Colored boxes/vector accents present on {graphic_chrome_pages}/{len(idxs)} sampled pages")

        if score >= 60.0:
            cls = "designed_editorial"
            rec = "epub_hybrid_design"
        elif score >= 35.0:
            cls = "hybrid_rich"
            rec = "epub_hybrid"
        else:
            cls = "reflowable"
            rec = "epub_reflow"

        if not reasons:
            reasons.append("Mostly linear monochrome typography suited for reflowable EPUB3")

        return LayoutComplexityReport(
            score=score,
            classification=cls,
            recommended_output=rec,
            reasons=reasons,
            metrics={
                "sampled_pages": len(idxs),
                "born_digital_sampled": born_sampled,
                "median_body_font_size": round(med_fs, 1),
                "distinct_accent_hues": hue_count,
                "display_jump_ratio": round(disp_frac, 3),
                "nonlinear_zone_ratio": round(nl_frac, 3),
                "native_separated_ratio": round(nat_sep_frac, 3),
                "mixed_spread_ratio": round(mixed_frac, 3),
                "color_chrome_ratio": round(chrome_frac, 3),
                "score_breakdown": {
                    "accent_hues": round(pts_hue, 1),
                    "display_jumps": round(pts_disp, 1),
                    "nonlinear_zones": round(pts_nl, 1),
                    "discrete_graphics": round(pts_img, 1),
                    "color_chrome": round(pts_chrome, 1),
                },
            },
        )
    finally:
        doc.close()
