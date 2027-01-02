"""Deterministic PDF-to-EPUB3 design profile, CSS generator, semantic blocks, and table extraction.

Extracts a book's visual identity without LLMs, JavaScript, or book-specific rules:
- Font family class (`sans` vs `serif` vs `mono`) from PDF font descriptors
- Paragraph style (`spaced` vs `indented`) from vertical gap vs first-line indent
- Dominant accent color darkened to WCAG AA (>= 4.5:1) contrast on light paper
- Full-page bold centered `.part-divider` detection for sparse section-opener pages
- Callout box (`<aside class="callout">`) and pull-quote (`<blockquote class="pullquote">`)
  classification (multilingual: es/en/pt/fr)
- Hybrid table extraction: clean grid HTML `<table>` when columns/rows are unambiguous,
  or high-DPI cropped `<figure class="table-figure">` + accessible `<details>` text fallback
  for complex merged/rowspan tables.
"""

from __future__ import annotations

import ctypes
import html as html_mod
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pypdfium2.raw as pdf_raw
from PIL import Image

from .diagnostics import record_pipeline_error
from .pdf_backend import open_pdf, render_page_rgb_from_doc

_SANS_KEYWORDS = (
    "arial", "helvetica", "calibri", "roboto", "lato", "opensans", "open sans",
    "sourcesans", "source sans", "amiko", "oswald", "montserrat", "futura",
    "avenir", "gill", "frutiger", "gotham", "proxima", "inter", "noto sans",
    "notosans", "verdana", "tahoma", "trebuchet", "segoe", "liberation sans",
    "dejavu sans", "sans", "gothic", "grotesk", "grotesque", "univers", "myriad",
    "ptsans", "raleway", "nunito", "ubuntu", "poppins", "work sans", "barlow",
)
_SERIF_KEYWORDS = (
    "times", "georgia", "garamond", "minion", "palatino", "baskerville",
    "caslon", "merriweather", "cambria", "sabon", "book antiqua", "centaur",
    "bembo", "bodoni", "didot", "serif", "charter", "lora", "crimson",
    "libre baskerville", "playfair", "gentium", "eb garamond", "century",
)
_MONO_KEYWORDS = ("courier", "consolas", "mono", "menlo", "fira code", "inconsolata")

_CALLOUT_LABEL_RE = re.compile(
    r"^(?:(?:consejo\s+de\s+oro|en\s+resumen|resumen|actividad\s*\d*|autoevaluaci[oó]n|"
    r"recomendamos|cine\s+recomendaci[oó]n|para\s+saber\s+m[aá]s|sab[ií]as\s+que|"
    r"ejercicio\s*\d*|ejemplo\s*\d+|nota\s*importante|dato\s+clave|key\s+takeaway|"
    r"example\s*\d+|activity\s*\d*|resumo|en\s+bref|exercice\s*\d*)\b|"
    r"(?:ejemplo|importante|nota|clave|tip|note|summary|warning|example|dica|astuce)\s*[:.—–-])",
    re.I,
)


@dataclass
class BookDesignProfile:
    font_class: str = "serif"  # "serif" | "sans" | "mono"
    paragraph_style: str = "indented"  # "indented" | "spaced"
    accent_hex: str = "#1f3a5f"
    accent_tint_hex: str = "#f0f4f8"
    accent_soft_hex: str = "#dce5f0"
    is_designed: bool = False
    dominant_font_name: str = ""
    sampled_pages: int = 0


def _rel_luminance(rgb: tuple[int, int, int]) -> float:
    def _lin(c: int) -> float:
        x = c / 255.0
        return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def _contrast_ratio(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    l1, l2 = _rel_luminance(c1), _rel_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _ensure_wcag_aa(rgb: tuple[int, int, int], bg: tuple[int, int, int] = (253, 252, 248)) -> tuple[int, int, int]:
    r, g, b = rgb
    for _ in range(18):
        if _contrast_ratio((r, g, b), bg) >= 4.5:
            break
        r = max(0, int(r * 0.88))
        g = max(0, int(g * 0.88))
        b = max(0, int(b * 0.88))
    return (r, g, b)


def wcag_safe_color_hex(color_hex: str, bg: tuple[int, int, int] = (253, 252, 248)) -> str:
    """Darken a saturated `#rrggbb` PDF accent color so it passes WCAG AA (>= 4.5:1) on light paper."""
    s = (color_hex or "").strip().lstrip("#")
    if len(s) != 6:
        return ""
    try:
        rgb = (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return ""
    if (max(rgb) - min(rgb)) < 40:
        return ""
    aa = _ensure_wcag_aa(rgb, bg=bg)
    return f"#{aa[0]:02x}{aa[1]:02x}{aa[2]:02x}"


def _blend_hex(rgb: tuple[int, int, int], alpha: float, bg: tuple[int, int, int] = (253, 252, 248)) -> str:
    r = int(round(rgb[0] * alpha + bg[0] * (1.0 - alpha)))
    g = int(round(rgb[1] * alpha + bg[1] * (1.0 - alpha)))
    b = int(round(rgb[2] * alpha + bg[2] * (1.0 - alpha)))
    return f"#{r:02x}{g:02x}{b:02x}"


def _classify_font_name(name: str) -> str:
    lo = (name or "").lower()
    if any(k in lo for k in _MONO_KEYWORDS):
        return "mono"
    if any(k in lo for k in _SANS_KEYWORDS):
        return "sans"
    if any(k in lo for k in _SERIF_KEYWORDS):
        return "serif"
    return ""


def detect_book_design_profile(
    pdf_path: Path | str,
    *,
    max_sample_pages: int = 14,
) -> BookDesignProfile:
    """Sample PDF font names, paragraph spacing, and saturated accent color deterministically."""
    p = Path(pdf_path)
    if not p.is_file():
        return BookDesignProfile()
    try:
        doc = open_pdf(p)
    except Exception as exc:
        record_pipeline_error("design_style", "open_pdf_failed", exc, level="warn")
        return BookDesignProfile()

    try:
        n = len(doc)
        if n == 0:
            return BookDesignProfile()
        step = max(1, n // max_sample_pages)
        idxs = list(range(0, n, step))[:max_sample_pages]

        font_votes: Counter[str] = Counter()
        font_name_counts: Counter[str] = Counter()
        accent_bins: Counter[tuple[int, int, int]] = Counter()
        text_pages_seen = 0
        spaced_votes = 0
        indented_votes = 0

        font_buf = ctypes.create_string_buffer(256)
        flags_c = ctypes.c_int(0)
        r_c = ctypes.c_uint(0)
        g_c = ctypes.c_uint(0)
        b_c = ctypes.c_uint(0)
        a_c = ctypes.c_uint(0)

        for idx in idxs:
            page = doc[idx]
            try:
                pw, ph = float(page.get_width()), float(page.get_height())
                tp = page.get_textpage()
                try:
                    n_ch = int(tp.count_chars() or 0)
                    if n_ch >= 40:
                        text_pages_seen += 1
                        stride = max(1, n_ch // 180)
                        for ci in range(0, n_ch, stride):
                            ln = pdf_raw.FPDFText_GetFontInfo(tp.raw, ci, font_buf, 256, ctypes.byref(flags_c))
                            if ln > 0:
                                fn = font_buf.value.decode("utf-8", "ignore")
                                # Strip 6-char subset prefix (`ABCDEF+`)
                                fn_clean = re.sub(r"^[A-Z]{6}\+", "", fn)
                                fcls = _classify_font_name(fn_clean)
                                if fcls:
                                    font_votes[fcls] += 1
                                    font_name_counts[fn_clean] += 1
                            if hasattr(pdf_raw, "FPDFText_GetFillColor"):
                                if pdf_raw.FPDFText_GetFillColor(
                                    tp.raw, ci, ctypes.byref(r_c), ctypes.byref(g_c), ctypes.byref(b_c), ctypes.byref(a_c)
                                ):
                                    rr, gg, bb = int(r_c.value), int(g_c.value), int(b_c.value)
                                    mx, mn = max(rr, gg, bb), min(rr, gg, bb)
                                    if (mx - mn) >= 55 and 25 <= mx <= 255 and mn <= 215:
                                        # Quantize gently into 24-unit color bins
                                        accent_bins[((rr // 24) * 24 + 12, (gg // 24) * 24 + 12, (bb // 24) * 24 + 12)] += 2

                        # Infer spaced vs indented paragraph geometry on this born-digital page
                        from .pdf_backend import extract_page_lines_from_doc
                        _w, _h, lines = extract_page_lines_from_doc(doc, idx)
                        body = [
                            ln for ln in lines
                            if ph * 0.12 <= 0.5 * (ln.y0 + ln.y1) <= ph * 0.88 and len((ln.text or "").strip()) >= 20
                        ]
                        if len(body) >= 8:
                            body.sort(key=lambda l: (l.y0, l.x0))
                            dys = [body[i].y0 - body[i - 1].y0 for i in range(1, len(body)) if 4.0 <= body[i].y0 - body[i - 1].y0 <= 80.0]
                            if len(dys) >= 5:
                                med_dy = float(np.median(dys))
                                big_gaps = sum(1 for d in dys if d >= med_dy * 1.45)
                                x0s = [ln.x0 for ln in body]
                                med_x0 = float(np.percentile(x0s, 30))
                                indents = sum(1 for ln in body if 8.0 <= (ln.x0 - med_x0) <= 36.0)
                                if big_gaps >= 2 and indents <= 1:
                                    spaced_votes += 1
                                elif indents >= 2:
                                    indented_votes += 1
                finally:
                    tp.close()
            except Exception:
                pass
            finally:
                page.close()

            # Also sample saturated non-paper pixel accents at tiny resolution (works on designed/hybrid PDFs)
            try:
                rgb = render_page_rgb_from_doc(doc, idx, dpi=24)
                arr = rgb.astype(np.int16)
                mx = arr.max(axis=2)
                mn = arr.min(axis=2)
                sat_mask = (mx - mn) >= 75
                # Only count crisp ink/UI accents (not dark brown photos)
                if 0.004 <= float(sat_mask.mean()) <= 0.35:
                    pts = rgb[sat_mask]
                    step_p = max(1, len(pts) // 250)
                    for rr, gg, bb in pts[::step_p]:
                        accent_bins[((int(rr) // 24) * 24 + 12, (int(gg) // 24) * 24 + 12, (int(bb) // 24) * 24 + 12)] += 1
            except Exception:
                pass

        font_class = "serif"
        if font_votes:
            top_fc, top_cnt = font_votes.most_common(1)[0]
            tot_fc = sum(font_votes.values())
            if top_fc in ("sans", "serif", "mono") and top_cnt >= tot_fc * 0.45:
                font_class = top_fc

        para_style = "spaced" if (spaced_votes >= 2 and spaced_votes > indented_votes) else "indented"
        dom_font = font_name_counts.most_common(1)[0][0] if font_name_counts else ""

        if accent_bins and (text_pages_seen > 0 or font_class == "sans"):
            top_rgb, top_hits = accent_bins.most_common(1)[0]
            if top_hits >= 10:
                aa_rgb = _ensure_wcag_aa(top_rgb)
            else:
                aa_rgb = (31, 58, 95)
        else:
            aa_rgb = (31, 58, 95)

        accent_hex = f"#{aa_rgb[0]:02x}{aa_rgb[1]:02x}{aa_rgb[2]:02x}"
        accent_tint = _blend_hex(aa_rgb, 0.07)
        accent_soft = _blend_hex(aa_rgb, 0.14)
        is_designed = (font_class == "sans") or (para_style == "spaced") or (accent_hex != "#1f3a5f")
        return BookDesignProfile(
            font_class=font_class,
            paragraph_style=para_style,
            accent_hex=accent_hex,
            accent_tint_hex=accent_tint,
            accent_soft_hex=accent_soft,
            is_designed=is_designed,
            dominant_font_name=dom_font,
            sampled_pages=len(idxs),
        )
    finally:
        doc.close()


def render_dynamic_epub_css(base_css: str, profile: BookDesignProfile | None) -> str:
    """Append book-matched, EPUB3-compliant dynamic layout CSS on top of `base_css`."""
    p = profile or BookDesignProfile()
    if p.font_class == "sans":
        body_font = 'system-ui, -apple-system, "Segoe UI", "Helvetica Neue", Arial, sans-serif'
        head_font = body_font
    elif p.font_class == "mono":
        body_font = 'ui-monospace, SFMono-Regular, Consolas, monospace'
        head_font = 'system-ui, -apple-system, "Segoe UI", Arial, sans-serif'
    else:
        body_font = 'Georgia, "Palatino Linotype", "Book Antiqua", Palatino, serif'
        head_font = body_font

    if p.paragraph_style == "spaced":
        p_rule = """p {
  margin: 0 0 0.85em 0;
  text-indent: 0;
  text-align: left;
}"""
    else:
        p_rule = """p {
  margin: 0 0 0.50em 0;
  text-indent: 1.35em;
  text-align: justify;
}"""

    h_align = "left" if p.font_class == "sans" else "center"
    h1_deco = f"border-bottom: 2px solid {p.accent_soft_hex}; padding-bottom: 0.35em;" if p.is_designed else ""
    h2_deco = f"border-left: 4px solid {p.accent_hex}; padding-left: 0.55em; text-align: left;" if p.font_class == "sans" else ""

    extra = f"""
/* --- Dynamic Book Design Profile (font={p.font_class}, para={p.paragraph_style}, accent={p.accent_hex}) --- */
body {{
  font-family: {body_font};
  line-height: 1.58;
  color: #1c1917;
}}
h1, h2, h3 {{
  font-family: {head_font};
  color: {p.accent_hex};
  text-align: {h_align};
}}
h1 {{ {h1_deco} }}
h2 {{ color: #111827; font-weight: 700; margin: 1.45em 0 0.65em 0; {h2_deco} }}
h3 {{ color: #1f2937; border-left: 3px solid {p.accent_soft_hex}; padding-left: 0.5em; text-align: left; }}
{p_rule}
p.first, p.noindent, .synopsis p, .colophon p, .caption, aside.callout p, blockquote.pullquote p {{
  text-indent: 0;
}}
p.epigraph {{
  font-size: 0.90em;
  font-style: italic;
  line-height: 1.45;
  margin: 0.9em 1.8em 1.8em 1.8em;
  text-indent: 0;
  color: #374151;
}}
/* Full-page bold centered section/part dividers */
.part-divider {{
  min-height: 70vh;
  margin: 4em auto;
  padding: 2em 1.2em;
  text-align: center;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: center;
  page-break-before: always;
  break-before: page;
  page-break-after: always;
  break-after: page;
}}
.part-divider .divider-title {{
  font-family: {head_font};
  font-size: 2.2em;
  font-weight: 800;
  line-height: 1.18;
  letter-spacing: 0.03em;
  color: #111827;
  margin: 0;
  border: none;
  padding: 0;
  text-align: center;
}}
.part-divider .divider-sub {{
  font-size: 1.1em;
  font-style: italic;
  color: {p.accent_hex};
  margin-top: 0.9em;
  text-indent: 0;
  text-align: center;
}}
/* Callout boxes & activity cards */
aside.callout {{
  background: {p.accent_tint_hex};
  border-left: 4px solid {p.accent_hex};
  border-radius: 4px;
  padding: 0.85em 1.1em;
  margin: 1.2em 0;
  page-break-inside: avoid;
  break-inside: avoid;
}}
aside.callout .callout-title {{
  font-weight: 700;
  font-size: 0.92em;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: {p.accent_hex};
  margin: 0 0 0.45em 0;
  text-indent: 0;
}}
/* Pull-quotes & highlighted epigraphs */
blockquote.pullquote {{
  margin: 1.25em 1.2em;
  padding: 0.45em 1em;
  border-left: 3px solid {p.accent_hex};
  background: {p.accent_tint_hex};
  font-style: italic;
  font-size: 1.05em;
  line-height: 1.5;
  color: {p.accent_hex};
  page-break-inside: avoid;
  break-inside: avoid;
}}
blockquote.pullquote cite.pullquote-cite {{
  display: block;
  margin-top: 0.45em;
  font-style: normal;
  font-size: 0.86em;
  font-weight: 600;
  color: #334155;
  text-align: right;
}}
/* Semantic bullet & numbered lists (real <ul>/<ol> for clean copy/paste & reflow) */
ul.bullet-list, ol.num-list {{
  margin: 0.6em 0 1em 0;
  padding-left: 1.45em;
}}
ul.bullet-list li, ol.num-list li {{
  margin-bottom: 0.45em;
  line-height: 1.54;
  text-align: left;
}}
ul.bullet-list li::marker, ol.num-list li::marker {{
  color: {p.accent_hex};
  font-weight: 700;
}}
aside.summary-card ul.bullet-list {{
  margin: 0.35em 0 0 0;
}}
/* Responsive Flexbox editorial cards (adapt seamlessly to phones & dark mode) */
aside.editorial-card {{
  box-sizing: border-box;
  max-width: 100%;
  overflow-wrap: break-word;
  display: flex;
  flex-wrap: wrap;
  gap: 0.9em 1.25em;
  align-items: center;
  background: {p.accent_tint_hex};
  border: 1px solid {p.accent_soft_hex};
  border-left: 4px solid {p.accent_hex};
  border-radius: 6px;
  padding: 0.95em 1.1em;
  margin: 1.25em 0;
  page-break-inside: avoid;
  break-inside: avoid;
}}
aside.editorial-card .ec-side {{
  flex: 0 0 132px;
  max-width: 100%;
  text-align: center;
}}
aside.editorial-card .ec-side img {{
  max-width: 118px;
  width: 100%;
  height: auto;
  border-radius: 4px;
  display: block;
  margin: 0 auto;
}}
aside.editorial-card .ec-badge {{
  margin: 0.4em 0 0 0;
  font-size: 1.02em;
  font-weight: 800;
  letter-spacing: 0.04em;
  line-height: 1.14;
  text-transform: uppercase;
  text-align: center;
  text-indent: 0;
}}
aside.editorial-card .ec-body {{
  flex: 1 1 220px;
  min-width: 0;
}}
aside.editorial-card .ec-title {{
  margin: 0 0 0.35em 0;
  font-size: 1.08em;
  font-weight: 800;
  letter-spacing: 0.03em;
  text-transform: uppercase;
  text-indent: 0;
}}
aside.editorial-card .ec-body p {{
  margin: 0;
  text-indent: 0;
}}
aside.editorial-card .ec-body blockquote.pullquote {{
  margin: 0;
  border-left: none;
  background: transparent;
  padding: 0;
}}
@media (max-width: 520px) {{
  aside.editorial-card {{ flex-direction: column; text-align: center; }}
  aside.editorial-card .ec-side {{ flex: 0 0 auto; }}
  aside.editorial-card .ec-body blockquote.pullquote cite.pullquote-cite {{ text-align: center; }}
}}
/* Responsive semantic HTML tables & complex table figure fallback */
.table-wrap {{
  overflow-x: auto;
  margin: 1.2em 0;
}}
table.data-table, table.extracted-table {{
  width: 100%;
  border-collapse: collapse;
  margin: 1.2em 0;
  font-size: 0.86em;
  line-height: 1.38;
  page-break-inside: avoid;
}}
.table-wrap table.extracted-table {{
  margin: 0;
}}
table.data-table th, table.extracted-table th {{
  background: {p.accent_hex};
  color: #ffffff;
  font-weight: 700;
  text-align: left;
  padding: 0.45em 0.55em;
  border: 1px solid {p.accent_hex};
}}
table.data-table td, table.extracted-table td {{
  padding: 0.4em 0.55em;
  border: 1px solid #cbd5e1;
  vertical-align: top;
  word-wrap: break-word;
}}
table.data-table tbody tr:nth-child(even) td, table.extracted-table tbody tr:nth-child(even) td {{
  background: {p.accent_tint_hex};
}}
figure.table-figure {{
  margin: 1.25em 0;
  text-align: center;
  page-break-inside: avoid;
  break-inside: avoid;
}}
figure.table-figure img {{
  max-width: 100%;
  height: auto;
  border: 1px solid #d1d5db;
  border-radius: 4px;
}}
details.table-alt {{
  margin: 0.4em 0 1.2em 0;
  font-size: 0.84em;
  color: #374151;
}}
details.table-alt summary {{
  cursor: pointer;
  color: {p.accent_hex};
  font-weight: 600;
}}
"""
    return base_css.rstrip() + "\n" + extra


def is_sparse_divider_page(lines: list[Any], pw: float, ph: float) -> bool:
    """Detect sparse centered bold section/part divider pages (e.g. `I. EL TIEMPO PREHISPÁNICO`)."""
    if not lines or pw <= 0 or ph <= 0:
        return False
    body = [ln for ln in lines if len((getattr(ln, "text", "") or "").strip()) >= 2]
    if not (1 <= len(body) <= 6):
        return False
    tot_words = sum(len((ln.text or "").split()) for ln in body)
    if tot_words > 26:
        return False
    # Exclude running-footer-only or tiny stray pages
    max_h = max(max(float(ln.y1 - ln.y0), float(getattr(ln, "font_size", 0.0) or 0.0)) for ln in body)
    if max_h < 14.0 and max_h < ph * 0.022:
        return False
    # Reject pages dominated by sentences ending with periods (likely short prose tail)
    if sum(1 for ln in body if (ln.text or "").strip().endswith(".")) >= 2 and tot_words >= 12:
        return False
    # Check rough horizontal centering of the text block
    cx_list = [0.5 * (float(ln.x0) + float(ln.x1)) / pw for ln in body]
    avg_cx = sum(cx_list) / len(cx_list)
    return 0.34 <= avg_cx <= 0.66


def classify_semantic_paragraph(text: str, *, is_italic: bool = False) -> str:
    """Return `"callout"` | `"pullquote"` | `"p"` for semantic EPUB3 styling."""
    t = (text or "").strip()
    if not t:
        return "p"
    if _CALLOUT_LABEL_RE.match(t) and len(t) <= 950:
        return "callout"
    if (
        len(t) <= 380
        and len(t.split()) >= 5
        and ((t[0] in '“"«' and t[-1] in '”"»') or is_italic)
        and (t.endswith(('”', '"', '»', '.')) or is_italic)
        and (t[0] in '“"«' or t.count('"') >= 2 or t.count('“') >= 1)
    ):
        # Reject titled book/movie mentions (`“La chica...” (2011) es una película...`)
        _close_pos = -1
        if t[0] == '“':
            _close_pos = t.find('”', 1)
        elif t[0] == '«':
            _close_pos = t.find('»', 1)
        elif t[0] == '"':
            _close_pos = t.find('"', 1)
        if _close_pos != -1 and _close_pos < len(t) * 0.55:
            return "p"
        # Only pull-quote standalone framed aphorisms, not short dialogue lines in fiction
        if len(t) >= 45 and (is_italic or len(t.split()) >= 12):
            return "pullquote"
    return "p"


@dataclass
class AssembledBlock:
    para: Any
    sem_kind: str = ""  # "" | "pullquote" | "callout"
    cite_text: str = ""
    merged_runs: list[tuple[str, bool, bool]] | None = None
    merged_text: str = ""
    color_hex: str = ""
    slot_indices: list[int] | None = None


def assemble_pullquote_blocks(paras: list[Any], page_w: float = 612.0) -> list[AssembledBlock]:
    """Merge multi-paragraph colored/large pull-quotes and extract side-column/trailing `<cite>` attributions.

    Prevents side-column author labels (e.g. `Mario Bunge / Filósofo de la ciencia` beside a quote)
    from interleaving mid-sentence inside `<p>` prose, and preserves bold/italic runs inside the quote.
    """
    if not paras:
        return []
    out: list[AssembledBlock] = []
    consumed: set[int] = set()
    _open_qs = ('“', '«', '"')
    _close_qs = ('”', '»', '"')

    def _has_open_unclosed(txt: str) -> bool:
        t = txt.strip()
        if not t or t[0] not in _open_qs:
            return False
        if t[0] == '“':
            return t.count('“') > t.count('”')
        if t[0] == '«':
            return t.count('«') > t.count('»')
        return t.count('"') % 2 == 1

    def _append_runs(acc: list[tuple[str, bool, bool]], p_obj: Any) -> None:
        if acc:
            acc.append((" ", acc[-1][1], acc[-1][2]))
        sr = getattr(p_obj, "style_runs", None)
        if sr:
            for rt, rb, ri in sr:
                if rt:
                    acc.append((str(rt), bool(rb), bool(ri)))
        else:
            acc.append((str(p_obj.text), bool(getattr(p_obj, "is_bold", False)), bool(getattr(p_obj, "is_italic", False))))

    i = 0
    n = len(paras)
    while i < n:
        if i in consumed:
            i += 1
            continue
        p = paras[i]
        t_st = (getattr(p, "text", "") or "").strip()
        if getattr(p, "kind", "p") != "p" or not t_st:
            out.append(AssembledBlock(para=p, slot_indices=[i + 1]))
            i += 1
            continue

        p_col = getattr(p, "color_hex", "") or ""
        # Ignore classic hyperlink blues so inline links never masquerade as editorial pull-quotes
        _is_link_blue = False
        _hc = p_col.lstrip("#")
        if len(_hc) == 6:
            try:
                _rr, _gg, _bb = int(_hc[0:2], 16), int(_hc[2:4], 16), int(_hc[4:6], 16)
                if _bb >= 175 and _rr <= 45 and _gg <= 110:
                    _is_link_blue = True
            except ValueError:
                _is_link_blue = False
        eff_pq_col = "" if _is_link_blue else p_col
        p_fs = float(getattr(p, "font_size", 0.0) or 0.0)
        unclosed_q = _has_open_unclosed(t_st)
        # Reject titled book/movie mentions (`“La chica...” (2011) es una película...`)
        _cp_a = -1
        if t_st[0] == '“':
            _cp_a = t_st.find('”', 1)
        elif t_st[0] == '«':
            _cp_a = t_st.find('»', 1)
        elif t_st[0] == '"':
            _cp_a = t_st.find('"', 1)
        is_titled_mention = (not unclosed_q) and _cp_a != -1 and _cp_a < len(t_st) * 0.55
        is_styled_q = (
            t_st[0] in _open_qs
            and (not is_titled_mention)
            and (unclosed_q or bool(eff_pq_col) or p_fs >= 13.5 or bool(getattr(p, "is_italic", False)))
        )
        # Do not treat ordinary black body dialogue or hyperlink-blue text as a multi-paragraph pull-quote
        if not (is_styled_q and (bool(eff_pq_col) or p_fs >= 13.5 or (unclosed_q and bool(getattr(p, "is_italic", False))))):
            out.append(AssembledBlock(para=p, slot_indices=[i + 1]))
            i += 1
            continue

        px0 = float(p.x0) if p.x0 is not None else 0.0
        px1 = float(p.x1) if p.x1 is not None else page_w
        py0 = float(p.y0) if p.y0 is not None else 0.0
        py1 = float(p.y1) if p.y1 is not None else py0 + 20.0
        closed = (t_st[-1] in _close_qs) and not unclosed_q

        quote_parts = [t_st]
        merged_runs: list[tuple[str, bool, bool]] = []
        _append_runs(merged_runs, p)
        cite_parts: list[str] = []
        slots = [i + 1]
        consumed.add(i)

        j = i + 1
        while j < n and (j - i) <= 10:
            if j in consumed:
                j += 1
                continue
            c = paras[j]
            ct = (getattr(c, "text", "") or "").strip()
            c_kind = getattr(c, "kind", "p")
            if not ct:
                break
            c_col = getattr(c, "color_hex", "") or ""
            c_fs = float(getattr(c, "font_size", 0.0) or 0.0)
            cx0 = float(c.x0) if c.x0 is not None else 0.0
            cx1 = float(c.x1) if c.x1 is not None else page_w
            cy0 = float(c.y0) if c.y0 is not None else py1
            cy1 = float(c.y1) if c.y1 is not None else cy0 + 16.0

            disjoint_side_col = (cx1 <= px0 + 10.0) or (cx0 >= px1 - 10.0)
            overlaps_y = (cy0 <= py1 + 28.0) and (cy1 >= py0 - 20.0)

            # Side-column attribution interleaved mid-quote (e.g., `Mario Bunge` / `Filósofo de la ciencia`,
            # even if bold/large promoted it to `h2`/`h3`). Skip callout badges like `CONSEJO` / `DE ORO`.
            is_side_badge = bool(_CALLOUT_LABEL_RE.match(ct)) or (ct.isupper() and len(ct.split()) <= 3 and len(ct) <= 18)
            if (
                disjoint_side_col
                and overlaps_y
                and len(ct.split()) <= 7
                and len(ct) <= 65
                and not ct.endswith(_close_qs)
                and not is_side_badge
                and (not p_col or c_col != p_col)
                and (c_kind == "p" or (c_kind in ("h2", "h3") and len(ct.split()) <= 4))
            ):
                cite_parts.append(ct)
                consumed.add(j)
                slots.append(j + 1)
                j += 1
                continue
            # Do not abort quote scanning on an interleaved side-column callout badge (`CONSEJO` / `DE ORO`)
            if disjoint_side_col and overlaps_y and is_side_badge and (not p_col or c_col != p_col):
                j += 1
                continue
            if c_kind != "p":
                break

            if not closed:
                same_col = bool(p_col and c_col == p_col)
                same_style = (
                    (abs(c_fs - p_fs) <= 2.5 if (p_fs > 0 and c_fs > 0) else True)
                    and (not disjoint_side_col)
                    and (cy0 - py1 <= 45.0)
                    and (bool(getattr(c, "is_italic", False)) == bool(getattr(p, "is_italic", False)))
                )
                if same_col or (not p_col and same_style):
                    quote_parts.append(ct)
                    _append_runs(merged_runs, c)
                    py1 = max(py1, cy1)
                    px0 = min(px0, cx0)
                    px1 = max(px1, cx1)
                    consumed.add(j)
                    slots.append(j + 1)
                    if ct.endswith(_close_qs):
                        closed = True
                    j += 1
                    continue
                break

            # Quote already closed: absorb up to 2 trailing attribution lines (e.g. `- Daphne Keats` / `ESCRITORA AUSTRALIANA`)
            if len(cite_parts) < 2 and len(ct.split()) <= 7 and len(ct) <= 65 and (cy0 - py1 <= 95.0):
                starts_dash = ct.startswith(("-", "—", "–"))
                is_role_follow = bool(cite_parts) and (ct.isupper() or bool(getattr(c, "is_italic", False)) or bool(c_col))
                if starts_dash or is_role_follow:
                    cite_parts.append(re.sub(r"^[-—–]\s*", "", ct))
                    consumed.add(j)
                    slots.append(j + 1)
                    py1 = max(py1, cy1)
                    j += 1
                    continue
            break

        full_q_txt = " ".join(quote_parts)
        if len(full_q_txt) >= 24 and (closed or len(quote_parts) >= 2 or bool(cite_parts)):
            # Clean adjacent runs with identical (bold, italic) flags
            clean_runs: list[tuple[str, bool, bool]] = []
            for rt, rb, ri in merged_runs:
                if clean_runs and clean_runs[-1][1] == rb and clean_runs[-1][2] == ri:
                    clean_runs[-1] = (clean_runs[-1][0] + rt, rb, ri)
                else:
                    clean_runs.append((rt, rb, ri))
            out.append(
                AssembledBlock(
                    para=p,
                    sem_kind="pullquote",
                    cite_text=" · ".join(cite_parts),
                    merged_runs=clean_runs if len(clean_runs) > 1 or clean_runs else None,
                    merged_text=full_q_txt,
                    color_hex=p_col,
                    slot_indices=slots,
                )
            )
        else:
            out.append(AssembledBlock(para=p, slot_indices=[i + 1]))
            for k in slots[1:]:
                consumed.discard(k - 1)
        i += 1
    return out


_SUMMARY_HEAD_RE = re.compile(
    r"^(?:en\s+resumen|resumen|puntos\s+clave|key\s+takeaways|summary|en\s+bref|resumo)\s*:?$",
    re.I,
)
_EXPLICIT_BULLET_RE = re.compile(r"^[•◦▪▸●·]\s+|^[-\u2013]\s+(?=[A-ZÁÉÍÓÚÜÑa-záéíóúüñ\"“«(])|^\*\s+")
_EXPLICIT_NUM_RE = re.compile(r"^(\d{1,2})[.)]\s*(?=[A-ZÁÉÍÓÚÜÑa-záéíóúüñ\"“«(])")
_FEATURE_HEAD_RE = re.compile(
    r"^(?:cine\s+recomendaci[oó]n|recomendamos|dato\s+clave|para\s+saber\s+m[aá]s|sab[ií]as\s+que|consejo\s+de\s+oro|key\s+fact|did\s+you\s+know|watch\s+list)\b",
    re.I,
)


def _strip_prefix_from_runs(
    runs: list[tuple[str, bool, bool]] | None,
    prefix_len: int,
) -> list[tuple[str, bool, bool]] | None:
    if not runs or prefix_len <= 0:
        return runs
    rem = prefix_len
    out: list[tuple[str, bool, bool]] = []
    for rt, rb, ri in runs:
        if rem >= len(rt):
            rem -= len(rt)
            continue
        if rem > 0:
            out.append((rt[rem:], rb, ri))
            rem = 0
        else:
            out.append((rt, rb, ri))
    return out or None


@dataclass
class EditorialNode:
    kind: str  # "block" | "ul_list" | "ol_list" | "summary_card" | "editorial_card"
    block: AssembledBlock | None = None
    title_text: str = ""
    title_color: str = ""
    badge_text: str = ""
    badge_color: str = ""
    items: list[AssembledBlock] | None = None
    item_strips: list[int] | None = None
    card_fig: Any | None = None
    slot_indices: list[int] | None = None


def group_semantic_cards_and_lists(
    blocks: list[AssembledBlock],
    small_figs: list[Any] | None = None,
) -> tuple[list[EditorialNode], set[str]]:
    """Convert flat `AssembledBlock`s into real responsive HTML5 lists and Flexbox editorial cards.

    Returns `(nodes, consumed_fig_ids)` so figures placed inside cards are not emitted twice.
    Everything emitted is real selectable, adaptable text (zero rasterized page snapshots).
    """
    if not blocks:
        return [], set()

    # Step 1: Merge consecutive short ALL-CAPS badge fragments (`CONSEJO` + `DE ORO`)
    merged: list[AssembledBlock] = []
    bi = 0
    while bi < len(blocks):
        cur = blocks[bi]
        ct = (getattr(cur.para, "text", "") or "").strip()
        cc = cur.color_hex or getattr(cur.para, "color_hex", "") or ""
        if (
            cur.sem_kind == ""
            and ct
            and ct.isupper()
            and len(ct.split()) <= 3
            and len(ct) <= 18
            and bi + 1 < len(blocks)
        ):
            nxt = blocks[bi + 1]
            nt = (getattr(nxt.para, "text", "") or "").strip()
            nc = nxt.color_hex or getattr(nxt.para, "color_hex", "") or ""
            cy1 = float(getattr(cur.para, "y1", 0.0) or 0.0)
            ny0 = float(getattr(nxt.para, "y0", 0.0) or 0.0)
            if (
                nxt.sem_kind == ""
                and nt
                and nt.isupper()
                and len(nt.split()) <= 3
                and len(nt) <= 18
                and cc == nc
                and abs(ny0 - cy1) <= 45.0
            ):
                comb_slots = list(cur.slot_indices or []) + list(nxt.slot_indices or [])
                merged.append(
                    AssembledBlock(
                        para=cur.para,
                        sem_kind="badge",
                        merged_text=f"{ct} {nt}",
                        color_hex=cc,
                        slot_indices=comb_slots,
                    )
                )
                bi += 2
                continue
        merged.append(cur)
        bi += 1

    figs_avail = list(small_figs or [])
    consumed_figs: set[str] = set()

    def _pop_matching_fig(y0: float, y1: float, max_gap: float = 95.0) -> Any | None:
        best_f = None
        best_dist = 1e9
        for fg in figs_avail:
            fid = str(getattr(fg, "fig_id", "") or getattr(fg, "filename", ""))
            if fid in consumed_figs:
                continue
            bb = getattr(fg, "bbox_px", None) or []
            if len(bb) != 4:
                continue
            fx0, fy0, fx1, fy1 = [float(v) for v in bb]
            fw, fh = fx1 - fx0, fy1 - fy0
            if fw <= 0 or fh <= 0 or max(fw, fh) > 195.0:
                continue
            # Prefer small square/icon illustrations overlapping vertically or directly above the card
            if fy1 >= y0 - max_gap and fy0 <= y1 + 35.0:
                dist = 0.0 if (fy1 >= y0 and fy0 <= y1) else min(abs(y0 - fy1), abs(fy0 - y1))
                if dist < best_dist:
                    best_dist = dist
                    best_f = fg
        if best_f is not None:
            consumed_figs.add(str(getattr(best_f, "fig_id", "") or getattr(best_f, "filename", "")))
        return best_f

    nodes: list[EditorialNode] = []
    consumed_b: set[int] = set()
    n = len(merged)
    i = 0
    while i < n:
        if i in consumed_b:
            i += 1
            continue
        cur = merged[i]
        t = (cur.merged_text or getattr(cur.para, "text", "") or "").strip()
        col = cur.color_hex or getattr(cur.para, "color_hex", "") or ""
        cy0 = float(getattr(cur.para, "y0", 0.0) or 0.0)
        cy1 = float(getattr(cur.para, "y1", 0.0) or cy0 + 20.0)
        p_kind = getattr(cur.para, "kind", "p")

        # 1. Advice/Pull-quote card pairing adjacent badge (`CONSEJO DE ORO`) and/or small icon figure
        if cur.sem_kind == "pullquote":
            adj_badge = ""
            adj_badge_col = ""
            slots = list(cur.slot_indices or [])
            if i + 1 < n and (i + 1) not in consumed_b and merged[i + 1].sem_kind == "badge":
                nb = merged[i + 1]
                nb_y0 = float(getattr(nb.para, "y0", 0.0) or 0.0)
                nb_y1 = float(getattr(nb.para, "y1", 0.0) or nb_y0 + 25.0)
                if nb_y0 <= cy1 + 40.0 and nb_y1 >= cy0 - 30.0:
                    adj_badge = nb.merged_text
                    adj_badge_col = nb.color_hex
                    slots.extend(nb.slot_indices or [])
                    consumed_b.add(i + 1)
            match_fig = _pop_matching_fig(cy0, cy1, max_gap=60.0) if (adj_badge or cur.cite_text) else None
            if adj_badge or match_fig is not None:
                nodes.append(
                    EditorialNode(
                        kind="editorial_card",
                        block=cur,
                        badge_text=adj_badge,
                        badge_color=adj_badge_col,
                        card_fig=match_fig,
                        slot_indices=slots,
                    )
                )
                i += 1
                continue
            nodes.append(EditorialNode(kind="block", block=cur, slot_indices=slots))
            i += 1
            continue

        # 2. Summary callout card + real `<ul>` list (`EN RESUMEN:` + 2+ concise summary sentences)
        if _SUMMARY_HEAD_RE.match(t):
            items: list[AssembledBlock] = []
            slots = list(cur.slot_indices or [])
            j = i + 1
            while j < n and (j - i) <= 8:
                nxt = merged[j]
                nt = (nxt.merged_text or getattr(nxt.para, "text", "") or "").strip()
                nk = getattr(nxt.para, "kind", "p")
                nfs = float(getattr(nxt.para, "font_size", 0.0) or 0.0)
                if (
                    nxt.sem_kind != ""
                    or nk != "p"
                    or not nt
                    or len(nt) > 480
                    or nfs >= 16.0
                    or _CALLOUT_LABEL_RE.match(nt)
                    or _SUMMARY_HEAD_RE.match(nt)
                    or _FEATURE_HEAD_RE.match(nt)
                    or _EXPLICIT_NUM_RE.match(nt)
                ):
                    break
                items.append(nxt)
                slots.extend(nxt.slot_indices or [])
                consumed_b.add(j)
                j += 1
            if len(items) >= 2:
                nodes.append(
                    EditorialNode(
                        kind="summary_card",
                        title_text=t.rstrip(":").strip(),
                        title_color=col,
                        items=items,
                        slot_indices=slots,
                    )
                )
                i = j
                continue
            # Undo if fewer than 2 items
            for k in range(i + 1, j):
                consumed_b.discard(k)

        # 3. Feature card (`CINE RECOMENDACIÓN` + blurb + adjacent small icon)
        if _FEATURE_HEAD_RE.match(t) and len(t) <= 45 and i + 1 < n and (i + 1) not in consumed_b:
            nxt = merged[i + 1]
            nt = (nxt.merged_text or getattr(nxt.para, "text", "") or "").strip()
            ny1 = float(getattr(nxt.para, "y1", 0.0) or cy1 + 40.0)
            if getattr(nxt.para, "kind", "p") == "p" and nxt.sem_kind == "" and 15 <= len(nt) <= 360:
                icon_fg = _pop_matching_fig(cy0, ny1, max_gap=110.0)
                if icon_fg is not None:
                    consumed_b.add(i + 1)
                    nodes.append(
                        EditorialNode(
                            kind="editorial_card",
                            block=nxt,
                            title_text=t.rstrip(":").strip(),
                            title_color=col,
                            card_fig=icon_fg,
                            slot_indices=list(cur.slot_indices or []) + list(nxt.slot_indices or []),
                        )
                    )
                    i += 2
                    continue

        # 4. Explicit bullet list (`• ...`, `- ...`, `* ...`)
        m_bul = _EXPLICIT_BULLET_RE.match(t)
        if p_kind == "p" and cur.sem_kind == "" and m_bul:
            b_items = [cur]
            b_strips = [m_bul.end()]
            slots = list(cur.slot_indices or [])
            j = i + 1
            while j < n:
                nxt = merged[j]
                nt = (getattr(nxt.para, "text", "") or "").strip()
                mb2 = _EXPLICIT_BULLET_RE.match(nt)
                if getattr(nxt.para, "kind", "p") != "p" or nxt.sem_kind != "" or not mb2:
                    break
                b_items.append(nxt)
                b_strips.append(mb2.end())
                slots.extend(nxt.slot_indices or [])
                consumed_b.add(j)
                j += 1
            if len(b_items) >= 2:
                nodes.append(EditorialNode(kind="ul_list", items=b_items, item_strips=b_strips, slot_indices=slots))
                i = j
                continue

        # 5. Explicit sequential numbered list (`1. ...`, `2. ...`, skipping quiz questions)
        m_num = _EXPLICIT_NUM_RE.match(t)
        if p_kind == "p" and cur.sem_kind == "" and m_num and int(m_num.group(1)) == 1 and "?" not in t:
            n_items = [cur]
            n_strips = [m_num.end()]
            slots = list(cur.slot_indices or [])
            expect = 2
            j = i + 1
            while j < n:
                nxt = merged[j]
                nt = (getattr(nxt.para, "text", "") or "").strip()
                mn2 = _EXPLICIT_NUM_RE.match(nt)
                if getattr(nxt.para, "kind", "p") != "p" or nxt.sem_kind != "" or not mn2 or int(mn2.group(1)) != expect or "?" in nt:
                    break
                n_items.append(nxt)
                n_strips.append(mn2.end())
                slots.extend(nxt.slot_indices or [])
                consumed_b.add(j)
                j += 1
                expect += 1
            if len(n_items) >= 2:
                nodes.append(EditorialNode(kind="ol_list", items=n_items, item_strips=n_strips, slot_indices=slots))
                i = j
                continue

        nodes.append(EditorialNode(kind="block", block=cur, slot_indices=list(cur.slot_indices or [])))
        i += 1
    return nodes, consumed_figs


def detect_table_boxes_from_layout(
    rgb: np.ndarray,
    layout_engine: Any,
    *,
    min_conf: float = 0.55,
) -> list[list[float]]:
    """Use `PP-DocLayoutV3` to locate `table` bounding boxes `[x0, y0, x1, y1]` in pixel coords."""
    if layout_engine is None:
        return []
    try:
        out = layout_engine(rgb)
        boxes = getattr(out, "boxes", None)
        names = getattr(out, "class_names", None)
        scores = getattr(out, "scores", None)
        if boxes is None or names is None or scores is None:
            return []
        h, w = rgb.shape[:2]
        found: list[list[float]] = []
        for b, nm, sc in zip(boxes, names, scores):
            if str(nm).lower() != "table" or float(sc) < min_conf:
                continue
            bx0, by0, bx1, by1 = [float(v) for v in b]
            area_frac = ((bx1 - bx0) * (by1 - by0)) / max(1.0, float(w * h))
            if area_frac >= 0.04 and (bx1 - bx0) >= w * 0.30 and (by1 - by0) >= h * 0.08:
                found.append([bx0, by0, bx1, by1])
        return found
    except Exception as exc:
        record_pipeline_error("design_style", "table_detect_failed", exc, level="warn")
        return []


def build_clean_html_table_from_words(words: list[Any], bbox_pt: list[float]) -> str | None:
    """Attempt deterministic HTML `<table>` build for unambiguous grid tables inside `bbox_pt`.

    Returns `None` when multi-row merges / jagged columns make a pure HTML grid unreliable
    (caller then falls back cleanly to a high-DPI cropped `<figure class="table-figure">`).
    """
    x0, y0, x1, y1 = bbox_pt
    inside = [
        wd for wd in words
        if (wd.text or "").strip()
        and x0 - 3 <= 0.5 * (wd.x0 + wd.x1) <= x1 + 3
        and y0 - 3 <= 0.5 * (wd.y0 + wd.y1) <= y1 + 3
    ]
    if len(inside) < 6:
        return None
    # Group words into horizontal rows
    inside.sort(key=lambda w: (0.5 * (w.y0 + w.y1), w.x0))
    rows: list[list[Any]] = []
    for wd in inside:
        yc = 0.5 * (wd.y0 + wd.y1)
        h_wd = max(4.0, wd.y1 - wd.y0)
        if not rows or abs(yc - (0.5 * (rows[-1][0].y0 + rows[-1][0].y1))) > h_wd * 0.72:
            rows.append([wd])
        else:
            rows[-1].append(wd)
    if len(rows) < 2:
        return None

    # Find consistent column anchors from word starts across the table width
    width = max(1.0, x1 - x0)
    col_starts: list[float] = []
    # Build horizontal projection of ink intervals across rows
    bins = np.zeros(100, dtype=np.int32)
    for r in rows:
        for wd in r:
            b0 = max(0, min(99, int(((wd.x0 - x0) / width) * 100)))
            b1 = max(b0 + 1, min(100, int(((wd.x1 - x0) / width) * 100) + 1))
            bins[b0:b1] += 1
    # Identify contiguous occupied column spans separated by empty gaps >= 3 bins (~3% width)
    cols: list[tuple[float, float]] = []
    in_c = False
    c0 = 0
    zero_run = 0
    for i in range(100):
        if bins[i] > 0:
            if not in_c:
                c0 = i
                in_c = True
            zero_run = 0
        elif in_c:
            zero_run += 1
            if zero_run >= 3:
                cols.append((x0 + (c0 / 100.0) * width, x0 + ((i - zero_run + 1) / 100.0) * width))
                in_c = False
                zero_run = 0
    if in_c:
        cols.append((x0 + (c0 / 100.0) * width, x1))

    if not (2 <= len(cols) <= 8):
        return None

    grid: list[list[str]] = []
    empty_cells = 0
    for r in rows:
        cells = [""] * len(cols)
        for wd in sorted(r, key=lambda w: w.x0):
            xc = 0.5 * (wd.x0 + wd.x1)
            best_ci = min(range(len(cols)), key=lambda ci: abs(xc - 0.5 * (cols[ci][0] + cols[ci][1])))
            cells[best_ci] = (cells[best_ci] + " " + wd.text.strip()).strip()
        if any(cells):
            empty_cells += sum(1 for c in cells if not c)
            grid.append(cells)

    if len(grid) < 3:
        return None
    # Bail to lossless figure fallback if merged banner header leaves >= 50% blank <th> cells
    th_empty = sum(1 for c in grid[0] if not c.strip())
    if th_empty >= max(1, (len(cols) + 1) // 2):
        return None
    # Bail to lossless figure fallback if heavy rowspan/merged cells leave >= 25% blank data cells
    body_empty = sum(1 for gr in grid[1:] for c in gr if not c)
    body_total = max(1, (len(grid) - 1) * len(cols))
    if (body_empty / float(body_total)) >= 0.25:
        return None
    # Bail to lossless figure fallback if rotated/vertical schema labels shatter into single letters
    toks = [tok for gr in grid for c in gr for tok in c.split()]
    if len(toks) >= 15:
        single_alpha = sum(1 for tok in toks if len(tok) == 1 and tok.isalpha())
        if (single_alpha / float(len(toks))) >= 0.14:
            return None

    head_cells = "".join(f"<th>{html_mod.escape(c)}</th>" for c in grid[0])
    body_rows = []
    for gr in grid[1:]:
        body_rows.append("<tr>" + "".join(f"<td>{html_mod.escape(c)}</td>" for c in gr) + "</tr>")
    return (
        '<table class="data-table">\n'
        f"  <thead><tr>{head_cells}</tr></thead>\n"
        f"  <tbody>\n    " + "\n    ".join(body_rows) + "\n  </tbody>\n"
        "</table>"
    )


def save_table_crop_jpeg(
    doc: Any,
    page_index: int,
    bbox_pt: list[float],
    out_path: Path,
    *,
    dpi: int = 200,
    pad_pt: float = 6.0,
) -> tuple[int, int]:
    """Render a crisp high-DPI crop of a complex table region from `doc[page_index]`."""
    rgb = render_page_rgb_from_doc(doc, page_index, dpi=dpi)
    h_px, w_px = rgb.shape[:2]
    pg = doc[page_index]
    try:
        pw_pt, ph_pt = float(pg.get_width()), float(pg.get_height())
    finally:
        pg.close()
    sx = w_px / max(1.0, pw_pt)
    sy = h_px / max(1.0, ph_pt)
    x0 = max(0, int(round((bbox_pt[0] - pad_pt) * sx)))
    y0 = max(0, int(round((bbox_pt[1] - pad_pt) * sy)))
    x1 = min(w_px, int(round((bbox_pt[2] + pad_pt) * sx)))
    y1 = min(h_px, int(round((bbox_pt[3] + pad_pt) * sy)))
    crop = rgb[y0:y1, x0:x1]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(crop)
    im.save(str(out_path), format="JPEG", quality=92, optimize=True)
    return im.size
