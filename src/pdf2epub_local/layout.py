"""Geometric layout analysis & reading-order reconstruction (non-LLM).

Rebuilds clean linear prose from geometry-preserving `LineBox` lists:
1. Detects & strips running headers and printed folios (top/bottom margin bands)
2. Fits robust printed-page -> pdf-page offset via median voting (immune to OCR digit typos)
3. Segments 2-column layouts via vertical whitespace-gutter histogram (left col then right col)
4. Isolates footnote zones at bottom of each column so footnotes NEVER interleave body prose
5. Reconstructs paragraphs and de-hyphenates soft line breaks across lines, columns, and pages.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .normalize import SpanishNormalizer, disambiguate_stray_closing_quotes, strip_leader_noise
from .ocr import LineBox, PageTextResult

ROMAN_RE = re.compile(r"^[IVXLCDMivxlcdm]+$")
_MONTHS_PAT = (
    r"(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"janvier|f[eé]vrier|mars|avril|mai|juin|juillet|ao[uû]t|septembre|octobre|novembre|d[eé]cembre|"
    r"janeiro|fevereiro|mar[cç]o|maio|junho|julho|setembro|outubro|novembro|dezembro)"
)
_MAJOR_CHAPTER_HEAD_RE = re.compile(
    r"^(?:"
    r"[IVXLCDM]{1,5}\.\s+[A-ZÁÉÍÓÚÜÑ]|"
    r"(?:CAP[IÍ]TULO|CHAPTER|CHAPITRE|PARTE|PART|SECCI[OÓ]N|SECTION)\b|"
    r"(?:AGRADECIMIENTOS|PR[OÓ]LOGO|PREFACIO|PREFACE|FOREWORD|PRESENTACI[OÓ]N|"
    r"INTRODUCCI[OÓ]N|INTRODUCTION|CONCLUSI[OÓ]N(?:ES)?|CONCLUSION(?:S)?|"
    r"EP[IÍ]LOGO|EPILOGUE|BIBLIOGRAF[IÍ]A|BIBLIOGRAPHY|REFERENCIAS|REFERENCES|"
    r"GLOSARIO|GLOSSARY|AP[EÉ]NDICE|APPENDIX|[IÍ]NDICE\s+DE)\b"
    r")",
    re.I,
)
_CAPTION_LINE_RE = re.compile(
    r"^(?:cua[dbp]ro|cuapro|tabla|table|foto|photo|fotograf[ií]a|mapa|map|ilustraci[oó]n|figura|figure|fig\.|gr[aá]fic[oa]|fuente|source)\b",
    re.I,
)
_DATE_ONLY_HEAD_RE = re.compile(
    rf"^(?:(?:(?:fines|mediados|principios|finales|comienzos)\s+de\s+|[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+\.?\s+)?"
    rf"(?:\d{{1,2}}(?:\s*[-–—]\s*\d{{1,2}})?(?:\s+de)?\s+{_MONTHS_PAT}(?:\s+de\s+\d{{4}})?|"
    rf"{_MONTHS_PAT}(?:\s*[-–—/]\s*{_MONTHS_PAT})?(?:\s+de\s+\d{{4}}|\s+\d{{4}})?|"
    rf"\d{{1,2}}\s+{_MONTHS_PAT}\s*[-–—]\s*\d{{1,2}}\s+{_MONTHS_PAT}))\.?$",
    re.I,
)


def roman_to_int(s: str) -> int | None:
    s = s.strip().upper()
    if not s or not re.match(r"^[IVXLCDM]+$", s):
        return None
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    prev = 0
    for ch in reversed(s):
        v = vals[ch]
        total += -v if v < prev else v
        prev = max(prev, v)
    return total if 1 <= total <= 400 else None


@dataclass
class CleanParagraph:
    text: str
    kind: str = "p"  # "p" | "h1" | "h2" | "h3" | "footnote" | "pagebreak" | "caption"
    pdf_page: int = 0
    printed_page: int | None = None
    footnote_num: str | None = None
    x0: float | None = None
    y0: float | None = None
    x1: float | None = None
    y1: float | None = None
    is_bold: bool = False
    is_italic: bool = False
    font_size: float | None = None
    style_runs: list[tuple[str, bool, bool]] | None = None
    color_hex: str = ""


@dataclass
class CleanedPage:
    pdf_page: int
    printed_page: int | None
    running_header: str
    cols: int
    body_paragraphs: list[CleanParagraph] = field(default_factory=list)
    footnotes: list[CleanParagraph] = field(default_factory=list)


def _extract_folio_from_line(txt: str) -> int | None:
    t = txt.strip()
    m = re.match(r"^(\d{1,4})$", t)
    if m:
        return int(m.group(1))
    m2 = re.match(r"^(\d{1,4})\s+[A-ZÁÉÍÓÚÜÑ“\"'.]", t)
    if m2:
        return int(m2.group(1))
    m2b = re.match(r"^(\d{1,4})(?=[A-ZÁÉÍÓÚÜÑ]{4,})", t)
    if m2b:
        v = int(m2b.group(1))
        if 1 <= v <= 1899:
            return v
    m3 = re.search(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ.\"'”…]\s+(\d{1,4})$", t)
    if m3:
        return int(m3.group(1))
    return None


def _is_header_or_folio_line(
    ln: LineBox, pw: float, ph: float, *, page_med_fs: float = 0.0
) -> tuple[bool, int | None]:
    t = ln.text.strip()
    yc = 0.5 * (ln.y0 + ln.y1)
    if yc < 0.102 * ph:
        # Never mistake standalone chronology date stamps (e.g. `27 abril`, `18-28 febrero`) for running headers/folios
        if _DATE_ONLY_HEAD_RE.match(t):
            return False, None
        # Never strip table/figure/map caption labels (e.g. `CUADRO 1`, `FOTO 3`) whose trailing digit fools `_extract_folio_from_line`
        if _CAPTION_LINE_RE.match(t) and len(t) <= 120 and not re.search(r"^\d{1,4}\s+", t):
            return False, None
        folio = _extract_folio_from_line(t)
        # Never strip a bold display chapter title (e.g., short all-caps "PEN" at 28pt over 20pt body)
        if folio is None and ln.is_bold and page_med_fs > 0 and ln.font_size >= page_med_fs * 1.20:
            return False, None
        # Never strip major chapter/front-matter titles (e.g. `PRÓLOGO`, `II. LA ORGANIZACIÓN RELIGIOSA`) without a folio
        if folio is None and _MAJOR_CHAPTER_HEAD_RE.match(t) and len(t) <= 95:
            return False, None
        if re.match(r"^\d{1,4}$", t) or ROMAN_RE.match(t):
            return True, folio
        alpha = [c for c in t if c.isalpha()]
        upper_share = sum(1 for c in alpha if c.isupper()) / max(1, len(alpha))
        # Restrict non-folio ALL-CAPS heuristic to the true top margin strip (`yc < 0.068 * ph`);
        # repeating running headers sitting slightly lower are caught safely by Pass-0 `repeated_headers`
        # without eating unique section headings (`INTEGRACIÓN DE NUEVOS PEREGRINOS`) or table titles.
        if (
            (yc < 0.068 * ph and upper_share >= 0.62 and len(t) <= 95)
            or ("..." in t and len(t) <= 95)
            or (". . ." in t and len(t) <= 95)
            or (folio is not None and len(t) <= 85 and upper_share >= 0.45)
            or (
                folio is not None
                and len(t) <= 85
                and not t.endswith((",", ";", "-", "—"))
                and bool(re.match(r"^\d{1,4}\s+[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]|[A-Za-zÁÉÍÓÚÜÑáéíóúüñ].*\s+\d{1,4}$", t))
                and len(t.split()) <= 11
            )
        ):
            return True, folio
    if yc > 0.905 * ph:
        folio = _extract_folio_from_line(t)
        if re.match(r"^[\[\(]?\s*(\d{1,4}|[ivxlcdmIVXLCDM]{1,6})\s*[\]\)]?$", t):
            f = int(re.sub(r"\D", "", t)) if re.search(r"\d", t) else None
            return True, f
        if (ln.x1 - ln.x0) < 0.20 * pw and re.match(r"^\d{1,4}$", t):
            return True, int(t)
        # Only strip leading-digit bottom lines here when they are short & punctuation-free
        # (prevents stripping numbered bottom-of-column footnotes like `1 D. Cecilio A. Robelo...`!).
        # Repeating running footers with digits are stripped cleanly by Pass-0 `repeated_footers`.
        if folio is not None and len(t) <= 48 and not re.search(r"[,;]", t) and (
            re.search(r"[A-Za-záéíóúüñ]\s+\d{1,4}$", t)
        ):
            return True, folio
    return False, None


def is_horizontal_spread(lines: list[LineBox], pw: float, ph: float) -> bool:
    """Detect facing 2-page horizontal PDF spreads (e.g., 1224x792 = two 612x792 pages side-by-side)."""
    if ph <= 0 or pw < ph * 1.35:
        return False
    body = [ln for ln in lines if len(ln.text.strip()) >= 2]
    if len(body) < 4:
        return False
    cross = sum(1 for ln in body if ln.x0 < pw * 0.47 and ln.x1 > pw * 0.53)
    if cross > max(0, int(len(body) * 0.03)):
        return False
    left_n = sum(1 for ln in body if 0.5 * (ln.x0 + ln.x1) < pw * 0.5)
    right_n = sum(1 for ln in body if 0.5 * (ln.x0 + ln.x1) >= pw * 0.5)
    return left_n >= 1 and right_n >= 1


def split_horizontal_spread_lines(lines: list[LineBox], pw: float) -> tuple[list[LineBox], list[LineBox]]:
    """Split a 2-page horizontal spread into left-page and right-page `LineBox` lists (x shifted by -pw/2)."""
    mid = pw * 0.5
    left: list[LineBox] = []
    right: list[LineBox] = []
    for ln in lines:
        xc = 0.5 * (ln.x0 + ln.x1)
        if xc < mid:
            left.append(ln)
        else:
            right.append(
                LineBox(
                    x0=round(max(0.0, ln.x0 - mid), 1),
                    y0=ln.y0,
                    x1=round(max(0.0, ln.x1 - mid), 1),
                    y1=ln.y1,
                    text=ln.text,
                    conf=ln.conf,
                    block_id=ln.block_id,
                    par_id=ln.par_id,
                    is_italic=ln.is_italic,
                    is_bold=ln.is_bold,
                    font_size=ln.font_size,
                    style_runs=ln.style_runs,
                    color_hex=getattr(ln, "color_hex", "") or "",
                )
            )
    return left, right


def compute_consensus_folio_offset(
    pairs: list[tuple[int, int]],
    *,
    max_abs_offset: int = 120,
) -> int | None:
    """Compute rolling consensus median of `(pdf_page - printed_folio)` with outlier rejection.

    Bounded by sanity ceiling `±max_abs_offset` (default ±30, replacing old hard `<= 2` clamp).
    """
    diffs = [pno - fol for pno, fol in pairs if 1 <= fol <= 2500 and -max_abs_offset <= (pno - fol) <= max_abs_offset]
    if len(diffs) < 3:
        if not diffs:
            return None
        cnt = Counter(diffs)
        val, freq = cnt.most_common(1)[0]
        return val if freq >= 2 else None
    arr = np.array(diffs, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    tol = max(2.0, 2.5 * mad)
    inliers = [int(round(d)) for d in diffs if abs(d - med) <= tol]
    if not inliers:
        return int(round(med))
    cnt = Counter(inliers)
    mode_val, mode_cnt = cnt.most_common(1)[0]
    if mode_cnt >= max(3, int(len(inliers) * 0.35)):
        return mode_val
    return int(round(float(np.median(inliers))))


def detect_column_gutter(lines: list[LineBox], pw: float, ph: float) -> float | None:
    body = [ln for ln in lines if 0.06 * ph < ln.y0 and ln.y1 < 0.94 * ph and len(ln.text.strip()) >= 3]
    if len(body) < 8:
        return None
    narrow = [ln for ln in body if (ln.x1 - ln.x0) < 0.52 * pw]
    if len(narrow) < 8:
        return None
    # Count only lines that sit predominantly on the left or right half (ignoring centered short title/subtitle lines)
    left_narrow = [ln for ln in narrow if ln.x1 <= 0.54 * pw]
    right_narrow = [ln for ln in narrow if ln.x0 >= 0.46 * pw]
    if len(left_narrow) < 4 or len(right_narrow) < 4:
        return None
    bins = np.zeros(100, dtype=np.int32)
    for ln in left_narrow + right_narrow:
        b0 = max(0, min(99, int(ln.x0 / pw * 100)))
        b1 = max(b0 + 1, min(100, int(np.ceil(ln.x1 / pw * 100))))
        bins[b0:b1] += 1
    left = float(bins[10:42].mean())
    right = float(bins[58:90].mean())
    mid = bins[43:57]
    mid_min = int(mid.min())
    if left >= 2.0 and right >= 2.0 and mid_min <= max(1, int(0.15 * min(left, right))):
        gutter_bin = int(43 + np.argmin(mid))
        return (gutter_bin + 0.5) / 100.0 * pw
    return None


def _join_lines_into_paragraphs(
    col_lines: list[LineBox],
    normalizer: SpanishNormalizer,
    pdf_page: int,
    printed_page: int | None,
) -> list[CleanParagraph]:
    if not col_lines:
        return []
    heights_pre = [max(4.0, l.y1 - l.y0) for l in col_lines]
    med_h = float(np.median(heights_pre))
    # Sort by visual line band (~0.35x median height) then strictly left-to-right by x0
    band_h = max(2.5, med_h * 0.35)
    ordered = sorted(col_lines, key=lambda l: (round(l.y0 / band_h), l.x0))
    heights = [max(4.0, l.y1 - l.y0) for l in ordered]
    med_h = float(np.median(heights))
    left_xs = [l.x0 for l in ordered]
    base_left = float(np.percentile(left_xs, 15))
    right_xs = [l.x1 for l in ordered]
    col_right = float(np.percentile(right_xs, 90))
    col_w = max(40.0, col_right - base_left)

    pitches = [
        ordered[i + 1].y0 - ordered[i].y0
        for i in range(len(ordered) - 1)
        if 0.5 * med_h < (ordered[i + 1].y0 - ordered[i].y0) < 3.0 * med_h
    ]
    med_pitch = float(np.median(pitches)) if pitches else med_h * 1.25

    paras: list[CleanParagraph] = []
    cur_text = ""
    cur_boxes: list[LineBox] = []

    def _flush() -> None:
        nonlocal cur_text, cur_boxes
        if cur_text.strip():
            cleaned = normalizer.clean_paragraph(strip_leader_noise(cur_text))
            cleaned, _q_removed = disambiguate_stray_closing_quotes(cleaned)
            if cleaned:
                px0 = round(min(b.x0 for b in cur_boxes), 1) if cur_boxes else None
                py0 = round(min(b.y0 for b in cur_boxes), 1) if cur_boxes else None
                px1 = round(max(b.x1 for b in cur_boxes), 1) if cur_boxes else None
                py1 = round(max(b.y1 for b in cur_boxes), 1) if cur_boxes else None
                alpha_l = [(b, max(1, sum(1 for c in b.text if c.isalpha()))) for b in cur_boxes if any(c.isalpha() for c in b.text)]
                if alpha_l:
                    tot_al = sum(cnt for _b, cnt in alpha_l)
                    p_bold = (sum(cnt for b, cnt in alpha_l if b.is_bold) / tot_al) >= 0.60
                    p_italic = (sum(cnt for b, cnt in alpha_l if b.is_italic) / tot_al) >= 0.60
                else:
                    p_bold = False
                    p_italic = False
                fs_list = [b.font_size for b in cur_boxes if b.font_size > 0]
                p_fs = round(float(np.median(fs_list)), 1) if fs_list else None
                p_col = ""
                _cv = [getattr(b, "color_hex", "") for b in cur_boxes if getattr(b, "color_hex", "")]
                if _cv and len(_cv) >= len(cur_boxes) * 0.55:
                    p_col = Counter(_cv).most_common(1)[0][0]
                p_runs: list[tuple[str, bool, bool]] | None = None
                if any(getattr(b, "style_runs", None) for b in cur_boxes):
                    acc_runs: list[list] = []
                    for b_i, bx in enumerate(cur_boxes):
                        bx_runs = bx.style_runs if getattr(bx, "style_runs", None) else [[bx.text, bx.is_bold, bx.is_italic]]
                        for r_i, rr in enumerate(bx_runs):
                            rt, rb, ri = str(rr[0]), bool(rr[1]), bool(rr[2])
                            if not rt:
                                continue
                            if b_i > 0 and r_i == 0 and acc_runs:
                                prev_t = str(acc_runs[-1][0])
                                if prev_t.endswith("-") and not prev_t.endswith("--") and rt[:1].isalpha():
                                    m_rl = re.search(r"([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+)-$", prev_t)
                                    m_rr = re.match(r"^([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+)", rt)
                                    if m_rl and m_rr and normalizer.can_dehyphenate(m_rl.group(1), m_rr.group(1)):
                                        acc_runs[-1][0] = prev_t[:-1]
                                else:
                                    acc_runs[-1][0] = prev_t + " "
                            if acc_runs and acc_runs[-1][1] == rb and acc_runs[-1][2] == ri:
                                acc_runs[-1][0] = str(acc_runs[-1][0]) + rt
                            else:
                                acc_runs.append([rt, rb, ri])
                    if len({(r[1], r[2]) for r in acc_runs if str(r[0]).strip()}) > 1:
                        norm_runs: list[list] = []
                        for r_txt_raw, rb, ri in acc_runs:
                            raw_s = str(r_txt_raw)
                            lead_sp = " " if raw_s[:1].isspace() else ""
                            trail_sp = " " if raw_s[-1:].isspace() else ""
                            core = normalizer.normalize_line(strip_leader_noise(raw_s))
                            if core:
                                norm_runs.append([f"{lead_sp}{core}{trail_sp}", bool(rb), bool(ri)])
                            elif lead_sp or trail_sp:
                                if norm_runs and not norm_runs[-1][0].endswith(" "):
                                    norm_runs[-1][0] += " "
                        # Clean punctuation / guillemet / footnote-marker spacing across run boundaries
                        _attach_left_re = re.compile(r"^[ \t]*(?:[,.;:!?…»\)]|\[(?:\d{1,4}|\*+)\])")
                        _open_right_re = re.compile(r"[«¿¡\(][ \t]*$")
                        for ri_idx in range(len(norm_runs) - 1):
                            lt_r = norm_runs[ri_idx][0]
                            rt_r = norm_runs[ri_idx + 1][0]
                            if _attach_left_re.match(rt_r):
                                norm_runs[ri_idx][0] = lt_r.rstrip(" \t")
                                norm_runs[ri_idx + 1][0] = rt_r.lstrip(" \t")
                            elif _open_right_re.search(lt_r):
                                norm_runs[ri_idx][0] = lt_r.rstrip(" \t")
                                norm_runs[ri_idx + 1][0] = rt_r.lstrip(" \t")
                            elif lt_r.endswith(" ") and rt_r.startswith(" "):
                                norm_runs[ri_idx + 1][0] = rt_r.lstrip(" ")
                        if norm_runs:
                            norm_runs[0][0] = norm_runs[0][0].lstrip(" \t")
                            norm_runs[-1][0] = norm_runs[-1][0].rstrip(" \t")
                            p_runs = [(str(r[0]), bool(r[1]), bool(r[2])) for r in norm_runs if r[0]]
                paras.append(
                    CleanParagraph(
                        text=cleaned, kind="p", pdf_page=pdf_page, printed_page=printed_page,
                        x0=px0, y0=py0, x1=px1, y1=py1,
                        is_bold=p_bold, is_italic=p_italic, font_size=p_fs,
                        style_runs=p_runs,
                        color_hex=p_col,
                    )
                )
        cur_text = ""
        cur_boxes = []

    prev: LineBox | None = None
    for ln in ordered:
        txt = normalizer.normalize_line(strip_leader_noise(ln.text))
        if not txt:
            continue
        if prev is None:
            cur_text = txt
            cur_boxes = [ln]
            prev = ln
            continue

        dy = ln.y0 - prev.y0
        prev_xc = 0.5 * (prev.x0 + prev.x1)
        ln_xc = 0.5 * (ln.x0 + ln.x1)
        both_centered = (
            (prev.x0 - base_left) > max(20.0, col_w * 0.08)
            and (ln.x0 - base_left) > max(20.0, col_w * 0.08)
            and abs(prev_xc - ln_xc) <= max(20.0, med_h * 1.4)
            and dy <= med_pitch * 1.35
        )
        indented = (not both_centered) and ((ln.x0 - base_left) > max(6.0, med_h * 0.65))
        prev_short = (not both_centered) and ((prev.x1 - base_left) < 0.80 * col_w)
        prev_term = bool(re.search(r"[.!?…»\"”:]\s*$", prev.text.strip()))
        prev_fs_v = float(prev.font_size or 0.0)
        ln_fs_v = float(ln.font_size or 0.0)
        same_large_heading = (
            prev_fs_v >= med_h * 1.25
            and abs(prev_fs_v - ln_fs_v) <= 1.5
            and prev.is_bold == ln.is_bold
            and prev.is_italic == ln.is_italic
            and dy <= prev_fs_v * 1.65
        )
        big_gap = (dy > med_pitch * 1.55) and not same_large_heading
        para_gap = (dy > med_pitch * 1.28) and prev_term and not re.match(r"^[a-záéíóúüñ]", txt)
        prev_col = getattr(prev, "color_hex", "") or ""
        ln_col = getattr(ln, "color_hex", "") or ""
        color_break = bool(prev_col and ln_col and prev_col != ln_col)
        # Never split mid-sentence on bold->regular/mixed when the next line continues lowercase
        # (e.g. `2. Presentación... que se va a` + `tratar: es deseable...`)
        mid_sentence_cont = bool(txt and txt[0].islower() and not prev_term and dy <= med_pitch * 1.45 and not color_break)
        style_break = (not mid_sentence_cont) and (
            (prev.is_bold != ln.is_bold and (prev.is_bold or len(ln.text.strip()) <= 110))
            or (abs(float(ln.font_size or 0) - float(prev.font_size or 0)) >= 3.0 and (prev.font_size or 0) > 0 and (ln.font_size or 0) > 0)
            or color_break
        )

        # Never break mid-word across a soft hyphen (e.g. `me-` + `canismos`) in the same prose column
        soft_hyphen_cont = (
            prev.text.rstrip().endswith("-")
            and not prev.text.rstrip().endswith("--")
            and bool(re.search(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]-$", prev.text.rstrip()))
            and bool(txt)
            and txt[0].islower()
            and dy <= med_pitch * 2.5
        )
        date_line_break = (
            (bool(ln.is_bold) and bool(_DATE_ONLY_HEAD_RE.match(txt)))
            or (bool(prev.is_bold) and bool(_DATE_ONLY_HEAD_RE.match(prev.text.strip())))
        )
        new_para = date_line_break or (
            (not soft_hyphen_cont)
            and (
                big_gap
                or para_gap
                or style_break
                or (indented and (prev_short or prev_term))
                or (prev_short and prev_term and not re.match(r"^[a-záéíóúñ]", txt))
            )
        )

        if new_para:
            _flush()
            cur_text = txt
            cur_boxes = [ln]
        else:
            if cur_text.endswith("-") and not cur_text.endswith("--") and txt and txt[0].isalpha():
                m_left = re.search(r"([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+)-$", cur_text)
                m_right = re.match(r"^([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+)", txt)
                if m_left and m_right and normalizer.can_dehyphenate(m_left.group(1), m_right.group(1)):
                    cur_text = cur_text[:-1] + txt
                else:
                    cur_text = cur_text + txt
            else:
                cur_text = cur_text + " " + txt
            cur_boxes.append(ln)
        prev = ln
    _flush()
    return paras


def _split_column_footnotes(col_lines: list[LineBox], ph: float) -> tuple[list[LineBox], list[LineBox]]:
    if len(col_lines) < 5:
        return col_lines, []
    ordered = sorted(col_lines, key=lambda l: (l.y0, l.x0))
    heights = [max(4.0, l.y1 - l.y0) for l in ordered]
    body_h = float(np.median(heights))
    fs_vals = [x.font_size for x in ordered if x.font_size > 2.0]
    med_fs = float(np.median(fs_vals)) if fs_vals else 0.0
    reliable_fs = len(fs_vals) >= max(3, int(len(ordered) * 0.5)) and (max(fs_vals) - min(fs_vals) >= 0.4)
    gaps = [
        ordered[k].y0 - ordered[k - 1].y1
        for k in range(1, len(ordered))
        if 0.0 <= (ordered[k].y0 - ordered[k - 1].y1) <= body_h * 1.5
    ]
    med_gap = float(np.median(gaps)) if gaps else max(2.0, body_h * 0.25)

    split_idx = None
    for i in range(max(2, int(len(ordered) * 0.48)), len(ordered)):
        ln = ordered[i]
        prev = ordered[i - 1]
        if ln.y0 < 0.62 * ph:
            continue
        gap = ln.y0 - prev.y1
        ln_h = max(4.0, ln.y1 - ln.y0)
        smaller_h = ln_h <= body_h * 0.88
        smaller_fs = reliable_fs and ln.font_size > 2.0 and ln.font_size <= (med_fs * 0.89)
        smaller = smaller_h or smaller_fs
        t_strip = ln.text.strip()
        starts_fn = bool(re.match(r"^[\*\^]?(\d{1,3})[.)]?\s+[A-ZÁÉÍÓÚÑ“\"'(¿¡]", t_strip))
        if starts_fn and (gap > max(body_h * 0.45, med_gap * 1.6) or smaller):
            tail = ordered[i:]
            tail_h = float(np.median([max(4.0, x.y1 - x.y0) for x in tail]))
            if tail_h <= body_h * 0.95:
                split_idx = i
                break

    # Geometric bottom-band rule for UNNUMBERED publisher/editorial notes (e.g. "Originally published in...")
    # Scan bottom-up so a smaller-font blockquote above the note is never swallowed into the note!
    if split_idx is None:
        for i in range(len(ordered) - 1, max(1, len(ordered) - 6), -1):
            ln = ordered[i]
            prev = ordered[i - 1]
            if ln.y0 < 0.72 * ph:
                continue
            gap = ln.y0 - prev.y1
            tail = ordered[i:]
            tail_h = float(np.median([max(4.0, x.y1 - x.y0) for x in tail]))
            body_head_h = float(np.median([max(4.0, x.y1 - x.y0) for x in ordered[:i]]))
            tail_fs_vals = [x.font_size for x in tail if x.font_size > 2.0]
            head_fs_vals = [x.font_size for x in ordered[:i] if x.font_size > 2.0]
            fs_small = (
                bool(tail_fs_vals)
                and bool(head_fs_vals)
                and float(np.median(tail_fs_vals)) <= float(np.median(head_fs_vals)) * 0.85
            )
            h_small = tail_h <= body_head_h * 0.85
            wide_gap = gap >= max(med_gap * 1.8, body_head_h * 0.55)
            t_st = ln.text.strip()
            looks_note = (
                bool(re.match(r"^(?:[A-ZÁÉÍÓÚÜÑ*†‡]|\d{1,3}[.)]?\s*[A-ZÁÉÍÓÚÜÑ])", t_st))
                and not re.match(r"^(?:[IVXLCDM]+\.|CAP[IÍ]TULO|CHAPTER)\b", t_st, re.I)
                and not _CAPTION_LINE_RE.match(t_st)
            )
            if wide_gap and (h_small or fs_small) and looks_note and len(tail) <= 8:
                split_idx = i
                break

    if split_idx is None:
        return ordered, []
    return ordered[:split_idx], ordered[split_idx:]


def _explode_numbered_footnotes(fn_paras: list[CleanParagraph]) -> list[CleanParagraph]:
    """Split consecutive numbered footnotes glued into one paragraph (e.g. `56. ... 57. ...` or `4Cfr. ... 5Cfr. ...`)."""
    out: list[CleanParagraph] = []
    _num_lead_re = re.compile(r"^(\d{1,3})(?:[.)]\s+|\s+|(?=[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{1,}))(.*)$")
    for fp in fn_paras:
        chunks = re.split(
            r"(?<=[.;])\s+(?=\d{1,3}(?:[.)]\s+[A-ZÁÉÍÓÚÜÑ\"“«(]|[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{1,}))",
            fp.text.strip(),
        )
        if len(chunks) <= 1:
            m = _num_lead_re.match(fp.text.strip())
            fp.kind = "footnote"
            fp.footnote_num = m.group(1) if m else None
            fp.text = m.group(2).strip() if m else fp.text
            out.append(fp)
            continue
        for ch in chunks:
            m = _num_lead_re.match(ch.strip())
            out.append(
                CleanParagraph(
                    text=m.group(2).strip() if m else ch.strip(),
                    kind="footnote",
                    pdf_page=fp.pdf_page,
                    printed_page=fp.printed_page,
                    footnote_num=m.group(1) if m else None,
                    x0=fp.x0, y0=fp.y0, x1=fp.x1, y1=fp.y1,
                    is_bold=fp.is_bold, is_italic=fp.is_italic, font_size=fp.font_size,
                )
            )
    return out


def _stitch_two_paragraphs(last: CleanParagraph, first: CleanParagraph, normalizer: SpanishNormalizer) -> bool:
    """Merge `first` into `last` when `last` ends mid-word (soft hyphen) or mid-sentence."""
    if last.kind != "p" or first.kind != "p":
        return False
    lt = last.text.rstrip()
    ft = first.text.lstrip()
    if not lt or not ft:
        return False
    ends_open = not re.search(r"[.!?…\"”»]\s*$", lt)
    starts_cont = ft[0].islower() or lt.endswith("-")
    if not (ends_open and starts_cont):
        return False
    dehyph = False
    if lt.endswith("-") and not lt.endswith("--") and ft[0].isalpha():
        m_l = re.search(r"([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+)-$", lt)
        m_r = re.match(r"^([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+)", ft)
        if m_l and m_r and normalizer.can_dehyphenate(m_l.group(1), m_r.group(1)):
            last.text = lt[:-1] + ft
            dehyph = True
        else:
            last.text = lt + ft
    else:
        last.text = lt + " " + ft
    if last.style_runs or first.style_runs:
        l_runs = list(last.style_runs) if last.style_runs else [(lt, last.is_bold, last.is_italic)]
        f_runs = list(first.style_runs) if first.style_runs else [(ft, first.is_bold, first.is_italic)]
        sep = "" if lt.endswith("-") else " "
        if dehyph and l_runs and l_runs[-1][0].endswith("-"):
            l_runs[-1] = (l_runs[-1][0][:-1], l_runs[-1][1], l_runs[-1][2])
        if sep:
            l_runs[-1] = (l_runs[-1][0] + sep, l_runs[-1][1], l_runs[-1][2])
        for rt, rb, ri in f_runs:
            if l_runs and l_runs[-1][1] == rb and l_runs[-1][2] == ri:
                l_runs[-1] = (l_runs[-1][0] + rt, rb, ri)
            else:
                l_runs.append((rt, rb, ri))
        last.style_runs = l_runs
    return True


def clean_pages_and_infer_offset(
    ocr_pages: dict[int, PageTextResult],
    normalizer: SpanishNormalizer,
    is_two_col_book: bool = False,
) -> tuple[list[CleanedPage], int | None]:
    """Process all OCR pages: strip headers/folios, infer PDF->printed offset, rebuild paragraphs."""
    # Pass 0: detect repeating bottom-margin running footers (works for any book/language!)
    bottom_counts: Counter[str] = Counter()
    for pno in sorted(ocr_pages):
        res = ocr_pages[pno]
        seen_on_page: set[str] = set()
        for ln in res.lines:
            yc = 0.5 * (ln.y0 + ln.y1)
            if res.height > 0 and yc > 0.905 * res.height:
                norm_key = re.sub(r"[\d\s]+", " ", ln.text.strip().lower()).strip()
                if 4 <= len(norm_key) <= 70 and norm_key not in seen_on_page:
                    seen_on_page.add(norm_key)
                    bottom_counts[norm_key] += 1
    repeated_footers = {k for k, v in bottom_counts.items() if v >= 3}

    # Pass 0b: detect repeating top-margin running headers (including Title-Case, mixed-case & masthead badges!)
    top_counts: Counter[str] = Counter()
    top_exact_counts: Counter[str] = Counter()
    for pno in sorted(ocr_pages):
        res = ocr_pages[pno]
        seen_top: set[str] = set()
        seen_exact: set[str] = set()
        for ln in res.lines:
            yc = 0.5 * (ln.y0 + ln.y1)
            if res.height > 0 and yc < 0.102 * res.height:
                raw_t = ln.text.strip()
                norm_top = re.sub(r"[^a-záéíóúüñ\s]+", " ", raw_t.lower())
                norm_top = re.sub(r"\s+", " ", norm_top).strip()
                if 4 <= len(norm_top) <= 180 and norm_top not in seen_top:
                    seen_top.add(norm_top)
                    top_counts[norm_top] += 1
                ex_key = re.sub(r"\s+", " ", raw_t.lower()).strip()
                if 2 <= len(ex_key) <= 180 and ex_key not in seen_exact:
                    seen_exact.add(ex_key)
                    top_exact_counts[ex_key] += 1
    repeated_headers = {k for k, v in top_counts.items() if v >= 3}
    repeated_exact_headers = {k for k, v in top_exact_counts.items() if v >= 3}

    raw_cleaned: list[tuple[PageTextResult, str, int | None, list[LineBox]]] = []
    folio_pairs: list[tuple[int, int]] = []

    for pno in sorted(ocr_pages):
        res = ocr_pages[pno]
        if not res.lines or res.width <= 0:
            raw_cleaned.append((res, "", None, []))
            continue
        # Horizontal 2-page spreads get header/folio stripping per logical half-page
        if is_horizontal_spread(res.lines, res.width, res.height):
            l_half, r_half = split_horizontal_spread_lines(res.lines, res.width)
            half_w = res.width * 0.5
            kept_l: list[LineBox] = []
            kept_r: list[LineBox] = []
            hdr_parts: list[str] = []
            folio: int | None = None
            for side_idx, (h_lines, bucket) in enumerate(((l_half, kept_l), (r_half, kept_r))):
                h_fs = [ln.font_size for ln in h_lines if ln.font_size > 0 and 0.10 * res.height <= 0.5 * (ln.y0 + ln.y1) <= 0.90 * res.height]
                h_med_fs = float(np.median(h_fs)) if h_fs else 0.0
                for ln in h_lines:
                    is_hf, f = _is_header_or_folio_line(ln, half_w, res.height, page_med_fs=h_med_fs)
                    if is_hf:
                        if f is not None and 1 <= f <= 2500 and folio is None:
                            folio = f
                        hdr_parts.append(ln.text.strip())
                    else:
                        if side_idx == 1:
                            bucket.append(LineBox(
                                x0=round(ln.x0 + half_w, 1), y0=ln.y0,
                                x1=round(ln.x1 + half_w, 1), y1=ln.y1,
                                text=ln.text, conf=ln.conf, block_id=ln.block_id, par_id=ln.par_id,
                                is_italic=ln.is_italic, is_bold=ln.is_bold, font_size=ln.font_size,
                                style_runs=ln.style_runs,
                                color_hex=getattr(ln, "color_hex", "") or "",
                            ))
                        else:
                            bucket.append(ln)
            raw_cleaned.append((res, " ".join(hdr_parts), folio, kept_l + kept_r))
            continue

        body_lines: list[LineBox] = []
        hdr_parts = []
        folio = None
        body_fs_vals = [
            ln.font_size for ln in res.lines
            if ln.font_size > 0 and 0.10 * res.height <= 0.5 * (ln.y0 + ln.y1) <= 0.90 * res.height
        ]
        page_med_fs = float(np.median(body_fs_vals)) if body_fs_vals else 0.0
        for ln in res.lines:
            is_hf, f = _is_header_or_folio_line(ln, res.width, res.height, page_med_fs=page_med_fs)
            yc_ln = 0.5 * (ln.y0 + ln.y1)
            if (
                not is_hf
                and not _DATE_ONLY_HEAD_RE.match(ln.text.strip())
                and not _CAPTION_LINE_RE.match(ln.text.strip())
                and (repeated_headers or repeated_exact_headers)
                and res.height > 0
                and yc_ln < 0.102 * res.height
            ):
                ex_k = re.sub(r"\s+", " ", ln.text.strip().lower()).strip()
                nk_t = re.sub(r"\s+", " ", re.sub(r"[^a-záéíóúüñ\s]+", " ", ln.text.strip().lower())).strip()
                # Exact repeating top-band tokens (e.g. journal issue badges `N° 7`) strip regardless of bold/size
                if ex_k in repeated_exact_headers and (yc_ln < 0.065 * res.height or not (ln.is_bold and page_med_fs > 0 and ln.font_size >= page_med_fs * 1.20)):
                    is_hf = True
                    f = _extract_folio_from_line(ln.text)
                elif not (ln.is_bold and page_med_fs > 0 and ln.font_size >= page_med_fs * 1.20) and (
                    nk_t in repeated_headers
                    or (
                        yc_ln < 0.065 * res.height
                        and len(nk_t) >= 12
                        and any(nk_t in rh_k for rh_k in repeated_headers if len(rh_k) >= 40)
                    )
                ):
                    is_hf = True
                    f = _extract_folio_from_line(ln.text)
            if not is_hf and repeated_footers and yc_ln > 0.905 * res.height:
                nk = re.sub(r"[\d\s]+", " ", ln.text.strip().lower()).strip()
                if nk in repeated_footers:
                    is_hf = True
                    f = _extract_folio_from_line(ln.text)
            if is_hf:
                if f is not None and 1 <= f <= 2500 and folio is None:
                    folio = f
                hdr_parts.append(ln.text.strip())
            else:
                body_lines.append(ln)
        if folio is not None:
            folio_pairs.append((pno, folio))
        raw_cleaned.append((res, " ".join(hdr_parts), folio, body_lines))

    offset = compute_consensus_folio_offset(folio_pairs, max_abs_offset=120)

    # Build confident monotonic folio anchors for piecewise printed-page resolution
    # (prevents single-global-offset drift when blank or missing leaves were skipped!)
    anchors: list[tuple[int, int]] = []
    if offset is not None:
        raw_anchors = [
            (res.pdf_page, folio)
            for res, _hdr, folio, _bl in raw_cleaned
            if folio is not None and 1 <= folio <= 2000 and abs((res.pdf_page - folio) - offset) <= 5
        ]
        for apno, afol in raw_anchors:
            if not anchors or (apno > anchors[-1][0] and afol >= anchors[-1][1] and (afol - anchors[-1][1]) <= (apno - anchors[-1][0]) + 3):
                anchors.append((apno, afol))

    cleaned_pages: list[CleanedPage] = []
    for res, hdr, folio, body_lines in raw_cleaned:
        pno = res.pdf_page
        printed = folio
        if offset is not None:
            if printed is not None and 1 <= printed <= 2000 and abs((pno - printed) - offset) <= 4:
                # Verify local consistency against nearest anchor when available
                near = min(anchors, key=lambda a: abs(a[0] - pno)) if anchors else None
                if near is not None and abs((printed - near[1]) - (pno - near[0])) <= 2:
                    pass  # trust true printed folio!
                elif abs((pno - printed) - offset) > 1:
                    inferred = pno - offset
                    if inferred >= 1:
                        printed = inferred
            else:
                # Interpolate from nearest monotonic anchor (handles skipped/blank leaves!)
                prev_a = [a for a in anchors if a[0] <= pno]
                if prev_a:
                    inferred = prev_a[-1][1] + (pno - prev_a[-1][0])
                else:
                    inferred = pno - offset
                if inferred >= 1:
                    printed = inferred

        # Handle facing 2-page horizontal spreads by processing left half then right half cleanly
        def _process_single_page_region(reg_lines: list[LineBox], reg_w: float, reg_h: float, allow_2col: bool) -> tuple[int, list[CleanParagraph], list[CleanParagraph]]:
            gutter_r = detect_column_gutter(reg_lines, reg_w, reg_h) if (allow_2col or len(reg_lines) >= 24) else None
            r_paras: list[CleanParagraph] = []
            r_fns: list[CleanParagraph] = []
            if gutter_r is None:
                c_b, c_f = _split_column_footnotes(reg_lines, reg_h)
                r_paras.extend(_join_lines_into_paragraphs(c_b, normalizer, pno, printed))
                r_fns.extend(_explode_numbered_footnotes(_join_lines_into_paragraphs(c_f, normalizer, pno, printed)))
                return 1, r_paras, r_fns

            med_h = float(np.median([max(4.0, ln.y1 - ln.y0) for ln in reg_lines])) if reg_lines else 12.0
            l_cand = [ln for ln in reg_lines if ln.x1 <= gutter_r + 0.03 * reg_w and (ln.x1 - ln.x0) < 0.52 * reg_w]
            r_cand = [ln for ln in reg_lines if ln.x0 >= gutter_r - 0.03 * reg_w and (ln.x1 - ln.x0) < 0.52 * reg_w]
            paired_ys = sorted(
                min(l.y0, r.y0)
                for l in l_cand
                for r in r_cand
                if abs(l.y0 - r.y0) <= max(2.2 * med_h, 18.0)
            )
            two_col_start_y = paired_ys[0] if paired_ys else 0.0
            # Only pull `top_full` lines when there is a genuine wide/spanning line above the 2-column zone
            # (prevents splitting narrow column-1 lines sitting beside an inset figure, e.g. `me-` / `canismos`!).
            has_wide_above = any(
                (ln.x1 - ln.x0) >= 0.50 * reg_w and ln.x0 < gutter_r < ln.x1
                for ln in reg_lines
                if two_col_start_y > 0 and ln.y1 <= two_col_start_y
            )
            if has_wide_above:
                top_full = [
                    ln for ln in reg_lines
                    if (
                        (two_col_start_y > 0.12 * reg_h and ln.y1 <= two_col_start_y - 0.3 * med_h)
                        or ((ln.x1 - ln.x0) >= 0.42 * reg_w and ln.x0 < gutter_r < ln.x1 and ln.y0 < 0.30 * reg_h)
                    )
                ]
            else:
                top_full = [
                    ln for ln in reg_lines
                    if (ln.x1 - ln.x0) >= 0.46 * reg_w and ln.x0 < gutter_r < ln.x1 and ln.y0 < 0.30 * reg_h
                ]
            top_ids = {id(ln) for ln in top_full}
            rest = [ln for ln in reg_lines if id(ln) not in top_ids]
            top_paras = _join_lines_into_paragraphs(top_full, normalizer, pno, printed) if top_full else []
            left_col = [ln for ln in rest if 0.5 * (ln.x0 + ln.x1) < gutter_r]
            right_col = [ln for ln in rest if 0.5 * (ln.x0 + ln.x1) >= gutter_r]
            col_bodies: list[list[CleanParagraph]] = []
            for col in (left_col, right_col):
                c_body, c_fn = _split_column_footnotes(col, reg_h)
                col_bodies.append(_join_lines_into_paragraphs(c_body, normalizer, pno, printed))
                r_fns.extend(_explode_numbered_footnotes(_join_lines_into_paragraphs(c_fn, normalizer, pno, printed)))
            # Stitch hyphenated top_full -> left_col and left_col -> right_col cleanly
            if top_paras and col_bodies[0]:
                if _stitch_two_paragraphs(top_paras[-1], col_bodies[0][0], normalizer):
                    col_bodies[0].pop(0)
            if col_bodies[0] and col_bodies[1]:
                if _stitch_two_paragraphs(col_bodies[0][-1], col_bodies[1][0], normalizer):
                    col_bodies[1].pop(0)
            r_paras.extend(top_paras)
            r_paras.extend(col_bodies[0])
            r_paras.extend(col_bodies[1])
            return 2, r_paras, r_fns

        if is_horizontal_spread(body_lines, res.width, res.height):
            l_half, r_half = split_horizontal_spread_lines(body_lines, res.width)
            half_w = res.width * 0.5
            _cl, lp, lf = _process_single_page_region(l_half, half_w, res.height, is_two_col_book)
            _cr, rp, rf = _process_single_page_region(r_half, half_w, res.height, is_two_col_book)
            # Restore right-half paragraph x coords only minimally not needed — reading order is strictly L then R
            cols = 2
            all_paras = lp + rp
            all_fns = lf + rf
        else:
            cols, all_paras, all_fns = _process_single_page_region(body_lines, res.width, res.height, is_two_col_book)

        cleaned_pages.append(
            CleanedPage(
                pdf_page=pno,
                printed_page=printed,
                running_header=hdr,
                cols=cols,
                body_paragraphs=all_paras,
                footnotes=all_fns,
            )
        )

    # Promote genuine bold/larger headings to `h2` / `h3` using book-wide body font median
    _dangling_end = {
        "y", "e", "o", "u", "a", "de", "del", "al", "la", "las", "el", "los",
        "un", "una", "en", "con", "sin", "por", "para", "que", "su", "sus",
        "and", "or", "of", "the", "to", "in", "on", "at", "by", "for", "with",
        "et", "ou", "du", "des", "les", "le",
    }
    body_fs_samples = [
        p.font_size
        for cp in cleaned_pages
        for p in cp.body_paragraphs
        if p.font_size and p.font_size > 0 and not p.is_bold and len(p.text) >= 40
    ]
    has_bold_font_signal = bool(body_fs_samples) and any(p.is_bold for cp in cleaned_pages for p in cp.body_paragraphs)
    if has_bold_font_signal:
        med_body_fs = float(np.median(body_fs_samples))
        for cp in cleaned_pages:
            for p in cp.body_paragraphs:
                if p.kind != "p" or not p.is_bold or not p.font_size:
                    continue
                t_st = p.text.strip()
                words_h = t_st.split()
                is_large_display = float(p.font_size) >= med_body_fs * 1.20
                max_h_chars = 200 if is_large_display else 100
                max_h_words = 28 if is_large_display else 12
                if not t_st or len(t_st) > max_h_chars or len(words_h) > max_h_words:
                    continue
                # Reject mid-sentence continuations, URLs, chronology date stamps, fragments, and lead-ins
                if t_st[0].islower() or t_st.lower().startswith(("http://", "https://", "www.")):
                    continue
                if _DATE_ONLY_HEAD_RE.match(t_st):
                    continue
                if t_st.endswith((",", ";", ":", "-", "–", "…", "...", "(")):
                    continue
                if re.search(r"[?!]\s+\S", t_st):
                    continue
                if re.search(r'["”».)]\s*\d{1,3}$', t_st):
                    continue
                if t_st.endswith(".") and len(words_h) >= 7:
                    continue
                last_tok = re.sub(r"^[^A-Za-zÀ-ÿ0-9]+|[^A-Za-zÀ-ÿ0-9]+$", "", words_h[-1]).lower()
                if last_tok in _dangling_end:
                    continue
                if p.font_size >= med_body_fs * 1.15:
                    p.kind = "h2"
                elif p.font_size >= med_body_fs * 0.94:
                    p.kind = "h3"
    else:
        # Scanned/OCR book fallback (where `is_bold` and `font_size` are unavailable):
        # promote clear chapter openers (`h2`) and standalone all-caps subheadings (`h3`).
        for cp in cleaned_pages:
            for p_idx, p in enumerate(cp.body_paragraphs):
                if p.kind != "p":
                    continue
                t_st = p.text.strip()
                words_h = t_st.split()
                if not (3 <= len(t_st) <= 95) or len(words_h) > 12:
                    continue
                if t_st[0].islower() or t_st.lower().startswith(("http://", "https://", "www.")):
                    continue
                if _DATE_ONLY_HEAD_RE.match(t_st) or _CAPTION_LINE_RE.match(t_st):
                    continue
                if t_st.endswith((",", ";", ":", "-", "–", "…", "...", "(")):
                    continue
                if re.search(r"[?!]\s+\S", t_st):
                    continue
                if t_st.endswith(".") and len(words_h) >= 4:
                    continue
                last_tok = re.sub(r"^[^A-Za-zÀ-ÿ0-9]+|[^A-Za-zÀ-ÿ0-9]+$", "", words_h[-1]).lower()
                if last_tok in _dangling_end:
                    continue
                alpha_h = [c for c in t_st if c.isalpha()]
                if len(alpha_h) < 4:
                    continue
                upper_share = sum(1 for c in alpha_h if c.isupper()) / len(alpha_h)
                if _MAJOR_CHAPTER_HEAD_RE.match(t_st) and (p_idx <= 2 or upper_share >= 0.65):
                    p.kind = "h2"
                elif upper_share >= 0.80 and len(words_h) <= 10 and not ROMAN_RE.match(t_st):
                    # Avoid promoting short running-header fragments or table-like digit lines
                    digits_h = sum(1 for c in t_st if c.isdigit())
                    if digits_h <= 2:
                        p.kind = "h3"
    return cleaned_pages, offset


def merge_cross_page_paragraphs(pages: list[CleanedPage], normalizer: SpanishNormalizer) -> list[CleanedPage]:
    """Merge paragraphs split mid-sentence or mid-word across consecutive page boundaries."""
    for i in range(len(pages) - 1):
        p_cur = pages[i]
        p_nxt = pages[i + 1]
        if not p_cur.body_paragraphs or not p_nxt.body_paragraphs:
            continue
        if _stitch_two_paragraphs(p_cur.body_paragraphs[-1], p_nxt.body_paragraphs[0], normalizer):
            p_nxt.body_paragraphs.pop(0)
    return pages
