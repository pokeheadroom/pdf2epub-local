"""End-to-end zero-LLM PDF -> EPUB3 conversion orchestrator (v0.2.0).

Automatically routes each book based on forensic archetype:
- `visual_photo_book` -> Fixed-Layout (FXL) EPUB3 preserving exact even/odd spread parity,
  parallel plate rendering, OCR'd Sumario TOC, cover, metadata, and back-cover blurb.
- `text_reflowable_1col` / `text_reflowable_2col` -> Reflowable EPUB3 with cached
  forensics, background-normalized Tesseract 5 (`spa`) OCR (+ optional RapidOCR hook),
  2-column reading order + cross-column de-hyphenation, footnote isolation, TOC margin
  recovery, alphabetical name-index separation, Spanish dictionary/SymSpell repair,
  dict-hit gated plate captions, upright OSD map rotation, and portable EPUBCheck QA.
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import pytesseract

from .epub_builder import (
    EpubAsset,
    EpubChapter,
    make_synopsis_html,
    make_title_page_html,
    write_epub3,
)
from .forensics import (
    BookForensics,
    inspect_pdf,
    load_forensics_cache,
    save_forensics_cache,
)
from .layout import (
    CleanParagraph,
    clean_pages_and_infer_offset,
    merge_cross_page_paragraphs,
    roman_to_int,
)
from .layout_onnx import (
    ExtractedFigure,
    HybridPageResult,
    can_stitch_panoramic_pair,
    get_optional_layout_engine,
    is_layout_engine_available,
    load_hybrid_cache,
    merge_nested_photo_plate,
    ocr_masked_canvas,
    save_hybrid_cache_line,
    segment_and_ocr_hybrid_page,
    stitch_panoramic_pair,
)
from .normalize import (
    SpanishNormalizer,
    clean_catalog_title,
    is_plausible_caption,
    resolve_accented_name,
    strip_accents,
    strip_leader_noise,
)
from .ocr import LineBox, load_or_run_ocr, ocr_toc_margin_hints
from .pdf_backend import (
    extract_native_page_images,
    extract_page_links,
    extract_pdf_bookmarks,
    extract_pdfminer_lines,
    open_pdf,
)
from .recovery import (
    detect_letter_spacing_anomaly,
    detect_superscript_callouts_in_page,
    escalate_masked_lines_with_rapidocr,
    recover_toc_page_lines,
    resolve_plate_orientation_dual_angle,
    should_escalate_hybrid_page,
)
from .structure import (
    BookMetadata,
    TocEntry,
    extract_metadata_cascade,
    is_alphabetical_name_index_page,
    parse_printed_toc,
)
from .validator import validate_epub
from .vision import (
    detect_orientation_osd,
    estimate_and_deskew,
    normalize_background_gray,
    render_page_rgb,
    save_cover_image,
    save_plate_image,
)


def _esc(s: str) -> str:
    return html.escape(s or "", quote=True)


def _recover_embedded_lines_if_spaced(
    pdf_path: Path,
    doc: Any,
    pno: int,
    emb_lines: list[LineBox],
    figures: list[ExtractedFigure],
    pw_pt: float,
    ph_pt: float,
    normalizer: SpanishNormalizer,
    *,
    is_two_col: bool = False,
) -> tuple[list[LineBox], dict[str, Any] | None]:
    """Guard embedded vector text lines against spaced-letter/duplicate-bigram fragmentation.

    Escalates flagged pages to `pdfminer.six` LAParams extraction, then 240-DPI masked
    Tesseract/RapidOCR consensus if fragmentation persists.
    """
    raw_txt = "\n".join(ln.text for ln in emb_lines)
    anom = detect_letter_spacing_anomaly(raw_txt, normalizer)
    if not anom["flagged"]:
        return emb_lines, None

    before_sample = re.sub(r"\s+", " ", raw_txt)[:120]
    from .bootstrap import record_tool_event

    # Fallback 1: pdfminer.six LAParams line clustering
    try:
        pm_raw = extract_pdfminer_lines(pdf_path, pno - 1)
        pm_lines = [
            LineBox(
                x0=rl.x0, y0=rl.y0, x1=rl.x1, y1=rl.y1, text=rl.text,
                conf=100.0, block_id=rl.block_id, par_id=rl.par_id, font_size=rl.font_size,
            )
            for rl in pm_raw
        ]
        pm_txt = "\n".join(ln.text for ln in pm_lines)
        if pm_lines and not detect_letter_spacing_anomaly(pm_txt, normalizer)["flagged"]:
            ev = {
                "pdf_page": pno,
                "zone": "letter_spacing_anomaly",
                "baseline_score": anom["single_alpha_ratio"],
                "baseline_conf": 100.0,
                "winner_recipe": "pdfminer_laparams",
                "winner_score": detect_letter_spacing_anomaly(pm_txt, normalizer)["single_alpha_ratio"],
                "winner_conf": 100.0,
                "reasons": anom["reasons"],
                "before_sample": before_sample,
                "after_sample": re.sub(r"\s+", " ", pm_txt)[:120],
            }
            record_tool_event("recovery", "warn", "letter_spacing_anomaly", f"p.{pno} repaired via pdfminer_laparams ({', '.join(anom['reasons'])})")
            return pm_lines, ev
    except Exception as exc:
        record_tool_event("recovery", "warn", "pdfminer_fallback_failed", f"p.{pno}: {exc}")

    # Fallback 2: 240-DPI render + mask native figures white + Tesseract (+ RapidOCR consensus)
    rgb240 = render_page_rgb(doc, pno - 1, dpi=240)
    mask_boxes = [fg.bbox_px for fg in figures]
    ocr_lines = ocr_masked_canvas(
        rgb240, mask_boxes, int(round(pw_pt)), int(round(ph_pt)), pw_pt, ph_pt,
        lang="spa", is_narrow_sidebar=is_two_col,
    )
    winner = "ocr_masked_fallback"
    if ocr_lines and should_escalate_hybrid_page(ocr_lines, normalizer):
        gray240 = normalize_background_gray(rgb240, sigma=31.0, suppress_bleed=True, bleed_strength="soft")
        ocr_lines, ro_ev = escalate_masked_lines_with_rapidocr(
            gray240, pw_pt, ph_pt, ocr_lines, normalizer, pdf_page=pno,
        )
        if ro_ev and ro_ev.get("winner_recipe"):
            winner = f"ocr_masked+{ro_ev['winner_recipe']}"

    ocr_txt = "\n".join(ln.text for ln in ocr_lines)
    if ocr_lines and not detect_letter_spacing_anomaly(ocr_txt, normalizer)["flagged"]:
        ev = {
            "pdf_page": pno,
            "zone": "letter_spacing_anomaly",
            "baseline_score": anom["single_alpha_ratio"],
            "baseline_conf": 100.0,
            "winner_recipe": winner,
            "winner_score": detect_letter_spacing_anomaly(ocr_txt, normalizer)["single_alpha_ratio"],
            "winner_conf": round(sum(l.conf for l in ocr_lines) / max(1, len(ocr_lines)), 1),
            "reasons": anom["reasons"],
            "before_sample": before_sample,
            "after_sample": re.sub(r"\s+", " ", ocr_txt)[:120],
        }
        record_tool_event("recovery", "warn", "letter_spacing_anomaly", f"p.{pno} repaired via {winner} ({', '.join(anom['reasons'])})")
        return ocr_lines, ev

    return emb_lines, None


def _worker_render_fxl_plate(args: tuple[str, int, str, int, int, int]) -> int:
    pdf_path, page_idx, out_jpg, max_w, dpi, quality = args
    doc = open_pdf(pdf_path)
    try:
        save_plate_image(doc, page_idx, Path(out_jpg), max_width=max_w, dpi=dpi, jpeg_quality=quality, trim_borders=True)
    finally:
        doc.close()
    return page_idx + 1


def _worker_hybrid_masked_ocr(
    args: tuple[str, int, list[list[float]], int, int, float, float, str, bool]
) -> tuple[int, list[dict[str, Any]]]:
    """Parallel Phase-B worker: render 240 DPI, mask figures white, run Tesseract 5 TSV."""
    os.environ["OMP_THREAD_LIMIT"] = "1"
    pdf_path, pno, used_boxes, ref_w, ref_h, pw_pt, ph_pt, lang, is_narrow = args
    doc = open_pdf(pdf_path)
    try:
        rgb240 = render_page_rgb(doc, pno - 1, dpi=240)
    finally:
        doc.close()
    lines = ocr_masked_canvas(
        rgb240, used_boxes, ref_w, ref_h, pw_pt, ph_pt, lang=lang, is_narrow_side_col=is_narrow
    )
    return pno, [asdict(l) for l in lines]


_WORKER_NORMALIZER: SpanishNormalizer | None = None


def _get_worker_normalizer() -> SpanishNormalizer:
    global _WORKER_NORMALIZER
    if _WORKER_NORMALIZER is None:
        _WORKER_NORMALIZER = SpanishNormalizer(enable_symspell=False)
    return _WORKER_NORMALIZER


def _worker_hybrid_rapidocr_escalate(
    args: tuple[str, int, list[list[int]], int, int, float, float, list[dict[str, Any]]]
) -> tuple[int, list[dict[str, Any]], dict[str, Any] | None]:
    """Parallel Stage-2 RapidOCR + token-level consensus worker (KI-04 / KI-08)."""
    os.environ["OMP_THREAD_LIMIT"] = "1"
    os.environ["PDF2EPUB_ORT_THREADS"] = "1"
    pdf_path, pno, fig_bboxes, lw, lh, pw_pt, ph_pt, line_dicts = args
    lines = [LineBox(**ld) for ld in line_dicts]
    norm = _get_worker_normalizer()
    doc = open_pdf(pdf_path)
    try:
        rgb_esc = render_page_rgb(doc, pno - 1, dpi=220)
    finally:
        doc.close()
    eh, ew = rgb_esc.shape[:2]
    sx_e, sy_e = ew / max(1.0, float(lw)), eh / max(1.0, float(lh))
    masked_esc = rgb_esc.copy()
    for x0, y0, x1, y1 in fig_bboxes:
        masked_esc[
            max(0, int(y0 * sy_e)) : min(eh, int(y1 * sy_e)),
            max(0, int(x0 * sx_e)) : min(ew, int(x1 * sx_e)),
        ] = 255
    win_lines, ev = escalate_masked_lines_with_rapidocr(
        masked_esc, pw_pt, ph_pt, lines, norm, pdf_page=pno
    )
    return pno, [asdict(l) for l in win_lines], ev


def _worker_toc_recover(
    args: tuple[str, int, float, float, list[dict[str, Any]], str]
) -> tuple[int, list[dict[str, Any]], dict[str, Any] | None]:
    """Parallel multi-page TOC 2-stage recovery worker (KI-03 / KI-08)."""
    os.environ["OMP_THREAD_LIMIT"] = "1"
    os.environ["PDF2EPUB_ORT_THREADS"] = "1"
    pdf_path, pno, pw, ph, line_dicts, lang = args
    lines = [LineBox(**ld) for ld in line_dicts]
    norm = _get_worker_normalizer()
    doc = open_pdf(pdf_path)
    try:
        rgb_toc = render_page_rgb(doc, pno - 1, dpi=220)
    finally:
        doc.close()
    win_lns, ev = recover_toc_page_lines(rgb_toc, pw, ph, lines, norm, lang=lang, pdf_page=pno)
    return pno, [asdict(l) for l in win_lns], ev


def _enrich_metadata_from_title_and_colophon(
    meta: BookMetadata,
    title_text: str,
    colophon_text: str,
    forensics: BookForensics,
) -> None:
    """Pure regex/heuristic extraction of publisher, year, edition, city, collection, authors."""
    combined = f"{title_text}\n{colophon_text}"
    title_flat = re.sub(r"\s+", " ", title_text).strip()

    # Edition
    m_ed = re.search(
        r"\b((?:primera|segunda|tercera|cuarta|quinta|vigesimo\w*|\d+[aªº]?\.?)\s+edici[oó]n)\b",
        combined,
        re.I,
    )
    if m_ed and not meta.edition:
        meta.edition = re.sub(r"\s+", " ", m_ed.group(1)).strip().capitalize()
        meta.provenance.append(f"edition parsed from text: '{meta.edition}'")

    # Year
    m_cy = re.search(r"(?:copyright|©|\(c\)|edici[oó]n,?)\s*[^0-9]{0,20}((?:19|20)\d{2})", combined, re.I)
    if m_cy and not meta.year:
        meta.year = m_cy.group(1)
        meta.provenance.append(f"year parsed from copyright/edition line: {meta.year}")
    elif not meta.year:
        yrs = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", combined) if 1900 <= int(y) <= 2030]
        if yrs:
            meta.year = str(max(yrs))
            meta.provenance.append(f"year parsed (latest in colophon/title): {meta.year}")

    # Publisher
    pub_patterns = [
        r"(Editorial\s+Porr[uú]a(?:,\s*S\.?\s*A\.?(?:\s+de\s+C\.?\s*V\.?)?)?)",
        r"(Fondo\s+de\s+Cultura\s+Econ[oó]mica)",
        r"(Fundaci[oó]n\s+Televisa(?:\s*[,y]\s*Lunwerg)?)",
        r"(Lunwerg(?:\s+Editores)?)",
        r"(Editores\s+Mexicanos\s+Unidos(?:,\s*S\.?\s*A\.?)?)",
    ]
    pubs = []
    for pat in pub_patterns:
        m = re.search(pat, combined, re.I)
        if m:
            val = re.sub(r"\s+", " ", m.group(1)).strip()
            if val.lower() not in {p.lower() for p in pubs}:
                pubs.append(val)
    if pubs and not meta.publisher:
        meta.publisher = " / ".join(pubs[:2])
        meta.provenance.append(f"publisher parsed from title/colophon: '{meta.publisher}'")

    # Collection
    m_col = re.search(r'(?:“|"|«)?(SEPAN\s+CUANTOS\s*\.{0,3})(?:”|"|»)?(?:\s*N[úu]m\.?\s*(\d+))?', combined, re.I)
    if m_col and not meta.collection:
        meta.collection = '"Sepan cuantos..."' + (f", núm. {m_col.group(2)}" if m_col.group(2) else "")
    elif re.search(r"vida\s+y\s+pensamiento\s+de\s+m[eé]xico", combined, re.I) and not meta.collection:
        meta.collection = "Vida y pensamiento de México"

    # City
    if re.search(r"\bM[eé]xico,?\s*D\.?\s*F\.?\b|\bCiudad\s+de\s+M[eé]xico\b", combined, re.I) and not meta.city:
        meta.city = "México, D.F."
    elif re.search(r"\bBarcelona\b", combined, re.I) and not meta.city:
        meta.city = "Barcelona"

    # Title typo & catalog-colon normalization (collapsing line breaks on title page!)
    if meta.title:
        meta.title = clean_catalog_title(meta.title)
        title_flat_low = strip_accents(title_flat.lower())
        if "nueva espana" in title_flat_low and "neuva espana" in strip_accents(meta.title.lower()):
            corrected = re.sub(r"\bneuva\s+espana\b", "Nueva España", meta.title, flags=re.I)
            if corrected and corrected[0].islower():
                corrected = corrected[0].upper() + corrected[1:]
            meta.provenance.append(f"Fixed PDF metadata title typo via title page: '{meta.title}' -> '{corrected}'")
            meta.title = corrected
        elif meta.title.islower():
            meta.title = meta.title.capitalize()
        elif meta.title[0].islower():
            meta.title = meta.title[0].upper() + meta.title[1:]

    # Infer missing author from title page
    if not meta.authors:
        tl_lines = [ln.strip() for ln in title_text.splitlines() if ln.strip()]
        for cand in tl_lines[:4]:
            cu = cand.upper()
            if (
                re.match(r"^[A-ZÁÉÍÓÚÜÑ\s.]{8,42}$", cand)
                and not any(k in cu for k in ("HISTORIA", "MÉXICO", "CRÓNICA", "CONQUISTA", "NUEVA ESPAÑA", "EDITORIAL", "FONDO", "INTRODUCCIÓN"))
            ):
                meta.authors.append(cand.title())
                meta.provenance.append(f"author inferred from title page: '{meta.authors[-1]}'")
                break
        m_ed_auth = re.search(r"Edici[oó]n\s+([A-ZÁÉÍÓÚÜÑ ]{5,40}\n[A-ZÁÉÍÓÚÜÑ ]{5,40})", title_text)
        if m_ed_auth and not meta.authors:
            for ln in m_ed_auth.group(1).splitlines():
                nm = ln.strip().title()
                if nm and nm not in meta.authors:
                    meta.authors.append(nm)
            meta.provenance.append(f"authors/editors parsed from title page 'Edición' block: {meta.authors}")

    # Contributors (stop cleanly at newline boundaries)
    m_intro = re.search(r"INTRODUCCI[OÓ]N\s+Y\s+NOTAS\s*\n\s*(?:DE\s*\n?\s*)?([A-ZÁÉÍÓÚÜÑ ]{6,45})", title_text, re.I)
    if not m_intro:
        m_intro = re.search(r"INTRODUCCI[OÓ]N\s+Y\s+NOTAS\s+DE\s+([A-ZÁÉÍÓÚÜÑ ]{6,45})", title_text, re.I)
    if m_intro:
        c = re.sub(r"\s+", " ", m_intro.group(1).splitlines()[0]).strip().title()
        if c and c not in meta.contributors:
            meta.contributors.append(f"Introducción y notas: {c}")
    m_prol = re.search(r"prologada\s+por\s+([A-ZÁÉÍÓÚÜÑa-záéíóúüñ ]{6,40}?)(?:,|\.)", meta.description)
    if m_prol:
        c = m_prol.group(1).strip()
        if c and all(c.lower() not in x.lower() for x in meta.contributors):
            meta.contributors.append(f"Prólogo: {c}")
    m_textos = re.search(r"Textos\s+((?:[^\n]+\n){1,6})", title_text)
    if m_textos:
        for ln in m_textos.group(1).splitlines():
            clean_ln = re.sub(r"\s+", " ", ln).strip()
            if (
                re.match(r"^[A-ZÁÉÍÓÚÜÑ][A-ZÁÉÍÓÚÜÑa-záéíóúüñ\s]{5,35}$", clean_ln)
                and "LUNWERG" not in clean_ln.upper()
                and "TELEVISA" not in clean_ln.upper()
                and "EDITORES" not in clean_ln.upper()
            ):
                nm = clean_ln.title()
                if all(nm.lower() not in x.lower() for x in meta.contributors):
                    meta.contributors.append(f"Texto: {nm}")

    # Upgrade unaccented author names when an accented form is found among contributors
    if meta.authors and meta.contributors:
        meta.authors = [resolve_accented_name(a, meta.contributors) for a in meta.authors]


def _detect_chapter_heading(text: str) -> tuple[bool, str, str | None]:
    t = strip_leader_noise(text).strip()
    if len(t) > 260 or not t:
        return False, "", None
    m = re.match(r"^(CAP[IÍ]TULO\s+(?:PRIMERO|[IVXLCDM]+))\.?\s*(.*)$", t, re.I)
    if m:
        return True, m.group(1).upper(), m.group(2).strip() or None
    m2 = re.match(r"^([IVX]{1,4})\.\s*([“\"'].{8,140})$", t)
    if m2 and roman_to_int(m2.group(1)):
        return True, f"{m2.group(1)}. {m2.group(2).strip()}", None
    if re.match(r"^(INTRODUCCI[OÓ]N|PR[OÓ]LOGO|PRESENTACI[OÓ]N|LAS\s+MANIOBRAS\s+Y\s+LOS\s+ACTOS|ANEXO|BIBLIOGRAF[IÍ]A(?:\s+Y\s+FUENTES(?:\s+DE\s+CONSULTA)?)?|AP[EÉ]NDICE|EP[IÍ]LOGO|NOTAS\s+FINALES)$", t, re.I):
        return True, t.title(), None
    return False, "", None


_SUP_TO_ASCII = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def _link_inline_footnotes(
    text: str,
    pdf_page: int,
    available_labels: set[str],
    linked_keys: set[tuple[int, str]],
) -> str:
    """Escape text and safely link matching inline footnote callouts (ASCII or Unicode superscripts)."""
    if not available_labels:
        return _esc(text)
    out_parts: list[str] = []
    pos = 0
    pat = re.compile(r"(?<=[.,;:»”\"\')*?!a-záéíóúüñA-ZÁÉÍÓÚÜÑ])([⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3}|\d{1,3})(?=[\s.,;:»”\"\')!?]|$)")
    for m in pat.finditer(text):
        raw_lbl = m.group(1)
        lbl = raw_lbl.translate(_SUP_TO_ASCII)
        key = (pdf_page, lbl)
        if lbl in available_labels and key not in linked_keys:
            out_parts.append(_esc(text[pos : m.start()]))
            out_parts.append(
                f'<a class="noteref" id="fnref-{pdf_page}-{_esc(lbl)}" epub:type="noteref" '
                f'href="#fn-{pdf_page}-{_esc(lbl)}"><sup>{_esc(lbl)}</sup></a>'
            )
            linked_keys.add(key)
            pos = m.end()
    out_parts.append(_esc(text[pos:]))
    return "".join(out_parts)


def resolve_toc_chapter_links(
    toc_entries: list[TocEntry],
    emitted_chapters: list[tuple[str, str, list[int]]],
) -> list[str]:
    """Resolve `original_index.xhtml` entries to emitted spine chapter filenames (KI-03).

    Priority order:
    1. Exact `CAPÍTULO N` / Roman numeral match constrained to the monotonic neighborhood
       (never jumping across the book due to an OCR numeral collision or mis-OCR'd TOC page)
    2. Printed-page proximity (`abs(ch_start_pg - toc_pg) <= 3` or `toc_pg in ch_pages`) —
       excluding front-matter `Prólogo`/`Introducción` for `CAPÍTULO` entries, filtering
       out 4-digit year outliers (`> 1200`) from chapter page spans, and enforcing a strict
       monotonic window guard on long chapter lists
    3. Monotonic chapter-number interpolation between resolved `N-1` and `N+1` neighbors
    4. Page-guarded & monotonic-guarded fuzzy title fallback (`token_set_ratio >= 82.0`).
    """
    from rapidfuzz import fuzz

    if not toc_entries or not emitted_chapters:
        return ["" for _ in toc_entries]

    n_ch = len(emitted_chapters)
    is_long_book = n_ch >= 20

    ch_info: list[dict[str, Any]] = []
    for idx, (fn_ch, ch_t, pgs) in enumerate(emitted_chapters):
        # Filter out implausible printed-page outliers (e.g. 4-digit years like 1934)
        valid_pgs = sorted({p for p in pgs if p is not None and 1 <= p <= 1200})

        mc = re.match(r"^CAP[IÍ]TULO\s+(PRIMERO|[IVXLCDM]+)\b", ch_t.strip(), re.I)
        mr = re.match(r"^([IVX]{1,4})\.\s+", ch_t.strip())
        num_val = None
        if mc:
            k = "I" if mc.group(1).upper() == "PRIMERO" else mc.group(1).upper()
            num_val = roman_to_int(k)
        elif mr:
            num_val = roman_to_int(mr.group(1).upper())

        is_front_matter = bool(
            idx == 0 and re.match(r"^(?:pr[oó]logo|introducci[oó]n|inicio|presentaci[oó]n)\b", ch_t.strip(), re.I)
        )
        ch_info.append({
            "idx": idx,
            "filename": fn_ch,
            "title": ch_t,
            "pages": valid_pgs,
            "start_pg": valid_pgs[0] if valid_pgs else None,
            "end_pg": valid_pgs[-1] if valid_pgs else None,
            "num": num_val,
            "is_front_matter": is_front_matter,
        })

    def _entry_num(title: str) -> int | None:
        mt = re.search(r"\bCAP[IÍrR]{1,3}TUL[O0]\s+(PRIMERO|[IVXLCDM]+)\b", title.strip(), re.I)
        if mt:
            k = "I" if mt.group(1).upper() == "PRIMERO" else mt.group(1).upper()
            return roman_to_int(k)
        mr = re.match(r"^([IVX]{1,4})\.\s+", title.strip())
        if mr:
            return roman_to_int(mr.group(1).upper())
        return None

    def _is_capitulo_entry(title: str) -> bool:
        return bool(re.search(r"\bCAP[IÍrR]{1,3}TUL[O0]\b", title.strip(), re.I))

    resolved_idx: list[int | None] = [None] * len(toc_entries)
    last_ch_idx = -1

    # Pass 1: Exact numeral + printed-page proximity with monotonic guard
    for ti, te in enumerate(toc_entries):
        t_num = _entry_num(te.title)
        t_pg = te.printed_page
        is_cap = _is_capitulo_entry(te.title)
        expected_idx = (last_ch_idx + 1) if last_ch_idx >= 0 else ti

        best_c: int | None = None
        # Tier 1: Exact numeral match inside monotonic neighborhood
        if t_num is not None:
            num_cands = [c for c in ch_info if c["num"] == t_num and not (is_cap and c["is_front_matter"])]
            if is_long_book and last_ch_idx >= 0:
                num_cands = [c for c in num_cands if -2 <= (c["idx"] - expected_idx) <= 18]
            elif is_long_book:
                num_cands = [c for c in num_cands if not (abs(t_num - (c["idx"] + 1)) > 20 and (c["idx"] + 1) > 25)]

            if num_cands:
                if t_pg is not None:
                    pg_ok = [
                        c for c in num_cands
                        if c["start_pg"] is None
                        or abs(c["start_pg"] - t_pg) <= 4
                        or (c["start_pg"] <= t_pg <= (c["end_pg"] or c["start_pg"]))
                    ]
                    if pg_ok:
                        best_c = min(
                            pg_ok,
                            key=lambda c: (abs((c["start_pg"] or t_pg) - t_pg), abs(c["idx"] - expected_idx)),
                        )["idx"]
                    elif is_long_book:
                        # Exact numeral right in the local monotonic neighborhood (handles mis-OCR'd toc-pg like 415 on LXVII)
                        local_c = min(num_cands, key=lambda c: abs(c["idx"] - expected_idx))
                        if abs(local_c["idx"] - expected_idx) <= 6:
                            best_c = local_c["idx"]
                else:
                    best_c = min(num_cands, key=lambda c: abs(c["idx"] - expected_idx))["idx"]

        # Tier 2: Printed-page proximity (`abs(ch_start_pg - toc_pg) <= 3` or `toc_pg` in chapter range)
        if best_c is None and t_pg is not None:
            prox_cands: list[tuple[int, int, float, int]] = []
            for c in ch_info:
                if is_cap and c["is_front_matter"]:
                    continue
                if c["start_pg"] is None:
                    continue
                dist = abs(c["start_pg"] - t_pg)
                in_span = c["start_pg"] <= t_pg <= (c["end_pg"] or c["start_pg"])
                if not (dist <= 3 or (in_span and dist <= 5)):
                    continue
                if is_long_book and last_ch_idx >= 0:
                    # Hard monotonic window: a mis-OCR'd toc-pg cannot jump backward >2 or forward >10 chapters
                    if c["idx"] < last_ch_idx - 2 or (c["idx"] - expected_idx) > 10:
                        continue
                sim = float(fuzz.token_set_ratio(te.title.lower(), c["title"].lower()))
                mono_pen = 0 if c["idx"] >= last_ch_idx else 1
                prox_cands.append((mono_pen, dist, -sim, c["idx"]))
            if prox_cands:
                prox_cands.sort()
                best_c = prox_cands[0][3]

        if best_c is not None:
            resolved_idx[ti] = best_c
            if best_c >= last_ch_idx:
                last_ch_idx = best_c

    # Pass 2: Monotonic chapter-number interpolation (if N-1 -> ch_k and N+1 -> ch_{k+2}, then N -> ch_{k+1})
    for ti, te in enumerate(toc_entries):
        if resolved_idx[ti] is not None:
            continue
        t_num = _entry_num(te.title)
        if t_num is None:
            continue
        prev_ci = resolved_idx[ti - 1] if ti > 0 else None
        next_ci = resolved_idx[ti + 1] if ti + 1 < len(toc_entries) else None
        if prev_ci is not None and next_ci is not None and next_ci - prev_ci == 2:
            mid_ci = prev_ci + 1
            mid_c = ch_info[mid_ci]
            if not (_is_capitulo_entry(te.title) and mid_c["is_front_matter"]):
                resolved_idx[ti] = mid_ci

    # Pass 3: Page-guarded & monotonic-guarded fuzzy title fallback
    for ti, te in enumerate(toc_entries):
        if resolved_idx[ti] is not None or len(te.title) < 12:
            continue
        is_cap = _is_capitulo_entry(te.title)
        prev_anchor = next((resolved_idx[j] for j in range(ti - 1, -1, -1) if resolved_idx[j] is not None), None)
        next_anchor = next((resolved_idx[j] for j in range(ti + 1, len(toc_entries)) if resolved_idx[j] is not None), None)
        best_sc, best_ci = 0.0, None
        for c in ch_info:
            if is_cap and c["is_front_matter"]:
                continue
            if is_long_book:
                if prev_anchor is not None and c["idx"] < prev_anchor - 2:
                    continue
                if next_anchor is not None and c["idx"] > next_anchor + 2:
                    continue
            if te.printed_page is not None and c["start_pg"] is not None:
                if abs(c["start_pg"] - te.printed_page) > 6 and not (c["start_pg"] <= te.printed_page <= (c["end_pg"] or c["start_pg"])):
                    continue
            sc = float(fuzz.token_set_ratio(te.title.lower(), c["title"].lower()))
            if sc > best_sc:
                best_sc, best_ci = sc, c["idx"]
        if best_sc >= 82.0 and best_ci is not None:
            resolved_idx[ti] = best_ci

    return [ch_info[ci]["filename"] if ci is not None else "" for ci in resolved_idx]


def compute_inset_anchor_index(
    fig: ExtractedFigure,
    paras: list[CleanParagraph],
    img_w: int,
    img_h: int,
    width_pt: float,
    height_pt: float,
) -> int:
    """Compute exact paragraph insertion index (0..len(paras)) for an inset figure via bbox y-coordinates (KI-05).

    Maps `PP_DOC_LAYOUTV3` figure `[x0, y0, x1, y1]` pixels to PDF points and compares against
    each paragraph's `[y0, y1]` (respecting 2-column reading order when paragraphs carry x-coords).
    Falls back to `max(1, len(paras) // 2)` only when paragraph coordinates are unavailable.
    """
    if not paras:
        return 0
    if img_h <= 0 or height_pt <= 0 or all(p.y0 is None or p.y1 is None for p in paras):
        return max(1, len(paras) // 2)

    sx = width_pt / max(1.0, float(img_w))
    sy = height_pt / max(1.0, float(img_h))
    fx0 = fig.bbox_px[0] * sx
    fy0 = fig.bbox_px[1] * sy
    fx1 = fig.bbox_px[2] * sx
    fy1 = fig.bbox_px[3] * sy
    f_xc = 0.5 * (fx0 + fx1)
    f_yc = 0.5 * (fy0 + fy1)

    # Check if paragraphs are organized into two distinct non-overlapping columns
    mid_x = 0.5 * width_pt
    para_cols = [
        (0 if (p.x0 is not None and p.x1 is not None and 0.5 * (p.x0 + p.x1) < mid_x) else 1)
        for p in paras
    ]
    has_left_narrow = any(
        p.x0 is not None and p.x1 is not None and (p.x1 - p.x0) < 0.58 * width_pt and p.x1 <= mid_x + 18.0
        for p in paras
    )
    has_right_narrow = any(
        p.x0 is not None and p.x1 is not None and (p.x1 - p.x0) < 0.58 * width_pt and p.x0 >= mid_x - 18.0
        for p in paras
    )
    has_two_cols = has_left_narrow and has_right_narrow and (0 in para_cols) and (1 in para_cols)
    fig_col = 0 if f_xc < mid_x else 1

    # If figure sits strictly above the first paragraph in its column, place before it (index 0 for col 0)
    best_after = 0
    for idx, p in enumerate(paras):
        if p.y0 is None or p.y1 is None:
            continue
        p_yc = 0.5 * (p.y0 + p.y1)
        if has_two_cols:
            p_col = para_cols[idx]
            if p_col < fig_col:
                best_after = idx + 1
                continue
            if p_col > fig_col:
                break
        if p_yc <= f_yc or p.y1 <= fy1:
            best_after = idx + 1
        else:
            break
    return max(0, min(len(paras), best_after))


def _render_paragraphs_html(
    paras: list[CleanParagraph],
    footnotes: list[CleanParagraph],
    inserted_plates: list[tuple[str, str]] | None = None,
) -> tuple[str, int]:
    parts: list[str] = []
    if inserted_plates:
        for img_href, cap in inserted_plates:
            parts.append(
                f'    <figure class="plate-figure">\n'
                f'      <img src="{_esc(img_href)}" alt="{_esc(cap)}"/>\n'
                f'      <figcaption class="caption">{_esc(cap)}</figcaption>\n'
                f'    </figure>'
            )
    fn_labels_by_page: dict[int, set[str]] = {}
    for idx, fn in enumerate(footnotes, start=1):
        lbl = fn.footnote_num or str(idx)
        fn_labels_by_page.setdefault(fn.pdf_page, set()).add(lbl)
    linked_keys: set[tuple[int, str]] = set()

    first_after_heading = True
    seen_pbreaks: set[int] = set()
    for cp in paras:
        pb = ""
        eff_pg = cp.printed_page if cp.printed_page is not None else cp.pdf_page
        if eff_pg is not None and eff_pg not in seen_pbreaks:
            seen_pbreaks.add(eff_pg)
            pb = f'<span id="pg_{eff_pg}" epub:type="pagebreak" role="doc-pagebreak" aria-label="Página {eff_pg}"/>'
        if cp.kind == "h1":
            parts.append(f"    <h1>{pb}{_esc(cp.text)}</h1>")
            first_after_heading = True
        elif cp.kind == "h2":
            parts.append(f"    <h2>{pb}{_esc(cp.text)}</h2>")
            first_after_heading = True
        else:
            cls = ' class="first"' if first_after_heading else ""
            rendered_txt = _link_inline_footnotes(cp.text, cp.pdf_page, fn_labels_by_page.get(cp.pdf_page, set()), linked_keys)
            parts.append(f"    <p{cls}>{pb}{rendered_txt}</p>")
            first_after_heading = False

    if footnotes:
        parts.append('    <section class="footnotes" epub:type="footnotes">')
        parts.append("      <h2>Notas</h2>")
        seen_fn_ids: set[str] = set()
        used_back_keys: set[tuple[int, str]] = set()
        for idx, fn in enumerate(footnotes, start=1):
            label = fn.footnote_num or str(idx)
            base_id = f"fn-{fn.pdf_page}-{label}"
            fn_id = base_id
            dup_n = 2
            while fn_id in seen_fn_ids:
                fn_id = f"{base_id}-{dup_n}"
                dup_n += 1
            seen_fn_ids.add(fn_id)
            back = ""
            fn_key = (fn.pdf_page, label)
            if fn_key in linked_keys and fn_key not in used_back_keys:
                used_back_keys.add(fn_key)
                back = f' <a class="fn-back" href="#fnref-{fn.pdf_page}-{_esc(label)}" aria-label="Volver">↩</a>'
            parts.append(
                f'      <aside class="footnote" id="{_esc(fn_id)}" epub:type="footnote">'
                f'<p><strong>{_esc(label)}.</strong> {_esc(fn.text)}{back}</p></aside>'
            )
        parts.append("    </section>")
    return "\n".join(parts), len(linked_keys)


def convert_visual_photo_book(
    pdf_path: Path,
    out_epub: Path,
    work_dir: Path,
    forensics: BookForensics,
    normalizer: SpanishNormalizer,
    max_plate_width: int = 1280,
    jpeg_quality: int = 76,
    workers: int | None = None,
    bleed_strength: str = "soft",
    epubcheck_jar: Path | None = None,
    tessdata_dir: Path | None = None,
) -> dict[str, Any]:
    """Fixed-Layout EPUB3 preserving exact book spread parity + parallel rendering."""
    t0 = time.time()
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    doc = open_pdf(pdf_path)
    try:
        n = len(doc)
        born_dig_frac = sum(1 for p in forensics.pages if p.born_digital_text) / max(1, n)
        key_ocr_mode = "auto" if born_dig_frac >= 0.80 else "always"
        key_pages = sorted({
            i for i in range(n)
            if i < 16 or i >= n - 6 or forensics.pages[i].role in ("toc", "colophon", "back_cover")
        })
        ocr_cache = work_dir / "ocr_key_pages.jsonl"
        ocr_res = load_or_run_ocr(
            pdf_path,
            key_pages,
            ocr_cache,
            normalizer,
            mode=key_ocr_mode,
            dpi=240,
            lang="spa",
            workers=min(workers, 8),
            do_deskew=False,
            bleed_strength=bleed_strength,
            tessdata_dir=tessdata_dir,
        )

        cover_info = save_cover_image(doc, work_dir / "cover.jpg", page_index=0, max_width=1280, jpeg_quality=86)
        cover_bytes = Path(cover_info["path"]).read_bytes()

        front_texts = {p: ocr_res[p].plain_text() for p in sorted(ocr_res) if p <= 16}
        colophon_texts = {
            p: ocr_res[p].plain_text()
            for p in sorted(ocr_res)
            if forensics.pages[p - 1].role == "colophon" or p in (12, n - 5, n - 6)
        }
        back_lines = ocr_res[n].lines if n in ocr_res else []
        meta = extract_metadata_cascade(forensics, doc, back_lines, front_texts, colophon_texts, normalizer)

        title_text = "\n".join(ocr_res[p].plain_text() for p in sorted(ocr_res) if 7 <= p <= 11)
        col_text = "\n".join(colophon_texts.values())
        _enrich_metadata_from_title_and_colophon(meta, title_text, col_text, forensics)

        toc_pages_info: list[tuple[int, list[LineBox], float]] = []
        toc_heights: dict[int, float] = {}
        for p in sorted(ocr_res):
            txt = ocr_res[p].plain_text()
            if p <= 18 and re.search(r"^\s*(?:sumario|[ií]ndice)\b", txt, re.I | re.M) and not is_alphabetical_name_index_page(txt):
                toc_pages_info.append((p, ocr_res[p].lines, ocr_res[p].width))
                toc_heights[p] = ocr_res[p].height

        offset_votes = []
        for i in range(16, min(n - 2, 100)):
            page = doc[i]
            try:
                tp = page.get_textpage()
                try:
                    txt = tp.get_text_range() or ""
                finally:
                    tp.close()
            finally:
                page.close()
            m = re.search(
                r"(?:^|\n)(\d{1,3})\s+(?:M[eé]xico|Introducci[oó]n|Presentaci[oó]n|La\s+Revoluci[oó]n)|(?:^|\n)(\d{1,3})\s*$",
                txt[:200],
            )
            if m:
                f = int(m.group(1) or m.group(2))
                if 1 <= f <= n and -5 <= (i + 1 - f) <= 15:
                    offset_votes.append((i + 1) - f)
        offset = max(set(offset_votes), key=offset_votes.count) if offset_votes else 2

        toc_entries = parse_printed_toc(toc_pages_info, normalizer, offset=offset, page_heights_by_page=toc_heights)

        vp_w = max_plate_width
        vp_h = int(round(forensics.median_height / max(1.0, forensics.median_width) * vp_w))

        img_dir = work_dir / "fxl_pages"
        img_dir.mkdir(parents=True, exist_ok=True)
        render_jobs: list[tuple[str, int, str, int, int, int]] = []
        for i in range(1, n):
            pno = i + 1
            out_jpg = img_dir / f"p{pno:03d}.jpg"
            if not out_jpg.exists():
                render_jobs.append((str(pdf_path), i, str(out_jpg), vp_w, 150, jpeg_quality))

        if render_jobs:
            print(f"  [FXL] Rendering {len(render_jobs)} archival pages in parallel (workers={min(workers, 8)})...", flush=True)
            with ProcessPoolExecutor(max_workers=max(1, min(workers, len(render_jobs)))) as pool:
                futs = [pool.submit(_worker_render_fxl_plate, job) for job in render_jobs]
                done = 0
                for fut in as_completed(futs):
                    fut.result()
                    done += 1
                    if done % 50 == 0 or done == len(render_jobs):
                        print(f"    [FXL] {done}/{len(render_jobs)} rendered", flush=True)

        assets: list[EpubAsset] = [
            EpubAsset(id="cover-img", href="images/cover.jpg", media_type="image/jpeg", data=cover_bytes, properties="cover-image")
        ]
        chapters: list[EpubChapter] = [
            EpubChapter(
                id="p001",
                filename="page_001.xhtml",
                title="Portada",
                body_html=f'    <img src="images/cover.jpg" alt="{_esc(meta.title)} — Portada"/>',
                spread="center",
            )
        ]
        for i in range(1, n):
            pno = i + 1
            out_jpg = img_dir / f"p{pno:03d}.jpg"
            assets.append(EpubAsset(id=f"img-{pno:03d}", href=f"images/p{pno:03d}.jpg", media_type="image/jpeg", data=out_jpg.read_bytes()))
            spread = "center" if pno == n else ("left" if (pno % 2 == 0) else "right")
            alt = f"{meta.title} — Página {pno}"
            if pno == n:
                alt = f"{meta.title} — Contraportada"
            elif forensics.pages[i].role == "ia_boilerplate":
                alt = "Nota de digitalización (Internet Archive)"
            chapters.append(
                EpubChapter(
                    id=f"p{pno:03d}",
                    filename=f"page_{pno:03d}.xhtml",
                    title=f"Página {pno}" if pno != n else "Contraportada",
                    body_html=f'    <img src="images/p{pno:03d}.jpg" alt="{_esc(alt)}"/>',
                    spread=spread,
                )
            )

        nav_entries: list[tuple[str, str, int]] = [("Portada", "page_001.xhtml", 1)]
        seen_targets = {"page_001.xhtml"}
        for te in toc_entries:
            target_p = te.pdf_page if te.pdf_page and 1 <= te.pdf_page <= n else None
            if target_p:
                href = f"page_{target_p:03d}.xhtml"
                nav_entries.append((te.title, href, te.level))
                seen_targets.add(href)
        if f"page_{n:03d}.xhtml" not in seen_targets:
            nav_entries.append(("Contraportada y descripción", f"page_{n:03d}.xhtml", 1))

        body_start_href = next((h for lbl, h, _ in nav_entries if "presentaci" in lbl.lower() or "introducci" in lbl.lower()), "page_013.xhtml")
        toc_href = next((f"page_{p.pdf_page:03d}.xhtml" for p in forensics.pages if p.role == "toc"), "page_013.xhtml")
        landmarks = [
            ("cover", "Portada", "page_001.xhtml"),
            ("toc", "Sumario", toc_href),
            ("bodymatter", "Inicio", body_start_href),
        ]
        page_list = [(str(pno - offset), f"page_{pno:03d}.xhtml") for pno in range(offset + 1, n)]

        epub_info = write_epub3(
            out_epub,
            meta=meta,
            chapters=chapters,
            assets=assets,
            nav_entries=nav_entries,
            landmarks=landmarks,
            page_list=page_list,
            fixed_layout=True,
            viewport=(vp_w, vp_h),
        )
    finally:
        doc.close()

    qa = validate_epub(out_epub, json_out=out_epub.with_suffix(".epubcheck.json"), jar_path=epubcheck_jar)
    elapsed = round(time.time() - t0, 1)
    return {
        "mode": "fixed_layout_photo_book",
        "elapsed_s": elapsed,
        "offset_pdf_minus_printed": offset,
        "cover": cover_info,
        "metadata": asdict(meta),
        "toc_parsed_count": len(toc_entries),
        "toc_parsed": [asdict(t) for t in toc_entries],
        "epub": epub_info,
        "epubcheck": qa,
        "normalizer_stats": dict(normalizer.stats),
    }


def convert_reflowable_book(
    pdf_path: Path,
    out_epub: Path,
    work_dir: Path,
    forensics: BookForensics,
    normalizer: SpanishNormalizer,
    ocr_mode: str = "always",
    dpi: int = 280,
    workers: int | None = None,
    do_dewarp: bool = False,
    bleed_strength: str = "soft",
    epubcheck_jar: Path | None = None,
    tessdata_dir: Path | None = None,
    no_covers: bool = False,
    skip_bg_norm: bool = False,
    skip_photo_plates: bool = False,
) -> dict[str, Any]:
    """Reflowable EPUB3 with cached OCR, 2-col layout, footnotes, margin TOC recovery & upright plates."""
    t0 = time.time()
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    doc = open_pdf(pdf_path)
    try:
        n = len(doc)
        is_two_col = forensics.archetype == "text_reflowable_2col"

        ocr_indices = [
            i for i in range(n)
            if forensics.pages[i].role not in ("blank", "ia_boilerplate")
            and (i == 0 or i == n - 1 or forensics.pages[i].std_gray >= 12.0 or forensics.pages[i].chars >= 40)
        ]
        osd_pages = {
            p.pdf_page for p in forensics.pages
            if p.role in ("illustration_map", "photo_plate") and p.pdf_page not in (1, n)
        }
        print(
            f"  [OCR] Target={len(ocr_indices)}/{n} pages (mode={ocr_mode}, dpi={dpi}, workers={workers}, two_col={is_two_col}, dewarp={do_dewarp})",
            flush=True,
        )

        ocr_cache = work_dir / "ocr_cache.jsonl"
        ocr_pages = load_or_run_ocr(
            pdf_path,
            ocr_indices,
            ocr_cache,
            normalizer,
            mode=ocr_mode,
            dpi=dpi,
            lang="spa",
            workers=workers,
            check_osd_pages=osd_pages,
            do_deskew=True,
            do_dewarp=do_dewarp,
            bleed_strength=bleed_strength,
            tessdata_dir=tessdata_dir,
            skip_bg_norm=skip_bg_norm,
        )

        # Stage-2 RapidOCR Latin PP-OCRv5 + token-level consensus on flagged reflow pages
        reflow_recovery_events: list[dict[str, Any]] = []
        esc_jobs_r: list[tuple[str, int, list[list[int]], int, int, float, float, list[dict[str, Any]]]] = []
        for pno, res_p in sorted(ocr_pages.items()):
            if res_p.source.startswith("ia_embedded") or res_p.source == "rapidocr_onnx" or not res_p.lines:
                continue
            if should_escalate_hybrid_page(res_p.lines, normalizer):
                esc_jobs_r.append((
                    str(pdf_path), pno, [], int(res_p.width) or 1, int(res_p.height) or 1,
                    res_p.width, res_p.height, [asdict(l) for l in res_p.lines],
                ))
        if esc_jobs_r:
            esc_workers_r = max(1, min(workers, 4, len(esc_jobs_r)))
            print(
                f"  [OCR] Stage-2 RapidOCR consensus on {len(esc_jobs_r)} flagged reflow pages (workers={esc_workers_r})...",
                flush=True,
            )
            esc_out_r: list[tuple[int, list[dict[str, Any]], dict[str, Any] | None]] = []
            if esc_workers_r > 1:
                with ProcessPoolExecutor(max_workers=esc_workers_r) as pool:
                    for fut_r in as_completed([pool.submit(_worker_hybrid_rapidocr_escalate, ej) for ej in esc_jobs_r]):
                        esc_out_r.append(fut_r.result())
            else:
                for ej in esc_jobs_r:
                    esc_out_r.append(_worker_hybrid_rapidocr_escalate(ej))
            upgraded_any = False
            for p_e, l_dicts_e, ev_e in sorted(esc_out_r, key=lambda x: x[0]):
                if ev_e is not None:
                    win_l = [LineBox(**ld) for ld in l_dicts_e]
                    ocr_pages[p_e].lines = win_l
                    ocr_pages[p_e].source = str(ev_e.get("winner_recipe", "rapidocr_consensus"))
                    ocr_pages[p_e].score_selected = float(ev_e.get("winner_score", ocr_pages[p_e].score_selected))
                    reflow_recovery_events.append(ev_e)
                    upgraded_any = True
            if upgraded_any:
                # Persist upgraded consensus lines back into ocr_cache.jsonl so GUI Compare matches EPUB!
                with ocr_cache.open("w", encoding="utf-8") as fh_u:
                    for pno_u in sorted(ocr_pages):
                        fh_u.write(json.dumps(asdict(ocr_pages[pno_u]), ensure_ascii=False) + "\n")
            print(f"  [OCR] Stage-2 upgraded {len(reflow_recovery_events)}/{len(esc_jobs_r)} reflow pages", flush=True)

        cover_info = save_cover_image(doc, work_dir / "cover.jpg", page_index=0, max_width=1200, jpeg_quality=88)
        cover_bytes = Path(cover_info["path"]).read_bytes()
        assets: list[EpubAsset] = [
            EpubAsset(id="cover-img", href="images/cover.jpg", media_type="image/jpeg", data=cover_bytes, properties="cover-image")
        ]

        cleaned_pages, offset = clean_pages_and_infer_offset(ocr_pages, normalizer, is_two_col_book=is_two_col)
        print(f"  [Layout] Inferred PDF->printed offset = {offset}", flush=True)

        # Superscript-aware footnote callout recovery (KI-09): only inspects pages with unmatched footnotes
        sup_recovered_pages = 0
        sup_callouts_injected = 0
        for cp in cleaned_pages:
            if not cp.footnotes or cp.pdf_page not in ocr_pages:
                continue
            fn_nums = {fn.footnote_num for fn in cp.footnotes if fn.footnote_num}
            if not fn_nums:
                continue
            body_blob = " ".join(p.text for p in cp.body_paragraphs)
            matched_in_text = {
                m.group(1).translate(_SUP_TO_ASCII)
                for m in re.finditer(r"(?<=[.,;:»”\"\')*?!a-záéíóúüñA-ZÁÉÍÓÚÜÑ])([⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3}|\d{1,3})(?=[\s.,;:»”\"\')!?]|$)", body_blob)
            }
            missing_nums = fn_nums - matched_in_text
            if not missing_nums:
                continue
            res_p = ocr_pages[cp.pdf_page]
            rgb_fn = render_page_rgb(doc, cp.pdf_page - 1, dpi=dpi)
            if skip_bg_norm:
                import cv2 as _cv2

                gray_fn = _cv2.cvtColor(rgb_fn, _cv2.COLOR_RGB2GRAY) if rgb_fn.ndim == 3 else rgb_fn.copy()
            else:
                gray_fn = normalize_background_gray(rgb_fn, sigma=31.0, suppress_bleed=True, bleed_strength=bleed_strength)
            if abs(getattr(res_p, "deskew_angle", 0.0) or 0.0) >= 0.05:
                gray_fn, _ = estimate_and_deskew(gray_fn, max_angle=3.0, step=0.25)
            new_lines, n_inj = detect_superscript_callouts_in_page(
                gray_fn, res_p.lines, res_p.width, res_p.height, missing_nums, lang="spa"
            )
            if n_inj > 0:
                res_p.lines = new_lines
                sup_recovered_pages += 1
                sup_callouts_injected += n_inj
        if sup_callouts_injected > 0:
            cleaned_pages, offset = clean_pages_and_infer_offset(ocr_pages, normalizer, is_two_col_book=is_two_col)
            print(
                f"  [Footnotes] Recovered {sup_callouts_injected} dropped superscript callouts across {sup_recovered_pages} pages",
                flush=True,
            )

        col_pages = {
            p.pdf_page: ocr_pages[p.pdf_page].plain_text()
            for p in forensics.pages
            if p.role == "colophon" and p.pdf_page in ocr_pages
        }
        for pno in list(range(1, min(11, n + 1))) + list(range(max(1, n - 7), n + 1)):
            if pno in ocr_pages and pno not in col_pages:
                t = ocr_pages[pno].plain_text()
                if re.search(r"isbn|derechos|copyright|impreso|termin[oó]|acab[oó]|edici[oó]n", t, re.I):
                    col_pages[pno] = t

        front_texts = {pno: ocr_pages[pno].plain_text() for pno in sorted(ocr_pages) if pno <= 20}
        back_lines = [] if no_covers else (ocr_pages[n].lines if n in ocr_pages else [])
        meta = extract_metadata_cascade(forensics, doc, back_lines, front_texts, col_pages, normalizer)

        title_text = "\n".join(ocr_pages[p].plain_text() for p in range(1, min(10, n + 1)) if p in ocr_pages)
        for pno, ctxt in col_pages.items():
            for m_bad in re.finditer(r"ISBN\s*[:\-]?\s*(97[89][-\s]?\d{1,5}[-\s]?\d{1,7}[-\s]?\d{1,6}[-\s]?\d)", ctxt, re.I):
                raw_d = re.sub(r"\D", "", m_bad.group(1))
                if all(r["isbn"] != raw_d for r in meta.isbn_all):
                    meta.provenance.append(f"Flagged printed ISBN failing GS1 mod-10 checksum on pdf p.{pno}: {m_bad.group(1).strip()}")
        cover_txt = ocr_pages[1].plain_text() if 1 in ocr_pages else ""
        _enrich_metadata_from_title_and_colophon(meta, title_text, "\n".join(col_pages.values()) + "\n" + cover_txt, forensics)

        # Identify Chapter TOC pages and exclude Alphabetical Name Indexes!
        toc_pages_info: list[tuple[int, list[LineBox], float]] = []
        toc_heights: dict[int, float] = {}
        toc_pnos: set[int] = set()
        name_index_pnos: set[int] = set()
        for p in forensics.pages:
            if p.pdf_page in (1, n) or p.pdf_page not in ocr_pages:
                continue
            txt = ocr_pages[p.pdf_page].plain_text()
            if p.role == "name_index" or (p.pdf_page >= n - 80 and is_alphabetical_name_index_page(txt)):
                name_index_pnos.add(p.pdf_page)
                continue
            is_toc_by_text = (p.pdf_page <= 20 or p.pdf_page >= n - 30) and (
                re.search(r"^\s*(?:\d{1,4}\s+)?(?:[ií]ndice(?:\s+de\s+materias|\s+general)?|sumario|contenido)\b", txt[:300], re.I | re.M)
                or (len(re.findall(r"cap[ií]tulo\s+[ivxlcdm]+", txt, re.I)) >= 4 and len(re.findall(r"\.{3,}|…|\b\d{1,3}\s*$", txt, re.M)) >= 3)
            )
            if (is_toc_by_text or p.role == "toc") and len(txt) >= 120:
                toc_pnos.add(p.pdf_page)
                toc_pages_info.append((p.pdf_page, ocr_pages[p.pdf_page].lines, ocr_pages[p.pdf_page].width))
                toc_heights[p.pdf_page] = ocr_pages[p.pdf_page].height

        recovery_events: list[dict[str, Any]] = list(reflow_recovery_events)
        margin_hints: dict[int, dict[str, list[tuple[float, str]]]] = {}
        if 1 <= len(toc_pages_info) <= 3:
            for pno, _lns, _pw in toc_pages_info:
                margin_hints[pno] = ocr_toc_margin_hints(pdf_path, pno - 1, dpi=300, lang="spa")
        elif 4 <= len(toc_pages_info) <= 24:
            toc_rec_cache = work_dir / "toc_recovery_cache.jsonl"
            toc_rec_map: dict[int, dict[str, Any]] = {}
            if toc_rec_cache.exists():
                for raw_ln in toc_rec_cache.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not raw_ln.strip():
                        continue
                    try:
                        rec = json.loads(raw_ln)
                        toc_rec_map[int(rec["pdf_page"])] = rec
                    except Exception:
                        continue
            toc_todo = [(pno, lns, pw) for pno, lns, pw in toc_pages_info if pno not in toc_rec_map]
            fresh_toc_res: dict[int, tuple[list[LineBox], dict[str, Any] | None]] = {}
            if len(toc_todo) >= 2:
                toc_workers = max(1, min(workers, 4, len(toc_todo)))
                toc_jobs = [
                    (str(pdf_path), pno, pw, toc_heights[pno], [asdict(x) for x in lns], "spa")
                    for pno, lns, pw in toc_todo
                ]
                with ProcessPoolExecutor(max_workers=toc_workers) as pool:
                    for pno_r, l_dicts, ev_r in pool.map(_worker_toc_recover, toc_jobs):
                        fresh_toc_res[pno_r] = ([LineBox(**x) for x in l_dicts], ev_r)
            elif len(toc_todo) == 1:
                pno, lns, pw = toc_todo[0]
                rgb_toc = render_page_rgb(doc, pno - 1, dpi=220)
                win_lns, ev = recover_toc_page_lines(
                    rgb_toc, pw, toc_heights[pno], lns, normalizer, lang="spa", pdf_page=pno
                )
                fresh_toc_res[pno] = (win_lns, ev)

            updated_toc_info: list[tuple[int, list[LineBox], float]] = []
            for pno, lns, pw in toc_pages_info:
                if pno in toc_rec_map:
                    rec = toc_rec_map[pno]
                    win_lns = [LineBox(**x) for x in rec["lines"]]
                    updated_toc_info.append((pno, win_lns, pw))
                    if rec.get("event"):
                        recovery_events.append(rec["event"])
                    continue
                win_lns, ev = fresh_toc_res[pno]
                updated_toc_info.append((pno, win_lns, pw))
                if ev:
                    recovery_events.append(ev)
                with toc_rec_cache.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "pdf_page": pno,
                        "lines": [asdict(x) for x in win_lns],
                        "event": ev,
                    }, ensure_ascii=False) + "\n")
            toc_pages_info = updated_toc_info

        toc_entries = parse_printed_toc(
            toc_pages_info,
            normalizer,
            offset=offset,
            margin_hints_by_page=margin_hints,
            page_heights_by_page=toc_heights,
        )
        bookmarks_used = 0
        if not toc_entries:
            bms = extract_pdf_bookmarks(doc)
            if bms:
                toc_entries = [
                    TocEntry(
                        title=bt,
                        printed_page=max(1, bp - offset),
                        pdf_page=bp,
                        level=min(2, bl),
                    )
                    for bl, bt, bp in bms
                    if 1 <= bp <= n
                ]
                bookmarks_used = len(toc_entries)
        print(
            f"  [TOC] Detected {len(toc_pnos)} chapter-TOC pages (excluded {len(name_index_pnos)} name-index pages) -> {len(toc_entries)} entries"
            + (f" (from PDF bookmarks: {bookmarks_used})" if bookmarks_used else ""),
            flush=True,
        )

        # Preserve illustration/map/photo plates using dual-angle 90/270 caption scoring (fixes KI-01!)
        plate_assets_by_pdf_page: dict[int, tuple[str, str]] = {}
        if not skip_photo_plates:
            for p in forensics.pages:
                if p.role in ("illustration_map", "photo_plate") and p.pdf_page not in (1, n):
                    if p.photo_score < 0.18 and p.chars < 20:
                        continue
                    rgb_tmp = render_page_rgb(doc, p.pdf_page - 1, dpi=180)
                    osd_rot = detect_orientation_osd(normalize_background_gray(rgb_tmp), tessdata_dir=tessdata_dir)
                    rot, recovered_cap = resolve_plate_orientation_dual_angle(rgb_tmp, osd_rot, normalizer, lang="spa")
                    plate_jpg = work_dir / f"plate_p{p.pdf_page:03d}.jpg"
                    save_plate_image(doc, p.pdf_page - 1, plate_jpg, max_width=1400, dpi=200, jpeg_quality=85, rotate_cw=rot, trim_borders=True)
                    href = f"images/plate_{p.pdf_page:03d}.jpg"
                    assets.append(EpubAsset(id=f"plate-{p.pdf_page:03d}", href=href, media_type="image/jpeg", data=plate_jpg.read_bytes()))

                    raw_cap = recovered_cap
                    if not raw_cap and rot == 0 and p.pdf_page in ocr_pages:
                        raw_cap = re.sub(r"\s+", " ", ocr_pages[p.pdf_page].plain_text()).strip()[:160]

                    if is_plausible_caption(raw_cap, normalizer, min_dict_hit=0.55):
                        cap = raw_cap
                    else:
                        cap = f"Lámina / mapa (p. {p.pdf_page})"
                    plate_assets_by_pdf_page[p.pdf_page] = (href, cap)

        skip_roles = {"cover", "back_cover", "ia_boilerplate", "blank", "colophon"}
        p1_has_body_reflow = bool(
            forensics.pages
            and forensics.pages[0].born_digital_text
            and forensics.pages[0].chars >= 300
            and forensics.pages[0].photo_score < 0.25
        )
        is_short_or_article_reflow = bool(no_covers or p1_has_body_reflow or n <= 40)
        first_body_pno = 1
        if not is_short_or_article_reflow:
            min_scan_pno = 2
            if skip_photo_plates:
                for p in forensics.pages:
                    if p.pdf_page >= min_scan_pno and p.role not in skip_roles and p.pdf_page not in toc_pnos:
                        first_body_pno = p.pdf_page
                        break
            else:
                for p in forensics.pages:
                    if p.pdf_page >= min_scan_pno and p.role in ("body_1col", "body_2col") and p.pdf_page not in toc_pnos:
                        first_body_pno = p.pdf_page
                        break
        has_endnote_last_reflow = bool(
            forensics.pages
            and forensics.pages[-1].born_digital_text
            and forensics.pages[-1].chars >= 60
            and forensics.pages[-1].photo_score < 0.14
            and forensics.pages[-1].role != "back_cover"
        )
        last_body_pno = n if (has_endnote_last_reflow or no_covers) else (n - 1)
        for pno in range(n - 1, max(1, n - 10), -1):
            if pno in toc_pnos or pno in name_index_pnos:
                last_body_pno = pno - 1
                continue
            if forensics.pages[pno - 1].role in ("blank", "colophon"):
                last_body_pno = pno - 1
                continue
            if pno in ocr_pages and re.search(r"sepan\s+cuantos|av\.\s*rep[uú]blica\s+argentina|impreso\s+en\s+m[eé]xico|ejemplares", ocr_pages[pno].plain_text(), re.I):
                last_body_pno = pno - 1
                continue
            break

        body_pages = [
            cp for cp in cleaned_pages
            if first_body_pno <= cp.pdf_page <= last_body_pno
            and cp.pdf_page not in toc_pnos
            and cp.pdf_page not in name_index_pnos
            and (
                forensics.pages[cp.pdf_page - 1].role not in skip_roles
                or (cp.pdf_page == 1 and (no_covers or p1_has_body_reflow))
                or (cp.pdf_page == n and (no_covers or has_endnote_last_reflow))
            )
            and cp.pdf_page not in plate_assets_by_pdf_page
        ]
        body_pages = merge_cross_page_paragraphs(body_pages, normalizer)

        toc_by_pdf_page: dict[int, TocEntry] = {}
        for te in toc_entries:
            # Guard against front-matter Roman numerals misread as Arabic (e.g. `INTRODUCCIÓN VII` -> body p.7!)
            if te.printed_page is not None and te.printed_page <= 15 and re.match(r"^(?:introducci|pr[oó]logo|presentaci)", te.title.strip(), re.I):
                continue
            if te.pdf_page and te.pdf_page not in toc_by_pdf_page:
                toc_by_pdf_page[te.pdf_page] = te

        def _match_toc_entry_for_para(text_val: str, pdf_pno: int, used_titles: set[str]) -> TocEntry | None:
            cand = strip_leader_noise(text_val).strip()
            if not cand or len(cand) > 130 or not toc_entries:
                return None
            from rapidfuzz import fuzz as _rf_fuzz

            c_low = strip_accents(cand.lower())
            best_te: TocEntry | None = None
            best_sc = 0.0
            for te in toc_entries:
                if te.title in used_titles:
                    continue
                if te.pdf_page and abs(te.pdf_page - pdf_pno) > 4:
                    continue
                t_low = strip_accents(te.title.lower())
                if len(t_low) < 4:
                    continue
                sc = float(_rf_fuzz.token_set_ratio(c_low, t_low))
                if sc >= 76.0 and sc > best_sc and len(c_low) <= max(len(t_low) * 2.1, len(t_low) + 25):
                    best_sc = sc
                    best_te = te
            return best_te

        chapters: list[EpubChapter] = [
            EpubChapter(
                id="cover",
                filename="cover.xhtml",
                title="Portada",
                body_html=f'    <div class="cover-page"><img src="images/cover.jpg" alt="{_esc(meta.title)} — Portada"/></div>',
            ),
            EpubChapter(
                id="titlepage",
                filename="title.xhtml",
                title="Portadilla",
                body_html=make_title_page_html(meta),
            ),
            EpubChapter(
                id="synopsis",
                filename="synopsis.xhtml",
                title="Descripción de la obra",
                body_html=make_synopsis_html(meta),
            ),
        ]
        if col_pages:
            col_html_parts = ['    <section class="colophon"><h1>Datos de la edición</h1>']
            for pno in sorted(col_pages):
                for ln in col_pages[pno].splitlines():
                    t = normalizer.normalize_line(ln)
                    if len(t) >= 3:
                        col_html_parts.append(f"      <p>{_esc(t)}</p>")
            col_html_parts.append("    </section>")
            chapters.append(EpubChapter(id="colophon", filename="colophon.xhtml", title="Datos de la edición", body_html="\n".join(col_html_parts), in_toc=False))

        sec_list: list[dict[str, Any]] = []
        cur_sec: dict[str, Any] = {
            "title": "Inicio",
            "paras": [],
            "footnotes": [],
            "plates": [],
            "printed_pages": [],
            "pdf_pages": [],
        }

        def _flush_sec() -> None:
            if cur_sec["paras"] or cur_sec["plates"]:
                sec_list.append(dict(cur_sec))

        used_toc_split_titles: set[str] = set()
        seen_ch_heading_norms: set[str] = set()
        for cp in body_pages:
            te_here = toc_by_pdf_page.get(cp.pdf_page)
            forced_split = False
            if te_here and cur_sec["paras"] and cp.pdf_page not in cur_sec["pdf_pages"]:
                first_is_h = bool(cp.body_paragraphs and _detect_chapter_heading(cp.body_paragraphs[0].text)[0])
                if not first_is_h and te_here.level == 1 and len(cur_sec["pdf_pages"]) >= 2:
                    _flush_sec()
                    cur_sec = {
                        "title": te_here.title,
                        "paras": [CleanParagraph(text=te_here.title, kind="h1", pdf_page=cp.pdf_page, printed_page=cp.printed_page)],
                        "footnotes": [],
                        "plates": [],
                        "printed_pages": [],
                        "pdf_pages": [],
                    }
                    used_toc_split_titles.add(te_here.title)
                    forced_split = True

            for para in cp.body_paragraphs:
                is_h, h_main, h_sub = _detect_chapter_heading(para.text)
                if not is_h and not forced_split and len(cur_sec["pdf_pages"]) >= 2:
                    te_m = _match_toc_entry_for_para(para.text, cp.pdf_page, used_toc_split_titles)
                    if te_m is not None:
                        is_h = True
                        h_main = te_m.title
                        h_sub = None
                        used_toc_split_titles.add(te_m.title)
                if is_h and not forced_split:
                    h_norm_k = re.sub(r"[^a-z0-9]+", " ", strip_accents(h_main.lower())).strip()
                    # Avoid splitting again on a repeating unstripped running header like `Anexo` or `Bibliografía`
                    if h_norm_k in seen_ch_heading_norms and len(cur_sec["pdf_pages"]) < 6:
                        cur_sec["paras"].append(para)
                        continue
                    seen_ch_heading_norms.add(h_norm_k)
                    _flush_sec()
                    full_t = f"{h_main}. {h_sub}" if h_sub else h_main
                    h_paras = [CleanParagraph(text=h_main, kind="h1", pdf_page=cp.pdf_page, printed_page=cp.printed_page)]
                    if h_sub:
                        h_paras.append(CleanParagraph(text=h_sub, kind="h2", pdf_page=cp.pdf_page, printed_page=cp.printed_page))
                    cur_sec = {"title": full_t, "paras": h_paras, "footnotes": [], "plates": [], "printed_pages": [], "pdf_pages": []}
                else:
                    cur_sec["paras"].append(para)
            cur_sec["footnotes"].extend(cp.footnotes)
            eff_cp_pg = cp.printed_page if cp.printed_page is not None else cp.pdf_page
            if eff_cp_pg is not None:
                cur_sec["printed_pages"].append(eff_cp_pg)
            cur_sec["pdf_pages"].append(cp.pdf_page)
        _flush_sec()

        if sec_list and sec_list[0]["title"] == "Inicio":
            sec_list[0]["title"] = "Prólogo / Introducción"
            sec_list[0]["paras"].insert(0, CleanParagraph(text="Prólogo / Introducción", kind="h1"))

        plate_ch_href = None
        if plate_assets_by_pdf_page:
            pl_html = ['    <section class="plates"><h1>Mapas e ilustraciones</h1>']
            for ppno in sorted(plate_assets_by_pdf_page):
                href, cap = plate_assets_by_pdf_page[ppno]
                pl_html.append(f'      <figure class="plate-figure"><img src="{_esc(href)}" alt="{_esc(cap)}"/><figcaption class="caption">{_esc(cap)}</figcaption></figure>')
            pl_html.append("    </section>")
            plate_ch_href = "plates.xhtml"
            chapters.append(EpubChapter(id="plates", filename=plate_ch_href, title="Mapas e ilustraciones", body_html="\n".join(pl_html)))

        page_list: list[tuple[str, str]] = []
        nav_entries: list[tuple[str, str, int]] = [
            ("Portada", "cover.xhtml", 1),
            ("Descripción de la obra", "synopsis.xhtml", 1),
        ]
        if plate_ch_href:
            nav_entries.append(("Mapas e ilustraciones", plate_ch_href, 1))

        merged_secs: list[dict[str, Any]] = []
        for s in sec_list:
            body_chars = sum(len(p.text) for p in s["paras"] if p.kind == "p")
            if merged_secs and body_chars < 120 and len(merged_secs[-1]["paras"]) < 35:
                merged_secs[-1]["paras"].extend(s["paras"])
                merged_secs[-1]["footnotes"].extend(s["footnotes"])
                merged_secs[-1]["printed_pages"].extend(s["printed_pages"])
            else:
                merged_secs.append(s)

        seen_pl: set[int] = set()
        footnote_links_created = 0
        emitted_chapters_meta: list[tuple[str, str, list[int]]] = []
        for idx, s in enumerate(merged_secs, start=1):
            fname = f"ch_{idx:03d}.xhtml"
            cid = f"ch-{idx:03d}"
            body_html, n_fn_links = _render_paragraphs_html(s["paras"], s["footnotes"], s.get("plates"))
            footnote_links_created += n_fn_links
            chapters.append(EpubChapter(id=cid, filename=fname, title=s["title"], body_html=body_html))
            emitted_chapters_meta.append((fname, s["title"], list(s["printed_pages"])))
            nav_entries.append((strip_leader_noise(s["title"])[:120], fname, 1))
            for pg in s["printed_pages"]:
                if pg not in seen_pl and f'id="pg_{pg}"' in body_html:
                    seen_pl.add(pg)
                    page_list.append((str(pg), f"{fname}#pg_{pg}"))

        toc_landmark_href = "synopsis.xhtml"
        toc_links_created = 0
        if toc_entries:
            resolved_hrefs = resolve_toc_chapter_links(toc_entries, emitted_chapters_meta)
            orig_toc_html = ['    <section><h1>Índice original de la edición</h1><ul class="toc-list">']
            for te, target_href in zip(toc_entries, resolved_hrefs):
                cls = ' class="lvl2"' if te.level == 2 else ""
                pg_str = f'<span class="toc-pg">{te.printed_page}</span>' if te.printed_page else ""
                if target_href:
                    toc_links_created += 1
                    orig_toc_html.append(f'      <li{cls}><a href="{_esc(target_href)}">{_esc(te.title)}</a>{pg_str}</li>')
                else:
                    orig_toc_html.append(f'      <li{cls}>{_esc(te.title)}{pg_str}</li>')
            orig_toc_html.append("    </ul></section>")
            chapters.append(EpubChapter(id="orig-toc", filename="original_index.xhtml", title="Índice original", body_html="\n".join(orig_toc_html)))
            nav_entries.append(("Índice original", "original_index.xhtml", 1))
            toc_landmark_href = "original_index.xhtml"

        if meta.description and not no_covers:
            bc_html = make_synopsis_html(meta) + f'\n    <p class="back-note">Generado localmente sin LLM (pdf2epub-local). Origen: {_esc(meta.archive_url or pdf_path.name)}.</p>'
            chapters.append(EpubChapter(id="backnote", filename="back_cover_info.xhtml", title="Contraportada", body_html=bc_html))
            nav_entries.append(("Contraportada", "back_cover_info.xhtml", 1))

        first_body_href = "ch_001.xhtml" if merged_secs else "synopsis.xhtml"
        landmarks = [
            ("cover", "Portada", "cover.xhtml"),
            ("toc", "Índice", toc_landmark_href),
            ("bodymatter", "Texto", first_body_href),
        ]

        epub_info = write_epub3(
            out_epub,
            meta=meta,
            chapters=chapters,
            assets=assets,
            nav_entries=nav_entries,
            landmarks=landmarks,
            page_list=page_list,
            fixed_layout=False,
        )
    finally:
        doc.close()

    qa = validate_epub(out_epub, json_out=out_epub.with_suffix(".epubcheck.json"), jar_path=epubcheck_jar)
    elapsed = round(time.time() - t0, 1)

    both = [r for r in ocr_pages.values() if r.score_tesseract is not None]
    emb_avg = round(sum(r.score_embedded for r in both) / max(1, len(both)), 4) if both else 0.0
    tess_avg = round(sum(r.score_tesseract for r in both if r.score_tesseract is not None) / max(1, len(both)), 4) if both else 0.0
    total_fn = sum(len(s["footnotes"]) for s in merged_secs)
    total_words = sum(len(p.text.split()) for s in merged_secs for p in s["paras"])

    return {
        "mode": "reflowable",
        "elapsed_s": elapsed,
        "offset_pdf_minus_printed": offset,
        "ocr_pages_total": len(ocr_pages),
        "ocr_source_counts": {k: sum(1 for r in ocr_pages.values() if r.source == k) for k in set(r.source for r in ocr_pages.values())},
        "ocr_avg_score_embedded": emb_avg,
        "ocr_avg_score_tesseract": tess_avg,
        "ocr_score_gain": round(tess_avg - emb_avg, 4),
        "footnotes_isolated": total_fn,
        "footnote_links_created": footnote_links_created,
        "toc_links_created": toc_links_created,
        "recovery_events_count": len(recovery_events),
        "recovery_events": recovery_events[:50],
        "plates_preserved": len(plate_assets_by_pdf_page),
        "name_index_pages_excluded": len(name_index_pnos),
        "total_body_words": total_words,
        "cover": cover_info,
        "metadata": asdict(meta),
        "toc_parsed_count": len(toc_entries),
        "epub": epub_info,
        "epubcheck": qa,
        "normalizer_stats": dict(normalizer.stats),
    }


def convert_hybrid_illustrated_book(
    pdf_path: Path,
    out_epub: Path,
    work_dir: Path,
    forensics: BookForensics,
    normalizer: SpanishNormalizer,
    max_page_width: int = 1280,
    jpeg_quality: int = 82,
    workers: int | None = None,
    bleed_strength: str = "soft",
    epubcheck_jar: Path | None = None,
    tessdata_dir: Path | None = None,
    no_covers: bool = False,
) -> dict[str, Any]:
    """Reflowable EPUB3 for illustrated/photography books using image-masked layout separation.

    Text-heavy essay pages reflow cleanly (preserving 2-column reading order); mixed pages
    separate photographs (with framed-ad border expansion and nested newspaper-plate merging)
    into cropped figures placed cleanly after their accompanying prose with a `[Figura N]`
    reference marker. Facing panoramic photo spreads are stitched automatically.
    """
    t0 = time.time()
    layout_engine = get_optional_layout_engine()
    if layout_engine is None:
        raise RuntimeError(
            "Hybrid mode requires optional `rapid-layout` + `onnxruntime` "
            "(install with: pip install 'pdf2epub-local[layout]')."
        )
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 4) - 2))

    doc = open_pdf(pdf_path)
    try:
        n = len(doc)
        born_dig_frac = sum(1 for p in forensics.pages if p.born_digital_text) / max(1, n)
        key_ocr_mode = "auto" if born_dig_frac >= 0.80 else "always"
        key_pages = sorted({
            i for i in range(n)
            if i < 16 or i >= n - 6 or forensics.pages[i].role in ("toc", "colophon", "back_cover")
        })
        ocr_cache = work_dir / "ocr_key_pages.jsonl"
        ocr_res = load_or_run_ocr(
            pdf_path,
            key_pages,
            ocr_cache,
            normalizer,
            mode=key_ocr_mode,
            dpi=240,
            lang="spa",
            workers=min(workers, 8),
            do_deskew=False,
            bleed_strength=bleed_strength,
            tessdata_dir=tessdata_dir,
        )

        cover_info = save_cover_image(doc, work_dir / "cover.jpg", page_index=0, max_width=1280, jpeg_quality=86)
        cover_bytes = Path(cover_info["path"]).read_bytes()

        front_texts = {p: ocr_res[p].plain_text() for p in sorted(ocr_res) if p <= 16}
        colophon_texts = {
            p: ocr_res[p].plain_text()
            for p in sorted(ocr_res)
            if forensics.pages[p - 1].role == "colophon" or p in (12, n - 5, n - 6)
        }
        back_lines = ocr_res[n].lines if n in ocr_res else []
        meta = extract_metadata_cascade(forensics, doc, back_lines, front_texts, colophon_texts, normalizer)
        title_text = "\n".join(ocr_res[p].plain_text() for p in sorted(ocr_res) if 7 <= p <= 11)
        _enrich_metadata_from_title_and_colophon(meta, title_text, "\n".join(colophon_texts.values()), forensics)

        toc_pages_info: list[tuple[int, list[LineBox], float]] = []
        toc_heights: dict[int, float] = {}
        toc_pnos: set[int] = set()
        for p in sorted(ocr_res):
            txt = ocr_res[p].plain_text()
            if p <= 18 and re.search(r"^\s*(?:sumario|[ií]ndice)\b", txt, re.I | re.M) and not is_alphabetical_name_index_page(txt):
                toc_pnos.add(p)
                toc_pages_info.append((p, ocr_res[p].lines, ocr_res[p].width))
                toc_heights[p] = ocr_res[p].height

        offset_votes = []
        for i in range(16, min(n - 2, 100)):
            page = doc[i]
            try:
                tp = page.get_textpage()
                try:
                    txt = tp.get_text_range() or ""
                finally:
                    tp.close()
            finally:
                page.close()
            m = re.search(
                r"(?:^|\n)(\d{1,3})\s+(?:M[eé]xico|Introducci[oó]n|Presentaci[oó]n|La\s+Revoluci[oó]n)|(?:^|\n)(\d{1,3})\s*$",
                txt[:200],
            )
            if m:
                f = int(m.group(1) or m.group(2))
                if 1 <= f <= n and -5 <= (i + 1 - f) <= 15:
                    offset_votes.append((i + 1) - f)
        is_two_col_book = forensics.archetype == "text_reflowable_2col"
        p1_has_body = bool(
            forensics.pages
            and forensics.pages[0].born_digital_text
            and forensics.pages[0].chars >= 300
            and forensics.pages[0].photo_score < 0.25
        )
        is_text_article = bool(
            no_covers
            or p1_has_body
            or (forensics.archetype in ("text_reflowable_1col", "text_reflowable_2col") and born_dig_frac >= 0.80)
        )
        offset = max(set(offset_votes), key=offset_votes.count) if offset_votes else (0 if is_text_article else 2)
        toc_entries = parse_printed_toc(toc_pages_info, normalizer, offset=offset, page_heights_by_page=toc_heights)
        bookmarks_used = 0
        if not toc_entries:
            bms = extract_pdf_bookmarks(doc)
            if bms:
                toc_entries = [
                    TocEntry(
                        title=bt,
                        printed_page=max(1, bp - offset),
                        pdf_page=bp,
                        level=min(2, bl),
                    )
                    for bl, bt, bp in bms
                    if 1 <= bp <= n
                ]
                bookmarks_used = len(toc_entries)
                if bookmarks_used:
                    print(f"  [TOC] Using {bookmarks_used} embedded PDF bookmarks as chapters", flush=True)

        # Phase A: fast layout detection (or lossless native XObject extraction on `native_separated` pages!)
        # Phase B: parallel 240-DPI masked Tesseract 5 OCR (KI-08!)
        fig_dir = work_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        hybrid_cache_path = work_dir / "hybrid_cache.jsonl"
        hybrid_pages = load_hybrid_cache(hybrid_cache_path)
        recovery_events: list[dict[str, Any]] = []
        native_extracted_pages = 0

        skip_roles = {"cover", "back_cover", "ia_boilerplate", "blank", "colophon"}
        has_endnote_last = bool(
            forensics.pages
            and forensics.pages[-1].born_digital_text
            and forensics.pages[-1].chars >= 60
            and forensics.pages[-1].photo_score < 0.14
        )
        if is_text_article:
            target_pnos = [
                p.pdf_page
                for p in forensics.pages
                if p.pdf_page not in toc_pnos
                and (
                    p.role not in skip_roles
                    or (p.pdf_page == 1 and (no_covers or p1_has_body))
                    or (p.pdf_page == n and (no_covers or has_endnote_last or p.chars >= 60))
                )
            ]
        else:
            target_pnos = [
                p.pdf_page
                for p in forensics.pages
                if (2 <= p.pdf_page <= (n if has_endnote_last else n - 1))
                and (p.role not in skip_roles or (p.pdf_page == n and has_endnote_last))
                and p.pdf_page not in toc_pnos
                and p.pdf_page >= 4
            ]
        todo_pnos = [pno for pno in target_pnos if pno not in hybrid_pages]
        if todo_pnos:
            print(
                f"  [Hybrid] Phase A: layout/figure extraction on {len(todo_pnos)} pages (PP_DOC_LAYOUTV3 + native XObjects)...",
                flush=True,
            )
            ocr_jobs: list[tuple[str, int, list[list[float]], int, int, float, float, str, bool]] = []
            meta_by_pno: dict[int, tuple[float, float, int, int, bool, list[ExtractedFigure], list[list[float]], str]] = {}
            for idx_done, pno in enumerate(todo_pnos, start=1):
                page_prof = forensics.pages[pno - 1]
                page_obj = doc[pno - 1]
                try:
                    pw_pt, ph_pt = page_obj.get_size()
                finally:
                    page_obj.close()

                if page_prof.layer_mode == "native_separated":
                    nat_imgs = extract_native_page_images(pdf_path, pno - 1, fig_dir, min_px=80)
                    figures = [
                        ExtractedFigure(
                            fig_id=f"nat-{pno:03d}-{i}",
                            filename=ni["filename"],
                            bbox_px=[int(v) for v in ni["bbox_pt"]],
                            width=int(ni["width"]),
                            height=int(ni["height"]),
                            is_full_bleed=False,
                            pdf_pages=[pno],
                        )
                        for i, ni in enumerate(nat_imgs, start=1)
                    ]
                    from .ocr import extract_embedded_lines

                    _pw2, _ph2, emb_lines = extract_embedded_lines(doc, pno - 1)
                    emb_lines, rec_ev = _recover_embedded_lines_if_spaced(
                        pdf_path, doc, pno, emb_lines, figures, float(pw_pt), float(ph_pt),
                        normalizer, is_two_col=(page_prof.cols_est >= 2),
                    )
                    hres = HybridPageResult(
                        pdf_page=pno, width_pt=round(float(pw_pt), 1), height_pt=round(float(ph_pt), 1),
                        img_w=int(round(float(pw_pt))), img_h=int(round(float(ph_pt))),
                        is_two_col=(page_prof.cols_est >= 2), figures=figures, lines=emb_lines,
                        layer_mode="native_separated",
                        recovery_event=rec_ev,
                    )
                    hybrid_pages[pno] = hres
                    save_hybrid_cache_line(hybrid_cache_path, hres)
                    native_extracted_pages += 1
                    continue

                if page_prof.layer_mode == "native_text_only" and page_prof.chars >= 20:
                    from .ocr import extract_embedded_lines

                    _pw2, _ph2, emb_lines = extract_embedded_lines(doc, pno - 1)
                    emb_lines, rec_ev = _recover_embedded_lines_if_spaced(
                        pdf_path, doc, pno, emb_lines, [], float(pw_pt), float(ph_pt),
                        normalizer, is_two_col=(page_prof.cols_est >= 2),
                    )
                    if emb_lines:
                        hres = HybridPageResult(
                            pdf_page=pno, width_pt=round(float(pw_pt), 1), height_pt=round(float(ph_pt), 1),
                            img_w=int(round(float(pw_pt))), img_h=int(round(float(ph_pt))),
                            is_two_col=(page_prof.cols_est >= 2), figures=[], lines=emb_lines,
                            layer_mode="native_text_only",
                            recovery_event=rec_ev,
                        )
                        hybrid_pages[pno] = hres
                        save_hybrid_cache_line(hybrid_cache_path, hres)
                        continue

                rgb = render_page_rgb(doc, pno - 1, dpi=150)
                if rgb.shape[1] > max_page_width:
                    scale = max_page_width / float(rgb.shape[1])
                    rgb = cv2.resize(rgb, (max_page_width, int(round(rgb.shape[0] * scale))), interpolation=cv2.INTER_AREA)
                lh, lw = rgb.shape[:2]
                lres = layout_engine(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                fig_boxes = merge_nested_photo_plate(rgb, lres.boxes, lres.class_names, lres.scores)
                cap_boxes = [
                    [float(v) for v in b] for b, c, s in zip(lres.boxes, lres.class_names, lres.scores)
                    if c in ("figure_title", "vision_footnote") and float(s) >= 0.45
                ]
                text_boxes = [
                    [float(v) for v in b] for b, c, s in zip(lres.boxes, lres.class_names, lres.scores)
                    if c == "text" and float(s) >= 0.45
                ]
                left_t = sum(1 for b in text_boxes if 0.5 * (b[0] + b[2]) < lw * 0.48 and (b[2] - b[0]) < lw * 0.52)
                right_t = sum(1 for b in text_boxes if 0.5 * (b[0] + b[2]) > lw * 0.52 and (b[2] - b[0]) < lw * 0.52)
                is_two_col = (left_t >= 1 and right_t >= 1 and not fig_boxes) or (left_t >= 2 and right_t >= 1)
                is_narrow = bool(fig_boxes) and bool(text_boxes) and max((b[2] - b[0]) / max(1.0, lw) for b in text_boxes) < 0.36

                from PIL import Image as _PILImage

                figures = []
                used_boxes: list[list[float]] = []
                for f_i, fb in enumerate(fig_boxes, start=1):
                    x0, y0 = max(0, int(round(fb[0]))), max(0, int(round(fb[1])))
                    x1, y1 = min(lw, int(round(fb[2]))), min(lh, int(round(fb[3])))
                    if x1 - x0 < 60 or y1 - y0 < 60:
                        continue
                    area_frac = ((x1 - x0) * (y1 - y0)) / max(1.0, float(lw * lh))
                    if area_frac < 0.02:
                        continue
                    fname = f"fig_{pno:03d}_{f_i}.jpg"
                    _PILImage.fromarray(rgb[y0:y1, x0:x1]).save(str(fig_dir / fname), format="JPEG", quality=jpeg_quality, optimize=True, progressive=True)
                    figures.append(ExtractedFigure(
                        fig_id=f"fig-{pno:03d}-{f_i}", filename=fname, bbox_px=[x0, y0, x1, y1],
                        width=x1 - x0, height=y1 - y0, is_full_bleed=(area_frac >= 0.72), pdf_pages=[pno],
                    ))
                    used_boxes.append([float(x0), float(y0), float(x1), float(y1)])

                meta_by_pno[pno] = (float(pw_pt), float(ph_pt), lw, lh, is_two_col, figures, cap_boxes, "flattened_raster")
                ocr_jobs.append((str(pdf_path), pno, used_boxes, lw, lh, float(pw_pt), float(ph_pt), "spa", is_narrow))
                if idx_done % 50 == 0 or idx_done == len(todo_pnos):
                    print(f"    [Hybrid Phase A] {idx_done}/{len(todo_pnos)} laid out", flush=True)

            if ocr_jobs:
                print(f"  [Hybrid] Phase B: parallel 240-DPI masked OCR on {len(ocr_jobs)} pages (workers={workers})...", flush=True)
                ocr_out: dict[int, list[LineBox]] = {}
                with ProcessPoolExecutor(max_workers=max(1, min(workers, len(ocr_jobs)))) as pool:
                    futs = [pool.submit(_worker_hybrid_masked_ocr, j) for j in ocr_jobs]
                    for done_b, fut in enumerate(as_completed(futs), start=1):
                        p_k, l_dicts = fut.result()
                        ocr_out[p_k] = [LineBox(**ld) for ld in l_dicts]
                        if done_b % 50 == 0 or done_b == len(ocr_jobs):
                            print(f"    [Hybrid Phase B] {done_b}/{len(ocr_jobs)} OCR'd", flush=True)

                # Collect flagged pages for parallel Stage-2 RapidOCR + token-level consensus
                esc_jobs: list[tuple[str, int, list[list[int]], int, int, float, float, list[dict[str, Any]]]] = []
                for pno, m_info in sorted(meta_by_pno.items()):
                    pw_pt, ph_pt, lw, lh, _is_two_col, figures, _cap_boxes, _lmode = m_info
                    lines = ocr_out.get(pno, [])
                    if not lines:
                        continue
                    if should_escalate_hybrid_page(lines, normalizer):
                        esc_jobs.append((
                            str(pdf_path), pno, [fg.bbox_px for fg in figures], lw, lh,
                            pw_pt, ph_pt, [asdict(l) for l in lines],
                        ))

                esc_results: dict[int, tuple[list[LineBox], dict[str, Any] | None]] = {}
                if esc_jobs:
                    esc_workers = max(1, min(workers, 4, len(esc_jobs)))
                    print(
                        f"  [Hybrid] Stage-2 RapidOCR consensus on {len(esc_jobs)} flagged pages (workers={esc_workers})...",
                        flush=True,
                    )
                    if esc_workers > 1:
                        with ProcessPoolExecutor(max_workers=esc_workers) as pool:
                            futs_e = [pool.submit(_worker_hybrid_rapidocr_escalate, ej) for ej in esc_jobs]
                            for fut_e in as_completed(futs_e):
                                p_e, l_dicts_e, ev_e = fut_e.result()
                                esc_results[p_e] = ([LineBox(**ld) for ld in l_dicts_e], ev_e)
                    else:
                        for ej in esc_jobs:
                            p_e, l_dicts_e, ev_e = _worker_hybrid_rapidocr_escalate(ej)
                            esc_results[p_e] = ([LineBox(**ld) for ld in l_dicts_e], ev_e)

                for pno, m_info in sorted(meta_by_pno.items()):
                    pw_pt, ph_pt, lw, lh, is_two_col, figures, cap_boxes, lmode = m_info
                    if pno in esc_results:
                        lines, rec_ev = esc_results[pno]
                    else:
                        lines, rec_ev = ocr_out.get(pno, []), None
                    hres = HybridPageResult(
                        pdf_page=pno, width_pt=round(pw_pt, 1), height_pt=round(ph_pt, 1),
                        img_w=lw, img_h=lh, is_two_col=is_two_col, figures=figures,
                        raw_caption_boxes=cap_boxes, lines=lines, layer_mode=lmode,
                        recovery_event=rec_ev,
                    )
                    hybrid_pages[pno] = hres
                    save_hybrid_cache_line(hybrid_cache_path, hres)

        for pno in sorted(hybrid_pages):
            ev = hybrid_pages[pno].recovery_event
            if ev:
                recovery_events.append(ev)

        # Convert HybridPageResults into PageTextResult map for unified layout/column cleaning
        from .ocr import PageTextResult

        ocr_map: dict[int, PageTextResult] = {}
        for pno, hres in hybrid_pages.items():
            ocr_map[pno] = PageTextResult(
                pdf_page=pno,
                width=hres.width_pt,
                height=hres.height_pt,
                source="hybrid_masked_tesseract",
                score_selected=0.95 if hres.lines else 0.0,
                score_embedded=0.0,
                score_tesseract=0.95 if hres.lines else 0.0,
                deskew_angle=0.0,
                rotated_cw=0,
                lines=hres.lines,
            )
        cleaned_list, inferred_off = clean_pages_and_infer_offset(ocr_map, normalizer, is_two_col_book=is_two_col_book)
        if inferred_off is not None and abs(inferred_off - offset) <= 2:
            offset = inferred_off
        cleaned_by_pno = {cp.pdf_page: cp for cp in cleaned_list}

        # Detect facing panoramic spreads (e.g., p.6 + p.7) and stitch once
        stitched_panos: dict[int, ExtractedFigure] = {}
        consumed_odd_pnos: set[int] = set()
        for pno in sorted(hybrid_pages):
            if pno % 2 == 0 and (pno + 1) in hybrid_pages:
                if can_stitch_panoramic_pair(hybrid_pages[pno], hybrid_pages[pno + 1]):
                    pano = stitch_panoramic_pair(
                        hybrid_pages[pno].figures[0],
                        hybrid_pages[pno + 1].figures[0],
                        fig_dir,
                        jpeg_quality=jpeg_quality,
                    )
                    if pano is not None:
                        stitched_panos[pno] = pano
                        consumed_odd_pnos.add(pno + 1)

        # Extract internal PDF link annotations on native digital pages (for bidirectional `[N]` <-> `«` notes)
        pdf_links_by_pno: dict[int, list[dict[str, Any]]] = {}
        if born_dig_frac >= 0.50:
            for p_prof in forensics.pages:
                if p_prof.layer_mode in ("native_text_only", "native_separated"):
                    p_links = extract_page_links(doc, p_prof.pdf_page - 1)
                    if p_links:
                        pdf_links_by_pno[p_prof.pdf_page] = p_links

        # Build chapter buckets keyed by Sumario TOC / PDF bookmarks (falling back to single body stream)
        toc_starts: list[tuple[int, str]] = []
        for te in toc_entries:
            if te.pdf_page and 1 <= te.pdf_page <= n:
                toc_starts.append((te.pdf_page, te.title))
        toc_starts.sort(key=lambda x: x[0])

        assets: list[EpubAsset] = [
            EpubAsset(id="cover-img", href="images/cover.jpg", media_type="image/jpeg", data=cover_bytes, properties="cover-image")
        ]
        chapters: list[EpubChapter] = [
            EpubChapter(
                id="cover",
                filename="cover.xhtml",
                title="Portada",
                body_html=f'    <div class="cover-page"><img src="images/cover.jpg" alt="{_esc(meta.title)} — Portada"/></div>',
            ),
            EpubChapter(
                id="titlepage",
                filename="title.xhtml",
                title="Portadilla",
                body_html=make_title_page_html(meta),
            ),
            EpubChapter(
                id="synopsis",
                filename="synopsis.xhtml",
                title="Descripción de la obra",
                body_html=make_synopsis_html(meta),
            ),
        ]

        # Assign each body page to a chapter bucket
        first_toc_pno = toc_starts[0][0] if toc_starts else 1
        sections: list[dict[str, Any]] = []
        cur: dict[str, Any] = {"title": "Láminas preliminares" if first_toc_pno > 6 else "Contenido", "pages": []}
        toc_idx = 0
        for pno in sorted(hybrid_pages):
            if pno in consumed_odd_pnos:
                continue
            # Skip redundant front-matter leaves before first panoramic plate or bookmark (books only, never articles)
            if not is_text_article:
                if pno < min(6, first_toc_pno):
                    continue
                if pno < first_toc_pno and pno not in stitched_panos and not hybrid_pages[pno].figures:
                    continue
            while toc_idx < len(toc_starts) and pno >= toc_starts[toc_idx][0]:
                if cur["pages"]:
                    sections.append(cur)
                cur = {"title": toc_starts[toc_idx][1], "pages": []}
                toc_idx += 1
            cur["pages"].append(pno)
        if cur["pages"]:
            sections.append(cur)

        # Precompute exact pdf_page -> (chapter_file, printed_page) map for TOC & internal PDF link resolution
        pdf_to_file: dict[int, str] = {}
        pdf_to_printed: dict[int, int] = {}
        toc_title_to_file: dict[tuple[int, str], str] = {}
        for s_idx, sec in enumerate(sections, start=1):
            cf = f"ch_{s_idx:03d}.xhtml"
            for pno in sec["pages"]:
                cp_tmp = cleaned_by_pno.get(pno)
                pr_pg = cp_tmp.printed_page if (cp_tmp and cp_tmp.printed_page is not None) else max(1, pno - offset)
                pdf_to_file[pno] = cf
                pdf_to_printed[pno] = pr_pg
            toc_title_to_file[(sec["pages"][0], sec["title"])] = cf

        # Build linked Sumario / Índice page now that target chapter files are known
        if toc_entries:
            s_html = ['    <section><h1>Sumario</h1><ul class="toc-list">']
            for te in toc_entries:
                if te.pdf_page is not None and te.pdf_page in pdf_to_printed:
                    te.printed_page = pdf_to_printed.get(te.pdf_page, te.printed_page)
                pg_str = f'<span class="toc-pg">{te.printed_page}</span>' if te.printed_page else ""
                cls_li = ' class="lvl2"' if te.level == 2 else ""
                t_file = None
                if te.pdf_page is not None:
                    t_file = pdf_to_file.get(te.pdf_page)
                    if not t_file:
                        nxt_p = next((p for p in sorted(pdf_to_file) if p >= te.pdf_page), None)
                        t_file = pdf_to_file.get(nxt_p) if nxt_p is not None else None
                if t_file:
                    s_html.append(f'      <li{cls_li}><a href="{_esc(t_file)}">{_esc(te.title)}</a>{pg_str}</li>')
                else:
                    s_html.append(f'      <li{cls_li}>{_esc(te.title)}{pg_str}</li>')
            s_html.append("    </ul></section>")
            chapters.append(EpubChapter(id="sumario", filename="sumario.xhtml", title="Sumario", body_html="\n".join(s_html)))

        fig_counter = 0
        pano_counter = 0
        essay_pages_reflowed = 0
        mixed_pages_separated = 0
        total_body_words = 0
        headings_emitted = 0
        pdf_links_created = 0
        used_noteref_ids: set[str] = set()
        backlink_anchors: dict[int, tuple[str, str]] = {}  # dest_pdf_page -> (src_file, anchor_id)
        emitted_pg_anchors: set[int] = set()
        seen_pl: set[int] = set()
        page_list: list[tuple[str, str]] = []
        nav_entries: list[tuple[str, str, int]] = [
            ("Portada", "cover.xhtml", 1),
            ("Descripción de la obra", "synopsis.xhtml", 1),
        ]
        if toc_entries:
            nav_entries.append(("Sumario", "sumario.xhtml", 1))

        def _render_text_with_pdf_links(raw_text: str, pno: int, cur_file: str) -> str:
            nonlocal pdf_links_created
            esc_txt = _esc(raw_text)
            p_links = pdf_links_by_pno.get(pno)
            if not p_links:
                return esc_txt
            bracket_dest: dict[str, int] = {}
            back_dest: int | None = None
            for lk in p_links:
                dp = lk.get("dest_page")
                if not dp:
                    continue
                lt = re.sub(r"\s+", "", str(lk.get("text") or ""))
                m_br = re.fullmatch(r"\[(\d{1,4}|\*+)\]", lt)
                if m_br:
                    bracket_dest.setdefault(m_br.group(1), int(dp))
                elif lt in ("<<", "«", "<"):
                    back_dest = int(dp)
            if bracket_dest:
                def _sub_br(m: re.Match[str]) -> str:
                    nonlocal pdf_links_created
                    tok = m.group(1)
                    dp = bracket_dest.get(tok)
                    if not dp or dp not in pdf_to_file:
                        return m.group(0)
                    d_file = pdf_to_file[dp]
                    d_pg = pdf_to_printed[dp]
                    safe_tok = f"star{len(tok)}" if tok.startswith("*") else tok
                    nr_id = f"nr-{pno}-{safe_tok}"
                    id_attr = ""
                    if nr_id not in used_noteref_ids:
                        used_noteref_ids.add(nr_id)
                        id_attr = f' id="{nr_id}"'
                        backlink_anchors.setdefault(dp, (cur_file, nr_id))
                    pdf_links_created += 1
                    return f'<a{id_attr} class="noteref" epub:type="noteref" role="doc-noteref" href="{_esc(d_file)}#pg_{d_pg}">[{tok}]</a>'
                esc_txt = re.sub(r"\[(\d{1,4}|\*+)\]", _sub_br, esc_txt)
            if back_dest is not None and ("&lt;&lt;" in esc_txt or "«" in esc_txt):
                tgt = backlink_anchors.get(pno)
                if tgt:
                    s_file, s_aid = tgt
                    href = f"{s_file}#{s_aid}"
                elif back_dest in pdf_to_file:
                    href = f"{pdf_to_file[back_dest]}#pg_{pdf_to_printed[back_dest]}"
                else:
                    href = ""
                if href:
                    esc_txt_new, n_rep = re.subn(
                        r"(?:&lt;&lt;|«)\s*$",
                        f'<a class="fn-back" epub:type="backlink" role="doc-backlink" href="{_esc(href)}" aria-label="Volver">«</a>',
                        esc_txt,
                        count=1,
                    )
                    if n_rep:
                        esc_txt = esc_txt_new
                        pdf_links_created += n_rep
            return esc_txt

        for s_idx, sec in enumerate(sections, start=1):
            fname = f"ch_{s_idx:03d}.xhtml"
            sec_title_norm = strip_accents(sec["title"]).strip().lower()
            parts: list[str] = [f'    <h1>{_esc(sec["title"])}</h1>']
            sec_printed_pages: list[int] = []
            for pno in sec["pages"]:
                hres = hybrid_pages[pno]
                cp = cleaned_by_pno.get(pno)
                printed_pg = cp.printed_page if (cp and cp.printed_page is not None) else max(1, pno - offset)
                paras = cp.body_paragraphs if cp else []

                # Determine figures for this page (stitched panorama overrides single page fig)
                page_figs: list[ExtractedFigure] = []
                if pno in stitched_panos:
                    page_figs = [stitched_panos[pno]]
                    pano_counter += 1
                else:
                    page_figs = list(hres.figures)

                if not page_figs and paras:
                    essay_pages_reflowed += 1
                elif page_figs and paras:
                    mixed_pages_separated += 1

                # Pagebreak anchor
                pb = ""
                if printed_pg not in seen_pl:
                    seen_pl.add(printed_pg)
                    emitted_pg_anchors.add(printed_pg)
                    pb = f'<span id="pg_{printed_pg}" epub:type="pagebreak" role="doc-pagebreak" aria-label="Página {printed_pg}"/>'
                    sec_printed_pages.append(printed_pg)

                body_text = " ".join(p.text for p in paras).strip()
                is_short_caption_only = bool(page_figs) and len(body_text) <= 260 and len(paras) <= 2

                emitted_pb = False
                inset_anchors: dict[int, list[ExtractedFigure]] = {}
                remaining_figs: list[ExtractedFigure] = []
                if not is_short_caption_only and paras:
                    for fg in page_figs:
                        is_native_bbox = (
                            hres.layer_mode == "native_separated"
                            and len(fg.bbox_px) == 4
                            and (fg.bbox_px[3] > fg.bbox_px[1])
                        )
                        if (not fg.is_panorama) and (
                            is_native_bbox or (fg.width / max(1.0, float(hres.img_w))) < 0.62
                        ):
                            anchor_idx = compute_inset_anchor_index(
                                fg, paras, hres.img_w, hres.img_h, hres.width_pt, hres.height_pt
                            )
                            inset_anchors.setdefault(anchor_idx, []).append(fg)
                        else:
                            remaining_figs.append(fg)
                else:
                    remaining_figs = list(page_figs)

                def _emit_inset_figs(slot_idx: int) -> None:
                    nonlocal fig_counter, emitted_pb
                    for fg in inset_anchors.get(slot_idx, []):
                        fig_counter += 1
                        fpath = fig_dir / fg.filename
                        if fpath.exists():
                            aid = f"hyb-fig-{fig_counter:03d}"
                            href = f"images/{fg.filename}"
                            assets.append(EpubAsset(id=aid, href=href, media_type="image/jpeg", data=fpath.read_bytes()))
                            cap = f"Figura {fig_counter} (p. {printed_pg})."
                            tag_pb_in = pb if not emitted_pb else ""
                            if tag_pb_in:
                                emitted_pb = True
                            bbox_w = (fg.bbox_px[2] - fg.bbox_px[0]) if len(fg.bbox_px) == 4 else fg.width
                            is_narrow = (bbox_w / max(1.0, float(hres.img_w))) < 0.62
                            cls_in = "plate-figure inset" if is_narrow else "plate-figure"
                            parts.append(f'    <p class="plate-ref">{tag_pb_in}[Figura {fig_counter} · p. {printed_pg}]</p>')
                            parts.append(
                                f'    <figure class="{cls_in}">'
                                f'<img src="{_esc(href)}" alt="{_esc(cap)}"/>'
                                f'<figcaption class="caption">{_esc(cap)}</figcaption></figure>'
                            )

                if paras and not is_short_caption_only:
                    _emit_inset_figs(0)
                    for p_i, para in enumerate(paras):
                        tag_pb = pb if not emitted_pb else ""
                        emitted_pb = True
                        p_norm = strip_accents(para.text).strip().lower()
                        if para.kind == "h2" and p_norm == sec_title_norm:
                            if tag_pb:
                                parts.append(f'    <p class="first">{tag_pb}</p>')
                            _emit_inset_figs(p_i + 1)
                            continue
                        if para.style_runs and para.kind == "p":
                            rendered_parts = []
                            for r_txt, r_b, r_i in para.style_runs:
                                chunk = _render_text_with_pdf_links(r_txt, pno, fname)
                                if r_b and r_i:
                                    chunk = f"<strong><em>{chunk}</em></strong>"
                                elif r_b:
                                    chunk = f"<strong>{chunk}</strong>"
                                elif r_i:
                                    chunk = f"<em>{chunk}</em>"
                                rendered_parts.append(chunk)
                            linked_inner = "".join(rendered_parts)
                        else:
                            linked_inner = _render_text_with_pdf_links(para.text, pno, fname)
                        if para.kind == "h2":
                            parts.append(f"    <h2>{tag_pb}{linked_inner}</h2>")
                            headings_emitted += 1
                        elif para.kind == "h3":
                            parts.append(f"    <h3>{tag_pb}{linked_inner}</h3>")
                            headings_emitted += 1
                        else:
                            cls = ' class="first"' if p_i == 0 else ""
                            if not para.style_runs:
                                if para.is_bold:
                                    linked_inner = f"<strong>{linked_inner}</strong>"
                                elif para.is_italic:
                                    linked_inner = f"<em>{linked_inner}</em>"
                            parts.append(f"    <p{cls}>{tag_pb}{linked_inner}</p>")
                        total_body_words += len(para.text.split())
                        _emit_inset_figs(p_i + 1)

                page_figs = remaining_figs
                if page_figs:
                    if not is_short_caption_only and paras:
                        label_range = (
                            f"pp. {page_figs[0].pdf_pages[0]}–{page_figs[0].pdf_pages[1]}"
                            if page_figs[0].is_panorama
                            else f"p. {printed_pg}"
                        )
                        next_num = fig_counter + 1
                        suffix = f"–{fig_counter + len(page_figs)}" if len(page_figs) > 1 else ""
                        parts.append(f'    <p class="plate-ref">[Figura {next_num}{suffix} · {label_range}]</p>')

                    for f_i, fg in enumerate(page_figs):
                        fig_counter += 1
                        fpath = fig_dir / fg.filename
                        if not fpath.exists():
                            continue
                        aid = f"hyb-fig-{fig_counter:03d}"
                        href = f"images/{fg.filename}"
                        assets.append(EpubAsset(id=aid, href=href, media_type="image/jpeg", data=fpath.read_bytes()))
                        if is_short_caption_only and f_i == 0 and body_text:
                            cap = body_text
                            total_body_words += len(body_text.split())
                        elif fg.is_panorama:
                            cap = f"Figura {fig_counter}. Lámina panorámica (pp. {fg.pdf_pages[0]}–{fg.pdf_pages[1]})."
                        else:
                            cap = f"Figura {fig_counter} (p. {printed_pg})."
                        tag_pb = pb if (not emitted_pb and f_i == 0) else ""
                        if tag_pb:
                            emitted_pb = True
                        cls_fig = "plate-figure panorama" if fg.is_panorama else "plate-figure"
                        parts.append(
                            f'    <figure class="{cls_fig}">{tag_pb}'
                            f'<img src="{_esc(href)}" alt="{_esc(cap)}"/>'
                            f'<figcaption class="caption">{_esc(cap)}</figcaption></figure>'
                        )
                elif pb and not emitted_pb:
                    parts.append(f'    <p class="first">{pb}</p>')

            body_html = "\n".join(parts)
            chapters.append(EpubChapter(id=f"ch-{s_idx:03d}", filename=fname, title=sec["title"], body_html=body_html))
            nav_entries.append((sec["title"][:120], fname, 1))
            for pg in sec_printed_pages:
                if f'id="pg_{pg}"' in body_html:
                    page_list.append((str(pg), f"{fname}#pg_{pg}"))

        if meta.description:
            bc_html = make_synopsis_html(meta) + f'\n    <p class="back-note">Generado localmente sin LLM (pdf2epub-local hybrid). Origen: {_esc(meta.archive_url or pdf_path.name)}.</p>'
            chapters.append(EpubChapter(id="backnote", filename="back_cover_info.xhtml", title="Contraportada", body_html=bc_html))
            nav_entries.append(("Contraportada", "back_cover_info.xhtml", 1))

        landmarks = [
            ("cover", "Portada", "cover.xhtml"),
            ("toc", "Sumario", "sumario.xhtml" if toc_entries else "synopsis.xhtml"),
            ("bodymatter", "Texto", "ch_001.xhtml" if sections else "synopsis.xhtml"),
        ]

        epub_info = write_epub3(
            out_epub,
            meta=meta,
            chapters=chapters,
            assets=assets,
            nav_entries=nav_entries,
            landmarks=landmarks,
            page_list=page_list,
            fixed_layout=False,
        )
    finally:
        doc.close()

    qa = validate_epub(out_epub, json_out=out_epub.with_suffix(".epubcheck.json"), jar_path=epubcheck_jar)
    elapsed = round(time.time() - t0, 1)
    return {
        "mode": "hybrid_reflow_with_figures",
        "elapsed_s": elapsed,
        "offset_pdf_minus_printed": offset,
        "figures_extracted": fig_counter,
        "panoramas_stitched": pano_counter,
        "essay_pages_reflowed": essay_pages_reflowed,
        "mixed_pages_separated": mixed_pages_separated,
        "native_separated_pages": native_extracted_pages,
        "bookmarks_used": bookmarks_used,
        "headings_emitted": headings_emitted,
        "pdf_links_created": pdf_links_created,
        "recovery_events_count": len(recovery_events),
        "recovery_events": recovery_events[:50],
        "total_body_words": total_body_words,
        "cover": cover_info,
        "metadata": asdict(meta),
        "toc_parsed_count": len(toc_entries),
        "epub": epub_info,
        "epubcheck": qa,
        "normalizer_stats": dict(normalizer.stats),
    }


def _redact_report_paths(obj: Any) -> Any:
    """Replace absolute local filesystem paths in `report.json` with basenames."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("path", "json_report") and isinstance(v, str) and ("/" in v or "\\" in v):
                out[k] = v.replace("\\", "/").rsplit("/", 1)[-1]
            else:
                out[k] = _redact_report_paths(v)
        return out
    if isinstance(obj, list):
        return [_redact_report_paths(x) for x in obj]
    return obj


def run_pipeline(
    pdf_path: Path,
    out_epub: Path,
    work_dir: Path,
    mode: str = "auto",
    ocr_mode: str = "always",
    dpi: int = 280,
    workers: int | None = None,
    use_cache: bool = True,
    do_dewarp: bool = False,
    bleed_strength: str = "soft",
    epubcheck_jar: Path | None = None,
    tessdata_dir: Path | None = None,
    redact_paths: bool = True,
    no_covers: bool = False,
    skip_bg_norm: bool = False,
    skip_photo_plates: bool = False,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== pdf2epub-local: {pdf_path.name} ===", flush=True)

    forensics_cache = work_dir / "forensics.json"
    forensics = load_forensics_cache(pdf_path, forensics_cache) if use_cache else None
    if forensics is not None:
        print(f"  [Forensics] Loaded from cache (pages={forensics.n_pages}, archetype={forensics.archetype})", flush=True)
    else:
        forensics = inspect_pdf(pdf_path, sample_metrics_all=True, no_covers=no_covers)
        save_forensics_cache(forensics, forensics_cache)
        print(
            f"  [Forensics] pages={forensics.n_pages}, MRC={forensics.is_mrc_pdf}, archetype={forensics.archetype}, stats={forensics.stats}",
            flush=True,
        )

    normalizer = SpanishNormalizer(enable_symspell=True)
    if mode == "hybrid":
        res = convert_hybrid_illustrated_book(
            pdf_path, out_epub, work_dir, forensics, normalizer,
            workers=workers, bleed_strength=bleed_strength,
            epubcheck_jar=epubcheck_jar, tessdata_dir=tessdata_dir,
            no_covers=no_covers,
        )
    elif mode == "fxl":
        res = convert_visual_photo_book(
            pdf_path, out_epub, work_dir, forensics, normalizer,
            workers=workers, bleed_strength=bleed_strength,
            epubcheck_jar=epubcheck_jar, tessdata_dir=tessdata_dir,
        )
    elif mode == "auto" and (
        forensics.archetype == "visual_photo_book"
        or forensics.layer_summary.get("has_native_separated_pages")
    ):
        if is_layout_engine_available():
            reason_lbl = "visual_photo_book" if forensics.archetype == "visual_photo_book" else "native_separated_figures"
            print(f"  [Route] {reason_lbl} + rapid-layout available -> hybrid reflow + figure separation", flush=True)
            res = convert_hybrid_illustrated_book(
                pdf_path, out_epub, work_dir, forensics, normalizer,
                workers=workers, bleed_strength=bleed_strength,
                epubcheck_jar=epubcheck_jar, tessdata_dir=tessdata_dir,
                no_covers=no_covers,
            )
        else:
            print("  [Route] visual_photo_book (install pdf2epub-local[layout] for hybrid figure separation) -> fxl", flush=True)
            res = convert_visual_photo_book(
                pdf_path, out_epub, work_dir, forensics, normalizer,
                workers=workers, bleed_strength=bleed_strength,
                epubcheck_jar=epubcheck_jar, tessdata_dir=tessdata_dir,
            )
    else:
        res = convert_reflowable_book(
            pdf_path, out_epub, work_dir, forensics, normalizer,
            ocr_mode=ocr_mode, dpi=dpi, workers=workers,
            do_dewarp=do_dewarp, bleed_strength=bleed_strength,
            epubcheck_jar=epubcheck_jar, tessdata_dir=tessdata_dir,
            no_covers=no_covers,
            skip_bg_norm=skip_bg_norm,
            skip_photo_plates=skip_photo_plates,
        )
    res["forensics_summary"] = {
        "n_pages": forensics.n_pages,
        "size_mb": forensics.size_mb,
        "is_mrc_pdf": forensics.is_mrc_pdf,
        "archetype": forensics.archetype,
        "layer_summary": forensics.layer_summary,
        "metadata_issues": forensics.metadata_issues,
        "stats": forensics.stats,
    }
    try:
        from .recovery import audit_epub_text_quality

        res["text_audit"] = audit_epub_text_quality(out_epub, normalizer, max_items=100)
    except Exception as exc:
        res["text_audit"] = {"ok": False, "error": str(exc)}
    if redact_paths:
        res = _redact_report_paths(res)
    report_path = out_epub.with_suffix(".report.json")
    report_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    ec = res["epubcheck"]
    print(
        f"  [DONE] {out_epub.name} | size={res['epub']['size_mb']} MB | "
        f"epubcheck ok={ec.get('ok')} (E={ec.get('errors')}, W={ec.get('warnings')}) | {res['elapsed_s']}s",
        flush=True,
    )
    return res
