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

from .diagnostics import (
    build_cache_fingerprint,
    load_jsonl_cache_records,
    record_pipeline_error,
    redact_local_paths,
    reset_active_error_log_dir,
    set_active_error_log_dir,
    validate_or_reset_cache,
)
from .design_style import (
    _strip_prefix_from_runs,
    assemble_pullquote_blocks,
    build_clean_html_table_from_words,
    classify_semantic_paragraph,
    detect_book_design_profile,
    detect_table_boxes_from_layout,
    group_semantic_cards_and_lists,
    is_sparse_divider_page,
    render_dynamic_epub_css,
    save_table_crop_jpeg,
    wcag_safe_color_hex,
)
from .epub_builder import (
    REFLOW_CSS,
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
    compute_consensus_folio_offset,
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
    detect_bordered_tables,
    extract_scanned_table_item,
    ocr_masked_canvas,
    save_hybrid_cache_line,
    segment_and_ocr_hybrid_page,
    stitch_panoramic_pair,
)
from .normalize import (
    SpanishNormalizer,
    clean_catalog_title,
    detect_document_language,
    is_plausible_caption,
    resolve_accented_name,
    strip_accents,
    strip_leader_noise,
    tesseract_lang_for_iso,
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
    TOC_HEAD_MULTILANG_RE,
    BookMetadata,
    TocEntry,
    extract_metadata_cascade,
    filter_junk_bookmarks,
    infer_title_from_front_pages,
    is_alphabetical_name_index_page,
    is_half_title_or_imprint_block,
    is_junk_metadata_author,
    is_truncated_title_string,
    parse_printed_toc,
    sanitize_metadata_title,
    split_cover_title_and_author,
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
    ocr_lang: str = "spa",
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
        lang=ocr_lang, is_narrow_side_col=is_two_col,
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


def _sample_embedded_lang(doc: Any, fallback: str = "es") -> str:
    """Detect ISO language from up to 12 evenly spaced embedded-text pages before OCR."""
    n = len(doc)
    if n <= 0:
        return fallback
    idxs = sorted({min(n - 1, int(i * (n - 1) / 11)) for i in range(min(12, n))})
    chunks: list[str] = []
    for idx in idxs:
        page = doc[idx]
        try:
            tp = page.get_textpage()
            try:
                t = tp.get_text_range() or ""
            finally:
                tp.close()
        finally:
            page.close()
        if len(t) >= 80:
            chunks.append(t[:1200])
    if sum(len(c) for c in chunks) < 200:
        return fallback
    return detect_document_language("\n".join(chunks), default=fallback)


def _leading_chapter_num(text: str) -> int | None:
    s = (text or "").strip()
    m = re.match(r"^(?:CAP[IÍ]TULO|CHAPTER|CHAPITRE)\s+(PRIMERO|[IVXLCDM]+|\d+)\b", s, re.I)
    if m:
        tok = m.group(1).upper()
        if tok == "PRIMERO":
            return 1
        return int(tok) if tok.isdigit() else roman_to_int(tok)
    m2 = re.match(r"^([IVXLCDM]{1,5})\.\s+", s)
    if m2:
        return roman_to_int(m2.group(1))
    return None


_CHROME_LABELS: dict[str, dict[str, str]] = {
    "es": {
        "cover": "Portada",
        "titlepage": "Portadilla",
        "synopsis": "Descripción de la obra",
        "toc": "Índice",
        "orig_toc": "Índice original",
        "sumario": "Sumario",
        "plates": "Mapas e ilustraciones",
        "backnote": "Contraportada",
        "prelim": "Láminas preliminares",
        "body": "Contenido",
        "intro": "Prólogo / Introducción",
        "text": "Texto",
        "colophon": "Datos de la edición",
        "notes": "Notas",
    },
    "en": {
        "cover": "Cover",
        "titlepage": "Title Page",
        "synopsis": "Synopsis",
        "toc": "Contents",
        "orig_toc": "Original Contents",
        "sumario": "Contents",
        "plates": "Plates & Illustrations",
        "backnote": "Back Cover",
        "prelim": "Preliminary Plates",
        "body": "Content",
        "intro": "Foreword / Introduction",
        "text": "Text",
        "colophon": "Edition Details",
        "notes": "Notes",
    },
    "pt": {
        "cover": "Capa",
        "titlepage": "Folha de rosto",
        "synopsis": "Descrição da obra",
        "toc": "Sumário",
        "orig_toc": "Sumário original",
        "sumario": "Sumário",
        "plates": "Mapas e ilustrações",
        "backnote": "Contracapa",
        "prelim": "Lâminas preliminares",
        "body": "Conteúdo",
        "intro": "Prólogo / Introdução",
        "text": "Texto",
        "colophon": "Dados da edição",
        "notes": "Notas",
    },
    "fr": {
        "cover": "Couverture",
        "titlepage": "Page de titre",
        "synopsis": "Présentation",
        "toc": "Sommaire",
        "orig_toc": "Sommaire original",
        "sumario": "Sommaire",
        "plates": "Planches et illustrations",
        "backnote": "Quatrième de couverture",
        "prelim": "Planches préliminaires",
        "body": "Contenu",
        "intro": "Avant-propos / Introduction",
        "text": "Texte",
        "colophon": "Mentions légales",
        "notes": "Notes",
    },
}


def _lbl(lang: str, key: str) -> str:
    return _CHROME_LABELS.get((lang or "es").lower(), _CHROME_LABELS["es"])[key]


def _is_standalone_document(forensics: BookForensics, born_dig_frac: float, *, no_covers: bool) -> bool:
    """Detect non-book documents (journal articles, papers, essays, briefs) that should skip synthetic covers."""
    if no_covers:
        return True
    if not forensics.pages:
        return False
    p1 = forensics.pages[0]
    has_front_colophon = any(p.role == "colophon" and p.pdf_page <= 4 for p in forensics.pages)
    return (
        forensics.n_pages <= 60
        and born_dig_frac >= 0.75
        and p1.born_digital_text
        and p1.chars >= 500
        and p1.photo_score < 0.15
        and not has_front_colophon
    )


def _is_toc_continuation_text(txt: str) -> bool:
    """Return True if a page right after a detected TOC page continues dotted-leader/page-number entries."""
    lines = [ln.strip() for ln in (txt or "").splitlines() if ln.strip()]
    if not lines or is_alphabetical_name_index_page(txt):
        return False
    leader_hits = sum(
        1 for ln in lines
        if re.search(r"(?:\.\s*){3,}\d{1,4}\s*$|\s{2,}\d{1,4}\s*$|…\s*\d{1,4}\s*$", ln)
    )
    dot_only_hits = sum(1 for ln in lines if re.search(r"(?:\.\s*){4,}", ln))
    pag_hits = len(re.findall(r"(?:/\s*)?p[aá]g\.?\s*\d+", txt or "", re.I))
    if leader_hits >= 2 or dot_only_hits >= 3 or pag_hits >= 3:
        return True
    # Leaderless TOC continuation (title + single space + right-aligned page number on >=4 short lines)
    trail_nums: list[int] = []
    for ln in lines:
        if len(ln) <= 95:
            m_tn = re.search(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,}\s+(\d{1,3})\s*$", ln)
            if m_tn:
                v = int(m_tn.group(1))
                if 1 <= v <= 1500:
                    trail_nums.append(v)
    if len(trail_nums) >= 4:
        non_dec = sum(1 for i in range(1, len(trail_nums)) if trail_nums[i] >= trail_nums[i - 1] - 2)
        if non_dec >= max(2, int((len(trail_nums) - 1) * 0.65)):
            return True
    return False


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

    # Year (prefer colophon copyright/edition lines over generic title/digitization-scan years)
    ia_scan_years = set(
        re.findall(r"(?:digitized\s+by|internet\s+archive)[^0-9]{0,40}((?:19|20)\d{2})", combined, re.I)
    )
    col_clean = re.sub(r"(?im)^.*(?:archive\.org|internet\s+archive|digitized\s+by).*$", "", colophon_text or "")
    comb_clean = re.sub(r"(?im)^.*(?:archive\.org|internet\s+archive|digitized\s+by).*$", "", combined)
    m_cy = (
        re.search(r"(?:primera\s+edici[oó]n|edici[oó]n|copyright|©|D\.?\s*R\.?\s*©|\(c\))\s*[^0-9]{0,25}((?:19|20)\d{2})", col_clean, re.I)
        or re.search(r"(?:primera\s+edici[oó]n|copyright|©|D\.?\s*R\.?\s*©|\(c\)|edici[oó]n,?)\s*[^0-9]{0,20}((?:19|20)\d{2})", comb_clean, re.I)
    )
    if m_cy and (not meta.year or meta.year in ia_scan_years):
        meta.year = m_cy.group(1)
        meta.provenance.append(f"year parsed from copyright/edition line: {meta.year}")
    elif not meta.year:
        yrs = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", col_clean or comb_clean) if 1900 <= int(y) <= 2030]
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
        r"(El[ \t]+Colegio[ \t]+de[ \t]+[A-ZÁÉÍÓÚÜÑ][A-Za-záéíóúüñ]+(?:[ \t]+[A-Za-záéíóúüñ]+){0,3})",
        r"(Universidad[ \t]+(?:Nacional[ \t]+)?[A-ZÁÉÍÓÚÜÑ][A-Za-záéíóúüñ]+(?:[ \t]+[A-Za-záéíóúüñ]+){0,4})",
        r"(Instituto[ \t]+Nacional[ \t]+de[ \t]+[A-ZÁÉÍÓÚÜÑ][A-Za-záéíóúüñ]+(?:[ \t]+[A-Za-záéíóúüñ]+){0,4})",
    ]
    pubs = []
    for pat in pub_patterns:
        m = re.search(pat, combined, re.I)
        if m:
            val = re.sub(r"\s+", " ", m.group(1)).strip()
            val = re.sub(r"\s+(?:Parque|Calle|Av\.?|Avenida|Blvd\.?|Col\.?|C\.?\s*P\.?|Tel\.?|Apartado|A\.?\s*C\.?)(?:\s+.*)?$", "", val, flags=re.I).strip(" ,;.-")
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

    # Title typo, stray-underscore cleanup & catalog-colon normalization
    if meta.title:
        san_t = sanitize_metadata_title(meta.title)
        if san_t:
            if san_t != meta.title:
                meta.provenance.append(f"Sanitized metadata title: '{meta.title}' -> '{san_t}'")
            meta.title = san_t
        else:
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

    # Infer missing author from title page (explicit "by/por/edited by" on short proper-name lines first)
    _name_connectors = {"de", "la", "del", "las", "los", "van", "von", "da", "do", "dos", "das", "y", "e", "and"}
    if not meta.authors:
        title_norm_low = re.sub(r"\s+", " ", strip_accents((meta.title or "").lower())).strip()
        for raw_ln in title_text.splitlines()[:25]:
            ln_s = raw_ln.strip()
            if len(ln_s) > 85:
                continue
            m_by = re.match(
                r"^(?:edited\s+(?:with\s+an\s+introduction\s+)?by|by|por)\s+([A-ZÁÉÍÓÚÜÑ][A-Za-záéíóúüñ.\s\-]{3,48})$",
                ln_s,
                re.I,
            )
            if not m_by:
                continue
            cand_by = re.sub(r"\s+", " ", m_by.group(1)).strip(" .,;:")
            toks = cand_by.split()
            if not (2 <= len(toks) <= 5):
                continue
            if any(not (t[0].isupper() or t.lower() in _name_connectors) for t in toks if t and t[0].isalpha()):
                continue
            if (
                not is_junk_metadata_author(cand_by)
                and (not title_norm_low or strip_accents(cand_by.lower()) not in title_norm_low)
            ):
                meta.authors.append(cand_by)
                meta.provenance.append(f"author inferred from title page 'by/por' line: '{cand_by}'")
                break
    if not meta.authors:
        title_norm_low = re.sub(r"\s+", " ", strip_accents((meta.title or "").lower())).strip()
        tl_lines = [ln.strip() for ln in title_text.splitlines() if ln.strip()]
        _cont_tail_re = re.compile(r"\b(?:de|del|la|las|el|los|y|e|a|en|por|para|con|un|una|al|the|of|and|to|for|in|an|on|with|des|du|et|les|le)\s*$", re.I)
        for tl_i, cand in enumerate(tl_lines[:8]):
            cu = cand.upper()
            cand_norm = re.sub(r"\s+", " ", strip_accents(cand.lower())).strip()
            if tl_i > 0 and _cont_tail_re.search(tl_lines[tl_i - 1]):
                continue
            if title_norm_low and len(cand_norm) >= 6 and cand_norm in title_norm_low:
                continue
            if (
                re.match(r"^[A-ZÁÉÍÓÚÜÑ\s.]{8,42}$", cand)
                and 2 <= len(cand.split()) <= 5
                and not is_junk_metadata_author(cand.title())
                and not any(k in cu for k in ("HISTORIA", "MÉXICO", "CRÓNICA", "CONQUISTA", "NUEVA ESPAÑA", "EDITORIAL", "FONDO", "INTRODUCCIÓN", "INTRODUCTION", "FOREWORD", "PREFACE", "CONTENTS", "LITERATURE", "REVOLUTION", "APPRAISAL", "INFLUENCE", "APPRECIATION", "MEMOIRS", "SELECTED", "COLLECTED", "WRITINGS"))
            ):
                meta.authors.append(cand.title())
                meta.provenance.append(f"author inferred from title page: '{meta.authors[-1]}'")
                break
        m_ed_auth = re.search(r"Edici[oó]n\s+([A-ZÁÉÍÓÚÜÑ ]{5,40}\n[A-ZÁÉÍÓÚÜÑ ]{5,40})", title_text)
        if m_ed_auth and not meta.authors:
            for ln in m_ed_auth.group(1).splitlines():
                nm = ln.strip().title()
                if nm and nm not in meta.authors and not is_junk_metadata_author(nm):
                    meta.authors.append(nm)
            if meta.authors:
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
    m = re.match(r"^((?:CAP[IÍ]TULO|CHAPTER|CHAPITRE)\s+(?:PRIMERO|[IVXLCDM]+|\d+))\.?\s*(.*)$", t, re.I)
    if m:
        return True, m.group(1).upper(), m.group(2).strip() or None
    mp = re.match(r"^((?:(?:PRIMERA|SEGUNDA|TERCERA|CUARTA|QUINTA|FIRST|SECOND|THIRD|FOURTH)\s+)?(?:PARTE|PART|PARTIE)(?:\s+[IVXLCDM\d]+)?)\s*[:.—–-]?\s*(.*)$", t, re.I)
    if mp and len(t) <= 130 and (mp.group(1).upper() != "PART" or re.match(r"^PART\s+[IVXLCDM\d]+\b", t, re.I)):
        # Require either explicit number/ordinal or short title-like structure (not prose starting with "Part of...")
        if re.match(r"^(?:(?:PRIMERA|SEGUNDA|TERCERA|CUARTA|QUINTA|FIRST|SECOND|THIRD|FOURTH)\s+|(?:PARTE|PART|PARTIE)\s+[IVXLCDM\d]+\b)", t, re.I):
            return True, mp.group(1).strip().upper(), mp.group(2).strip() or None
    m2 = re.match(r"^([IVX]{1,4})\.\s*([“\"'A-ZÁÉÍÓÚÜÑ].{8,140})$", t)
    if m2 and roman_to_int(m2.group(1)):
        # Exclude ordinary prose sentences beginning with Roman numeral "I." unless short heading without ending period
        rest_m2 = m2.group(2).strip()
        if m2.group(1) != "I" or rest_m2.startswith(("“", '"', "'")) or (not rest_m2.endswith(".") and len(rest_m2.split()) <= 16):
            return True, f"{m2.group(1)}. {rest_m2}", None
    if re.match(
        r"^(?:INTRODUCCI[OÓ]N|INTRODUCTION|PR[OÓ]LOGO|PREFACE|PREFACIO|FOREWORD|"
        r"PRESENTACI[OÓ]N|LAS\s+MANIOBRAS\s+Y\s+LOS\s+ACTOS|ANEXO|APPENDIX|"
        r"BIBLIOGRAF[IÍ]A(?:\s+Y\s+FUENTES(?:\s+DE\s+CONSULTA)?)?|BIBLIOGRAPHY|"
        r"AP[EÉ]NDICE|EP[IÍ]LOGO|EPILOGUE|CONCLUSI[OÓ]N|CONCLUSION|"
        r"GLOSARIO|GLOSSARY|CRONOLOG[IÍ]A|NOTAS\s+FINALES|ENDNOTES|"
        r"AGRADECIMIENTOS|ACKNOWLEDGMENTS|ACKNOWLEDGEMENTS)$",
        t,
        re.I,
    ):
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
    divider_pnos: set[int] | None = None,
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
    div_set = divider_pnos or set()
    p_idx = 0
    while p_idx < len(paras):
        cp = paras[p_idx]
        if cp.pdf_page in div_set and cp.kind in ("h1", "h2"):
            div_pb = ""
            eff_pg = cp.printed_page if cp.printed_page is not None else cp.pdf_page
            if eff_pg is not None and eff_pg not in seen_pbreaks:
                seen_pbreaks.add(eff_pg)
                div_pb = f'<span id="pg_{eff_pg}" epub:type="pagebreak" role="doc-pagebreak" aria-label="Página {eff_pg}"/>'
            sub_html = ""
            if p_idx + 1 < len(paras) and paras[p_idx + 1].pdf_page == cp.pdf_page and paras[p_idx + 1].kind in ("h2", "p") and len(paras[p_idx + 1].text) <= 80:
                sub_html = f'\n      <p class="divider-sub">{_esc(paras[p_idx + 1].text)}</p>'
                p_idx += 1
            parts.append(
                f'    <div class="part-divider">{div_pb}\n'
                f'      <h1 class="divider-title">{_esc(cp.text)}</h1>{sub_html}\n'
                f'    </div>'
            )
            first_after_heading = True
            p_idx += 1
            continue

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
            sem = classify_semantic_paragraph(cp.text, is_italic=bool(cp.is_italic))
            rendered_txt = _link_inline_footnotes(cp.text, cp.pdf_page, fn_labels_by_page.get(cp.pdf_page, set()), linked_keys)
            if sem == "callout":
                parts.append(f'    <aside class="callout"><p>{pb}{rendered_txt}</p></aside>')
            elif sem == "pullquote":
                parts.append(f'    <blockquote class="pullquote"><p>{pb}{rendered_txt}</p></blockquote>')
            else:
                cls = ' class="first"' if first_after_heading else ""
                parts.append(f"    <p{cls}>{pb}{rendered_txt}</p>")
            first_after_heading = False
        p_idx += 1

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
    no_covers: bool = False,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Fixed-Layout EPUB3 preserving exact book spread parity + parallel rendering."""
    t0 = time.time()
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    doc = open_pdf(pdf_path)
    try:
        n = len(doc)
        born_dig_frac = sum(1 for p in forensics.pages if p.born_digital_text) / max(1, n)
        doc_lang = _sample_embedded_lang(doc, fallback=normalizer.language)
        normalizer.set_language(doc_lang)
        ocr_lang = tesseract_lang_for_iso(doc_lang, tessdata_dir)
        standalone_doc = _is_standalone_document(forensics, born_dig_frac, no_covers=no_covers)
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
            lang=ocr_lang,
            workers=min(workers, 8),
            do_deskew=False,
            bleed_strength=bleed_strength,
            tessdata_dir=tessdata_dir,
            use_cache=use_cache,
        )

        cover_info = save_cover_image(doc, work_dir / "cover.jpg", page_index=0, max_width=1280, jpeg_quality=86)
        cover_bytes = Path(cover_info["path"]).read_bytes()

        front_texts = {
            p: ocr_res[p].plain_text()
            for p in sorted(ocr_res)
            if p <= 16 and forensics.pages[p - 1].role != "ia_boilerplate"
        }
        colophon_texts = {
            p: ocr_res[p].plain_text()
            for p in sorted(ocr_res)
            if forensics.pages[p - 1].role != "ia_boilerplate"
            and (
                forensics.pages[p - 1].role == "colophon"
                or p in (8, 12, n - 2, n - 3, n - 5, n - 6)
                or (
                    (p <= 10 or p >= n - 4)
                    and bool(re.search(r"primera\s+edici[oó]n|d\.?\s*r\.?\s*©|isbn|termin[oó]\s+de\s+imprimir", ocr_res[p].plain_text(), re.I))
                )
            )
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
            if p <= 24 and TOC_HEAD_MULTILANG_RE.search(txt[:300]) and not is_alphabetical_name_index_page(txt):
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
                if 1 <= f <= n + 40 and -40 <= (i + 1 - f) <= 200:
                    offset_votes.append((i + 1) - f)
        offset = max(set(offset_votes), key=offset_votes.count) if offset_votes else 2

        toc_margin_hints: dict[int, dict[str, list[tuple[float, str]]]] = {}
        if toc_pages_info and born_dig_frac < 0.80:
            recovered_toc_info: list[tuple[int, list[LineBox], float]] = []
            for tp_pno, tp_lines, tp_w in toc_pages_info:
                try:
                    rgb_toc = render_page_rgb(doc, tp_pno - 1, dpi=240)
                    _rec_lns, _rec_ev = recover_toc_page_lines(
                        rgb_toc,
                        tp_w,
                        toc_heights[tp_pno],
                        tp_lines,
                        normalizer,
                        lang=ocr_lang,
                        pdf_page=tp_pno,
                    )
                    recovered_toc_info.append((tp_pno, _rec_lns or tp_lines, tp_w))
                    _m_hints = ocr_toc_margin_hints(pdf_path, tp_pno - 1, dpi=300, lang=ocr_lang)
                    if _m_hints:
                        toc_margin_hints[tp_pno] = _m_hints
                except Exception as exc_toc_fxl:
                    record_pipeline_error("toc", "recover_toc_failed", exc_toc_fxl, work_dir=work_dir, level="warn", extra={"pdf_page": tp_pno})
                    recovered_toc_info.append((tp_pno, tp_lines, tp_w))
            toc_pages_info = recovered_toc_info
        toc_entries = parse_printed_toc(
            toc_pages_info,
            normalizer,
            offset=offset,
            margin_hints_by_page=toc_margin_hints,
            page_heights_by_page=toc_heights,
        )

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
        last_nav_p = 1
        for te in toc_entries:
            target_p = te.pdf_page if te.pdf_page and 1 <= te.pdf_page <= n else None
            if target_p and target_p >= last_nav_p:
                href = f"page_{target_p:03d}.xhtml"
                nav_entries.append((te.title, href, te.level))
                seen_targets.add(href)
                last_nav_p = target_p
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
        "warnings": fxl_warnings,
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
    use_cache: bool = True,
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
        doc_lang = _sample_embedded_lang(doc, fallback=normalizer.language)
        normalizer.set_language(doc_lang)
        ocr_lang = tesseract_lang_for_iso(doc_lang, tessdata_dir)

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
            f"  [OCR] Target={len(ocr_indices)}/{n} pages (mode={ocr_mode}, lang={ocr_lang}, dpi={dpi}, workers={workers}, two_col={is_two_col}, dewarp={do_dewarp})",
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
            lang=ocr_lang,
            workers=workers,
            check_osd_pages=osd_pages,
            do_deskew=True,
            do_dewarp=do_dewarp,
            bleed_strength=bleed_strength,
            tessdata_dir=tessdata_dir,
            skip_bg_norm=skip_bg_norm,
            use_cache=use_cache,
            allow_targeted_escalation=True,
            enable_vlm_escalation=True,
        )

        # Stage-2 RapidOCR Latin PP-OCRv5 + token-level consensus on flagged reflow pages
        reflow_recovery_events: list[dict[str, Any]] = []
        esc_jobs_r: list[tuple[str, int, list[list[int]], int, int, float, float, list[dict[str, Any]]]] = []
        if normalizer.language == "es":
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
                gray_fn, res_p.lines, res_p.width, res_p.height, missing_nums, lang=ocr_lang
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
        born_dig_frac_r = sum(1 for p in forensics.pages if p.born_digital_text) / max(1, n)
        standalone_doc_r = _is_standalone_document(forensics, born_dig_frac_r, no_covers=no_covers)
        back_lines = [] if standalone_doc_r else (ocr_pages[n].lines if n in ocr_pages else [])
        meta = extract_metadata_cascade(forensics, doc, back_lines, front_texts, col_pages, normalizer)
        meta.language = doc_lang

        title_text = "\n".join(
            ocr_pages[p].plain_text()
            for p in range(1, min(8, n + 1))
            if p in ocr_pages and len(ocr_pages[p].plain_text()) <= 850
        )
        for pno, ctxt in col_pages.items():
            for m_bad in re.finditer(r"ISBN\s*[:\-]?\s*(97[89][-\s]?\d{1,5}[-\s]?\d{1,7}[-\s]?\d{1,6}[-\s]?\d)", ctxt, re.I):
                raw_d = re.sub(r"\D", "", m_bad.group(1))
                if all(r["isbn"] != raw_d for r in meta.isbn_all):
                    meta.provenance.append(f"Flagged printed ISBN failing GS1 mod-10 checksum on pdf p.{pno}: {m_bad.group(1).strip()}")
        cover_txt = ocr_pages[1].plain_text() if 1 in ocr_pages else ""
        # Sparse cover/title font-drop split (handles ClearScan fs=1.0 via visual bbox height)
        for p_cov in range(1, min(6, n + 1)):
            if p_cov not in ocr_pages or not ocr_pages[p_cov].lines:
                continue
            if len(ocr_pages[p_cov].lines) <= 12:
                sp_t, sp_auths = split_cover_title_and_author(ocr_pages[p_cov].lines, ocr_pages[p_cov].height)
                if sp_auths and not meta.authors:
                    meta.authors.extend(sp_auths)
                    meta.provenance.append(f"author split from sparse cover p.{p_cov}: {sp_auths}")
                if sp_t and (not meta.title or is_truncated_title_string(meta.title) or (sp_auths and any(a.lower() in meta.title.lower() for a in sp_auths))):
                    if len(sp_t) >= 4:
                        meta.title = sp_t
                        meta.provenance.append(f"title split from sparse cover p.{p_cov}: '{sp_t}'")
                if sp_auths:
                    break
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
            is_toc_by_text = (p.pdf_page <= 24 or p.pdf_page >= n - 30) and (
                bool(TOC_HEAD_MULTILANG_RE.search(txt[:300]))
                or (len(re.findall(r"(?:cap[ií]tulo|chapter)\s+[ivxlcdm\d]+", txt, re.I)) >= 4 and len(re.findall(r"\.{3,}|…|\b\d{1,3}\s*$", txt, re.M)) >= 3)
            )
            if (is_toc_by_text or p.role == "toc" or ((p.pdf_page - 1) in toc_pnos and _is_toc_continuation_text(txt))) and len(txt) >= 120:
                toc_pnos.add(p.pdf_page)
                toc_pages_info.append((p.pdf_page, ocr_pages[p.pdf_page].lines, ocr_pages[p.pdf_page].width))
                toc_heights[p.pdf_page] = ocr_pages[p.pdf_page].height

        recovery_events: list[dict[str, Any]] = list(reflow_recovery_events)
        margin_hints: dict[int, dict[str, list[tuple[float, str]]]] = {}
        if 1 <= len(toc_pages_info) <= 3:
            for pno, _lns, _pw in toc_pages_info:
                margin_hints[pno] = ocr_toc_margin_hints(pdf_path, pno - 1, dpi=300, lang=ocr_lang)
        elif 4 <= len(toc_pages_info) <= 24:
            toc_rec_cache = work_dir / "toc_recovery_cache.jsonl"
            toc_fp = build_cache_fingerprint(
                engine_name="toc_recovery",
                model_version="tesseract-5+rapidocr-ppocrv5",
                dpi=220,
                pdf_path=pdf_path,
                preprocessing_flags={"lang": ocr_lang, "n_toc_pages": len(toc_pages_info)},
            )
            toc_ok = validate_or_reset_cache(toc_rec_cache, toc_fp, use_cache=use_cache, component="toc_recovery_cache")
            toc_rec_map = load_jsonl_cache_records(toc_rec_cache, "pdf_page", component="toc_recovery_cache") if toc_ok else {}
            toc_todo = [(pno, lns, pw) for pno, lns, pw in toc_pages_info if pno not in toc_rec_map]
            fresh_toc_res: dict[int, tuple[list[LineBox], dict[str, Any] | None]] = {}
            if len(toc_todo) >= 2:
                toc_workers = max(1, min(workers, 4, len(toc_todo)))
                toc_jobs = [
                    (str(pdf_path), pno, pw, toc_heights[pno], [asdict(x) for x in lns], ocr_lang)
                    for pno, lns, pw in toc_todo
                ]
                with ProcessPoolExecutor(max_workers=toc_workers) as pool:
                    for pno_r, l_dicts, ev_r in pool.map(_worker_toc_recover, toc_jobs):
                        fresh_toc_res[pno_r] = ([LineBox(**x) for x in l_dicts], ev_r)
            elif len(toc_todo) == 1:
                pno, lns, pw = toc_todo[0]
                rgb_toc = render_page_rgb(doc, pno - 1, dpi=220)
                win_lns, ev = recover_toc_page_lines(
                    rgb_toc, pw, toc_heights[pno], lns, normalizer, lang=ocr_lang, pdf_page=pno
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
            bms = filter_junk_bookmarks(extract_pdf_bookmarks(doc))
            if bms:
                eff_off = offset if offset is not None else 0
                toc_entries = [
                    TocEntry(
                        title=bt,
                        printed_page=max(1, bp - eff_off),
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
                    rot, recovered_cap = resolve_plate_orientation_dual_angle(rgb_tmp, osd_rot, normalizer, lang=ocr_lang)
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

        # Identify scanned copyright/imprint pages already routed to colophon.xhtml so they stay out of ch_001
        front_colophon_pnos: set[int] = set()
        for pno_c, ctxt in col_pages.items():
            if 2 <= pno_c <= 8 and pno_c not in toc_pnos and len(ctxt) <= 1200:
                if re.search(r"derechos\s+reservados|copyright\s*©|all\s+rights\s+reserved|impreso\s+y\s+hecho\s+en|printed\s+and\s+made\s+in|\bisbn\b|primera\s+edici[oó]n", ctxt, re.I):
                    front_colophon_pnos.add(pno_c)

        body_pages = [
            cp for cp in cleaned_pages
            if first_body_pno <= cp.pdf_page <= last_body_pno
            and cp.pdf_page not in toc_pnos
            and cp.pdf_page not in name_index_pnos
            and cp.pdf_page not in front_colophon_pnos
            and (
                forensics.pages[cp.pdf_page - 1].role not in skip_roles
                or (cp.pdf_page == 1 and (no_covers or p1_has_body_reflow))
                or (cp.pdf_page == n and (no_covers or has_endnote_last_reflow))
            )
            and cp.pdf_page not in plate_assets_by_pdf_page
        ]
        body_pages = merge_cross_page_paragraphs(body_pages, normalizer)

        toc_by_pdf_page: dict[int, TocEntry] = {}
        toc_by_printed_page: dict[int, TocEntry] = {}
        for te in toc_entries:
            # Guard against front-matter Roman numerals misread as Arabic (e.g. `INTRODUCCIÓN VII` -> body p.7!)
            if te.printed_page is not None and te.printed_page <= 15 and re.match(r"^(?:introducci|pr[oó]logo|presentaci)", te.title.strip(), re.I):
                continue
            if te.printed_page is not None and te.printed_page not in toc_by_printed_page:
                toc_by_printed_page[te.printed_page] = te
            if te.pdf_page and te.pdf_page not in toc_by_pdf_page:
                toc_by_pdf_page[te.pdf_page] = te

        def _match_toc_entry_for_para(text_val: str, pdf_pno: int, used_titles: set[str]) -> TocEntry | None:
            cand = strip_leader_noise(text_val).strip()
            if not cand or len(cand) > 130 or not toc_entries:
                return None
            from rapidfuzz import fuzz as _rf_fuzz

            c_low = strip_accents(cand.lower())
            c_num = _leading_chapter_num(cand)
            best_te: TocEntry | None = None
            best_sc = 0.0
            for te in toc_entries:
                if te.title in used_titles:
                    continue
                t_low = strip_accents(te.title.lower())
                if len(t_low) < 4:
                    continue
                t_num = _leading_chapter_num(te.title)
                # Never cross-match mismatched Roman/Arabic chapter numerals (e.g. `II.` vs `IV.`)
                if c_num is not None and t_num is not None and c_num != t_num:
                    continue
                if te.pdf_page is not None:
                    if abs(te.pdf_page - pdf_pno) > 4:
                        continue
                    sc = float(_rf_fuzz.token_set_ratio(c_low, t_low))
                    if sc >= 76.0 and sc > best_sc and len(c_low) <= max(len(t_low) * 2.1, len(t_low) + 25):
                        best_sc = sc
                        best_te = te
                else:
                    # Without a verified target page, forbid loose fuzzy matching across the whole book!
                    if c_num is not None and t_num == c_num:
                        sc = float(_rf_fuzz.ratio(c_low, t_low))
                        if sc >= 82.0 and sc > best_sc:
                            best_sc = sc
                            best_te = te
                    else:
                        sc = float(_rf_fuzz.ratio(c_low, t_low))
                        if sc >= 92.0 and sc > best_sc:
                            best_sc = sc
                            best_te = te
            return best_te

        if standalone_doc_r:
            assets = [a for a in assets if a.id != "cover-img"]
            chapters: list[EpubChapter] = []
        else:
            chapters = [
                EpubChapter(
                    id="cover",
                    filename="cover.xhtml",
                    title=_lbl(meta.language, "cover"),
                    body_html=f'    <div class="cover-page"><img src="images/cover.jpg" alt="{_esc(meta.title)} — {_lbl(meta.language, "cover")}"/></div>',
                ),
                EpubChapter(
                    id="titlepage",
                    filename="title.xhtml",
                    title=_lbl(meta.language, "titlepage"),
                    body_html=make_title_page_html(meta),
                ),
                EpubChapter(
                    id="synopsis",
                    filename="synopsis.xhtml",
                    title=_lbl(meta.language, "synopsis"),
                    body_html=make_synopsis_html(meta),
                ),
            ]
        if col_pages and not standalone_doc_r:
            col_html_parts = [f'    <section class="colophon"><h1>{_esc(_lbl(meta.language, "colophon"))}</h1>']
            for pno in sorted(col_pages):
                for ln in col_pages[pno].splitlines():
                    t = normalizer.normalize_line(ln)
                    if len(t) >= 3:
                        col_html_parts.append(f"      <p>{_esc(t)}</p>")
            col_html_parts.append("    </section>")
            chapters.append(EpubChapter(id="colophon", filename="colophon.xhtml", title=_lbl(meta.language, "colophon"), body_html="\n".join(col_html_parts), in_toc=False))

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
            te_here = (
                toc_by_printed_page.get(cp.printed_page)
                if cp.printed_page is not None and cp.printed_page in toc_by_printed_page
                else (toc_by_pdf_page.get(cp.pdf_page) if cp.printed_page is None else None)
            )
            if te_here and te_here.title in used_toc_split_titles:
                te_here = None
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
                    t_num_f = _leading_chapter_num(te_here.title)
                    if t_num_f is not None:
                        seen_ch_heading_norms.add(f"__num__:{t_num_f}")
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
                    h_num_k = _leading_chapter_num(h_main)
                    cur_num_k = _leading_chapter_num(cur_sec["title"])
                    # Skip splitting when a body heading or matched TOC entry repeats the active/adjacent chapter
                    same_num_active = (h_num_k is not None and cur_num_k is not None and h_num_k == cur_num_k)
                    same_norm_near = (h_norm_k in seen_ch_heading_norms and len(cur_sec["pdf_pages"]) < 6)
                    if same_num_active or same_norm_near:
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

        # Filter isolated half-title / publisher-imprint blocks from `ch_001` opening prose
        if sec_list and not standalone_doc_r:
            filtered_p0: list[CleanParagraph] = []
            for p_idx, p0 in enumerate(sec_list[0]["paras"]):
                if (
                    p0.kind == "p"
                    and (p0.pdf_page or 0) <= 5
                    and len(filtered_p0) <= 3
                    and (is_half_title_or_imprint_block(p0.text) or (p_idx == 0 and any(p0.text.strip().lower() == a.lower() for a in meta.authors)))
                ):
                    continue
                filtered_p0.append(p0)
            if filtered_p0:
                sec_list[0]["paras"] = filtered_p0

        if sec_list and sec_list[0]["title"] == "Inicio":
            sec_list[0]["title"] = meta.title if standalone_doc_r else _lbl(meta.language, "intro")
            sec_list[0]["paras"].insert(0, CleanParagraph(text=sec_list[0]["title"], kind="h1"))

        plate_ch_href = None
        if plate_assets_by_pdf_page:
            pl_html = [f'    <section class="plates"><h1>{_esc(_lbl(meta.language, "plates"))}</h1>']
            for ppno in sorted(plate_assets_by_pdf_page):
                href, cap = plate_assets_by_pdf_page[ppno]
                pl_html.append(f'      <figure class="plate-figure"><img src="{_esc(href)}" alt="{_esc(cap)}"/><figcaption class="caption">{_esc(cap)}</figcaption></figure>')
            pl_html.append("    </section>")
            plate_ch_href = "plates.xhtml"
            chapters.append(EpubChapter(id="plates", filename=plate_ch_href, title=_lbl(meta.language, "plates"), body_html="\n".join(pl_html)))

        page_list: list[tuple[str, str]] = []
        nav_entries: list[tuple[str, str, int]] = [] if standalone_doc_r else [
            (_lbl(meta.language, "cover"), "cover.xhtml", 1),
            (_lbl(meta.language, "synopsis"), "synopsis.xhtml", 1),
        ]
        if plate_ch_href:
            nav_entries.append((_lbl(meta.language, "plates"), plate_ch_href, 1))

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
        design_profile_r = detect_book_design_profile(pdf_path)
        print(
            f"  [Design] font={design_profile_r.font_class} ({design_profile_r.dominant_font_name or 'scanned'}) "
            f"para={design_profile_r.paragraph_style} accent={design_profile_r.accent_hex}",
            flush=True,
        )
        divider_pnos_r: set[int] = {
            pno_d
            for pno_d, res_d in ocr_pages.items()
            if pno_d not in toc_pnos
            and pno_d not in name_index_pnos
            and pno_d not in front_colophon_pnos
            and is_sparse_divider_page(res_d.lines, res_d.width, res_d.height)
        }
        custom_css_r = render_dynamic_epub_css(REFLOW_CSS, design_profile_r)
        for idx, s in enumerate(merged_secs, start=1):
            fname = f"ch_{idx:03d}.xhtml"
            cid = f"ch-{idx:03d}"
            body_html, n_fn_links = _render_paragraphs_html(
                s["paras"], s["footnotes"], s.get("plates"), divider_pnos=divider_pnos_r
            )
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
            chapters.append(EpubChapter(id="orig-toc", filename="original_index.xhtml", title=_lbl(meta.language, "orig_toc"), body_html="\n".join(orig_toc_html)))
            nav_entries.append((_lbl(meta.language, "orig_toc"), "original_index.xhtml", 1))
            toc_landmark_href = "original_index.xhtml"

        if meta.description and not standalone_doc_r:
            bc_html = make_synopsis_html(meta) + f'\n    <p class="back-note">pdf2epub-local · {_esc(meta.archive_url or forensics.filename or pdf_path.name)}.</p>'
            chapters.append(EpubChapter(id="backnote", filename="back_cover_info.xhtml", title=_lbl(meta.language, "backnote"), body_html=bc_html))
            nav_entries.append((_lbl(meta.language, "backnote"), "back_cover_info.xhtml", 1))

        first_body_href = "ch_001.xhtml" if merged_secs else ("synopsis.xhtml" if not standalone_doc_r else chapters[0].filename)
        if standalone_doc_r:
            landmarks = [
                ("bodymatter", _lbl(meta.language, "text"), first_body_href),
            ]
        else:
            landmarks = [
                ("cover", _lbl(meta.language, "cover"), "cover.xhtml"),
                ("toc", _lbl(meta.language, "toc"), toc_landmark_href),
                ("bodymatter", _lbl(meta.language, "text"), first_body_href),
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
            cover_asset_id="" if standalone_doc_r else "cover-img",
            custom_css=custom_css_r,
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
        "design_profile": asdict(design_profile_r),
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
    use_cache: bool = True,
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
        doc_lang = _sample_embedded_lang(doc, fallback=normalizer.language)
        normalizer.set_language(doc_lang)
        ocr_lang = tesseract_lang_for_iso(doc_lang, tessdata_dir)
        standalone_doc = _is_standalone_document(forensics, born_dig_frac, no_covers=no_covers)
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
            lang=ocr_lang,
            workers=min(workers, 8),
            do_deskew=False,
            bleed_strength=bleed_strength,
            tessdata_dir=tessdata_dir,
            use_cache=use_cache,
        )

        cover_info = save_cover_image(doc, work_dir / "cover.jpg", page_index=0, max_width=1280, jpeg_quality=86)
        cover_bytes = Path(cover_info["path"]).read_bytes()

        front_texts = {p: ocr_res[p].plain_text() for p in sorted(ocr_res) if p <= 16}
        colophon_texts = {
            p: ocr_res[p].plain_text()
            for p in sorted(ocr_res)
            if forensics.pages[p - 1].role == "colophon" or p in (12, n - 5, n - 6)
        }
        back_lines = [] if standalone_doc else (ocr_res[n].lines if n in ocr_res else [])
        meta = extract_metadata_cascade(forensics, doc, back_lines, front_texts, colophon_texts, normalizer)
        meta.language = doc_lang
        title_text = "\n".join(ocr_res[p].plain_text() for p in sorted(ocr_res) if 1 <= p <= 11 and forensics.pages[p - 1].role != "ia_boilerplate" and len(ocr_res[p].plain_text()) <= 850)
        for p_cov in range(1, min(6, n + 1)):
            if p_cov not in ocr_res or not ocr_res[p_cov].lines:
                continue
            if len(ocr_res[p_cov].lines) <= 12:
                sp_t, sp_auths = split_cover_title_and_author(ocr_res[p_cov].lines, ocr_res[p_cov].height)
                if sp_auths and not meta.authors:
                    meta.authors.extend(sp_auths)
                    meta.provenance.append(f"author split from sparse cover p.{p_cov}: {sp_auths}")
                if sp_t and (not meta.title or is_truncated_title_string(meta.title) or (sp_auths and any(a.lower() in meta.title.lower() for a in sp_auths))):
                    if len(sp_t) >= 4:
                        meta.title = sp_t
                        meta.provenance.append(f"title split from sparse cover p.{p_cov}: '{sp_t}'")
                if sp_auths:
                    break
        _enrich_metadata_from_title_and_colophon(meta, title_text, "\n".join(colophon_texts.values()), forensics)

        toc_pages_info: list[tuple[int, list[LineBox], float]] = []
        toc_heights: dict[int, float] = {}
        toc_pnos: set[int] = set()
        for p in sorted(ocr_res):
            txt = ocr_res[p].plain_text()
            if p <= 24 and not is_alphabetical_name_index_page(txt):
                has_toc_head_top = bool(TOC_HEAD_MULTILANG_RE.search(txt[:300]))
                has_toc_head_lower = bool(
                    TOC_HEAD_MULTILANG_RE.search(txt) and _is_toc_continuation_text(txt)
                )
                is_toc_cont = (p - 1) in toc_pnos and _is_toc_continuation_text(txt)
                if has_toc_head_top or has_toc_head_lower or is_toc_cont:
                    toc_pnos.add(p)
                    toc_pages_info.append((p, ocr_res[p].lines, ocr_res[p].width))
                    toc_heights[p] = ocr_res[p].height

        folio_sample_pairs: list[tuple[int, int]] = []
        scan_step = max(1, (n - 18) // 160) if n > 180 else 1
        for i in range(16, max(16, n - 2), scan_step):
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
                r"(?:^|\n)(\d{1,4})\s+[A-ZÁÉÍÓÚÜÑ]|(?:^|\n)(\d{1,4})\s*$",
                txt[:200],
            )
            if m:
                f = int(m.group(1) or m.group(2))
                if 1 <= f <= n + 40 and -120 <= (i + 1 - f) <= 120:
                    folio_sample_pairs.append((i + 1, f))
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
        cons_off = compute_consensus_folio_offset(folio_sample_pairs, max_abs_offset=120)
        offset = cons_off if cons_off is not None else (0 if is_text_article else 2)
        toc_margin_hints_hyb: dict[int, dict[str, list[tuple[float, str]]]] = {}
        if toc_pages_info and born_dig_frac < 0.80:
            recovered_toc_hyb: list[tuple[int, list[LineBox], float]] = []
            for tp_pno, tp_lines, tp_w in toc_pages_info:
                try:
                    rgb_toc = render_page_rgb(doc, tp_pno - 1, dpi=240)
                    _rec_lns, _rec_ev = recover_toc_page_lines(
                        rgb_toc,
                        tp_w,
                        toc_heights[tp_pno],
                        tp_lines,
                        normalizer,
                        lang=ocr_lang,
                        pdf_page=tp_pno,
                    )
                    recovered_toc_hyb.append((tp_pno, _rec_lns or tp_lines, tp_w))
                    _m_hints = ocr_toc_margin_hints(pdf_path, tp_pno - 1, dpi=300, lang=ocr_lang)
                    if _m_hints:
                        toc_margin_hints_hyb[tp_pno] = _m_hints
                except Exception as exc_toc:
                    record_pipeline_error("toc", "recover_toc_failed", exc_toc, work_dir=work_dir, level="warn", extra={"pdf_page": tp_pno})
                    recovered_toc_hyb.append((tp_pno, tp_lines, tp_w))
            toc_pages_info = recovered_toc_hyb
        toc_entries = parse_printed_toc(
            toc_pages_info,
            normalizer,
            offset=offset,
            margin_hints_by_page=toc_margin_hints_hyb,
            page_heights_by_page=toc_heights,
        )
        bookmarks_used = 0
        if not toc_entries:
            bms = filter_junk_bookmarks(extract_pdf_bookmarks(doc))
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
        hyb_fp = build_cache_fingerprint(
            engine_name="hybrid_pp_doc_layoutv3+masked_ocr",
            model_version="pp_doc_layoutv3+tesseract-5+rapidocr-ppocrv5",
            dpi=240,
            pdf_path=pdf_path,
            preprocessing_flags={
                "lang": ocr_lang,
                "max_page_width": max_page_width,
                "jpeg_quality": jpeg_quality,
                "bleed_strength": bleed_strength,
            },
        )
        hyb_ok = validate_or_reset_cache(hybrid_cache_path, hyb_fp, use_cache=use_cache, component="hybrid_cache")
        hybrid_pages = load_hybrid_cache(hybrid_cache_path) if hyb_ok else {}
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
        design_profile_h = detect_book_design_profile(pdf_path)
        print(
            f"  [Design] font={design_profile_h.font_class} ({design_profile_h.dominant_font_name or 'scanned'}) "
            f"para={design_profile_h.paragraph_style} accent={design_profile_h.accent_hex}",
            flush=True,
        )
        custom_css_h = render_dynamic_epub_css(REFLOW_CSS, design_profile_h)
        table_meta_by_pno: dict[int, list[dict[str, Any]]] = {}
        tables_extracted_count = 0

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
                            content_hash=str(ni.get("content_hash", "")),
                        )
                        for i, ni in enumerate(nat_imgs, start=1)
                    ]
                    from .ocr import extract_embedded_lines

                    _pw2, _ph2, emb_lines = extract_embedded_lines(doc, pno - 1)
                    emb_lines, rec_ev = _recover_embedded_lines_if_spaced(
                        pdf_path, doc, pno, emb_lines, figures, float(pw_pt), float(ph_pt),
                        normalizer, is_two_col=(page_prof.cols_est >= 2), ocr_lang=ocr_lang,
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
                    from .pdf_backend import extract_page_words_and_text as _epw_tbl

                    _pw2, _ph2, emb_lines = extract_embedded_lines(doc, pno - 1)
                    emb_lines, rec_ev = _recover_embedded_lines_if_spaced(
                        pdf_path, doc, pno, emb_lines, [], float(pw_pt), float(ph_pt),
                        normalizer, is_two_col=(page_prof.cols_est >= 2), ocr_lang=ocr_lang,
                    )
                    if layout_engine is not None and emb_lines:
                        try:
                            rgb_tbl = render_page_rgb(doc, pno - 1, dpi=110)
                            th_px, tw_px = rgb_tbl.shape[:2]
                            out_tbl = layout_engine(cv2.cvtColor(rgb_tbl, cv2.COLOR_RGB2BGR))
                            _pw_t, _ph_t, _r_t, _txt_t, page_words = _epw_tbl(doc, pno - 1)
                            t_boxes_pt: list[list[float]] = []
                            for tb_raw, t_cls, t_sc in zip(out_tbl.boxes, out_tbl.class_names, out_tbl.scores):
                                cn = str(t_cls).lower()
                                if cn not in ("table", "image") or float(t_sc) < 0.55:
                                    continue
                                bx0, by0, bx1, by1 = [float(v) for v in tb_raw]
                                area_f = ((bx1 - bx0) * (by1 - by0)) / max(1.0, float(tw_px * th_px))
                                if area_f < 0.04 or (bx1 - bx0) < tw_px * 0.30 or (by1 - by0) < th_px * 0.08:
                                    continue
                                bp = [
                                    round(bx0 * float(pw_pt) / tw_px, 1),
                                    round(by0 * float(ph_pt) / th_px, 1),
                                    round(bx1 * float(pw_pt) / tw_px, 1),
                                    round(by1 * float(ph_pt) / th_px, 1),
                                ]
                                in_words = [
                                    wd for wd in page_words
                                    if (wd.text or "").strip()
                                    and bp[0] - 2 <= 0.5 * (wd.x0 + wd.x1) <= bp[2] + 2
                                    and bp[1] - 2 <= 0.5 * (wd.y0 + wd.y1) <= bp[3] + 2
                                ]
                                if cn == "image" and len(in_words) < 8:
                                    continue
                                if len(in_words) >= 6:
                                    t_boxes_pt.append(bp)
                            if t_boxes_pt:
                                t_boxes_pt.sort(key=lambda b: b[1])
                                p_tables: list[dict[str, Any]] = []
                                kept_lines: list[LineBox] = []
                                for ln in emb_lines:
                                    xc_l = 0.5 * (ln.x0 + ln.x1)
                                    yc_l = 0.5 * (ln.y0 + ln.y1)
                                    if any(bp[0] - 2 <= xc_l <= bp[2] + 2 and bp[1] - 2 <= yc_l <= bp[3] + 2 for bp in t_boxes_pt):
                                        continue
                                    kept_lines.append(ln)
                                for ti, bp in enumerate(t_boxes_pt, start=1):
                                    html_tbl = build_clean_html_table_from_words(page_words, bp)
                                    alt_lines = [
                                        ln.text.strip()
                                        for ln in emb_lines
                                        if bp[0] - 2 <= 0.5 * (ln.x0 + ln.x1) <= bp[2] + 2
                                        and bp[1] - 2 <= 0.5 * (ln.y0 + ln.y1) <= bp[3] + 2
                                        and ln.text.strip()
                                    ]
                                    if html_tbl:
                                        p_tables.append({"bbox_pt": bp, "html": html_tbl, "img_file": "", "alt_text": ""})
                                    else:
                                        tfname = f"table_{pno:03d}_{ti}.jpg"
                                        tw_o, th_o = save_table_crop_jpeg(doc, pno - 1, bp, fig_dir / tfname, dpi=200)
                                        p_tables.append({
                                            "bbox_pt": bp,
                                            "html": "",
                                            "img_file": tfname,
                                            "width": tw_o,
                                            "height": th_o,
                                            "alt_text": " ".join(alt_lines),
                                        })
                                    tables_extracted_count += 1
                                table_meta_by_pno[pno] = p_tables
                                emb_lines = kept_lines
                        except Exception as exc_t:
                            record_pipeline_error("design_style", "hybrid_table_extract_failed", exc_t, work_dir=work_dir, level="warn", extra={"pdf_page": pno})
                    if emb_lines or pno in table_meta_by_pno:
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

                # Detect ruled/bordered tables & ONNX tables on scanned pages, mask them from body OCR,
                # and extract cleanly as semantic HTML <table> or crisp table figure crop.
                tbl_boxes_px = detect_bordered_tables(
                    rgb,
                    layout_boxes=lres.boxes,
                    layout_classes=lres.class_names,
                    layout_scores=lres.scores,
                )
                # Drop any table box that overlaps an already-extracted figure heavily
                filtered_tbl_boxes: list[list[float]] = []
                for tb_px in tbl_boxes_px:
                    ov_fig = False
                    for fb in used_boxes:
                        ix0, iy0 = max(tb_px[0], fb[0]), max(tb_px[1], fb[1])
                        ix1, iy1 = min(tb_px[2], fb[2]), min(tb_px[3], fb[3])
                        if ix1 > ix0 and iy1 > iy0:
                            inter_a = (ix1 - ix0) * (iy1 - iy0)
                            t_a = max(1.0, (tb_px[2] - tb_px[0]) * (tb_px[3] - tb_px[1]))
                            if inter_a / t_a >= 0.45:
                                ov_fig = True
                                break
                    if not ov_fig:
                        filtered_tbl_boxes.append(tb_px)
                if filtered_tbl_boxes:
                    rgb_tbl_hi = render_page_rgb(doc, pno - 1, dpi=220)
                    p_tables_sc: list[dict[str, Any]] = []
                    for ti_sc, tb_px in enumerate(filtered_tbl_boxes, start=1):
                        used_boxes.append([float(tb_px[0]), float(tb_px[1]), float(tb_px[2]), float(tb_px[3])])
                        try:
                            t_item = extract_scanned_table_item(
                                rgb_tbl_hi,
                                tb_px,
                                lw,
                                lh,
                                float(pw_pt),
                                float(ph_pt),
                                fig_dir,
                                pno,
                                ti_sc,
                                lang=ocr_lang,
                                jpeg_quality=jpeg_quality,
                            )
                            p_tables_sc.append(t_item)
                            tables_extracted_count += 1
                        except Exception as exc_st:
                            record_pipeline_error("layout_onnx", "scanned_table_extract_failed", exc_st, work_dir=work_dir, level="warn", extra={"pdf_page": pno})
                    if p_tables_sc:
                        table_meta_by_pno[pno] = p_tables_sc

                meta_by_pno[pno] = (float(pw_pt), float(ph_pt), lw, lh, is_two_col, figures, cap_boxes, "flattened_raster")
                ocr_jobs.append((str(pdf_path), pno, used_boxes, lw, lh, float(pw_pt), float(ph_pt), ocr_lang, is_narrow))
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
                            str(pdf_path), pno, [fg.bbox_px for fg in figures] + [[int(round(t["bbox_pt"][0] * lw / max(1.0, pw_pt))), int(round(t["bbox_pt"][1] * lh / max(1.0, ph_pt))), int(round(t["bbox_pt"][2] * lw / max(1.0, pw_pt))), int(round(t["bbox_pt"][3] * lh / max(1.0, ph_pt)))] for t in table_meta_by_pno.get(pno, []) if len(t.get("bbox_pt", [])) == 4], lw, lh,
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
                        tables=table_meta_by_pno.get(pno, []),
                    )
                    hybrid_pages[pno] = hres
                    save_hybrid_cache_line(hybrid_cache_path, hres)

        for pno in sorted(hybrid_pages):
            if pno not in table_meta_by_pno and getattr(hybrid_pages[pno], "tables", None):
                table_meta_by_pno[pno] = list(hybrid_pages[pno].tables)
                tables_extracted_count += len(table_meta_by_pno[pno])
            ev = hybrid_pages[pno].recovery_event
            if ev:
                recovery_events.append(ev)

        # Extract caption lines overlapping `raw_caption_boxes` BEFORE column/prose assembly
        # so figure captions attach to their figures and NEVER fuse into adjacent column-end hyphens!
        from .ocr import PageTextResult

        ocr_map: dict[int, PageTextResult] = {}
        for pno, hres in hybrid_pages.items():
            prose_lines = list(hres.lines)
            if hres.raw_caption_boxes and hres.figures and hres.img_w > 0 and hres.img_h > 0:
                sx_c = hres.width_pt / float(hres.img_w)
                sy_c = hres.height_pt / float(hres.img_h)
                scaled_caps = [
                    [cb[0] * sx_c - 4.0, cb[1] * sy_c - 3.0, cb[2] * sx_c + 4.0, cb[3] * sy_c + 3.0]
                    for cb in hres.raw_caption_boxes
                    if len(cb) == 4
                ]
                kept_prose: list[LineBox] = []
                cap_hits_by_idx: dict[int, list[LineBox]] = {}
                for ln in hres.lines:
                    lxc = 0.5 * (ln.x0 + ln.x1)
                    lyc = 0.5 * (ln.y0 + ln.y1)
                    matched_ci: int | None = None
                    for ci, (cx0, cy0, cx1, cy1) in enumerate(scaled_caps):
                        if cx0 <= lxc <= cx1 and cy0 <= lyc <= cy1:
                            matched_ci = ci
                            break
                    if matched_ci is not None:
                        cap_hits_by_idx.setdefault(matched_ci, []).append(ln)
                    else:
                        kept_prose.append(ln)
                if cap_hits_by_idx:
                    prose_lines = kept_prose
                    for ci, c_lns in sorted(cap_hits_by_idx.items()):
                        c_lns.sort(key=lambda x: (x.y0, x.x0))
                        c_txt = re.sub(r"\s+", " ", " ".join(x.text.strip() for x in c_lns)).strip()
                        c_txt = re.sub(r"(\w)-\s+(\w)", r"\1\2", c_txt)
                        if len(c_txt) < 6:
                            continue
                        cb_cx0, cb_cy0, cb_cx1, cb_cy1 = scaled_caps[ci]
                        cb_xc = 0.5 * (cb_cx0 + cb_cx1)
                        cb_yc = 0.5 * (cb_cy0 + cb_cy1)
                        # Attach to nearest figure on the same page
                        best_fg = min(
                            hres.figures,
                            key=lambda fg: abs(0.5 * (fg.bbox_px[0] + fg.bbox_px[2]) * sx_c - cb_xc)
                            + abs(0.5 * (fg.bbox_px[1] + fg.bbox_px[3]) * sy_c - cb_yc),
                        )
                        if not best_fg.caption:
                            best_fg.caption = c_txt
                        elif c_txt not in best_fg.caption:
                            best_fg.caption = f"{best_fg.caption} {c_txt}"
            ocr_map[pno] = PageTextResult(
                pdf_page=pno,
                width=hres.width_pt,
                height=hres.height_pt,
                source="hybrid_masked_tesseract",
                score_selected=0.95 if prose_lines else 0.0,
                score_embedded=0.0,
                score_tesseract=0.95 if prose_lines else 0.0,
                deskew_angle=0.0,
                rotated_cw=0,
                lines=prose_lines,
            )
        cleaned_list, inferred_off = clean_pages_and_infer_offset(ocr_map, normalizer, is_two_col_book=is_two_col_book)
        if inferred_off is not None and abs(inferred_off) <= 120:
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

        assets: list[EpubAsset] = [] if standalone_doc else [
            EpubAsset(id="cover-img", href="images/cover.jpg", media_type="image/jpeg", data=cover_bytes, properties="cover-image")
        ]
        chapters: list[EpubChapter] = [] if standalone_doc else [
            EpubChapter(
                id="cover",
                filename="cover.xhtml",
                title=_lbl(meta.language, "cover"),
                body_html=f'    <div class="cover-page"><img src="images/cover.jpg" alt="{_esc(meta.title)} — {_lbl(meta.language, "cover")}"/></div>',
            ),
            EpubChapter(
                id="titlepage",
                filename="title.xhtml",
                title=_lbl(meta.language, "titlepage"),
                body_html=make_title_page_html(meta),
            ),
            EpubChapter(
                id="synopsis",
                filename="synopsis.xhtml",
                title=_lbl(meta.language, "synopsis"),
                body_html=make_synopsis_html(meta),
            ),
        ]

        # Filter repeating header/footer/logo boilerplate images appearing across many pages
        repeating_images_filtered = 0
        if len(hybrid_pages) >= 3:
            from hashlib import sha256 as _sha256_rep

            fig_page_sets: dict[str, set[int]] = {}
            for pno, hres in hybrid_pages.items():
                p_area = max(1.0, float(hres.img_w * hres.img_h))
                for fg in hres.figures:
                    if fg.is_full_bleed or fg.is_panorama:
                        continue
                    f_area = float(fg.width * fg.height)
                    if f_area / p_area >= 0.25:
                        continue
                    chash = fg.content_hash
                    if not chash:
                        fpath = fig_dir / fg.filename
                        if fpath.is_file():
                            chash = _sha256_rep(fpath.read_bytes()).hexdigest()[:20]
                            fg.content_hash = chash
                    if chash:
                        fig_page_sets.setdefault(chash, set()).add(pno)
            min_rep_pages = max(3, int(len(hybrid_pages) * 0.40))
            repeating_hashes = {h for h, pset in fig_page_sets.items() if len(pset) >= min_rep_pages}
            if repeating_hashes:
                for hres in hybrid_pages.values():
                    kept_figs = [fg for fg in hres.figures if fg.content_hash not in repeating_hashes]
                    repeating_images_filtered += len(hres.figures) - len(kept_figs)
                    hres.figures = kept_figs
                if repeating_images_filtered:
                    print(
                        f"  [Hybrid] Filtered {repeating_images_filtered} repeating header/footer/logo image instance(s)",
                        flush=True,
                    )

        # Assign each body page to a chapter bucket (with body-heading fallback when TOC/bookmarks are absent)
        first_toc_pno = toc_starts[0][0] if toc_starts else 1
        sections: list[dict[str, Any]] = []
        if toc_starts:
            cur: dict[str, Any] = {"title": _lbl(meta.language, "prelim") if first_toc_pno > 6 else _lbl(meta.language, "body"), "pages": []}
            toc_idx = 0
            for pno in sorted(hybrid_pages):
                if pno in consumed_odd_pnos:
                    continue
                if not is_text_article:
                    if pno < min(6, first_toc_pno):
                        continue
                    if pno < first_toc_pno and pno not in stitched_panos and not hybrid_pages[pno].figures:
                        continue
                while toc_idx < len(toc_starts) and pno >= toc_starts[toc_idx][0]:
                    if cur["pages"]:
                        sections.append(cur)
                        cur = {"title": toc_starts[toc_idx][1], "pages": []}
                    elif cur["title"] in (_lbl(meta.language, "prelim"), _lbl(meta.language, "body")):
                        cur["title"] = toc_starts[toc_idx][1]
                    toc_idx += 1
                cur["pages"].append(pno)
            if cur["pages"]:
                sections.append(cur)
        else:
            cur = {"title": meta.title if standalone_doc else _lbl(meta.language, "body"), "pages": []}
            for pno in sorted(hybrid_pages):
                if pno in consumed_odd_pnos:
                    continue
                cp_tmp = cleaned_by_pno.get(pno)
                paras_tmp = cp_tmp.body_paragraphs if cp_tmp else []
                split_title = ""
                if paras_tmp and len(cur["pages"]) >= 2:
                    for p_chk in paras_tmp[:3]:
                        is_h_c, hm_c, hs_c = _detect_chapter_heading(p_chk.text)
                        if is_h_c:
                            split_title = f"{hm_c}. {hs_c}" if hs_c else hm_c
                            break
                    if (
                        not split_title
                        and len(hybrid_pages) >= 20
                        and len(cur["pages"]) >= 8
                        and paras_tmp[0].kind == "h2"
                        and 4 <= len(paras_tmp[0].text.strip()) <= 90
                    ):
                        split_title = paras_tmp[0].text.strip()
                if split_title:
                    h_num_s = _leading_chapter_num(split_title)
                    cur_num_s = _leading_chapter_num(cur["title"])
                    s_norm = re.sub(r"[^a-z0-9]+", " ", strip_accents(split_title.lower())).strip()
                    c_norm = re.sub(r"[^a-z0-9]+", " ", strip_accents(cur["title"].lower())).strip()
                    if not (
                        (h_num_s is not None and cur_num_s is not None and h_num_s == cur_num_s)
                        or (s_norm == c_norm and len(cur["pages"]) <= 2)
                    ):
                        sections.append(cur)
                        cur = {"title": split_title, "pages": []}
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

        # Pre-index TOC entries by target PDF page so exact `#toc-NNN` anchors attach directly to rendered headings
        def _norm_toc_key(s: str) -> str:
            t_k = strip_accents(s or "").strip().lower()
            t_k = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+", "", t_k)
            # Strip inline/trailing footnote digits glued to letters or closing punctuation (keep standalone years like 1930)
            t_k = re.sub(r"(?<=[a-z.,;:»”\"')!?])\d{1,3}(?=$|[\s.,;:»”\"')!?])", "", t_k)
            t_k = re.sub(r"[^a-z0-9]+", " ", t_k).strip()
            return t_k

        toc_entries_by_pno: dict[int, list[tuple[int, TocEntry, str]]] = {}
        toc_anchor_hrefs: dict[int, str] = {}
        sumario_insert_idx = len(chapters)
        for ti_0, te in enumerate(toc_entries, start=1):
            if te.pdf_page is not None and te.pdf_page in pdf_to_printed:
                te.printed_page = pdf_to_printed.get(te.pdf_page, te.printed_page)
            if te.pdf_page is not None:
                toc_entries_by_pno.setdefault(te.pdf_page, []).append((ti_0, te, _norm_toc_key(te.title)))

        def _claim_toc_anchors(pno_c: int, cur_file: str, heading_text: str, *, allow_body_p: bool = False) -> list[str]:
            cands_t = toc_entries_by_pno.get(pno_c)
            if not cands_t:
                return []
            hn = _norm_toc_key(heading_text)
            if not hn:
                return []
            claimed: list[str] = []
            for ti_c, _te_c, tn in cands_t:
                if ti_c in toc_anchor_hrefs:
                    continue
                if allow_body_p:
                    matched = hn == tn or (len(tn) >= 12 and (hn.startswith(tn) or tn in hn or hn in tn))
                else:
                    matched = hn == tn or (len(tn) >= 10 and (tn in hn or hn in tn))
                if matched:
                    aid_t = f"toc-{ti_c:03d}"
                    toc_anchor_hrefs[ti_c] = f"{cur_file}#{aid_t}"
                    claimed.append(aid_t)
            return claimed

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
        nav_entries: list[tuple[str, str, int]] = [] if standalone_doc else [
            (_lbl(meta.language, "cover"), "cover.xhtml", 1),
            (_lbl(meta.language, "synopsis"), "synopsis.xhtml", 1),
        ]
        if toc_entries:
            nav_entries.append((_lbl(meta.language, "sumario"), "sumario.xhtml", 1))

        def _render_text_with_pdf_links(
            raw_text: str,
            pno: int,
            cur_file: str,
            y_range: tuple[float, float] | None = None,
        ) -> str:
            nonlocal pdf_links_created
            esc_txt = _esc(raw_text)
            p_links = pdf_links_by_pno.get(pno)
            if not p_links:
                return esc_txt
            bracket_dest: dict[str, int] = {}
            back_dest: int | None = None
            text_uris: list[tuple[str, str]] = []
            text_dests: list[tuple[str, int]] = []
            for lk in p_links:
                dp = lk.get("dest_page")
                uri = str(lk.get("uri") or "").strip()
                raw_lt = str(lk.get("text") or "").strip()
                lt = re.sub(r"\s+", "", raw_lt)
                # Ensure text/URI links only attach inside their own vertical band (prevents footnote links bleeding onto headings!)
                in_y_band = True
                rect_tl = lk.get("rect_tl")
                if y_range is not None and isinstance(rect_tl, (list, tuple)) and len(rect_tl) == 4:
                    ly0, ly1 = float(rect_tl[1]), float(rect_tl[3])
                    in_y_band = not (ly1 < y_range[0] - 10.0 or ly0 > y_range[1] + 10.0)
                if in_y_band and uri and uri.lower().startswith(("http://", "https://", "mailto:")) and len(raw_lt) >= 4:
                    text_uris.append((raw_lt, uri))
                if not dp:
                    continue
                m_br = re.fullmatch(r"\[(\d{1,4}|\*+)\]", lt)
                if m_br:
                    bracket_dest.setdefault(m_br.group(1), int(dp))
                elif lt in ("<<", "«", "<"):
                    back_dest = int(dp)
                elif in_y_band and len(raw_lt) >= 6 and int(dp) in pdf_to_file:
                    text_dests.append((raw_lt, int(dp)))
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
            # Link external URI annotations and non-bracketed internal /Dest annotations without nested <a> tags
            if (text_uris or text_dests) and "<a " not in esc_txt:
                candidates: list[tuple[str, str, bool]] = []
                for l_txt, l_uri in text_uris:
                    candidates.append((l_txt, l_uri, True))
                for l_txt, l_dp in text_dests:
                    candidates.append((l_txt, f"{pdf_to_file[l_dp]}#pg_{pdf_to_printed[l_dp]}", False))
                candidates.sort(key=lambda item: len(item[0]), reverse=True)
                seen_lt: set[str] = set()
                # If the whole span lies inside a single PDF link snippet, wrap once cleanly
                raw_norm = re.sub(r"\s+", " ", raw_text).strip()
                raw_cmp = re.sub(r"^[•\-\*\u2022\uf0b7\uf0a7]\s*", "", raw_norm)
                wrapped_whole = False
                if len(raw_cmp) >= 6:
                    for l_txt, l_href, is_ext in candidates:
                        lt_norm = re.sub(r"\s+", " ", l_txt).strip()
                        if raw_cmp == lt_norm or (len(raw_cmp) >= 12 and raw_cmp in lt_norm and len(raw_cmp) >= len(lt_norm) * 0.4):
                            extra = ' rel="noopener noreferrer"' if is_ext else ""
                            lead_m = re.match(r"^([•\-\*\u2022\uf0b7\uf0a7]\s*)", raw_text)
                            lead = _esc(lead_m.group(1)) if lead_m else ""
                            body_esc = _esc(raw_text[len(lead_m.group(1)) :] if lead_m else raw_text)
                            if body_esc.strip():
                                esc_txt = f'{lead}<a href="{_esc(l_href)}"{extra}>{body_esc}</a>'
                                pdf_links_created += 1
                                wrapped_whole = True
                                break
                if not wrapped_whole:
                    for l_txt, l_href, is_ext in candidates:
                        lt_esc = _esc(re.sub(r"\s+", " ", l_txt).strip())
                        if len(lt_esc) < 6 or lt_esc in seen_lt:
                            continue
                        seen_lt.add(lt_esc)
                        if lt_esc in esc_txt and "<a " not in esc_txt:
                            extra = ' rel="noopener noreferrer"' if is_ext else ""
                            esc_txt = esc_txt.replace(lt_esc, f'<a href="{_esc(l_href)}"{extra}>{lt_esc}</a>', 1)
                            pdf_links_created += 1
            return esc_txt

        for s_idx, sec in enumerate(sections, start=1):
            fname = f"ch_{s_idx:03d}.xhtml"
            sec_title_norm = _norm_toc_key(sec["title"])
            # Avoid duplicating/misplacing a synthetic top <h1> when the section's first page already emits a matching <h2>/<h3>
            first_cp_h = cleaned_by_pno.get(sec["pages"][0]) if sec["pages"] else None
            first_pg_has_matching_h = False
            if first_cp_h and sec_title_norm:
                for p_h in first_cp_h.body_paragraphs:
                    if p_h.kind in ("h2", "h3") or (p_h.kind == "p" and p_h.is_bold and len(p_h.text) <= 220):
                        ph_n = _norm_toc_key(p_h.text)
                        if ph_n == sec_title_norm or (len(sec_title_norm) >= 12 and (sec_title_norm in ph_n or ph_n in sec_title_norm)):
                            first_pg_has_matching_h = True
                            break
            sec_h1_claimed = _claim_toc_anchors(sec["pages"][0], fname, sec["title"]) if (not first_pg_has_matching_h and sec["pages"]) else []
            sec_h1_id_attr = f' id="{sec_h1_claimed[0]}"' if sec_h1_claimed else ""
            sec_h1_extra = "".join(f'<span id="{aid}"/>' for aid in sec_h1_claimed[1:])
            parts: list[str] = (
                []
                if first_pg_has_matching_h
                else [f'    <h1{sec_h1_id_attr}>{sec_h1_extra}{_esc(sec["title"])}</h1>']
            )
            emitted_sec_heading = not first_pg_has_matching_h
            sec_first_anchor = sec_h1_claimed[0] if sec_h1_claimed else ""
            sec_printed_pages: list[int] = []
            sec_fn_linked_keys: set[tuple[int, str]] = set()
            sec_fn_labels_by_pno: dict[int, set[str]] = {
                pno_f: {fn.footnote_num for fn in cleaned_by_pno[pno_f].footnotes if fn.footnote_num}
                for pno_f in sec["pages"]
                if pno_f in cleaned_by_pno and cleaned_by_pno[pno_f].footnotes
            }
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
                        fid_chk = str(getattr(fg, "fig_id", "") or getattr(fg, "filename", ""))
                        if fid_chk in consumed_card_fig_ids:
                            continue
                        fig_counter += 1
                        fpath = fig_dir / fg.filename
                        if fpath.exists():
                            aid = f"hyb-fig-{fig_counter:03d}"
                            href = f"images/{fg.filename}"
                            assets.append(EpubAsset(id=aid, href=href, media_type="image/jpeg", data=fpath.read_bytes()))
                            cap = fg.caption.strip() if fg.caption and fg.caption.strip() else f"Figura {fig_counter} (p. {printed_pg})."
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

                def _emit_table_items(items: list[dict[str, Any]]) -> None:
                    nonlocal fig_counter, emitted_pb
                    for tb in items:
                        tag_pb_t = pb if not emitted_pb else ""
                        if tag_pb_t:
                            emitted_pb = True
                        if tb.get("html"):
                            parts.append(f"    {tag_pb_t}\n    {tb['html']}" if tag_pb_t else f"    {tb['html']}")
                        elif tb.get("img_file"):
                            tpath = fig_dir / tb["img_file"]
                            if tpath.exists():
                                fig_counter += 1
                                aid_t = f"hyb-tbl-{fig_counter:03d}"
                                href_t = f"images/{tb['img_file']}"
                                assets.append(EpubAsset(id=aid_t, href=href_t, media_type="image/jpeg", data=tpath.read_bytes()))
                                alt_t = (tb.get("alt_text") or f"Tabla (p. {printed_pg})").strip()
                                short_alt = alt_t[:140]
                                parts.append(
                                    f'    <figure class="table-figure">{tag_pb_t}'
                                    f'<img src="{_esc(href_t)}" alt="{_esc(short_alt)}"/>'
                                    f'<figcaption class="caption">Tabla · p. {printed_pg}</figcaption></figure>'
                                )

                p_tables_cur = list(table_meta_by_pno.get(pno, []))
                tbl_slots: dict[int, list[dict[str, Any]]] = {}
                if p_tables_cur and paras:
                    for tb in p_tables_cur:
                        ty0 = float(tb["bbox_pt"][1])
                        slot_t = len(paras)
                        for p_i_t, pa_t in enumerate(paras):
                            py0 = float(pa_t.y0) if pa_t.y0 is not None else 0.0
                            if py0 >= ty0:
                                slot_t = p_i_t
                                break
                        tbl_slots.setdefault(slot_t, []).append(tb)
                elif p_tables_cur:
                    tbl_slots[0] = p_tables_cur

                is_div_p = (not page_figs) and (not p_tables_cur) and is_sparse_divider_page(hres.lines, hres.width_pt, hres.height_pt)
                consumed_card_fig_ids: set[str] = set()
                if is_div_p and paras:
                    tag_pb_d = pb if not emitted_pb else ""
                    emitted_pb = True
                    div_main = _esc(paras[0].text)
                    div_sub = f'\n      <p class="divider-sub">{_esc(" ".join(x.text for x in paras[1:]))}</p>' if len(paras) > 1 else ""
                    parts.append(
                        f'    <div class="part-divider">{tag_pb_d}\n'
                        f'      <h1 class="divider-title">{div_main}</h1>{div_sub}\n'
                        f'    </div>'
                    )
                    total_body_words += sum(len(x.text.split()) for x in paras)
                elif paras and not is_short_caption_only:
                    def _render_para_inline(p_obj: Any, strip_n: int = 0) -> str:
                        fn_lbls_p = sec_fn_labels_by_pno.get(pno, set())
                        p_yr = (
                            (float(p_obj.y0), float(p_obj.y1))
                            if (getattr(p_obj, "y0", None) is not None and getattr(p_obj, "y1", None) is not None)
                            else None
                        )
                        if p_obj.style_runs and p_obj.kind == "p":
                            runs_use = _strip_prefix_from_runs(p_obj.style_runs, strip_n) or p_obj.style_runs
                            rp_list = []
                            for r_txt, r_b, r_i in runs_use:
                                chunk = _render_text_with_pdf_links(r_txt, pno, fname, y_range=p_yr)
                                if fn_lbls_p and "<a " not in chunk:
                                    chunk = _link_inline_footnotes(r_txt, pno, fn_lbls_p, sec_fn_linked_keys)
                                if r_b and r_i:
                                    chunk = f"<strong><em>{chunk}</em></strong>"
                                elif r_b:
                                    chunk = f"<strong>{chunk}</strong>"
                                elif r_i:
                                    chunk = f"<em>{chunk}</em>"
                                rp_list.append(chunk)
                            return "".join(rp_list)
                        txt_use = p_obj.text[strip_n:].lstrip() if strip_n > 0 else p_obj.text
                        out_in = _render_text_with_pdf_links(txt_use, pno, fname, y_range=p_yr)
                        if fn_lbls_p and "<a " not in out_in:
                            out_in = _link_inline_footnotes(txt_use, pno, fn_lbls_p, sec_fn_linked_keys)
                        if p_obj.kind == "p":
                            if p_obj.is_bold:
                                out_in = f"<strong>{out_in}</strong>"
                            elif p_obj.is_italic:
                                out_in = f"<em>{out_in}</em>"
                        return out_in

                    def _render_quote_inner(blk_q: Any) -> str:
                        qp = blk_q.para
                        q_yr = (
                            (float(qp.y0), float(qp.y1))
                            if (getattr(qp, "y0", None) is not None and getattr(qp, "y1", None) is not None)
                            else None
                        )
                        if blk_q.merged_runs:
                            rp_q = []
                            for r_txt, r_b, r_i in blk_q.merged_runs:
                                ch_q = _render_text_with_pdf_links(r_txt, pno, fname, y_range=q_yr)
                                if r_b and r_i:
                                    ch_q = f"<strong><em>{ch_q}</em></strong>"
                                elif r_b:
                                    ch_q = f"<strong>{ch_q}</strong>"
                                elif r_i:
                                    ch_q = f"<em>{ch_q}</em>"
                                rp_q.append(ch_q)
                            return "".join(rp_q)
                        return _render_text_with_pdf_links(blk_q.merged_text or blk_q.para.text, pno, fname, y_range=q_yr)

                    blocks_p = assemble_pullquote_blocks(paras, page_w=float(hres.width_pt))
                    # Collect small inset figures as card-pairing candidates (in PDF pt coordinates)
                    small_card_figs = []
                    for _sl_f, _f_list in inset_anchors.items():
                        for _fg in _f_list:
                            _bb = getattr(_fg, "bbox_px", None) or []
                            if len(_bb) == 4:
                                sx_pt = float(hres.width_pt) / max(1.0, float(hres.img_w))
                                sy_pt = float(hres.height_pt) / max(1.0, float(hres.img_h))
                                _fw_pt = (_bb[2] - _bb[0]) * sx_pt
                                _fh_pt = (_bb[3] - _bb[1]) * sy_pt
                                if max(_fw_pt, _fh_pt) <= 195.0:
                                    # Shallow proxy carrying pt-scaled bbox for vertical overlap matching
                                    class _FigProxy:
                                        pass
                                    fp = _FigProxy()
                                    fp.fig_id = str(getattr(_fg, "fig_id", "") or _fg.filename)
                                    fp.filename = _fg.filename
                                    fp.bbox_px = [_bb[0] * sx_pt, _bb[1] * sy_pt, _bb[2] * sx_pt, _bb[3] * sy_pt]
                                    small_card_figs.append(fp)

                    nodes_p, consumed_card_fig_ids = group_semantic_cards_and_lists(blocks_p, small_figs=small_card_figs)
                    _emit_inset_figs(0)
                    _emit_table_items(tbl_slots.get(0, []))

                    for n_i, node in enumerate(nodes_p):
                        tag_pb = pb if not emitted_pb else ""
                        emitted_pb = True
                        slot_list = node.slot_indices or [n_i + 1]

                        if node.kind == "summary_card":
                            t_col = wcag_safe_color_hex(node.title_color or "")
                            t_style = f' style="color:{t_col};"' if t_col else ""
                            co_style = f' style="border-left-color:{t_col};"' if t_col else ""
                            li_html = "\n".join(f"        <li>{_render_para_inline(it.para)}</li>" for it in (node.items or []))
                            parts.append(
                                f'    <aside class="callout summary-card"{co_style}>'
                                f'<p class="callout-title"{t_style}>{tag_pb}<strong>{_esc(node.title_text)}</strong></p>\n'
                                f'      <ul class="bullet-list">\n{li_html}\n      </ul>\n    </aside>'
                            )
                            total_body_words += len(node.title_text.split()) + sum(len(it.para.text.split()) for it in (node.items or []))
                            for sl in slot_list:
                                _emit_inset_figs(sl)
                                _emit_table_items(tbl_slots.get(sl, []))
                            continue

                        if node.kind in ("ul_list", "ol_list"):
                            tag_l = "ul" if node.kind == "ul_list" else "ol"
                            cls_l = "bullet-list" if node.kind == "ul_list" else "num-list"
                            strips = node.item_strips or [0] * len(node.items or [])
                            li_items = []
                            for idx_li, (it, st_n) in enumerate(zip(node.items or [], strips)):
                                pb_li = tag_pb if idx_li == 0 else ""
                                ic_col = wcag_safe_color_hex(it.color_hex or getattr(it.para, "color_hex", "") or "")
                                li_st = f' style="color:{ic_col};"' if ic_col else ""
                                li_items.append(f"      <li{li_st}>{pb_li}{_render_para_inline(it.para, strip_n=st_n)}</li>")
                                total_body_words += len(it.para.text.split())
                            parts.append(f'    <{tag_l} class="{cls_l}">\n' + "\n".join(li_items) + f"\n    </{tag_l}>")
                            for sl in slot_list:
                                _emit_inset_figs(sl)
                                _emit_table_items(tbl_slots.get(sl, []))
                            continue

                        if node.kind == "editorial_card" and node.block is not None:
                            blk_c = node.block
                            side_parts: list[str] = []
                            if node.card_fig is not None:
                                fpath_c = fig_dir / node.card_fig.filename
                                if fpath_c.exists():
                                    fig_counter += 1
                                    aid_c = f"hyb-fig-{fig_counter:03d}"
                                    href_c = f"images/{node.card_fig.filename}"
                                    assets.append(EpubAsset(id=aid_c, href=href_c, media_type="image/jpeg", data=fpath_c.read_bytes()))
                                    alt_c = node.title_text or node.badge_text or f"Figura {fig_counter} (p. {printed_pg})"
                                    side_parts.append(f'<img src="{_esc(href_c)}" alt="{_esc(alt_c)}"/>')
                            if node.badge_text:
                                b_col = wcag_safe_color_hex(node.badge_color or "")
                                b_st = f' style="color:{b_col};"' if b_col else ""
                                side_parts.append(f'<p class="ec-badge"{b_st}><strong>{_esc(node.badge_text)}</strong></p>')
                            side_html = f'<div class="ec-side">{"".join(side_parts)}</div>' if side_parts else ""
                            eff_c = wcag_safe_color_hex(blk_c.color_hex or getattr(blk_c.para, "color_hex", "") or node.title_color or "")
                            card_st = f' style="border-left-color:{eff_c};"' if eff_c else ""
                            if blk_c.sem_kind == "pullquote":
                                q_in = _render_quote_inner(blk_c)
                                bq_st = f' style="color:{eff_c};"' if eff_c else ""
                                cite_h = f'<cite class="pullquote-cite">— {_esc(blk_c.cite_text)}</cite>' if blk_c.cite_text else ""
                                body_html = f'<blockquote class="pullquote"{bq_st}><p>{tag_pb}{q_in}</p>{cite_h}</blockquote>'
                                total_body_words += len((blk_c.merged_text or blk_c.para.text).split()) + len((blk_c.cite_text or "").split())
                            else:
                                t_col = wcag_safe_color_hex(node.title_color or "")
                                t_st = f' style="color:{t_col};"' if t_col else ""
                                p_st = f' style="color:{eff_c};"' if eff_c else ""
                                t_html = f'<p class="ec-title"{t_st}><strong>{_esc(node.title_text)}</strong></p>' if node.title_text else ""
                                body_html = f'{t_html}<p{p_st}>{tag_pb}{_render_para_inline(blk_c.para)}</p>'
                                total_body_words += len(node.title_text.split()) + len(blk_c.para.text.split())
                            parts.append(f'    <aside class="editorial-card"{card_st}>{side_html}<div class="ec-body">{body_html}</div></aside>')
                            for sl in slot_list:
                                _emit_inset_figs(sl)
                                _emit_table_items(tbl_slots.get(sl, []))
                            continue

                        blk = node.block
                        assert blk is not None
                        para = blk.para
                        p_norm = _norm_toc_key(para.text)
                        # Only suppress a duplicate h2/year line if we already emitted a matching top <h1> for this section!
                        is_dup_year_p = (
                            emitted_sec_heading
                            and (not first_pg_has_matching_h)
                            and para.kind == "p"
                            and p_norm == sec_title_norm
                            and bool(re.fullmatch(r"(?:19|20)\d{2}", p_norm))
                        )
                        if (emitted_sec_heading and (not first_pg_has_matching_h) and para.kind == "h2" and p_norm == sec_title_norm) or is_dup_year_p:
                            if tag_pb:
                                parts.append(f'    <p class="first">{tag_pb}</p>')
                            for sl in slot_list:
                                _emit_inset_figs(sl)
                                _emit_table_items(tbl_slots.get(sl, []))
                            continue
                        eff_col = wcag_safe_color_hex(blk.color_hex or getattr(para, "color_hex", "") or "")
                        col_style = f' style="color:{eff_col};"' if eff_col else ""
                        if blk.sem_kind == "pullquote":
                            q_inner = _render_quote_inner(blk)
                            bq_style = f' style="border-left-color:{eff_col};color:{eff_col};"' if eff_col else ""
                            cite_html = f'<cite class="pullquote-cite">— {_esc(blk.cite_text)}</cite>' if blk.cite_text else ""
                            parts.append(f'    <blockquote class="pullquote"{bq_style}><p>{tag_pb}{q_inner}</p>{cite_html}</blockquote>')
                            total_body_words += len((blk.merged_text or para.text).split()) + len((blk.cite_text or "").split())
                            for sl in slot_list:
                                _emit_inset_figs(sl)
                                _emit_table_items(tbl_slots.get(sl, []))
                            continue
                        if blk.sem_kind == "badge":
                            parts.append(f'    <p class="callout-title"{col_style}>{tag_pb}<strong>{_esc(blk.merged_text)}</strong></p>')
                            total_body_words += len(blk.merged_text.split())
                            for sl in slot_list:
                                _emit_inset_figs(sl)
                                _emit_table_items(tbl_slots.get(sl, []))
                            continue
                        linked_inner = _render_para_inline(para)
                        if para.kind == "h2":
                            h_claimed = _claim_toc_anchors(pno, fname, para.text)
                            if not sec_first_anchor and h_claimed:
                                sec_first_anchor = h_claimed[0]
                            hid_attr = f' id="{h_claimed[0]}"' if h_claimed else ""
                            hextra = "".join(f'<span id="{aid}"/>' for aid in h_claimed[1:])
                            parts.append(f"    <h2{hid_attr}{col_style}>{hextra}{tag_pb}{linked_inner}</h2>")
                            if p_norm == sec_title_norm or (len(sec_title_norm) >= 12 and (sec_title_norm in p_norm or p_norm in sec_title_norm)):
                                emitted_sec_heading = True
                            headings_emitted += 1
                        elif para.kind == "h3":
                            h_claimed = _claim_toc_anchors(pno, fname, para.text)
                            if not sec_first_anchor and h_claimed:
                                sec_first_anchor = h_claimed[0]
                            hid_attr = f' id="{h_claimed[0]}"' if h_claimed else ""
                            hextra = "".join(f'<span id="{aid}"/>' for aid in h_claimed[1:])
                            parts.append(f"    <h3{hid_attr}{col_style}>{hextra}{tag_pb}{linked_inner}</h3>")
                            if p_norm == sec_title_norm or (len(sec_title_norm) >= 12 and (sec_title_norm in p_norm or p_norm in sec_title_norm)):
                                emitted_sec_heading = True
                            headings_emitted += 1
                        else:
                            sem_h = classify_semantic_paragraph(para.text, is_italic=bool(para.is_italic))
                            # Detect opening italic epigraph right before a major heading on the same page
                            nxt_node = nodes_p[n_i + 1] if (n_i + 1) < len(nodes_p) else None
                            nxt_para = nxt_node.block.para if (nxt_node and nxt_node.block is not None) else None
                            is_epigraph = (
                                n_i <= 1
                                and nxt_para is not None
                                and nxt_para.kind in ("h2", "h3")
                                and para.text.lstrip()[:1] in ('"', "“", "«")
                                and (
                                    bool(para.is_italic)
                                    or bool(para.style_runs and sum(len(r[0]) for r in para.style_runs if r[2]) >= len(para.text) * 0.50)
                                )
                            )
                            if is_epigraph:
                                parts.append(f'    <p class="epigraph"{col_style}>{tag_pb}{linked_inner}</p>')
                            elif sem_h == "callout":
                                co_style = f' style="border-left-color:{eff_col};"' if eff_col else ""
                                parts.append(f'    <aside class="callout"{co_style}><p{col_style}>{tag_pb}{linked_inner}</p></aside>')
                            elif sem_h == "pullquote":
                                bq_style = f' style="border-left-color:{eff_col};color:{eff_col};"' if eff_col else ""
                                parts.append(f'    <blockquote class="pullquote"{bq_style}><p>{tag_pb}{linked_inner}</p></blockquote>')
                            else:
                                p_claimed = _claim_toc_anchors(pno, fname, para.text, allow_body_p=True)
                                if not sec_first_anchor and p_claimed:
                                    sec_first_anchor = p_claimed[0]
                                if p_claimed and (p_norm == sec_title_norm or (len(sec_title_norm) >= 12 and (sec_title_norm in p_norm or p_norm in sec_title_norm))):
                                    emitted_sec_heading = True
                                pid_attr = f' id="{p_claimed[0]}"' if p_claimed else ""
                                pextra = "".join(f'<span id="{aid}"/>' for aid in p_claimed[1:])
                                cls = ' class="first"' if n_i == 0 else ""
                                parts.append(f"    <p{pid_attr}{cls}{col_style}>{pextra}{tag_pb}{linked_inner}</p>")
                        total_body_words += len(para.text.split())
                        for sl in slot_list:
                            _emit_inset_figs(sl)
                            _emit_table_items(tbl_slots.get(sl, []))
                elif p_tables_cur:
                    _emit_table_items(p_tables_cur)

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
                        elif fg.caption and fg.caption.strip():
                            cap = fg.caption.strip()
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

            # Wire isolated numbered & unnumbered bottom footnotes (`cp.footnotes`) into hybrid mode!
            sec_fns: list[CleanParagraph] = []
            for pno_fn in sec["pages"]:
                cp_fn = cleaned_by_pno.get(pno_fn)
                if cp_fn and cp_fn.footnotes:
                    sec_fns.extend(cp_fn.footnotes)
            if sec_fns:
                parts.append('    <section class="footnotes" epub:type="footnotes">')
                parts.append(f"      <h2>{_esc(_lbl(meta.language, 'notes'))}</h2>")
                seen_hyb_fn_ids: set[str] = set()
                used_hyb_back: set[tuple[int, str]] = set()
                for fn_i, fn in enumerate(sec_fns, start=1):
                    lbl_fn = fn.footnote_num or str(fn_i)
                    base_fid = f"fn-{fn.pdf_page}-{lbl_fn}"
                    fid = base_fid
                    dup_n = 2
                    while fid in seen_hyb_fn_ids:
                        fid = f"{base_fid}-{dup_n}"
                        dup_n += 1
                    seen_hyb_fn_ids.add(fid)
                    back_h = ""
                    fk_h = (fn.pdf_page, lbl_fn)
                    if fk_h in sec_fn_linked_keys and fk_h not in used_hyb_back:
                        used_hyb_back.add(fk_h)
                        back_h = f' <a class="fn-back" epub:type="backlink" role="doc-backlink" href="#fnref-{fn.pdf_page}-{_esc(lbl_fn)}" aria-label="Volver">↩</a>'
                    fn_yr = (
                        (float(fn.y0), float(fn.y1))
                        if (getattr(fn, "y0", None) is not None and getattr(fn, "y1", None) is not None)
                        else None
                    )
                    fn_body_html = _render_text_with_pdf_links(fn.text, fn.pdf_page, fname, y_range=fn_yr)
                    prefix = f"<strong>{_esc(fn.footnote_num)}.</strong> " if fn.footnote_num else ""
                    parts.append(
                        f'      <aside class="footnote" id="{_esc(fid)}" epub:type="footnote">'
                        f"<p>{prefix}{fn_body_html}{back_h}</p></aside>"
                    )
                parts.append("    </section>")

            body_html = "\n".join(parts)
            chapters.append(EpubChapter(id=f"ch-{s_idx:03d}", filename=fname, title=sec["title"], body_html=body_html))
            nav_href = f"{fname}#{sec_first_anchor}" if (sec_first_anchor and f'id="{sec_first_anchor}"' in body_html) else fname
            nav_entries.append((sec["title"][:120], nav_href, 1))
            for pg in sec_printed_pages:
                if f'id="pg_{pg}"' in body_html:
                    page_list.append((str(pg), f"{fname}#pg_{pg}"))

        # Build linked Sumario / Índice page now that exact `#toc-NNN` heading anchors are known
        if toc_entries:
            s_html = ['    <section><h1>Sumario</h1><ul class="toc-list">']
            for ti_s, te in enumerate(toc_entries, start=1):
                pg_str = f'<span class="toc-pg">{te.printed_page}</span>' if te.printed_page else ""
                cls_li = ' class="lvl2"' if te.level == 2 else ""
                t_href = toc_anchor_hrefs.get(ti_s)
                if not t_href and te.pdf_page is not None:
                    tf = pdf_to_file.get(te.pdf_page)
                    if tf:
                        t_href = f"{tf}#pg_{pdf_to_printed[te.pdf_page]}"
                    else:
                        nxt_p = next((p for p in sorted(pdf_to_file) if p >= te.pdf_page), None)
                        if nxt_p is not None:
                            t_href = f"{pdf_to_file[nxt_p]}#pg_{pdf_to_printed[nxt_p]}"
                if t_href:
                    s_html.append(f'      <li{cls_li}><a href="{_esc(t_href)}">{_esc(te.title)}</a>{pg_str}</li>')
                else:
                    s_html.append(f'      <li{cls_li}>{_esc(te.title)}{pg_str}</li>')
            s_html.append("    </ul></section>")
            chapters.insert(
                sumario_insert_idx,
                EpubChapter(id="sumario", filename="sumario.xhtml", title="Sumario", body_html="\n".join(s_html)),
            )
            if not standalone_doc and not any(h.split("#", 1)[0] == "sumario.xhtml" for _, h, _ in nav_entries):
                nav_insert_pos = min(2, len(nav_entries))
                nav_entries.insert(nav_insert_pos, (_lbl(meta.language, "sumario"), "sumario.xhtml", 1))
            # Enrich nav_entries with unique, reading-order-sorted level-2 TOC subheadings
            ch_body_map = {ch.filename: ch.body_html for ch in chapters}
            seen_nav_hrefs: set[str] = {h for _, h, _ in nav_entries}
            enriched_nav: list[tuple[str, str, int]] = []
            for n_title, n_href, n_lvl in nav_entries:
                base_f, _, parent_frag = n_href.partition("#")
                parent_pos = -1
                bhtml = ch_body_map.get(base_f, "")
                if parent_frag and bhtml:
                    parent_pos = bhtml.find(f'id="{parent_frag}"')
                enriched_nav.append((n_title, n_href, n_lvl))
                if base_f.startswith("ch_"):
                    kids: list[tuple[int, str, str]] = []
                    for ti_n, te_n in enumerate(toc_entries, start=1):
                        if te_n.level == 2:
                            th_n = toc_anchor_hrefs.get(ti_n)
                            if not th_n and te_n.pdf_page is not None and pdf_to_file.get(te_n.pdf_page) == base_f:
                                th_n = f"{base_f}#pg_{pdf_to_printed[te_n.pdf_page]}"
                            if not th_n or th_n in seen_nav_hrefs or th_n.split("#", 1)[0] != base_f:
                                continue
                            _, _, k_frag = th_n.partition("#")
                            k_pos = bhtml.find(f'id="{k_frag}"') if (k_frag and bhtml) else -1
                            # Maintain strict reading order required by EPUBCheck (NAV-011)
                            if parent_pos >= 0 and (k_pos < 0 or k_pos <= parent_pos):
                                continue
                            kids.append((k_pos if k_pos >= 0 else 10**9, te_n.title[:120], th_n))
                    kids.sort(key=lambda item: item[0])
                    for _, k_title, k_href in kids:
                        if k_href not in seen_nav_hrefs:
                            seen_nav_hrefs.add(k_href)
                            enriched_nav.append((k_title, k_href, 2))
            nav_entries = enriched_nav

        if meta.description and not standalone_doc:
            bc_html = make_synopsis_html(meta) + f'\n    <p class="back-note">pdf2epub-local hybrid · {_esc(meta.title or forensics.filename or pdf_path.name)}.</p>'
            chapters.append(EpubChapter(id="backnote", filename="back_cover_info.xhtml", title=_lbl(meta.language, "backnote"), body_html=bc_html))
            nav_entries.append((_lbl(meta.language, "backnote"), "back_cover_info.xhtml", 1))

        if standalone_doc:
            landmarks = [
                ("bodymatter", _lbl(meta.language, "text"), "ch_001.xhtml" if sections else chapters[0].filename),
            ]
        else:
            landmarks = [
                ("cover", _lbl(meta.language, "cover"), "cover.xhtml"),
                ("toc", _lbl(meta.language, "sumario"), "sumario.xhtml" if toc_entries else "synopsis.xhtml"),
                ("bodymatter", _lbl(meta.language, "text"), "ch_001.xhtml" if sections else "synopsis.xhtml"),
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
            cover_asset_id="" if standalone_doc else "cover-img",
            custom_css=custom_css_h,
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
        "repeating_images_filtered": repeating_images_filtered,
        "bookmarks_used": bookmarks_used,
        "headings_emitted": headings_emitted,
        "pdf_links_created": pdf_links_created,
        "recovery_events_count": len(recovery_events),
        "recovery_events": recovery_events[:50],
        "total_body_words": total_body_words,
        "cover": cover_info,
        "metadata": asdict(meta),
        "toc_parsed_count": len(toc_entries),
        "tables_extracted": tables_extracted_count,
        "design_profile": asdict(design_profile_h),
        "epub": epub_info,
        "epubcheck": qa,
        "normalizer_stats": dict(normalizer.stats),
    }


def _redact_report_paths(obj: Any) -> Any:
    """Replace absolute local filesystem paths (`/` and `\\`) in `report.json` with redacted basenames."""
    if isinstance(obj, str):
        return redact_local_paths(obj)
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
    log_tok = set_active_error_log_dir(work_dir / "logs")
    try:
        return _run_pipeline_impl(
            pdf_path,
            out_epub,
            work_dir,
            mode=mode,
            ocr_mode=ocr_mode,
            dpi=dpi,
            workers=workers,
            use_cache=use_cache,
            do_dewarp=do_dewarp,
            bleed_strength=bleed_strength,
            epubcheck_jar=epubcheck_jar,
            tessdata_dir=tessdata_dir,
            redact_paths=redact_paths,
            no_covers=no_covers,
            skip_bg_norm=skip_bg_norm,
            skip_photo_plates=skip_photo_plates,
        )
    finally:
        reset_active_error_log_dir(log_tok)


def _run_pipeline_impl(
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
    print(f"\n=== pdf2epub-local: {pdf_path.name} ===", flush=True)

    # Upstream horizontal 2-page spread detection & splitting (runs BEFORE forensics/OCR/layout/TOC)
    from .spread_split import maybe_split_horizontal_spreads

    source_pdf = pdf_path
    spread_info = maybe_split_horizontal_spreads(pdf_path, work_dir, use_cache=use_cache)
    active_pdf = Path(spread_info.active_pdf)
    if spread_info.applied:
        print(
            f"  [SpreadSplit] {spread_info.input_pages} sheets -> {spread_info.output_pages} single pages "
            f"(mode={spread_info.mode}, split={spread_info.spreads_split}, portrait_kept={spread_info.portrait_kept}, "
            f"dropped_blanks={spread_info.dropped_blanks}, med_x={spread_info.median_split_x:.3f}, "
            f"cache={spread_info.cache_hit})",
            flush=True,
        )

    forensics_cache = work_dir / "forensics.json"
    forensics = load_forensics_cache(active_pdf, forensics_cache) if use_cache else None
    if forensics is not None:
        forensics.filename = source_pdf.name
        print(f"  [Forensics] Loaded from cache (pages={forensics.n_pages}, archetype={forensics.archetype})", flush=True)
    else:
        forensics = inspect_pdf(active_pdf, sample_metrics_all=True, no_covers=no_covers)
        save_forensics_cache(forensics, forensics_cache)
        forensics.filename = source_pdf.name
        print(
            f"  [Forensics] pages={forensics.n_pages}, MRC={forensics.is_mrc_pdf}, archetype={forensics.archetype}, stats={forensics.stats}",
            flush=True,
        )

    from .complexity import assess_layout_complexity

    complexity_rep = assess_layout_complexity(active_pdf, forensics=forensics)
    if complexity_rep.classification == "designed_editorial" and mode == "auto":
        print(
            f"  [Complexity] score={complexity_rep.score}/100 ({complexity_rep.classification}) -> "
            "using adaptable design-aware hybrid reflowable EPUB3 (real text & CSS)",
            flush=True,
        )

    normalizer = SpanishNormalizer(enable_symspell=True)
    if mode == "hybrid":
        res = convert_hybrid_illustrated_book(
            active_pdf, out_epub, work_dir, forensics, normalizer,
            workers=workers, bleed_strength=bleed_strength,
            epubcheck_jar=epubcheck_jar, tessdata_dir=tessdata_dir,
            no_covers=no_covers, use_cache=use_cache,
        )
    elif mode == "fxl":
        res = convert_visual_photo_book(
            active_pdf, out_epub, work_dir, forensics, normalizer,
            workers=workers, bleed_strength=bleed_strength,
            epubcheck_jar=epubcheck_jar, tessdata_dir=tessdata_dir,
            no_covers=no_covers, use_cache=use_cache,
        )
    elif mode == "auto" and (
        forensics.archetype == "visual_photo_book"
        or forensics.layer_summary.get("has_native_separated_pages")
    ):
        if is_layout_engine_available():
            reason_lbl = "visual_photo_book" if forensics.archetype == "visual_photo_book" else "native_separated_figures"
            print(f"  [Route] {reason_lbl} + rapid-layout available -> hybrid reflow + figure separation", flush=True)
            res = convert_hybrid_illustrated_book(
                active_pdf, out_epub, work_dir, forensics, normalizer,
                workers=workers, bleed_strength=bleed_strength,
                epubcheck_jar=epubcheck_jar, tessdata_dir=tessdata_dir,
                no_covers=no_covers, use_cache=use_cache,
            )
        else:
            print("  [Route] visual_photo_book (install pdf2epub-local[layout] for hybrid figure separation) -> fxl", flush=True)
            res = convert_visual_photo_book(
                active_pdf, out_epub, work_dir, forensics, normalizer,
                workers=workers, bleed_strength=bleed_strength,
                epubcheck_jar=epubcheck_jar, tessdata_dir=tessdata_dir,
                no_covers=no_covers, use_cache=use_cache,
            )
    else:
        res = convert_reflowable_book(
            active_pdf, out_epub, work_dir, forensics, normalizer,
            ocr_mode=ocr_mode, dpi=dpi, workers=workers,
            do_dewarp=do_dewarp, bleed_strength=bleed_strength,
            epubcheck_jar=epubcheck_jar, tessdata_dir=tessdata_dir,
            no_covers=no_covers,
            skip_bg_norm=skip_bg_norm,
            skip_photo_plates=skip_photo_plates,
            use_cache=use_cache,
        )
    if spread_info.applied:
        res["spread_split"] = {
            "mode": spread_info.mode,
            "input_pages": spread_info.input_pages,
            "output_pages": spread_info.output_pages,
            "spreads_split": spread_info.spreads_split,
            "portrait_kept": spread_info.portrait_kept,
            "dropped_blanks": spread_info.dropped_blanks,
            "median_split_x": spread_info.median_split_x,
        }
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
        record_pipeline_error("text_audit", "audit_epub_failed", exc, work_dir=work_dir, level="error")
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
