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
from .pdf_backend import open_pdf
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
    normalize_background_gray,
    render_page_rgb,
    save_cover_image,
    save_plate_image,
)


def _esc(s: str) -> str:
    return html.escape(s or "", quote=True)


def _worker_render_fxl_plate(args: tuple[str, int, str, int, int, int]) -> int:
    pdf_path, page_idx, out_jpg, max_w, dpi, quality = args
    doc = open_pdf(pdf_path)
    try:
        save_plate_image(doc, page_idx, Path(out_jpg), max_width=max_w, dpi=dpi, jpeg_quality=quality, trim_borders=True)
    finally:
        doc.close()
    return page_idx + 1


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
    if re.match(r"^(INTRODUCCI[OÓ]N|PR[OÓ]LOGO|PRESENTACI[OÓ]N|LAS\s+MANIOBRAS\s+Y\s+LOS\s+ACTOS|AP[EÉ]NDICE|EP[IÍ]LOGO|NOTAS\s+FINALES)$", t, re.I):
        return True, t.title(), None
    return False, "", None


def _render_paragraphs_html(
    paras: list[CleanParagraph],
    footnotes: list[CleanParagraph],
    inserted_plates: list[tuple[str, str]] | None = None,
) -> str:
    parts: list[str] = []
    if inserted_plates:
        for img_href, cap in inserted_plates:
            parts.append(
                f'    <figure class="plate-figure">\n'
                f'      <img src="{_esc(img_href)}" alt="{_esc(cap)}"/>\n'
                f'      <figcaption class="caption">{_esc(cap)}</figcaption>\n'
                f'    </figure>'
            )
    first_after_heading = True
    seen_pbreaks: set[int] = set()
    for cp in paras:
        pb = ""
        if cp.printed_page is not None and cp.printed_page not in seen_pbreaks:
            seen_pbreaks.add(cp.printed_page)
            pb = f'<span id="pg_{cp.printed_page}" epub:type="pagebreak" role="doc-pagebreak" aria-label="Página {cp.printed_page}"/>'
        if cp.kind == "h1":
            parts.append(f"    <h1>{pb}{_esc(cp.text)}</h1>")
            first_after_heading = True
        elif cp.kind == "h2":
            parts.append(f"    <h2>{pb}{_esc(cp.text)}</h2>")
            first_after_heading = True
        else:
            cls = ' class="first"' if first_after_heading else ""
            parts.append(f"    <p{cls}>{pb}{_esc(cp.text)}</p>")
            first_after_heading = False

    if footnotes:
        parts.append('    <section class="footnotes" epub:type="footnotes">')
        parts.append("      <h2>Notas</h2>")
        for idx, fn in enumerate(footnotes, start=1):
            label = fn.footnote_num or str(idx)
            parts.append(
                f'      <aside class="footnote" id="fn-{fn.pdf_page}-{_esc(label)}" epub:type="footnote">'
                f'<p><strong>{_esc(label)}.</strong> {_esc(fn.text)}</p></aside>'
            )
        parts.append("    </section>")
    return "\n".join(parts)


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
            mode="always",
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
        )

        cover_info = save_cover_image(doc, work_dir / "cover.jpg", page_index=0, max_width=1200, jpeg_quality=88)
        cover_bytes = Path(cover_info["path"]).read_bytes()
        assets: list[EpubAsset] = [
            EpubAsset(id="cover-img", href="images/cover.jpg", media_type="image/jpeg", data=cover_bytes, properties="cover-image")
        ]

        cleaned_pages, offset = clean_pages_and_infer_offset(ocr_pages, normalizer, is_two_col_book=is_two_col)
        print(f"  [Layout] Inferred PDF->printed offset = {offset}", flush=True)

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
        back_lines = ocr_pages[n].lines if n in ocr_pages else []
        meta = extract_metadata_cascade(forensics, doc, back_lines, front_texts, col_pages, normalizer)

        title_text = "\n".join(ocr_pages[p].plain_text() for p in range(6, 10) if p in ocr_pages)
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

        # Targeted bleed-suppressed margin digit/Roman OCR on compact TOCs (1-3 pages)
        margin_hints: dict[int, dict[str, list[tuple[float, str]]]] = {}
        if 1 <= len(toc_pages_info) <= 3:
            for pno, _lns, _pw in toc_pages_info:
                margin_hints[pno] = ocr_toc_margin_hints(pdf_path, pno - 1, dpi=300, lang="spa")

        toc_entries = parse_printed_toc(
            toc_pages_info,
            normalizer,
            offset=offset,
            margin_hints_by_page=margin_hints,
            page_heights_by_page=toc_heights,
        )
        print(
            f"  [TOC] Detected {len(toc_pnos)} chapter-TOC pages (excluded {len(name_index_pnos)} name-index pages) -> {len(toc_entries)} entries",
            flush=True,
        )

        # Preserve illustration/map/photo plates using dual-angle 90/270 caption scoring (fixes KI-01!)
        from .recovery import resolve_plate_orientation_dual_angle

        plate_assets_by_pdf_page: dict[int, tuple[str, str]] = {}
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
        first_body_pno = 1
        for p in forensics.pages:
            if p.pdf_page >= 8 and p.role in ("body_1col", "body_2col") and p.pdf_page not in toc_pnos:
                first_body_pno = p.pdf_page
                break
        last_body_pno = n - 1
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
            and forensics.pages[cp.pdf_page - 1].role not in skip_roles
            and cp.pdf_page not in plate_assets_by_pdf_page
        ]
        body_pages = merge_cross_page_paragraphs(body_pages, normalizer)

        toc_by_pdf_page: dict[int, TocEntry] = {}
        for te in toc_entries:
            if te.pdf_page and te.pdf_page not in toc_by_pdf_page:
                toc_by_pdf_page[te.pdf_page] = te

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
                    forced_split = True

            for para in cp.body_paragraphs:
                is_h, h_main, h_sub = _detect_chapter_heading(para.text)
                if is_h and not forced_split:
                    _flush_sec()
                    full_t = f"{h_main}. {h_sub}" if h_sub else h_main
                    h_paras = [CleanParagraph(text=h_main, kind="h1", pdf_page=cp.pdf_page, printed_page=cp.printed_page)]
                    if h_sub:
                        h_paras.append(CleanParagraph(text=h_sub, kind="h2", pdf_page=cp.pdf_page, printed_page=cp.printed_page))
                    cur_sec = {"title": full_t, "paras": h_paras, "footnotes": [], "plates": [], "printed_pages": [], "pdf_pages": []}
                else:
                    cur_sec["paras"].append(para)
            cur_sec["footnotes"].extend(cp.footnotes)
            if cp.printed_page is not None:
                cur_sec["printed_pages"].append(cp.printed_page)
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
        for idx, s in enumerate(merged_secs, start=1):
            fname = f"ch_{idx:03d}.xhtml"
            cid = f"ch-{idx:03d}"
            body_html = _render_paragraphs_html(s["paras"], s["footnotes"], s.get("plates"))
            chapters.append(EpubChapter(id=cid, filename=fname, title=s["title"], body_html=body_html))
            nav_entries.append((strip_leader_noise(s["title"])[:120], fname, 1))
            for pg in s["printed_pages"]:
                if pg not in seen_pl and f'id="pg_{pg}"' in body_html:
                    seen_pl.add(pg)
                    page_list.append((str(pg), f"{fname}#pg_{pg}"))

        toc_landmark_href = "synopsis.xhtml"
        if toc_entries:
            orig_toc_html = ['    <section><h1>Índice original de la edición</h1><ul class="toc-list">']
            for te in toc_entries:
                cls = ' class="lvl2"' if te.level == 2 else ""
                pg_str = f'<span class="toc-pg">{te.printed_page}</span>' if te.printed_page else ""
                orig_toc_html.append(f'      <li{cls}>{_esc(te.title)}{pg_str}</li>')
            orig_toc_html.append("    </ul></section>")
            chapters.append(EpubChapter(id="orig-toc", filename="original_index.xhtml", title="Índice original", body_html="\n".join(orig_toc_html)))
            nav_entries.append(("Índice original", "original_index.xhtml", 1))
            toc_landmark_href = "original_index.xhtml"

        if meta.description:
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
            mode="always",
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
        offset = max(set(offset_votes), key=offset_votes.count) if offset_votes else 2
        toc_entries = parse_printed_toc(toc_pages_info, normalizer, offset=offset, page_heights_by_page=toc_heights)

        # Run or load resumable PP_DOC_LAYOUTV3 figure-separation + image-masked OCR across body pages
        fig_dir = work_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        hybrid_cache_path = work_dir / "hybrid_cache.jsonl"
        hybrid_pages = load_hybrid_cache(hybrid_cache_path)

        skip_roles = {"cover", "back_cover", "ia_boilerplate", "blank", "colophon"}
        target_pnos = [
            p.pdf_page
            for p in forensics.pages
            if 2 <= p.pdf_page <= n - 1
            and p.role not in skip_roles
            and p.pdf_page not in toc_pnos
            and p.pdf_page >= 4
        ]
        # Skip front-matter title/credits/copyright pages that are already in front_texts (keep from p.6 panoramic or first TOC)
        todo_pnos = [pno for pno in target_pnos if pno not in hybrid_pages]
        if todo_pnos:
            print(
                f"  [Hybrid] Segmenting & mask-OCRing {len(todo_pnos)} pages (PP_DOC_LAYOUTV3 + Tesseract 5)...",
                flush=True,
            )
            for idx_done, pno in enumerate(todo_pnos, start=1):
                page_obj = doc[pno - 1]
                try:
                    pw_pt, ph_pt = page_obj.get_size()
                finally:
                    page_obj.close()
                rgb_ocr = render_page_rgb(doc, pno - 1, dpi=240)
                rgb = rgb_ocr
                if rgb.shape[1] > max_page_width:
                    scale = max_page_width / float(rgb.shape[1])
                    rgb = cv2.resize(rgb, (max_page_width, int(round(rgb.shape[0] * scale))), interpolation=cv2.INTER_AREA)
                hres = segment_and_ocr_hybrid_page(
                    rgb, pno, float(pw_pt), float(ph_pt), fig_dir, layout_engine,
                    rgb_ocr=rgb_ocr, lang="spa", jpeg_quality=jpeg_quality,
                )
                hybrid_pages[pno] = hres
                save_hybrid_cache_line(hybrid_cache_path, hres)
                if idx_done % 25 == 0 or idx_done == len(todo_pnos):
                    print(f"    [Hybrid] {idx_done}/{len(todo_pnos)} pages processed (last=p.{pno}, figs={len(hres.figures)})", flush=True)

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
        cleaned_list, inferred_off = clean_pages_and_infer_offset(ocr_map, normalizer, is_two_col_book=False)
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

        # Build chapter buckets keyed by Sumario TOC entries (falling back to single body stream)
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

        # Pre-seed original Sumario page
        if toc_entries:
            s_html = ['    <section><h1>Sumario</h1><ul class="toc-list">']
            for te in toc_entries:
                pg_str = f'<span class="toc-pg">{te.printed_page}</span>' if te.printed_page else ""
                s_html.append(f'      <li>{_esc(te.title)}{pg_str}</li>')
            s_html.append("    </ul></section>")
            chapters.append(EpubChapter(id="sumario", filename="sumario.xhtml", title="Sumario", body_html="\n".join(s_html)))

        # Assign each body page to a chapter bucket
        first_toc_pno = toc_starts[0][0] if toc_starts else 1
        sections: list[dict[str, Any]] = []
        cur: dict[str, Any] = {"title": "Láminas preliminares" if first_toc_pno > 6 else "Contenido", "pages": []}
        toc_idx = 0
        for pno in sorted(hybrid_pages):
            if pno in consumed_odd_pnos:
                continue
            # Skip redundant front-matter leaves before first panoramic plate (keep p.6+ always)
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

        fig_counter = 0
        pano_counter = 0
        essay_pages_reflowed = 0
        mixed_pages_separated = 0
        total_body_words = 0
        seen_pl: set[int] = set()
        page_list: list[tuple[str, str]] = []
        nav_entries: list[tuple[str, str, int]] = [
            ("Portada", "cover.xhtml", 1),
            ("Descripción de la obra", "synopsis.xhtml", 1),
        ]
        if toc_entries:
            nav_entries.append(("Sumario", "sumario.xhtml", 1))

        for s_idx, sec in enumerate(sections, start=1):
            fname = f"ch_{s_idx:03d}.xhtml"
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
                    pb = f'<span id="pg_{printed_pg}" epub:type="pagebreak" role="doc-pagebreak" aria-label="Página {printed_pg}"/>'
                    sec_printed_pages.append(printed_pg)

                body_text = " ".join(p.text for p in paras).strip()
                is_short_caption_only = bool(page_figs) and len(body_text) <= 260 and len(paras) <= 2

                # Emit prose paragraphs first (with `[Figura N]` reference when large image follows)
                emitted_pb = False
                if paras and not is_short_caption_only:
                    for p_i, para in enumerate(paras):
                        tag_pb = pb if not emitted_pb else ""
                        emitted_pb = True
                        cls = ' class="first"' if p_i == 0 else ""
                        parts.append(f"    <p{cls}>{tag_pb}{_esc(para.text)}</p>")
                        total_body_words += len(para.text.split())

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
                out[k] = Path(v).name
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
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== pdf2epub-local: {pdf_path.name} ===", flush=True)

    forensics_cache = work_dir / "forensics.json"
    forensics = load_forensics_cache(pdf_path, forensics_cache) if use_cache else None
    if forensics is not None:
        print(f"  [Forensics] Loaded from cache (pages={forensics.n_pages}, archetype={forensics.archetype})", flush=True)
    else:
        forensics = inspect_pdf(pdf_path, sample_metrics_all=True)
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
        )
    elif mode == "fxl":
        res = convert_visual_photo_book(
            pdf_path, out_epub, work_dir, forensics, normalizer,
            workers=workers, bleed_strength=bleed_strength,
            epubcheck_jar=epubcheck_jar, tessdata_dir=tessdata_dir,
        )
    elif mode == "auto" and forensics.archetype == "visual_photo_book":
        if is_layout_engine_available():
            print("  [Route] visual_photo_book + rapid-layout available -> hybrid reflow + figure separation", flush=True)
            res = convert_hybrid_illustrated_book(
                pdf_path, out_epub, work_dir, forensics, normalizer,
                workers=workers, bleed_strength=bleed_strength,
                epubcheck_jar=epubcheck_jar, tessdata_dir=tessdata_dir,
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
