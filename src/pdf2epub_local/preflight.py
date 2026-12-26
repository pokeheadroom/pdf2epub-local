"""Fast pre-flight readiness & detection estimator (zero-LLM, zero-OCR)."""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .forensics import BookForensics, inspect_pdf
from .normalize import SpanishNormalizer
from .ocr import extract_embedded_lines
from .pdf_backend import extract_page_links, extract_pdf_bookmarks, open_pdf
from .recovery import detect_letter_spacing_anomaly


def run_preflight_check(
    pdf_path: Path | str,
    *,
    forensics: BookForensics | None = None,
    sample_pages: int = 24,
) -> dict[str, Any]:
    """Inspect a PDF before conversion and report exact digital signals, routing, and warnings.

    Never runs Tesseract or ONNX inference; finishes in ~1–3s even on 1,500+ page digital books.
    """
    rp = Path(pdf_path)
    fr = forensics if forensics is not None else inspect_pdf(rp, sample_metrics_all=True)
    norm = SpanishNormalizer(enable_symspell=False)

    n = max(1, fr.n_pages)
    layer_counts = dict(fr.layer_summary.get("page_layer_counts", {}))
    n_native_text = int(layer_counts.get("native_text_only", 0))
    n_native_sep = int(layer_counts.get("native_separated", 0))
    n_flat = int(layer_counts.get("flattened_raster", 0))
    n_blank = int(layer_counts.get("blank", 0))
    born_dig = int(fr.stats.get("born_digital_pages", 0))
    born_dig_pct = round(100.0 * born_dig / n, 1)
    has_nat_sep = bool(fr.layer_summary.get("has_native_separated_pages"))

    if fr.archetype == "visual_photo_book":
        rec_route = "hybrid_ocr_layout"
        est_ocr_pages = n_flat
        ocr_reason = "Scanned/illustrated book requires layout segmentation + OCR."
    elif has_nat_sep:
        rec_route = "hybrid_native_fast" if born_dig_pct >= 80.0 else "hybrid_ocr_layout"
        est_ocr_pages = n_flat if born_dig_pct >= 80.0 else (n_flat + n_native_sep)
        ocr_reason = (
            f"Digital PDF with {n_native_sep} embedded-image page(s): text extracted losslessly, "
            f"only {est_ocr_pages} flattened page(s) need OCR."
            if born_dig_pct >= 80.0
            else "Mixed PDF with native-separated images and flattened scans."
        )
    elif born_dig_pct >= 80.0:
        rec_route = "reflow_digital_fast"
        est_ocr_pages = n_flat
        ocr_reason = f"{born_dig_pct}% born-digital: only {est_ocr_pages} non-digital page(s) need OCR."
    else:
        rec_route = "reflow_ocr"
        est_ocr_pages = max(0, n - n_blank)
        ocr_reason = "Scanned book without reliable embedded vector text; OCR required."

    # Sample bookmarks, bold headings, italic lines, internal links, and raw spacing anomalies
    doc = open_pdf(rp)
    try:
        bookmarks = extract_pdf_bookmarks(doc)
        bm_pages = [bp for _lvl, _t, bp in bookmarks]
        probe_set = set(range(1, min(fr.n_pages, 16) + 1))
        probe_set.update(bm_pages[:10])
        for p in fr.pages:
            if p.layer_mode == "native_separated":
                probe_set.add(p.pdf_page)
                if len(probe_set) >= sample_pages + 12:
                    break
        probe_pnos = sorted(p for p in probe_set if 1 <= p <= fr.n_pages)[: max(sample_pages, 30)]

        bold_samples: list[dict[str, Any]] = []
        italic_count = 0
        bold_lines_count = 0
        font_sizes: list[float] = []
        spacing_flags: list[int] = []

        for pno in probe_pnos:
            _pw, _ph, lines = extract_embedded_lines(doc, pno - 1)
            txt = "\n".join(l.text for l in lines)
            if txt and detect_letter_spacing_anomaly(txt, norm)["flagged"]:
                spacing_flags.append(pno)
            for l in lines:
                if l.font_size and l.font_size > 0:
                    font_sizes.append(float(l.font_size))
                if l.is_italic:
                    italic_count += 1
                if l.is_bold:
                    bold_lines_count += 1
                    t_clean = l.text.strip()
                    if 3 <= len(t_clean) <= 100 and len(bold_samples) < 12:
                        bold_samples.append({
                            "pdf_page": pno,
                            "font_size": round(float(l.font_size or 0.0), 1),
                            "text": t_clean,
                        })

        # Count pages carrying PDF link annotations (fast scan on digital PDFs)
        pages_with_links = 0
        total_links = 0
        internal_links = 0
        external_links = 0
        link_sample_pages: list[int] = []
        scan_link_pnos = (
            range(1, fr.n_pages + 1)
            if born_dig_pct >= 50.0 and fr.n_pages <= 2500
            else probe_pnos
        )
        for pno in scan_link_pnos:
            lks = extract_page_links(doc, pno - 1)
            if lks:
                pages_with_links += 1
                total_links += len(lks)
                for lk in lks:
                    if lk.get("dest_page") is not None:
                        internal_links += 1
                    if lk.get("uri"):
                        external_links += 1
                if len(link_sample_pages) < 10:
                    link_sample_pages.append(pno)
    finally:
        doc.close()

    # Estimate runtime band honestly
    if est_ocr_pages <= 5:
        est_runtime = "Fast (~10–35s)"
    elif est_ocr_pages <= 80:
        est_runtime = "Moderate (~1–3 min)"
    else:
        est_runtime = f"Long ({est_ocr_pages} pages to OCR)"

    warnings: list[str] = []
    if spacing_flags:
        warnings.append(
            f"Raw spacing/stutter anomaly detected on {len(spacing_flags)} sampled page(s): {spacing_flags[:8]} "
            "(automatic pdfminer/OCR fallback will run)."
        )
    if born_dig_pct >= 80.0 and fr.stats.get("empty_or_sparse_pages", 0) >= 20:
        warnings.append(
            f"{fr.stats['empty_or_sparse_pages']} sparse digital page(s) detected (e.g., short endnotes/epigraphs) — "
            "guarded against visual_photo_book misclassification."
        )
    if not bookmarks:
        warnings.append("No embedded PDF bookmarks found; chapter splitting will rely on printed Sumario/TOC headings.")
    if bold_lines_count == 0 and born_dig_pct >= 50.0:
        warnings.append("No bold font styles detected in sampled pages (may use custom embedded font names or all-regular text).")

    # Suggest clean initial inspection page (first chapter bookmark, or native_separated page, or p.1)
    suggest_page = 1
    for _lvl, _t, bp in bookmarks:
        if bp >= 4:
            suggest_page = bp
            break
    if suggest_page == 1 and spacing_flags:
        suggest_page = spacing_flags[0]

    med_fs = round(sorted(font_sizes)[len(font_sizes) // 2], 1) if font_sizes else None
    from .vlm_ocr import assess_vlm_recommendation

    pf_payload = {
        "filename": fr.filename,
        "n_pages": fr.n_pages,
        "size_mb": fr.size_mb,
        "archetype": fr.archetype,
        "recommended_route": rec_route,
        "ocr_needed_pages_est": est_ocr_pages,
        "ocr_reason": ocr_reason,
        "estimated_runtime": est_runtime,
        "born_digital_pages": born_dig,
        "born_digital_pct": born_dig_pct,
        "layer_counts": {
            "native_text_only": n_native_text,
            "native_separated": n_native_sep,
            "flattened_raster": n_flat,
            "blank": n_blank,
        },
        "bookmarks_count": len(bookmarks),
        "bookmarks_sample": [{"level": lv, "title": t, "pdf_page": bp} for lv, t, bp in bookmarks[:12]],
        "links_scanned_all": born_dig_pct >= 50.0 and fr.n_pages <= 2500,
        "pages_with_links": pages_with_links,
        "total_links": total_links,
        "internal_links": internal_links,
        "external_links": external_links,
        "link_sample_pages": link_sample_pages,
        "typography_sample": {
            "sampled_pages": len(probe_pnos),
            "median_font_size": med_fs,
            "bold_lines": bold_lines_count,
            "italic_lines": italic_count,
            "bold_headings_sample": bold_samples,
        },
        "spacing_anomaly_sample_pages": spacing_flags,
        "suggested_inspect_page": suggest_page,
        "metadata_issues": fr.metadata_issues,
        "warnings": warnings,
    }
    from .complexity import assess_layout_complexity

    cx_rep = assess_layout_complexity(rp, forensics=fr)
    pf_payload["complexity"] = asdict(cx_rep)
    if cx_rep.classification == "designed_editorial":
        warnings.append(
            f"Heavily designed editorial layout detected (score={cx_rep.score}/100): "
            "consider `--mode html` (standalone HTML) or `--mode fxl-editorial` (pre-paginated EPUB3) for 1:1 visual fidelity."
        )
    pf_payload["vlm_recommendation"] = assess_vlm_recommendation(input_kind="pdf", preflight=pf_payload)
    return pf_payload
