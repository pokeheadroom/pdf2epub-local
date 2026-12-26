"""Whole-page flattened-raster vs native-separated PDF layer checker.

Combines:
1. Optional `pdf-inspector` (MIT, Rust+Python) for fast document-level classification
   (`text_based` / `scanned` / `image_based` / `mixed`) and OCR-routing page lists.
2. Per-page structural layer classification from `pdfminer.six` + `pypdfium2`:
   - `native_separated`: real vector text + discrete embedded raster XObjects
     (figures can be cropped/extracted directly from PDF without layout ML).
   - `flattened_raster`: whole-page scanned/MRC raster (requires layout/photo
     segmentation such as `PP_DOC_LAYOUTV3` to separate figures from text).
   - `native_text_only`: vector text with no raster images.
   - `blank`: no text and no raster images.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class PdfLayerReport:
    inspector_used: str  # "pdf_inspector" | "pdfminer_fallback"
    pdf_type: str        # "text_based" | "scanned" | "image_based" | "mixed" | "unknown"
    confidence: float
    page_count: int
    pages_needing_ocr: int


def run_pdf_layer_check(pdf_path: Path) -> PdfLayerReport | None:
    """Invoke `firecrawl/pdf-inspector` (MIT) if installed; return None if unavailable."""
    try:
        import pdf_inspector  # type: ignore

        det = pdf_inspector.classify_pdf(str(pdf_path))
        needing = getattr(det, "pages_needing_ocr", []) or []
        return PdfLayerReport(
            inspector_used="pdf_inspector",
            pdf_type=str(getattr(det, "pdf_type", "unknown")),
            confidence=round(float(getattr(det, "confidence", 0.0)), 3),
            page_count=int(getattr(det, "page_count", 0)),
            pages_needing_ocr=len(needing),
        )
    except Exception as exc:
        from .bootstrap import record_tool_event
        from .diagnostics import record_pipeline_error

        record_tool_event("pdf_inspector", "warn", "runtime_load_failed", str(exc))
        record_pipeline_error("pdf_inspector", "runtime_load_failed", exc, level="warn")
        return None


def classify_page_layer_mode(
    *,
    has_smask: bool,
    is_ocr_overlay: bool,
    n_images: int,
    has_full_page_image: bool,
    visible_chars: int,
) -> str:
    """Determine whether a single page is flattened or natively separated."""
    if n_images == 0 and visible_chars < 15:
        return "blank"
    if n_images == 0:
        return "native_text_only"
    # Discrete transparent PNG illustrations/icons use `/SMask` alongside visible vector text;
    # full-page MRC scans with `/SMask` are already caught by `is_ocr_overlay` / `has_full_page_image`.
    if is_ocr_overlay or has_full_page_image:
        return "flattened_raster"
    if visible_chars >= 20:
        return "native_separated"
    return "flattened_raster"
