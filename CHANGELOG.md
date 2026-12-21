# Changelog

## 0.4.0 — 2-Stage Cross-Family Recovery, TOC Links, Seam Blending & Parallel Hybrid OCR

### Added
- **2-stage `RapidOCR` Latin `PP-OCRv5` recovery (`ocr.py`, `recovery.py`):** Explicitly configures `LangRec.LATIN` + `OCRVersion.PPOCRV5` + `ModelType.MOBILE` (7.54 MB Apache-2.0 ONNX, preserves Spanish accents). Wired into multi-page chapter-TOC recovery (`recover_toc_page_lines`) and low-confidence/suspicious-glyph hybrid masked-text escalation (`escalate_masked_lines_with_rapidocr`), emitting structured `recovery_events` provenance in `report.json`.
- **Spine chapter cross-links in `original_index.xhtml`** (Roman/chapter-number matching with non-monotonic collision guard + `rapidfuzz` fallback).
- **Inline footnote `<a epub:type="noteref">` + backlink generation** (`_link_inline_footnotes` in `pipeline.py`, CSS in `epub_builder.py`) safely emitted only for matched IDs on the same page.
- **Feathered panoramic seam equalization** (`equalize_panorama_seam` in `layout_onnx.py`).
- **Mid-column inset figure placement** (`class="plate-figure inset"` for narrow `< 62%`-width inset figures inside multi-paragraph essay pages).
- **Lossless `native_separated` XObject extraction** (`extract_native_page_images` in `pdf_backend.py`) wired to bypass ONNX layout segmentation on born-digital mixed PDFs (verified on a synthetic PDF).
- **Parallel Phase-B 240-DPI masked Tesseract OCR** (`_worker_hybrid_masked_ocr` via `ProcessPoolExecutor`).
- **4 new unit tests** (`36/36` passing).

### Fixed
- **Footnote protection regression (`57 → 28 → 57`):** Narrowed bottom-margin running-footer heuristic so numbered bottom-of-column footnotes are never stripped.
- **Front-matter Roman `VII → 7` collision:** Guarded `toc_by_pdf_page` against front-matter `Introducción`/`Prólogo` entries overwriting early body chapters.
- **Confidence calibration:** Reweighted `score_text_candidate()` toward Spanish dict-hit (`0.68`) over raw engine confidence (`0.27`) to reduce uncalibrated cross-engine tiebreak errors.
- Added `CAPíruLo` / `CaPftuLo` mixed-case variants to `_BAD_CAP_RE` and sorted `after_sample` into reading order.

## 0.3.0 — Hybrid Figure Separation, Layer Check & Multi-Recipe Recovery
- Added `layer_check.py` (MIT `pdf-inspector`), `layout_onnx.py` (Apache-2.0 `PP_DOC_LAYOUTV3` ONNX hybrid mode + panoramic stitching), `recovery.py` multi-recipe ladder, and generic repeating bottom-footer suppression. Resolved `KI-01` and `KI-02`.

## 0.2.0 — First Public Audited Release (MIT Source)
- Replaced AGPL-licensed `PyMuPDF` with permissive `pypdfium2` + `pdfminer.six`. Added fingerprinted caching, portable tool discovery, path redaction by default, `SECURITY.md`, `NOTICE.md`, `KNOWN_ISSUES.md`, and CI workflow.
