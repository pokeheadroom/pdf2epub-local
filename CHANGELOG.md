# Changelog

## 0.5.0 — Cross-Engine Consensus, Monotonic TOC Linking, Superscript Recovery & Edge-Preserving Seam Blending

### Added
- **Cross-engine token-level consensus (`recovery.py`):** Aligns Tesseract and `RapidOCR` Latin `PP-OCRv5` lines via `rapidfuzz` (merging same-baseline split fragments first) and selects per-token / per-line Spanish dictionary + accent winners, penalizing stray isolated consonants (`"y r revolución"` on p. 9) while repairing faint-gray Tesseract artifacts (`"Francisco |. Madero"`, `"retónca"` on p. 6).
- **Printed-page proximity + monotonic chapter linking (`pipeline.py`):** Resolves `original_index.xhtml` links via `abs(ch_printed_page - toc_printed_page) <= 3` with monotonic chapter-index guards and front-matter exclusion, lifting *Historia verdadera* TOC links to **190/201 fresh (`196/209` on cached TOC snapshot), 0 local-median outliers**, and *Crónica del poder* to **7/7**.
- **Superscript-aware footnote callout recovery (`layout.py`, `recovery.py`, `pipeline.py`):** Deskews `gray_fn` to match OCR line boxes, inspects upper-zone connected components strictly above baseline ink, clusters multi-digit superscripts (`10`, `20`), gates digit OCR via `pytesseract.image_to_data` confidence (`>= 65`), and supports `*`/`?`/`!` lookbehind with 1–3 digit footnote IDs (`13/57` live `noteref` links on *Historia verdadera*, `2/2` on *Crónica del poder*).
- **Edge-preserving panoramic seam equalization (`layout_onnx.py`):** Replaces flat scalar gain with a strictly-brightening curved spine-shadow lift plus edge-preserving bilateral vertical smoothing and dark-foreground halo floor (`max_sky_drop <= 14.3` across all 8 real panoramic spreads while reducing seam jumps).
- **Exact `y`-coordinate inset anchoring (`pipeline.py`):** Maps narrow inset figure `y0/y1` bboxes onto exact `LineBox` paragraph boundaries instead of naive `len(paras) // 2`.
- **Parallel Stage-2 `RapidOCR` & ONNX GPU provider wiring (`ocr.py`, `layout_onnx.py`, `pipeline.py`):** Caps ONNX Runtime `intra_op_num_threads=1` inside parallel workers to prevent CPU thread oversubscription, tightens Stage-2 trigger rate (`64/214` cache / `87/237` live hybrid vs `166/214` draft; fresh *México* runtime `537.4s`, `Stage-2 ~194s`), fixes `RapidLayoutInput` GPU configuration to pass `engine_cfg={"use_cuda": True}` / `{"use_dml": True}` with `RuntimeWarning` fallback, and formats `after_sample` in column reading order.
- **Expanded `native_separated` XObject extractor (`pdf_backend.py`):** Supports `FlateDecode`, `DCTDecode`, `JPXDecode`, `DeviceCMYK`, and `/SMask` alpha compositing onto white.
- **Cross-platform path redaction (`pipeline.py`):** Redacts both POSIX and Windows absolute paths to basenames inside `report.json`.
- **12 new unit tests** (`48/48` passing).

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
