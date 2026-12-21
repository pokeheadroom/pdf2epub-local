# Changelog

## 0.2.0 — First Public Audited Release (MIT Source)

### Changed
- **Permissive PDF backend (`pdf_backend.py`):** Replaced AGPL-licensed `PyMuPDF` with `pypdfium2` (Apache-2.0/BSD-3-Clause) + `pdfminer.six` (MIT) for rendering, metadata, text/bbox extraction, and raw `SMask`/`GlyphLessFont`/`3 Tr`/outline probing.
- **Portable tool discovery:** Removed all hardcoded local paths and default CPU worker counts; `validator.py` discovers EPUBCheck via `--epubcheck-jar`, `EPUBCHECK_JAR`, or `PATH`; `vision.py` discovers `osd.traineddata` via `--tessdata-dir`, `TESSDATA_PREFIX`, `PATH`, and OS standard roots.
- **Path redaction by default:** `report.json` redacts absolute local filesystem paths to basenames unless `--keep-paths` is explicitly supplied.
- **No book-specific subjects hardcoded:** Removed hardcoded photography subjects from `convert_visual_photo_book`.

### Added
- **Fingerprinted `forensics.json` cache** (`load_forensics_cache` / `save_forensics_cache` + `--no-cache`) to skip redundant multi-hundred-page metric scans on rebuilds.
- **Parallel FXL plate rendering** via `ProcessPoolExecutor`.
- **Bleed-through suppression modes** (`--bleed-clean soft|strong`) and **targeted TOC margin crop OCR** (`ocr_toc_margin_hints`) for faint single-digit folios and Roman-numeral prefixes.
- **Optional polynomial baseline dewarping** (`--dewarp`) for gently bowed scans.
- **Optional local ONNX `RapidOCR` cross-engine hook** for low-confidence Tesseract pages.
- **Alphabetical name-index detector** (`is_alphabetical_name_index_page` / `name_index` role) keeping proper-name back-matter indexes out of chapter TOCs.
- **Caption plausibility gating** (`is_plausible_caption`) combining dictionary-hit rate and single-character/punctuation noise checks across bottom and top plate strips.
- **New OCR repairs:** `de!`/`a!`/`e!` punctuation lookahead, `.Cap` missing-space repair (`Morones.Político` → `Morones. Político`), `CAPÍTULO IM` → `CAPÍTULO III`, dictionary-verified leading-digit swaps (`0idores`, `1estigo`, `1an`), `[o0cn]{7,}` dotted-leader stripping, catalog colon spacing (`Title : subtitle` → `Title: subtitle`), accented-author reconciliation, and title-page newline-collapsed typo recovery with initial capitalization.
- **Cross-column de-hyphenation & stitching** in `layout.py`.
- **Security hardening:** EPUB ZIP path-traversal guard (`_safe_oebps_href`), `tempfile.TemporaryDirectory()` OSD cleanup, `SECURITY.md`, `NOTICE.md`, `KNOWN_ISSUES.md`, GitHub Actions CI, and 25 stdlib unit tests.

### Fixed
- Eliminated `cap_smallcaps` / `cap_upper_smallcaps` regex ping-pong double counting (matching only malformed spellings).
- Fixed metadata title typo recovery leaving a lowercase initial character when triggered.
