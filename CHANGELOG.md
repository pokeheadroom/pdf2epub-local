# Changelog

## 0.3.0 — Hybrid Figure Separation, Layer Check & Multi-Recipe Recovery

### Added
- **`layer_check.py` (MIT `pdf-inspector` integration + per-page layer mode):** Classifies documents and individual pages as `native_separated`, `flattened_raster`, `native_text_only`, or `blank`, flagging `needs_figure_segmentation` inside `pdf2epub-local inspect` and `forensics.json`.
- **`layout_onnx.py` (Apache-2.0 `rapid-layout` `PP_DOC_LAYOUTV3` ONNX):**
  - Automatic routing of `visual_photo_book` PDFs to `--mode hybrid` when `rapid-layout` is installed (keeping `--mode fxl` as explicit override/fallback).
  - Enclosing printed-frame expansion (keeps framed ads/illustrations together with their interior copy).
  - Multi-photo nested-plate merging (keeps reproduced newspaper pages as one archival `<figure>` without crossing into outside commentary columns).
  - Dual-resolution pipeline: ONNX layout on `~1280px`, figure crops preserved in natural color, **240-DPI white-masked Tesseract 5 OCR** with gentle faint-gray contrast lift.
  - Facing even/odd **panoramic spread detection & stitching** (`pano_NNN_MMM.jpg`).
  - Resumable `hybrid_cache.jsonl` cache (`9.5s` cached rebuild on 246-page photography book).
- **`recovery.py` (adaptive multi-recipe local recovery engine):**
  - Complementary OpenCV recipe ladder: `soft_bgnorm`, `strong_bleed`, `faint_gray_lift`, `dotted_leader_mask`, `sauvola_local`, `upscale_2x`, `dewarp_deskew`.
  - Dual-angle `90°`/`270°` caption orientation resolution (`resolve_plate_orientation_dual_angle`).
  - Sequential Roman-prefix monotonicity inference (`enforce_roman_monotonicity`).
- **Generic repeating bottom-footer detector** in `layout.py` (works across languages without hardcoding titles).
- **7 new unit tests** (`32/32` passing).

### Fixed
- **KI-01:** Recovered upright `90° CW` orientation and exact caption on *Historia verdadera* p. 41 (*Mapa de Orozco y Berra*); hardened `is_plausible_caption()` to reject `$`/symbol/digit/short-token map clutter on p. 40.
- **KI-02:** Multi-recipe margin voting + Roman monotonicity recovered **7/7** TOC entries on *Crónica del poder* p. 479 (`Prólogo 7`, `Las maniobras y los actos 7`, `I.`–`V.`).
- Fixed `_extract_folio_from_line()` to match lowercase letters before trailing folios (e.g., `Introducción 25`), eliminating running-footer leaks (`47 → 1` on *México: fotografía y revolución*).

## 0.2.0 — First Public Audited Release (MIT Source)
- Replaced AGPL-licensed `PyMuPDF` with permissive `pypdfium2` + `pdfminer.six`.
- Added fingerprinted `forensics.json` cache, parallel FXL rendering, portable tool discovery, path redaction by default, alphabetical name-index exclusion, caption plausibility gating, Spanish OCR regex & dictionary-verified leading-digit fixes, `SECURITY.md`, `NOTICE.md`, `KNOWN_ISSUES.md`, CI workflow, and 25 unit tests.
