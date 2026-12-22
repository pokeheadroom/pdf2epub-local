# `pdf2epub-local` (v0.5.0)

Zero-LLM, 100% local PDF/scan-to-EPUB3 converter engineered from real-world tests on archival scanned books (dense two-column chronicles with footnotes, single-column memoirs with corrupted PDF metadata and bleed-through, and large-format photography books with essays, inset ads, reproduced newspaper pages, and panoramic spreads).

- **License:** MIT (source code) — uses permissive `pypdfium2` (Apache-2.0/BSD-3) + `pdfminer.six` (MIT) + optional `pdf-inspector` (MIT) + optional `rapid-layout` `PP_DOC_LAYOUTV3` ONNX (Apache-2.0) + optional `rapidocr` Latin `PP-OCRv5` ONNX (Apache-2.0), with **zero AGPL dependencies**. The bundled Spanish frequency list `es_50k.txt` is redistributed under **CC BY-SA 4.0** (see [`NOTICE.md`](NOTICE.md)).
- **Privacy & Offline First:** No cloud APIs, no telemetry, no LLM calls, no `shell=True`, and `report.json` redacts absolute local filesystem paths to basenames by default.
- **Empirical results, failures & next steps:** See [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) for the complete `v0.5.0` verified improvements and remaining roadmap.

## Release Downloads (`v0.5.0`)

- `pdf2epub_local-0.5.0-py3-none-any.whl` — installable Python wheel
- `pdf2epub_local-0.5.0.tar.gz` — source distribution
- `SHA256SUMS.txt` — SHA-256 checksums

## Benchmark Results on Reference Corpus (All 3 Pass W3C EPUBCheck v5.4.0)

| Reference Book | Mode | Pages | Source → EPUB3 | Key `v0.5.0` Outcomes | EPUBCheck v5.4.0 |
|---|---|---:|---:|---|---|
| *Historia verdadera de la conquista de la Nueva España* | Reflowable 2-col + footnotes + 2 upright map plates | 748 | 53.42 MB → **1.62 MB** | **201 chapter-TOC entries**, **190/201 spine cross-links (0 local-median outliers)**, **57/57 footnotes preserved**, **13/57 live inline `noteref` links** (`16` dropped superscripts recovered across `13` pages; `p. 12`/`p. 50` FPs eliminated), `436,544` words, `184.3s` (cached base OCR + fresh TOC/superscripts) | **PASS** (F=0, E=0, W=0) |
| *Crónica del poder* | Reflowable 1-col | 482 | 34.28 MB → **1.02 MB** | **7/7 TOC entries**, **7/7 spine cross-links**, **2/2 live inline `noteref` links**, `249,208` words, `11.5s` (cached base OCR) | **PASS** (F=0, E=0, W=0) |
| *México: fotografía y revolución* | **Hybrid reflow + figure extraction** | 246 | 28.39 MB → **22.01 MB** *(was 33.96 MB FXL)* | **193 cropped figures**, **7 stitched panoramas** (edge-preserving seam equalization, zero bright-sky halos), **49 exact-`y` inset placements** (incl. `p. 47` Kodak ad), **48 essay pages reflowed**, **153 mixed pages separated**, **87 Stage-2 flagged pages** (`49` logged consensus/`RapidOCR` events; `p. 6` & `p. 9` fixed), **50,429 selectable words** (`+250` vs v0.4, `+1,633` vs v0.3), `225` page-list anchors, `537.4s` fresh (`Stage-2 ~194s`) | **PASS** (F=0, E=0, W=0) |

> No copyrighted PDFs, generated EPUBs, OCR caches, or ONNX model weights are included in this repository.

## Installation

```bash
# Core install (MIT source + CC BY-SA 4.0 es_50k.txt)
pip install pdf2epub_local-0.5.0-py3-none-any.whl

# Recommended extras: layer check + ONNX figure separation + Latin PP-OCRv5 escalation
pip install "pdf2epub-local[inspect,layout,neural-ocr]"
```

External user-installed tools: **Tesseract OCR 5** (`spa`, `eng`, `osd`) and optional **Java + W3C EPUBCheck v5.4.0** (discovered via `--epubcheck-jar`, `EPUBCHECK_JAR`, or `PATH`).

## Usage

```bash
pdf2epub-local inspect "book.pdf" -o forensics.json
pdf2epub-local convert "book.pdf" -o "out/book.epub" --mode auto --ocr always
pdf2epub-local validate "out/book.epub"
```

## Architecture

| Module | Role |
|---|---|
| `pdf_backend.py` | Permissive `pypdfium2` + `pdfminer.six` abstraction + lossless `extract_native_page_images()` for `native_separated` PDFs |
| `layer_check.py` | `pdf-inspector` (MIT) wrapper + per-page `native_separated` vs `flattened_raster` classifier |
| `forensics.py` | MRC audit, metadata sanitizer, `p85` photo/plate scorer, archetype classifier, fingerprinted cache |
| `layout_onnx.py` | `PP_DOC_LAYOUTV3` (Apache-2.0 ONNX) figure separation, frame expansion, nested plate merging, 240-DPI image-masked OCR, panoramic spread stitching + seam equalization |
| `recovery.py` | Multi-recipe problem-region recovery (`soft_bgnorm`, `strong_bleed`, `faint_gray_lift`, `dotted_leader_mask`, `sauvola_local`, `upscale_2x`, `dewarp_deskew`), 2-stage `RapidOCR` Latin `PP-OCRv5` escalation, dual-angle plate orientation, Roman monotonicity, `recovery_events` audit dicts |
| `ocr.py` | Multiprocessing Tesseract 5 TSV OCR, multi-recipe TOC margin voting, `RapidOCR` Latin `PP-OCRv5` (`ModelType.MOBILE`) runner |
| `layout.py` | Header/footer/folio stripping (footnote-safe leading-digit guard + generic repeating bottom-footer detector), offset voting, 2-col gutter, footnotes, cross-column/page stitching |
| `normalize.py` | `ftfy` + NFC, non-double-counting Spanish OCR rules (incl. `CAPíruLo`/`CaPftuLo`), leading-digit swaps, hardened caption plausibility guard |
| `structure.py` | GS1 ISBN-10/13 validator, back-cover blurb extractor, TextRank fallback, dual-mode TOC parser, alphabetical name-index detector |
| `epub_builder.py` | Direct `zipfile` EPUB3 writer, path-traversal guard, Reflowable / Hybrid / FXL, `nav.xhtml`, `toc.ncx` |
| `validator.py` | Portable EPUBCheck wrapper |

## Tests & Security

```bash
python -m unittest discover -s tests -v
```

`48/48` unit tests pass. See [`SECURITY.md`](SECURITY.md) for the offline/zero-LLM threat model and pre-release audit checklist.
