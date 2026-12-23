# `pdf2epub-local` (v1.1.0)

Offline-first, 100% local PDF/image-folder-to-EPUB3 converter combining classic CPU OCR (`Tesseract 5` + `RapidOCR` Latin `PP-OCRv5` ONNX consensus) with an **optional primary Vision-LLM OCR engine (`PaddleOCR-VL-1.6-GGUF`, Apache-2.0)** via loopback `llama.cpp` server for photographed book pages — zero cloud calls, zero telemetry, zero AGPL dependencies.

- **License:** MIT (source code) — uses permissive `pypdfium2` (Apache-2.0/BSD-3) + `pdfminer.six` (MIT) + optional `pdf-inspector` (MIT) + optional `rapid-layout` `PP_DOC_LAYOUTV3` ONNX (Apache-2.0) + optional `rapidocr` Latin `PP-OCRv5` ONNX (Apache-2.0) + optional `pywebview` (BSD-3), with **zero AGPL dependencies**. The bundled Spanish frequency list `es_50k.txt` is redistributed under **CC BY-SA 4.0** (see [`NOTICE.md`](NOTICE.md)).
- **Privacy & Offline First:** Core conversion has no cloud APIs, no telemetry, no LLM calls, no `shell=True`, and `report.json` redacts absolute local filesystem paths to basenames by default. Optional Wikidata entity verification (`--verify-entities`) and Open Library / Google Books enrichment (`enrich`) are strictly opt-in HTTPS requests.
- **Empirical results, failures & next steps:** See [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) for verified benchmark outcomes and archival audit notes.

## Release Downloads (`v1.1.0`)

- `pdf2epub-local-v1.1.0-win-x64-portable.zip` — standalone Windows desktop GUI executable with monochrome eye-on-page icon and `fetch_deps.bat` (zero ONNX/GGUF weights bundled; multi-source toolset fetcher + optional `PaddleOCR-VL-1.6-GGUF` & `llama.cpp` CUDA/Vulkan fetcher + local file import included)
- `pdf2epub_local-1.1.0-py3-none-any.whl` — installable Python wheel
- `pdf2epub_local-1.1.0.tar.gz` — source distribution
- `SHA256SUMS.txt` — SHA-256 checksums

## Benchmark Results on Reference Corpus (All 4 Pass W3C EPUBCheck v5.4.0)

| Reference Book | Mode | Pages | Source → EPUB3 | Key `v0.6.1` Outcomes | EPUBCheck v5.4.0 |
|---|---|---:|---:|---|---|
| *La CIA y la guerra fría cultural* | **Digital `native_separated` fast path** (`mode="auto"`) | 1,689 | 5.10 MB → **1.86 MB** | Classified `text_reflowable_1col` (**99.9% born-digital**), **`50.8s`** *(was `2,659.2s` / 44.3 min!)*, **`34` chapters from PDF bookmarks**, **`2,623` bidirectional `[N]`/`[*]`/`[**]` ↔ `«` links** (`+51` vs v0.6.0), **`17` exact-`y` native figures**, refined `sumario.xhtml` page numbers, `p. 1689` `[42]` preserved, `Society's` + `zaristas-estalinistas` clean, **`audit`: `0` flagged pages / `0` files** | **PASS** (F=0, E=0, W=0) |
| *Historia verdadera de la conquista de la Nueva España* | Reflowable 2-col + footnotes + 2 upright map plates | 748 | 53.42 MB → **1.63 MB** | **201 chapter-TOC entries**, **190/201 spine cross-links (0 local-median outliers)**, **57/57 footnotes preserved**, **13/57 live inline `noteref` links**, `436,610` words *(cached OCR regression check)* | **PASS** (F=0, E=0, W=0) |
| *Crónica del poder* | Reflowable 1-col | 482 | 34.28 MB → **1.02 MB** | **7/7 TOC entries**, **7/7 spine cross-links**, **2/2 live inline `noteref` links**, `249,268` words, **`audit`: `0/0`** *(cached OCR regression check)* | **PASS** (F=0, E=0, W=0) |
| *México: fotografía y revolución* | Hybrid reflow + figure extraction | 246 | 28.39 MB → **22.01 MB** *(was 33.96 MB FXL)* | **193 cropped figures**, **7 stitched panoramas** (halo-free seam blending), `50,437` selectable words *(cached OCR/layout regression check)* | **PASS** (F=0, E=0, W=0) |

> No copyrighted PDFs, generated EPUBs, OCR caches, or ONNX model weights are included in this repository or release binaries.

## Quickstart / Windows Portable Setup

On Windows, run **`fetch_deps.bat`** (included inside the portable release zip and at [`scripts/fetch_deps.bat`](scripts/fetch_deps.bat)):
- **Portable mode** (next to `pdf2epub-local-gui.exe` / `.portable`): calls `pdf2epub-local-gui.exe --setup-download-all` to fetch & SHA-256 verify optimal ONNX models, `tessdata_fast`, and W3C EPUBCheck `5.4.0`.
- **Source checkout mode** (inside the repo): creates/activates `.venv`, installs `pdf2epub-local[inspect,layout,neural-ocr,gui]`, and runs `python -m pdf2epub_local setup --download-all --verify`.
- Reports missing system runtimes (`tesseract` and `java`) without aborting, and keeps the window open (`pause`) on exit.

## Installation

```bash
# Core install (MIT source + CC BY-SA 4.0 es_50k.txt)
pip install pdf2epub_local-1.1.0-py3-none-any.whl

# Recommended extras: layer check + ONNX figure separation + Latin PP-OCRv5 + Desktop GUI
pip install "pdf2epub-local[inspect,layout,neural-ocr,gui]"
```

External user-installed tools: **Tesseract OCR 5** (`spa`, `eng`, `osd`) and optional **Java + W3C EPUBCheck v5.4.0** (managed via `pdf2epub-local setup` or the GUI **Toolset & Models** tab, which supports multiple mirrors + manual local file import with format/hash verification).

## Usage

```bash
pdf2epub-local --version
pdf2epub-local presets
pdf2epub-local preflight "book.pdf" -o preflight.json
pdf2epub-local inspect "book.pdf" -o forensics.json
pdf2epub-local convert "book.pdf" -o "out/book.epub" --preset auto
pdf2epub-local convert "./photos_folder" -o "out/book.epub" --preset photographed-pages --ocr-engine auto
pdf2epub-local review-export "out/book.epub" -o review_flags.json --genre historia_mexico --sensitivity balanced --verify-entities
pdf2epub-local apply-revisions "out/book.epub" --flags review_flags.json -o "out/book_revised.epub" --genre historia_mexico
pdf2epub-local enrich "out/book_revised.epub" -o "out/book_final.epub" --isbn 978...
pdf2epub-local audit "out/book.epub"
pdf2epub-local validate "out/book.epub"
pdf2epub-local setup --download-all
pdf2epub-local setup --include-vlm   # optional: PaddleOCR-VL-1.6-GGUF + llama.cpp CUDA runtime
pdf2epub-local gui
```

## Architecture

| Module | Role |
|---|---|
| `vlm_ocr.py` | Optional local `PaddleOCR-VL-1.6-GGUF` engine via loopback `127.0.0.1` `llama-server`: LaTeX/HTML superscript normalization (`\(^{35}\)` → `³⁵`), 5-rule repetition/counting-loop detector, and 3-tier recovery ladder (raw VLM → gentle-flat retry w/ `repeat_penalty=1.22` → non-autoregressive `RapidOCR`/Tesseract fallback) |
| `image_folder.py` | Photographed/scanned page-folder ingestion: prefers `PaddleOCR-VL-1.6` when installed (`--ocr-engine auto|vlm`), or single-pass gentle flattening (`51×51` close, zero Sauvola ink wipe) + classic OCR consensus |
| `presets.py` | Named config presets (`auto`, `scanned-no-ocr`, `photographed-pages`, `born-digital`) with explicit CLI override precedence |
| `revisions.py` | Coherence review export (`balanced`/`strict`/`relaxed`), recurring entity registry + alias normalization, opt-in Wikidata CC0 lookup, revision applicator, genre JSON dictionaries |
| `metadata_enrich.py` | Opt-in HTTPS Open Library / Google Books metadata, synopsis, `dc:subject`, and cover enrichment |
| `pdf_backend.py` | Permissive `pypdfium2` + `pdfminer.six` abstraction: charbox whole-word assembly (zero kerning stutter), inline bold/italic/font-size extraction, PDF bookmarks, internal/external PDF link extraction, lossless `extract_native_page_images()`, and `extract_pdfminer_lines()` fallback |
| `preflight.py` | Fast zero-OCR pre-flight estimator (archetype, routing, OCR-page estimate, bookmarks, links, bold headings, spacing anomalies) |
| `layer_check.py` | `pdf-inspector` (MIT) wrapper + per-page `native_separated` vs `flattened_raster` classifier |
| `forensics.py` | MRC audit, metadata sanitizer, `p85` photo/plate scorer, born-digital-aware archetype classifier, fingerprinted cache |
| `bootstrap.py` | Multi-source allowlisted HTTPS toolset fetcher (ModelScope, Hugging Face, GitHub Releases, jsDelivr CDN), local file import validation (ORT load / ZIP+JAR / SHA-256), and `toolset_debug.jsonl` diagnostics |
| `gui_server.py` / `gui_app.py` / `gui_static/` | Loopback-only (`127.0.0.1`) token-authenticated `pywebview` GUI: queue runner, pre-flight & audit controls, Onion Skin / Split Curtain / Side-by-Side viewer, and live pre-conversion visual cross-reference overlay |
| `layout_onnx.py` | `PP_DOC_LAYOUTV3` (Apache-2.0 ONNX) figure separation, frame expansion, nested plate merging, 240-DPI image-masked OCR, panoramic spread stitching + edge-preserving seam equalization |
| `recovery.py` | Multi-recipe problem-region recovery, 2-stage `RapidOCR` Latin `PP-OCRv5` consensus, `detect_letter_spacing_anomaly()`, `audit_epub_text_quality()`, superscript recovery, dual-angle plate orientation |
| `ocr.py` | Multiprocessing Tesseract 5 TSV OCR (spacing-anomaly-penalized quality scoring), multi-recipe TOC margin voting, `RapidOCR` Latin `PP-OCRv5` runner |
| `layout.py` | Header/footer/folio stripping, offset voting, 2-col gutter, footnotes, bold `h2`/`h3` promotion, inline style-run preservation, cross-column/page stitching |
| `normalize.py` | `ftfy` + NFC, non-double-counting Spanish OCR rules, leading-digit swaps, hardened caption plausibility guard |
| `structure.py` | GS1 ISBN-10/13 validator, back-cover blurb extractor, TextRank fallback, dual-mode TOC parser, alphabetical name-index detector |
| `epub_builder.py` | Direct `zipfile` EPUB3 writer, path-traversal guard, Reflowable / Hybrid / FXL, `nav.xhtml`, `toc.ncx` |
| `validator.py` | Portable EPUBCheck wrapper |

## Tests & Security

```bash
python -m unittest discover -s tests -v
```

`82/82` unit tests pass. See [`SECURITY.md`](SECURITY.md) for the offline/local threat model and pre-release audit checklist.
