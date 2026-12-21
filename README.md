# `pdf2epub-local` (v0.3.0)

Zero-LLM, 100% local PDF/scan-to-EPUB3 converter engineered from real-world tests on archival scanned books (dense two-column chronicles with footnotes, single-column memoirs with corrupted PDF metadata and bleed-through, and large-format photography books with essays, inset ads, reproduced newspaper pages, and panoramic spreads).

- **License:** MIT (source code) — uses permissive `pypdfium2` (Apache-2.0/BSD-3) + `pdfminer.six` (MIT) + optional `pdf-inspector` (MIT) + optional `rapid-layout` `PP_DOC_LAYOUTV3` ONNX (Apache-2.0), with **zero AGPL dependencies**. The bundled Spanish frequency list `es_50k.txt` is redistributed under **CC BY-SA 4.0** (see [`NOTICE.md`](NOTICE.md)).
- **Privacy & Offline First:** No cloud APIs, no telemetry, no LLM calls, no `shell=True`, and `report.json` redacts absolute local filesystem paths to basenames by default.
- **Known issues & recommendations:** See [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) for candid catches, resolved items from v0.2, and v0.4 proposals.

## Release Downloads (`v0.3.0`)

- `pdf2epub_local-0.3.0-py3-none-any.whl` — installable Python wheel
- `pdf2epub_local-0.3.0.tar.gz` — source distribution
- `SHA256SUMS.txt` — SHA-256 checksums

## What's New in v0.3.0

1. **Whole-page flattened-raster vs native-separated layer check (`layer_check.py`):**
   Uses optional `firecrawl/pdf-inspector` (MIT) plus per-page `pdfminer.six`/`pypdfium2` checks to classify every page as `native_separated` (vector text + discrete embedded photo XObjects), `flattened_raster` (whole-page scan/MRC), `native_text_only`, or `blank` — and reports `needs_figure_segmentation` inside `pdf2epub-local inspect`.
2. **Image-masked hybrid reflow for photography & illustrated books (`layout_onnx.py`, `--mode hybrid`):**
   Instead of forcing text-heavy photography books into pinch-zoom Fixed-Layout scans, `--mode auto` now routes `visual_photo_book` PDFs to **`hybrid` reflow** whenever `rapid-layout` (`PP_DOC_LAYOUTV3` Apache-2.0 ONNX) is installed:
   - Text-heavy essay pages reflow cleanly (2-column reading order preserved).
   - Framed ads/illustrations expand to their enclosing printed border so interior copy stays inside the image.
   - Multi-photo reproduced newspaper plates merge into a single archival `<figure>` without crossing into outside commentary columns.
   - Detected figure boxes are painted white on a **240-DPI** render before Tesseract 5 OCR — eliminating stamped/interior photo garbage while recovering faint gray commentary paragraphs.
   - Accompanying prose renders first with a `[Figura N · p. P]` marker, followed by the cropped `<figure>` (and facing even/odd panoramic spreads stitch automatically!).
   - `--mode fxl` remains available whenever an exact page facsimile is preferred.
3. **Adaptive multi-recipe problem-region recovery (`recovery.py`):**
   Instead of running expensive global retries where one filter helps one corner while hurting another, problem zones run a targeted local recipe ladder (`soft_bgnorm`, `strong_bleed`, `faint_gray_lift`, `dotted_leader_mask`, `sauvola_local`, `upscale_2x`, `dewarp_deskew`) and pick the winner independently per region:
   - Resolved **KI-01** (*Historia verdadera* p. 41 upright `90° CW` map caption recovered; p. 40 contour clutter rejected cleanly).
   - Resolved **KI-02** (*Crónica del poder* p. 479: **7/7** TOC entries recovered — `Prólogo 7`, `Las maniobras y los actos 7`, `I.`–`V.`).
4. **Generic repeating bottom-footer suppression (`layout.py`):** Strips unnumbered repeating bottom-margin running footers across any language without hardcoding book titles (`47 → 1` on *México: fotografía y revolución*, leaving only genuine intro prose mentioning the title).

## Benchmark Results on Reference Corpus (All 3 Pass W3C EPUBCheck v5.4.0)

| Reference Book | Mode | Pages | Source → EPUB3 | Key Verified Outcomes (v0.3.0) | EPUBCheck v5.4.0 |
|---|---|---:|---:|---|---|
| *Historia verdadera de la conquista de la Nueva España* | Reflowable 2-col + footnotes + 2 upright map plates | 748 | 53.42 MB → **1.62 MB** | 177 chapter-TOC parsed (24 name-index pp. excluded), p. 41 *Mapa de Orozco y Berra* caption recovered upright, p. 40 noise gated, `neuva espana` → `Nueva España`, `CAPÍTULO IM` → `III` | **PASS** (F=0, E=0, W=0) |
| *Crónica del poder* | Reflowable 1-col | 482 | 34.28 MB → **1.02 MB** | **7/7 TOC entries recovered** (`Prólogo 7`, `Las maniobras 7`, `I.`–`V.`), `Morones.Político` fixed, vertical back-cover credit excluded | **PASS** (F=0, E=0, W=0) |
| *México: fotografía y revolución* | **Hybrid reflow + figure extraction** | 246 | 28.39 MB → **22.0 MB** *(was 33.96 MB FXL!)* | **193 cropped figures**, **7 stitched panoramic spreads**, **48 essay pages reflowed**, **154 mixed pages separated**, **48,796 selectable words**, `9` *Sumario* chapters, `225` page-list anchors, `47 → 1` running footer | **PASS** (F=0, E=0, W=0) |

> No copyrighted PDFs, generated EPUBs, OCR caches, or ONNX model weights are included in this repository.

## Installation

```bash
# Core install (MIT source + CC BY-SA 4.0 es_50k.txt)
pip install pdf2epub_local-0.3.0-py3-none-any.whl

# Recommended extras for layer checking & hybrid photo/text separation (MIT / Apache-2.0)
pip install "pdf2epub-local[inspect,layout]"

# Optional local ONNX cross-engine OCR fallback
pip install "pdf2epub-local[neural-ocr]"
```

External user-installed tools: **Tesseract OCR 5** (`spa`, `eng`, `osd`) and optional **Java + W3C EPUBCheck v5.4.0** (discovered via `--epubcheck-jar`, `EPUBCHECK_JAR`, or `PATH`).

## Usage

```bash
# 1. Inspect PDF structure, flattened vs native-separated layers, and archetype
pdf2epub-local inspect "book.pdf" -o forensics.json

# 2. Convert automatically (hybrid on photo books if rapid-layout is installed, else fxl; reflow on text books)
pdf2epub-local convert "book.pdf" -o "out/book.epub" --mode auto --ocr always

# Explicit modes:
#   --mode hybrid           Force image-masked layout separation + reflowable prose + extracted figures
#   --mode reflow           Pure text/2-col reflowable EPUB3
#   --mode fxl              Exact fixed-layout facsimile (double-page spreads)

# 3. Validate any EPUB3 with EPUBCheck
pdf2epub-local validate "out/book.epub"
```

## Architecture

| Module | Role |
|---|---|
| `pdf_backend.py` | Permissive `pypdfium2` + `pdfminer.six` abstraction |
| `layer_check.py` | `pdf-inspector` (MIT) wrapper + per-page `native_separated` vs `flattened_raster` classifier |
| `forensics.py` | MRC audit, metadata sanitizer, `p85` photo/plate scorer, archetype classifier, fingerprinted cache |
| `layout_onnx.py` | `PP_DOC_LAYOUTV3` (Apache-2.0 ONNX) figure separation, frame expansion, nested plate merging, 240-DPI image-masked OCR, panoramic spread stitching |
| `recovery.py` | Multi-recipe problem-region recovery (`soft_bgnorm`, `strong_bleed`, `faint_gray_lift`, `dotted_leader_mask`, `sauvola_local`, `upscale_2x`, `dewarp_deskew`), dual-angle plate orientation, Roman monotonicity |
| `vision.py` | Gaussian background normalization, bleed suppression, deskew, polynomial baseline dewarp, portable OSD lookup, border trim, `zxing-cpp` barcodes |
| `ocr.py` | Multiprocessing Tesseract 5 TSV OCR, multi-recipe TOC margin voting, optional `RapidOCR` ONNX hook, JSONL cache |
| `layout.py` | Header/footer/folio stripping (incl. generic repeating bottom-footer detector), offset voting, 2-col gutter, footnotes, cross-column/page stitching |
| `normalize.py` | `ftfy` + NFC, non-double-counting Spanish OCR rules, leading-digit swaps, caption plausibility guard |
| `structure.py` | GS1 ISBN-10/13 validator, back-cover blurb extractor, TextRank fallback, dual-mode TOC parser, alphabetical name-index detector |
| `epub_builder.py` | Direct `zipfile` EPUB3 writer, path-traversal guard, Reflowable / Hybrid / FXL, `nav.xhtml`, `toc.ncx` |
| `validator.py` | Portable EPUBCheck wrapper |

## Tests & Security

```bash
python -m unittest discover -s tests -v
```

See [`SECURITY.md`](SECURITY.md) for the offline/zero-LLM threat model and pre-release audit checklist.
