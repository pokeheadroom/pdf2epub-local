# `pdf2epub-local` (v0.2.0)

Zero-LLM, 100% local PDF/scan-to-EPUB3 converter engineered from real-world tests on archival scanned books (dense two-column chronicles with footnotes, single-column memoirs with corrupted PDF metadata and bleed-through, and large-format photography books with panoramic double-page spreads).

- **License:** MIT (source code) — uses permissive `pypdfium2` (Apache-2.0/BSD-3) + `pdfminer.six` (MIT) with **zero AGPL dependencies**. The bundled Spanish frequency list `es_50k.txt` is redistributed under **CC BY-SA 4.0** (see [`NOTICE.md`](NOTICE.md)).
- **Privacy & Offline First:** No cloud APIs, no telemetry, no LLM calls, no `shell=True`, and `report.json` redacts absolute local filesystem paths to basenames by default.
- **Known issues & catches:** See [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) for candid residual defects observed on real reference books and recommended next steps.

## Release Downloads (`v0.2.0`)

Attachable from the GitHub Releases page:
- `pdf2epub_local-0.2.0-py3-none-any.whl` — installable Python wheel
- `pdf2epub_local-0.2.0.tar.gz` — source distribution
- `SHA256SUMS.txt` — SHA-256 checksums

## Why Beyond Naive OCR?

Testing against 3-layer Mixed Raster Content (MRC) scanned PDFs (background JPX + foreground JPX + 1-bit JBIG2 `SMask`) exposed failure modes where `pdftotext` or single-pass OCR breaks:

1. **Corrupted PDF metadata:** Binary mojibake in `Subject`, NFD combining diacritics in `Title`/`Author`, typos (`neuva espana`), missing authors, catalog colon spacing (`Title : subtitle`), and inverted library names (`León, Luis L., 1890-1981`).
2. **Stream-order scrambling:** `pdftotext` can interleave running headers straight into body prose; coordinate-aware bounding-box extraction isolates headers, folios, columns, and footnotes cleanly.
3. **Dropped accents, small-caps & digit-swap OCR:** Soft background illumination normalization (`gray / GaussianBlur(gray, σ=31) * 245`) preserves anti-aliased stroke edges and outperformed both raw grayscale and pre-baked 1-bit JBIG2 masks on Tesseract 5 LSTM (`spa`), lifting dictionary hit rate on dense 2-column colonial scans while running ~25% faster.
4. **Multi-column prose + column footnotes:** Vertical-gutter segmentation reads left column → right column, de-hyphenates across column and page breaks, and isolates bottom-of-column footnotes.
5. **Rotated foldout plates & vertical barcodes:** Tesseract OSD detects 90°/270° rotated foldout plates, caption dict-hit + noise gating rejects map-hatching gibberish, and `zxing-cpp` decodes EAN-13 ISBN barcodes at any orientation with GS1 mod-10 checksum validation.
6. **Visual photography books:** Auto-classified via paper-relative (`p85`) tile statistics (immune to cream/yellowed paper) and exported as Fixed-Layout EPUB3 (`rendition:layout=pre-paginated`, `rendition:spread=landscape`) preserving exact even/odd spread parity.
7. **Dual-mode TOC & bleed-through recovery:** Parses both classic dotted-leader TOCs (with targeted bleed-suppressed margin OCR for faint folios and Roman prefixes) and modern top-numbered author-annotated *Sumarios*, while separating alphabetical proper-name indexes from chapter TOCs.

## Benchmark Results on Reference Corpus (All 3 Pass W3C EPUBCheck v5.4.0)

| Reference Book (Public Bibliographic Title) | Archetype / Mode | Pages | Source → EPUB3 | Nav / Page-list | Key Verified Fixes (v0.2.0) | EPUBCheck v5.4.0 |
|---|---|---:|---:|---|---|---|
| *Historia verdadera de la conquista de la Nueva España* | Reflowable 2-col + footnotes + 2 map plates | 748 | 53.42 MB → **1.62 MB** | 177 chapter-TOC parsed (24 name-index pp. excluded) | `neuva espana` → `Nueva España`, `CAPÍTULO IM` → `III`, `0idores`/`1estigo`/`1an` repaired, `oooooconoonnncoco` stripped, map-contour gibberish gated, `+8.07 pts` OCR gain (IA `0.8587` → Tess 5 `0.9394`) | **PASS** (F=0, E=0, W=0) |
| *Crónica del poder* | Reflowable 1-col | 482 | 34.28 MB → **1.02 MB** | 5 TOC parsed | `Morones.Político` → `Morones. Político`, `e!` → `el`, `IV.` recovered via bleed-suppressed left-margin OCR, catalog colon normalized, vertical back-cover credit strip excluded | **PASS** (F=0, E=0, W=0) |
| *México: fotografía y revolución* | Fixed-Layout (`pre-paginated`, `landscape`) | 246 | 28.39 MB → **33.96 MB** | 8/8 *Sumario* entries | `de!` → `del`, `Miguel Angel` → `Miguel Ángel` accent upgrade, 90°-rotated EAN-13 barcode `9786074552935` decoded, panoramic spread parity preserved | **PASS** (F=0, E=0, W=0) |

> No copyrighted PDFs, generated EPUBs, or OCR caches are included in this repository.

## Installation

### External Prerequisites (User-Installed)
- **Python** `>= 3.11`
- **Tesseract OCR 5** with `spa` (and `eng`, `osd`) traineddata available via `PATH` / `TESSDATA_PREFIX` or `--tessdata-dir`
- **Optional:** **Java** + **W3C EPUBCheck v5.4.0** JAR (discovered via `--epubcheck-jar`, `EPUBCHECK_JAR` env var, or `epubcheck` on `PATH`)
- **Optional:** `pip install "pdf2epub-local[neural-ocr]"` for local ONNX `RapidOCR` fallback on low-confidence pages

### Install from Release Wheel or Source
```bash
pip install pdf2epub_local-0.2.0-py3-none-any.whl
# or editable from source:
pip install -e .
```

## Usage

```bash
# 1. Inspect PDF structure, MRC layers, metadata issues, and archetype
pdf2epub-local inspect "book.pdf" -o forensics.json

# 2. Convert automatically (reflowable or fixed-layout) with cached forensics & redacted reports
pdf2epub-local convert "book.pdf" -o "out/book.epub" \
  --mode auto --ocr always --dpi 280 --bleed-clean soft

# Optional flags:
#   --ocr auto              Skip re-OCR on already-clean embedded pages (faster on modern prints)
#   --dewarp                Enable polynomial baseline straightening for gently curved scans
#   --bleed-clean strong    Tighter verso bleed-through clipping
#   --no-cache              Recompute forensics.json from scratch
#   --tessdata-dir PATH     Directory containing osd.traineddata
#   --epubcheck-jar PATH    Path to epubcheck.jar
#   --keep-paths            Include absolute local paths in report.json (redacted by default)

# 3. Validate any EPUB3 with EPUBCheck
pdf2epub-local validate "out/book.epub"
```

## Architecture

| Module | Role |
|---|---|
| `pdf_backend.py` | Permissive `pypdfium2` + `pdfminer.six` abstraction (BGR→RGB safe rendering, top-left word/line extraction, raw `SMask`/`GlyphLessFont`/`3 Tr` probe) |
| `forensics.py` | MRC audit, metadata mojibake/NFD sanitizer, paper-relative (`p85`) photo/plate scorer, archetype classifier, fingerprinted `forensics.json` cache |
| `vision.py` | Gaussian background normalization, soft/strong bleed suppression, projection-profile deskew, optional polynomial baseline dewarp, portable OSD lookup, border trim, `zxing-cpp` barcodes |
| `ocr.py` | Multiprocessing Tesseract 5 TSV OCR (`OMP_THREAD_LIMIT=1`), targeted TOC margin digit/Roman crop OCR, optional `RapidOCR` local ONNX hook, JSONL resume cache |
| `layout.py` | Running-header/folio filter, median offset voting, 2-col gutter segmentation, footnote isolation, cross-line/column/page de-hyphenation |
| `normalize.py` | `ftfy` + NFC, non-double-counting Spanish OCR regexes, `de!` lookahead, `.Cap` spacing, dictionary-verified leading-digit swaps, `SymSpellPy`, colonial whitelist, caption noise gating |
| `structure.py` | GS1 ISBN-10/13 mod-10 validator, back-cover blurb extractor, `networkx` TextRank fallback, dual-mode TOC parser, alphabetical name-index detector |
| `epub_builder.py` | Direct `zipfile` EPUB3 writer (uncompressed `mimetype` first), path-traversal guard, Reflowable + FXL spread parity, `nav.xhtml` (`toc`/`landmarks`/`page-list`), `toc.ncx` |
| `validator.py` | Portable EPUBCheck wrapper (`--epubcheck-jar` / `EPUBCHECK_JAR` / `PATH`) |
| `pipeline.py` & `cli.py` | End-to-end orchestrator (parallel FXL plate rendering, path-redacted reports) and Click CLI |

## Tests & Security Audit

```bash
python -m unittest discover -s tests -v
```

See [`SECURITY.md`](SECURITY.md) for the offline/zero-LLM threat model and pre-release audit checklist, and [`NOTICE.md`](NOTICE.md) for full dependency licensing.
