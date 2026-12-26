<div align="center">
  <img src="docs/assets/icon.svg" width="112" alt="pdf2epub-local logo" />
  <h1>pdf2epub-local</h1>
  <p><b>Offline-first local PDF &amp; photographed-book to EPUB3 &amp; HTML converter.<br/>Reflowable books, design-aware hybrid manuals, 1:1 <code>pre-paginated</code> EPUB3 &amp; standalone HTML — built-in <code>foliate-js</code> reader, zero cloud calls, zero GPL/AGPL.</b></p>
  <p><b>English</b> · <a href="README_ES.md">Español</a> · <a href="README_PT.md">Português</a> · <a href="README_FR.md">Français</a></p>
  <p>
    <a href="https://github.com/pokeheadroom/pdf2epub-local/releases/tag/v3.0"><img alt="Release" src="https://img.shields.io/badge/release-v3.0-10b981?style=flat-square" /></a>
    <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-3b82f6?style=flat-square" /></a>
    <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white" />
    <img alt="Platform" src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-475569?style=flat-square" />
    <img alt="EPUBCheck" src="https://img.shields.io/badge/EPUBCheck%205.4.0-0E%20%2F%200W-10b981?style=flat-square" />
    <img alt="Offline" src="https://img.shields.io/badge/cloud%20APIs-none%20%28local%20only%29-0f172a?style=flat-square" />
  </p>
</div>

> **Core promise:** Everything runs **100% locally** (`127.0.0.1` loopback for the GUI and optional `llama.cpp` server). Zero model weights (`.onnx` / `.gguf`) or copyrighted files are bundled inside the `.zip` or Python wheel. Optional Wikidata CC0 (`--verify-entities`) and Open Library / Google Books (`enrich`) lookups are strictly opt-in.

---

## What's New in `v3.0`

- **Automatic Editorial Complexity Classifier (`complexity.py`):** Zero-OCR, zero-LLM scoring (`0–100` in ~1s) detects when a heavily designed magazine, workbook, or manual surpasses reflowable EPUB3 (multi-hue accent typography, display callouts, side-by-side offset boxes, discrete graphics, colored chrome) and flags it in Pre-flight & CLI (`reflowable` / `hybrid_rich` / `designed_editorial`).
- **1:1 Editorial Fixed-Layout EPUB3 (`--mode fxl-editorial`):** Valid EPUB3 `pre-paginated` (`EPUBCheck 5.4.0` `0F/0E/0W`) pairing crisp page renders with an aligned transparent selectable/searchable PDFium text layer, clickable links, `page-list`, and automatic bookmark or printed-`ÍNDICE` TOC — matching Thorium Reader 1:1.
- **Standalone Offline HTML Viewer (`--mode html`):** Single-command offline web viewer (folder or single-file base64) with selectable text, clickable links, collapsible TOC sidebar, zoom, `1/2`-page spread toggle, keyboard arrows, and `@media print` — zero external CDNs or GPL tools.
- **Design-Aware Reflowable & Hybrid EPUB3 (`v2.14`):** Per-book font/spacing/WCAG-AA accent profiles, hybrid `PP-DocLayoutV3` table/diagram figures with collapsible `<details>` text, pull-quote + `<cite>` assembly, lossless `/SMask` born-digital routing, and built-in `foliate-js` EPUB3 reader.
- **Upstream Horizontal 2-Page Spread Splitting & Silent Windows Subprocesses (`v2.13`):** Lossless `CropBox` vector splitting + upright scanned spread splitting and zero `cmd.exe` popup flashes.

---

## Features

- **Branded Setup Wizard & In-Place Updater (`v3.0`):** Install once with **`pdf2epub-local-Setup-v3.0-win-x64.exe`** (per-user, zero Admin/UAC required) featuring hardware compatibility detection (`NVIDIA CUDA` vs `Vulkan` vs `CPU`), recommended tool presets, Start Menu/Desktop shortcuts, and an in-app **Setup & Updates** manager that verifies `SHA256SUMS.txt` and upgrades in-place with `.bak` rollback while preserving all downloaded models, dictionaries, settings, and job history.
- **Smart Engine Routing (`--ocr-engine auto`):** Fast lossless vector extraction for born-digital PDFs, classic `Tesseract 5` + `RapidOCR` (`Latin PP-OCRv5` ONNX) consensus for standard CPU OCR, and **`GLM-OCR Q8_0` (1.37 GB, MIT)** as the **default local Vision-LLM engine** for photographed folders or low-readability scans — with **`PaddleOCR-VL-1.6` (1.73 GB, Apache-2.0)** available as an optional alternative on the same `llama.cpp` runtime.
- **Auto Recommendation Prompt (GUI + CLI):** When `Engine` is set to `auto` and a job consists of photographed pages, low embedded text, or poor OCR confidence, `pdf2epub-local` actively prompts you to use or fetch **`GLM-OCR Q8_0`** instead of silently settling for degraded CPU OCR.
- **Loop & Markup Safety Ladder:** Normalizes VLM LaTeX/HTML superscripts (`\(^{35}\)`, `<sup>12</sup>`), matches plain-digit `GLM-OCR` footnote markers (`confusión.21`, `gobierno". 35`, `[57]`), splits inline-merged notes, detects runaway/counting/bleed-through loops, retries gently flattened input, and falls back to non-autoregressive OCR when needed.
- **Built-in `foliate-js` EPUB3 Reader & Side-by-Side Inspector:** Native `pywebview` (WebView2) desktop app featuring batch queue management (`+ Add PDF Files`, `+ Add PDF Folder`, `+ Add Image Folder`), zero-OCR Pre-flight with **Editorial Complexity score**, **real offline `foliate-js` EPUB3 reader** (`TOC`, `page-list`, Scrolled/Paginated, `A−`/`A+`), **Onion Skin / Split Curtain / Side-by-Side** visual comparison, and a multi-source Toolset & Models manager with local file import + SHA-256 verification.
- **Archival Layout & Quality Guards:** `PP-DocLayoutV3` ONNX figure separation & halo-free panoramic spread stitching, polynomial spine dewarping, footnote deduplication, Title-Case running-header stripping, spacing-anomaly detection (`audit`), genre dictionaries (`review-export` / `apply-revisions`), and W3C **EPUBCheck `5.4.0`** validation.

---

## UI Showcase & How to Use

<p align="center">
  <img src="docs/assets/ui-queue-v2.png" width="900" alt="pdf2epub-local v2.0.0 Desktop GUI showing Queue, Preset/Engine controls, amber GLM-OCR recommendation banner, and EPUBCheck PASS badges" />
</p>

1. **Load sources:** Click **`+ Add PDF Files`**, **`+ Add PDF Folder`**, or **`+ Add Image Folder`** (check **Recursive** for nested chapter folders).
2. **Choose preset & engine:** Leave **`Engine`** on **`auto (GLM-OCR recommended)`**. Born-digital PDFs bypass OCR automatically; photographed folders or low-readability scans display the amber **GLM-OCR recommendation banner** (and a pre-start prompt if `GLM-OCR` is not fetched yet).
3. **Inspect & verify:** Click **`Pre-flight`** before running, **`Inspect`** to compare layers via **Onion Skin / Split Curtain / Side-by-Side**, and **`Audit`** to check spacing anomalies alongside W3C **EPUBCheck `5.4.0`**.

<p align="center">
  <img src="docs/assets/ui-modal-v2.png" width="900" alt="pdf2epub-local v2.0.0 auto-mode GLM-OCR recommendation dialog before starting a photographed-page job" />
</p>

---

## Benchmark Sheets & Verified Results

<p align="center">
  <img src="docs/assets/bench-photographed-book.svg" width="900" alt="Photographed-Book Benchmark Sheet comparing Classic OCR, PaddleOCR-VL-1.6, and GLM-OCR Q8_0" />
</p>

### Photographed-Book Full Run (139 Kept Phone Photos)

| Engine | Total Time (avg/p) | Runaway Loops | Pages `> 6s` | Footnotes / Linked | Chapters | EPUB Size | Text Audit | EPUBCheck `5.4.0` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classic `v1.0.2` (Tesseract + RapidOCR) | `515.0s` (`3.71s/p`) | — | — | `48 / 4` (`8.3%`) | `7` | `0.40 MB` | `OK (0/0)` | **PASS (0E / 0W)** |
| `PaddleOCR-VL-1.6` *(raw prototype¹)* | `383.3s` (`2.76s/p`) | `3 / 139` | `3` | `38 / 35` (`92.1%`) | `8` | `0.30 MB` | `OK (0/0)` | **PASS (0E / 0W)** |
| **`GLM-OCR Q8_0` (`v2.0.0` default)** | **`382.4s` (`2.75s/p`)** | **`0 / 139`** | **`0`** | **`75 / 57` (`76.0%`, 0 FP)** | **`8`** | **`0.30 MB`** | **`OK (0/0)`** | **PASS (0E / 0W)** |

¹ Raw whole-page prototype prior to `v1.1.0`'s 3-tier anti-loop recovery ladder. `GLM-OCR` needed **0 retries** across all 139 pages (`92.43%` body dictionary hit on `≥ 40w` pages; `37,719` words vs. `37,824` non-loop Paddle words).

### 12-Hard-Page Head-to-Head (Lighting, Skew, Footnotes, URLs & Doodle Poster)

| Configuration | 12-Page Time | Avg / Page | Loops | Model Size / License | Key Notes |
| --- | :---: | :---: | :---: | :---: | --- |
| `PaddleOCR-VL-1.6` whole-page *(raw)* | `50.19s` | `4.18s` | `3 / 12` | `1.73 GB` / Apache-2.0 | `2.71s/p` excluding 3 looping pages |
| `PP-DocLayoutV3` → `PaddleOCR-VL-1.6` | `39.19s` | `3.27s` | `0 / 12` | `1.73 GB` + `124.5 MB` | Clean skips on logos/doodles; skewed boxes duplicated boundary lines |
| `PP-DocLayoutV3` → `GLM-OCR Q8_0` | `37.92s` | `3.16s` | `0 / 12` | `1.37 GB` + `124.5 MB` | Highest raw dict hit (`94.52%`); midpoint clipping trimmed 1 skewed line |
| **`GLM-OCR Q8_0` whole-page (`v2.0.0`)** | **`34.75s`** | **`2.90s`** | **`0 / 12`** | **`1.37 GB` / MIT** | **Best Spanish spelling, zero duplicates, clean URLs, all footnotes `21`/`22`/`35` kept** |

<p align="center">
  <img src="docs/assets/bench-corpus-sheet.svg" width="900" alt="Multi-Archetype Verification Sheet across 5 real reference books" />
</p>

> **Edge-case note:** Handwritten math-doodle posters at the back of photographed books can produce minor formula hiccups on `GLM-OCR`, while keeping surrounding prose coherent and loop-free. Hybrid multi-model arbitration / coherence scoring for such edge cases is planned for a future release. See [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) for full details.

---

## Supported Languages (Top 4 Toolset-Matched)

| Language | README | Tesseract (`tessdata_fast`) | `RapidOCR` (`Latin PP-OCRv5`) | `GLM-OCR` / `PaddleOCR-VL-1.6` | Notes |
| --- | :---: | :---: | :---: | :---: | --- |
| **English** | `README.md` | Bundled in fetcher (`eng`) | Supported | Supported | Primary UI/CLI language + mixed-language captions |
| **Español** | [`README_ES.md`](README_ES.md) | Bundled in fetcher (`spa`) | Supported | Supported | First-class support incl. bundled `es_50k.txt` dictionary & accent/OCR repair |
| **Português** | [`README_PT.md`](README_PT.md) | User `por.traineddata` | Supported | Supported | Full diacritic & Romance punctuation support |
| **Français** | [`README_FR.md`](README_FR.md) | User `fra.traineddata` | Supported | Supported | Full diacritic & guillemet (`« »`) typography support |

*Optional `GLM-OCR` and `PaddleOCR-VL-1.6` also recognize additional scripts (such as CJK) when installed, while the classic `Latin PP-OCRv5` ONNX recognizer targets Latin-script languages.*

---

## Installation Guides

### 1. Windows Setup Wizard (Recommended — Install Once & Update In-Place)

1. Download **`pdf2epub-local-Setup-v3.0-win-x64.exe`** from [Releases](https://github.com/pokeheadroom/pdf2epub-local/releases/tag/v3.0) and launch it (per-user install, no Administrator prompt required).
2. Choose **Recommended for This PC** (auto-detects `NVIDIA CUDA`, `Vulkan`, `Tesseract`, `Java`, and free disk space) or customize individual tools (`Core ONNX`, `tessdata_fast`, `EPUBCheck 5.4.0`, `GLM-OCR Q8_0`, `PaddleOCR-VL-1.6`, `CUDA 12.4`, `Vulkan`).
3. Finish to create Start Menu / Desktop shortcuts and launch the app. For future versions, click **`Setup & Updates`** inside the app (or run `pdf2epub-local update`) — your models, dictionaries, settings, and conversion history stay intact!

> *Prefer a zero-install folder?* **`pdf2epub-local-v3.0-win-x64-portable.zip`** + `fetch_deps.bat` is still published alongside every release (zero `.onnx`/`.gguf` weights bundled).

### 2. Python / CLI / Source Install (Windows, Linux, macOS)

```bash
# From release wheel (core CLI)
pip install pdf2epub_local-3.0-py3-none-any.whl

# Recommended extras: layer check + ONNX figure separation + RapidOCR + Desktop GUI
pip install "pdf2epub-local[inspect,layout,neural-ocr,gui]"

# Or from source checkout
git clone https://github.com/pokeheadroom/pdf2epub-local.git
cd pdf2epub-local
python -m pip install -e ".[inspect,layout,neural-ocr,gui]"
```

### 3. Fetch Models & Optional Local `GLM-OCR`

```bash
# Core toolset: PP-DocLayoutV3, RapidOCR Latin PP-OCRv5, tessdata_fast, EPUBCheck 5.4.0
pdf2epub-local setup --download-all --verify

# Add default local Vision-LLM: GLM-OCR Q8_0 (1.37 GB, MIT) + llama.cpp CUDA 12.4 runtime
pdf2epub-local setup --include-vlm --vlm-model glm-ocr

# Optional alternative: PaddleOCR-VL-1.6 (1.73 GB, Apache-2.0) — shares the same llama.cpp server
pdf2epub-local setup --include-vlm --vlm-model paddle-vl

# Offline/manual import of any file (validates ONNX/GGUF/ZIP/JAR + SHA-256)
pdf2epub-local setup --import-local glm_ocr_q8_model=/path/to/GLM-OCR-Q8_0.gguf
```

### 4. System Prerequisites

| Tool | Required? | Purpose | Install |
| --- | :---: | --- | --- |
| **Tesseract OCR 5** | Classic OCR / fallback | CPU OCR (`spa`, `eng`, `osd`, etc.) | [UB-Mannheim installer (Windows)](https://github.com/UB-Mannheim/tesseract/wiki) / `apt install tesseract-ocr` / `brew install tesseract` |
| **Java JRE 17+** | Optional | W3C EPUBCheck `5.4.0` validation | [Eclipse Adoptium](https://adoptium.net/) |

---

## CLI Quick Reference

```bash
pdf2epub-local --version
pdf2epub-local gui                                                             # Launch desktop GUI
pdf2epub-local presets                                                         # List conversion presets
pdf2epub-local preflight "book.pdf" -o preflight.json                          # Zero-OCR route + GLM-OCR recommendation
pdf2epub-local convert "book.pdf" -o "out/book.epub" --preset auto             # Digital or scanned PDF (reflow/hybrid)
pdf2epub-local convert "manual.pdf" -o "out/manual.epub" --mode fxl-editorial  # 1:1 pre-paginated EPUB3 + selectable text
pdf2epub-local convert "manual.pdf" -o "out/manual.html" --mode html           # Standalone offline HTML viewer
pdf2epub-local convert "./photos" -o "out/book.epub" --preset photographed-pages --ocr-engine auto
pdf2epub-local convert "./photos" -o "out/book.epub" --ocr-engine glm-ocr --non-interactive
pdf2epub-local review-export "out/book.epub" -o flags.json --sensitivity balanced --verify-entities
pdf2epub-local apply-revisions "out/book.epub" --flags flags.json -o "out/book_rev.epub"
pdf2epub-local enrich "out/book_rev.epub" -o "out/book_final.epub" --isbn 978...
pdf2epub-local audit "out/book.epub"                                           # Spaced-letter / bigram stutter check
pdf2epub-local validate "out/book.epub"                                        # W3C EPUBCheck 5.4.0
```

### Presets

| Preset | Default Engine | Mode | Bleed / Preprocess | Best For |
| --- | :---: | :---: | :---: | --- |
| `auto` | `auto` | `auto` | `soft` / gentle | General mixed queue (recommended) |
| `photographed-pages` | `auto` (`glm-ocr` default) | `reflow` | `soft` / `51×51` flat, no covers | Phone/camera page folders |
| `scanned-no-ocr` | `auto` | `reflow` | `strong` / Sauvola clip | Flatbed image-only PDFs |
| `born-digital` | `classic` | `auto` | off / lossless vector text | Publisher-exported digital PDFs |

---

## Architecture

| Module | Responsibility |
| --- | --- |
| `vlm_ocr.py` | Local loopback `llama-server` backend (`LocalVlmOcrServer`) supporting **`GLM-OCR Q8_0`** (default) and **`PaddleOCR-VL-1.6`**; `assess_vlm_recommendation()`, plain-digit/superscript/merged footnote parsing, markup normalization, and 3-tier anti-loop ladder |
| `image_folder.py` | Natural-sorted photo ingestion, EXIF/portrait rotation, blank filtering, gentle single-pass preprocessing, PDF assembly for Onion-Skin inspection |
| `bootstrap.py` | Multi-mirror HTTPS allowlisted fetcher (Hugging Face, ModelScope, GitHub Releases, jsDelivr CDN), local import validation (ORT/GGUF/ZIP/JAR + SHA-256), `toolset_debug.jsonl` |
| `complexity.py` / `html_export.py` | Zero-LLM editorial complexity classifier (`0–100`) + 1:1 `pre-paginated` EPUB3 (`--mode fxl-editorial`) and standalone offline HTML viewer (`--mode html`) with transparent selectable text & clickable links |
| `design_style.py` / `spread_split.py` | Per-book font/spacing/WCAG-AA accent CSS, hybrid `PP-DocLayoutV3` table/diagram figures, pull-quote `<cite>` assembly, and upstream horizontal 2-page-spread splitting (`CropBox` lossless + upright scan) |
| `gui_server.py` / `gui_app.py` / `gui_static/` | Loopback `127.0.0.1` token-authenticated `pywebview` GUI, `auto`-mode `GLM-OCR` banner & modal, **real offline `foliate-js` EPUB3 reader**, Design complexity badge, Onion Skin / Split Curtain / Side-by-Side viewer |
| `pdf_backend.py` / `layer_check.py` / `preflight.py` | Permissive `pypdfium2` + `pdfminer.six` charbox whole-word assembly, bold/italic/bookmark/link extraction, lossless `native_separated` images, zero-OCR pre-flight |
| `layout_onnx.py` / `ocr.py` / `recovery.py` | `PP-DocLayoutV3` ONNX figure separation, panorama seam equalization, parallel Tesseract + `RapidOCR` `PP-OCRv5` consensus, spacing audit & superscript recovery |
| `layout.py` / `normalize.py` / `structure.py` | Header/footer stripping, offset voting, 2-col gutters, footnotes, `ftfy`+NFC Spanish normalization, ISBN/TOC/index parsing |
| `revisions.py` / `metadata_enrich.py` / `presets.py` | Review export, recurring entity registry, opt-in Wikidata CC0 & Open Library / Google Books metadata, named presets |
| `epub_builder.py` / `validator.py` | Direct `zipfile` EPUB3 writer (path-traversal guarded) + portable W3C EPUBCheck `5.4.0` wrapper |

---

## Tests, License & Security

```bash
python -m unittest discover -s tests -v   # 147/147 unit tests passing
```

- **Code license:** MIT ([`LICENSE`](LICENSE)). Bundled Spanish dictionary `es_50k.txt` is **CC BY-SA 4.0**; vendored `foliate-js` is **MIT** / `@zip.js/zip.js` is **BSD-3-Clause** ([`NOTICE.md`](NOTICE.md)). Zero GPL/AGPL dependencies.
- **Security & privacy:** See [`SECURITY.md`](SECURITY.md) for the offline/loopback threat model and path-redaction guarantees.
- **Changelog & roadmap:** See [`CHANGELOG.md`](CHANGELOG.md) and [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).
