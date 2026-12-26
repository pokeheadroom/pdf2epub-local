# Third-Party Notices & License Attributions

The Python source code of `pdf2epub-local` is licensed under the **MIT License** (see [`LICENSE`](LICENSE)).
Unlike early v0.1 prototypes, `pdf2epub-local` v0.2.0 does **not** depend on AGPL-licensed PDF bindings (`PyMuPDF`).

## Bundled Data & Frontend Assets

| Asset | Source | License | Role |
|---|---|---|---|
| `src/pdf2epub_local/data/es_50k.txt` | [hermitdave/FrequencyWords](https://github.com/hermitdave/FrequencyWords) (`es/es_50k.txt`) | **CC BY-SA 4.0** | Spanish word-frequency dictionary for OCR quality scoring, leading-digit repair, caption gating, and SymSpellPy edit-distance-1 accent fixes |
| `src/pdf2epub_local/gui_static/vendor/foliate-js/` | [johnfactotum/foliate-js](https://github.com/johnfactotum/foliate-js) (`view.js`, `epub.js`, `paginator.js`, `fixed-layout.js`, `epubcfi.js`, `progress.js`, `overlayer.js`, `text-walker.js`, `search.js`) | **MIT** | Offline native ES-module EPUB3 reader inside the desktop GUI Compare view (renders actual OPF spine, CSS, fonts, images, `nav.xhtml` TOC, `page-list`, footnotes, and fixed-layout books) |
| `src/pdf2epub_local/gui_static/vendor/foliate-js/vendor/zip.js` | [@zip.js/zip.js](https://github.com/gildas-lormeau/zip.js) (bundled by `foliate-js`) | **BSD-3-Clause** | In-browser ZIP reader for `.epub` archives (`useWebWorkers: false`) |

Under CC BY-SA 4.0, any modified/derived copy of `es_50k.txt` must retain attribution and be shared under CC BY-SA 4.0 or a compatible license.

## Runtime Dependencies (Permissive Licenses)

| Package | License | Role |
|---|---|---|
| `pypdfium2` | Apache-2.0 / BSD-3-Clause (PDFium BSD-3-Clause) | PDF page rendering, metadata, text & word bounding boxes |
| `pdfminer.six` | MIT | Raw PDF object inspection (`SMask`, `GlyphLessFont`, `3 Tr`, outlines) |
| `opencv-python-headless` | Apache-2.0 | Background normalization, bleed suppression, deskew, polynomial baseline dewarping, border trim |
| `pillow` | MIT-CMU | Cover/plate JPEG encoding |
| `numpy` | BSD-3-Clause | Numerical arrays & histograms |
| `scipy` | BSD-3-Clause | Scientific utilities |
| `scikit-image` | BSD-3-Clause | Image analysis utilities |
| `zxing-cpp` | Apache-2.0 | Multi-orientation EAN-13 / ISBN barcode decoding |
| `pytesseract` | Apache-2.0 | Python wrapper around Tesseract OCR |
| `ftfy` | Apache-2.0 | Mojibake & Unicode repair |
| `symspellpy` | MIT | Edit-distance-1 frequency dictionary lookup |
| `rapidfuzz` | MIT | String matching utilities |
| `networkx` | BSD-3-Clause | Deterministic extractive TextRank (PageRank) fallback |
| `beautifulsoup4` / `lxml` | MIT / BSD-3-Clause | Markup utilities |
| `click` / `PyYAML` / `tqdm` / `regex` | BSD-3-Clause / MIT / MPL-2.0 / Apache-2.0 | CLI, configuration, progress, regex |

## External Tools (Not Bundled; User-Installed)

| Tool | License | Role |
|---|---|---|
| [Tesseract OCR 5](https://github.com/tesseract-ocr/tesseract) (`spa`, `eng`, `osd`) | Apache-2.0 | Local LSTM OCR and page orientation detection (OSD) |
| [W3C EPUBCheck](https://github.com/w3c/epubcheck) (v5.4.0 recommended) | BSD-3-Clause | Standards-conformance validation via Java CLI |
| Optional: [pdf-inspector](https://github.com/firecrawl/pdf-inspector) | MIT | Fast Rust-backed document-level classification (`text_based` / `scanned` / `image_based` / `mixed`) |
| Optional: [rapid-layout](https://github.com/RapidAI/RapidLayout) (`PP_DOC_LAYOUTV3` ONNX) | Apache-2.0 | Local non-LLM figure/photo/text layout segmentation for flattened illustrated & photography books |
| Optional: [RapidOCR](https://github.com/RapidAI/RapidOCR) + `onnxruntime` | Apache-2.0 / MIT | Optional local ONNX cross-engine fallback for low-confidence pages |

## Conceptual References (Clean-Room; No Code Copied)

- `unpaper` (GPL-2.0) / `ScanTailor` (GPL-3.0) — concept-only reference for projection-profile deskew and border cropping.
- `page-dewarp` (MIT) — conceptual background for curved-baseline page straightening.
- `bleed-through-cleaner` — conceptual background for adaptive paper-white highlight clipping.
