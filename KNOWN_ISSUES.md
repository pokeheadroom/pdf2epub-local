# Known Issues, Observed Catches & Further Recommendations

This document logs candid defects and edge cases discovered while validating `pdf2epub-local` against real-world archival scanned books (citing only public bibliographic titles and short illustrative OCR snippets — no copyrighted book dumps or local paths).

---

## KI-01 — OSD 90° vs 270° Ambiguity on Dense Cartographic Foldout Plates

- **Observed example:** *Historia verdadera de la conquista de la Nueva España* (foldout *Mapa de Orozco y Berra*, pdf pp. 40–41).
- **What happened:** Tesseract OSD (`--psm 0`) returned `270°` CW on p. 41 instead of `90°` CW, rotating the map 180° relative to upright orientation. When bottom-strip OCR ran on the rotated map, it produced contour/hatching noise (`'ú Y% A JT 7171 “UA 4 Al EN DN b pa ! e l A, É . A: pr'`).
- **Mitigation in v0.2.0:** `is_plausible_caption()` rejected that string cleanly (`plausible=False`) despite a deceptive short-token dictionary-hit rate (`0.714`), because single-character noise fraction exceeded `0.25`. Both plates now fall back cleanly to `"Lámina / mapa (p. N)"` instead of embedding gibberish captions.
- **Recommended fix (v0.3):** Score both `90°` CW and `270°` CW candidates on map/plate pages using a combined top+bottom caption OCR plausibility check (or add a lightweight local ONNX orientation classifier) and pick the upright angle deterministically.

## KI-02 — Bleed-Through Overlapping Unnumbered TOC Headings & Roman Prefixes

- **Observed example:** *Crónica del poder* (`ÍNDICE`, pdf p. 479, overlapped by faint reversed colophon ink from p. 480).
- **What improved in v0.2.0:** Targeted bleed-suppressed left-margin crop OCR (`bleed_strength="strong"`) recovered `IV.` on entry 4 (`"IV. “...el lodo de la calumnia..." 377`).
- **What remains:**
  - Entry 1 still merges `Prólogo` + `Las maniobras y los actos` + `L` (`I.`) into a single item because faint right-edge folio `7` did not align inside the `y_frac ± 0.014` matching window and `L` lacked a trailing period.
  - Entry 5 (`425`) still misses its `V.` prefix when faint ink drops crop confidence below `35`.
  - Aggressive highlight clipping (`lo=95, hi=210`) improves faint serif Roman prefixes (`IV.`, `V.`) but can clip outer strokes on right-margin digits (e.g., `377` → `3` under strong clipping), which is why v0.2.0 intentionally runs **soft** clipping on the right margin and **strong** clipping on the left margin.
- **Recommended fix (v0.3):** Crop each detected TOC row individually by baseline band, apply dual-pass soft+strong voting for right-margin digits, and validate sequential Roman monotonicity (`I → II → III → IV → V`) to infer missing prefixes safely.

## KI-03 — Residual Archival TOC OCR Artifacts (`CaprítULO T.`, Dotted Leaders)

- **Observed example:** *Historia verdadera de la conquista de la Nueva España* (`original_index.xhtml`).
- **What improved in v0.2.0:** Excluded **24** alphabetical proper-name index pages (`ÍNDICE DE NOMBRES PROPIOS`) from the chapter TOC (reducing polluted entries from 258 → 177) and stripped long `[o0cn]{7,}` dotted-leader runs such as `0oococccoocoooooooa` and `oooooconoonnncoco`.
- **What remains:** Isolated tokens like `CaprítULO T.` (`T` misread for `I`), `dS briendo` (`descubriendo`), and short trailing fragments (`...o`) can still appear inside the archival `original_index.xhtml` listing.
- **Recommended fix (v0.3):** Trim trailing dotted-leader fragments aggressively, infer Roman numeral `I` when chapter sequencing confirms `T` immediately precedes `II`, and hyperlink `original_index.xhtml` entries directly to their corresponding spine `ch_NNN.xhtml` files.

## KI-04 — Single-Pass Tesseract Character Substitutions on Tight 2-Column Print

- **Observed example:** *Historia verdadera de la conquista de la Nueva España*.
- **What improved in v0.2.0:** Fixed `CAPÍTULO IM` → `CAPÍTULO III`, dictionary-verified leading-digit swaps (`0idores` → `oidores`, `0idor` → `oidor`, `1estigo` → `testigo`, `1an` → `tan`), and eliminated the `cap_smallcaps` / `cap_upper_smallcaps` ping-pong double count (331 real fixes vs 1,112+1,112).
- **What remains:** Infrequent non-leading substitutions where the corrupted word is still pronounceable (e.g., `anetar` for `anotar`) or tight-margin noise strings are not altered by conservative edit-distance-1 accent repair.
- **Recommended fix (v0.3):** Enable cross-engine word-level voting with the optional local ONNX `RapidOCR` hook (`latin_PP-OCRv5_rec_mobile_infer.onnx`) whenever Tesseract word confidence drops below `78` (keeping execution 100% local and non-LLM).

## KI-05 — Physical Scan & Source-Edition Anomalies Outside OCR Scope

Real archival scans contain defects that deterministic code should **flag**, not fabricate:

- **Unscanned / missing pages:** In *Crónica del poder*, the copyright leaf and first page of *Prólogo* (printed p. 7) were absent from the source scan; p. 8 starts mid-sentence (`"el ejercicio de la política..."`).
- **Publisher-printed ISBN checksum typos:** *Historia verdadera* colophon prints `978-970-07-7331-0`, which fails GS1 mod-10 validation (check digit should be `5`, not `0`). `pdf2epub-local` flags it in `metadata.provenance` rather than silently overwriting it.
- **Multiple valid ISBNs across printings:** *Historia verdadera* carries one valid ISBN in the colophon (`9789700774763`) and a different valid earlier-printing EAN-13 barcode on the back cover (`9789700760810`). Both are preserved with provenance labels.
- **Curved-spine warps & cover stickers:** Vintage paperbacks scanned without glass flattening exhibit strong gutter curvature, dark spine shadows, inverted `¡`/`¿` misread as `j`/`;`, and adhesive library/retail barcode stickers over cover art. `--dewarp` handles gentle vertical baseline bowing, while severe 3D curls warrant an optional cubic-sheet dewarping stage (`page-dewarp`) and interactive crop/inpaint review.

## KI-06 — Spanish / Publisher-Heuristic Specialization

- The bundled `es_50k.txt` frequency list, `HISTORICAL_WHITELIST`, `SAFE_REGEX_RULES`, and `pub_patterns` / `skip_re` target Spanish-language historical books.
- **Recommended fix (v0.3):** Externalize language packs (`es`, `en`, `fr`, etc.) and publisher boilerplate rules into YAML profiles, and evaluate optional Hunspell morphological lookup (`es-MX`) for inflected verbs.

## KI-07 — Inline Footnote Cross-Links & Excluded Name-Index Appendix

- Bottom-of-column footnotes are isolated cleanly into semantic `<section class="footnotes">` / `<aside epub:type="footnote">` blocks, and alphabetical name-index pages are kept out of the chapter TOC.
- **Limitation:** Inline superscript callouts inside body paragraphs are not yet linked via `<a epub:type="noteref">` to `<aside>` IDs, and excluded name-index pages are dropped rather than formatted into a dedicated two-column back-matter appendix.

## KI-08 — Fixed-Layout Photo-Book File Sizes

- **Observed example:** *México: fotografía y revolución* (246 pp., `28.39 MB` source MRC PDF → `33.96 MB` FXL EPUB3 at `1280 px` JPEG plates, quality `76`).
- Converting compact MRC JBIG2+JPX layers into universal EPUB3 JPEG images preserves photographic halftones and reader compatibility, but can exceed the source PDF size by ~10–25%.
- **Recommended fix (v0.3):** Expose `--fxl-max-width` and `--fxl-quality` on the CLI (and optional WebP export behind a flag for modern readers).

## KI-09 — Choosing `--ocr always` vs `--ocr auto`

- On modern clean single-column prints (*Crónica del poder*: embedded OCR score `0.9589` vs Tesseract 5 `0.9585`), full re-OCR adds minimal accuracy gain; `--ocr auto` is substantially faster.
- On older dense/colonial scans where embedded OCR dropped accents (*Historia verdadera*: `0.8587` → `0.9394`, **+8.07 pts**), `--ocr always` is strongly recommended.

## KI-10 — External Dependencies & Future Packaging

- `pdf2epub-local` v0.2.0 ships as a pure-Python wheel + sdist and relies on user-installed Tesseract 5 (`spa`, `eng`, `osd`) and optional Java/EPUBCheck.
- Standalone Windows portable executables (PyInstaller / Nuitka) and a lightweight GUI for interactive TOC/cover/plate review before EPUB3 export remain future milestones.

## KI-11 — `--redact-paths` Scope vs `ocr_cache.jsonl` / `forensics.json`

- Generated `report.json` files redact absolute local filesystem paths to basenames by default.
- However, internal intermediate cache files (`work/forensics.json`, created locally for fingerprint checking) record the source PDF path for debugging. Never commit `work/` or `_work/` directories (already excluded in `.gitignore`).
