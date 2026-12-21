# Known Issues, Resolved Catches & Next-Step Recommendations

This document tracks candid findings from testing `pdf2epub-local` against real-world archival scanned books (public bibliographic titles and short illustrative OCR snippets only — zero copyrighted book dumps or local paths).

---

## Resolved in v0.3.0

- **KI-01 (OSD `90°` vs `270°` ambiguity on cartographic plates)** — **RESOLVED via dual-angle `90°`/`270°` caption scoring (`recovery.py`):**
  On *Historia verdadera* p. 41 (*Mapa de Orozco y Berra*), `resolve_plate_orientation_dual_angle()` automatically recovered the upright `90° CW` orientation and exact caption (`"Mapa de Orozco y Berra, que marca el movimiento militar de Cortés en torno a Tenochtitlan"`). On p. 40, hardened `is_plausible_caption()` rejected map-hatching clutter (`"$ .. a E [Or mr popa..."`) and fell back cleanly to `"Lámina / mapa (p. 40)"`.
- **KI-02 (Bleed-through merging unnumbered TOC headings & dropping `IV.`/`V.`)** — **RESOLVED via per-zone multi-recipe margin voting + Roman monotonicity (`ocr.py` + `recovery.py`):**
  On *Crónica del poder* (`ÍNDICE`, p. 479), voting independently across `soft_bgnorm`, `dotted_leader_mask`, and `strong_bleed` (without aggressive clipping corrupting `377 → 3`) plus sequential Roman monotonicity recovered **7/7 entries** (`Prólogo 7`, `Las maniobras y los actos 7`, `I.`–`V.`).
- **Photobook FXL-only flattening** — **RESOLVED via `layer_check.py` + `layout_onnx.py` (`--mode hybrid`):**
  *México: fotografía y revolución* converted from `28.39 MB` source PDF → **`22.0 MB` reflowable hybrid EPUB3** (vs `33.96 MB` FXL in v0.2), extracting **193 separate figures**, stitching **7 panoramic facing spreads**, reflowing **48 essay pages**, and separating **154 mixed pages** with `0` EPUBCheck errors/warnings.

---

## Open Issues & Recommendations (for v0.4 Review)

### KI-03 — Residual Archival TOC OCR Artifacts (`CaprítULO T.`, Dotted Leaders)
- **Observed example:** *Historia verdadera de la conquista de la Nueva España* (`original_index.xhtml`).
- **Status:** 24 alphabetical proper-name index pages excluded (`258 → 177` entries) and `[o0cn]{7,}` noise stripped, plus `remove_dotted_leaders()` is now available in `recovery.py`. However, running `dotted_leader_mask` only on margin crops has not yet been applied to **full-body** multi-page historical TOC pages (`CaprítULO T.`, `dS briendo`, trailing `...o`).
- **Recommendation (v0.4):** Trigger `recover_problem_region(..., recipe_names=["soft_bgnorm", "dotted_leader_mask", "sauvola_local"])` on detected chapter-TOC body rows whose confidence `< 75` or that match dot-leader heuristics, and link `original_index.xhtml` entries directly to spine `ch_NNN.xhtml` chapters.

### KI-04 — Multi-Recipe Problem-Region Recovery Wiring Beyond TOC & Maps
- **Current state:** `recovery.py` implements the full local recipe ladder (`soft_bgnorm`, `strong_bleed`, `faint_gray_lift`, `dotted_leader_mask`, `sauvola_local`, `upscale_2x`, `dewarp_deskew`) and is wired into TOC margins and map-plate orientation. General body paragraphs and photo-book captions are not yet automatically escalated on low-confidence lines (e.g., occasional `retónca` / `maguey` / `bacia` on faint-gray captions in *México: fotografía y revolución*).
- **Recommended architecture (instead of brute-force full-book multi-pass retries):**
  1. **Score-gated per-region fallback:** Only re-OCR lines/crops where Tesseract word conf `< 75`, dict-hit `< 0.70`, or noise regex fires — keeping clean pages fast.
  2. **Per-zone winner selection:** Keep different recipes for different margins/blocks on the same page (proven on *Crónica del poder* p. 479 where `strong_bleed` won left Roman prefixes while `soft_bgnorm` won right digits).
  3. **2-stage cross-family escalation:** Classical OpenCV variants first → optional local ONNX `RapidOCR` (`latin_PP-OCRv5_rec_mobile_infer.onnx`) second so a different model family breaks correlated Tesseract errors (like `anetar` for `anotar`).
  4. **Provenance logging:** Emit a `recovery_events` list in `report.json` recording which recipe won each flagged region.

### KI-05 — Panoramic Spread Exposure Seam & Figure Placement Granularity
- **Observed examples (*México: fotografía y revolución*):**
  - Stitched panoramas (`pano_006_007`, `pano_024_025`, `pano_034_035`, `pano_080_081`) align geometrically cleanly across facing scans, though physical scanner exposure differences between left and right leaves leave a faint vertical tone step at the center fold.
  - Mixed pages (`p. 47` Kodak ad inset, `p. 15` Villa commentary) currently place extracted figure(s) **after** the page's prose block with a `[Figura N · p. P]` marker. True inline anchoring (inserting `p. 47`'s Kodak ad between paragraph 3 and paragraph 4 right where the right column wraps) would be even smoother.
- **Recommendations (v0.4):**
  - Add optional horizontal gain-matching / feathered luminance equalization across the 24px seam strip of stitched panoramas (preserving original tones away from the fold).
  - Use `PP_DOC_LAYOUTV3` vertical reading order to place inset figures mid-page when a photo sits inside a 2-column essay page.

### KI-06 — Native-Separated Mixed PDF Direct XObject Extraction
- **Current state:** `layer_check.py` accurately distinguishes `native_separated` pages (real vector text + discrete embedded raster XObjects) from `flattened_raster` pages (whole-page scans/MRC) using `pdf-inspector` + `pdfminer.six`.
- **Recommendation (v0.4):** When a page is flagged `native_separated`, extract each embedded `Image` XObject directly losslessly from the PDF stream with its exact page placement bbox instead of invoking `PP_DOC_LAYOUTV3`, reserving ONNX layout segmentation strictly for `flattened_raster` pages.

### KI-07 — Single-Page Scan Anomalies Outside OCR Scope
- **Unscanned / missing leaves:** e.g., *Crónica del poder* omits the copyright leaf and *Prólogo* p. 7 (p. 8 opens mid-sentence `"el ejercicio de la política..."`).
- **Publisher-printed ISBN checksum typos:** e.g., *Historia verdadera* colophon prints `978-970-07-7331-0` (fails GS1 mod-10; check digit should be `5`, not `0`). Flagged in provenance, never silently rewritten.
- **Multiple valid ISBNs across printings:** *Historia verdadera* has both valid colophon `9789700774763` and valid earlier-printing back-cover barcode `9789700760810`.
- **Curved-spine warps & cover stickers:** Vintage paperbacks scanned without glass flattening cause severe 3D curls, `¡`/`¿` misread as `j`/`;`, and adhesive stickers over cover art. `--dewarp` handles gentle vertical bowing; severe curls warrant an optional cubic-sheet solver (`page-dewarp`) and interactive crop/review step.

### KI-08 — Hybrid Processing Throughput & Optional Parallelism
- Running `PP_DOC_LAYOUTV3` ONNX + 240-DPI masked Tesseract sequentially across 237 pages took ~6.6 minutes (`~1.6s/page` CPU). Cached rebuilds already take **`9.5s`**.
- **Recommendation (v0.4):** Batch/parallelize the masked Tesseract 240-DPI step across CPU workers (just like `ocr.py`) while running ONNX inference on GPU/DirectML or batched CPU sessions — cutting fresh 250-page hybrid conversions to `< 90s`.

### KI-09 — Language Specialization, Footnote Links & Name-Index Appendix
- Bundled `es_50k.txt`, `HISTORICAL_WHITELIST`, `SAFE_REGEX_RULES`, and publisher regexes target Spanish-language historical works. Externalize language packs (`es`, `en`, `fr`) into YAML profiles and optionally pair `es-MX` Hunspell stems.
- Cross-link inline body footnote numbers to `<aside epub:type="footnote">` IDs via `<a epub:type="noteref">`, and optionally preserve excluded alphabetical name-index pages in a dedicated two-column back-matter appendix.

### KI-10 — External Dependencies & Future Desktop Packaging
- `pdf2epub-local` ships as a Python wheel + sdist and expects user-installed Tesseract 5 (`spa`, `eng`, `osd`) and optional Java/EPUBCheck. Standalone portable Windows executables (PyInstaller/Nuitka) and an interactive GUI for reviewing cropped figures, TOC entries, and flagged problem regions before export remain planned milestones.

### KI-11 — Intermediate Cache Hygiene
- Final `report.json` files redact absolute local filesystem paths to basenames by default (`--keep-paths` opts out). Local intermediate files (`work/forensics.json`, `hybrid_cache.jsonl`) remain gitignored and should never be committed to public repositories.
