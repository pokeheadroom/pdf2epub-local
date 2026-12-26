# Known Issues, v2.12 Verification & Remaining Roadmap

## v2.11–v2.12 Release Summary & Side-by-Side Visual QA Audit

- **`v2.11` (`a68b466`, `125/125` tests) & `v2.12` (`129/129` tests) verified across the 12-document corpus (`12/12` W3C EPUBCheck `5.4.0` `PASS (0F/0E/0W)`, `0` errors / `0` `TypeError`s in `logs/pipeline_errors.jsonl`, 20 side-by-side PDFium + headless Chrome PNG inspections):**
  - **Pass 0 guardrails:** Static `inspect.signature` gate, zero silent `except Exception: pass` across production OCR/layout/pipeline/GUI paths, cross-platform (`/` & `\`) path redaction, and SHA-256 cache-key fingerprinting (`cache_schema_ver = "2.11.0"`).
  - **2-col justified born-digital journal (`15` pp.):** Zero orphan single-word prose paragraphs, exact left-to-right column reading order (`0.02 MB`, `0/0`, `audit OK`).
  - **Born-digital book with late-chapter drift (`212` pp.):** Deduplicated to a single `XII.` chapter (`16` chapters, `16/16` TOC, `0.23 MB`, `0/0`, `audit OK`).
  - **ClearScan English essay collection (`250` pp.):** Clean title `TROTSKY on Literature and Art` (no `_and`, no truncation), author `Leon Trotsky` (rejected OCR `!`), Part 1 prose flows uninterrupted with publisher note deferred to `fn-31-1` (`2.23 MB`, `0/0`, `audit OK`).
  - **Long born-digital book (`755` pp.):** Consensus `offset = -3` aligns `#pg_566` accurately and isolates split footnotes `fn-563-56` / `fn-563-57` (`1.73 MB`, `0/0`, `audit OK`).
  - **Long scanned English book (`993` pp., `ocr_mode="embedded"`):** Clean title split from `Leon Trotsky`, `offset = 39` preserved (`20/22` TOC), embedded-layer health check warned on `307` noisy pages, auto-escalating `39` via `GLM-OCR` + `11` via Sauvola while leaving `928` clean pages untouched (`8.60 MB`, `0/0`, `1` honestly flagged stutter page).
  - **Regression checks (`0/0` EPUBCheck across all 5):** `1,689`-page digital book (`0/0`, `audit OK`), MRC paperback scan (`29/32` TOC, half-title/imprint dropped from `ch_001`, publisher author junk cleared, `audit OK`), classic `482`-page scan (`7/7` TOC, `audit OK`), `748`-page chronicle (`190/190` TOC, `135` FN / `22` linked), and `246`-page hybrid photobook (`194` images, p. 47 Kodak caption moved to `<figcaption>`, `con-`+`tinuo` and `me-`+`canismos` joined, stray `"` cleared).
  - **Photographed image folder (`139` pp., `classic`):** Author `Rubén Rivera Álvarez` recovered, `62` footnotes, p. 24 bleed-through caught by sliding window & auto-escalated to `GLM-OCR` (`0.9766`), `1` remaining corrupt page (`pg_114`) honestly flagged (`0.10 MB`, `0/0`).
  - **Horizontal 2-page spread manual (`56` pp., `54×` `1224×792`):** Read L→R in `66s` (`1.27 MB`, `0/0`, `H u m an os` → `Humanos`).

### Remaining Minor Follow-Ups Observed in Visual QA
- **Horizontal 2-page spread folios & OCR-bridged TOCs:** Spreads advance printed folios at `2×` per PDF sheet (`printed ≈ 2 × pdf_page − C`), so a `slope = 1` offset drifts `#pg_N` anchors; TOC pages re-OCR'd across the center gutter bypass `is_horizontal_spread()`; poster-cover text clusters can mis-assign an institution line as author.
- **Metadata / OCR edge cases:** An Internet Archive scanner credit line on sparse cover p. 2 can slip into `authors`; rare misread footnote callout numerals (`63` → `6%`) stay inline; `text_audit` honestly flags isolated residual OCR noise (`ezln` `pg_114`, `stalin` `pg_868`, `mexico` `pg_82`/`236`, `historia` `original_index.xhtml`).

## v2.10 Release Summary & Visual QA Audit

- **`v2.10` verified (`112/112` unit tests + 11-document live & regression corpus, `11/11` W3C EPUBCheck `5.4.0` `PASS (0F/0E/0W)` + Chrome/PDFium side-by-side PNG inspection):**
  - **Journal article (`15` pp., born-digital 2-col):** `15/15` repeating header banners filtered, auto standalone-document mode skipped synthetic cover/title/synopsis/back-cover pages, exact largest-font title recovered, `N°` repeating masthead badge stripped (`0.02 MB`, `EPUBCheck 0/0`, `audit OK`).
  - **Born-digital book with missing front matter & offset drift (`212` pp.):** Discarded `.qxd` title and generic author junk, parsed both TOC pages (`16/16` linked in order `I.`–`XIII.`, `Glosario`, `Cronología`, `Índice onomástico`), `0.23 MB`, `0/0`, `audit OK`.
  - **ClearScan English essay collection (`250` pp.):** Detected `en` (`Contents` chrome, `author` inferred), expanded from `1` giant chapter → `11` chapters + `11` figures (`2.23 MB`, `0/0`, `audit OK`).
  - **Long born-digital book (`755` pp., `native_separated`):** Fixed `is_narrow_sidebar` `TypeError` crash + dotted-initial `"A A."` / name-index false positives; converted cleanly in hybrid mode (`218 MB` FXL fallback → **`1.72 MB`**, `145` chapters, `NAV-011` gone, `0/0`, `audit OK`).
  - **Long scanned English book with 927 scan-filename bookmarks (`993` pp., `ocr_mode="embedded"`):** Rejected bogus `_003..891` bookmarks (`455` fake chapters → **`24` real chapters**), `21/22` TOC links, `77/132` footnotes, `en` localized chrome (`8.60 MB`, `0/0`).
  - **Regression checks (`0/0` EPUBCheck across all 6):** Born-digital `1,689`-page book (`50.9s`, `1.86 MB`, `34` bookmarks, `audit OK`), MRC paperback scan (`140` pp., `15/15` TOC, `audit OK`), classic scanned books (`482` pp. `7/7` TOC `audit OK`; `748` pp. `189/189` TOC, `0` flagged body pages), hybrid photobook (`246` pp., `194` images, `p. 47` inset anchored), and `139`-page photographed image folder (`classic` pipeline check: `8` chapters, `5/5` TOC, `49` FN, `0.10 MB`, `0/0`).

### Cataloged Open Visual-QA Items (Follow-Up Roadmap)
- **Bleed-through smartphone photos under `classic` OCR:** Classic Tesseract still struggles with heavy reverse-side bleed-through on phone-captured pages even when structural `EPUBCheck` and `text_audit` pass; use the default local **`GLM-OCR-Q8_0`** VLM engine for photographed folders.
- **Per-column justified word-burst merging:** On 2-column born-digital PDFs where column 2 shares the same baseline row as a heavily stretched justified 1-column line, `group_words_into_lines()` can still split that single-column line into per-word fragments.
- **Hybrid caption masking on adjacent columns:** On dense illustrated pages, a figure caption beside a narrow column can occasionally merge onto the last word of an adjacent column line.
- **Hybrid footnote isolation & `#pg_N` offset refinement:** `convert_hybrid_illustrated_book()` does not yet render isolated bottom-of-page footnotes separately, and rare PDFs with unnumbered prelims can exhibit minor `#pg_N` anchor drift.
- **Single-chapter edge cases & source-layer noise:** Minor 1-page folio drift near late chapters can split a duplicate heading, titles on sparse cover pages can absorb an adjacent author line, and pre-existing Acrobat/ClearScan ligature drops (`ff`) or `"as as"`/`"o o"` artifacts persist when `ocr_mode="embedded"` trusts the source text layer.

## v2.1.1 Hotfix Summary

- **`v2.1.1` verified (`92/92` unit tests passing):** Fixes the `v2.1.0` `.part` extension validation bug on `.gguf`/`.jinja` downloads, expands verified official mirrors across every asset (4–5 mirrors for `GLM-OCR`, `PaddleOCR-VL`, `PP-DocLayoutV3`, `RapidOCR`, and `tessdata_fast`), and adds interactive **`Retry Mirrors`**, **`Import Local File`**, **`Skip This Tool`**, and **`Skip Remaining & Finish`** recovery inside the Setup Wizard (with native Windows file picker).

## v2.1.0 Release Summary

- **`v2.1.0` verified (`90/90` unit tests + live PowerShell in-place swap check):** Adds the branded standalone Windows Setup Wizard (`pdf2epub-local-Setup-v2.1.0-win-x64.exe`), hardware-matched tool presets (`studio-cuda`, `studio-vulkan`, `classic-light`, `custom`), safe `SHA256SUMS.txt`-verified in-place updater (`.bak` rollback), and persistent `install_state.json` / `state/queue_state.json` across restarts and upgrades.
- **Installer note:** Uses a lightweight self-contained `pywebview` Setup Wizard executable (per-user HKCU install, zero UAC, zero bundled `.onnx`/`.gguf` weights) rather than WiX/NSIS/Inno Setup `.msi` packages.

## v2.0.0 Release Summary

- **`v2.0.0` verified (`84/84` unit tests passing):** Promotes **`ggml-org/GLM-OCR-GGUF` (`Q8_0`, `1.37 GB`, MIT)** to the default local Vision-LLM engine for photographed book folders and low-readability scans, sharing the existing loopback `llama.cpp` server binary alongside optional `PaddleOCR-VL-1.6-GGUF` (`1.73 GB`, Apache-2.0).
  - **Full 139-photo benchmark (same input set):**
    - `GLM-OCR Q8_0` whole-page: **`382.4s` (`2.75s/p`)**, **`0 / 139` loops (`0` retries, `0` pages `> 6s`, `0` empty)**, `92.43%` body dictionary hit (`≥ 40w` pages), `37,719` non-loop 136p words (`-0.28%` vs Paddle `37,824`), **`8` chapters (`Bibliografía`)**, **`75` footnotes / `57` linked (`76.0%`, IDs `1–90`, `0` false positives)**, `0.30 MB` EPUB, `Text Audit 0/0`, **W3C EPUBCheck `5.4.0` `PASS (0F/0E/0W)`**.
    - Compared to raw `PaddleOCR-VL-1.6` whole-page (`383.3s`, `3/139` loops on `p. 2, 6, 139`, `38/35` FN) and Classic `v1.0.2` (`515.0s`, `48/4` FN, `0.40 MB`).
  - **12-hard-page benchmark (`PP-DocLayoutV3` 2-stage vs whole-page):**
    - `GLM-OCR` whole-page won on speed (`34.75s`, `2.90s/p`), `0/12` loops, zero boundary duplication/clipping, clean Spanish spelling (`ciudades`, `Gobernación`, `fierro viejo`), clean ASCII URLs, and complete footnotes (`21`, `22`, `35`).
    - Why `PP-DocLayoutV3` was kept as an optional filter/figure segmenter rather than a hard paragraph cropper for single-column photos: skewed/curved phone photos cause axis-aligned paragraph boxes to slice straight across boundary lines (causing duplicates with `pad=10` or clipped lines with midpoint slicing).
  - **Open edge cases / future roadmap (deferred intentionally):**
    - **Handwritten math-doodle pages:** Minor formula hiccups occur on end-of-book handwritten scratchwork posters, though surrounding prose stays coherent with zero runaway loops.
    - **Hybrid multi-model coherence arbitration:** Running both `GLM-OCR` and `PaddleOCR-VL-1.6` on flagged edge pages and picking the highest-coherence candidate (e.g., recovering a single omitted footnote like `p. 81` `[57]`) is deferred to a future release.
    - **Windows installer:** Ships as portable `.zip` with zero bundled `.onnx`/`.gguf` weights; `.msi`/NSIS installers are not built yet in this repository.

## v1.1.0 Release Summary

- **`v1.1.0` verified (`82/82` unit tests passing):** Integrates optional primary **`PaddleOCR-VL-1.6-GGUF`** (Apache-2.0) via loopback `llama-server` (`CUDA 12.4` / `Vulkan`) for photographed book pages alongside all classic photo/consensus/layout/GUI fixes:
  - Fixed VLM `\(^{35}\)` / `^{40}` LaTeX superscript leaks via `normalize_vlm_markup()` (10 affected pages in full-book testing converted straight into live bidirectional superscript links).
  - Fixed VLM bleed-through/doodle repetition loops (`p. 2`, `p. 6`, `p. 139` in the raw prototype) via `repeat_penalty`, 5-rule `detect_vlm_repetition_loop()`, gentle-flat retry, and non-autoregressive `RapidOCR`/Tesseract single-page fallback.
  - Fixed classic `RSC-005` duplicate footnote IDs (`fn-29-2`), `4.61 MB` false-plate bloat, stale `ocr_cache.jsonl` reuse, `pg_1`–`pg_5` skipped pages, Title-Case running header stripping, and GUI `Compare & Onion Skin` `*_scans.pdf` routing (`kept_pages` vs `source_pages`).
  - Why `IteraCompute/Unlimited-OCR-2-MXFP4` was skipped: English/Chinese-focused (no Spanish specialization) and requires Linux/WSL2 `vLLM`/`SGLang`, whereas `PaddleOCR-VL-1.6-GGUF` is multilingual (incl. Spanish), Apache-2.0, and runs natively on Windows.
- **Note on installers:** Windows builds ship as a portable `.zip` (zero bundled `.onnx`/`.gguf` weights) with multi-source Tab 3 / `fetch_deps.bat` fetching; `.msi`/setup installers are not built yet in this repo.

## v1.0.1 Release Summary

- **`v1.0.1` verified (`78/78` unit tests passing):** Completes the Desktop GUI wiring omitted from the initial `v1.0.0` patch (`+ Add Image Folder`, smart image-only `add_folder()` fallback, `POST /api/queue/add-image-folder`, `GET /api/presets`, `Preset` dropdown, `No Covers` checkbox, `image_folder` queue dispatch, and `input_kind` exposure/guards) while fixing preset/kwarg field alignment (`bleed_strength`, `do_dewarp`, `preprocess_photos`, `skip_blank_pages`) and preserving all `v0.6.1`/`v1.0.0` branding, `fetch_deps.bat`, `--setup-download-all`, `--version`, and HTTPS guards. Issued as a forward patch tag `v1.0.1` rather than rewriting published `v1.0.0`.

## v1.0.0 Release Summary

- **`v1.0.0` verified (`77/77` unit tests passing):** Adds photographed/scanned image-folder pipeline (`convert <dir>`), named presets (`auto`, `scanned-no-ocr`, `photographed-pages`, `born-digital`), coherence review export (`--sensitivity balanced|strict|relaxed`), entity registry + alias normalization, opt-in Wikidata CC0 entity verification (`--verify-entities`), opt-in Open Library / Google Books enrichment (`enrich`, with `https://` scheme guard), `--no-covers`, un-OCR'd image-only scan forensics fix, and CLI `--version`, while preserving `v0.6.1` `fetch_deps.bat`, `--setup-download-all`, and the monochromatic eye-on-page `.ico`/`.svg` branding.
- **Note on CLI naming:** Directory conversion is unified directly under `pdf2epub-local convert <folder> -o book.epub --preset photographed-pages` (no separate `convert-images` subcommand).

## v0.6.1 Verified Polish & Post-Handoff Features

- **`v0.6.1` polish patch verified (`66/66` unit tests + `7/7` `verify_v060_polish.py`):**
  - *La CIA y la guerra fría cultural* (1,689 pp., fresh `mode="auto"`): `text_reflowable_1col`, **`50.8s`**, **`34` bookmark chapters**, **`2,623` bidirectional `[N]`/`[*]`/`[**]` ↔ `«` links** (`+51` vs `v0.6.0`), **`17` exact-`y` native figures**, refined `sumario.xhtml` page numbers (`Agradecimientos` → `6`), `p. 190` `zaristas-estalinistas` preserved, `p. 326` clean guillemet/bracket/italic spacing (`<em>Ramparts</em>[*]`, `caso[3]»`), `p. 372` portrait at top + `Royal Historical Society's` + 3 clean bio paragraphs, `p. 1689` `[42]` endnote preserved & backlinked, **`audit` = `0/0`**, W3C EPUBCheck `5.4.0` **`F=0, E=0, W=0`**.
  - Archival regression checks (cached OCR/layout): *Historia verdadera* (`436,610` w, `190/201` TOC links, `57/57` footnotes, `13/57` `noteref`, `E=0, W=0`), *Crónica del poder* (`249,268` w, `7/7` TOC links, `2/2` `noteref`, `audit` `0/0`, `E=0, W=0`), *México: fotografía y revolución* (`50,437` w, `193` figures, `7` panoramas, `E=0, W=0`).
- **Minor scanned-corpus `audit` observations (non-regressing):** On the two scanned archival books, the new spacing-anomaly auditor flags minor pre-existing OCR noise: *Historia verdadera* `pg_7` (`"a a"`) & `original_index.xhtml` (`"A O A E"`), and *México* `pg_82` (`"o o"`, sparse 30-token photo-plate text).
- **One-click `fetch_deps.bat` + `--setup-download-all` + monochrome eye-on-page `.ico`/`.svg` icon:** Integrated into the GUI, `/favicon.svg`, PyInstaller spec, and portable Windows release zip (zero bundled ONNX weights).

---

## v0.6.0 Verified Improvements (Digital PDF Fidelity, GUI, Bootstrapper & Audit Tools)

1. **Spaced-letter & duplicate-bigram corruption on `native_separated` pages:** Fixed at the root in `pdf_backend.py` by replacing `tp.get_rect()` + `tp.get_text_bounded()` with PDFium `get_charbox()` whole-word assembly plus overlap-union dedup and gap-aware joining in `group_words_into_lines()`. Added `detect_letter_spacing_anomaly()` and `audit_epub_text_quality()` (CLI `audit`, GUI pills, `report.json` `text_audit`), `-0.65` OCR score penalty, and `pdfminer.six` → 240-DPI OCR fallback. On *La CIA y la guerra fría cultural* (1,689 pp.), flagged items dropped from **`17` pages (`p. 4`, `pp. 190–204`, `p. 372`) + `2` files + OPF `dc:description` → `0` (`ok: true`)** with `0` false positives on `(N. del T.)` citations.
2. **Born-digital archetype misclassification & unnecessary OCR:** Guarded `forensics.py` against sparse digital endnotes triggering `visual_photo_book` (`99.9%` born-digital, `photo_fraction = 0.004`), fast-pathed `native_text_only` pages in hybrid mode, and switched `ocr_key_pages` to `mode="auto"` on digital books — cutting full conversion from **`2,659.2s` (44.3 min) → `31.9s` (83× faster)** and eliminating OCR errors on `p. 326` (`Rampartsl*!` → `<em>Ramparts </em>[*]`, `FBI,` → `FBI [2]`, `caso!?l».` → `caso [3]»`).
3. **Digital bookmarks, bold headings, inline italics & bidirectional PDF links:** Extracted `34` PDF bookmarks (`ch_001.xhtml`–`ch_034.xhtml`), bold heading detection (`h2`/`h3` + bold `h2` CSS), inline `<em>`/`<strong>` style runs, and **`2,572` bidirectional `[N]` ↔ `«` links** (EPUBCheck `5.4.0`: `F=0, E=0, W=0`).
4. **Pre-flight estimator & live visual cross-reference overlay:** Added `pdf2epub-local preflight` and GUI `Pre-flight` + `Overlay` (color-coded text/heading/italic/link/figure/anomaly boxes usable before conversion).
5. **Desktop GUI & multi-source toolset fetcher:** Loopback token-authenticated `pywebview` GUI (Onion Skin / Split Curtain / Side-by-Side), `_PDFIUM_LOCK` + RGB LRU cache, dot-boundary CDN allowlist across ModelScope/HF/GitHub/jsDelivr, local import validation, `toolset_debug.jsonl`, and standalone portable Windows `.zip` build.

## Minor Open Items (Handed Off for v0.6.x Polish)

1. **Curly apostrophe split & line-wrap compound hyphen (digital text):** On `p. 372`, `"Royal Historical Society’s"` splits across paragraphs as `"Royal Historical Society s"` / `"’ Otros"`; on `p. 190`, generated line-break hyphen `\ufffe` in `"zaristas\ufffeestalinistas"` is stripped by `can_dehyphenate()` into `"zaristasestalinistas"`.
2. **`sumario.xhtml` initial `offset` display:** When a digital book uses PDF bookmarks and no printed `Sumario`, `sumario.xhtml` prints the preliminary `offset = 2` page labels (e.g., `4` instead of `6`) before `clean_pages_and_infer_offset()` refines `offset = 0` (`<a href>` targets are exact).
3. **Final endnote page skipped as `back_cover`:** In PDFs lacking a separate back-cover leaf, the last page (e.g., `p. 1689` carrying endnote `[42]`) inherits `role="back_cover"` and is skipped by `skip_roles`.
4. **GUI `diff-summary` live link count:** `get_page_diff_summary()` only calls `extract_page_links()` when `not lines or job.preflight`, reporting `pdf_links: 0` before `Pre-flight` is run even though the `Overlay` image renders all link boxes.
5. **Packaging & non-Spanish profiles:** Externalize language/publisher YAML profiles and evaluate Linux/macOS binary builds.

---

## v0.5.0 Resolved Items (Verified on Reference Corpus & Live OCR)

1. **Cross-engine token-level consensus + ORT thread cap (`p. 6` & `p. 9`):** Fixed via `fuse_cross_engine_lines()` with same-baseline fragment merging, stray isolated-consonant penalty, column-aware `after_sample`, tightened Stage-2 trigger (`64/214` cache / `87/237` live hybrid vs `166/214` draft), and `PDF2EPUB_ORT_THREADS=1` inside parallel worker pools. Fresh full-corpus *México* hybrid run finished in **`537.4s`** (`Stage-2 ~194s`, down from `~681s` draft / `1,061.0s` total) with **`50,429` selectable words** (`+250` over `v0.4.0`), `p. 6` (`Francisco I. Madero`, `magueyes`, `retórica`) and `p. 9` (`fotografía y revolución`, stray `r` removed) both repaired, and `1` remaining running footer leak (`72 México: fotografía y revolución P.`).
2. **Printed-page proximity + monotonic chapter linking:** *Historia verdadera* now links **190/201 fresh** (**196/209** on the cached `v0.4` TOC snapshot) with **0 local-median outliers** (no `CAPÍTULO III -> ch_001` misfire); *Crónica del poder* links **7/7** without truncating 120-page chapters.
3. **Superscript-aware footnote callout detection:** Deskews `gray_fn` to OCR line coordinates, clusters multi-digit upper-zone CCs strictly above baseline ink, gates with `image_to_data` confidence (`>= 65`), and extends `_link_inline_footnotes()` lookbehind to `*`, `?`, `!` and 1–3 digits. Verified live on the full corpus: *Historia verdadera* recovered `16` superscripts across `13` pages and linked **`13/57` footnotes** (with `p. 12`/`p. 50` FPs eliminated; spot-checked matches on `p. 16`, `p. 17`, `p. 67`, `p. 81`, `p. 85`, `p. 92`, `p. 123`, `p. 159`, `p. 211`, `p. 288` all genuine); *Crónica del poder* linked **`2/2`**.
4. **Edge-preserving panoramic seam equalization:** Strictly-brightening curved spine-shadow lift with bilateral vertical smoothing reduces seam jumps across all 8 real panoramic spreads while keeping bright-sky brightness drop `<= 14.3` gray levels vs raw halves (verified visually on `pano_004_005`, `pano_006_007`, `pano_024_025`, and `pano_082_083` — zero dark-sky halos).
5. **Exact `y`-coordinate inset anchoring:** Verified on real `p. 47` (`pg_45`), placing `[Figura 24 · p. 45]` directly after *"...anuncio publicitario de Kodak"*; total inline insets increased **`20 → 49`**.
6. **ONNX GPU provider wiring (`RapidLayoutInput`):** Passes `engine_cfg={"use_cuda": True}` / `{"use_dml": True}` instead of invalid top-level kwargs and emits a `RuntimeWarning` on CPU fallback.
7. **Lossless `native_separated` XObjects + cross-platform path redaction:** Added `FlateDecode`/`DeviceCMYK`/`/SMask` alpha compositing and Windows/POSIX path redaction in `report.json`.

## Remaining Open Items (v0.6+)

- **Real born-digital `native_separated` corpus test & packaging:** Validate `extract_native_page_images()` against real multi-column born-digital PDFs, externalize language/publisher YAML profiles, and evaluate standalone packaging / review UI.
- **Physical scan anomalies (cannot be solved by OCR alone):** Missing leaves, publisher-printed ISBN checksum typos (flagged in provenance), dual printing ISBNs, and severe 3D paperback spine warps/cover stickers.

---


## Historical Archive: v0.4.0 Implementation Scorecard (Baseline Prior to v0.5.0)

Candid evaluation of every feature attempted in `v0.4.0` across all three real-world archival reference books (public bibliographic titles and short illustrative OCR snippets only — zero copyrighted book dumps or local paths).

---

## v0.4.0 Implementation Scorecard (Successes vs Partial / Failures)

| Feature | Result | Quantitative Proof | Honest Catch / Root Cause |
|---|---|---|---|
| **2-stage `dotted_leader_mask` + `RapidOCR` Latin `PP-OCRv5` on multi-page TOCs (`KI-03`)** | **MAJOR SUCCESS** | *Historia verdadera*: **14/16 TOC pages** upgraded (p. 727 `0.4698 → 0.9489`, p. 728 `0.0739 → 0.9362`, p. 729 `0.5416 → 0.9135`), **`177 → 209`** parsed entries (**+32 chapters!**) | Front-matter Roman `VII` misread as Arabic `7` collided with body p. 7 until guarded; minor mixed-case `INtRODUCCIÓn` / `relacion` still appears in archival TOC text. |
| **Stage-2 `RapidOCR` Latin `PP-OCRv5` escalation on hybrid photobook (`KI-04`)** | **MAJOR SUCCESS** | *México: fotografía y revolución*: **41 pages** upgraded, words jumped **`48,796 → 50,179` (+1,383 words)** — e.g., p. 4 `0.7654 (47.9) → 0.9652 (99.3)`, p. 18 `0.2259 (30.3) → 0.9567 (99.1)`, p. 36 `0.4045 (28.8) → 0.9538 (99.0)` | **Uncalibrated confidence trap:** Raw `RapidOCR` scores (`98–100%`) beat cleaner Tesseract text on tiny typos (`"fotografía y r revolución"` on p. 9) before lowering `conf` weight (`0.45 → 0.27`). Conversely, Tesseract gave `92–96%` confidence on light-gray `p. 6` (`"Francisco |. Madero"`, `"retónca"`, `"maguey"`), and `sc_r - sc_t < +0.02` prevented escalation even though standalone `RapidOCR` read `p. 6` cleanly! |
| **Spine chapter cross-links in `original_index.xhtml` (`KI-03`)** | **PARTIAL SUCCESS** | *Historia verdadera*: **149/209** entries linked; *Crónica del poder*: **5/7** linked (all numbered chapters `I.`–`V.`). EPUBCheck `F=0, E=0, W=0`. | Earlier OCR heading mismatches in body (`ch_003` read as `CAPÍTULO XXXIV` instead of `II`) caused fuzzy fallback to point `CAPÍTULO II` and `III` to `ch_005.xhtml` (after fixing the `ch_051` collision). Needs chapter-number interpolation + printed-page proximity matching (`abs(ch_pg - toc_pg) <= 3`)! |
| **Inline footnote `<a epub:type="noteref">` linking (`KI-09`)** | **PARTIAL / 0 LIVE HITS** | Unit test passes; *Historia verdadera* footnotes restored **`28 → 57`** after fixing footer regex regression. **0/57** linked automatically on live corpus. | In dense 2-col 16th-century scans, Tesseract 5 drops tiny superscript digits (`palabra¹`) inside body text or turns them into `’`/`*`/spaces, leaving no adjacent digit token for regex matching. |
| **Mid-column inset figure placement (`KI-05`)** | **SUCCESS** | *México: fotografía y revolución*: **20** narrow inset figures (width `< 62%` of page) placed mid-page between prose paragraphs with `[Figura N · p. P]` marker. | Split point currently uses `len(paras) // 2` rather than mapping the exact vertical `y`-coordinate of the figure bbox onto `LineBox` paragraph slots (e.g., `p. 47` Kodak ad wraps slightly differently from the original right column). |
| **Feathered panorama seam equalization (`KI-05`)** | **WEAK / SUBTLE** | All 7 panoramas stitched seamlessly geometrically (`pano_006_007`, `pano_024_025`, `pano_034_035`, `pano_080_081`, etc.); unit test cuts synthetic seam delta `> 50%`. | On real facing scans (`pano_006_007`, `pano_024_025`), visual inspection showed only subtle change because the inner fold carries a **non-uniform curved gutter-shadow gradient**, not just a flat mean-brightness step across `[0.85, 1.18]`. |
| **Parallel Phase-B 240-DPI masked OCR (`KI-08`)** | **SUCCESS** | Phase A (ONNX layout) + Phase B (parallel 240-DPI Tesseract) dropped from `398.6s` (v0.3, 150 DPI) to **`344s` (v0.4, 240 DPI)**! Cached rebuild: **`12.9s`**. | Adding sequential CPU `RapidOCR` Stage-2 escalation across flagged pages added **`+169s`** (`514.5s` total fresh runtime). |
| **Lossless `native_separated` XObject extractor (`KI-06`)** | **VERIFIED SYNTHETICALLY** | Passes unit test extracting embedded `100×100` RGB XObject losslessly from a minimal born-digital PDF without invoking `PP_DOC_LAYOUTV3`. | All 3 real test PDFs are `100%` flattened MRC scans (`native_separated_pages = 0`). Still needs testing against a real-world born-digital magazine/textbook PDF with JPEG/CMYK/SMask XObjects. |

---

## Resolved Prior Bugs & Regression Caught During v0.4.0

- **Fixed `footnotes_isolated` regression (`57 → 28 → 57`):** Tightening the bottom-margin running-footer heuristic to `len <= 48` without internal `,;` stopped numbered bottom-of-column footnotes (e.g., `"1 D. Cecilio A. Robelo, en su..."`) from being mistaken for running footers. **Tradeoff:** non-repeating leading-digit footers rose from `1 → 2` occurrences on *México: fotografía y revolución*.
- **Fixed `RapidOCR` default-model trap:** Calling `RapidOCR()` without params defaults to Chinese/English `PP-OCRv4`, which strips Spanish accents. Explicitly selecting `LangRec.LATIN` + `OCRVersion.PPOCRV5` + `ModelType.MOBILE` (`7.54 MB` Apache-2.0 ONNX) restored full Spanish diacritics.
- **Fixed `RapidOCR` detector-order log display:** `clean_pages_and_infer_offset()` correctly re-sorted `p. 064` (`pg_62`) columns by gutter inside the EPUB, even though raw `after_sample` initially looked interleaved because `RapidOCR` emits boxes in detector order. `after_sample` now sorts into reading order.
- **Resolved `KI-01` & `KI-02` (carried forward from v0.3.0):** *Historia verdadera* p. 41 upright `90° CW` map caption recovered (p. 40 clutter rejected); *Crónica del poder* p. 479 **7/7** TOC entries recovered (`Prólogo 7`, `Las maniobras 7`, `I.`–`V.`).

---

## Specific Improvements Recommended for v0.5 (For Review)

1. **Cross-engine token-level consensus (fixes `p. 6` & `p. 9` without confidence traps):**
   Instead of picking whole-page `RapidOCR` vs whole-page `Tesseract` via raw confidence scores, align matching lines between the two engines (using `rapidfuzz`) and pick **per word / per line** preferring valid Spanish dictionary + accent forms — breaking both Tesseract's faint-gray errors (`retónca`, `maguey`, `Francisco |.`) and RapidOCR's occasional stray-letter artifacts (`"y r revolución"`).
2. **Printed-page proximity + monotonic chapter linking for `original_index.xhtml`:**
   Resolve `CAPÍTULO N` links by matching `abs(ch_printed_page - toc_printed_page) <= 3` *first* (falling back to Roman number / fuzzy match only when pages agree), fixing the `ch_003` (`CAPÍTULO XXXIV` OCR typo) → `ch_005` misfire completely.
3. **Superscript-aware footnote callout detection:**
   When Tesseract drops tiny superscript digits (`palabra¹`), inspect **connected components strictly above the baseline** (upper 45% of line box height, tiny area) or run a cropped 3×-upscaled `RapidOCR` / digit-whitelist pass on candidate lines whenever a page has isolated footnotes lacking body `noteref` matches.
4. **Row-wise vertical low-pass gutter equalization for panoramas:**
   Replace the scalar mean gain clamp (`[0.85, 1.18]`) in `equalize_panorama_seam()` with a **smooth vertical-band polynomial/Gaussian illumination model** across a wider inner-fold strip (`~120 px`) so curved scanner shadows blend invisibly without shifting sky/foreground contrast.
5. **Exact `y`-coordinate inset anchoring:**
   Use `PP_DOC_LAYOUTV3` bounding-box `y0/y1` vs `LineBox` column assignment (instead of `len(paras) // 2`) so inset figures like the `p. 47` Kodak ad land at the exact prose boundary.
6. **Parallelize or GPU-accelerate Stage-2 `RapidOCR` & ONNX layout:**
   Running `RapidOCR` sequentially on CPU added `+169s`; running a batched worker pool or optional DirectML/CUDA ONNX provider will bring fresh 250-page hybrid conversions under ~90s.
7. **Real born-digital `native_separated` corpus test + optional GUI / standalone packaging:**
   Validate `extract_native_page_images()` against real multi-column born-digital PDFs (with Flate/DCT/JPX/CMYK/transparency masks), externalize Spanish language/publisher YAML profiles, and plan PyInstaller/Nuitka standalone Windows builds + interactive figure/TOC review UI.
8. **Physical scan anomalies (cannot be solved by OCR alone):**
   Missing leaves (*Crónica del poder* copyright + *Prólogo* p. 7), publisher-printed ISBN checksum typos (*Historia verdadera* `978-970-07-7331-0`, flagged in provenance), dual printing ISBNs (`9789700774763` vs `9789700760810`), and severe 3D paperback spine warps/cover stickers.
