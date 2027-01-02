# Changelog

## 3.1.3 — Bordered Table Extraction, Leaderless TOC & Margin-Hint Recovery, Small-Caps/Spaced-Letter OCR Normalization & Scanned Headings

### Added
- **Bordered table detection & hybrid extraction (`layout_onnx.py`, `pipeline.py`, `design_style.py`):**
  - Added OpenCV morphological horizontal/vertical grid detector (`detect_bordered_tables`) merged with `PP-DocLayoutV3` `table` boxes in hybrid Phase A, masking table regions out of both Phase B Tesseract and Stage-2 RapidOCR.
  - Added `extract_scanned_table_item()`: reconstructs clean 2–4 column grids as semantic HTML `<table>` (`2×` cubic cell upscaling, border-pipe stripping, small-caps cleanup, strict outer-border completeness + zero-skipped-row guards, and unbalanced quote/colon/junk bullet-corruption guards), falling back cleanly to border-snapped 220-DPI JPEG crops (`table_PPP_I.jpg`) with accessible `alt` text when cells are dense or noisy.
  - Styled `.table-wrap` and `table.extracted-table` in `design_style.py` matching `table.data-table` (borders, navy header, padding, zebra striping, horizontal scroll wrapper).
- **Spaced-letter & small-caps OCR normalization (`normalize.py`, `recovery.py`):**
  - Added `collapse_spaced_letters`, `is_mixed_case_ocr_token`, `repair_smallcaps_mixed_case`, standalone Spanish conjunction `0 → o` repair, stray unmatched `]` cleanup, `Cua[bp]ro → Cuadro` case-preserving caption normalization, and dictionary-verified Spanish glyph swaps (`-cién → -ción`, `nb → mb`, `fas → ías`, etc.).
  - Added a mixed-case alternation penalty in `score_text_candidate()` so Stage-2 OCR prefers clean text over small-caps gibberish.
- **Regression tests (`tests/test_v313_tables_toc_smallcaps.py`) and API signature guardrails (`tests/test_pass0_guardrails.py`):**
  - Covers small-caps/spaced-letter normalization, glyph rules (incl. `Cuapro → Cuadro`), mixed-case scoring, bordered table detection/outer-border/bullet fallbacks, leaderless TOC & `row_idx == 0` chapter protection, monotonic `right_hints` page-number repair, `CUADRO N` & section-heading guards, and general IA digitization-year override.
  - Added `detect_bordered_tables`, `extract_scanned_table_item`, `recover_toc_page_lines`, and `ocr_toc_margin_hints` to `tests/test_pass0_guardrails.py`.

### Fixed
- **Leaderless TOC parsing, margin-hint recovery & EPUBCheck-clean `nav.xhtml` (`structure.py`, `pipeline.py`):**
  - Fixed `recover_toc_page_lines()` call sites in both `convert_visual_photo_book` and `convert_hybrid_illustrated_book` to match the real signature alongside `ocr_toc_margin_hints()` (previously silently swallowed by `except Exception:`).
  - Extended `_is_toc_continuation_text()` and `parse_printed_toc()` for leaderless right-aligned TOCs (`0.56`/`0.60` thresholds with 4-digit year exclusion `1800–2099`), added Roman numeral OCR prefix repairs (`I1.`/`TL.` → `II.`, `IIl.` → `III.`, etc.), protected `row_idx == 0` uppercase chapter/page-numbered rows from `m_hdr_run` (including fixing the regex `\.\b` lookahead so dotted Roman numerals without inline page numbers match `is_chap_prefix`), added `AGRADECIMIENTOS`/`CONCLUSIÓN`/`EPÍLOGO` to `_lvl1_re`, selected the closest `right_hints`/`left_hints` match, and cross-checked non-monotonic parsed page numbers against 300-DPI right-margin hints.
  - Deduplicated `Sumario` and reading-order-sorted unique level-2 `nav.xhtml` children (resolving EPUBCheck `5.4.0` `RSC-005` and `NAV-011` → `0F / 0E / 0W`).
- **Scanned-book heading promotion & caption preservation (`layout.py`):**
  - Guarded `_CAPTION_LINE_RE` (`cua[dbp]ro`, `cuapro`, `tabla`, `foto`, `mapa`, `ilustración`, `figura`, etc.) before `_extract_folio_from_line()`, in Pass-0b `repeated_headers` matching, and in `_split_column_footnotes()` so `CUADRO N` labels and titles are never dropped as folios, repeating headers, or unnumbered footnotes.
  - Guarded `_MAJOR_CHAPTER_HEAD_RE` chapter openers from running-header stripping, narrowed the heuristic non-folio ALL-CAPS rule to the top margin strip (`yc < 0.068 * ph`) so unique section headings survive, and triggered scanned-book `h2`/`h3` promotion whenever `is_bold` font metadata is absent.
- **Metadata & boilerplate hygiene (`pipeline.py`, `structure.py`):**
  - Excluded Internet Archive boilerplate pages from front-matter extraction, generalized colophon publication-year precedence over any IA digitization year (no hardcoded year), restricted institutional publisher regexes to `[ \t]+` (preventing cross-newline capture from dedication pages) while trimming trailing street addresses, stripped generic library stamps/URLs from descriptions, and removed raw `archive.org` URLs from back-matter notes.

## 3.1.2 — Linked TOC Anchors, Heading Integrity, Running Headers, Chronology Dates & `fxl` Fix

### Fixed
- **Printed TOC detection & exact anchor linking (`pipeline.py`, `structure.py`):**
  - Detected mixed opener pages where `Índice` / `TOC` sits below colophon text (not just in `txt[:300]`) and discarded pre-`Índice` editorial rows during `parse_printed_toc()`.
  - Pre-detected and stripped repeating mixed-case and small-font top-band running headers on TOC continuation pages so they no longer leak into `sumario.xhtml` or chapter titles.
  - Fixed trailing dot-leader regex (`m_tail`) so trailing `o`/`0`/`c` characters before leaders are never swallowed (e.g., `trabajo`, `crediticio`, `1930`).
  - Built `sumario.xhtml` after chapter rendering so `sumario.xhtml` and `nav.xhtml` link directly to exact `id="toc-NNN"` heading anchors (falling back to `#pg_N`).
- **PDF link annotation rendering & footnote scoping (`pipeline.py`):**
  - Extended `_render_text_with_pdf_links()` to emit `<a href>` for external `/URI` (`http://`, `https://`, `mailto:`) and non-bracketed internal `/Dest` annotations without nested `<a>` tags.
  - Scoped link matching to the vertical line band (`y_range`, `±10 pt` against `rect_tl`) across body paragraphs, quotes, and footnotes so footnote `/URI` links never bleed onto body headings.
  - Wired `_link_inline_footnotes()` and `fn-back` (`↩`) bidirectional backlinks into hybrid mode.
- **Eaten, duplicated & mis-styled headings (`pipeline.py`, `layout.py`, `design_style.py`):**
  - Preserved the first TOC entry title when multiple entries share the same PDF page and guarded mid-page heading suppression behind `emitted_sec_heading` so real mid-page `<h2>`/`<h3>` titles are never dropped unless a matching top `<h1>` was emitted.
  - Recognized bold `<p>` headings in `first_pg_has_matching_h` / `_claim_toc_anchors()`, stripped inline/trailing glued footnote digits in `_norm_toc_key()` while keeping standalone years (`1930`–`1938`), and suppressed redundant duplicate year opener lines beneath `<h1 id="toc-...">1930</h1>`–`1938`.
  - Kept multi-line large display titles together (`same_large_heading`) and promoted large bold headings (`>= 1.20 * med_body_fs`) up to `28` words / `200` chars to `<h2>`.
  - Tagged opening italic quotes immediately before `<h2>`/`<h3>` headings as `<p class="epigraph">` with distinct spacing/sizing in `design_style.py` and styled `h2` explicitly.
- **Chronology dates & long running headers (`layout.py`, `vlm_ocr.py`):**
  - Added `_DATE_ONLY_HEAD_RE` (es/en/fr/pt + `fines|mediados|principios|finales|comienzos de`) guarding header/folio stripping, Pass-0 `repeated_headers` matching, paragraph breaks around bold dates, and heading promotion.
  - Raised running-header detection caps from `75`/`45` → `180` chars (`layout.py`, `vlm_ocr.py`), matched split top-band header substrings (`y < 0.065 * height`), and collapsed raw `(?:\.\s*){4,}` dot-leader runs in `vlm_ocr.py`.
- **Word spacing, glyphs, callouts, pull-quotes & metadata (`pdf_backend.py`, `normalize.py`, `design_style.py`, `structure.py`):**
  - Prevented `_join_segment_boxes()` from gluing standalone 1-letter Romance words (`y`, `e`, `o`, `u`, `a`) onto neighboring words on normal rows.
  - Mapped Word legacy `\u201e`/`\u201f` → `\u2018`/`\u2019` and Wingdings PUA bullets (`\uf0b7`, `\uf0a7`, `\uf0d8`, `\uf0fc`) before `ftfy.fix_text()`, and preserved balanced closing single quotes against `curly_apostrophe_noise`.
  - Tightened `_CALLOUT_LABEL_RE` (`ejemplo`/`example`) so prose like `"ejemplo, ..."` does not trigger false callout boxes, and ignored classic hyperlink blues in `assemble_pullquote_blocks()`.
  - Added OEM/series junk terms (`toshiba`, `acer`, `asus`, `compaq`, `hewlett-packard`, `packard bell`, `vaio`, `thinkpad`, `obras escogidas`, `obras completas`, `selected works`, `collected works`, `oeuvres choisies`, `obras reunidas`) to `_JUNK_AUTHORS`, rejected bulleted back-catalog blurbs in `extract_back_cover_blurb()`, and excluded dot-leader/TOC pages from fallback TextRank `dc:description`.
- **Fixed-layout `no_covers` `NameError` (`pipeline.py`):** Added the missing `no_covers: bool = False` parameter to `convert_visual_photo_book()` and forwarded `no_covers=no_covers` at both call sites.

### Added
- **Regression tests (`tests/test_v312_toc_links_and_headings.py`):** Covers `no_covers` signature, TOC parsing/header stripping/trailing-char preservation, junk authors & back-catalog rejection, TextRank TOC exclusion, chronology date guards, long/split running headers, multi-line display `h2` promotion, standalone Romance 1-letter word spacing, callout/hyperlink-blue guards, `„`/`‟` + PUA + balanced single-quote normalization, and `vlm_ocr` dot-leader collapsing.

## 3.1.1 — Windows WebView2 / `pythonnet` Startup Hardening & Post-Update Cleanup

### Fixed
- **Pinned `pythonnet` on Windows (`pyproject.toml`):** Constrained the `gui` extra to `pythonnet>=3.0.5,<3.1; sys_platform == "win32"` (supports Python 3.12 and 3.13) to avoid unpinned `3.2.1` initialization regressions in frozen Windows builds.
- **Explicit frozen `pythonnet` runtime configuration (`gui_app.py`, `gui_entry.py`, `setup_wizard_entry.py`, `packaging/pdf2epub_local.spec`, `packaging/setup_wizard.spec`):** Added `PYTHONNET_PYDLL` (pointing to the bundled `python3*.dll`) and `PYTHONNET_RUNTIME=netfx` pinning before importing `webview`, and added `"clr"` explicitly to both PyInstaller specs' `hiddenimports`.
- **Diagnostic logging & browser fallback on WebView2 failure (`gui_app.py`, `gui_entry.py`, `setup_wizard_entry.py`):** Caught `RuntimeError`, `ImportError`, `OSError`, and `WebViewException` during `webview` initialization/start (preventing unhandled PyInstaller crash dialogs and secondary `.NET` `0xe0434352` teardown errors), logged path-redacted environment details and traceback to `<data_root>/logs/pipeline_errors.jsonl` in the main app/in-app wizard, and fell back to opening the local UI in the default browser (opt-out via `PDF2EPUB_NO_BROWSER_FALLBACK=1`).

### Added
- **Automatic old-update cleanup (`updater.py`, `gui_entry.py`):** Added `cleanup_old_updates(keep_latest_zips=1)` called on `--post-update` relaunch to remove extracted `updates/staging/` directories and superseded portable release zips while preserving the newest zip and update logs.
- **Regression tests (`tests/test_gui_startup_and_cleanup.py`, `151/151` passing).**

## 3.1 — Real Responsive Editorial Cards, Semantic Lists, Descender-Safe Word Order & Glued Footnotes

Pure adaptable, reflowable HTML/CSS upgrade inside EPUB3 — zero page snapshots, zero hidden overlays — verified on both desktop/Thorium and mobile screens with clean rich-text copy/paste (`<strong>`, `<em>`, `<ul>`/`<li>`, `<ol>`/`<li>`, `<blockquote>`/`<cite>`, `<aside class="editorial-card">`, `<aside class="summary-card">`).

### Added
- **Responsive Flexbox editorial cards (`design_style.py`, `pipeline.py`):** Merges adjacent ALL-CAPS badge fragments (`CONSEJO` + `DE ORO`) and pairs small inset icons/badges with pull-quotes + `<cite>` or short feature blurbs (`CINE RECOMENDACIÓN`) inside `<aside class="editorial-card">` (`flex-wrap: wrap`, `box-sizing: border-box`, stacks cleanly at `<= 520px`, zero clipping/overflow on mobile).
- **Rerun button for completed queue items (`gui_server.py`, `gui_static/app.js`):** Successful (`done`) jobs now display a **`Rerun…`** button reusing the per-job config modal (labeled `"Rerun Document with Custom Config"` / `"Queue Rerun"` / `"Rerun Now"`, defaulting *Use Cache* off so updated conversions run fresh, setting status to `"Queued (Rerun)"`).
- **Real semantic `<ul>` / `<ol>` lists & summary cards (`design_style.py`, `pipeline.py`):** Converts `EN RESUMEN:` / `SUMMARY:` / `KEY TAKEAWAYS:` blocks into `<aside class="callout summary-card">` with native `<ul><li>`, and wraps explicit bullet (`•`/`-`/`*`) and sequential numbered (`1.`/`2.`) sequences into `<ul class="bullet-list">` / `<ol class="num-list">` while preserving inline `<strong>`/`<em>` formatting for clean copy/paste into Word, Docs, or Notion.
- **Regression tests (`tests/test_v214_design_style.py`, `146/146` passing):** Covers descender word ordering, glued `4Cfr.`/`5Cfr.` footnote splitting, titled-mention pull-quote guard, `summary_card`, and `ol_list`. Verified zero false positives on archival photography book (`193` plates, `7` panoramas, `47` inset figures, `0` misclassified cards/lists, `EPUBCheck 5.4.0` `0F/0E/0W`).

### Fixed
- **Descender-center baseline sorting (`pdf_backend.py`):** Added local line-height and vertical-overlap clustering (`descender_band` when X does not collide) so descender words on large display/quote lines (`libres que a los partidos opositores`) never drop behind neighboring words.
- **Glued footnotes without period/space (`layout.py`):** Extended `_split_column_footnotes()` and `_explode_numbered_footnotes()` to split concatenated notes like `4Cfr. ... 5Cfr. ...` into separate semantic `<aside epub:type="footnote">` blocks with backlinks.
- **Mid-sentence bold-to-mixed line break (`layout.py`):** Suppressed `style_break` splits when the following line begins lowercase without sentence termination (`2. Presentación... que se va a tratar: es deseable...` stays a single `<li>`).
- **Titled-mention pull-quote guard (`design_style.py`):** Prevents opening blurbs that quote a short book/movie title (`“La chica del dragón tatuado” (2011) ...`) from being misclassified as pull-quotes.

## 3.0.1 — Remove Non-Reflowable Snapshot Shortcut, Keep Adaptable Hybrid EPUB3 as Sole Path

### Removed
- **Removed non-reflowable page-image snapshot modes (`html_export.py`, `--mode fxl-editorial`, `--mode html`):** Eliminated JPEG-background + absolute-positioned transparent-`<span>` overlays, which prevented reflow, font/theme adaptability, and clean copy/paste. Re-aligned `complexity.py`, `preflight.py`, `pipeline.py`, `cli.py`, `gui_server.py`, and Desktop GUI labels so heavily designed manuals route squarely to adaptable design-aware hybrid reflowable EPUB3 (`epub_hybrid_design`).

## 3.0 — Editorial Complexity Classifier, 1:1 `pre-paginated` EPUB3 & Standalone HTML Viewer, Real `foliate-js` Reader

Major release completing the full spectrum from reflowable books to heavily designed magazines, manuals, and textbooks — 100% offline, MIT/Apache-2.0, zero GPL/AGPL.

### Added
- **Deterministic editorial-design complexity classifier (`complexity.py`, `preflight.py`, `pipeline.py`, `gui_static/app.js`):** Scores PDFs `0–100` in ~1s without OCR or LLMs across 5 signals (saturated accent hue families, mid-page display typography jumps, disjoint side-by-side styled zones, discrete graphic density, and colored box/vector chrome) → `reflowable` (`< 35`), `hybrid_rich` (`35–59`), or `designed_editorial` (`>= 60` → `html_or_fxl`). Surfaced directly as a **Design** pill in Desktop GUI Pre-flight and advisory output in CLI/pipeline logs. *(Separates designed manuals at `85.1` from prose/archival books at `0.0–29.6` on the reference corpus.)*
- **1:1 Editorial Fixed-Layout EPUB3 (`--mode fxl-editorial`, `html_export.py`, `epub_builder.py`):** Renders designed manuals/magazines as valid EPUB3 `pre-paginated` books (`EPUBCheck 5.4.0` `0F/0E/0W`) pairing crisp page graphics with an aligned transparent PDFium selectable/searchable text layer, clickable internal & external PDF link hotspots, `nav.xhtml` `page-list`, and automatic TOC extraction (bookmarks with printed `TOC`/`ÍNDICE` fallback). Opens 1:1 in Thorium Reader and the built-in `foliate-js` reader.
- **Standalone Offline HTML Viewer (`--mode html`, `html_export.py`):** Zero-CDN offline HTML viewer (`<out>.html` + `<stem>_pages/`, or `single_file=True` base64) with selectable text overlay, clickable PDF links, collapsible TOC sidebar (bookmarks or printed `ÍNDICE` fallback), zoom, `1/2`-page spread toggle, keyboard navigation, and `@media print`.
- **Desktop GUI & PyInstaller support (`gui_server.py`, `gui_static/index.html`, `gui_static/app.js`, `packaging/pdf2epub_local.spec`):** Added `fxl-editorial` and `html` mode options to Queue & Retry selectors, wired `html` execution in `gui_server.py`, surfaced complexity pills in Pre-flight, and added `pdf2epub_local.complexity` & `pdf2epub_local.html_export` to `hiddenimports`.
- **Regression tests (`tests/test_complexity_and_html.py`, `147/147` passing).**

### Fixed
- **Complexity reason string (`complexity.py`):** Distinguished mixed illustrated spreads from `native_separated` graphic density when `native_separated_ratio == 0`.
- **Custom CSS on fixed-layout EPUB3 (`epub_builder.py`):** Allowed `custom_css` to override default `FXL_CSS` when passed for `fixed_layout=True`.

## 2.14 — Design-Aware Dynamic EPUB3, Hybrid Table Figures, Pull-Quote Citations & Native `/SMask` Routing

### Added
- **Deterministic book design profile & dynamic EPUB3 CSS (`design_style.py`, `epub_builder.py`, `pipeline.py`):** Samples font family class (`sans`/`serif`/`mono`), paragraph style (`spaced` vs `indented`), and WCAG-AA-darkened accent color (`>= 4.5:1` on light paper) per book without LLMs or book-specific rules. Generates tailored EPUB3 CSS for `.part-divider`, `<aside class="callout">`, `<blockquote class="pullquote">`, `<cite class="pullquote-cite">`, `table.data-table`, and `figure.table-figure` + collapsible `<details class="table-alt">` accessible text.
- **Hybrid table & schema extraction (`design_style.py`, `pipeline.py`):** Runs `PP-DocLayoutV3` table/diagram detection on `native_text_only` pages (including `image` regions holding `>= 8` vector words). Emits clean responsive HTML `<table>` for unambiguous grids, and falls back to crisp `200 DPI` cropped `<figure class="table-figure">` + `<details>` text when headers are merged (`>= 50%` blank), data cells are `>= 25%` blank, rows `< 3`, or rotated schema labels split into single-letter tokens (`>= 14%`).
- **Pull-quote & citation block assembly (`design_style.py`, `pipeline.py`):** Merges multi-paragraph colored/large pull-quotes (preserving bold/italic runs) and extracts interleaved side-column or trailing `- Author / ROLE` attributions into `<cite class="pullquote-cite">` while leaving callout badges (`CONSEJO DE ORO`, etc.) separated.
- **Per-word/line saturated color propagation (`pdf_backend.py`, `ocr.py`, `layout.py`, `pipeline.py`):** Captures saturated PDFium fill colors via `FPDFText_GetFillColor`, splits lines across horizontal gaps when text color or font size changes, and renders WCAG-AA-darkened inline accent colors on headings, callouts, and pull-quotes.
- **Regression tests (`tests/test_v214_design_style.py`, `143/143` passing).**

### Fixed
- **Born-digital `/SMask` routing & off-page `CropBox` bounds (`layer_check.py`, `pdf_backend.py`):** Removed the blanket `has_smask` trigger in `classify_page_layer_mode()` (MRC scans with `/SMask` are already caught by `is_ocr_overlay` / `has_full_page_image`), clamped `page_has_full_image()` bounds to the visible `CropBox` so off-page/spread-clipped objects never fake a full-page scan, and filtered thin decorative margin strips and full-page wallpapers in `extract_native_page_images()`. Recovers lost display text, bold/color emphasis, and transparent PNG icons while cutting unnecessary OCR on designed manuals.
- **PDFium font-weight precedence (`pdf_backend.py`):** Checked explicit font-name weight descriptors (`regular`/`normal`/`book`/`light`/`medium`) before `FPDFText_GetFontWeight()` so subsetted sans fonts reporting bogus numeric weights (`>= 600`) no longer bold entire body pages.
- **Heading promotion & TOC/synopsis hygiene (`layout.py`, `structure.py`, `pipeline.py`):** Tightened `h2`/`h3` promotion to reject lowercase continuations, URLs, trailing lead-in punctuation, dangling connectors, mid-sentence `"? "`/`"! "` prose, footnote-number tails, and long prose/quiz sentences; added `/ Pág. N` TOC continuation detection and excluded TOC/name-index pages from TextRank descriptions.

## 2.13 — Upstream Horizontal Spread Splitting, `foliate-js` EPUB3 Reader & Silent Windows Subprocesses

### Added
- **Upstream horizontal 2-page-spread detector & splitter (`spread_split.py`, `pdf_backend.py`, `pipeline.py`):** Detects landscape books containing two facing vertical pages (both scanned image-only spreads down to `1.18:1` aspect via dark spine-crease/margin cues + ink-avoidance nudge, and born-digital vector spreads via lossless `CropBox` clipping) and materializes a cached single-page `despread.pdf` *before* forensics, OCR, layout, folio voting, and TOC parsing. Rejects wide bar charts, photo noise, and single-page landscape slides; drops blank outer halves and clears Pillow's temp `/Title`.
- **Real offline EPUB3 reader in Desktop GUI (`gui_static/epub_reader.js`, `gui_static/vendor/foliate-js/`):** Replaced the substring-slicing `iframe` preview with vendored MIT `johnfactotum/foliate-js` (`191.4 KB`, zero build step, zero CDN; `@zip.js/zip.js` BSD-3-Clause, attributed in `NOTICE.md`). Renders actual OPF spine, `book.css`, fonts, images, live internal/footnote links, TOC dropdown, Scrolled/Paginated toggle, `A−`/`A+`, independent paging, and honest `nav.xhtml` `page-list` syncing. Added `/api/inspect/epub-file`, `/api/inspect/epub-meta`, safe nested `/static/` ES-module MIME serving, and offline `blob:` CSP in `gui_server.py`.
- **Regression tests (`tests/test_spread_split_and_silent.py`, `136/136` passing).**

### Fixed
- **Windows console / `cmd` popup flashes (`diagnostics.py`, `vision.py`, `validator.py`, `vlm_ocr.py`, `ocr.py`, `layout_onnx.py`, `recovery.py`, `install_state.py`):** Added `hidden_subprocess_kwargs()` and `install_silent_pytesseract()` injecting `CREATE_NO_WINDOW` (`0x08000000`) alongside `SW_HIDE` across `pytesseract`, `tesseract --psm 0` OSD, `java` EPUBCheck, `llama-server`, `nvidia-smi`, and shortcut helper calls (including spawned multiprocessing workers).
- **Horizontal-book QA polish (`structure.py`, `normalize.py`, `pipeline.py`):** Excluded scanned front copyright pages from `ch_001.xhtml` when `colophon.xhtml` exists; rejected printer's colophons from `back_cover_blurb` description extraction; added dictionary-verified OCR-speck hyphen joining (`solu- '' ciones` → `soluciones`); added authors-above-larger-title cover splitting with 1–2-char logo monogram filtering and title-stopword rejection.
- **PyInstaller spec (`packaging/pdf2epub_local.spec`):** Added `pdf2epub_local.spread_split` to `hiddenimports`.

## 2.12.1 — Fix Windows Auto-Update Relaunch

### Fixed
- **Windows in-place updater relaunch (`updater.py`):**
  - Replaced parenthesized `if (...)` blocks in generated `apply_update.cmd` with `goto` labels and single-line conditionals, eliminating the unescaped `(%RC%)` parser crash inside `if %RC% GEQ 8 (...)` that silently exited `cmd.exe` after `robocopy` completed without relaunching the app.
  - Wrote `apply_update.cmd` via UTF-8 bytes (`write_bytes`) so CRLF endings are emitted cleanly without `\r\r\n` doubling.
  - Replaced `timeout /t` with `ping -n 2|3 127.0.0.1 >nul` so wait steps work under `stdin=subprocess.DEVNULL`.
  - Switched the process-exit wait from global `IMAGENAME` matching to the launching instance's exact PID (`WAIT_PID`).
  - Converted Windows registry/path literals to raw strings (eliminating Python `SyntaxWarning`s under `-W error::SyntaxWarning`).
  - Redirected helper stdout/stderr to `apply_update_runner.log` separately from `apply_update.log` for diagnosing future failures.
- **Regression tests (`tests/test_installer_and_updater.py`):** Guarded generated `apply_update.cmd` against `timeout /t`, parenthesized `if (` blocks, `(%RC%)` in `echo`, and `\r\r\n` bytes (including install paths containing parentheses), and verified end-to-end live Windows `cmd.exe` update + `--post-update 2.12.1` relaunch while preserving `toolset/`.

## 2.12 — Sliding-Window Corruption Audit, Embedded-Layer Health Check & Targeted Escalation

### Added
- **3-line sliding-window corruption detector (`recovery.py`):** Flags localized bleed-through/OCR garble even when clean bottom paragraphs dilute the page average (e.g., mixed-case/digit noise, punctuation bursts, mid-word glitches, vowel-starved tokens, and out-of-vocabulary fragments for `es`/`en` with academic abbreviation, productive Spanish affix, and foreign-quote guards). Wired into `audit_epub_text_quality()` and `load_or_run_ocr()`.
- **Embedded-layer health check & targeted escalation (`recovery.py`, `ocr.py`, `pipeline.py`):** Samples `ocr_mode="embedded"` pages for missing English ligatures (`oficial`, `suferings`, `diferent`), fused function+Name tokens (`ofJoseph`, `ofTrotsky`), apostrophe-digit artifacts (`20'h`, `16'h`), inline flattened superscripts (`tendency1`, `1936.6`), and sliding-window corruption. Logs warnings to `logs/pipeline_errors.jsonl` and escalates *only* flagged pages (capped at 40 per engine per book) to local `GLM-OCR-Q8_0` when installed, or adaptive Sauvola local thresholding + Tesseract 5 (`sauvola_bleed_preprocess`), keeping clean pages untouched.
- **Edge-page VLM coherence arbitration (`vlm_ocr.py`):** When `GLM-OCR` output on a flagged page still trips the sliding-window detector, arbitrates against local `PaddleOCR-VL-1.6` (when installed) and picks the higher-coherence result.
- **Unit tests (`tests/test_v212_audit_escalation.py`, `129/129` passing).**

### Fixed
- **Visual-QA polish:** Scanned unnumbered bottom-band publisher notes bottom-up so preceding blockquotes stay in body prose; split consecutive glued numbered footnotes into separate `<aside epub:type="footnote">` blocks; widened consensus folio offset ceiling to `±120` (preserving front-matter-heavy offsets like `39` and `42`); tuned PDFium charbox spacing threshold (`0.34 -> 0.42`, eliminating split geometric-sans words like `H u m an os`); added horizontal 2-page spread TOC splitting and `/ Pág.N` parsing; rejected OCR `!` inside author names and prevented continuation-line title phrases from becoming authors.

## 2.11 — Guardrails, Column-Scoped Line Grouping, Hybrid Caption Masking, Footnotes, Consensus Offset & Metadata Hygiene

### Added
- **Pass 0 systemic guardrails (`diagnostics.py`, `tests/test_pass0_guardrails.py`):**
  - Static `inspect.signature` kwarg gate validating internal call sites across `src/pdf2epub_local/` with negative self-tests for bogus kwargs.
  - Replaced bare `except:` / `except Exception: pass` across 10 production OCR/layout/pipeline/GUI modules with structured, rotating, path-redacted `logs/pipeline_errors.jsonl` logging (redacting both Windows `\` and POSIX `/` absolute paths) and worker-event propagation.
  - Deterministic SHA-256 cache-key fingerprinting (`cache_schema_ver = "2.11.0"`) for `ocr_cache.jsonl`, `ocr_key_pages.jsonl`, `hybrid_cache.jsonl`, `toc_recovery_cache.jsonl`, and `vlm_cache.jsonl` with automatic invalidation on engine, model, DPI, preprocessing flag, or schema mismatch.
- **Horizontal 2-page spread detection & splitting (`layout.py`):** Detects symmetric landscape 2-page spreads (`width >= 1.35 * height`, minimal cross-midpoint lines) and processes left half then right half cleanly with independent column/header/footnote handling.
- **Unit tests (`tests/test_v211_layout_metadata.py`, `125/125` passing at `v2.11`).**

### Fixed
- **Column-scoped line grouping & justified word-burst order (`pdf_backend.py`, `layout.py`):** Partitions words by detected vertical column gutter first, clusters visual lines using `~0.38×` median-height tolerance, sorts strictly left-to-right by `x0`, keeps justified single-column word bursts together, and splits isolated outer-margin folios.
- **Hybrid caption masking, cross-column/mid-word hyphen join & stray quote disambiguation (`pipeline.py`, `layout.py`, `normalize.py`):** Extracts lines overlapping `raw_caption_boxes` onto figure `<figcaption>` before prose assembly so column-end hyphens join across columns (`con-` + `tinuo`), prevents `top_full` splitting narrow column-1 lines beside inset figures (`me-` + `canismos`), adds Spanish bound-suffix de-hyphenation (`mejora-miento`), and clears lone closing quotes after `.`, `,`, `;` lacking a matching opening quote.
- **Hybrid numbered & unnumbered bottom footnote isolation (`layout.py`, `pipeline.py`):** Uses visual bbox height alongside font size (fixing ClearScan `fs=1.0` PDFs), supports dotted numbered footnotes (`56.`), adds geometric bottom-band isolation for unnumbered publisher/editorial notes, and wires `cp.footnotes` into hybrid `<section class="footnotes"><aside epub:type="footnote">` output.
- **Consensus printed-folio offset & duplicate chapter dedup (`layout.py`, `pipeline.py`):** Replaces the hard `<= 2` offset clamp with MAD-filtered rolling consensus median voting and merges adjacent duplicate chapter splits sharing the same leading Roman/numeric heading.
- **Sparse cover title/author split & front-matter hygiene (`structure.py`, `pipeline.py`):** Splits cover titles from bylines on `>= 18%` visual height drops, sanitizes stray underscores and truncated editor tails, rejects vowel-starved/subtitle OCR author junk, and filters isolated half-title/imprint lines from `ch_001` opening prose.

## 2.10 — Document Mode, Crash Fix, Multilingual TOC/Language Detection, Header Deduplication & Visual QA Hardening

### Fixed
- **Crash on embedded citations matching bigram-stutter heuristics (`pipeline.py`, `recovery.py`):** Fixed `ocr_masked_canvas()` being invoked with the wrong keyword argument (`is_narrow_sidebar` → `is_narrow_side_col`) and forwarded detected `ocr_lang`. Also excluded dotted initials (`[A-Za-z]\.`) from `single_alpha_ratio` and `_DUP_BIGRAM_RE` so citations like `"A A. G."` and alphabetical name indexes (`"A. M.: 212"`) no longer trigger false spacing anomalies or unnecessary re-OCR (resolving a `TypeError` crash on born-digital books in hybrid mode and collapsing a 218 MB fixed-layout fallback down to a 1.72 MB searchable EPUB).
- **Empty `<dc:title>` (`EPUBCheck RSC-005`) and junk DTP/OS metadata (`structure.py`, `epub_builder.py`, `pipeline.py`):** Added junk filters for QuarkXPress/Word/filename titles (`.qxd`, `.indd`, `.pdf`, `Untitled`, etc.) and generic/non-author strings (`usuario`, `Administrador`, `qw`, `Contents`, subtitle fragments), added largest-font title inference for born-digital page 1 plus front-matter and cleaned-filename fallbacks, restricted `"by/por"` author inference to short proper-name lines, and guarded `write_epub3()` against zero-length `<dc:title>`.
- **Scan-filename PDF bookmarks flooding chapters (`structure.py`, `pipeline.py`):** Added `filter_junk_bookmarks()` to reject numeric/page-label/filename bookmarks (`_003`, `868`, `page_012`, `IMG_001`) and discard bookmark trees when ≥ 70% of entries (≥ 8 items) are auto-generated labels (fixing an English book over-split from **455 fake chapters → 24 real chapters**).
- **TOC parsing, continuation pages, negative offsets & unguarded fuzzy matching (`structure.py`, `layout.py`, `pipeline.py`):**
  - Recognized multilingual TOC headers (`CONTENTS`, `TABLE OF CONTENTS`, `ÍNDICE`, `SUMARIO`, `SUMÁRIO`, `SOMMAIRE`, `TABLE DES MATIÈRES`), trailing page numbers (`ÍNDICE 9`), running uppercase TOC headers, and continuation pages (including wrapped page numbers below dotted leaders).
  - Attached standalone date/byline lines in dotted-leader TOCs to the preceding entry instead of prepending them onto the next entry, preventing `sumario_style` misclassification.
  - Widened printed-page offset voting to `[-40, 200]` for PDFs missing front-matter leaves, matched reflow TOC splits by `printed_page` first to prevent duplicate splits, and banned loose cross-book fuzzy matching when `te.pdf_page is None`.
  - Added body-heading chapter fallback in `convert_hybrid_illustrated_book()` when neither a printed TOC nor valid bookmarks exist.
- **Repeating header/footer/logo banner deduplication (`pdf_backend.py`, `layout_onnx.py`, `pipeline.py`):** Hashed extracted native XObject images (`SHA-256`) and suppressed repeating small boilerplate banners appearing across `≥ 3` pages (`≥ 40%` of pages, `< 25%` page area).
- **Repeating top-margin badges & justified 2-col bursts (`layout.py`, `pdf_backend.py`):** Extended top-margin header stripping to `0.102 * ph` with exact repeating badge detection (e.g., bold journal issue badges) and merged equal-gap single-column justified word bursts.
- **English/multilingual OCR, normalization & EPUB chrome (`normalize.py`, `ocr.py`, `epub_builder.py`, `pipeline.py`, `recovery.py`):** Added stopword-based `detect_document_language()` (`es`/`en`/`pt`/`fr`) driving `<dc:language>`, installed Tesseract `.traineddata` selection, disabling Spanish-only regex/SymSpell rules and clearing Spanish dictionary state on non-Spanish documents, neutralizing `_score_quality()` dict-hit baseline when no dictionary is active, and localizing EPUB nav/landmark/front-matter labels.

### Added
- **Auto standalone-document mode (`pipeline.py`):** Short/medium born-digital documents whose page 1 is dense text (`n ≤ 60`, `chars ≥ 500`, `photo_score < 0.15`, no front colophon) automatically omit synthetic `cover.xhtml`, `title.xhtml`, `synopsis.xhtml`, `back_cover_info.xhtml`, and bibliography-as-blurb extraction so articles, papers, and briefs convert directly into clean reflowable EPUBs.
- **Runtime diagnostics & backend isolation (`bootstrap.py`, `vlm_ocr.py`, `gui_server.py`):** Isolated `llama-cuda/` and `llama-vulkan/` extraction directories (preserving legacy `llama/` fallback lookup) to prevent cross-backend DLL overwrites, added rotating path-redacted `logs/pipeline_errors.jsonl` crash logging, and emitted a warning when fixed-layout mode rasterizes ≥ 80% born-digital text PDFs.
- **10 new generalized regression unit tests (`tests/test_v210_regressions.py`, `112/112` passing).**

## 2.1.1 — Fix `.gguf`/`.jinja` `.part` Validation Bug, Expanded Official Mirrors & Wizard Retry/Skip/Import Recovery

### Fixed
- **`.gguf` / `.jinja` download validation bug (`bootstrap.py`):** Replaced the hardcoded `.onnx`/`.traineddata`/`.zip` extension check in `download_asset()` with generic `Path(asset.rel_dest).suffix` renaming (`*.part` → `*.check<ext>`) so `GLM-OCR Q8_0`, `PaddleOCR-VL-1.6`, and `chat_template.jinja` validate cleanly on every mirror.

### Added
- **Expanded verified official mirrors (`bootstrap.py`, `ALLOWED_DOWNLOAD_HOSTS`):**
  - `GLM-OCR Q8_0`: **5 mirrors** (`Hugging Face`, `ModelScope`, `ModelScope API v1`, `HF ?download=true`, and alternate `mradermacher/GLM-OCR-GGUF` verified by GGUF header); `mmproj`: **4 mirrors**.
  - `PaddleOCR-VL-1.6` (`model`/`mmproj`/`chat_template.jinja`): **4 mirrors** each (added `ModelScope API v1` + `HF ?download=true`).
  - `PP-DocLayoutV3` & `PP-OCRv6 Det Small`: **5 mirrors** each (added `ModelScope API v1` + official `ModelScope PaddlePaddle`).
  - `PP-OCR Angle Cls` & `Latin PP-OCRv5 Rec`: **4 mirrors** each (added `ModelScope API v1`).
  - `tessdata_fast` (`spa`, `eng`, `osd`): **5 mirrors** each (added `fastly.jsdelivr.net` & `gcore.jsdelivr.net`).
- **Interactive Setup Wizard failure recovery (`wizard_server.py`, `wizard.html`, `wizard.css`, `wizard.js`, `gui_server.py`):** When any tool download fails, the wizard pauses cleanly instead of aborting and offers **`Import Local File`** (with native Windows file picker + manual path input + `Allow alt hash`), **`Retry Mirrors`**, **`Skip This Tool`** (summarized on Step 4 `Done`), and **`Skip Remaining & Finish`**.
- **2 new regression unit tests** (`92/92` passing).

## 2.1.0 — Branded Setup Wizard, Hardware-Matched Tool Presets & In-Place Updater

### Added
- **Standalone Setup Wizard (`pdf2epub-local-Setup-v2.1.0-win-x64.exe`, `wizard_server.py`, `packaging/setup_wizard.spec`):** Branded dark-mode `pywebview` installer featuring the monochrome eye-on-page logo, 4-step workflow (`Welcome` → `Tools` → `Install` → `Done`), per-user install (`%LOCALAPPDATA%\Programs\pdf2epub-local`, zero UAC/admin required), Desktop & Start Menu shortcuts, per-user HKCU Installed Apps / Uninstall registration (preserving downloaded data by default), and offline sibling `.zip` detection with automatic GitHub Releases fallback.
- **Local hardware compatibility probe & recommended presets (`install_state.py`):** Detects `NVIDIA CUDA`, `Vulkan`, `Tesseract`, `Java`, RAM, and free disk space strictly locally (never transmitted or saved in public reports) and pre-selects **`Recommended for This PC`** (`studio-cuda`, `studio-vulkan`, or `classic-light`) while clearly warning if `CUDA 12.4` is checked on a non-NVIDIA machine.
- **Safe in-place updater (`updater.py`, CLI `update`, GUI `Setup & Updates` modal):** Checks GitHub Releases over allowlisted HTTPS, validates `SHA256SUMS.txt`, ZIP CRCs, and path-traversal guards, then swaps **only** application binaries via a detached `.bak`-rollback PowerShell helper while preserving `toolset/` models, `dictionaries/`, `install_state.json`, and `state/queue_state.json`.
- **Persistent progress & preferences (`install_state.py`, `gui_server.py`):** Restores converted book history, metrics, EPUBCheck badges, active output folder, and selected preset/engine/toolbar options across restarts and upgrades.
- **New CLI commands:** `pdf2epub-local wizard` and `pdf2epub-local update [--check] [--yes]`, plus `--wizard`, `--uninstall`, and `--post-update` flags on `pdf2epub-local-gui.exe`.
- **6 new unit tests** + live PowerShell in-place swap verification (`90/90` passing).

## 2.0.0 — Default Local `GLM-OCR Q8_0`, Auto Recommendation Prompts & 4-Language Showcase Docs

### Added
- **Default local `GLM-OCR Q8_0` engine (`1.37 GB`, MIT) for photographed & low-readability pages (`vlm_ocr.py`, `bootstrap.py`, `image_folder.py`):**
  - Added dual-mirror (`Hugging Face` + `ModelScope`) pinned SHA-256 assets `glm_ocr_q8_model` and `glm_ocr_q8_mmproj` sharing the existing `llama.cpp` server binary (`LocalVlmOcrServer`, keeping `PaddleOcrVlServer` alias).
  - Kept `PaddleOCR-VL-1.6-GGUF` (`1.73 GB`, Apache-2.0) as an optional alternative (`--ocr-engine paddle-vl` / Tab 3 `Fetch PaddleOCR-VL`).
  - Baked in full-book `GLM-OCR` improvements: `NFKC` normalization, same-line `<folio> <header>` / `<header> <folio>` stripping, plain ASCII & single-newline footnote splitting, inline-merged note splitting (e.g., `...p. 302. 86 ...`), and plain-digit / bracketed footnote linking (`confusión.21`, `gobierno". 35`, `[57]`).
- **`auto`-mode `GLM-OCR` recommendation prompts (CLI + GUI + Pre-flight):**
  - Added `assess_vlm_recommendation()` flagging image folders, low embedded-text PDFs (`< 35%` born-digital), and low OCR readability (`avg_conf < 76%`).
  - CLI `convert` prints an actionable recommendation (and prompts interactively unless `--non-interactive` is passed) when `GLM-OCR` is missing under `--ocr-engine auto`.
  - GUI displays an amber/emerald **GLM-OCR recommendation banner** (`#vlm-rec-banner`) and a pre-start confirmation dialog (`#vlm-rec-modal`) when starting a photographed or low-readability queue item under `Engine: auto`.
  - `setup --include-vlm --vlm-model glm-ocr|paddle-vl|all` defaults to `glm-ocr`.
- **Showcase documentation in 4 toolset-matched languages:** Redesigned `README.md` (EN) and added `README_ES.md` (ES), `README_PT.md` (PT), and `README_FR.md` (FR) inspired by a minimalist centered-icon layout with SVG benchmark sheets and clean synthetic GUI renders (zero copyrighted photos, zero hardware/path leaks).
- **2 new unit tests** covering plain-digit/merged footnote parsing, `GLM-OCR` default resolution, and `auto`-mode recommendation heuristics (`84/84` total passing).

### Changed
- Bumped package, CLI, GUI, `User-Agent`, PyInstaller build script, and cache fingerprints to `2.0.0`.
- Updated `photographed-pages` preset and `Engine` dropdown (`auto`, `glm-ocr`, `paddle-vl`, `classic`) to default to `GLM-OCR Q8_0`.

## 1.1.0 — Primary `PaddleOCR-VL-1.6` Photo Engine, Loop/LaTeX Guards & Classic `v1.0.2` Photo/Layout Fixes

### Added
- **Optional primary Vision-LLM engine for photographed books (`vlm_ocr.py`, `--ocr-engine auto|vlm|classic`):** Integrates Apache-2.0 `PaddlePaddle/PaddleOCR-VL-1.6-GGUF` via managed loopback-only (`127.0.0.1`) `llama.cpp` `llama-server` (`CUDA 12.4` or lightweight `Vulkan` alternative, zero PyTorch/WSL2/cloud APIs). `photographed-pages` (`ocr_engine="auto"`) uses `PaddleOCR-VL-1.6` automatically when installed in Tab 3 and falls back cleanly to classic OCR otherwise.
- **Deterministic VLM markup normalization & 3-tier anti-loop ladder (`vlm_ocr.py`):**
  - Converts LaTeX/HTML superscripts (`\(^{35}\)`, `$^{40}$`, `<sup>12</sup>`, `^{49}`) to Unicode superscripts prior to footnote linking so they become live bidirectional `noteref` links.
  - Detects consecutive token loops, 2–6-word n-gram loops, repeated LaTeX math lines, monotonic counting runs, runaway page lengths, and low-dictionary bleed-through hallucinations.
  - Runs raw VLM (`repeat_penalty=1.08`) → gentle illumination-flattened VLM retry (`temperature=0.15`, `repeat_penalty=1.22`) → non-autoregressive `RapidOCR` Latin `PP-OCRv5` / Tesseract fallback per affected page, logging provenance in `recovery_events`.
- **Tab 3 optional VLM fetcher (`bootstrap.py`, `cli.py setup --include-vlm`, GUI `Fetch Optional VLM (CUDA)`):** Added optional pinned SHA-256 assets for `PaddleOCR-VL-1.6-GGUF` model/mmproj/`chat_template.jinja` (dual Hugging Face + ModelScope mirrors) plus `llama.cpp` `b13642` CUDA 12.4 / `cudart` / Vulkan (`29.7 MB`) zips, with GGUF magic-header and ZIP CRC validation.
- **Classic photo & layout fixes (rolled up from `v1.0.2` work):**
  - Single-pass gentle photo flattening (`51×51` close, no Sauvola ink erosion, no `gamma=1.35`, no `215` hard floor) + skipped second `normalize_background_gray()` pass inside `ocr.py` + `skip_photo_plates` guard preventing gray text pages from bloating EPUBs (`4.61 MB → 0.40 MB`) or skipping `pg_1`–`pg_5`.
  - Artifact-aware OCR scoring, deskew on/off retry, `Det.unclip_ratio=2.0`, parallel Stage-2 `RapidOCR` Latin `PP-OCRv5` consensus wired into `reflow` mode (persisting upgrades back to `ocr_cache.jsonl`), and fingerprinted `ocr_cache.meta.json`.
  - Per-chapter unique footnote ID deduplication (`fn-29-2`, `fn-29-2-2` — eliminates `RSC-005`), Title-Case running header stripping (`Introducción 5`), piecewise monotonic folio anchors, `toc_entries` fuzzy chapter splitting, and duplicate-heading guard.
  - GUI `_resolve_job_pdf(job)` resolving `*_scans.pdf` on finished image-folder jobs so `Compare & Onion Skin` and `Pre-flight` work cleanly with `kept_pages` vs `source_pages`, plus `Engine` dropdown (`auto`/`vlm`/`classic`).
- **4 new unit tests** (`82/82` passing).

### Changed
- Updated branding subtitle from `"Zero-LLM"` to `"Offline-First · Local OCR & Optional PaddleOCR-VL-1.6 · Permissive EPUB3"` to accurately reflect the optional local Vision-LLM backend while keeping core conversion 100% local and permissive.

## 1.0.1 — Desktop GUI Image-Folder, Preset & No-Covers Wiring

### Added
- **Desktop GUI image-folder & preset controls (`gui_server.py`, `gui_static/index.html`, `gui_static/app.js`):**
  - Added `+ Add Image Folder` button in the main toolbar and `Add Image Folder` in the manual fallback bar (`POST /api/queue/add-image-folder`), plus smart `add_folder()` fallback when a directory contains page images and no `*.pdf` files.
  - Added `Preset` dropdown (`auto`, `scanned-no-ocr`, `photographed-pages`, `born-digital`) backed by `GET /api/presets` that auto-populates Mode, OCR, DPI, Bleed, Dewarp, and No Covers.
  - Added `No Covers` checkbox wired through to both `run_pipeline()` and `convert_image_folder_to_epub()`.
  - Dispatches `image_folder` queue jobs directly to `convert_image_folder_to_epub(...)`, exposes `input_kind` in `/api/state`, and disables PDF-only `Pre-flight`/`Inspect` buttons on unconverted image-folder rows.
- **1 new GUI endpoint & wiring regression test** (`78/78` passing), including a signature guard against `convert_image_folder_to_epub()` parameter drift.

### Fixed
- **Preset & image-folder kwarg alignment (`gui_server.py`, `gui_static/app.js`):** Mapped GUI option keys (`bleed_clean`/`dewarp`) cleanly to `presets.py` fields (`bleed_strength`/`do_dewarp`) and `convert_image_folder_to_epub()` parameters (`preprocess_photos`, `skip_blank_pages`, `bleed_strength`, `do_dewarp`, `no_covers`, `photo_bleed_clip`).
- **Preserved `v0.6.1`/`v1.0.0` assets:** Retains `/favicon.svg`, monochrome eye-on-page logo/icon, `scripts/fetch_deps.bat`, `--setup-download-all`, `--version`, and `metadata_enrich.py` HTTPS scheme guard.

## 1.0.0 — Image-Folder Pipeline, Presets, Iterative Review, Wikidata Authority Verification & Metadata Enrichment

### Added
- **Image-folder-to-EPUB3 pipeline (`image_folder.py`, `cli.py convert`):** Passing a directory of photographed/scanned book pages directly to `pdf2epub-local convert` performs natural sort, EXIF auto-orient, portrait rotation, HSV blue-pen cleanup, morphological illumination flattening, border-finger suppression, pre-stretch blank-page detection, Sauvola-guided thin-paper bleed-through suppression, `cv2.fitLine` deskew, and 240-DPI PDF assembly before running the reflowable EPUB 3 pipeline.
- **Named configuration presets (`presets.py`, `cli.py presets`, `--preset`):** Added `auto`, `scanned-no-ocr`, `photographed-pages`, and `born-digital` presets with explicit CLI flag override precedence.
- **Coherence review export, iterative revision & genre dictionaries (`revisions.py`, `cli.py review-export`, `cli.py apply-revisions`):** Exports low-confidence OCR suspects and out-of-vocabulary historical/cultural terms with page/paragraph context into `review_flags.json`, tracks recurring figures and organizations in `entity_registry` (`no_translate: true` + book-wide OCR alias normalization), applies approved edits back into the EPUB 3, and saves verified terms/entities into reusable genre-scoped JSON dictionaries (`~/.pdf2epub_local/dictionaries/`).
- **Configurable review sensitivity (`--sensitivity`):** Added `balanced` (default), `strict`, and `relaxed` profiles in `SENSITIVITY_PROFILES`.
- **Opt-in Wikidata CC0 historical-entity verification (`--verify-entities`, `--authority-lang`):** Queries Wikidata's free CC0 `wbsearchentities` API (no API key, polite throttling, top-3 disambiguation candidates). Strictly opt-in; default conversion remains 100% offline and zero-LLM.
- **Opt-in metadata enrichment (`metadata_enrich.py`, `cli.py enrich`):** Fetches ISBN/title/author metadata, synopses, `dc:subject` genres, and covers over HTTPS from Open Library and Google Books for new or existing EPUB 3 files (with `https://` scheme guard).
- **No-cover flow guard (`--no-covers` in `forensics.py`, `pipeline.py`):** Keeps the final body page of photographed/body-only chapters inside chapter flow rather than misclassifying it as `back_cover_info.xhtml`.
- **CLI `--version` option (`cli.py`):** Reports package version from `pdf2epub_local.__version__`.
- **11 new unit tests** (`77/77` passing).

### Fixed
- **Un-OCR'd image-only scan forensics (`forensics.py`):** Routes image-only scan pages lacking an embedded text layer as `body_1col` / `text_reflowable_1col` instead of `blank` or `visual_photo_book` (fixed-layout).
- **Preserved `v0.6.1` Windows packaging & branding:** Keeps `scripts/fetch_deps.bat`, `--setup-download-all` headless toolset setup, and the monochromatic eye-on-page `.ico`/`.svg` executable icon and GUI favicon (explicitly collecting `image_folder`, `presets`, `revisions`, `metadata_enrich`, and `preflight` in PyInstaller).

## 0.6.1 — Born-Digital Typography, Sumario Offset, Final Endnote Leaf & Live GUI Links Polish

### Fixed
- **Curly apostrophe charbox grouping (`pdf_backend.py`):** Evaluates character vertical alignment against the running word span (with an upper/lower punctuation band guard) so curly apostrophes after descenders (e.g. `Royal Historical Society’s`) stay attached to their word instead of splitting into a stray line.
- **Compound line-wrap hyphen preservation (`normalize.py`, `layout.py`):** Updates `can_dehyphenate()` (and `style_runs` line joining) to preserve hyphens between two independently valid Spanish words/stems (e.g. `zaristas-estalinistas`, `político-militar`) while continuing to dehyphenate syllable-broken words.
- **`sumario.xhtml` refined page-number display (`pipeline.py`):** Refreshes `te.printed_page` from `pdf_to_printed` after `clean_pages_and_infer_offset()` so bookmark-generated Sumario entries display final printed page numbers.
- **Final endnote leaf preservation (`forensics.py`, `pipeline.py`):** Keeps the final PDF page in body flow when it carries substantial embedded text or `[N]` endnote markers without a cover image instead of dropping it as `back_cover`.
- **Live GUI `diff-summary` `pdf_links` count (`gui_server.py`):** Caches per-page `extract_page_links()` counts in `get_page_diff_summary()` so link counts display accurately even before running Pre-flight.
- **Punctuation, guillemet & footnote-marker spacing across style runs (`normalize.py`, `layout.py`):** Normalized spacing around `«`/`»`, `¿`/`¡`, `( )`, `…`, and `[N]`/`[*]`/`[**]` markers in both paragraph text and mixed-style `style_runs` boundaries, kept centered photo captions unified, split `1.28×+` block-paragraph gaps after terminal punctuation, and preserved bold display chapter titles at the top margin (e.g., `PEN`).
- **Inline `y`-coordinate placement for `native_separated` images (`pipeline.py`):** Anchored born-digital embedded figures at their exact vertical paragraph gap via `compute_inset_anchor_index()` (fixing single-column `has_two_cols` false positives and supporting `[**]` footnote links).
- **5 new regression unit tests** (`66/66` passing).

### Added
- **One-click Windows dependency fetcher (`scripts/fetch_deps.bat`, `packaging/gui_entry.py`):** Automatically detects portable release vs source checkout mode, invokes `pdf2epub-local-gui.exe --setup-download-all` (with Windows console attach) or creates `.venv` and installs `[inspect,layout,neural-ocr,gui]`, performs non-blocking `tesseract` / `java` checks, and keeps the window open (`pause`) on exit.
- **Monochromatic eye-on-page logo & executable icon (`packaging/assets/`, `gui_static/favicon.svg`):** Wired multi-resolution `.ico` into PyInstaller `EXE(icon=...)` and shared SVG favicon/topbar mark in the desktop GUI (`/favicon.svg` and `/static/favicon.svg`).

## 0.6.0 — Desktop GUI, Multi-Source Toolset Fetcher, Born-Digital Fidelity, Pre-flight & Spacing Audit

### Added
- **Desktop GUI & Onion-Skin Inspector (`gui_app.py`, `gui_server.py`, `gui_static/`, `packaging/`, `scripts/build_exe.ps1`):** Native `pywebview` (WebView2) loopback-only token-authenticated GUI with batch PDF queue, live console, Onion Skin / Split Curtain / Side-by-Side viewer (synchronized zoom & scroll), and standalone Windows PyInstaller build (zero ONNX weights bundled).
- **Multi-source toolset bootstrapper (`bootstrap.py`, `cli.py setup`):** Acquires optimal ONNX models (`PP-DocLayoutV3`, `PP-OCRv6_det_small`, `ch_ppocr_mobile_v2.0_cls_mobile`, `latin_PP-OCRv5_rec_mobile`), `tessdata_fast` (`spa`, `eng`, `osd`), and EPUBCheck `5.4.0` from ≥ 2 HTTPS allowlisted sources (dot-boundary suffix checks for ModelScope, Hugging Face, GitHub Releases, jsDelivr CDN) **plus** manual local file import with real ORT graph-load / ZIP+JAR / SHA-256 verification and structured `toolset_debug.jsonl` logging.
- **Charbox whole-word extraction & typography preservation (`pdf_backend.py`, `ocr.py`, `layout.py`, `epub_builder.py`):** Assembles whole words from PDFium `get_charbox()` (eliminating single-letter shredding and kerning-overlap bigram stutter like `Yo Yo`, `Wh Wh`), adds union-span dedup + gap-aware joining in `group_words_into_lines()`, extracts PDF font weights/sizes & inline bold/italic runs (`<h1>`, `<h2>`, `<h3>`, `<strong>`, `<em>`), fixes `h2` CSS to bold, extracts PDF bookmarks (`doc.get_toc()`), and extracts internal/external PDF link annotations (`FPDFLink_Enumerate`).
- **Spacing-anomaly detector, EPUB auditor & fallback (`recovery.py`, `ocr.py`, `pipeline.py`, `cli.py audit`):** Added `detect_letter_spacing_anomaly()` (ignoring dotted initials and common Spanish repeats), `audit_epub_text_quality()` (per-`pg_N` slice + front/back XHTML + OPF `dc:description`), `-0.65` OCR quality score penalty, `pdfminer.six` → 240-DPI OCR fallback for flagged embedded pages, `text_audit` in `report.json`, and GUI jump pills.
- **Pre-flight readiness estimator & live visual cross-reference overlay (`preflight.py`, `cli.py preflight`, `gui_server.py`):** Zero-OCR pre-flight check reporting archetype, routing, estimated OCR pages, bookmarks, links, bold/italic styles, and raw spacing anomalies before starting conversion. Upgraded `Overlay` layer renders color-coded text/heading/italic/link/figure/spacing-anomaly boxes live even prior to conversion.
- **13 new unit tests** (`61/61` passing).

### Fixed
- **Born-digital sparse-endnote misclassification (`forensics.py`, `pipeline.py`):** Guarded `visual_photo_book` against born-digital books (`>= 80%` digital, `< 10%` photo) with sparse endnote pages, added a `native_text_only` fast path in hybrid mode, routed `has_native_separated_pages` through hybrid native extraction under `mode="auto"`, and switched `ocr_key_pages` to `mode="auto"` on digital books. On *La CIA y la guerra fría cultural* (1,689 pages): runtime dropped **`2,659.2s` → `31.9s` (83× faster)**, chapters rose **`1` → `34`** (from PDF bookmarks), **`2,572` bidirectional `[N]` ↔ `«` links** wired, and `audit` dropped **`17` pp. + `2` files + OPF → `0` (`ok: true`)**, passing W3C EPUBCheck `5.4.0` (`E=0, W=0`).
- **PDFium concurrency in GUI (`gui_server.py`):** Serialized rendering with `_PDFIUM_LOCK` + 8-page RGB LRU cache to eliminate parallel-request blank JPEG/data-format errors.
- **Toolset CDN redirect allowlist (`bootstrap.py`):** Upgraded exact-host matching to dot-boundary HTTPS suffix allowlist so ModelScope/Hugging Face LFS CDN redirects succeed cleanly.

## 0.5.0 — Cross-Engine Consensus, Monotonic TOC Linking, Superscript Recovery & Edge-Preserving Seam Blending

### Added
- **Cross-engine token-level consensus (`recovery.py`):** Aligns Tesseract and `RapidOCR` Latin `PP-OCRv5` lines via `rapidfuzz` (merging same-baseline split fragments first) and selects per-token / per-line Spanish dictionary + accent winners, penalizing stray isolated consonants (`"y r revolución"` on p. 9) while repairing faint-gray Tesseract artifacts (`"Francisco |. Madero"`, `"retónca"` on p. 6).
- **Printed-page proximity + monotonic chapter linking (`pipeline.py`):** Resolves `original_index.xhtml` links via `abs(ch_printed_page - toc_printed_page) <= 3` with monotonic chapter-index guards and front-matter exclusion, lifting *Historia verdadera* TOC links to **190/201 fresh (`196/209` on cached TOC snapshot), 0 local-median outliers**, and *Crónica del poder* to **7/7**.
- **Superscript-aware footnote callout recovery (`layout.py`, `recovery.py`, `pipeline.py`):** Deskews `gray_fn` to match OCR line boxes, inspects upper-zone connected components strictly above baseline ink, clusters multi-digit superscripts (`10`, `20`), gates digit OCR via `pytesseract.image_to_data` confidence (`>= 65`), and supports `*`/`?`/`!` lookbehind with 1–3 digit footnote IDs (`13/57` live `noteref` links on *Historia verdadera*, `2/2` on *Crónica del poder*).
- **Edge-preserving panoramic seam equalization (`layout_onnx.py`):** Replaces flat scalar gain with a strictly-brightening curved spine-shadow lift plus edge-preserving bilateral vertical smoothing and dark-foreground halo floor (`max_sky_drop <= 14.3` across all 8 real panoramic spreads while reducing seam jumps).
- **Exact `y`-coordinate inset anchoring (`pipeline.py`):** Maps narrow inset figure `y0/y1` bboxes onto exact `LineBox` paragraph boundaries instead of naive `len(paras) // 2`.
- **Parallel Stage-2 `RapidOCR` & ONNX GPU provider wiring (`ocr.py`, `layout_onnx.py`, `pipeline.py`):** Caps ONNX Runtime `intra_op_num_threads=1` inside parallel workers to prevent CPU thread oversubscription, tightens Stage-2 trigger rate (`64/214` cache / `87/237` live hybrid vs `166/214` draft; fresh *México* runtime `537.4s`, `Stage-2 ~194s`), fixes `RapidLayoutInput` GPU configuration to pass `engine_cfg={"use_cuda": True}` / `{"use_dml": True}` with `RuntimeWarning` fallback, and formats `after_sample` in column reading order.
- **Expanded `native_separated` XObject extractor (`pdf_backend.py`):** Supports `FlateDecode`, `DCTDecode`, `JPXDecode`, `DeviceCMYK`, and `/SMask` alpha compositing onto white.
- **Cross-platform path redaction (`pipeline.py`):** Redacts both POSIX and Windows absolute paths to basenames inside `report.json`.
- **12 new unit tests** (`48/48` passing).

## 0.4.0 — 2-Stage Cross-Family Recovery, TOC Links, Seam Blending & Parallel Hybrid OCR

### Added
- **2-stage `RapidOCR` Latin `PP-OCRv5` recovery (`ocr.py`, `recovery.py`):** Explicitly configures `LangRec.LATIN` + `OCRVersion.PPOCRV5` + `ModelType.MOBILE` (7.54 MB Apache-2.0 ONNX, preserves Spanish accents). Wired into multi-page chapter-TOC recovery (`recover_toc_page_lines`) and low-confidence/suspicious-glyph hybrid masked-text escalation (`escalate_masked_lines_with_rapidocr`), emitting structured `recovery_events` provenance in `report.json`.
- **Spine chapter cross-links in `original_index.xhtml`** (Roman/chapter-number matching with non-monotonic collision guard + `rapidfuzz` fallback).
- **Inline footnote `<a epub:type="noteref">` + backlink generation** (`_link_inline_footnotes` in `pipeline.py`, CSS in `epub_builder.py`) safely emitted only for matched IDs on the same page.
- **Feathered panoramic seam equalization** (`equalize_panorama_seam` in `layout_onnx.py`).
- **Mid-column inset figure placement** (`class="plate-figure inset"` for narrow `< 62%`-width inset figures inside multi-paragraph essay pages).
- **Lossless `native_separated` XObject extraction** (`extract_native_page_images` in `pdf_backend.py`) wired to bypass ONNX layout segmentation on born-digital mixed PDFs (verified on a synthetic PDF).
- **Parallel Phase-B 240-DPI masked Tesseract OCR** (`_worker_hybrid_masked_ocr` via `ProcessPoolExecutor`).
- **4 new unit tests** (`36/36` passing).

### Fixed
- **Footnote protection regression (`57 → 28 → 57`):** Narrowed bottom-margin running-footer heuristic so numbered bottom-of-column footnotes are never stripped.
- **Front-matter Roman `VII → 7` collision:** Guarded `toc_by_pdf_page` against front-matter `Introducción`/`Prólogo` entries overwriting early body chapters.
- **Confidence calibration:** Reweighted `score_text_candidate()` toward Spanish dict-hit (`0.68`) over raw engine confidence (`0.27`) to reduce uncalibrated cross-engine tiebreak errors.
- Added `CAPíruLo` / `CaPftuLo` mixed-case variants to `_BAD_CAP_RE` and sorted `after_sample` into reading order.

## 0.3.0 — Hybrid Figure Separation, Layer Check & Multi-Recipe Recovery
- Added `layer_check.py` (MIT `pdf-inspector`), `layout_onnx.py` (Apache-2.0 `PP_DOC_LAYOUTV3` ONNX hybrid mode + panoramic stitching), `recovery.py` multi-recipe ladder, and generic repeating bottom-footer suppression. Resolved `KI-01` and `KI-02`.

## 0.2.0 — First Public Audited Release (MIT Source)
- Replaced AGPL-licensed `PyMuPDF` with permissive `pypdfium2` + `pdfminer.six`. Added fingerprinted caching, portable tool discovery, path redaction by default, `SECURITY.md`, `NOTICE.md`, `KNOWN_ISSUES.md`, and CI workflow.
