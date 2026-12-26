"""CLI entry point for pdf2epub-local (offline-first local OCR + optional Vision-LLM PDF/photo-to-EPUB3 converter)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import click

from . import __version__
from .diagnostics import record_pipeline_error
from .forensics import inspect_pdf
from .image_folder import convert_image_folder_to_epub
from .metadata_enrich import enrich_epub_metadata
from .pipeline import run_pipeline
from .presets import PRESET_NAMES, list_presets_metadata, resolve_preset_options
from .revisions import apply_revisions_to_epub, export_review_flags
from .validator import validate_epub


def _default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 4) - 2))


@click.group()
@click.version_option(version=__version__)
def main() -> None:
    """Offline-first local PDF & photo-to-EPUB3 converter with default local GLM-OCR."""


@main.command("presets")
def cmd_presets() -> None:
    """List available conversion configuration presets."""
    click.echo(json.dumps(list_presets_metadata(), ensure_ascii=False, indent=2))


@main.command("inspect")
@click.argument("pdf_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), default=None, help="Save forensic JSON report.")
@click.option("--no-covers", is_flag=True, help="Do not treat first/last pages as cover/back_cover.")
def cmd_inspect(pdf_path: Path, output: Path | None, no_covers: bool) -> None:
    """Run multi-layer PDF forensics and classify archetype."""
    report = inspect_pdf(pdf_path, sample_metrics_all=True, no_covers=no_covers)
    data = asdict(report)
    if output:
        data["path"] = pdf_path.name
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        click.echo(f"Saved forensic report -> {output.name}")
    click.echo(json.dumps({
        "filename": report.filename,
        "n_pages": report.n_pages,
        "is_mrc_pdf": report.is_mrc_pdf,
        "archetype": report.archetype,
        "layer_summary": report.layer_summary,
        "metadata_issues": report.metadata_issues,
        "stats": report.stats,
    }, ensure_ascii=False, indent=2))


@main.command("preflight")
@click.argument("pdf_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), default=None, help="Save pre-flight JSON report.")
def cmd_preflight(pdf_path: Path, output: Path | None) -> None:
    """Run a fast zero-OCR pre-flight check (routing, bookmarks, bold headings, links, spacing anomalies)."""
    from .preflight import run_preflight_check

    res = run_preflight_check(pdf_path)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        click.echo(f"Saved pre-flight report -> {output.name}")
    click.echo(json.dumps(res, ensure_ascii=False, indent=2))


@main.command("convert")
@click.argument("input_path", type=click.Path(exists=True, dir_okay=True, file_okay=True, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path), help="Output EPUB3 path.")
@click.option("-w", "--work-dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="Cache/intermediate work directory.")
@click.option("--preset", type=click.Choice(list(PRESET_NAMES)), default="auto", show_default=True, help="Configuration preset (explicit flags override preset defaults).")
@click.option("--mode", type=click.Choice(["auto", "reflow", "hybrid", "fxl", "fxl-editorial", "html"]), default=None)
@click.option("--ocr", "ocr_mode", type=click.Choice(["always", "auto", "embedded"]), default=None)
@click.option("--ocr-engine", type=click.Choice(["auto", "glm-ocr", "paddle-vl", "vlm", "classic"]), default=None, help="OCR engine for photo/image folders (auto defaults to GLM-OCR when installed and recommends it when missing).")
@click.option("--non-interactive", is_flag=True, help="Do not prompt interactively when GLM-OCR is recommended under --ocr-engine auto.")
@click.option("--dpi", type=int, default=None)
@click.option("--workers", type=int, default=None, help="Parallel worker count (defaults to CPU count - 2, capped at 8).")
@click.option("--no-cache", is_flag=True, help="Recompute forensics instead of reading cached forensics.json.")
@click.option("--dewarp/--no-dewarp", default=None, help="Enable polynomial baseline straightening for warped book-spine scans.")
@click.option("--bleed-clean", type=click.Choice(["soft", "strong"]), default=None)
@click.option("--no-covers/--with-covers", "no_covers", default=None, help="Do not treat first/last pages as cover/back_cover.")
@click.option("--no-photo-preprocess", is_flag=True, help="Disable OpenCV photo scan cleanup when converting an image folder.")
@click.option("--keep-blank-pages", is_flag=True, help="Keep detected blank pages instead of skipping them when converting an image folder.")
@click.option("--recursive", is_flag=True, help="Discover images recursively inside subdirectories when converting an image folder.")
@click.option("--export-review", type=click.Path(dir_okay=False, path_type=Path), default=None, help="Export low-confidence & historical/cultural OOV review_flags.json after build.")
@click.option("--genre", "genres", multiple=True, help="Genre tag(s) for loading custom dictionaries and tagging review_flags.json.")
@click.option("--tessdata-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=None, help="Path containing osd.traineddata.")
@click.option("--epubcheck-jar", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None, help="Path to epubcheck.jar.")
@click.option("--keep-paths", is_flag=True, help="Store absolute local paths in report.json (redacted to basenames by default).")
def cmd_convert(
    input_path: Path,
    output: Path,
    work_dir: Path | None,
    preset: str,
    mode: str | None,
    ocr_mode: str | None,
    ocr_engine: str | None,
    non_interactive: bool,
    dpi: int | None,
    workers: int | None,
    no_cache: bool,
    dewarp: bool | None,
    bleed_clean: str | None,
    no_covers: bool | None,
    no_photo_preprocess: bool,
    keep_blank_pages: bool,
    recursive: bool,
    export_review: Path | None,
    genres: tuple[str, ...],
    tessdata_dir: Path | None,
    epubcheck_jar: Path | None,
    keep_paths: bool,
) -> None:
    """Convert a PDF or folder of scanned/photographed page images to a validated EPUB3."""
    cfg = resolve_preset_options(
        preset,
        {
            "mode": mode,
            "ocr_mode": ocr_mode,
            "ocr_engine": ocr_engine,
            "dpi": dpi,
            "do_dewarp": dewarp,
            "bleed_strength": bleed_clean,
            "no_covers": no_covers,
            "preprocess_photos": False if no_photo_preprocess else None,
            "skip_blank_pages": False if keep_blank_pages else None,
        },
    )
    wd = work_dir or (output.parent / "_work" / output.stem)
    eff_engine = str(cfg.get("ocr_engine", "auto")).lower()
    if eff_engine == "auto" and input_path.is_dir():
        import sys
        from .vlm_ocr import assess_vlm_recommendation, resolve_default_vlm_engine

        rec = assess_vlm_recommendation(input_kind="image_folder")
        installed_vlm = resolve_default_vlm_engine()
        if rec["recommended"] and installed_vlm is None:
            click.echo(f"\n[Recommendation] {rec['reason']}")
            click.echo(f"  -> {rec['action_hint']}")
            if not non_interactive and sys.stdin.isatty():
                if not click.confirm("Continue anyway with classic CPU OCR (Tesseract + RapidOCR)?", default=True):
                    click.echo("Cancelled. Run `pdf2epub-local setup --include-vlm` to install GLM-OCR Q8_0 (MIT).")
                    raise SystemExit(0)
        elif installed_vlm is not None:
            click.echo(f"  [Auto Engine] Recommended {installed_vlm} detected — using local {installed_vlm} for photographed pages.")

    if input_path.is_dir():
        res = convert_image_folder_to_epub(
            input_path,
            output,
            wd,
            mode=cfg["mode"],
            ocr_mode=cfg["ocr_mode"],
            dpi=cfg["dpi"],
            workers=workers if workers is not None else _default_workers(),
            use_cache=not no_cache,
            preprocess_photos=cfg["preprocess_photos"],
            skip_blank_pages=cfg["skip_blank_pages"],
            photo_bleed_clip=cfg["photo_bleed_clip"],
            no_covers=cfg["no_covers"],
            do_dewarp=cfg["do_dewarp"],
            bleed_strength=cfg["bleed_strength"],
            epubcheck_jar=epubcheck_jar,
            tessdata_dir=tessdata_dir,
            redact_paths=not keep_paths,
            recursive=recursive,
            ocr_engine=eff_engine,
        )
    else:
        if str(cfg.get("mode", "auto")) == "html":
            from .html_export import export_designed_html
            from .spread_split import maybe_split_horizontal_spreads

            sp_h = maybe_split_horizontal_spreads(input_path, wd, use_cache=not no_cache)
            html_out = output if output.suffix.lower() in (".html", ".htm") else output.with_suffix(".html")
            res = export_designed_html(
                Path(sp_h.active_pdf),
                html_out,
                dpi=max(110, min(220, int(cfg.get("dpi", 150)) if int(cfg.get("dpi", 150)) <= 220 else 150)),
            )
            click.echo(json.dumps(res, ensure_ascii=False, indent=2))
            return
        if eff_engine == "auto":
            from .preflight import run_preflight_check

            try:
                pf_quick = run_preflight_check(input_path)
                vrec = pf_quick.get("vlm_recommendation") or {}
                if vrec.get("recommended") and not vrec.get("installed"):
                    click.echo(f"\n[Recommendation] {vrec['reason']}")
                    click.echo(f"  -> {vrec['action_hint']}")
            except Exception as exc:
                record_pipeline_error("cli", "preflight_quick_check_failed", exc, work_dir=wd, level="warn")
        res = run_pipeline(
            input_path,
            output,
            wd,
            mode=cfg["mode"],
            ocr_mode=cfg["ocr_mode"],
            dpi=cfg["dpi"],
            workers=workers if workers is not None else _default_workers(),
            use_cache=not no_cache,
            do_dewarp=cfg["do_dewarp"],
            bleed_strength=cfg["bleed_strength"],
            epubcheck_jar=epubcheck_jar,
            tessdata_dir=tessdata_dir,
            redact_paths=not keep_paths,
            no_covers=cfg["no_covers"],
        )

    if export_review is not None and output.exists():
        rev = export_review_flags(output, export_review, genre_tags=list(genres) or None)
        click.echo(f"  [Review] Exported {rev['total_flags']} flags ({rev['counts_by_category']}) -> {export_review.name}")

    ec = res.get("epubcheck", {})
    if not ec.get("ok") and not ec.get("skipped"):
        raise SystemExit(1)


@main.command("review-export")
@click.argument("epub_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path), help="Output review_flags.json path.")
@click.option("--genre", "genres", multiple=True, help="Genre tag(s) for custom dictionary lookup.")
@click.option("--dict-dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="Custom genre dictionary directory.")
@click.option("--max-flags", type=int, default=500, show_default=True)
@click.option("--sensitivity", type=click.Choice(["balanced", "strict", "relaxed"]), default="balanced", show_default=True, help="Dictionary review sensitivity (default: balanced).")
@click.option("--verify-entities", is_flag=True, help="Opt-in Wikidata CC0 authority verification for recurring historical figures & organizations.")
def cmd_review_export(epub_path: Path, output: Path, genres: tuple[str, ...], dict_dir: Path | None, max_flags: int, sensitivity: str, verify_entities: bool) -> None:
    """Export low-confidence & historical/cultural OOV tokens from an EPUB3 for external LLM/agent review."""
    res = export_review_flags(epub_path, output, genre_tags=list(genres) or None, dict_dir=dict_dir, max_flags=max_flags, sensitivity=sensitivity, verify_entities=verify_entities)
    click.echo(json.dumps({
        "epub": res["epub"],
        "total_flags": res["total_flags"],
        "counts_by_category": res["counts_by_category"],
        "output": output.name,
    }, ensure_ascii=False, indent=2))


@main.command("apply-revisions")
@click.argument("epub_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--flags", "flags_json", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Resolved review_flags.json file.")
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path), help="Output revised EPUB3 path.")
@click.option("--genre", default=None, help="Default genre dictionary to learn verified words into.")
@click.option("--dict-dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="Custom genre dictionary directory.")
def cmd_apply_revisions(epub_path: Path, flags_json: Path, output: Path, genre: str | None, dict_dir: Path | None) -> None:
    """Apply resolved review_flags.json edits back into an EPUB3 and update genre dictionaries."""
    res = apply_revisions_to_epub(epub_path, flags_json, output, dict_dir=dict_dir, default_genre=genre)
    click.echo(json.dumps(res, ensure_ascii=False, indent=2))


@main.command("enrich")
@click.argument("epub_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path), help="Output enriched EPUB3 path.")
@click.option("--isbn", default=None, help="ISBN-10 or ISBN-13 for Open Library / Google Books lookup.")
@click.option("--title", default=None, help="Override book title query.")
@click.option("--author", default=None, help="Override author query.")
@click.option("--no-cover", is_flag=True, help="Skip fetching/embedding cover image.")
@click.option("--overwrite", is_flag=True, help="Overwrite existing title/creator/description fields in OPF.")
def cmd_enrich(
    epub_path: Path,
    output: Path,
    isbn: str | None,
    title: str | None,
    author: str | None,
    no_cover: bool,
    overwrite: bool,
) -> None:
    """Enrich any existing or newly built EPUB3 with Open Library / Google Books metadata, genres, synopsis, and cover."""
    res = enrich_epub_metadata(
        epub_path,
        output,
        isbn=isbn,
        title=title,
        author=author,
        fetch_cover=not no_cover,
        overwrite_existing=overwrite,
    )
    click.echo(json.dumps(res, ensure_ascii=False, indent=2))
    if not res.get("enriched"):
        raise SystemExit(1)


@main.command("validate")
@click.argument("epub_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), default=None)
@click.option("--epubcheck-jar", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None)
def cmd_validate(epub_path: Path, output: Path | None, epubcheck_jar: Path | None) -> None:
    """Validate an EPUB3 file with W3C EPUBCheck."""
    res = validate_epub(epub_path, json_out=output, jar_path=epubcheck_jar)
    click.echo(json.dumps(res, ensure_ascii=False, indent=2))
    if not res.get("ok"):
        raise SystemExit(1)


@main.command("audit")
@click.argument("epub_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), default=None, help="Save audit JSON report.")
@click.option("--max-items", type=int, default=200, show_default=True, help="Maximum flagged entries listed in JSON output.")
def cmd_audit(epub_path: Path, output: Path | None, max_items: int) -> None:
    """Audit an EPUB3 for spaced-letter fragmentation and duplicate-bigram stutter."""
    from .normalize import SpanishNormalizer
    from .recovery import audit_epub_text_quality

    norm = SpanishNormalizer(enable_symspell=False)
    res = audit_epub_text_quality(epub_path, norm, max_items=max_items)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        click.echo(f"Saved text audit report -> {output.name}")
    click.echo(json.dumps(res, ensure_ascii=False, indent=2))
    if not res.get("ok"):
        raise SystemExit(1)


@main.command("setup")
@click.option("--dir", "toolset_dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="Managed toolset directory.")
@click.option("--download-all", is_flag=True, help="Download all missing core ONNX models, tessdata_fast files, and EPUBCheck 5.4.0.")
@click.option("--include-vlm", is_flag=True, help="Also download optional local Vision-LLM weights + llama.cpp CUDA runtime (defaults to GLM-OCR Q8_0, MIT).")
@click.option("--vlm-model", type=click.Choice(["glm-ocr", "paddle-vl", "all"]), default="glm-ocr", show_default=True, help="Which optional VLM model to fetch with --include-vlm.")
@click.option("--asset", "asset_ids", multiple=True, help="Specific asset_id(s) to download.")
@click.option("--source-index", type=int, default=None, help="Pick a specific mirror index (omit for automatic failover).")
@click.option("--import-local", "imports", multiple=True, help="Import local file as ASSET_ID=PATH (validates format & SHA-256).")
@click.option("--allow-alt-hash", is_flag=True, help="Allow compatible ONNX exports whose SHA-256 differs from pinned primary.")
@click.option("--verify", is_flag=True, help="Verify SHA-256 checksums of present pinned assets.")
@click.option("--force", is_flag=True, help="Re-download even if already present.")
@click.option("--log", "show_log", is_flag=True, help="Print recent structured toolset_debug.jsonl entries.")
def cmd_setup(
    toolset_dir: Path | None,
    download_all: bool,
    include_vlm: bool,
    vlm_model: str,
    asset_ids: tuple[str, ...],
    source_index: int | None,
    imports: tuple[str, ...],
    allow_alt_hash: bool,
    verify: bool,
    force: bool,
    show_log: bool,
) -> None:
    """Inspect, import local files, view debug logs, or download the optimal local toolset."""
    from .bootstrap import download_optimal_toolset, import_local_asset, inspect_toolset, read_tool_events

    for spec in imports:
        if "=" not in spec:
            raise click.BadParameter(f"Expected ASSET_ID=PATH, got: {spec}")
        aid, raw_p = spec.split("=", 1)
        try:
            res = import_local_asset(aid.strip(), raw_p.strip(), toolset_dir, allow_alt_hash=allow_alt_hash)
            click.echo(json.dumps(res, ensure_ascii=False, indent=2))
        except Exception as exc:
            click.echo(f"[ERROR] {exc}", err=True)
            raise SystemExit(1)

    if download_all or include_vlm or asset_ids:
        def _cb(evt: dict) -> None:
            pct = evt.get("pct", 0.0)
            click.echo(f"\r  [{evt.get('asset_id')}] {pct:5.1f}%", nl=False)

        res = download_optimal_toolset(
            toolset_dir,
            asset_ids=list(asset_ids) if asset_ids else None,
            force=force,
            source_index=source_index,
            include_vlm=include_vlm,
            vlm_model=vlm_model,
            progress_cb=_cb,
        )
        click.echo("")
        click.echo(json.dumps(res, ensure_ascii=False, indent=2))

    if show_log:
        click.echo(json.dumps(read_tool_events(toolset_dir, limit=120), ensure_ascii=False, indent=2))
        return

    info = inspect_toolset(toolset_dir, verify_hashes=verify)
    click.echo(json.dumps(info, ensure_ascii=False, indent=2))


@main.command("gui")
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="Default output directory for converted EPUBs.")
@click.option("--toolset-dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="Managed toolset directory.")
@click.option("--browser", is_flag=True, help="Open in default web browser instead of native WebView2 window.")
@click.option("--port", type=int, default=0, help="Local loopback port (0 = ephemeral).")
def cmd_gui(output_dir: Path | None, toolset_dir: Path | None, browser: bool, port: int) -> None:
    """Launch the desktop GUI with queue runner, toolset fetcher, updater, and onion-skin viewer."""
    from .gui_app import launch_gui

    launch_gui(output_dir=output_dir, toolset_dir=toolset_dir, browser_only=browser, port=port)


@main.command("wizard")
@click.option("--mode", type=click.Choice(["modify", "install"]), default="modify", show_default=True)
@click.option("--browser", is_flag=True, help="Open in default web browser instead of native WebView2 window.")
def cmd_wizard(mode: str, browser: bool) -> None:
    """Launch the interactive Setup & Tool Selection Wizard (hardware-matched presets)."""
    import webbrowser
    from .wizard_server import WizardState, start_wizard_server

    state = WizardState(mode=mode)
    srv, port = start_wizard_server(state, port=0)
    url = f"http://127.0.0.1:{port}/"
    if browser:
        click.echo(f"pdf2epub-local Setup Wizard running at {url} (Ctrl+C to stop)")
        webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.shutdown()
        return
    try:
        import webview  # type: ignore

        win = webview.create_window("pdf2epub-local Setup Wizard", url=url, width=980, height=700, min_size=(820, 580))
        state._window = win
        state._window_close_cb = lambda: win.destroy()
        webview.start()
    finally:
        srv.shutdown()


@main.command("update")
@click.option("--check", is_flag=True, help="Only check GitHub Releases for a newer version without downloading.")
@click.option("--yes", "-y", is_flag=True, help="Download and stage the update without confirmation prompt.")
def cmd_update(check: bool, yes: bool) -> None:
    """Check for updates on GitHub Releases and apply an in-place upgrade keeping tools and progress."""
    import sys
    from .install_state import load_install_state
    from .updater import check_for_updates, download_and_verify_update, stage_in_place_update

    info = check_for_updates(__version__)
    click.echo(json.dumps({
        "current_version": info["current_version"],
        "latest_version": info["latest_version"],
        "update_available": info["update_available"],
        "asset_name": info["asset_name"],
        "expected_sha256": info["expected_sha256"],
        "release_url": info["release_url"],
    }, ensure_ascii=False, indent=2))
    if check or not info["update_available"]:
        return
    if not getattr(sys, "frozen", False):
        click.echo("Source/pip install detected — run `pip install --upgrade` or pull the latest git tag.")
        return
    if not yes and not click.confirm(f"Download and install v{info['latest_version']} (preserving tools & progress)?", default=True):
        return
    dl = download_and_verify_update(info)
    inst_dir = Path(load_install_state().get("install_dir") or Path(sys.executable).resolve().parent)
    if (Path(sys.executable).resolve().parent / ".portable").exists():
        inst_dir = Path(sys.executable).resolve().parent
    stage_in_place_update(Path(dl["zip_path"]), inst_dir, new_version=info["latest_version"], relaunch=True)
    click.echo(f"Update v{info['latest_version']} staged. Exiting to apply...")
    raise SystemExit(0)


if __name__ == "__main__":
    main()
