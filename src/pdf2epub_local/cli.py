"""CLI entry point for pdf2epub-local (zero-LLM PDF/scan-to-EPUB3 converter)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import click

from .forensics import inspect_pdf
from .pipeline import run_pipeline
from .validator import validate_epub


def _default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 4) - 2))


@click.group()
def main() -> None:
    """Zero-LLM local PDF/scan-to-EPUB3 converter."""


@main.command("inspect")
@click.argument("pdf_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), default=None, help="Save forensic JSON report.")
def cmd_inspect(pdf_path: Path, output: Path | None) -> None:
    """Run multi-layer PDF forensics and classify archetype."""
    report = inspect_pdf(pdf_path, sample_metrics_all=True)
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
@click.argument("pdf_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path), help="Output EPUB3 path.")
@click.option("-w", "--work-dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="Cache/intermediate work directory.")
@click.option("--mode", type=click.Choice(["auto", "reflow", "hybrid", "fxl"]), default="auto", show_default=True)
@click.option("--ocr", "ocr_mode", type=click.Choice(["always", "auto", "embedded"]), default="always", show_default=True)
@click.option("--dpi", type=int, default=280, show_default=True)
@click.option("--workers", type=int, default=None, help="Parallel worker count (defaults to CPU count - 2, capped at 8).")
@click.option("--no-cache", is_flag=True, help="Recompute forensics instead of reading cached forensics.json.")
@click.option("--dewarp", is_flag=True, help="Enable polynomial baseline straightening for warped book-spine scans.")
@click.option("--bleed-clean", type=click.Choice(["soft", "strong"]), default="soft", show_default=True)
@click.option("--tessdata-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=None, help="Path containing osd.traineddata.")
@click.option("--epubcheck-jar", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None, help="Path to epubcheck.jar.")
@click.option("--keep-paths", is_flag=True, help="Store absolute local paths in report.json (redacted to basenames by default).")
def cmd_convert(
    pdf_path: Path,
    output: Path,
    work_dir: Path | None,
    mode: str,
    ocr_mode: str,
    dpi: int,
    workers: int | None,
    no_cache: bool,
    dewarp: bool,
    bleed_clean: str,
    tessdata_dir: Path | None,
    epubcheck_jar: Path | None,
    keep_paths: bool,
) -> None:
    """Convert a PDF (scanned or born-digital) to a validated EPUB3 without LLM AI."""
    wd = work_dir or (output.parent / "_work" / output.stem)
    res = run_pipeline(
        pdf_path,
        output,
        wd,
        mode=mode,
        ocr_mode=ocr_mode,
        dpi=dpi,
        workers=workers if workers is not None else _default_workers(),
        use_cache=not no_cache,
        do_dewarp=dewarp,
        bleed_strength=bleed_clean,
        epubcheck_jar=epubcheck_jar,
        tessdata_dir=tessdata_dir,
        redact_paths=not keep_paths,
    )
    ec = res.get("epubcheck", {})
    if not ec.get("ok") and not ec.get("skipped"):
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
@click.option("--download-all", is_flag=True, help="Download all missing optimal ONNX models, tessdata_fast files, and EPUBCheck 5.4.0.")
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

    if download_all or asset_ids:
        def _cb(evt: dict) -> None:
            pct = evt.get("pct", 0.0)
            click.echo(f"\r  [{evt.get('asset_id')}] {pct:5.1f}%", nl=False)

        res = download_optimal_toolset(
            toolset_dir,
            asset_ids=list(asset_ids) if asset_ids else None,
            force=force,
            source_index=source_index,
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
    """Launch the desktop GUI with queue runner, toolset fetcher, and onion-skin viewer."""
    from .gui_app import launch_gui

    launch_gui(output_dir=output_dir, toolset_dir=toolset_dir, browser_only=browser, port=port)


if __name__ == "__main__":
    main()
