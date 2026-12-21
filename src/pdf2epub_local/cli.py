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


if __name__ == "__main__":
    main()
