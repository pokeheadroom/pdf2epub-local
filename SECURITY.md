# Security Policy

## Local-First / Zero-LLM Design

`pdf2epub-local` processes all documents **100% locally**:

- **No cloud APIs, no telemetry, no remote LLM calls.**
- **No `eval`, `exec`, `pickle`, or `shell=True`** subprocess invocations anywhere in the codebase.
- Subprocess calls pass explicit argument lists to `tesseract` (for OSD/OCR) and `java` / `epubcheck` (for EPUB validation).
- Temporary images created during orientation detection live inside `tempfile.TemporaryDirectory()` and are cleaned up automatically on exit.
- Archive members written into EPUB3 ZIP containers are validated by `_safe_oebps_href()` to reject absolute paths or `..` traversal components.
- All XHTML, OPF, NCX, and NAV text interpolations pass through `html.escape(..., quote=True)`.
- Generated `report.json` files **redact absolute local filesystem paths to basenames by default** (opt out explicitly with `--keep-paths`).

## Handling Untrusted PDFs

PDFium (`pypdfium2`), OpenCV, Pillow, Tesseract, and Java/EPUBCheck parse complex binary formats. When processing untrusted PDFs:

- Keep system dependencies (`tesseract`, `java`, `pypdfium2`, `pillow`, `opencv-python-headless`) updated.
- Run batch conversions under a least-privilege user account or sandbox/container when ingesting files from unknown sources.
- Never commit source PDFs, OCR JSONL caches, forensic dumps, or generated EPUBs to public repositories unless you hold distribution rights.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on this repository rather than opening a public issue containing exploit payloads.

## Pre-Release Audit Checklist

Before publishing a release:
1. Run `python -m unittest discover -s tests -v`.
2. Scan git diff, commit author metadata, source tree, and built `.whl` / `.tar.gz` archives for local paths, usernames, hostnames, emails, tokens, and hardware details.
3. Verify `NOTICE.md` accurately lists third-party licenses (especially `es_50k.txt` under CC BY-SA 4.0 and confirming no AGPL dependencies remain in `pyproject.toml`).
4. Publish `SHA256SUMS.txt` alongside release assets.
