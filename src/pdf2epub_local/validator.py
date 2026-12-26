"""Portable W3C EPUBCheck wrapper and structured QA audit.

Discovers `epubcheck.jar` cleanly without hardcoded machine paths:
1. Explicit `jar_path` argument / `--epubcheck-jar` CLI flag
2. `EPUBCHECK_JAR` environment variable
3. `epubcheck` executable on `PATH`
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .diagnostics import hidden_subprocess_kwargs


def discover_epubcheck(explicit_jar: Path | None = None) -> tuple[str, Path | str] | None:
    """Return `("jar", Path)` or `("cli", exe_path)` when EPUBCheck is available."""
    if explicit_jar and Path(explicit_jar).is_file():
        return ("jar", Path(explicit_jar))
    env_jar = os.environ.get("EPUBCHECK_JAR")
    if env_jar and Path(env_jar).is_file():
        return ("jar", Path(env_jar))
    try:
        from .bootstrap import _find_epubcheck_jar, get_default_toolset_dir

        managed = _find_epubcheck_jar(get_default_toolset_dir())
        if managed is not None:
            return ("jar", managed)
    except Exception:
        pass
    cli = shutil.which("epubcheck")
    if cli:
        return ("cli", cli)
    return None


def validate_epub(
    epub_path: Path,
    json_out: Path | None = None,
    jar_path: Path | None = None,
) -> dict[str, Any]:
    found = discover_epubcheck(jar_path)
    if found is None:
        try:
            from .bootstrap import record_tool_event

            record_tool_event("epubcheck_5_4_0", "warn", "runtime_missing", "EPUBCheck JAR/CLI not found")
        except Exception:
            pass
        return {
            "ok": False,
            "skipped": True,
            "error": (
                "EPUBCheck not found. Set EPUBCHECK_JAR=/path/to/epubcheck.jar, "
                "pass --epubcheck-jar, or add `epubcheck` to PATH."
            ),
        }
    kind, target = found
    tmp_json = json_out or epub_path.with_suffix(".epubcheck.json")
    if kind == "jar":
        cmd = ["java", "-jar", str(target), str(epub_path), "--json", str(tmp_json)]
    else:
        cmd = [str(target), str(epub_path), "--json", str(tmp_json)]

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        **hidden_subprocess_kwargs(),
    )
    report: dict[str, Any] = {}
    if tmp_json.exists():
        try:
            report = json.loads(tmp_json.read_text(encoding="utf-8"))
        except Exception as e:
            report = {"parse_error": str(e)}
    checker = report.get("checker", {})
    n_fatal = int(checker.get("nFatal", 0))
    n_error = int(checker.get("nError", 0))
    n_warn = int(checker.get("nWarning", 0))
    msgs = report.get("messages", [])
    return {
        "ok": proc.returncode == 0 and n_fatal == 0 and n_error == 0,
        "returncode": proc.returncode,
        "fatal": n_fatal,
        "errors": n_error,
        "warnings": n_warn,
        "epubcheck_version": checker.get("checkerVersion", ""),
        "sample_messages": [
            {
                "severity": m.get("severity"),
                "id": m.get("ID"),
                "message": m.get("message"),
                "locations": m.get("locations", [])[:2],
            }
            for m in msgs[:20]
        ],
        "json_report": tmp_json.name,
    }
