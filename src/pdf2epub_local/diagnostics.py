"""Systemic runtime diagnostics, path redaction, and deterministic cache fingerprinting."""

from __future__ import annotations

import contextvars
import datetime as _dt
import hashlib
import json
import os
import re
import sys
import threading
import traceback as _tb
from pathlib import Path
from typing import Any

CACHE_SCHEMA_VERSION = "2.11.0"
_MAX_LOG_BYTES = 1_048_576
_LOG_LOCK = threading.Lock()

_ACTIVE_ERROR_LOG_DIR: contextvars.ContextVar[Path | None] = contextvars.ContextVar(
    "pdf2epub_active_error_log_dir", default=None
)

# Redact Windows drive paths (backslash or forward slash), UNC paths, and POSIX user/tmp paths.
_WIN_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s\"'<>|,;)\]]+",
)
_UNC_PATH_RE = re.compile(r"\\\\[A-Za-z0-9_.-]+\\[A-Za-z0-9_.$ -]+[^\s\"'<>|,;)\]]*")
_POSIX_ABS_RE = re.compile(
    r"(?<![A-Za-z0-9_:/])/(?:home|Users|tmp|var|opt|mnt|media|root|private)/[^\s\"'<>|,;)\]]+"
)


def _basename_from_match(raw: str) -> str:
    cleaned = raw.rstrip(".,;:)")
    suffix = raw[len(cleaned) :]
    parts = re.split(r"[\\/]+", cleaned)
    base = next((p for p in reversed(parts) if p), "")
    return f"<redacted>/{base}{suffix}" if base else f"<redacted>{suffix}"


def redact_local_paths(text: str) -> str:
    """Redact Windows (`\\` or `/`) and POSIX (`/`) absolute local paths from logs and JSON."""
    if not text:
        return text
    out = _UNC_PATH_RE.sub(lambda m: _basename_from_match(m.group(0)), text)
    out = _WIN_PATH_RE.sub(lambda m: _basename_from_match(m.group(0)), out)
    out = _POSIX_ABS_RE.sub(lambda m: _basename_from_match(m.group(0)), out)
    return out



def redact_obj_paths(obj: Any) -> Any:
    """Recursively redact local paths in JSON-serializable structures."""
    if isinstance(obj, str):
        return redact_local_paths(obj)
    if isinstance(obj, list):
        return [redact_obj_paths(x) for x in obj]
    if isinstance(obj, tuple):
        return [redact_obj_paths(x) for x in obj]
    if isinstance(obj, dict):
        return {k: redact_obj_paths(v) for k, v in obj.items()}
    return obj


def set_active_error_log_dir(log_dir: Path | None) -> contextvars.Token[Path | None]:
    """Bind the active run's `logs/` directory for `record_pipeline_error`."""
    return _ACTIVE_ERROR_LOG_DIR.set(Path(log_dir) if log_dir is not None else None)


def reset_active_error_log_dir(token: contextvars.Token[Path | None]) -> None:
    """Restore the previous active error log directory."""
    _ACTIVE_ERROR_LOG_DIR.reset(token)


def resolve_error_log_path(
    *,
    work_dir: Path | None = None,
    data_root: Path | None = None,
) -> Path:
    """Resolve `logs/pipeline_errors.jsonl` target for the current context."""
    if work_dir is not None:
        return Path(work_dir) / "logs" / "pipeline_errors.jsonl"
    if data_root is not None:
        return Path(data_root) / "logs" / "pipeline_errors.jsonl"
    active = _ACTIVE_ERROR_LOG_DIR.get()
    if active is not None:
        return active / "pipeline_errors.jsonl"
    local_app = os.environ.get("PDF2EPUB_DATA_DIR") or os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "pdf2epub-local" / "logs" / "pipeline_errors.jsonl"
    return Path.cwd() / "logs" / "pipeline_errors.jsonl"


def record_pipeline_error(
    component: str,
    action: str,
    error: BaseException | str,
    *,
    work_dir: Path | None = None,
    data_root: Path | None = None,
    level: str = "warn",
    include_traceback: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a structured, path-redacted diagnostic record to `logs/pipeline_errors.jsonl`."""
    err_type = type(error).__name__ if isinstance(error, BaseException) else ""
    err_msg = redact_local_paths(str(error))
    entry: dict[str, Any] = {
        "ts": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "component": str(component),
        "level": str(level).lower(),
        "action": str(action),
        "error": err_msg,
    }
    if err_type:
        entry["error_type"] = err_type
    if include_traceback:
        tb_raw = _tb.format_exc()
        if tb_raw and "NoneType: None" not in tb_raw:
            entry["traceback"] = redact_local_paths(tb_raw)[-4000:]
    if extra:
        entry["extra"] = redact_obj_paths(extra)

    log_path = resolve_error_log_path(work_dir=work_dir, data_root=data_root)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with _LOG_LOCK:
            if log_path.exists() and log_path.stat().st_size > _MAX_LOG_BYTES:
                rot = log_path.with_suffix(".jsonl.1")
                rot.unlink(missing_ok=True)
                log_path.replace(rot)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as io_exc:
        sys.stderr.write(f"[diagnostics] failed writing {log_path.name}: {io_exc}\n")
    return entry


def build_cache_fingerprint(
    *,
    engine_name: str,
    model_version: str = "",
    dpi: int = 0,
    preprocessing_flags: dict[str, Any] | None = None,
    pdf_path: Path | None = None,
    schema_version: str = CACHE_SCHEMA_VERSION,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic cache metadata dictionary with SHA-256 `fingerprint`."""
    payload: dict[str, Any] = {
        "cache_schema_ver": str(schema_version),
        "engine_name": str(engine_name).strip().lower(),
        "model_version": str(model_version).strip(),
        "dpi": int(dpi),
        "preprocessing_flags": dict(sorted((preprocessing_flags or {}).items())),
    }
    if pdf_path is not None:
        try:
            st = Path(pdf_path).stat()
            payload["input_size"] = int(st.st_size)
            payload["input_mtime_ns"] = int(st.st_mtime_ns)
        except OSError:
            payload["input_size"] = -1
            payload["input_mtime_ns"] = -1
    if extra:
        for k in sorted(extra):
            payload[k] = extra[k]
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    payload["fingerprint"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
    return payload


def validate_or_reset_cache(
    cache_path: Path,
    cur_fp: dict[str, Any],
    *,
    use_cache: bool = True,
    component: str = "cache",
) -> bool:
    """Validate `cache_path.with_suffix('.meta.json')` against `cur_fp`.

    Returns True if existing cache is valid and reusable, False if invalidated/fresh.
    Always writes the fresh `.meta.json` atomically so subsequent runs match deterministically.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = cache_path.with_suffix(".meta.json")
    had_cache = cache_path.exists()
    cache_valid = False
    reason = ""

    if not use_cache:
        reason = "use_cache_false"
    elif had_cache and meta_path.exists():
        try:
            saved_fp = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(saved_fp, dict) and saved_fp.get("fingerprint") == cur_fp.get("fingerprint") and saved_fp.get("cache_schema_ver") == cur_fp.get("cache_schema_ver"):
                cache_valid = True
            else:
                old_eng = saved_fp.get("engine_name") if isinstance(saved_fp, dict) else None
                old_dpi = saved_fp.get("dpi") if isinstance(saved_fp, dict) else None
                old_ver = saved_fp.get("cache_schema_ver") if isinstance(saved_fp, dict) else None
                reason = (
                    f"fingerprint_mismatch (old={old_eng}/{old_dpi}/{old_ver} "
                    f"-> new={cur_fp.get('engine_name')}/{cur_fp.get('dpi')}/{cur_fp.get('cache_schema_ver')})"
                )
        except (OSError, ValueError, TypeError) as exc:
            reason = f"meta_read_error: {exc}"
    elif had_cache:
        reason = "missing_meta_json"

    if had_cache and not cache_valid:
        try:
            cache_path.unlink()
        except OSError as exc:
            record_pipeline_error(component, "cache_unlink_failed", exc, level="warn", extra={"cache": cache_path.name})
        record_pipeline_error(
            component,
            "cache_invalidated",
            reason or "stale_cache",
            level="info",
            extra={"cache": cache_path.name, "fingerprint": cur_fp.get("fingerprint")},
        )

    try:
        meta_path.write_text(json.dumps(cur_fp, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        record_pipeline_error(component, "cache_meta_write_failed", exc, level="warn", extra={"cache": meta_path.name})
    return cache_valid


def load_jsonl_cache_records(
    cache_path: Path,
    key_field: str,
    *,
    component: str = "cache",
) -> dict[int, dict[str, Any]]:
    """Load integer-keyed records from JSONL cache, logging malformed lines instead of hiding them."""
    out: dict[int, dict[str, Any]] = {}
    if not cache_path.exists():
        return out

    try:
        raw_lines = cache_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        record_pipeline_error(component, "cache_read_failed", exc, level="warn", extra={"cache": cache_path.name})
        return out

    bad_lines = 0
    for raw in raw_lines:
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
            out[int(rec[key_field])] = rec
        except (ValueError, KeyError, TypeError) as exc:
            bad_lines += 1
            if bad_lines <= 3:
                record_pipeline_error(
                    component,
                    "cache_corrupt_line",
                    exc,
                    level="warn",
                    extra={"cache": cache_path.name},
                )
    return out


_PYTESS_SILENT_PATCHED = False


def hidden_subprocess_kwargs() -> dict[str, Any]:
    """Return Windows subprocess kwargs that suppress console/terminal window flashes.

    On Windows 11 / Windows Terminal, `STARTUPINFO(SW_HIDE)` alone can still spawn
    a transient console host unless `CREATE_NO_WINDOW` (`0x08000000`) is also set.
    """
    if sys.platform != "win32":
        return {}
    import subprocess as _sp

    kwargs: dict[str, Any] = {
        "creationflags": int(getattr(_sp, "CREATE_NO_WINDOW", 0x08000000)),
    }
    if hasattr(_sp, "STARTUPINFO"):
        si = _sp.STARTUPINFO()
        si.dwFlags |= _sp.STARTF_USESHOWWINDOW
        si.wShowWindow = _sp.SW_HIDE
        kwargs["startupinfo"] = si
    return kwargs


def install_silent_pytesseract() -> None:
    """Ensure `pytesseract` passes `CREATE_NO_WINDOW` on Windows in every process/worker."""
    global _PYTESS_SILENT_PATCHED
    if _PYTESS_SILENT_PATCHED or sys.platform != "win32":
        return
    try:
        import subprocess as _sp
        import pytesseract as _pt

        orig_fn = getattr(_pt.pytesseract, "subprocess_args", None)
        if not callable(orig_fn) or getattr(orig_fn, "_pdf2epub_silent", False):
            _PYTESS_SILENT_PATCHED = True
            return

        no_win = int(getattr(_sp, "CREATE_NO_WINDOW", 0x08000000))

        def _silent_subprocess_args(include_stdout: bool = True) -> dict[str, Any]:
            kw = orig_fn(include_stdout=include_stdout)
            kw["creationflags"] = int(kw.get("creationflags", 0) or 0) | no_win
            if hasattr(_sp, "STARTUPINFO"):
                si = kw.get("startupinfo") or _sp.STARTUPINFO()
                si.dwFlags |= _sp.STARTF_USESHOWWINDOW
                si.wShowWindow = _sp.SW_HIDE
                kw["startupinfo"] = si
            return kw

        _silent_subprocess_args._pdf2epub_silent = True  # type: ignore[attr-defined]
        _pt.pytesseract.subprocess_args = _silent_subprocess_args
        _PYTESS_SILENT_PATCHED = True
    except Exception:
        # Never fail module import if pytesseract is absent in minimal installs.
        return
