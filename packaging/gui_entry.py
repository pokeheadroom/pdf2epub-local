"""PyInstaller entry point for pdf2epub-local-gui.exe."""

from __future__ import annotations

import ctypes
import multiprocessing
import sys


def _attach_parent_console_if_needed() -> None:
    """Attach to the caller's cmd/PowerShell console when running headless flags in a windowed exe."""
    if sys.platform != "win32" or (sys.stdout is not None and sys.stderr is not None):
        return
    try:
        if ctypes.windll.kernel32.AttachConsole(-1):
            if sys.stdout is None:
                sys.stdout = open("CONOUT$", "w", encoding="utf-8", errors="replace", buffering=1)
            if sys.stderr is None:
                sys.stderr = open("CONOUT$", "w", encoding="utf-8", errors="replace", buffering=1)
    except Exception:
        pass


def _run_headless_setup() -> int:
    from pdf2epub_local.bootstrap import (
        download_optimal_toolset,
        get_default_toolset_dir,
        inspect_toolset,
    )

    _attach_parent_console_if_needed()
    td = get_default_toolset_dir()
    out = sys.stdout

    def _log(msg: str) -> None:
        if out is not None:
            try:
                out.write(msg + "\n")
                out.flush()
            except Exception:
                pass

    last_pct: dict[str, int] = {}

    def _cb(evt: dict) -> None:
        aid = str(evt.get("asset_id", ""))
        pct = int(round(float(evt.get("pct", 0.0))))
        if pct >= last_pct.get(aid, -25) + 25 or pct == 100:
            last_pct[aid] = pct
            _log(f"  [{aid}] {pct:3d}% ({evt.get('label', '')})")

    _log(f"Toolset directory: {td}")
    results = download_optimal_toolset(td, progress_cb=_cb)
    for res in results:
        status = res.get("status", "unknown")
        aid = res.get("asset_id", "")
        detail = res.get("detail") or res.get("source") or ""
        _log(f"  - {aid}: {status}" + (f" ({detail})" if detail else ""))

    info = inspect_toolset(td, verify_hashes=True)
    missing = info.get("missing_asset_ids") or []
    hash_bad = [a["asset_id"] for a in info.get("assets", []) if a.get("sha256_ok") is False]
    if missing:
        _log(f"[WARN] Missing assets: {', '.join(missing)}")
    if hash_bad:
        _log(f"[ERROR] SHA-256 mismatch: {', '.join(hash_bad)}")
    if not missing and not hash_bad:
        _log("[OK] All managed optimal toolset assets are present and verified.")
        return 0
    return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--setup-download-all" in sys.argv[1:]:
        raise SystemExit(_run_headless_setup())
    from pdf2epub_local.gui_app import main

    main()
