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


def _launch_inapp_wizard(mode: str = "modify") -> int:
    import os
    import threading
    import webbrowser
    from pdf2epub_local.gui_app import (
        _is_webview_init_error,
        configure_frozen_pythonnet_env,
        log_webview_init_failure,
        notify_browser_fallback_async,
    )
    from pdf2epub_local.wizard_server import WizardState, start_wizard_server

    state = WizardState(mode=mode)
    srv, port = start_wizard_server(state, port=0)
    url = f"http://127.0.0.1:{port}/"
    try:
        configure_frozen_pythonnet_env()
        import webview  # type: ignore

        win = webview.create_window(
            "pdf2epub-local Setup Wizard",
            url=url,
            width=980,
            height=700,
            min_size=(820, 580),
            text_select=True,
        )
        state._window = win
        state._window_close_cb = lambda: win.destroy()
        webview.start(gui="edgechromium" if sys.platform == "win32" else None)
    except Exception as exc:
        if not _is_webview_init_error(exc):
            raise
        log_webview_init_failure("wizard", exc, extra={"url": url, "mode": mode})
        if os.environ.get("PDF2EPUB_NO_BROWSER_FALLBACK") == "1":
            raise
        state._window = None
        state._window_close_cb = lambda: threading.Thread(target=srv.shutdown, daemon=True).start()
        webbrowser.open(url)
        notify_browser_fallback_async(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
    finally:
        srv.shutdown()
    return 0


def _run_uninstall() -> int:
    import ctypes
    import shutil
    from pdf2epub_local.install_state import (
        get_data_root,
        load_install_state,
        remove_windows_shortcuts,
        unregister_windows_uninstall,
    )

    state = load_install_state()
    inst_dir = Path(state.get("install_dir") or Path(sys.executable).resolve().parent)
    data_root = get_data_root()
    if sys.platform == "win32" and "--quiet" not in sys.argv[1:]:
        msg = (
            f"Uninstall pdf2epub-local from:\n{inst_dir}\n\n"
            f"Your downloaded tools, dictionaries, and conversion progress in:\n{data_root}\n"
            "will be preserved.\n\nContinue?"
        )
        if ctypes.windll.user32.MessageBoxW(0, msg, "Uninstall pdf2epub-local", 0x04 | 0x20) != 6:
            return 0
    remove_windows_shortcuts()
    unregister_windows_uninstall()
    # Schedule self-directory removal after process exits on Windows
    if sys.platform == "win32" and inst_dir.is_dir():
        import subprocess
        ps = f"Start-Sleep -Seconds 2; Remove-Item -LiteralPath '{str(inst_dir).replace(chr(39), chr(39)*2)}' -Recurse -Force -ErrorAction SilentlyContinue"
        subprocess.Popen(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps], close_fds=True)
    return 0


def _record_post_update(new_ver: str) -> None:
    from pdf2epub_local.diagnostics import record_pipeline_error
    from pdf2epub_local.install_state import get_data_root, load_install_state, save_install_state
    from pdf2epub_local.updater import cleanup_old_updates

    st = load_install_state()
    st["installed_version"] = new_ver
    st["wizard_completed"] = True
    hist = list(st.get("history") or [])
    hist.append({"version": new_ver, "event": "in_place_update"})
    st["history"] = hist[-20:]
    save_install_state(st)
    try:
        cleanup_old_updates(keep_latest_zips=1)
    except Exception as exc:
        record_pipeline_error(
            "updater",
            "cleanup_old_updates_failed",
            exc,
            data_root=get_data_root(),
            level="warn",
        )


if __name__ == "__main__":
    from pathlib import Path

    multiprocessing.freeze_support()
    args = sys.argv[1:]
    if "--setup-download-all" in args:
        raise SystemExit(_run_headless_setup())
    if "--uninstall" in args:
        raise SystemExit(_run_uninstall())
    if "--wizard" in args:
        raise SystemExit(_launch_inapp_wizard(mode="modify"))
    if "--post-update" in args:
        idx = args.index("--post-update")
        if idx + 1 < len(args):
            _record_post_update(args[idx + 1])
    from pdf2epub_local.gui_app import main

    main()
