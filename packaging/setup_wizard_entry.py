"""Standalone PyInstaller entry point for pdf2epub-local-Setup-win-x64.exe."""

from __future__ import annotations

import multiprocessing
import os
import shutil
import sys
import threading
import webbrowser
from pathlib import Path


def _configure_frozen_pythonnet_env() -> None:
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return
    dll_name = f"python{sys.version_info.major}{sys.version_info.minor}.dll"
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass))
    exe_dir = Path(sys.executable).resolve().parent
    candidates.extend([exe_dir / "_internal", exe_dir])
    for cand in candidates:
        dll_path = cand / dll_name
        if dll_path.is_file():
            os.environ.setdefault("PYTHONNET_PYDLL", str(dll_path))
            break
    os.environ.setdefault("PYTHONNET_RUNTIME", "netfx")


def _is_webview_init_error(exc: BaseException) -> bool:
    return isinstance(exc, (RuntimeError, ImportError, OSError)) or type(exc).__name__ == "WebViewException"


def _run_uninstall() -> int:
    from pdf2epub_local.install_state import (
        get_data_root,
        load_install_state,
        remove_windows_shortcuts,
        unregister_windows_uninstall,
    )

    state = load_install_state()
    inst_dir = Path(state.get("install_dir") or "")
    data_root = get_data_root()
    remove_data = "--purge-data" in sys.argv[1:]

    if sys.platform == "win32" and "--quiet" not in sys.argv[1:]:
        import ctypes

        msg = (
            f"Uninstall pdf2epub-local from:\n{inst_dir}\n\n"
            f"Your downloaded models, dictionaries, and conversion progress in:\n{data_root}\n"
            "will be KEPT so you can reinstall cleanly later.\n\nProceed with uninstall?"
        )
        res = ctypes.windll.user32.MessageBoxW(0, msg, "Uninstall pdf2epub-local", 0x04 | 0x20)
        if res != 6:  # IDYES
            return 0

    remove_windows_shortcuts()
    unregister_windows_uninstall()
    if inst_dir.is_dir() and (inst_dir / "pdf2epub-local-gui.exe").is_file():
        shutil.rmtree(inst_dir, ignore_errors=True)
    if remove_data and data_root.is_dir():
        shutil.rmtree(data_root, ignore_errors=True)
    return 0


def launch_wizard(*, mode: str = "install", browser_only: bool = False) -> None:
    from pdf2epub_local.wizard_server import WizardState, start_wizard_server

    state = WizardState(mode=mode)
    srv, port = start_wizard_server(state, port=0)
    url = f"http://127.0.0.1:{port}/"
    if browser_only:
        print(f"pdf2epub-local Setup Wizard running at {url}", flush=True)
        webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.shutdown()
        return
    try:
        _configure_frozen_pythonnet_env()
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
        if os.environ.get("PDF2EPUB_NO_BROWSER_FALLBACK") == "1":
            raise
        state._window = None
        state._window_close_cb = lambda: threading.Thread(target=srv.shutdown, daemon=True).start()
        webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
    finally:
        srv.shutdown()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--uninstall" in sys.argv[1:]:
        raise SystemExit(_run_uninstall())
    mode = "modify" if "--modify" in sys.argv[1:] else "install"
    launch_wizard(mode=mode, browser_only="--browser" in sys.argv[1:])
