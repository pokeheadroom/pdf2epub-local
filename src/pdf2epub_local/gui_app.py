"""Native desktop GUI launcher using pywebview (Edge WebView2 on Windows, BSD-3-Clause)."""

from __future__ import annotations

import ctypes
import multiprocessing
import os
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any

from .bootstrap import apply_toolset_env, get_default_toolset_dir
from .diagnostics import record_pipeline_error
from .gui_server import GuiAppState, start_gui_server
from .install_state import get_data_root


def configure_frozen_pythonnet_env() -> dict[str, str]:
    """Pin `PYTHONNET_PYDLL` and `PYTHONNET_RUNTIME` in frozen Windows builds before importing `webview`."""
    if sys.platform == "win32" and getattr(sys, "frozen", False):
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
    return {
        "PYTHONNET_PYDLL": os.environ.get("PYTHONNET_PYDLL", ""),
        "PYTHONNET_RUNTIME": os.environ.get("PYTHONNET_RUNTIME", ""),
    }


def log_webview_init_failure(
    component: str,
    exc: BaseException,
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record a path-redacted diagnostic entry when embedded WebView2/pythonnet initialization fails."""
    details: dict[str, Any] = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "frozen": bool(getattr(sys, "frozen", False)),
        "meipass": str(getattr(sys, "_MEIPASS", "") or ""),
        "cwd": os.getcwd(),
        "pythonnet_pydll": os.environ.get("PYTHONNET_PYDLL", ""),
        "pythonnet_runtime": os.environ.get("PYTHONNET_RUNTIME", ""),
    }
    if extra:
        details.update(extra)
    return record_pipeline_error(
        component,
        "webview_init_failed",
        exc,
        data_root=get_data_root(),
        level="error",
        include_traceback=True,
        extra=details,
    )


def notify_browser_fallback_async(url: str) -> None:
    """Show a non-blocking notice on frozen Windows builds when falling back to the default browser."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return
    if os.environ.get("PDF2EPUB_NO_FALLBACK_DIALOG") == "1":
        return

    def _show() -> None:
        try:
            ctypes.windll.user32.MessageBoxW(
                0,
                "The embedded desktop window (WebView2 / pythonnet) failed to initialize.\n\n"
                f"pdf2epub-local opened in your default web browser instead:\n{url}\n\n"
                "Details were saved to logs\\pipeline_errors.jsonl.",
                "pdf2epub-local — Browser Fallback",
                0x40,
            )
        except Exception:
            pass

    threading.Thread(target=_show, daemon=True).start()


def _is_webview_init_error(exc: BaseException) -> bool:
    return isinstance(exc, (RuntimeError, ImportError, OSError)) or type(exc).__name__ == "WebViewException"


class _NativeDialogApi:
    def __init__(self) -> None:
        self._window = None

    def attach(self, win) -> None:
        self._window = win

    def pick_files(self) -> list[str]:
        import webview  # type: ignore

        if self._window is None:
            return []
        res = self._window.create_file_dialog(
            webview.FileDialog.OPEN if hasattr(webview, "FileDialog") else webview.OPEN_DIALOG,
            allow_multiple=True,
            file_types=("PDF Documents (*.pdf)", "All files (*.*)"),
        )
        return list(res) if res else []

    def pick_folder(self) -> str:
        import webview  # type: ignore

        if self._window is None:
            return ""
        res = self._window.create_file_dialog(
            webview.FileDialog.FOLDER if hasattr(webview, "FileDialog") else webview.FOLDER_DIALOG,
            allow_multiple=False,
        )
        return str(res[0]) if res else ""

    def pick_output_dir(self) -> str:
        return self.pick_folder()

    def pick_epub(self) -> str:
        import webview  # type: ignore

        if self._window is None:
            return ""
        res = self._window.create_file_dialog(
            webview.FileDialog.OPEN if hasattr(webview, "FileDialog") else webview.OPEN_DIALOG,
            allow_multiple=False,
            file_types=("EPUB Archives (*.epub)", "All files (*.*)"),
        )
        return str(res[0]) if res else ""

    def pick_asset_file(self, exts: list[str] | None = None) -> str:
        import webview  # type: ignore

        if self._window is None:
            return ""
        if exts:
            pats = ";".join(f"*{e}" for e in exts)
            ftypes = (f"Toolset Files ({pats})", "All files (*.*)")
        else:
            ftypes = ("All files (*.*)",)
        res = self._window.create_file_dialog(
            webview.FileDialog.OPEN if hasattr(webview, "FileDialog") else webview.OPEN_DIALOG,
            allow_multiple=False,
            file_types=ftypes,
        )
        return str(res[0]) if res else ""


def launch_gui(
    *,
    output_dir: Path | None = None,
    toolset_dir: Path | None = None,
    browser_only: bool = False,
    port: int = 0,
) -> None:
    """Start the local loopback server and open either native WebView2 window or browser tab."""
    multiprocessing.freeze_support()
    td = toolset_dir or get_default_toolset_dir()
    apply_toolset_env(td)
    state = GuiAppState(output_dir=output_dir, toolset_dir=td)
    native_api = _NativeDialogApi() if not browser_only else None
    srv, actual_port = start_gui_server(state, port=port, native_api=native_api)
    url = f"http://127.0.0.1:{actual_port}/"

    if browser_only:
        print(f"pdf2epub-local GUI running at {url} (Ctrl+C to stop)", flush=True)
        webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.shutdown()
        return

    try:
        configure_frozen_pythonnet_env()
        import webview  # type: ignore

        win = webview.create_window(
            "pdf2epub-local — Offline-First PDF & Photo to EPUB3",
            url=url,
            width=1360,
            height=880,
            min_size=(960, 640),
            text_select=True,
        )
        assert native_api is not None
        native_api.attach(win)
        state._on_restart_requested = lambda: win.destroy()
        webview.start(gui="edgechromium" if sys.platform == "win32" else None)
    except Exception as exc:
        if not _is_webview_init_error(exc):
            raise
        log_webview_init_failure("gui", exc, extra={"url": url})
        if os.environ.get("PDF2EPUB_NO_BROWSER_FALLBACK") == "1":
            raise
        if native_api is not None:
            native_api.attach(None)
        state._on_restart_requested = lambda: threading.Thread(target=srv.shutdown, daemon=True).start()
        webbrowser.open(url)
        notify_browser_fallback_async(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
    finally:
        srv.shutdown()


def main() -> None:
    multiprocessing.freeze_support()
    launch_gui()


if __name__ == "__main__":
    main()
