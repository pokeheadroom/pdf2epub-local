"""Native desktop GUI launcher using pywebview (Edge WebView2 on Windows, BSD-3-Clause)."""

from __future__ import annotations

import multiprocessing
import os
import sys
import webbrowser
from pathlib import Path

from .bootstrap import apply_toolset_env, get_default_toolset_dir
from .gui_server import GuiAppState, start_gui_server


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
    finally:
        srv.shutdown()


def main() -> None:
    multiprocessing.freeze_support()
    launch_gui()


if __name__ == "__main__":
    main()
