"""PyInstaller entry point for pdf2epub-local-gui.exe."""

from __future__ import annotations

import multiprocessing

from pdf2epub_local.gui_app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
