# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the lightweight standalone pdf2epub-local Setup Wizard (--onefile).

Excludes NumPy/OpenCV/SciPy/PDFium/ONNX/GGUF completely so the bootstrapper installer
stays compact, starts instantaneously, and downloads only what the user selects.
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

root = Path(SPECPATH).resolve().parent
src_dir = root / "src"

datas = [
    (str(src_dir / "pdf2epub_local" / "gui_static" / "wizard.html"), "pdf2epub_local/gui_static"),
    (str(src_dir / "pdf2epub_local" / "gui_static" / "wizard.css"), "pdf2epub_local/gui_static"),
    (str(src_dir / "pdf2epub_local" / "gui_static" / "wizard.js"), "pdf2epub_local/gui_static"),
    (str(src_dir / "pdf2epub_local" / "gui_static" / "favicon.svg"), "pdf2epub_local/gui_static"),
    (str(root / "packaging" / "assets" / "pdf2epub-local.ico"), "."),
]

hiddenimports = [
    "pdf2epub_local.install_state",
    "pdf2epub_local.updater",
    "pdf2epub_local.bootstrap",
    "pdf2epub_local.wizard_server",
    "clr",
    "webview",
    "webview.platforms.edgechromium",
    "webview.platforms.winforms",
]

for opt_pkg in ("webview", "clr_loader", "pythonnet"):
    try:
        datas += collect_data_files(opt_pkg)
    except Exception:
        pass
    try:
        hiddenimports += collect_submodules(opt_pkg)
    except Exception:
        pass

a = Analysis(
    [str(root / "packaging" / "setup_wizard_entry.py")],
    pathex=[str(src_dir)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "numpy", "cv2", "scipy", "skimage", "PIL", "onnxruntime",
        "rapidocr", "rapid_layout", "pypdfium2", "pdfminer", "lxml",
        "bs4", "torch", "tensorflow", "matplotlib", "pytest", "IPython", "jupyter",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="pdf2epub-local-Setup-win-x64",
    icon=str(root / "packaging" / "assets" / "pdf2epub-local.ico"),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
