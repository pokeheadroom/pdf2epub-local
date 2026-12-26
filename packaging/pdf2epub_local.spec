# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for portable pdf2epub-local Windows GUI executable.

Zero ONNX weights, zero copyrighted books, and zero machine-specific paths are bundled.
Users fetch optional ONNX models, tessdata_fast, and EPUBCheck 5.4.0 via the GUI's
"Toolset & Models" tab or `pdf2epub-local setup --download-all`.
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

root = Path(SPECPATH).resolve().parent
src_dir = root / "src"

datas = [
    (str(src_dir / "pdf2epub_local" / "data" / "es_50k.txt"), "pdf2epub_local/data"),
    (str(src_dir / "pdf2epub_local" / "gui_static"), "pdf2epub_local/gui_static"),
]

hiddenimports = [
    "pdf2epub_local.cli",
    "pdf2epub_local.gui_app",
    "pdf2epub_local.gui_server",
    "pdf2epub_local.bootstrap",
    "pdf2epub_local.diagnostics",
    "pdf2epub_local.install_state",
    "pdf2epub_local.updater",
    "pdf2epub_local.wizard_server",
    "pdf2epub_local.pipeline",
    "pdf2epub_local.image_folder",
    "pdf2epub_local.vlm_ocr",
    "pdf2epub_local.presets",
    "pdf2epub_local.revisions",
    "pdf2epub_local.metadata_enrich",
    "pdf2epub_local.preflight",
    "pdf2epub_local.layout_onnx",
    "pdf2epub_local.spread_split",
    "pdf2epub_local.design_style",
    "pdf2epub_local.complexity",
    "pdf2epub_local.html_export",
    "pdf2epub_local.recovery",
    "pdf2epub_local.layer_check",
    "webview",
    "webview.platforms.edgechromium",
    "webview.platforms.winforms",
]

for opt_pkg in ("pypdfium2", "pypdfium2_raw", "pdfminer", "symspellpy", "webview", "clr_loader", "pythonnet"):
    try:
        datas += collect_data_files(opt_pkg)
    except Exception:
        pass
    try:
        hiddenimports += collect_submodules(opt_pkg)
    except Exception:
        pass

# Include rapid_layout / rapidocr / pdf_inspector code & configs (EXCLUDE *.onnx weights!)
for opt_pkg in ("pdf_inspector", "rapid_layout", "rapidocr", "onnxruntime"):
    try:
        for src_p, dst_p in collect_data_files(opt_pkg):
            if src_p.lower().endswith(".onnx"):
                continue
            datas.append((src_p, dst_p))
    except Exception:
        pass
    try:
        hiddenimports += collect_submodules(opt_pkg)
    except Exception:
        pass

# Strip duplicate onnx entries from datas defensively
datas = [(s, d) for (s, d) in datas if not s.lower().endswith(".onnx")]

a = Analysis(
    [str(root / "packaging" / "gui_entry.py")],
    pathex=[str(src_dir)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "tensorflow", "matplotlib", "pytest", "IPython", "jupyter"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="pdf2epub-local-gui",
    icon=str(root / "packaging" / "assets" / "pdf2epub-local.ico"),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="pdf2epub-local-win-x64",
)
