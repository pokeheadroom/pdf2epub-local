"""Persistent install state, queue history, hardware compatibility probe & Windows integration.

Pure Python standard library module so it can be bundled inside both the full
pdf2epub-local application and the lightweight standalone Setup Wizard executable.
All hardware probes execute strictly locally and are never transmitted or written
into public reports or logs.
"""

from __future__ import annotations

import ctypes
import datetime as _dt
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

APP_NAME = "pdf2epub-local"
APP_UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\pdf2epub-local"

# Logical tool groups shown in the Setup Wizard and matched against hardware capabilities.
TOOL_GROUPS: tuple[dict[str, Any], ...] = (
    {
        "id": "core_onnx",
        "label": "Core Layout & Neural OCR (ONNX)",
        "description": "PP-DocLayoutV3 figure/photo separation + RapidOCR Latin PP-OCRv5 consensus.",
        "size_mb": 142.1,
        "license": "Apache-2.0",
        "asset_ids": [
            "pp_doc_layoutv3",
            "pp_ocrv6_det_small",
            "pp_ocr_cls_mobile",
            "latin_pp_ocrv5_rec_mobile",
        ],
        "requires_gpu": None,
        "recommended_core": True,
    },
    {
        "id": "tessdata",
        "label": "Tesseract Language Models (tessdata_fast)",
        "description": "Spanish (spa), English (eng), and orientation/script detection (osd).",
        "size_mb": 16.2,
        "license": "Apache-2.0",
        "asset_ids": ["tessdata_spa", "tessdata_eng", "tessdata_osd"],
        "requires_gpu": None,
        "recommended_core": True,
    },
    {
        "id": "epubcheck",
        "label": "W3C EPUBCheck v5.4.0 Validator",
        "description": "Official EPUB3 structural validator (requires Java JRE 17+ to run).",
        "size_mb": 31.6,
        "license": "BSD-3-Clause",
        "asset_ids": ["epubcheck_5_4_0"],
        "requires_gpu": None,
        "recommended_core": True,
    },
    {
        "id": "glm_ocr",
        "label": "GLM-OCR Q8_0 (Default Local VLM)",
        "description": "Recommended engine for photographed & hard scanned books (0% loop rate, clean Spanish & footnotes).",
        "size_mb": 1368.4,
        "license": "MIT",
        "asset_ids": ["glm_ocr_q8_model", "glm_ocr_q8_mmproj"],
        "requires_gpu": "any_vlm",
        "recommended_core": False,
    },
    {
        "id": "paddle_vl",
        "label": "PaddleOCR-VL-1.6 (Alternative Local VLM)",
        "description": "Optional alternative Vision-LLM sharing the same llama.cpp server binary.",
        "size_mb": 1733.3,
        "license": "Apache-2.0",
        "asset_ids": [
            "paddleocr_vl_16_model",
            "paddleocr_vl_16_mmproj",
            "paddleocr_vl_16_template",
        ],
        "requires_gpu": "any_vlm",
        "recommended_core": False,
    },
    {
        "id": "llama_cuda",
        "label": "llama.cpp CUDA 12.4 Runtime (NVIDIA Only)",
        "description": "Fastest local GPU acceleration for GLM-OCR / PaddleOCR-VL. Requires an NVIDIA GPU.",
        "size_mb": 764.1,
        "license": "MIT + NVIDIA",
        "asset_ids": ["llama_server_cuda", "llama_cudart_cuda"],
        "requires_gpu": "nvidia",
        "recommended_core": False,
    },
    {
        "id": "llama_vulkan",
        "label": "llama.cpp Vulkan Runtime (Cross-Vendor GPU)",
        "description": "Lightweight 29.7 MB GPU runtime for AMD, Intel, or NVIDIA GPUs without CUDA 12.4.",
        "size_mb": 29.7,
        "license": "MIT",
        "asset_ids": ["llama_server_vulkan"],
        "requires_gpu": "vulkan",
        "recommended_core": False,
    },
)

TOOL_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "recommended",
        "label": "Recommended for This PC",
        "description": "Automatically selects the best compatible tools and GPU runtime for this computer.",
        "groups": [],  # resolved dynamically from detect_system_capabilities()
    },
    {
        "id": "studio-cuda",
        "label": "Full Studio (NVIDIA CUDA)",
        "description": "Core ONNX + tessdata + EPUBCheck + GLM-OCR Q8_0 (MIT) + llama.cpp CUDA 12.4.",
        "groups": ["core_onnx", "tessdata", "epubcheck", "glm_ocr", "llama_cuda"],
        "requires_gpu": "nvidia",
    },
    {
        "id": "studio-vulkan",
        "label": "Full Studio (Vulkan GPU)",
        "description": "Core ONNX + tessdata + EPUBCheck + GLM-OCR Q8_0 (MIT) + lightweight Vulkan runtime.",
        "groups": ["core_onnx", "tessdata", "epubcheck", "glm_ocr", "llama_vulkan"],
        "requires_gpu": "vulkan",
    },
    {
        "id": "classic-light",
        "label": "Lightweight Classic (CPU)",
        "description": "Core ONNX + tessdata_fast + EPUBCheck (~190 MB). Best for CPU-only systems or low disk space.",
        "groups": ["core_onnx", "tessdata", "epubcheck"],
        "requires_gpu": None,
    },
)

_GROUPS_BY_ID: dict[str, dict[str, Any]] = {g["id"]: g for g in TOOL_GROUPS}


def is_portable_install(exe_dir: Path | None = None) -> bool:
    """Return True if running from an explicit `.portable` directory."""
    if exe_dir is not None:
        return (exe_dir / ".portable").exists()
    if getattr(sys, "frozen", False):
        return (Path(sys.executable).resolve().parent / ".portable").exists()
    return False


def get_data_root() -> Path:
    """Return persistent user-data directory surviving app upgrades and reinstalls."""
    env_dir = os.environ.get("PDF2EPUB_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / ".portable").exists():
            return (exe_dir / "data").resolve()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return (Path(base) / APP_NAME).resolve()
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return (Path(xdg) / APP_NAME).resolve()


def get_default_install_dir() -> Path:
    """Return standard per-user (no-admin-required) installation directory."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return (Path(base) / "Programs" / APP_NAME).resolve()
    return (Path.home() / ".local" / "share" / APP_NAME / "app").resolve()


def get_install_state_path(data_root: Path | None = None) -> Path:
    return (data_root or get_data_root()) / "install_state.json"


def get_queue_state_path(data_root: Path | None = None) -> Path:
    return (data_root or get_data_root()) / "state" / "queue_state.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_install_state(data_root: Path | None = None) -> dict[str, Any]:
    p = get_install_state_path(data_root)
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {
        "wizard_completed": False,
        "installed_version": "",
        "install_dir": str(get_default_install_dir()),
        "data_root": str(data_root or get_data_root()),
        "selected_preset": "recommended",
        "selected_groups": ["core_onnx", "tessdata", "epubcheck"],
        "desktop_shortcut": True,
        "start_menu_shortcut": True,
        "auto_check_updates": True,
        "last_update_check": "",
        "history": [],
    }


def save_install_state(state: dict[str, Any], data_root: Path | None = None) -> Path:
    p = get_install_state_path(data_root)
    cur = dict(state)
    cur["updated_at"] = _utc_now()
    _atomic_write_json(p, cur)
    return p


def load_queue_state(data_root: Path | None = None) -> dict[str, Any]:
    p = get_queue_state_path(data_root)
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {"jobs": [], "options": {}}


def save_queue_state(payload: dict[str, Any], data_root: Path | None = None) -> Path:
    p = get_queue_state_path(data_root)
    data = {
        "schema": 1,
        "updated_at": _utc_now(),
        "options": dict(payload.get("options") or {}),
        "jobs": list(payload.get("jobs") or []),
    }
    _atomic_write_json(p, data)
    return p


def expand_groups_to_asset_ids(group_ids: list[str]) -> list[str]:
    """Expand logical tool group IDs into deduplicated manifest asset_ids preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for gid in group_ids:
        grp = _GROUPS_BY_ID.get(gid)
        if not grp:
            continue
        for aid in grp["asset_ids"]:
            if aid not in seen:
                seen.add(aid)
                out.append(aid)
    return out


def resolve_recommended_preset(caps: dict[str, Any]) -> tuple[str, list[str], str]:
    """Choose best tool preset and group IDs given local hardware capability probe results."""
    free_gb = float(caps.get("free_disk_gb", 0.0))
    has_nvidia = bool(caps.get("has_nvidia"))
    vram_mb = int(caps.get("nvidia_vram_mb") or 0)
    has_vulkan = bool(caps.get("has_vulkan"))

    if has_nvidia and (vram_mb == 0 or vram_mb >= 4000) and free_gb >= 3.5:
        return (
            "studio-cuda",
            ["core_onnx", "tessdata", "epubcheck", "glm_ocr", "llama_cuda"],
            "NVIDIA GPU detected with CUDA support — recommending GLM-OCR Q8_0 (MIT) with CUDA 12.4.",
        )
    if has_vulkan and free_gb >= 2.5:
        return (
            "studio-vulkan",
            ["core_onnx", "tessdata", "epubcheck", "glm_ocr", "llama_vulkan"],
            "Vulkan GPU runtime detected — recommending GLM-OCR Q8_0 (MIT) with lightweight Vulkan acceleration (29.7 MB).",
        )
    return (
        "classic-light",
        ["core_onnx", "tessdata", "epubcheck"],
        "No compatible CUDA/Vulkan GPU detected (or limited disk space) — recommending lightweight CPU OCR toolset (~190 MB).",
    )


def _probe_nvidia() -> tuple[bool, str, int]:
    """Probe local NVIDIA GPU via nvidia-smi without external network access."""
    smi = shutil.which("nvidia-smi")
    if not smi and sys.platform == "win32":
        for cand in (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
        ):
            if cand.is_file():
                smi = str(cand)
                break
    if not smi:
        return False, "", 0
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        out = subprocess.check_output(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=5,
            creationflags=flags,
            text=True,
        )
        line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
        if not line:
            return False, "", 0
        parts = [p.strip() for p in line.split(",")]
        name = parts[0]
        vram = int(float(parts[1])) if len(parts) >= 2 and parts[1].replace(".", "", 1).isdigit() else 0
        return True, name, vram
    except Exception:
        return False, "", 0


def _probe_vulkan() -> bool:
    if sys.platform == "win32":
        sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
        return (sys32 / "vulkan-1.dll").is_file()
    return shutil.which("vulkaninfo") is not None


def _probe_ram_gb() -> float:
    if sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(ms)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return round(ms.ullTotalPhys / (1024 ** 3), 1)
        except Exception:
            return 0.0
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        ps = os.sysconf("SC_PAGE_SIZE")
        return round((pages * ps) / (1024 ** 3), 1)
    except Exception:
        return 0.0


def detect_system_capabilities(target_dir: Path | None = None) -> dict[str, Any]:
    """Detect local GPU/CUDA/Vulkan, RAM, disk space, Tesseract, and Java for wizard presets."""
    chk_dir = target_dir or get_data_root()
    while not chk_dir.exists() and chk_dir.parent != chk_dir:
        chk_dir = chk_dir.parent
    try:
        free_gb = round(shutil.disk_usage(chk_dir).free / (1024 ** 3), 1)
    except Exception:
        free_gb = 0.0

    has_nvidia, gpu_name, vram_mb = _probe_nvidia()
    has_vulkan = _probe_vulkan()
    tess_exe = shutil.which("tesseract")
    if not tess_exe and sys.platform == "win32":
        cand_t = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if cand_t.is_file():
            tess_exe = str(cand_t)
    java_exe = shutil.which("java")

    caps: dict[str, Any] = {
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "ram_gb": _probe_ram_gb(),
        "free_disk_gb": free_gb,
        "has_nvidia": has_nvidia,
        "nvidia_gpu_name": gpu_name,
        "nvidia_vram_mb": vram_mb,
        "cuda_compatible": bool(has_nvidia),
        "has_vulkan": has_vulkan,
        "tesseract_found": bool(tess_exe),
        "java_found": bool(java_exe),
    }
    rec_id, rec_groups, rec_reason = resolve_recommended_preset(caps)
    caps["recommended_preset_id"] = rec_id
    caps["recommended_groups"] = rec_groups
    caps["recommended_reason"] = rec_reason
    return caps


def _ps_quote(val: str) -> str:
    return "'" + val.replace("'", "''") + "'"


def get_shortcut_paths() -> dict[str, Path]:
    if sys.platform != "win32":
        return {}
    desktop = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop" / f"{APP_NAME}.lnk"
    appdata = Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming")))
    start_menu = appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs" / f"{APP_NAME}.lnk"
    return {"desktop": desktop, "start_menu": start_menu}


def create_windows_shortcuts(
    target_exe: Path,
    *,
    desktop: bool = True,
    start_menu: bool = True,
    icon_path: Path | None = None,
    working_dir: Path | None = None,
) -> list[str]:
    """Create per-user Windows Desktop and/or Start Menu shortcuts without admin rights."""
    if sys.platform != "win32":
        return []
    paths = get_shortcut_paths()
    work = str(working_dir or target_exe.parent)
    icon_loc = f"{icon_path},0" if icon_path and icon_path.is_file() else f"{target_exe},0"
    created: list[str] = []
    targets: list[Path] = []
    if desktop and "desktop" in paths:
        targets.append(paths["desktop"])
    if start_menu and "start_menu" in paths:
        paths["start_menu"].parent.mkdir(parents=True, exist_ok=True)
        targets.append(paths["start_menu"])
    if not targets:
        return []

    cmds = ["$ws = New-Object -ComObject WScript.Shell"]
    for lnk in targets:
        cmds.extend([
            f"$s = $ws.CreateShortcut({_ps_quote(str(lnk))})",
            f"$s.TargetPath = {_ps_quote(str(target_exe))}",
            f"$s.WorkingDirectory = {_ps_quote(work)}",
            f"$s.IconLocation = {_ps_quote(icon_loc)}",
            f"$s.Description = 'pdf2epub-local — Offline-First PDF & Photo to EPUB3'",
            "$s.Save()",
        ])
        created.append(str(lnk))

    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "; ".join(cmds)],
        check=False,
        timeout=15,
        creationflags=flags,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return [p for p in created if Path(p).is_file()]


def remove_windows_shortcuts() -> list[str]:
    if sys.platform != "win32":
        return []
    removed: list[str] = []
    for p in get_shortcut_paths().values():
        if p.is_file():
            try:
                p.unlink()
                removed.append(str(p))
            except Exception:
                pass
    return removed


def register_windows_uninstall(
    install_dir: Path,
    exe_path: Path,
    version: str,
    *,
    uninstall_cmd: str | None = None,
) -> bool:
    """Register per-user HKCU Uninstall entry (appears in Windows Installed Apps; zero UAC)."""
    if sys.platform != "win32":
        return False
    try:
        import winreg

        est_kb = 0
        if install_dir.exists():
            est_kb = sum(f.stat().st_size for f in install_dir.rglob("*") if f.is_file()) // 1024
        cmd = uninstall_cmd or f'"{exe_path}" --uninstall'
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, APP_UNINSTALL_KEY, 0, winreg.KEY_WRITE) as key:
            winreg.SetValueEx(key, "DisplayName", 0, winreg.REG_SZ, APP_NAME)
            winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, version)
            winreg.SetValueEx(key, "Publisher", 0, winreg.REG_SZ, "pokeheadroom")
            winreg.SetValueEx(key, "InstallLocation", 0, winreg.REG_SZ, str(install_dir))
            winreg.SetValueEx(key, "DisplayIcon", 0, winreg.REG_SZ, f"{exe_path},0")
            winreg.SetValueEx(key, "UninstallString", 0, winreg.REG_SZ, cmd)
            winreg.SetValueEx(key, "NoModify", 0, winreg.REG_DWORD, 0)
            winreg.SetValueEx(key, "NoRepair", 0, winreg.REG_DWORD, 1)
            winreg.SetValueEx(key, "EstimatedSize", 0, winreg.REG_DWORD, int(max(1, est_kb)))
            winreg.SetValueEx(key, "URLInfoAbout", 0, winreg.REG_SZ, "https://github.com/pokeheadroom/pdf2epub-local")
        return True
    except Exception:
        return False


def unregister_windows_uninstall() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg

        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, APP_UNINSTALL_KEY)
        return True
    except FileNotFoundError:
        return True
    except Exception:
        return False
