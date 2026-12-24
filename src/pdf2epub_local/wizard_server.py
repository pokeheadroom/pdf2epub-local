"""Loopback-only Setup Wizard HTTP server shared by standalone Setup.exe and in-app `--wizard`.

Zero heavy dependencies (stdlib + install_state + updater + bootstrap only), so the
standalone Windows Setup Wizard executable stays compact and starts instantaneously.
"""

from __future__ import annotations

import html
import json
import mimetypes
import os
import secrets
import shutil
import subprocess
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import __version__
from .bootstrap import ASSET_MANIFEST, download_asset, get_default_toolset_dir, import_local_asset, inspect_toolset
from .install_state import (
    TOOL_GROUPS,
    TOOL_PRESETS,
    create_windows_shortcuts,
    detect_system_capabilities,
    expand_groups_to_asset_ids,
    get_data_root,
    get_default_install_dir,
    is_portable_install,
    load_install_state,
    register_windows_uninstall,
    save_install_state,
)
from .updater import (
    build_clean_subprocess_env,
    check_for_updates,
    download_and_verify_update,
    safe_extract_release_zip,
    verify_release_zip,
)


def _static_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        cand = Path(sys._MEIPASS) / "pdf2epub_local" / "gui_static"
        if cand.is_dir():
            return cand
    return Path(__file__).resolve().parent / "gui_static"


def _icon_ico_path() -> Path | None:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        cand = Path(sys._MEIPASS) / "pdf2epub-local.ico"
        if cand.is_file():
            return cand
    cand = Path(__file__).resolve().parent.parent.parent / "packaging" / "assets" / "pdf2epub-local.ico"
    return cand if cand.is_file() else None


def find_sibling_portable_zip(search_dir: Path | None = None) -> Path | None:
    """Locate an adjacent `pdf2epub-local-v*-win-x64-portable.zip` next to Setup.exe."""
    roots: list[Path] = []
    if search_dir is not None:
        roots.append(search_dir)
    if getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).resolve().parent)
    for r in roots:
        if r.is_dir():
            zips = sorted(r.glob("pdf2epub-local-v*-win-x64-portable.zip"), reverse=True)
            if zips:
                return zips[0]
    return None


class WizardState:
    def __init__(
        self,
        *,
        mode: str = "install",  # "install" | "modify"
        install_dir: Path | None = None,
        data_root: Path | None = None,
        sibling_zip: Path | None = None,
    ) -> None:
        self.token = secrets.token_urlsafe(24)
        self.mode = mode
        self.data_root = (data_root or get_data_root()).resolve()
        self.saved = load_install_state(self.data_root)
        default_inst = Path(self.saved.get("install_dir") or get_default_install_dir())
        self.install_dir = (install_dir or default_inst).resolve()
        self.toolset_dir = (self.data_root / "toolset").resolve() if mode == "install" else get_default_toolset_dir().resolve()
        self.sibling_zip = sibling_zip if sibling_zip is not None else find_sibling_portable_zip()
        self.caps = detect_system_capabilities(self.data_root)
        self.lock = threading.RLock()
        self.running = False
        self._action_event = threading.Event()
        self._pending_action: dict[str, Any] | None = None
        self._window: Any = None
        self.progress: dict[str, Any] = {
            "status": "idle",  # idle | running | waiting_action | done | error
            "phase": "",
            "label": "",
            "pct": 0.0,
            "steps": [],
            "logs": [],
            "skipped_assets": [],
            "failed_asset": None,
            "error": "",
            "installed_exe": "",
        }
        self._window_close_cb: Any = None

    def submit_action(self, action: str, *, path: str = "", allow_alt_hash: bool = False) -> dict[str, Any]:
        """Resolve a paused `waiting_action` failure prompt (retry | skip | skip_all | import)."""
        act = (action or "").strip().lower()
        if act not in ("retry", "skip", "skip_all", "import"):
            return {"ok": False, "error": f"Unknown action: {act}"}
        with self.lock:
            if self.progress.get("status") != "waiting_action" or not self.progress.get("failed_asset"):
                return {"ok": False, "error": "Wizard is not waiting for recovery action."}
            self._pending_action = {"action": act, "path": path, "allow_alt_hash": bool(allow_alt_hash)}
            self._action_event.set()
        return {"ok": True}

    def pick_local_file(self, exts: list[str] | None = None) -> str:
        if self._window is None:
            return ""
        try:
            import webview  # type: ignore

            pats = ";".join(f"*{e}" for e in (exts or []))
            ftypes = (f"Model / Tool Files ({pats})", "All files (*.*)") if pats else ("All files (*.*)",)
            res = self._window.create_file_dialog(
                webview.FileDialog.OPEN if hasattr(webview, "FileDialog") else webview.OPEN_DIALOG,
                allow_multiple=False,
                file_types=ftypes,
            )
            return str(res[0]) if res else ""
        except Exception:
            return ""

    def _log(self, msg: str, *, phase: str | None = None, label: str | None = None, pct: float | None = None) -> None:
        with self.lock:
            self.progress["logs"].append(msg)
            self.progress["logs"] = self.progress["logs"][-200:]
            if phase is not None:
                self.progress["phase"] = phase
            if label is not None:
                self.progress["label"] = label
            if pct is not None:
                self.progress["pct"] = round(max(0.0, min(100.0, float(pct))), 1)

    def get_init_payload(self) -> dict[str, Any]:
        ts_info = inspect_toolset(self.toolset_dir, verify_hashes=False)
        installed_assets = {a["asset_id"] for a in ts_info["assets"] if a.get("installed")}
        groups_out = []
        for g in TOOL_GROUPS:
            all_present = all(aid in installed_assets for aid in g["asset_ids"])
            req = g.get("requires_gpu")
            compat = True
            compat_note = ""
            if req == "nvidia" and not self.caps.get("has_nvidia"):
                compat = False
                compat_note = "Requires NVIDIA GPU (CUDA not detected on this PC)"
            elif req == "vulkan" and not self.caps.get("has_vulkan"):
                compat = False
                compat_note = "Vulkan runtime DLL not detected on this PC"
            groups_out.append({**g, "installed": all_present, "compatible": compat, "compat_note": compat_note})

        existing_exe = self.install_dir / ("pdf2epub-local-gui.exe" if sys.platform == "win32" else "pdf2epub-local-gui")
        existing_version = str(self.saved.get("installed_version") or "").strip()
        existing_install = bool(existing_exe.is_file() or (self.saved.get("wizard_completed") and existing_version))

        return {
            "version": __version__,
            "mode": self.mode,
            "existing_install": existing_install,
            "existing_version": existing_version,
            "is_portable": is_portable_install(),
            "install_dir": str(self.install_dir),
            "data_root": str(self.data_root),
            "toolset_dir": str(self.toolset_dir),
            "has_sibling_zip": bool(self.sibling_zip and self.sibling_zip.is_file()),
            "sibling_zip_name": self.sibling_zip.name if self.sibling_zip else "",
            "saved_state": self.saved,
            "capabilities": self.caps,
            "presets": list(TOOL_PRESETS),
            "groups": groups_out,
        }

    def start_install(self, body: dict[str, Any]) -> bool:
        with self.lock:
            if self.running:
                return False
            self.running = True
            self._action_event.clear()
            self._pending_action = None
            self.progress = {
                "status": "running",
                "phase": "starting",
                "label": "Preparing installation…",
                "pct": 0.0,
                "steps": [],
                "logs": [],
                "skipped_assets": [],
                "failed_asset": None,
                "error": "",
                "installed_exe": "",
            }

        target_install_dir = Path(str(body.get("install_dir") or self.install_dir)).expanduser().resolve()
        wizard_action = str(body.get("action") or "fresh").strip().lower()
        is_quick_update = wizard_action == "update"
        preset_id = str(body.get("preset") or self.saved.get("selected_preset") or "recommended")
        raw_groups = body.get("groups")
        if is_quick_update:
            # Quick Update branch: refresh app binaries only; preserve all existing tools/models/settings untouched
            selected_groups = list(self.saved.get("selected_groups") or [])
            asset_ids: list[str] = []
        elif isinstance(raw_groups, list) and raw_groups:
            selected_groups = [str(g) for g in raw_groups]
            asset_ids = expand_groups_to_asset_ids(selected_groups)
        else:
            selected_groups = list(self.caps.get("recommended_groups") or ["core_onnx", "tessdata", "epubcheck"])
            asset_ids = expand_groups_to_asset_ids(selected_groups)
        want_desktop = bool(body.get("desktop_shortcut", True))
        want_start_menu = bool(body.get("start_menu_shortcut", True))
        auto_check = bool(body.get("auto_check_updates", True))

        def _worker() -> None:
            try:
                self.install_dir = target_install_dir
                self.data_root.mkdir(parents=True, exist_ok=True)
                self.toolset_dir.mkdir(parents=True, exist_ok=True)
                total_weight = 1.0 + max(1, len(asset_ids))
                done_weight = 0.0
                target_exe = target_install_dir / "pdf2epub-local-gui.exe"

                # Step 1: Install/refresh app binaries when running standalone Setup Wizard
                if self.mode == "install":
                    self._log(f"Installing pdf2epub-local into {target_install_dir}…", phase="app", label="Installing application files…", pct=2.0)
                    zip_to_use: Path | None = None
                    if self.sibling_zip and self.sibling_zip.is_file():
                        self._log(f"Using local release archive: {self.sibling_zip.name}")
                        verify_release_zip(self.sibling_zip, require_exe=True)
                        zip_to_use = self.sibling_zip
                    else:
                        self._log("Fetching latest release metadata from GitHub Releases…")
                        upd = check_for_updates("0.0.0")
                        self._log(f"Downloading {upd['asset_name']} ({round(upd['asset_size']/(1024*1024),1)} MB)…")
                        dl = download_and_verify_update(
                            upd,
                            dest_dir=self.data_root / "updates",
                            progress_cb=lambda ev: self._log(
                                f"  app {ev['pct']}%",
                                phase="app",
                                label=ev.get("label", "Downloading application…"),
                                pct=(ev["pct"] / 100.0) * (100.0 / total_weight),
                            )
                            if int(ev.get("pct", 0)) in (25, 50, 75, 100)
                            else None,
                        )
                        zip_to_use = Path(dl["zip_path"])

                    stage_dir = self.data_root / "updates" / "setup_stage"
                    if stage_dir.exists():
                        shutil.rmtree(stage_dir, ignore_errors=True)
                    src_app = safe_extract_release_zip(zip_to_use, stage_dir)
                    target_install_dir.mkdir(parents=True, exist_ok=True)
                    for item in src_app.iterdir():
                        # Never place `.portable` inside a managed installation!
                        if item.name == ".portable":
                            continue
                        dst_item = target_install_dir / item.name
                        if item.is_dir():
                            if dst_item.exists():
                                shutil.rmtree(dst_item, ignore_errors=True)
                            shutil.copytree(item, dst_item)
                        else:
                            shutil.copy2(item, dst_item)
                    shutil.rmtree(stage_dir, ignore_errors=True)
                    self._log("Application binaries installed and verified.", phase="app", pct=(1.0 / total_weight) * 100.0)

                    # Copy persistent icon if present
                    ico = _icon_ico_path()
                    dst_ico = target_install_dir / "pdf2epub-local.ico"
                    if ico and ico.is_file() and not dst_ico.exists():
                        try:
                            shutil.copy2(ico, dst_ico)
                        except Exception:
                            pass

                    # Shortcuts + per-user HKCU Uninstall entry (no admin required)
                    if sys.platform == "win32" and target_exe.is_file():
                        sc = create_windows_shortcuts(
                            target_exe,
                            desktop=want_desktop,
                            start_menu=want_start_menu,
                            icon_path=dst_ico if dst_ico.is_file() else target_exe,
                            working_dir=target_install_dir,
                        )
                        if sc:
                            self._log(f"Created shortcuts: {', '.join(Path(p).name for p in sc)}")
                        reg_ok = register_windows_uninstall(target_install_dir, target_exe, __version__)
                        self._log("Registered in Windows Installed Apps (per-user HKCU)." if reg_ok else "Skipped Windows Uninstall registry entry.")
                else:
                    self._log("Modify Tools mode — keeping existing installation untouched.", phase="tools")

                done_weight = 1.0

                # Step 2: Fetch selected tools/models with interactive Retry / Skip / Import Local File recovery
                asset_map = {a.asset_id: a for a in ASSET_MANIFEST}
                skipped_assets: list[str] = []
                skip_remaining = False
                for idx, aid in enumerate(asset_ids, start=1):
                    if skip_remaining:
                        skipped_assets.append(aid)
                        self._log(f"[{idx}/{len(asset_ids)}] [SKIPPED] {aid}")
                        done_weight += 1.0
                        continue
                    base_pct = (done_weight / total_weight) * 100.0
                    span_pct = (1.0 / total_weight) * 100.0
                    meta = asset_map.get(aid)
                    while True:
                        self._log(f"[{idx}/{len(asset_ids)}] Checking/fetching {aid}…", phase="tools", label=f"Tool {idx}/{len(asset_ids)}: {aid}", pct=base_pct)
                        try:
                            res = download_asset(
                                aid,
                                self.toolset_dir,
                                force=False,
                                progress_cb=lambda ev, bp=base_pct, sp=span_pct: self._set_live_pct(
                                    ev.get("label", aid), bp + (float(ev.get("pct", 0.0)) / 100.0) * sp
                                ),
                            )
                            self._log(f"  -> {aid}: {res.get('status')} ({res.get('mirror') or res.get('source') or 'ok'})")
                            break
                        except Exception as exc:
                            err_msg = str(exc)
                            self._log(f"  [WARN] {aid} failed: {err_msg}")
                            with self.lock:
                                self._action_event.clear()
                                self._pending_action = None
                                self.progress.update({
                                    "status": "waiting_action",
                                    "label": f"Paused on {meta.label if meta else aid}",
                                    "error": err_msg,
                                    "failed_asset": {
                                        "asset_id": aid,
                                        "label": meta.label if meta else aid,
                                        "filename": meta.filename if meta else aid,
                                        "description": meta.description if meta else "",
                                        "accepted_exts": list(meta.accepted_exts) if meta else [],
                                        "sha256": meta.sha256 if meta else "",
                                        "mirror_count": len(meta.sources) if meta else 0,
                                        "error": err_msg,
                                    },
                                })
                            self._action_event.wait()
                            with self.lock:
                                act_obj = dict(self._pending_action or {"action": "skip"})
                                self._pending_action = None
                                self.progress.update({"status": "running", "error": "", "failed_asset": None})
                            act = act_obj["action"]
                            if act == "retry":
                                self._log(f"  -> Retrying mirrors for {aid}…")
                                continue
                            if act == "import":
                                try:
                                    ires = import_local_asset(
                                        aid,
                                        act_obj.get("path", ""),
                                        self.toolset_dir,
                                        allow_alt_hash=bool(act_obj.get("allow_alt_hash", False)),
                                    )
                                    self._log(f"  -> {aid}: imported local file ({ires.get('detail', 'OK')})")
                                    break
                                except Exception as iexc:
                                    self._log(f"  [ERROR] Import rejected for {aid}: {iexc}")
                                    with self.lock:
                                        self._action_event.clear()
                                        self._pending_action = None
                                        self.progress.update({
                                            "status": "waiting_action",
                                            "label": f"Import rejected for {meta.label if meta else aid}",
                                            "error": str(iexc),
                                            "failed_asset": {
                                                "asset_id": aid,
                                                "label": meta.label if meta else aid,
                                                "filename": meta.filename if meta else aid,
                                                "description": meta.description if meta else "",
                                                "accepted_exts": list(meta.accepted_exts) if meta else [],
                                                "sha256": meta.sha256 if meta else "",
                                                "mirror_count": len(meta.sources) if meta else 0,
                                                "error": str(iexc),
                                            },
                                        })
                                    # Loop back into waiting cleanly without re-downloading immediately
                                    self._action_event.wait()
                                    with self.lock:
                                        act2 = dict(self._pending_action or {"action": "skip"})
                                        self._pending_action = None
                                        self.progress.update({"status": "running", "error": "", "failed_asset": None})
                                    if act2["action"] == "skip":
                                        skipped_assets.append(aid)
                                        self._log(f"  -> [SKIPPED] {aid}")
                                        break
                                    if act2["action"] == "skip_all":
                                        skipped_assets.append(aid)
                                        skip_remaining = True
                                        self._log(f"  -> [SKIPPED] {aid} (skipping remaining)")
                                        break
                                    if act2["action"] == "import":
                                        try:
                                            ires = import_local_asset(
                                                aid,
                                                act2.get("path", ""),
                                                self.toolset_dir,
                                                allow_alt_hash=bool(act2.get("allow_alt_hash", False)),
                                            )
                                            self._log(f"  -> {aid}: imported local file ({ires.get('detail', 'OK')})")
                                            break
                                        except Exception as iexc2:
                                            self._log(f"  [ERROR] Import rejected again: {iexc2}")
                                    continue
                            if act == "skip":
                                skipped_assets.append(aid)
                                self._log(f"  -> [SKIPPED] {aid} (you can fetch/import it later in Toolset & Models)")
                                break
                            if act == "skip_all":
                                skipped_assets.append(aid)
                                skip_remaining = True
                                self._log(f"  -> [SKIPPED] {aid} (skipping remaining tools)")
                                break
                    done_weight += 1.0

                with self.lock:
                    self.progress["skipped_assets"] = skipped_assets

                # Step 3: Persist install_state.json so future updates remember choices & progress!
                hist = list(self.saved.get("history") or [])
                hist.append({"version": __version__, "preset": preset_id, "groups": selected_groups, "mode": self.mode})
                new_state = {
                    **self.saved,
                    "wizard_completed": True,
                    "installed_version": __version__,
                    "install_dir": str(target_install_dir),
                    "data_root": str(self.data_root),
                    "selected_preset": preset_id,
                    "selected_groups": selected_groups,
                    "desktop_shortcut": want_desktop,
                    "start_menu_shortcut": want_start_menu,
                    "auto_check_updates": auto_check,
                    "history": hist[-20:],
                }
                save_install_state(new_state, self.data_root)
                self.saved = new_state

                with self.lock:
                    self.progress.update({
                        "status": "done",
                        "phase": "complete",
                        "label": "Setup complete!",
                        "pct": 100.0,
                        "installed_exe": str(target_exe if target_exe.is_file() else ""),
                    })
                self._log("All selected tools are ready. Preferences and progress saved.")
            except Exception as exc:
                with self.lock:
                    self.progress.update({"status": "error", "label": "Setup failed", "error": str(exc)})
                self._log(f"[ERROR] {exc}")
            finally:
                with self.lock:
                    self.running = False

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def _set_live_pct(self, label: str, pct: float) -> None:
        with self.lock:
            self.progress["label"] = label
            self.progress["pct"] = round(max(0.0, min(100.0, pct)), 1)

    def launch_installed_app(self) -> bool:
        exe = Path(self.progress.get("installed_exe") or (self.install_dir / "pdf2epub-local-gui.exe"))
        if exe.is_file():
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            subprocess.Popen(
                [str(exe)],
                cwd=str(exe.parent),
                env=build_clean_subprocess_env(),
                creationflags=flags,
                close_fds=True,
            )
            if self._window_close_cb:
                self._window_close_cb()
            return True
        if self._window_close_cb:
            self._window_close_cb()
        return False


def make_wizard_handler(state: WizardState) -> type[BaseHTTPRequestHandler]:
    sdir = _static_dir()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, data: bytes, ctype: str, status: int = 200, extra: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if extra:
                for k, v in extra.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _auth_ok(self) -> bool:
            hdr = self.headers.get("X-PDF2EPUB-Token", "")
            return secrets.compare_digest(hdr, state.token)

        def do_GET(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path in ("/", "/wizard"):
                txt = (sdir / "wizard.html").read_text(encoding="utf-8").replace("__SESSION_TOKEN__", html.escape(state.token)).replace("__APP_VERSION__", html.escape(__version__))
                self._send_bytes(
                    txt.encode("utf-8"),
                    "text/html; charset=utf-8",
                    extra={"Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self';"},
                )
                return
            if path == "/favicon.svg":
                fp = sdir / "favicon.svg"
                if fp.is_file():
                    self._send_bytes(fp.read_bytes(), "image/svg+xml")
                    return
            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                if ".." not in rel and "/" not in rel and "\\" not in rel:
                    fp = (sdir / rel).resolve()
                    if fp.is_file() and sdir.resolve() in fp.parents:
                        self._send_bytes(fp.read_bytes(), mimetypes.guess_type(fp.name)[0] or "application/octet-stream")
                        return
            if path == "/api/wizard/init":
                if not self._auth_ok():
                    self._send_json({"error": "unauthorized"}, 403)
                    return
                self._send_json(state.get_init_payload())
                return
            if path == "/api/wizard/progress":
                if not self._auth_ok():
                    self._send_json({"error": "unauthorized"}, 403)
                    return
                with state.lock:
                    self._send_json(dict(state.progress))
                return
            self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if not self._auth_ok():
                self._send_json({"error": "unauthorized"}, 403)
                return
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8")) if 0 < n < 1_000_000 else {}
            if path == "/api/wizard/start":
                self._send_json({"started": state.start_install(body)})
            elif path == "/api/wizard/action":
                self._send_json(
                    state.submit_action(
                        str(body.get("action", "")),
                        path=str(body.get("path", "")),
                        allow_alt_hash=bool(body.get("allow_alt_hash", False)),
                    )
                )
            elif path == "/api/wizard/pick-file":
                exts = [str(e) for e in (body.get("exts") or [])]
                self._send_json({"path": state.pick_local_file(exts)})
            elif path == "/api/wizard/launch":
                self._send_json({"ok": state.launch_installed_app()})
            else:
                self._send_json({"error": "unknown endpoint"}, 404)

    return Handler


def start_wizard_server(state: WizardState, port: int = 0) -> tuple[ThreadingHTTPServer, int]:
    srv = ThreadingHTTPServer(("127.0.0.1", int(port)), make_wizard_handler(state))
    actual_port = int(srv.server_address[1])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, actual_port
