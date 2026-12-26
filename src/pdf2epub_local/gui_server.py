"""Loopback-only HTTP API & visual inspection engine for pdf2epub-local GUI.

Zero external web framework dependencies (uses stdlib `http.server.ThreadingHTTPServer`),
strict loopback binding (`127.0.0.1`), per-session CSPRNG token authentication, and
strict path sandboxing over explicitly loaded PDFs and job work/output directories.
"""

from __future__ import annotations

import base64
import html
import io
import json
import mimetypes
import os
import re
import secrets
import sys
import threading
import time
import urllib.parse
import zipfile
from collections import OrderedDict, deque
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from . import __version__
from .bootstrap import (
    apply_toolset_env,
    clear_tool_events,
    download_optimal_toolset,
    get_default_toolset_dir,
    import_local_asset,
    inspect_toolset,
    read_tool_events,
)
from .diagnostics import load_jsonl_cache_records, record_pipeline_error, redact_local_paths
from .install_state import (
    get_data_root,
    is_portable_install,
    load_install_state,
    load_queue_state,
    save_install_state,
    save_queue_state,
)
from .updater import (
    check_for_updates,
    download_and_verify_update,
    stage_in_place_update,
)
from .wizard_server import WizardState
from .forensics import inspect_pdf
from .image_folder import convert_image_folder_to_epub, discover_images
from .layout_onnx import equalize_panorama_seam
from .normalize import SpanishNormalizer
from .ocr import extract_embedded_lines
from .pdf_backend import extract_page_links, open_pdf
from .pipeline import run_pipeline
from .preflight import run_preflight_check
from .presets import PRESET_NAMES, list_presets_metadata, resolve_preset_options
from .recovery import audit_epub_text_quality, detect_letter_spacing_anomaly
from .vision import normalize_background_gray, render_page_rgb


def _static_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        cand = Path(sys._MEIPASS) / "pdf2epub_local" / "gui_static"
        if cand.is_dir():
            return cand
    return Path(__file__).resolve().parent / "gui_static"


@dataclass
class QueueItem:
    job_id: str
    pdf_path: str
    filename: str
    n_pages: int = 0
    size_mb: float = 0.0
    archetype: str = "pending"
    input_kind: str = "pdf"  # "pdf" | "image_folder"
    recursive: bool = False
    status: str = "queued"  # "queued" | "running" | "done" | "error" | "stopped"
    stage: str = "Queued"
    output_epub: str = ""
    work_dir: str = ""
    report: dict[str, Any] = field(default_factory=dict)
    audit: dict[str, Any] = field(default_factory=dict)
    preflight: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    elapsed_s: float = 0.0
    config_override: dict[str, Any] = field(default_factory=dict)
    retry_count: int = 0


class _LogCaptureStream(io.TextIOBase):
    def __init__(self, state: "GuiAppState", job: QueueItem) -> None:
        self._state = state
        self._job = job
        self._buf = ""

    def write(self, s: str) -> int:
        if not s:
            return 0
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.rstrip("\r")
            if line:
                self._state.append_log(self._job, line)
        return len(s)

    def flush(self) -> None:
        if self._buf.strip():
            self._state.append_log(self._job, self._buf.strip())
            self._buf = ""


_PDFIUM_LOCK = threading.Lock()


class GuiAppState:
    def __init__(self, output_dir: Path | None = None, toolset_dir: Path | None = None, data_root: Path | None = None) -> None:
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.RLock()
        self.toolset_dir = (toolset_dir or get_default_toolset_dir()).resolve()
        self.data_root = (data_root or (self.toolset_dir.parent if toolset_dir is not None else get_data_root())).resolve()
        apply_toolset_env(self.toolset_dir)

        self.install_state = load_install_state(self.data_root)
        self.saved_options: dict[str, Any] = {}
        self.update_info: dict[str, Any] | None = None
        self.update_progress: dict[str, Any] = {"status": "idle", "pct": 0.0, "label": "", "error": ""}
        self._update_running = False
        self._on_restart_requested = None
        self.wizard_state: WizardState | None = None

        default_out = output_dir or (Path.home() / "Documents" / "pdf2epub-local-output")
        self.output_dir = default_out
        self.jobs: list[QueueItem] = []
        self.jobs_by_id: dict[str, QueueItem] = {}
        self.logs: deque[str] = deque(maxlen=400)
        self.running = False
        self.stop_requested = False
        self.active_job_id = ""
        self.worker_thread: threading.Thread | None = None

        self.dl_running = False
        self.dl_progress: dict[str, Any] = {"status": "idle", "pct": 0.0, "label": "", "results": [], "error": ""}
        self._hybrid_cache_mem: dict[str, dict[int, dict[str, Any]]] = {}
        self._ocr_cache_mem: dict[str, dict[int, dict[str, Any]]] = {}
        self._rgb_lru: OrderedDict[tuple[str, int, int], np.ndarray] = OrderedDict()
        self._page_links_cache: dict[tuple[str, int], int] = {}
        self._normalizer: SpanishNormalizer | None = None
        self._restore_queue_state()

    def _restore_queue_state(self) -> None:
        saved = load_queue_state(self.data_root)
        opts = saved.get("options") or {}
        if isinstance(opts, dict):
            self.saved_options = dict(opts)
            if opts.get("output_dir") and self.output_dir == (Path.home() / "Documents" / "pdf2epub-local-output"):
                self.output_dir = Path(str(opts["output_dir"]))
        for rec in saved.get("jobs") or []:
            try:
                st = str(rec.get("status") or "done")
                if st == "running":
                    st = "queued"
                p = str(rec.get("pdf_path") or "")
                if st == "queued" and p and not Path(p).exists():
                    continue
                item = QueueItem(
                    job_id=str(rec.get("job_id") or f"job-{secrets.token_hex(4)}"),
                    pdf_path=p,
                    filename=str(rec.get("filename") or Path(p).name),
                    n_pages=int(rec.get("n_pages") or 0),
                    size_mb=float(rec.get("size_mb") or 0.0),
                    archetype=str(rec.get("archetype") or "pending"),
                    input_kind=str(rec.get("input_kind") or "pdf"),
                    recursive=bool(rec.get("recursive", False)),
                    status=st,
                    stage=str(rec.get("stage") or st),
                    output_epub=str(rec.get("output_epub") or ""),
                    work_dir=str(rec.get("work_dir") or ""),
                    report=dict(rec.get("report") or {}),
                    audit=dict(rec.get("audit") or {}),
                    preflight=dict(rec.get("preflight") or {}),
                    error=str(rec.get("error") or ""),
                    elapsed_s=float(rec.get("elapsed_s") or 0.0),
                    config_override=dict(rec.get("config_override") or {}) if isinstance(rec.get("config_override"), dict) else {},
                    retry_count=int(rec.get("retry_count") or 0),
                )
                self.jobs.append(item)
                self.jobs_by_id[item.job_id] = item
            except Exception as exc:
                record_pipeline_error("gui_server", "restore_queue_item_failed", exc, data_root=self.data_root, level="warn")

    def _persist_queue_state(self) -> None:
        try:
            with self.lock:
                payload = {
                    "options": dict(self.saved_options),
                    "jobs": [asdict(j) for j in self.jobs[-100:]],
                }
            save_queue_state(payload, self.data_root)
        except Exception as exc:
            record_pipeline_error("gui_server", "persist_queue_state_failed", exc, data_root=self.data_root, level="warn")

    def save_options(self, opts: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            for k in ("preset", "mode", "ocr_engine", "ocr_mode", "dpi", "workers", "bleed_clean", "dewarp", "no_covers", "use_cache", "output_dir"):
                if k in opts:
                    self.saved_options[k] = opts[k]
            if opts.get("output_dir"):
                self.output_dir = Path(str(opts["output_dir"]))
        self._persist_queue_state()
        return dict(self.saved_options)

    def get_wizard_state(self) -> WizardState:
        if self.wizard_state is None:
            self.wizard_state = WizardState(mode="modify", data_root=self.data_root)
            self.wizard_state.toolset_dir = self.toolset_dir
        return self.wizard_state

    def check_updates_now(self) -> dict[str, Any]:
        info = check_for_updates(__version__)
        with self.lock:
            self.update_info = info
            self.install_state["last_update_check"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            try:
                save_install_state(self.install_state, self.data_root)
            except Exception as exc:
                record_pipeline_error("gui_server", "save_install_state_failed", exc, data_root=self.data_root, level="warn")
        return info

    def start_update_apply(self) -> bool:
        with self.lock:
            if self._update_running or not self.update_info or not self.update_info.get("update_available"):
                return False
            self._update_running = True
            info = dict(self.update_info)
            self.update_progress = {"status": "downloading", "pct": 0.0, "label": "Starting update download…", "error": ""}

        def _upd() -> None:
            try:
                self._persist_queue_state()
                dl = download_and_verify_update(
                    info,
                    dest_dir=self.data_root / "updates",
                    progress_cb=lambda ev: self._set_update_progress(ev.get("label", "Downloading…"), float(ev.get("pct", 0.0))),
                )
                with self.lock:
                    self.update_progress = {"status": "staging", "pct": 98.0, "label": "Verified SHA-256! Staging safe in-place upgrade…", "error": ""}
                exe_dir = Path(sys.executable).resolve().parent
                if getattr(sys, "frozen", False) and (exe_dir / "pdf2epub-local-gui.exe").is_file():
                    inst_dir = exe_dir
                else:
                    inst_dir = Path(self.install_state.get("install_dir") or exe_dir)
                    if is_portable_install():
                        inst_dir = exe_dir
                if getattr(sys, "frozen", False):
                    stage_in_place_update(Path(dl["zip_path"]), inst_dir, new_version=info["latest_version"], relaunch=True, work_dir=self.data_root / "updates")
                    with self.lock:
                        self.update_progress = {"status": "ready_restart", "pct": 100.0, "label": f"v{info['latest_version']} ready — closing to apply update and relaunch (tools & progress kept).", "error": ""}
                    self._schedule_restart_exit()
                else:
                    with self.lock:
                        self.update_progress = {"status": "source_only", "pct": 100.0, "label": f"Verified v{info['latest_version']} zip downloaded. Source install: run pip install --upgrade or git pull.", "error": ""}
            except Exception as exc:
                with self.lock:
                    self.update_progress = {"status": "error", "pct": 0.0, "label": "Update failed", "error": str(exc)}
            finally:
                with self.lock:
                    self._update_running = False

        threading.Thread(target=_upd, daemon=True).start()
        return True

    def _schedule_restart_exit(self, delay_s: float = 1.2) -> None:
        """Allow the UI poller to read ready_restart, then close the app so apply_update.ps1 can swap & relaunch."""
        def _do_exit() -> None:
            cb = self._on_restart_requested
            if callable(cb):
                try:
                    cb()
                except Exception as exc:
                    record_pipeline_error("gui_server", "restart_callback_failed", exc, data_root=self.data_root, level="warn")
            # Failsafe hard exit if the GUI event loop does not unwind promptly
            failsafe = threading.Timer(3.0, os._exit, args=(0,))
            failsafe.daemon = True
            failsafe.start()
            if not callable(cb):
                os._exit(0)

        t = threading.Timer(delay_s, _do_exit)
        t.daemon = True
        t.start()

    def _set_update_progress(self, label: str, pct: float) -> None:
        with self.lock:
            self.update_progress.update({"status": "downloading", "label": label, "pct": pct})

    def _get_normalizer(self) -> SpanishNormalizer:
        if self._normalizer is None:
            self._normalizer = SpanishNormalizer(enable_symspell=False)
        return self._normalizer

    def audit_epub_file(self, epub_path: str | Path, job_id: str | None = None) -> dict[str, Any]:
        ep = Path(epub_path).resolve()
        if not ep.is_file() or ep.suffix.lower() != ".epub":
            raise FileNotFoundError(f"EPUB not found: {ep.name}")
        res = audit_epub_text_quality(ep, self._get_normalizer(), max_items=200)
        if job_id:
            with self.lock:
                job = self.jobs_by_id.get(job_id)
                if job is not None:
                    job.audit = res
        return res

    def _resolve_job_pdf(self, job: QueueItem) -> str:
        """Return the PDF path to inspect/render (resolves assembled `*_scans.pdf` for image-folder jobs)."""
        if job.input_kind == "image_folder":
            if job.work_dir:
                wd = Path(job.work_dir)
                if wd.is_dir():
                    scans = sorted(wd.glob("*_scans.pdf"))
                    if scans:
                        return str(scans[0])
            return ""
        return job.pdf_path

    def preflight_job(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            job = self.jobs_by_id.get(job_id)
        if job is None:
            raise FileNotFoundError("Unknown job_id")
        target_pdf = self._resolve_job_pdf(job)
        if not target_pdf:
            raise ValueError("Pre-flight is only available for PDF files (or finished image folders).")
        with _PDFIUM_LOCK:
            res = run_preflight_check(target_pdf)
        from .vlm_ocr import assess_vlm_recommendation

        res["vlm_recommendation"] = assess_vlm_recommendation(
            input_kind="image_folder" if job.input_kind == "image_folder" else "pdf",
            preflight=res,
            toolset_dir=self.toolset_dir,
        )
        with self.lock:
            job.preflight = res
            if job.archetype in ("", "pending"):
                job.archetype = str(res.get("archetype") or job.archetype)
            self.logs.append(
                f"[Pre-flight] {job.filename}: route={res['recommended_route']} | "
                f"digital={res['born_digital_pct']}% | OCR_est={res['ocr_needed_pages_est']} pp. | "
                f"bookmarks={res['bookmarks_count']} | links={res['total_links']} | "
                f"bold_lines={res['typography_sample']['bold_lines']}"
            )
        return res

    def append_log(self, job: QueueItem | None, line: str) -> None:
        with self.lock:
            self.logs.append(line)
            if job is not None:
                if "[Forensics]" in line:
                    job.stage = "Forensics"
                elif "[OCR]" in line:
                    job.stage = "OCR"
                elif "[Hybrid] Phase A" in line or "[Hybrid Phase A]" in line:
                    job.stage = "ONNX Layout"
                elif "[Hybrid] Phase B" in line or "[Hybrid Phase B]" in line:
                    job.stage = "Masked OCR"
                elif "Stage-2 RapidOCR" in line:
                    job.stage = "Consensus OCR"
                elif "[Footnotes]" in line:
                    job.stage = "Footnotes"
                elif "[TOC]" in line:
                    job.stage = "TOC Recovery"
                elif "[VLM]" in line:
                    if "GLM-OCR" in line:
                        job.stage = "GLM-OCR"
                    elif "PaddleOCR-VL" in line:
                        job.stage = "PaddleOCR-VL"
                    else:
                        job.stage = "Local VLM"
                elif "[DONE]" in line:
                    job.stage = "Validated"

    def _register_pdf(self, p: Path) -> QueueItem | None:
        rp = p.resolve()
        if not rp.is_file() or rp.suffix.lower() != ".pdf":
            return None
        with self.lock:
            for j in self.jobs:
                if Path(j.pdf_path).resolve() == rp:
                    return j
            n_pages = 0
            try:
                with _PDFIUM_LOCK:
                    doc = open_pdf(rp)
                    try:
                        n_pages = len(doc)
                    finally:
                        doc.close()
            except Exception:
                n_pages = 0
            jid = f"job-{secrets.token_hex(4)}"
            item = QueueItem(
                job_id=jid,
                pdf_path=str(rp),
                filename=rp.name,
                n_pages=n_pages,
                size_mb=round(rp.stat().st_size / (1024 * 1024), 2),
            )
            self.jobs.append(item)
            self.jobs_by_id[jid] = item
            return item

    def add_files(self, paths: list[str]) -> list[dict[str, Any]]:
        added = []
        for raw in paths:
            item = self._register_pdf(Path(raw))
            if item is not None:
                added.append(asdict(item))
        if added:
            self._persist_queue_state()
        return added

    def add_folder(self, folder: str, recursive: bool = False) -> list[dict[str, Any]]:
        root = Path(folder)
        if not root.is_dir():
            return []
        globber = root.rglob("*.pdf") if recursive else root.glob("*.pdf")
        pdfs = [str(p) for p in sorted(globber)]
        if pdfs:
            return self.add_files(pdfs)
        # If no PDFs are present, fall back to registering the folder as a scanned-image book
        if discover_images(root, recursive=recursive):
            return self.add_image_folder(folder, recursive=recursive)
        return []

    def add_image_folder(self, folder: str, recursive: bool = False) -> list[dict[str, Any]]:
        root = Path(folder).resolve()
        if not root.is_dir():
            return []
        imgs = discover_images(root, recursive=recursive)
        if not imgs:
            return []
        with self.lock:
            for j in self.jobs:
                if Path(j.pdf_path).resolve() == root and j.input_kind == "image_folder":
                    return [asdict(j)]
            total_bytes = sum(p.stat().st_size for p in imgs if p.is_file())
            jid = f"job-{secrets.token_hex(4)}"
            item = QueueItem(
                job_id=jid,
                pdf_path=str(root),
                filename=f"{root.name} (images)",
                n_pages=len(imgs),
                size_mb=round(total_bytes / (1024 * 1024), 2),
                archetype="image_folder",
                input_kind="image_folder",
                recursive=recursive,
            )
            self.jobs.append(item)
            self.jobs_by_id[jid] = item
            res_list = [asdict(item)]
        self._persist_queue_state()
        return res_list

    def register_existing_result(self, pdf_path: str, epub_path: str, work_dir: str, report_path: str | None = None) -> QueueItem | None:
        """Load an already-converted job directly into the inspector (also helpful for smoke tests)."""
        item = self._register_pdf(Path(pdf_path))
        if item is None:
            return None
        with self.lock:
            item.status = "done"
            item.stage = "Loaded"
            item.output_epub = str(Path(epub_path).resolve())
            item.work_dir = str(Path(work_dir).resolve())
            if report_path and Path(report_path).is_file():
                try:
                    item.report = json.loads(Path(report_path).read_text(encoding="utf-8"))
                    item.archetype = item.report.get("forensics_summary", {}).get("archetype", item.report.get("mode", "done"))
                except Exception as exc:
                    record_pipeline_error("gui_server", "load_report_failed", exc, data_root=self.data_root, level="warn", extra={"file": Path(report_path).name})
        return item

    def remove_job(self, job_id: str) -> bool:
        with self.lock:
            if self.running and self.active_job_id == job_id:
                return False
            job = self.jobs_by_id.pop(job_id, None)
            if job is None:
                return False
            self.jobs = [j for j in self.jobs if j.job_id != job_id]
        self._persist_queue_state()
        return True

    def clear_queue(self) -> None:
        with self.lock:
            if self.running:
                self.jobs = [j for j in self.jobs if j.job_id == self.active_job_id]
                self.jobs_by_id = {j.job_id: j for j in self.jobs}
            else:
                self.jobs.clear()
                self.jobs_by_id.clear()
        self._persist_queue_state()

    @staticmethod
    def _sanitize_override_opts(raw: dict[str, Any] | None) -> dict[str, Any]:
        if not isinstance(raw, dict):
            return {}
        allowed = (
            "preset", "mode", "ocr_engine", "ocr_mode",
            "dpi", "workers", "bleed_clean", "dewarp", "no_covers", "use_cache",
        )
        out: dict[str, Any] = {}
        for k in allowed:
            if k not in raw or raw[k] is None or raw[k] == "":
                continue
            v = raw[k]
            if k in ("dpi", "workers"):
                try:
                    out[k] = int(v)
                except (TypeError, ValueError):
                    continue
            elif k in ("dewarp", "no_covers", "use_cache"):
                out[k] = bool(v)
            else:
                out[k] = str(v)
        return out

    @staticmethod
    def _resolve_exec_options(base_opts: dict[str, Any], override_opts: dict[str, Any] | None = None) -> dict[str, Any]:
        merged = dict(base_opts)
        if override_opts:
            for k, v in override_opts.items():
                if v is not None and v != "":
                    merged[k] = v
        preset_name = str(merged.get("preset", "auto"))
        if preset_name not in PRESET_NAMES:
            preset_name = "auto"
        resolved = resolve_preset_options(
            preset_name,
            {
                "mode": merged.get("mode"),
                "ocr_mode": merged.get("ocr_mode"),
                "ocr_engine": merged.get("ocr_engine"),
                "dpi": int(merged["dpi"]) if merged.get("dpi") not in (None, "") else None,
                "bleed_strength": merged.get("bleed_clean"),
                "do_dewarp": merged.get("dewarp") if "dewarp" in merged else None,
                "no_covers": merged.get("no_covers") if "no_covers" in merged else None,
            },
        )
        mode = str(resolved.get("mode", "auto"))
        if mode not in ("auto", "reflow", "hybrid", "fxl", "fxl-editorial", "html"):
            mode = "auto"
        ocr_mode = str(resolved.get("ocr_mode", "always"))
        if ocr_mode not in ("always", "auto", "embedded"):
            ocr_mode = "always"
        ocr_engine = str(resolved.get("ocr_engine", "auto")).lower()
        if ocr_engine not in ("auto", "glm-ocr", "paddle-vl", "vlm", "classic"):
            ocr_engine = "auto"
        dpi = max(120, min(400, int(resolved.get("dpi", 280))))
        workers = max(1, min(16, int(merged.get("workers", max(1, min(8, (os.cpu_count() or 4) - 2))))))
        do_dewarp = bool(resolved.get("do_dewarp", False))
        bleed_clean = "strong" if resolved.get("bleed_strength") == "strong" else "soft"
        no_covers = bool(resolved.get("no_covers", False))
        use_cache = bool(merged.get("use_cache", True))
        return {
            "mode": mode,
            "ocr_mode": ocr_mode,
            "ocr_engine": ocr_engine,
            "dpi": dpi,
            "workers": workers,
            "do_dewarp": do_dewarp,
            "bleed_clean": bleed_clean,
            "no_covers": no_covers,
            "use_cache": use_cache,
            "preprocess_photos": bool(resolved.get("preprocess_photos", True)),
            "skip_blank_pages": bool(resolved.get("skip_blank_pages", True)),
            "photo_bleed_clip": bool(resolved.get("photo_bleed_clip", False)),
        }

    def retry_job(
        self,
        job_id: str,
        config_override: dict[str, Any] | None = None,
        *,
        move_to_end: bool = True,
        auto_start: bool = False,
        global_opts: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean_override = self._sanitize_override_opts(config_override)
        with self.lock:
            job = self.jobs_by_id.get(job_id)
            if job is None:
                return {"ok": False, "error": f"Unknown job_id: {job_id}"}
            if job.status == "running" or (self.running and self.active_job_id == job_id):
                return {"ok": False, "error": "Cannot retry a job that is currently running."}
            job.status = "queued"
            job.stage = "Queued (Retry)"
            job.error = ""
            job.elapsed_s = 0.0
            job.retry_count += 1
            job.config_override = clean_override
            if move_to_end and job in self.jobs:
                self.jobs.remove(job)
                self.jobs.append(job)
            cfg_summary = ", ".join(f"{k}={v}" for k, v in clean_override.items()) or "default queue config"
            self.logs.append(f"[UI] Re-queued {job.filename} (retry #{job.retry_count}; {cfg_summary})")
            already_running = self.running
            base_start_opts = dict(global_opts) if isinstance(global_opts, dict) and global_opts else dict(self.saved_options)
            retry_n = job.retry_count
        self._persist_queue_state()
        started = False
        if auto_start and not already_running:
            started = self.start_queue(base_start_opts)
        return {
            "ok": True,
            "job_id": job_id,
            "retry_count": retry_n,
            "config_override": clean_override,
            "started": started,
            "already_running": already_running,
        }

    def start_queue(self, opts: dict[str, Any]) -> bool:
        with self.lock:
            if self.running:
                return False
            if opts.get("output_dir"):
                self.output_dir = Path(str(opts["output_dir"]))
            self.running = True
            self.stop_requested = False

        self.save_options(opts)
        base_opts = dict(opts)

        def _runner() -> None:
            try:
                apply_toolset_env(self.toolset_dir)
                self.output_dir.mkdir(parents=True, exist_ok=True)
                while True:
                    with self.lock:
                        if self.stop_requested:
                            break
                        nxt = next((j for j in self.jobs if j.status == "queued"), None)
                        if nxt is None:
                            break
                        nxt.status = "running"
                        nxt.stage = "Forensics"
                        nxt.error = ""
                        self.active_job_id = nxt.job_id
                        job_override = dict(nxt.config_override)
                    eff = self._resolve_exec_options(base_opts, job_override)
                    t0 = time.time()
                    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(nxt.pdf_path).stem).strip("_") or nxt.job_id
                    out_epub = self.output_dir / f"{stem}.epub"
                    work_dir = self.output_dir / "_work" / stem
                    with self.lock:
                        nxt.output_epub = str(out_epub)
                        nxt.work_dir = str(work_dir)
                    cap = _LogCaptureStream(self, nxt)
                    try:
                        with redirect_stdout(cap):
                            if nxt.input_kind == "image_folder":
                                rep = convert_image_folder_to_epub(
                                    Path(nxt.pdf_path),
                                    out_epub,
                                    work_dir,
                                    mode=eff["mode"],
                                    ocr_mode=eff["ocr_mode"],
                                    dpi=eff["dpi"],
                                    workers=eff["workers"],
                                    use_cache=eff["use_cache"],
                                    do_dewarp=eff["do_dewarp"],
                                    bleed_strength=eff["bleed_clean"],
                                    redact_paths=True,
                                    recursive=nxt.recursive,
                                    preprocess_photos=eff["preprocess_photos"],
                                    skip_blank_pages=eff["skip_blank_pages"],
                                    no_covers=eff["no_covers"],
                                    photo_bleed_clip=eff["photo_bleed_clip"],
                                    ocr_engine=eff["ocr_engine"],
                                    toolset_dir=self.toolset_dir,
                                )
                            elif eff["mode"] == "html":
                                from .html_export import export_designed_html
                                from .spread_split import maybe_split_horizontal_spreads

                                sp_h = maybe_split_horizontal_spreads(Path(nxt.pdf_path), work_dir, use_cache=eff["use_cache"])
                                out_html = out_epub.with_suffix(".html")
                                rep = export_designed_html(
                                    Path(sp_h.active_pdf),
                                    out_html,
                                    dpi=max(110, min(220, eff["dpi"] if eff["dpi"] <= 220 else 150)),
                                )
                                out_epub = out_html
                            else:
                                rep = run_pipeline(
                                    Path(nxt.pdf_path),
                                    out_epub,
                                    work_dir,
                                    mode=eff["mode"],
                                    ocr_mode=eff["ocr_mode"],
                                    dpi=eff["dpi"],
                                    workers=eff["workers"],
                                    use_cache=eff["use_cache"],
                                    do_dewarp=eff["do_dewarp"],
                                    bleed_strength=eff["bleed_clean"],
                                    redact_paths=True,
                                    no_covers=eff["no_covers"],
                                )
                        cap.flush()
                        with self.lock:
                            nxt.status = "done"
                            nxt.stage = "Done"
                            nxt.report = rep
                            nxt.audit = rep.get("text_audit", {}) if isinstance(rep.get("text_audit"), dict) else {}
                            nxt.archetype = rep.get("forensics_summary", {}).get("archetype", rep.get("mode", ""))
                            nxt.elapsed_s = round(time.time() - t0, 1)
                            # Invalidate cached viewer indexes for refreshed job
                            self._hybrid_cache_mem.pop(nxt.job_id, None)
                            self._ocr_cache_mem.pop(nxt.job_id, None)
                            for k in [ck for ck in self._rgb_lru if ck[0] == nxt.job_id]:
                                self._rgb_lru.pop(k, None)
                            self._persist_queue_state()
                    except Exception as exc:
                        cap.flush()
                        record_pipeline_error(
                            "gui_server",
                            "job_failed",
                            exc,
                            data_root=self.data_root,
                            level="error",
                            include_traceback=True,
                            extra={"filename": nxt.filename, "config": eff},
                        )
                        with self.lock:
                            nxt.status = "error"
                            nxt.stage = "Error"
                            nxt.error = str(exc)
                            nxt.elapsed_s = round(time.time() - t0, 1)
                            self.logs.append(f"[ERROR] {nxt.filename}: {exc}")
                        self._persist_queue_state()
            finally:
                with self.lock:
                    self.running = False
                    self.active_job_id = ""
                    self.stop_requested = False

        self.worker_thread = threading.Thread(target=_runner, daemon=True)
        self.worker_thread.start()
        return True

    def stop_queue(self) -> None:
        with self.lock:
            self.stop_requested = True
            self.logs.append("[UI] Stop requested — active book will finish cleanly before stopping.")

    def start_toolset_download(
        self,
        asset_ids: list[str] | None = None,
        force: bool = False,
        source_index: int | None = None,
        include_vlm: bool = False,
        vlm_model: str = "glm-ocr",
    ) -> bool:
        with self.lock:
            if self.dl_running:
                return False
            self.dl_running = True
            self.dl_progress = {"status": "downloading", "pct": 0.0, "label": "Starting...", "results": [], "error": ""}

        def _cb(evt: dict[str, Any]) -> None:
            with self.lock:
                self.dl_progress.update({
                    "status": "downloading",
                    "asset_id": evt.get("asset_id", ""),
                    "label": evt.get("label", ""),
                    "pct": evt.get("pct", 0.0),
                    "downloaded": evt.get("downloaded", 0),
                    "total": evt.get("total", 0),
                })

        def _dl() -> None:
            try:
                res = download_optimal_toolset(
                    self.toolset_dir,
                    asset_ids=asset_ids,
                    force=force,
                    source_index=source_index,
                    include_vlm=include_vlm,
                    vlm_model=vlm_model,
                    progress_cb=_cb,
                )
                with self.lock:
                    self.dl_progress = {"status": "done", "pct": 100.0, "label": "Complete", "results": res, "error": ""}
            except Exception as exc:
                with self.lock:
                    self.dl_progress = {"status": "error", "pct": 0.0, "label": "Failed", "results": [], "error": str(exc)}
            finally:
                with self.lock:
                    self.dl_running = False

        threading.Thread(target=_dl, daemon=True).start()
        return True

    def get_state_snapshot(self) -> dict[str, Any]:
        from .vlm_ocr import assess_vlm_recommendation, is_glm_ocr_available, is_paddleocr_vl_available

        glm_ok = is_glm_ocr_available(self.toolset_dir)
        paddle_ok = is_paddleocr_vl_available(self.toolset_dir)
        vlm_status = {
            "glm_ocr": glm_ok,
            "paddle_vl": paddle_ok,
            "default_engine": "glm-ocr" if glm_ok else ("paddle-vl" if paddle_ok else "classic"),
        }
        with self.lock:
            jobs_out = []
            for j in self.jobs:
                vlm_rec = None
                if j.input_kind == "image_folder":
                    vlm_rec = assess_vlm_recommendation(input_kind="image_folder", toolset_dir=self.toolset_dir)
                elif j.preflight and isinstance(j.preflight.get("vlm_recommendation"), dict):
                    vlm_rec = dict(j.preflight["vlm_recommendation"])
                    vlm_rec["installed"] = glm_ok
                jobs_out.append(
                    {
                        "job_id": j.job_id,
                        "filename": j.filename,
                        "n_pages": j.n_pages,
                        "source_pages": j.n_pages,
                        "kept_pages": int((j.report.get("image_folder_summary") or {}).get("kept_pages") or j.n_pages),
                        "has_inspect_pdf": bool(self._resolve_job_pdf(j)),
                        "size_mb": j.size_mb,
                        "archetype": j.archetype,
                        "input_kind": j.input_kind,
                        "status": j.status,
                        "stage": j.stage,
                        "elapsed_s": j.elapsed_s,
                        "error": j.error,
                        "config_override": dict(j.config_override) if j.config_override else {},
                        "retry_count": j.retry_count,
                        "has_epub": bool(j.output_epub and Path(j.output_epub).is_file()),
                        "has_hybrid_cache": bool(j.work_dir and (Path(j.work_dir) / "hybrid_cache.jsonl").is_file()),
                        "has_ocr_cache": bool(j.work_dir and (Path(j.work_dir) / "ocr_cache.jsonl").is_file()),
                        "panoramas": self._list_panoramas(j),
                        "recovery_pages": sorted({int(e["pdf_page"]) for e in j.report.get("recovery_events", []) if "pdf_page" in e}),
                        "audit_ok": j.audit.get("ok") if j.audit else (j.report.get("text_audit", {}).get("ok") if isinstance(j.report.get("text_audit"), dict) and "ok" in j.report.get("text_audit", {}) else None),
                        "audit_flagged_pages_count": (j.audit or j.report.get("text_audit") or {}).get("flagged_pages_count", 0),
                        "audit_flagged_files_count": (j.audit or j.report.get("text_audit") or {}).get("flagged_files_count", 0),
                        "audit_flagged_pages": sorted({
                            max(1, int(fp["printed_page"]) + int(j.report.get("offset_pdf_minus_printed", 0) or 0))
                            for fp in (j.audit or j.report.get("text_audit") or {}).get("flagged_pages", [])
                            if "printed_page" in fp
                        }),
                        "preflight": j.preflight if j.preflight else None,
                        "vlm_recommendation": vlm_rec,
                        "epubcheck": j.report.get("epubcheck", {}),
                        "mode": j.report.get("mode", ""),
                        "words": j.report.get("total_body_words", 0),
                        "toc_links": j.report.get("toc_links_created", None),
                        "toc_total": j.report.get("toc_parsed_count", None),
                        "fn_links": j.report.get("footnote_links_created", None),
                        "fn_total": j.report.get("footnotes_isolated", None),
                        "figures": j.report.get("figures_extracted", None),
                        "epub_size_mb": j.report.get("epub", {}).get("size_mb", None),
                    }
                )
            return {
                "version": __version__,
                "running": self.running,
                "active_job_id": self.active_job_id,
                "output_dir": str(self.output_dir),
                "toolset_dir": str(self.toolset_dir),
                "data_root": str(self.data_root),
                "is_portable": is_portable_install(),
                "is_frozen": bool(getattr(sys, "frozen", False)),
                "saved_options": dict(self.saved_options),
                "install_state": {
                    "installed_version": self.install_state.get("installed_version", ""),
                    "selected_preset": self.install_state.get("selected_preset", "recommended"),
                    "wizard_completed": bool(self.install_state.get("wizard_completed", False)),
                    "last_update_check": self.install_state.get("last_update_check", ""),
                },
                "update_info": self.update_info,
                "update_progress": dict(self.update_progress),
                "vlm_status": vlm_status,
                "jobs": jobs_out,
                "logs": list(self.logs)[-150:],
            }

    def _list_panoramas(self, job: QueueItem) -> list[str]:
        if not job.work_dir:
            return []
        fdir = Path(job.work_dir) / "figures"
        if not fdir.is_dir():
            return []
        return sorted(p.name for p in fdir.glob("pano_*.jpg"))

    def _load_hybrid_cache(self, job: QueueItem) -> dict[int, dict[str, Any]]:
        if job.job_id in self._hybrid_cache_mem:
            return self._hybrid_cache_mem[job.job_id]
        data: dict[int, dict[str, Any]] = {}
        if job.work_dir:
            p = Path(job.work_dir) / "hybrid_cache.jsonl"
            data = load_jsonl_cache_records(p, "pdf_page", component="gui_hybrid_cache")
        self._hybrid_cache_mem[job.job_id] = data
        return data

    def _load_ocr_cache(self, job: QueueItem) -> dict[int, dict[str, Any]]:
        if job.job_id in self._ocr_cache_mem:
            return self._ocr_cache_mem[job.job_id]
        data: dict[int, dict[str, Any]] = {}
        if job.work_dir:
            p = Path(job.work_dir) / "ocr_cache.jsonl"
            data = load_jsonl_cache_records(p, "pdf_page", component="gui_ocr_cache")
        self._ocr_cache_mem[job.job_id] = data
        return data

    def render_page_image_bytes(self, job_id: str, page_1based: int, layer: str = "raw", dpi: int = 140) -> tuple[bytes, str, int, int]:
        with self.lock:
            job = self.jobs_by_id.get(job_id)
        if job is None:
            raise FileNotFoundError("Unknown job_id")
        dpi = max(72, min(260, int(dpi)))
        cache_key = (job_id, page_1based, dpi)
        with self.lock:
            cached = self._rgb_lru.get(cache_key)
            if cached is not None:
                self._rgb_lru.move_to_end(cache_key)
                rgb = cached
            else:
                rgb = None
        if rgb is None:
            pdf_target = self._resolve_job_pdf(job)
            if not pdf_target:
                raise FileNotFoundError("No assembled PDF available yet for this image folder — run conversion first.")
            with _PDFIUM_LOCK:
                doc = open_pdf(pdf_target)
                try:
                    idx = max(0, min(len(doc) - 1, page_1based - 1))
                    rgb = render_page_rgb(doc, idx, dpi=dpi)
                finally:
                    doc.close()
            with self.lock:
                self._rgb_lru[cache_key] = rgb
                self._rgb_lru.move_to_end(cache_key)
                while len(self._rgb_lru) > 8:
                    self._rgb_lru.popitem(last=False)
        h, w = rgb.shape[:2]

        if layer == "bgnorm":
            gray = normalize_background_gray(rgb, sigma=31.0, suppress_bleed=True, bleed_strength="soft")
            out_rgb = np.stack([gray, gray, gray], axis=-1)
        elif layer in ("masked", "overlay"):
            out_rgb = rgb.copy()
            hyb = self._load_hybrid_cache(job).get(page_1based)
            ocr = self._load_ocr_cache(job).get(page_1based)
            if layer == "masked" and hyb:
                lh = max(1.0, float(hyb.get("img_h") or h))
                lw = max(1.0, float(hyb.get("img_w") or w))
                sx, sy = w / lw, h / lh
                for fg in hyb.get("figures", []):
                    x0, y0, x1, y1 = fg["bbox_px"]
                    out_rgb[max(0, int(y0 * sy)):min(h, int(y1 * sy)), max(0, int(x0 * sx)):min(w, int(x1 * sx))] = 255
                gray = normalize_background_gray(out_rgb, sigma=31.0, suppress_bleed=True, bleed_strength="soft")
                out_rgb = np.stack([gray, gray, gray], axis=-1)
            elif layer == "overlay":
                canvas = out_rgb.copy()
                if hyb:
                    lh = max(1.0, float(hyb.get("img_h") or h))
                    lw = max(1.0, float(hyb.get("img_w") or w))
                    sx, sy = w / lw, h / lh
                    for fg in hyb.get("figures", []):
                        x0, y0, x1, y1 = fg["bbox_px"]
                        p0 = (max(0, int(x0 * sx)), max(0, int(y0 * sy)))
                        p1 = (min(w - 1, int(x1 * sx)), min(h - 1, int(y1 * sy)))
                        sub = canvas[p0[1]:p1[1], p0[0]:p1[0]]
                        if sub.size:
                            tint = np.full_like(sub, (245, 158, 11))
                            canvas[p0[1]:p1[1], p0[0]:p1[0]] = (sub * 0.78 + tint * 0.22).astype(np.uint8)
                        cv2.rectangle(canvas, p0, p1, (217, 119, 6), 2)
                    for cb in hyb.get("raw_caption_boxes", []):
                        x0, y0, x1, y1 = cb
                        cv2.rectangle(canvas, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), (13, 148, 136), 2)
                # Live cross-reference lines + styles + PDF links (works even BEFORE running conversion!)
                live_pw, live_ph = float(w), float(h)
                live_links: list[dict[str, Any]] = []
                line_src = hyb if hyb else ocr
                draw_lines: list[dict[str, Any]] = []
                if line_src:
                    live_pw = max(1.0, float(line_src.get("width_pt") or line_src.get("width") or w))
                    live_ph = max(1.0, float(line_src.get("height_pt") or line_src.get("height") or h))
                    draw_lines = list(line_src.get("lines", []))
                try:
                    with _PDFIUM_LOCK:
                        doc_lk = open_pdf(self._resolve_job_pdf(job))
                        try:
                            idx_lk = max(0, min(len(doc_lk) - 1, page_1based - 1))
                            if not draw_lines:
                                live_pw, live_ph, emb = extract_embedded_lines(doc_lk, idx_lk)
                                draw_lines = [asdict(ln) for ln in emb]
                            live_links = extract_page_links(doc_lk, idx_lk)
                        finally:
                            doc_lk.close()
                except Exception as exc:
                    record_pipeline_error("gui_server", "overlay_links_failed", exc, data_root=self.data_root, level="warn", extra={"pdf_page": page_1based})
                lx, ly = w / max(1.0, live_pw), h / max(1.0, live_ph)
                norm = self._get_normalizer()
                for ln in draw_lines:
                    p0 = (max(0, int(ln["x0"] * lx)), max(0, int(ln["y0"] * ly)))
                    p1 = (min(w - 1, int(ln["x1"] * lx)), min(h - 1, int(ln["y1"] * ly)))
                    t_ln = str(ln.get("text", ""))
                    if t_ln and detect_letter_spacing_anomaly(t_ln, norm)["flagged"]:
                        cv2.rectangle(canvas, p0, p1, (220, 38, 38), 2)
                    elif ln.get("is_bold"):
                        cv2.rectangle(canvas, p0, p1, (168, 85, 247), 2)
                        tag = "B"
                        fs_ln = float(ln.get("font_size") or 0)
                        if fs_ln >= 15.0:
                            tag = f"H/{fs_ln:.0f}"
                        cv2.putText(canvas, tag, (p0[0], max(12, p0[1] - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (147, 51, 234), 1, cv2.LINE_AA)
                    elif ln.get("is_italic"):
                        cv2.rectangle(canvas, p0, p1, (6, 182, 212), 1)
                    else:
                        cv2.rectangle(canvas, p0, p1, (37, 99, 235), 1)
                for lk in live_links:
                    x0, y0, x1, y1 = lk["rect_tl"]
                    p0 = (max(0, int(x0 * lx)), max(0, int(y0 * ly)))
                    p1 = (min(w - 1, int(x1 * lx)), min(h - 1, int(y1 * ly)))
                    sub = canvas[p0[1]:p1[1], p0[0]:p1[0]]
                    if sub.size:
                        tint = np.full_like(sub, (16, 185, 129))
                        canvas[p0[1]:p1[1], p0[0]:p1[0]] = (sub * 0.72 + tint * 0.28).astype(np.uint8)
                    cv2.rectangle(canvas, p0, p1, (5, 150, 105), 2)
                    dp = lk.get("dest_page")
                    lbl = f"p.{dp}" if dp else "URL"
                    cv2.putText(canvas, lbl, (p0[0], max(12, p0[1] - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (4, 120, 87), 1, cv2.LINE_AA)
                out_rgb = canvas
        else:
            out_rgb = rgb

        buf = io.BytesIO()
        Image.fromarray(out_rgb).save(buf, format="JPEG", quality=86)
        return buf.getvalue(), "image/jpeg", w, h

    def render_panorama_bytes(self, job_id: str, name: str, variant: str = "eq") -> tuple[bytes, str]:
        with self.lock:
            job = self.jobs_by_id.get(job_id)
        if job is None or not job.work_dir:
            raise FileNotFoundError("Unknown job")
        if not re.fullmatch(r"pano_\d{3}_\d{3}\.jpg", name):
            raise ValueError("Invalid panorama filename")
        fdir = (Path(job.work_dir) / "figures").resolve()
        if variant == "eq":
            p = (fdir / name).resolve()
            if not p.is_file() or fdir not in p.parents:
                raise FileNotFoundError("Panorama missing")
            return p.read_bytes(), "image/jpeg"
        m = re.match(r"pano_(\d{3})_(\d{3})\.jpg", name)
        assert m is not None
        fl = fdir / f"fig_{m.group(1)}_1.jpg"
        fr = fdir / f"fig_{m.group(2)}_1.jpg"
        if not fl.is_file() or not fr.is_file():
            raise FileNotFoundError("Source spread halves missing")
        l_bgr = np.array(Image.open(fl).convert("RGB"))[:, :, ::-1].copy()
        r_bgr = np.array(Image.open(fr).convert("RGB"))[:, :, ::-1].copy()
        th = max(l_bgr.shape[0], r_bgr.shape[0])
        l_res = cv2.resize(l_bgr, (int(round(l_bgr.shape[1] * th / l_bgr.shape[0])), th), interpolation=cv2.INTER_AREA)
        r_res = cv2.resize(r_bgr, (int(round(r_bgr.shape[1] * th / r_bgr.shape[0])), th), interpolation=cv2.INTER_AREA)
        raw_bgr = np.hstack([l_res, r_res])
        if raw_bgr.shape[1] > 2000:
            raw_bgr = cv2.resize(raw_bgr, (2000, int(round(th * 2000.0 / raw_bgr.shape[1]))), interpolation=cv2.INTER_AREA)
        buf = io.BytesIO()
        Image.fromarray(raw_bgr[:, :, ::-1]).save(buf, format="JPEG", quality=88)
        return buf.getvalue(), "image/jpeg"

    def get_epub_page_html(self, job_id: str, pdf_page: int) -> dict[str, Any]:
        """Extract the EPUB3 HTML slice corresponding to a PDF page (with inline base64 images)."""
        with self.lock:
            job = self.jobs_by_id.get(job_id)
        if job is None or not job.output_epub or not Path(job.output_epub).is_file():
            return {"available": False, "html": "<p class='empty'>Run conversion first to preview EPUB output.</p>", "printed_page": None}

        offset = int(job.report.get("offset_pdf_minus_printed", 0) or 0)
        target_pg = max(1, pdf_page - offset)
        with zipfile.ZipFile(job.output_epub, "r") as zf:
            names = set(zf.namelist())
            css = zf.read("OEBPS/styles/book.css").decode("utf-8", errors="replace") if "OEBPS/styles/book.css" in names else ""
            matched_file = ""
            matched_body = ""
            for nm in sorted(n for n in names if n.startswith("OEBPS/ch_") and n.endswith(".xhtml")):
                c = zf.read(nm).decode("utf-8", errors="replace")
                if f'id="pg_{target_pg}"' in c:
                    matched_file = nm
                    matched_body = c
                    break
            if not matched_body:
                return {
                    "available": True,
                    "printed_page": target_pg,
                    "chapter": "",
                    "html": f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css} body{{padding:18px;background:#fff;color:#111;font-family:Georgia,serif;line-height:1.5;}}</style></head><body><p><em>No direct pagebreak anchor found for printed p. {target_pg} (PDF p. {pdf_page}).</em></p></body></html>",
                }
            # Slice between id="pg_{target_pg}" and the next pagebreak anchor
            pos = matched_body.find(f'id="pg_{target_pg}"')
            start_tag = matched_body.rfind("<", 0, pos)
            next_pb = re.search(r'id="pg_\d+"', matched_body[pos + 10 :])
            end_pos = (pos + 10 + next_pb.start()) if next_pb else matched_body.find("</body>")
            if next_pb:
                end_pos = matched_body.rfind("<", 0, end_pos)
            # Expand slightly back to enclosing <p>/<figure>/<h1> so fragment is clean
            block_start = max(matched_body.rfind("<p", 0, start_tag), matched_body.rfind("<figure", 0, start_tag), matched_body.rfind("<h", 0, start_tag))
            frag = matched_body[block_start if block_start >= 0 else start_tag : end_pos if end_pos > 0 else len(matched_body)]

            # Inline referenced images as data URIs so sandboxed srcdoc renders figures offline
            def _inline_img(m: re.Match[str]) -> str:
                src = m.group(1)
                zip_key = f"OEBPS/{src.lstrip('/')}"
                if zip_key in names:
                    mime = mimetypes.guess_type(zip_key)[0] or "image/jpeg"
                    b64 = base64.b64encode(zf.read(zip_key)).decode("ascii")
                    return f'src="data:{mime};base64,{b64}"'
                return m.group(0)

            frag = re.sub(r'src="([^"]+)"', _inline_img, frag)
            # Strip any script tags defensively (EPUBs shouldn't have any)
            frag = re.sub(r"<script\b[^>]*>.*?</script>", "", frag, flags=re.I | re.S)
            doc_html = (
                f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
                f"<style>{css}\nbody{{margin:0;padding:16px 20px;background:#fcfbf7;color:#1b1917;font-family:Georgia,serif;font-size:13.5px;line-height:1.48;}}\n"
                f"img{{max-width:100%;height:auto;border-radius:3px;}}\n"
                f".plate-ref{{font-size:11px;color:#0f766e;font-family:system-ui,sans-serif;}}\n"
                f"</style></head><body>{frag}</body></html>"
            )
            return {"available": True, "printed_page": target_pg, "chapter": Path(matched_file).name, "html": doc_html}

    def get_page_diff_summary(self, job_id: str, pdf_page: int) -> dict[str, Any]:
        with self.lock:
            job = self.jobs_by_id.get(job_id)
        if job is None:
            return {}
        hyb = self._load_hybrid_cache(job).get(pdf_page)
        ocr = self._load_ocr_cache(job).get(pdf_page)
        rec_ev = None
        if hyb and hyb.get("recovery_event"):
            rec_ev = hyb["recovery_event"]
        else:
            for ev in job.report.get("recovery_events", []):
                if int(ev.get("pdf_page", -1)) == pdf_page:
                    rec_ev = ev
                    break
        lines = (hyb or ocr or {}).get("lines", [])
        cache_key = (job_id, pdf_page)
        cached_links = self._page_links_cache.get(cache_key)
        live_links_cnt = cached_links if cached_links is not None else 0
        if not lines or cached_links is None:
            try:
                with _PDFIUM_LOCK:
                    doc_d = open_pdf(self._resolve_job_pdf(job))
                    try:
                        idx_d = max(0, min(len(doc_d) - 1, pdf_page - 1))
                        if not lines:
                            _pw, _ph, emb_d = extract_embedded_lines(doc_d, idx_d)
                            lines = [asdict(ln) for ln in emb_d]
                        live_links_cnt = len(extract_page_links(doc_d, idx_d))
                        self._page_links_cache[cache_key] = live_links_cnt
                    finally:
                        doc_d.close()
            except Exception as exc:
                record_pipeline_error("gui_server", "diff_summary_pdf_failed", exc, data_root=self.data_root, level="warn", extra={"pdf_page": pdf_page})
        avg_conf = round(sum(float(l.get("conf", 0)) for l in lines) / len(lines), 1) if lines else 0.0
        bold_cnt = sum(1 for l in lines if l.get("is_bold"))
        italic_cnt = sum(1 for l in lines if l.get("is_italic"))
        plain_joined = "\n".join(str(l.get("text", "")) for l in lines)
        spacing_anom = detect_letter_spacing_anomaly(plain_joined, self._get_normalizer()) if plain_joined else {"flagged": False}
        return {
            "pdf_page": pdf_page,
            "layer_mode": (hyb or {}).get("layer_mode", (ocr or {}).get("source", "live_vector" if lines else "raw")),
            "line_count": len(lines),
            "bold_lines": bold_cnt,
            "italic_lines": italic_cnt,
            "pdf_links": live_links_cnt,
            "avg_conf": avg_conf,
            "figure_count": len((hyb or {}).get("figures", [])),
            "score_embedded": (ocr or {}).get("score_embedded"),
            "score_tesseract": (ocr or {}).get("score_tesseract"),
            "recovery_event": rec_ev,
            "spacing_anomaly": spacing_anom,
            "plain_text_sample": "\n".join(str(l.get("text", "")) for l in lines[:18]),
        }


def make_handler(state: GuiAppState, native_api: Any | None = None) -> type[BaseHTTPRequestHandler]:
    sdir = _static_dir()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # keep console quiet

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, data: bytes, ctype: str, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _check_auth(self, qs: dict[str, list[str]]) -> bool:
            hdr = self.headers.get("X-PDF2EPUB-Token", "")
            qt = qs.get("token", [""])[0]
            return secrets.compare_digest(hdr, state.token) or secrets.compare_digest(qt, state.token)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 2_000_000:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/":
                html_txt = (sdir / "index.html").read_text(encoding="utf-8")
                html_txt = html_txt.replace("__SESSION_TOKEN__", html.escape(state.token)).replace("__APP_VERSION__", html.escape(__version__))
                self._send_bytes(
                    html_txt.encode("utf-8"),
                    "text/html; charset=utf-8",
                    extra_headers={
                        "Content-Security-Policy": (
                            "default-src 'self'; "
                            "img-src 'self' data: blob:; "
                            "font-src 'self' data: blob:; "
                            "style-src 'self' 'unsafe-inline' blob:; "
                            "script-src 'self'; "
                            "worker-src 'self' blob:; "
                            "frame-src 'self' data: blob: about:;"
                        )
                    },
                )
                return

            if path == "/wizard":
                html_txt = (sdir / "wizard.html").read_text(encoding="utf-8").replace("__SESSION_TOKEN__", html.escape(state.token))
                self._send_bytes(
                    html_txt.encode("utf-8"),
                    "text/html; charset=utf-8",
                    extra_headers={
                        "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self';"
                    },
                )
                return

            if path == "/favicon.svg":
                fp = (sdir / "favicon.svg").resolve()
                if fp.is_file() and sdir.resolve() in fp.parents:
                    self._send_bytes(fp.read_bytes(), "image/svg+xml")
                    return
                self._send_json({"error": "not found"}, 404)
                return

            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                if (
                    not rel
                    or rel.startswith("/")
                    or ".." in rel.split("/")
                    or "\\" in rel
                    or ":" in rel
                ):
                    self._send_json({"error": "bad path"}, 400)
                    return
                fp = (sdir / rel).resolve()
                sdir_res = sdir.resolve()
                if not fp.is_file() or sdir_res not in fp.parents:
                    self._send_json({"error": "not found"}, 404)
                    return
                low = fp.name.lower()
                if low.endswith((".js", ".mjs")):
                    ctype = "text/javascript; charset=utf-8"
                elif low.endswith(".css"):
                    ctype = "text/css; charset=utf-8"
                elif low.endswith(".svg"):
                    ctype = "image/svg+xml"
                else:
                    ctype = mimetypes.guess_type(fp.name)[0] or "application/octet-stream"
                self._send_bytes(fp.read_bytes(), ctype)
                return

            if not path.startswith("/api/"):
                self._send_json({"error": "not found"}, 404)
                return
            if not self._check_auth(qs):
                self._send_json({"error": "unauthorized"}, 403)
                return

            try:
                if path == "/api/state":
                    self._send_json(state.get_state_snapshot())
                elif path == "/api/presets":
                    self._send_json({"presets": list_presets_metadata()})
                elif path == "/api/toolset":
                    verify = qs.get("verify", ["0"])[0] == "1"
                    data = inspect_toolset(state.toolset_dir, verify_hashes=verify)
                    data["download"] = state.dl_progress
                    self._send_json(data)
                elif path == "/api/toolset/log":
                    self._send_json({"events": read_tool_events(state.toolset_dir, limit=150)})
                elif path == "/api/wizard/init":
                    self._send_json(state.get_wizard_state().get_init_payload())
                elif path == "/api/wizard/progress":
                    ws = state.get_wizard_state()
                    with ws.lock:
                        self._send_json(dict(ws.progress))
                elif path == "/api/updates/status":
                    self._send_json({"version": __version__, "update_info": state.update_info, "update_progress": dict(state.update_progress)})
                elif path == "/api/inspect/pdf-page":
                    jid = qs.get("job_id", [""])[0]
                    pg = int(qs.get("page", ["1"])[0])
                    layer = qs.get("layer", ["raw"])[0]
                    dpi = int(qs.get("dpi", ["140"])[0])
                    img_b, ctype, w, h = state.render_page_image_bytes(jid, pg, layer=layer, dpi=dpi)
                    self._send_bytes(img_b, ctype, extra_headers={"X-Image-Width": str(w), "X-Image-Height": str(h)})
                elif path == "/api/inspect/panorama":
                    jid = qs.get("job_id", [""])[0]
                    name = qs.get("name", [""])[0]
                    var = qs.get("variant", ["eq"])[0]
                    img_b, ctype = state.render_panorama_bytes(jid, name, variant=var)
                    self._send_bytes(img_b, ctype)
                elif path == "/api/inspect/epub-page":
                    jid = qs.get("job_id", [""])[0]
                    pg = int(qs.get("page", ["1"])[0])
                    self._send_json(state.get_epub_page_html(jid, pg))
                elif path == "/api/inspect/epub-meta":
                    jid = qs.get("job_id", [""])[0]
                    with state.lock:
                        job = state.jobs_by_id.get(jid)
                    if job is None or not job.output_epub or not Path(job.output_epub).is_file():
                        self._send_json({"available": False, "epub_name": "", "offset_pdf_minus_printed": None, "n_pages": 0, "kept_pages": 0})
                    else:
                        ep_p = Path(job.output_epub)
                        self._send_json({
                            "available": True,
                            "epub_name": ep_p.name,
                            "epub_size": ep_p.stat().st_size,
                            "offset_pdf_minus_printed": job.report.get("offset_pdf_minus_printed"),
                            "n_pages": int(job.n_pages or 0),
                            "kept_pages": int(job.report.get("kept_pages") or getattr(job, "kept_pages", 0) or job.n_pages or 0),
                        })
                elif path == "/api/inspect/epub-file":
                    jid = qs.get("job_id", [""])[0]
                    with state.lock:
                        job = state.jobs_by_id.get(jid)
                    if job is None or not job.output_epub or not Path(job.output_epub).is_file():
                        self._send_json({"error": "EPUB not available for this job"}, 404)
                    else:
                        ep_p = Path(job.output_epub)
                        self._send_bytes(
                            ep_p.read_bytes(),
                            "application/epub+zip",
                            extra_headers={"Cache-Control": "no-store"},
                        )
                elif path == "/api/inspect/diff-summary":
                    jid = qs.get("job_id", [""])[0]
                    pg = int(qs.get("page", ["1"])[0])
                    self._send_json(state.get_page_diff_summary(jid, pg))
                else:
                    self._send_json({"error": "unknown endpoint"}, 404)
            except FileNotFoundError as e:
                self._send_json({"error": str(e)}, 404)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            if not path.startswith("/api/"):
                self._send_json({"error": "not found"}, 404)
                return
            if not self._check_auth(qs):
                self._send_json({"error": "unauthorized"}, 403)
                return
            body = self._read_json()
            try:
                if path == "/api/queue/add-files":
                    paths = body.get("paths") or []
                    self._send_json({"added": state.add_files([str(p) for p in paths])})
                elif path == "/api/queue/add-folder":
                    folder = str(body.get("folder", ""))
                    rec = bool(body.get("recursive", False))
                    self._send_json({"added": state.add_folder(folder, recursive=rec)})
                elif path == "/api/queue/add-image-folder":
                    folder = str(body.get("folder", ""))
                    rec = bool(body.get("recursive", False))
                    self._send_json({"added": state.add_image_folder(folder, recursive=rec)})
                elif path == "/api/queue/remove":
                    self._send_json({"ok": state.remove_job(str(body.get("job_id", "")))})
                elif path == "/api/queue/retry":
                    res = state.retry_job(
                        str(body.get("job_id", "")),
                        body.get("config_override"),
                        move_to_end=bool(body.get("move_to_end", True)),
                        auto_start=bool(body.get("auto_start", False)),
                        global_opts=body.get("global_opts") if isinstance(body.get("global_opts"), dict) else None,
                    )
                    self._send_json(res, 200 if res.get("ok") else 400)
                elif path == "/api/queue/clear":
                    state.clear_queue()
                    self._send_json({"ok": True})
                elif path == "/api/jobs/start":
                    started = state.start_queue(body)
                    self._send_json({"started": started})
                elif path == "/api/jobs/stop":
                    state.stop_queue()
                    self._send_json({"ok": True})
                elif path == "/api/options/save":
                    self._send_json({"options": state.save_options(body)})
                elif path == "/api/wizard/start":
                    self._send_json({"started": state.get_wizard_state().start_install(body)})
                elif path == "/api/wizard/action":
                    self._send_json(
                        state.get_wizard_state().submit_action(
                            str(body.get("action", "")),
                            path=str(body.get("path", "")),
                            allow_alt_hash=bool(body.get("allow_alt_hash", False)),
                        )
                    )
                elif path == "/api/wizard/pick-file":
                    exts = [str(e) for e in (body.get("exts") or [])]
                    self._send_json({"path": state.get_wizard_state().pick_local_file(exts)})
                elif path == "/api/wizard/launch":
                    self._send_json({"ok": True})
                elif path == "/api/updates/check":
                    self._send_json(state.check_updates_now())
                elif path == "/api/updates/apply":
                    self._send_json({"started": state.start_update_apply()})
                elif path == "/api/toolset/download":
                    ids = body.get("asset_ids") or None
                    force = bool(body.get("force", False))
                    include_vlm = bool(body.get("include_vlm", False))
                    vlm_model = str(body.get("vlm_model", "glm-ocr"))
                    raw_si = body.get("source_index")
                    si = int(raw_si) if raw_si not in (None, "", "auto") else None
                    self._send_json({"started": state.start_toolset_download(ids, force=force, source_index=si, include_vlm=include_vlm, vlm_model=vlm_model)})
                elif path == "/api/toolset/import":
                    aid = str(body.get("asset_id", ""))
                    src_p = str(body.get("path", ""))
                    allow_alt = bool(body.get("allow_alt_hash", False))
                    try:
                        res = import_local_asset(aid, src_p, state.toolset_dir, allow_alt_hash=allow_alt)
                        self._send_json({"ok": True, **res})
                    except (ValueError, KeyError, FileNotFoundError) as exc:
                        self._send_json({"ok": False, "error": str(exc)}, 400)
                elif path == "/api/toolset/log/clear":
                    clear_tool_events(state.toolset_dir)
                    self._send_json({"ok": True})
                elif path == "/api/preflight":
                    jid = str(body.get("job_id", "")).strip()
                    if not jid:
                        self._send_json({"error": "Provide job_id"}, 400)
                        return
                    self._send_json(state.preflight_job(jid))
                elif path == "/api/audit/epub":
                    jid = str(body.get("job_id", "")).strip()
                    raw_path = str(body.get("path", "")).strip()
                    if jid:
                        with state.lock:
                            job = state.jobs_by_id.get(jid)
                        if job is None or not job.output_epub:
                            self._send_json({"error": "No output EPUB for job"}, 404)
                            return
                        res = state.audit_epub_file(job.output_epub, job_id=jid)
                        self._send_json(res)
                    elif raw_path:
                        res = state.audit_epub_file(raw_path)
                        self._send_json(res)
                    else:
                        self._send_json({"error": "Provide job_id or path"}, 400)
                elif path == "/api/dialog/pick-files" and native_api is not None:
                    self._send_json({"paths": native_api.pick_files()})
                elif path == "/api/dialog/pick-folder" and native_api is not None:
                    self._send_json({"folder": native_api.pick_folder()})
                elif path == "/api/dialog/pick-output" and native_api is not None:
                    self._send_json({"folder": native_api.pick_output_dir()})
                elif path == "/api/dialog/pick-epub" and native_api is not None:
                    self._send_json({"path": native_api.pick_epub()})
                elif path == "/api/dialog/pick-asset-file" and native_api is not None:
                    exts = [str(e) for e in (body.get("exts") or [])]
                    self._send_json({"path": native_api.pick_asset_file(exts)})
                else:
                    self._send_json({"error": "unknown endpoint"}, 404)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

    return Handler


def start_gui_server(state: GuiAppState, port: int = 0, native_api: Any | None = None) -> tuple[ThreadingHTTPServer, int]:
    srv = ThreadingHTTPServer(("127.0.0.1", int(port)), make_handler(state, native_api=native_api))
    actual_port = int(srv.server_address[1])
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, actual_port
