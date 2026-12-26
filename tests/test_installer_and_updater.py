"""Unit tests for Setup Wizard, hardware compatibility presets, persistent state, and in-place updater."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from unittest import mock

from pdf2epub_local.bootstrap import ASSET_MANIFEST
from pdf2epub_local.gui_server import GuiAppState, QueueItem, start_gui_server
from pdf2epub_local.install_state import (
    TOOL_GROUPS,
    expand_groups_to_asset_ids,
    load_install_state,
    resolve_recommended_preset,
    save_install_state,
)
from pdf2epub_local.updater import (
    _validate_https_url,
    build_apply_update_ps1,
    is_newer_version,
    parse_semver,
    parse_sha256sums,
    stage_in_place_update,
    verify_release_zip,
)
from pdf2epub_local.wizard_server import WizardState, start_wizard_server


class TestInstallerAndUpdater(unittest.TestCase):
    def test_hardware_recommended_preset_selection(self) -> None:
        p_cuda, g_cuda, _ = resolve_recommended_preset({"has_nvidia": True, "nvidia_vram_mb": 8192, "has_vulkan": True, "free_disk_gb": 20.0})
        self.assertEqual(p_cuda, "studio-cuda")
        self.assertIn("glm_ocr", g_cuda)
        self.assertIn("llama_cuda", g_cuda)

        p_vk, g_vk, _ = resolve_recommended_preset({"has_nvidia": False, "nvidia_vram_mb": 0, "has_vulkan": True, "free_disk_gb": 10.0})
        self.assertEqual(p_vk, "studio-vulkan")
        self.assertIn("glm_ocr", g_vk)
        self.assertIn("llama_vulkan", g_vk)
        self.assertNotIn("llama_cuda", g_vk)

        p_cpu, g_cpu, _ = resolve_recommended_preset({"has_nvidia": False, "nvidia_vram_mb": 0, "has_vulkan": False, "free_disk_gb": 10.0})
        self.assertEqual(p_cpu, "classic-light")
        self.assertEqual(g_cpu, ["core_onnx", "tessdata", "epubcheck"])

        p_low, _, _ = resolve_recommended_preset({"has_nvidia": True, "nvidia_vram_mb": 8192, "has_vulkan": True, "free_disk_gb": 1.2})
        self.assertEqual(p_low, "classic-light")

    def test_tool_groups_map_to_real_manifest_assets(self) -> None:
        manifest_ids = {a.asset_id for a in ASSET_MANIFEST}
        all_ids = expand_groups_to_asset_ids([g["id"] for g in TOOL_GROUPS])
        self.assertTrue(all_ids)
        for aid in all_ids:
            self.assertIn(aid, manifest_ids, f"Unknown asset_id in TOOL_GROUPS: {aid}")

    def test_install_state_and_gui_queue_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ts = root / "toolset"
            dr = root
            save_install_state({"wizard_completed": True, "installed_version": "2.1.0", "selected_preset": "studio-cuda"}, dr)
            loaded = load_install_state(dr)
            self.assertTrue(loaded["wizard_completed"])
            self.assertEqual(loaded["selected_preset"], "studio-cuda")

            s1 = GuiAppState(toolset_dir=ts, data_root=dr)
            s1.save_options({"preset": "photographed-pages", "ocr_engine": "glm-ocr", "dpi": 240, "output_dir": str(root / "epubs")})
            s1.jobs.append(QueueItem(
                job_id="hist-1",
                pdf_path="book.pdf",
                filename="book.pdf",
                n_pages=120,
                size_mb=4.2,
                archetype="text_reflowable_1col",
                status="done",
                stage="Done",
                report={"epubcheck": {"ok": True, "errors": 0, "warnings": 0}, "total_body_words": 42000},
            ))
            s1._persist_queue_state()

            # Simulate restart / post-update launch on the same persistent data_root
            s2 = GuiAppState(toolset_dir=ts, data_root=dr)
            self.assertEqual(s2.saved_options["preset"], "photographed-pages")
            self.assertEqual(s2.saved_options["ocr_engine"], "glm-ocr")
            self.assertEqual(len(s2.jobs), 1)
            self.assertEqual(s2.jobs[0].filename, "book.pdf")
            self.assertEqual(s2.jobs[0].report["total_body_words"], 42000)

    def test_updater_semver_allowlist_sha_and_staging(self) -> None:
        self.assertEqual(parse_semver("v2.1.0"), (2, 1, 0))
        self.assertTrue(is_newer_version("v2.2.0", "2.1.0"))
        self.assertFalse(is_newer_version("2.1.0", "2.1.0"))
        self.assertFalse(is_newer_version("v2.0.9", "2.1.0"))

        _validate_https_url("https://api.github.com/repos/pokeheadroom/pdf2epub-local/releases/latest")
        _validate_https_url("https://github.com/pokeheadroom/pdf2epub-local/releases/download/v2.1.0/pdf2epub-local-v2.1.0-win-x64-portable.zip")
        with self.assertRaises(ValueError):
            _validate_https_url("http://github.com/a/b")
        with self.assertRaises(ValueError):
            _validate_https_url("https://evil.example.com/a.zip")

        sums = parse_sha256sums("a" * 64 + "  pdf2epub-local-v2.1.0-win-x64-portable.zip\n")
        self.assertEqual(sums["pdf2epub-local-v2.1.0-win-x64-portable.zip"], "a" * 64)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good_zip = root / "good.zip"
            with zipfile.ZipFile(good_zip, "w") as z:
                z.writestr("pdf2epub-local-gui.exe", b"MZ_STUB")
                z.writestr(".portable", b"portable")
            good_sha = hashlib.sha256(good_zip.read_bytes()).hexdigest()
            self.assertTrue(verify_release_zip(good_zip, expected_sha256=good_sha)["ok"])
            with self.assertRaises(ValueError):
                verify_release_zip(good_zip, expected_sha256="b" * 64)

            bad_trav = root / "trav.zip"
            with zipfile.ZipFile(bad_trav, "w") as z:
                z.writestr("../evil.exe", b"nope")
            with self.assertRaises(ValueError):
                verify_release_zip(bad_trav)

            inst_dir = root / "app"
            inst_dir.mkdir()
            staged = stage_in_place_update(good_zip, inst_dir, new_version="2.2.0", pid_to_wait=0, relaunch=False, launch_helper=False, work_dir=root / "upd")
            self.assertTrue(staged["ok"])
            ps_txt = Path(staged["script_path"]).read_text(encoding="utf-8")
            self.assertIn("robocopy", ps_txt)
            self.assertIn("DisplayVersion", ps_txt)

            # Portable preservation script leaves toolset, data, .portable untouched
            ps_port = build_apply_update_ps1(staged_dir=Path(staged["staged_dir"]), install_dir=inst_dir, pid_to_wait=0, new_version="2.2.0", preserve_portable=True, relaunch=False)
            self.assertIn("'toolset'", ps_port)
            self.assertIn("'data'", ps_port)
            self.assertIn("'.portable'", ps_port)

    def test_wizard_server_auth_and_gpu_compatibility_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_caps = {
                "has_nvidia": False, "nvidia_gpu_name": "", "nvidia_vram_mb": 0,
                "cuda_compatible": False, "has_vulkan": True, "free_disk_gb": 15.0,
                "tesseract_found": True, "java_found": False,
                "recommended_preset_id": "studio-vulkan",
                "recommended_groups": ["core_onnx", "tessdata", "epubcheck", "glm_ocr", "llama_vulkan"],
                "recommended_reason": "Vulkan recommended",
            }
            with mock.patch("pdf2epub_local.wizard_server.detect_system_capabilities", return_value=fake_caps):
                ws = WizardState(mode="install", install_dir=root / "inst", data_root=root / "data")
            srv, port = start_wizard_server(ws, port=0)
            try:
                base = f"http://127.0.0.1:{port}"
                html_txt = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
                self.assertIn("Setup Wizard", html_txt)
                self.assertIn("/favicon.svg", html_txt)
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/api/wizard/init")
                self.assertEqual(ctx.exception.code, 403)
                req = urllib.request.Request(f"{base}/api/wizard/init", headers={"X-PDF2EPUB-Token": ws.token})
                data = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
                by_id = {g["id"]: g for g in data["groups"]}
                self.assertFalse(by_id["llama_cuda"]["compatible"])
                self.assertTrue(by_id["llama_vulkan"]["compatible"])
                self.assertEqual(data["capabilities"]["recommended_preset_id"], "studio-vulkan")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_gui_server_wizard_and_update_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state = GuiAppState(output_dir=root / "out", toolset_dir=root / "ts", data_root=root)
            srv, port = start_gui_server(state, port=0)
            try:
                base = f"http://127.0.0.1:{port}"
                hdr = {"X-PDF2EPUB-Token": state.token, "Content-Type": "application/json"}
                wiz_html = urllib.request.urlopen(f"{base}/wizard").read().decode("utf-8")
                self.assertIn("Setup Wizard", wiz_html)
                req = urllib.request.Request(f"{base}/api/options/save", data=json.dumps({"preset": "born-digital", "dpi": 220}).encode("utf-8"), headers=hdr, method="POST")
                saved = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
                self.assertEqual(saved["options"]["preset"], "born-digital")
                req2 = urllib.request.Request(f"{base}/api/updates/status", headers={"X-PDF2EPUB-Token": state.token})
                ust = json.loads(urllib.request.urlopen(req2).read().decode("utf-8"))
                from pdf2epub_local import __version__ as _cur_ver
                self.assertEqual(ust["version"], _cur_ver)
            finally:
                srv.shutdown()
                srv.server_close()


    def test_download_asset_gguf_and_jinja_validate_real_extension(self) -> None:
        """Regression test for v2.1.0 bug where `.part` failed extension validation for `.gguf`/`.jinja`."""
        import io
        from pdf2epub_local.bootstrap import download_asset

        for aid, payload, sha in (
            ("glm_ocr_q8_model", b"GGUF" + b"\x00" * 64, "45bc244a6446aff850521dc41f18bc8d7105ad5f0c2c8c28af04e7cc4f4d50b1"),
            ("paddleocr_vl_16_template", b"{{ messages }}", "1369e43952c7a84e834be95732d65111e96cbefe30aa32a4826eca344f5ef939"),
        ):
            with tempfile.TemporaryDirectory() as td:
                class _Resp:
                    headers = {"Content-Length": str(len(payload))}
                    def __init__(self) -> None:
                        self._b = io.BytesIO(payload)
                    def read(self, n: int = -1) -> bytes:
                        return self._b.read(n)
                    def __enter__(self): return self
                    def __exit__(self, *a): return None
                class _Op:
                    def open(self, req, timeout=60): return _Resp()
                with mock.patch("urllib.request.build_opener", return_value=_Op()):
                    with mock.patch("pdf2epub_local.bootstrap.compute_sha256", return_value=sha):
                        res = download_asset(aid, Path(td), force=True)
                self.assertEqual(res["status"], "downloaded")

    def test_wizard_recovery_skip_and_import_local_file(self) -> None:
        import time
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_gguf = root / "local_glm.gguf"
            fake_gguf.write_bytes(b"GGUF" + b"\x00" * 128)
            ws = WizardState(mode="modify", install_dir=root / "app", data_root=root / "data")
            ws.toolset_dir = root / "ts"

            def _fake_dl(aid, *a, **kw):
                if aid == "glm_ocr_q8_model":
                    raise RuntimeError("Simulated mirror outage")
                if aid == "glm_ocr_q8_mmproj":
                    raise RuntimeError("Simulated mirror outage 2")
                return {"status": "downloaded", "mirror": "mock"}

            with mock.patch("pdf2epub_local.wizard_server.download_asset", side_effect=_fake_dl):
                with mock.patch("pdf2epub_local.bootstrap.compute_sha256", return_value="45bc244a6446aff850521dc41f18bc8d7105ad5f0c2c8c28af04e7cc4f4d50b1"):
                    ws.start_install({"preset": "custom", "groups": ["glm_ocr"]})
                    for _ in range(40):
                        if ws.progress["status"] == "waiting_action":
                            break
                        time.sleep(0.05)
                    self.assertEqual(ws.progress["status"], "waiting_action")
                    self.assertEqual(ws.progress["failed_asset"]["asset_id"], "glm_ocr_q8_model")

                    # Import local file for first failed asset -> resumes to second
                    ws.submit_action("import", path=str(fake_gguf))
                    for _ in range(40):
                        if ws.progress["status"] == "waiting_action" and ws.progress["failed_asset"]["asset_id"] == "glm_ocr_q8_mmproj":
                            break
                        time.sleep(0.05)
                    self.assertEqual(ws.progress["failed_asset"]["asset_id"], "glm_ocr_q8_mmproj")

                    # Skip second failed asset -> finishes cleanly listing skipped asset
                    ws.submit_action("skip")
                    for _ in range(40):
                        if ws.progress["status"] == "done":
                            break
                        time.sleep(0.05)
                    self.assertEqual(ws.progress["status"], "done")
                    self.assertEqual(ws.progress["skipped_assets"], ["glm_ocr_q8_mmproj"])
                    self.assertTrue((ws.toolset_dir / "models" / "glm_ocr" / "GLM-OCR-Q8_0.gguf").is_file())


    def test_frozen_update_apply_triggers_restart_exit_and_ps1_logging(self) -> None:
        """Frozen update apply must schedule app exit so apply_update.ps1 can unlock binaries and relaunch."""
        import threading
        import time

        from pdf2epub_local.gui_server import GuiAppState
        from pdf2epub_local.updater import build_apply_update_ps1

        ps1 = build_apply_update_ps1(
            staged_dir=Path("C:/staging"),
            install_dir=Path("C:/app"),
            pid_to_wait=1234,
            new_version="2.1.3",
            preserve_portable=True,
            relaunch=True,
        )
        self.assertIn("apply_update.log", ps1)
        self.assertIn("Start-Sleep -Milliseconds 1500", ps1)
        self.assertIn("for ($try = 0; $try -lt 12; $try++)", ps1)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_zip = td_path / "pdf2epub-local-v2.1.3-win-x64-portable.zip"
            fake_zip.write_bytes(b"PK\x03\x04")
            state = GuiAppState(output_dir=td_path / "out", toolset_dir=td_path / "ts", data_root=td_path)
            state.update_info = {
                "update_available": True,
                "latest_version": "2.1.3",
                "asset_url": "https://github.com/pokeheadroom/pdf2epub-local/releases/download/v2.1.3/test.zip",
                "asset_name": fake_zip.name,
                "expected_sha256": "a" * 64,
            }
            restart_evt = threading.Event()
            state._on_restart_requested = lambda: restart_evt.set()

            orig_schedule = state._schedule_restart_exit
            with (
                mock.patch("pdf2epub_local.gui_server.sys.frozen", True, create=True),
                mock.patch("pdf2epub_local.gui_server.download_and_verify_update", return_value={"ok": True, "zip_path": str(fake_zip)}),
                mock.patch("pdf2epub_local.gui_server.stage_in_place_update", return_value={"ok": True, "launched": True}),
                mock.patch("pdf2epub_local.gui_server.os._exit"),
                mock.patch.object(state, "_schedule_restart_exit", side_effect=lambda: orig_schedule(delay_s=0.05)),
            ):
                self.assertTrue(state.start_update_apply())
                self.assertTrue(restart_evt.wait(timeout=3.0), "Expected restart exit callback to fire after ready_restart")
                self.assertEqual(state.update_progress["status"], "ready_restart")

    def test_updater_semver_two_part_and_ps1_relaunch_and_win_flags(self) -> None:
        from pdf2epub_local.updater import build_apply_update_ps1, is_newer_version, parse_semver
        import inspect
        from pdf2epub_local import updater as _upd_mod

        # Two-part tags like v2.2 must parse cleanly and compare newer than 2.1.1
        self.assertEqual(parse_semver("v2.2"), (2, 2, 0))
        self.assertTrue(is_newer_version("2.2", "2.1.1"))
        self.assertFalse(is_newer_version("2.2", "2.2.1"))

        # Generated apply_update.ps1 must wait for any exe under $dst, log relaunch PID, and relaunch on rollback
        ps1 = build_apply_update_ps1(
            staged_dir=Path("/tmp/stage"),
            install_dir=Path("/tmp/app"),
            pid_to_wait=1234,
            new_version="2.2.1",
            preserve_portable=True,
            relaunch=True,
        )
        self.assertIn("pdf2epub-local-gui", ps1)
        self.assertIn("Relaunched restored binary after rollback", ps1)
        self.assertIn("-PassThru", ps1)

        # Guardrail: never combine CREATE_NO_WINDOW with DETACHED_PROCESS (WinError 87 on Windows)
        stage_src = inspect.getsource(_upd_mod.stage_in_place_update)
        code_only = "\n".join(ln for ln in stage_src.splitlines() if not ln.lstrip().startswith("#"))
        self.assertNotIn("DETACHED_PROCESS", code_only)
        self.assertIn("CREATE_NEW_PROCESS_GROUP", stage_src)
        self.assertIn("cwd=str(up_root)", stage_src)

    def test_updater_cmd_robocopy_and_clean_pyinstaller_env(self) -> None:
        from pdf2epub_local.updater import build_apply_update_cmd, build_clean_subprocess_env

        env = build_clean_subprocess_env({
            "PATH": "C:\\Windows\\System32",
            "_MEIPASS2": "C:\\Temp\\_MEI123",
            "_PYI_APPLICATION_HOME_DIR": "C:\\old",
            "TCL_LIBRARY": "C:\\old\\tcl",
            "KEEP_ME": "yes",
        })
        self.assertEqual(env["PYINSTALLER_RESET_ENVIRONMENT"], "1")
        self.assertNotIn("_MEIPASS2", env)
        self.assertNotIn("_PYI_APPLICATION_HOME_DIR", env)
        self.assertNotIn("TCL_LIBRARY", env)
        self.assertEqual(env["KEEP_ME"], "yes")

        cmd = build_apply_update_cmd(
            staged_dir=Path("C:/stage"),
            install_dir=Path("C:/app"),
            pid_to_wait=4321,
            new_version="2.9.0",
            preserve_portable=False,
            relaunch=True,
        )
        self.assertIn("robocopy", cmd)
        self.assertIn("/XF .portable", cmd)
        self.assertIn("PYINSTALLER_RESET_ENVIRONMENT=1", cmd)
        self.assertIn("explorer.exe", cmd)
        # Regression guards for v2.12.1 relaunch bugs:
        # 1. No `timeout /t` (fails under stdin=DEVNULL)
        self.assertNotIn("timeout /t", cmd.lower())
        self.assertIn("ping -n", cmd.lower())
        # 2. No parenthesized `if (...)` blocks that break when echo text contains `(` or `)`
        for ln in cmd.splitlines():
            ls = ln.strip()
            if ls.lower().startswith("if "):
                self.assertNotIn("(", ls, f"Unexpected parenthesized if block in apply_update.cmd: {ls}")
            if ls.lower().startswith("echo "):
                self.assertNotIn("(%RC%)", ls, f"Unescaped (%RC%) in echo breaks cmd.exe: {ls}")
        # 3. Raw bytes written by stage_in_place_update must never contain doubled `\r\r\n`
        with tempfile.TemporaryDirectory() as td2:
            root2 = Path(td2)
            z_p = root2 / "u.zip"
            with zipfile.ZipFile(z_p, "w") as z:
                z.writestr("pdf2epub-local-gui.exe", b"MZ")
            app_d = root2 / "app (test)"
            app_d.mkdir()
            res = stage_in_place_update(z_p, app_d, new_version="2.12.1", pid_to_wait=0, relaunch=True, launch_helper=False, work_dir=root2 / "upd")
            raw_b = Path(res["script_path"]).read_bytes()
            self.assertNotIn(b"\r\r\n", raw_b)
            self.assertIn(b"\r\n", raw_b)

    def test_wizard_detects_existing_install_for_branching_update(self) -> None:
        from pdf2epub_local.install_state import save_install_state
        from pdf2epub_local.wizard_server import WizardState

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            data_root = td_p / "data"
            data_root.mkdir()
            save_install_state({"wizard_completed": True, "installed_version": "2.8"}, data_root)
            ws = WizardState(mode="install", data_root=data_root)
            payload = ws.get_init_payload()
            self.assertTrue(payload["existing_install"])
            self.assertEqual(payload["existing_version"], "2.8")


if __name__ == "__main__":
    unittest.main()
