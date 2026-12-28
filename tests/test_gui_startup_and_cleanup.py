"""Unit tests for frozen pythonnet env setup, WebView browser fallback, and update cleanup."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pdf2epub_local.gui_app import configure_frozen_pythonnet_env, launch_gui
from pdf2epub_local.updater import cleanup_old_updates


class TestGuiStartupAndCleanup(unittest.TestCase):
    def test_configure_frozen_pythonnet_env_sets_defaults_when_frozen(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            internal = root / "_internal"
            internal.mkdir()
            dll_name = f"python{sys.version_info.major}{sys.version_info.minor}.dll"
            dll_path = internal / dll_name
            dll_path.write_bytes(b"MZ")
            fake_exe = root / "pdf2epub-local-gui.exe"
            fake_exe.write_bytes(b"MZ")

            clean_env = {k: v for k, v in os.environ.items() if k not in ("PYTHONNET_PYDLL", "PYTHONNET_RUNTIME")}
            with mock.patch.dict(os.environ, clean_env, clear=True):
                with mock.patch.object(sys, "platform", "win32"):
                    with mock.patch.object(sys, "frozen", True, create=True):
                        with mock.patch.object(sys, "_MEIPASS", str(internal), create=True):
                            with mock.patch.object(sys, "executable", str(fake_exe)):
                                cfg = configure_frozen_pythonnet_env()
                self.assertEqual(cfg["PYTHONNET_PYDLL"], str(dll_path))
                self.assertEqual(cfg["PYTHONNET_RUNTIME"], "netfx")

    def test_configure_frozen_pythonnet_env_respects_existing_and_non_frozen(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"PYTHONNET_PYDLL": "custom.dll", "PYTHONNET_RUNTIME": "coreclr"},
            clear=False,
        ):
            with mock.patch.object(sys, "platform", "win32"):
                with mock.patch.object(sys, "frozen", True, create=True):
                    cfg = configure_frozen_pythonnet_env()
            self.assertEqual(cfg["PYTHONNET_PYDLL"], "custom.dll")
            self.assertEqual(cfg["PYTHONNET_RUNTIME"], "coreclr")

        clean_env = {k: v for k, v in os.environ.items() if k not in ("PYTHONNET_PYDLL", "PYTHONNET_RUNTIME")}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            with mock.patch.object(sys, "frozen", False, create=True):
                cfg = configure_frozen_pythonnet_env()
            self.assertEqual(cfg["PYTHONNET_PYDLL"], "")
            self.assertEqual(cfg["PYTHONNET_RUNTIME"], "")

    def test_launch_gui_logs_and_opens_browser_fallback_on_pythonnet_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_srv = mock.MagicMock()
            opened_urls: list[str] = []

            fake_webview = mock.MagicMock()
            fake_webview.create_window.return_value = mock.MagicMock()
            fake_webview.start.side_effect = RuntimeError("Failed to initialize Python.Runtime.dll")

            with mock.patch.dict(os.environ, {"PDF2EPUB_DATA_DIR": str(root), "PDF2EPUB_NO_FALLBACK_DIALOG": "1"}, clear=False):
                with mock.patch.dict(sys.modules, {"webview": fake_webview}):
                    with mock.patch("pdf2epub_local.gui_app.start_gui_server", return_value=(fake_srv, 54321)):
                        with mock.patch("pdf2epub_local.gui_app.webbrowser.open", side_effect=opened_urls.append):
                            launch_gui(output_dir=root / "out", toolset_dir=root / "ts")

            self.assertEqual(opened_urls, ["http://127.0.0.1:54321/"])
            fake_srv.serve_forever.assert_called_once()
            fake_srv.shutdown.assert_called_once()

            log_path = root / "logs" / "pipeline_errors.jsonl"
            self.assertTrue(log_path.is_file())
            lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["component"], "gui")
            self.assertEqual(lines[0]["action"], "webview_init_failed")
            self.assertEqual(lines[0]["level"], "error")
            self.assertIn("Failed to initialize Python.Runtime.dll", lines[0]["error"])
            self.assertIn("extra", lines[0])
            self.assertEqual(lines[0]["extra"]["url"], "http://127.0.0.1:54321/")

    def test_launch_gui_respects_no_browser_fallback_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_srv = mock.MagicMock()
            fake_webview = mock.MagicMock()
            fake_webview.start.side_effect = RuntimeError("Failed to initialize Python.Runtime.dll")

            with mock.patch.dict(
                os.environ,
                {"PDF2EPUB_DATA_DIR": str(root), "PDF2EPUB_NO_BROWSER_FALLBACK": "1"},
                clear=False,
            ):
                with mock.patch.dict(sys.modules, {"webview": fake_webview}):
                    with mock.patch("pdf2epub_local.gui_app.start_gui_server", return_value=(fake_srv, 54322)):
                        with mock.patch("pdf2epub_local.gui_app.webbrowser.open") as mock_open:
                            with self.assertRaises(RuntimeError):
                                launch_gui(output_dir=root / "out", toolset_dir=root / "ts")
            mock_open.assert_not_called()
            fake_srv.shutdown.assert_called_once()

    def test_cleanup_old_updates_keeps_latest_zip_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            up_dir = Path(td) / "updates"
            staging = up_dir / "staging" / "nested"
            staging.mkdir(parents=True)
            (staging / "file.bin").write_bytes(b"x" * 100)

            old1 = up_dir / "pdf2epub-local-v2.8-win-x64-portable.zip"
            old2 = up_dir / "pdf2epub-local-v2.13-win-x64-portable.zip"
            latest = up_dir / "pdf2epub-local-v3.1-win-x64-portable.zip"
            old1.write_bytes(b"1" * 20)
            old2.write_bytes(b"2" * 30)
            latest.write_bytes(b"3" * 40)
            os.utime(old1, (1000, 1000))
            os.utime(old2, (2000, 2000))
            os.utime(latest, (3000, 3000))

            upd_log = up_dir / "apply_update.log"
            upd_log.write_text("ok", encoding="utf-8")
            other_zip = up_dir / "unrelated.zip"
            other_zip.write_bytes(b"keep")

            res = cleanup_old_updates(up_dir, keep_latest_zips=1)
            self.assertTrue(res["ok"])
            self.assertTrue(res["removed_staging"])
            self.assertEqual(res["kept_zips"], [latest.name])
            self.assertEqual(set(res["removed_zips"]), {old1.name, old2.name})
            self.assertEqual(res["freed_bytes"], 150)

            self.assertFalse((up_dir / "staging").exists())
            self.assertFalse(old1.exists())
            self.assertFalse(old2.exists())
            self.assertTrue(latest.exists())
            self.assertTrue(upd_log.exists())
            self.assertTrue(other_zip.exists())

            # Calling on a nonexistent directory is a clean no-op
            noop = cleanup_old_updates(Path(td) / "missing")
            self.assertTrue(noop["ok"])
            self.assertFalse(noop["removed_staging"])
            self.assertEqual(noop["freed_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
