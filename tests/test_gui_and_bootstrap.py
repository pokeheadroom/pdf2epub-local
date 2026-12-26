"""Unit tests for bootstrapper multi-source failover, local import validation, debug logging, and GUI API."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from unittest import mock

from PIL import Image

from pdf2epub_local.bootstrap import (
    ASSET_MANIFEST,
    _safe_extract_zip,
    _validate_download_url,
    clear_tool_events,
    download_asset,
    import_local_asset,
    inspect_toolset,
    read_tool_events,
)
from pdf2epub_local.gui_server import GuiAppState, start_gui_server


class TestBootstrapAndGuiServer(unittest.TestCase):
    def test_download_url_allowlist_and_https(self) -> None:
        _validate_download_url("https://www.modelscope.cn/models/RapidAI/RapidLayout/resolve/v1.2.0/onnx/pp_doc_layout/pp_doc_layoutv3.onnx")
        _validate_download_url("https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_onnx/resolve/main/inference.onnx")
        _validate_download_url("https://github.com/w3c/epubcheck/releases/download/v5.4.0/epubcheck-5.4.0.zip")
        _validate_download_url("https://cdn.jsdelivr.net/gh/tesseract-ocr/tessdata_fast@main/spa.traineddata")
        _validate_download_url("https://cdn-lfs-cn-1.modelscope.cn/repos/abc/model.onnx")
        _validate_download_url("https://us.aws.cdn.hf.co/xet-bridge-us/abc/rec.onnx")
        with self.assertRaises(ValueError):
            _validate_download_url("https://evilmodelscope.cn/model.onnx")
        with self.assertRaises(ValueError):
            _validate_download_url("http://github.com/w3c/epubcheck/releases/download/v5.4.0/epubcheck-5.4.0.zip")
        with self.assertRaises(ValueError):
            _validate_download_url("https://evil.example.com/model.onnx")

    def test_manifest_has_two_ways_per_asset(self) -> None:
        for asset in ASSET_MANIFEST:
            ways = len(asset.sources) + (1 if asset.accepted_exts else 0)
            self.assertGreaterEqual(ways, 2, f"{asset.asset_id} lacks >=2 acquisition ways")
            if asset.category not in ("epubcheck", "vlm_runtime"):
                self.assertGreaterEqual(len(asset.sources), 2, f"{asset.asset_id} lacks >=2 download mirrors")

    def test_safe_extract_zip_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "bad.zip"
            with zipfile.ZipFile(zp, "w") as z:
                z.writestr("../escape.txt", "nope")
            with self.assertRaises(ValueError):
                _safe_extract_zip(zp, Path(td) / "out")

    def test_local_import_rejects_wrong_files_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ts = Path(td) / "ts"
            # 1. Wrong extension for ONNX
            bad_txt = Path(td) / "not_a_model.txt"
            bad_txt.write_text("hello", encoding="utf-8")
            with self.assertRaises(ValueError):
                import_local_asset("pp_doc_layoutv3", bad_txt, ts)

            # 2. Corrupt ONNX file (valid extension, invalid protobuf/graph)
            bad_onnx = Path(td) / "corrupt.onnx"
            bad_onnx.write_bytes(b"NOT_AN_ONNX_GRAPH" * 10000)
            with self.assertRaises(ValueError):
                import_local_asset("latin_pp_ocrv5_rec_mobile", bad_onnx, ts)

            # 3. ZIP missing epubcheck.jar
            bad_zip = Path(td) / "wrong.zip"
            with zipfile.ZipFile(bad_zip, "w") as z:
                z.writestr("README.txt", "nothing here")
            with self.assertRaises(ValueError):
                import_local_asset("epubcheck_5_4_0", bad_zip, ts)

            # 4. Tiny fake traineddata
            bad_td = Path(td) / "spa.traineddata"
            bad_td.write_bytes(b"tiny")
            with self.assertRaises(ValueError):
                import_local_asset("tessdata_spa", bad_td, ts)

            events = read_tool_events(ts)
            rejected = [e for e in events if e.get("action") == "import_rejected"]
            self.assertEqual(len(rejected), 4)
            clear_tool_events(ts)
            self.assertEqual(read_tool_events(ts), [])

    def test_local_import_valid_epubcheck_jar(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ts = Path(td) / "ts"
            fake_jar = Path(td) / "epubcheck.jar"
            with zipfile.ZipFile(fake_jar, "w") as z:
                z.writestr("META-INF/MANIFEST.MF", "Manifest-Version: 1.0\nMain-Class: com.adobe.epubcheck.tool.Checker\n")
                z.writestr("com/adobe/epubcheck/tool/Checker.class", b"\xca\xfe\xba\xbe")
            res = import_local_asset("epubcheck_5_4_0", fake_jar, ts, allow_alt_hash=True)
            self.assertEqual(res["status"], "imported")
            self.assertTrue((ts / "epubcheck" / "epubcheck.jar").is_file())
            self.assertTrue(any(e.get("action") == "import_ok" for e in read_tool_events(ts)))

    def test_mirror_failover_logs_and_succeeds(self) -> None:
        payload = b"\x00" * 600_000
        import hashlib

        with tempfile.TemporaryDirectory() as td:
            ts = Path(td) / "ts"
            calls: list[str] = []

            class _FakeResp:
                headers = {"Content-Length": str(len(payload))}

                def __init__(self, data: bytes) -> None:
                    self._bio = io.BytesIO(data)

                def read(self, n: int = -1) -> bytes:
                    return self._bio.read(n)

                def __enter__(self) -> "_FakeResp":
                    return self

                def __exit__(self, *args: object) -> None:
                    return None

            class _FakeOpener:
                def open(self, req: urllib.request.Request, timeout: int = 60) -> _FakeResp:
                    calls.append(req.full_url)
                    if len(calls) == 1:
                        raise urllib.error.HTTPError(req.full_url, 503, "Mirror down", {}, None)
                    return _FakeResp(payload)

            with mock.patch("urllib.request.build_opener", return_value=_FakeOpener()):
                with mock.patch("pdf2epub_local.bootstrap.compute_sha256", return_value="6f2e04d02774a18f01bed44b1111f2cd7f3ba7ac9dc4373cd3f898a40ea6b464"):
                    res = download_asset("tessdata_spa", ts, force=True)
            self.assertEqual(res["status"], "downloaded")
            self.assertEqual(len(calls), 2)
            actions = [e["action"] for e in read_tool_events(ts)]
            self.assertIn("download_failed", actions)
            self.assertIn("download_ok", actions)

    def test_inspect_toolset_schema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            info = inspect_toolset(Path(td), verify_hashes=False)
            self.assertIn("assets", info)
            self.assertIn("debug_log", info)
            self.assertIn("onnx_providers", info)
            self.assertIn("external_tools", info)
            ids = {a["asset_id"] for a in info["assets"]}
            self.assertIn("pp_doc_layoutv3", ids)
            self.assertIn("latin_pp_ocrv5_rec_mobile", ids)
            self.assertIn("epubcheck_5_4_0", ids)
            for a in info["assets"]:
                self.assertIn("sources", a)
                self.assertIn("accepted_exts", a)

    def test_gui_server_auth_static_import_log_and_page_layers(self) -> None:
        pdf_bytes = (
            b"%PDF-1.4\n"
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 400] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
            b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
            b"5 0 obj\n<< /Length 44 >>\nstream\nBT /F1 18 Tf 40 320 Td (Hola GUI) Tj ET\nendstream\nendobj\n"
            b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n0000000241 00000 n \n0000000311 00000 n \n"
            b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n405\n%%EOF\n"
        )
        with tempfile.TemporaryDirectory() as td:
            pdf_p = Path(td) / "sample.pdf"
            pdf_p.write_bytes(pdf_bytes)
            bad_p = Path(td) / "wrong.txt"
            bad_p.write_text("bad", encoding="utf-8")
            state = GuiAppState(output_dir=Path(td) / "out", toolset_dir=Path(td) / "ts")
            srv, port = start_gui_server(state, port=0)
            try:
                base = f"http://127.0.0.1:{port}"
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/api/state", timeout=5)
                self.assertEqual(ctx.exception.code, 403)

                html_doc = urllib.request.urlopen(f"{base}/", timeout=5).read().decode("utf-8")
                self.assertIn(state.token, html_doc)
                self.assertIn("/favicon.svg", html_doc)
                fav_b = urllib.request.urlopen(f"{base}/favicon.svg", timeout=5).read()
                self.assertIn(b"<svg", fav_b)
                with self.assertRaises(urllib.error.HTTPError) as ctx2:
                    urllib.request.urlopen(f"{base}/static/..%2fcli.py", timeout=5)
                self.assertIn(ctx2.exception.code, (400, 404))

                # Rejected local import returns HTTP 400 + populates debug log
                bad_req = urllib.request.Request(
                    f"{base}/api/toolset/import",
                    data=json.dumps({"asset_id": "pp_doc_layoutv3", "path": str(bad_p)}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-PDF2EPUB-Token": state.token},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx3:
                    urllib.request.urlopen(bad_req, timeout=5)
                self.assertEqual(ctx3.exception.code, 400)
                log_resp = json.loads(urllib.request.urlopen(
                    urllib.request.Request(f"{base}/api/toolset/log", headers={"X-PDF2EPUB-Token": state.token}),
                    timeout=5,
                ).read().decode("utf-8"))
                self.assertTrue(any(e["action"] == "import_rejected" for e in log_resp["events"]))

                req = urllib.request.Request(
                    f"{base}/api/queue/add-files",
                    data=json.dumps({"paths": [str(pdf_p)]}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-PDF2EPUB-Token": state.token},
                    method="POST",
                )
                added = json.loads(urllib.request.urlopen(req, timeout=5).read().decode("utf-8"))
                self.assertEqual(len(added["added"]), 1)
                jid = added["added"][0]["job_id"]

                sizes = []
                for layer in ("raw", "bgnorm", "overlay"):
                    raw_b = urllib.request.urlopen(
                        f"{base}/api/inspect/pdf-page?job_id={jid}&page=1&layer={layer}&dpi=100&token={state.token}",
                        timeout=10,
                    ).read()
                    sizes.append(Image.open(io.BytesIO(raw_b)).size)
                self.assertEqual(sizes[0], sizes[1])
                self.assertEqual(sizes[1], sizes[2])
            finally:
                srv.shutdown()
                srv.server_close()


    def test_retry_failed_job_with_custom_config_and_queue_isolation(self) -> None:
        """Retrying a failed job applies per-job config_override, moves it to the end, and isolates other queued jobs."""
        from unittest.mock import patch

        from pdf2epub_local.gui_server import GuiAppState, start_gui_server

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            pdf_a = td_path / "doc_a.pdf"
            pdf_b = td_path / "doc_b.pdf"
            for pdf_p in (pdf_a, pdf_b):
                img = Image.new("RGB", (180, 240), (255, 255, 255))
                img.save(pdf_p, "PDF")

            out_dir = td_path / "out"
            ts_dir = td_path / "ts"
            state = GuiAppState(output_dir=out_dir, toolset_dir=ts_dir, data_root=td_path)
            added = state.add_files([str(pdf_a), str(pdf_b)])
            self.assertEqual(len(added), 2)
            jid_a, jid_b = added[0]["job_id"], added[1]["job_id"]

            # Simulate doc_a failing while doc_b is still queued
            state.jobs_by_id[jid_a].status = "error"
            state.jobs_by_id[jid_a].stage = "Error"
            state.jobs_by_id[jid_a].error = "Simulated hybrid crash"

            # Verify HTTP /api/queue/retry endpoint re-queues doc_a at the end with custom config
            srv, port = start_gui_server(state, port=0)
            try:
                base = f"http://127.0.0.1:{port}"
                html_doc = urllib.request.urlopen(f"{base}/", timeout=5).read().decode("utf-8")
                self.assertIn('id="retry-modal"', html_doc)

                # Unknown job returns 400
                bad_req = urllib.request.Request(
                    f"{base}/api/queue/retry",
                    data=json.dumps({"job_id": "nonexistent"}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-PDF2EPUB-Token": state.token},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_bad:
                    urllib.request.urlopen(bad_req, timeout=5)
                self.assertEqual(ctx_bad.exception.code, 400)

                # Retry doc_a with custom mode=reflow, dpi=200, use_cache=False, move_to_end=True
                ok_req = urllib.request.Request(
                    f"{base}/api/queue/retry",
                    data=json.dumps({
                        "job_id": jid_a,
                        "config_override": {"mode": "reflow", "dpi": 200, "use_cache": False, "bleed_clean": "strong"},
                        "move_to_end": True,
                        "auto_start": False,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-PDF2EPUB-Token": state.token},
                    method="POST",
                )
                resp = json.loads(urllib.request.urlopen(ok_req, timeout=5).read().decode("utf-8"))
                self.assertTrue(resp["ok"])
                self.assertEqual(resp["retry_count"], 1)
                self.assertEqual(resp["config_override"]["mode"], "reflow")
                self.assertEqual(resp["config_override"]["use_cache"], False)
            finally:
                srv.shutdown()
                srv.server_close()

            # doc_b must now be ahead of retried doc_a so failed doc does not clog the queue
            self.assertEqual([j.job_id for j in state.jobs], [jid_b, jid_a])
            self.assertEqual(state.jobs_by_id[jid_a].status, "queued")
            self.assertEqual(state.jobs_by_id[jid_a].error, "")

            # Persistence check: reloading GuiAppState preserves config_override and retry_count
            reloaded = GuiAppState(output_dir=out_dir, toolset_dir=ts_dir, data_root=td_path)
            self.assertEqual(reloaded.jobs_by_id[jid_a].retry_count, 1)
            self.assertEqual(reloaded.jobs_by_id[jid_a].config_override.get("mode"), "reflow")

            # Execute queue with mocked run_pipeline and confirm doc_b gets global config while doc_a gets override
            calls: list[tuple[str, dict]] = []

            def _fake_run_pipeline(pdf_path, out_epub, work_dir, **kwargs):
                calls.append((Path(pdf_path).name, dict(kwargs)))
                Path(out_epub).write_bytes(b"PK\x03\x04fake")
                return {
                    "mode": kwargs.get("mode", "auto"),
                    "epub": {"size_mb": 0.1},
                    "epubcheck": {"ok": True, "errors": 0, "warnings": 0},
                    "forensics_summary": {"archetype": "text_reflowable_1col"},
                }

            with patch("pdf2epub_local.gui_server.run_pipeline", side_effect=_fake_run_pipeline):
                started = state.start_queue({
                    "preset": "auto",
                    "mode": "auto",
                    "ocr_mode": "always",
                    "dpi": 280,
                    "bleed_clean": "soft",
                    "use_cache": True,
                })
                self.assertTrue(started)
                assert state.worker_thread is not None
                state.worker_thread.join(timeout=10)

            self.assertEqual([c[0] for c in calls], ["doc_b.pdf", "doc_a.pdf"])
            # doc_b kept global options
            self.assertEqual(calls[0][1]["mode"], "auto")
            self.assertEqual(calls[0][1]["dpi"], 280)
            self.assertEqual(calls[0][1]["use_cache"], True)
            self.assertEqual(calls[0][1]["bleed_strength"], "soft")
            # doc_a received its custom retry overrides
            self.assertEqual(calls[1][1]["mode"], "reflow")
            self.assertEqual(calls[1][1]["dpi"], 200)
            self.assertEqual(calls[1][1]["use_cache"], False)
            self.assertEqual(calls[1][1]["bleed_strength"], "strong")
            self.assertEqual(state.jobs_by_id[jid_a].status, "done")
            self.assertEqual(state.jobs_by_id[jid_b].status, "done")

            # Rerunning a completed (`done`) job transitions it cleanly to `Queued (Rerun)`
            rr = state.retry_job(jid_b, {"use_cache": False}, move_to_end=True, auto_start=False)
            self.assertTrue(rr["ok"])
            self.assertEqual(state.jobs_by_id[jid_b].status, "queued")
            self.assertEqual(state.jobs_by_id[jid_b].stage, "Queued (Rerun)")
            self.assertEqual(state.jobs_by_id[jid_b].config_override.get("use_cache"), False)

    def test_extracted_llama_runtime_does_not_false_mismatch_zip_sha256(self) -> None:
        """Extracted llama-server / cudart binaries must not be compared against the parent .zip SHA-256."""
        from pdf2epub_local.bootstrap import inspect_toolset
        import sys

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ldir = td_p / "llama"
            ldir.mkdir(parents=True)
            exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
            magic = b"MZ" if sys.platform == "win32" else b"\x7fELF"
            (ldir / exe_name).write_bytes(magic + b"\x00" * (10240 - len(magic)))  # exact 10 KB llama.cpp Windows CUDA stub
            (ldir / "cudart64_12.dll").write_bytes(b"MZ" + b"\x00" * 32768)
            (ldir / "ggml-cuda.dll").write_bytes(b"MZ" + b"\x00" * 32768)

            info = inspect_toolset(td_p, verify_hashes=True)
            by_id = {a["asset_id"]: a for a in info["assets"]}
            self.assertTrue(by_id["llama_server_cuda"]["installed"])
            self.assertTrue(by_id["llama_server_cuda"]["sha256_ok"])
            self.assertTrue(by_id["llama_cudart_cuda"]["installed"])
            self.assertTrue(by_id["llama_cudart_cuda"]["sha256_ok"])
            # Vulkan must not falsely claim CUDA's llama-server.exe or throw a mismatch
            self.assertFalse(by_id["llama_server_vulkan"]["installed"])
            self.assertIsNone(by_id["llama_server_vulkan"]["sha256_ok"])


if __name__ == "__main__":
    unittest.main()
