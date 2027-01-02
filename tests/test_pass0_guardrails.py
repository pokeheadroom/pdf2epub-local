"""Pass 0 systemic guardrail tests:
1. Static kwarg & signature gate validating internal call sites with inspect.signature.
2. Negative self-tests proving deliberate bogus kwargs fail immediately.
3. Ban on silent `except Exception: pass` / bare `except: pass` in production OCR/layout paths.
4. Deterministic cache-key fingerprinting & invalidation for OCR / hybrid / VLM caches.
5. Structured `logs/pipeline_errors.jsonl` logging & cross-platform (`/` and `\\`) path redaction.
"""

from __future__ import annotations

import ast
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
PKG_DIR = SRC_DIR / "pdf2epub_local"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pdf2epub_local import (  # noqa: E402
    diagnostics,
    gui_server,
    image_folder,
    layout,
    layout_onnx,
    ocr,
    pipeline,
    presets,
    recovery,
    structure,
    vlm_ocr,
)
from pdf2epub_local.normalize import SpanishNormalizer  # noqa: E402


def _build_guarded_callables() -> dict[str, Any]:
    targets: dict[str, Any] = {
        "ocr_masked_canvas": layout_onnx.ocr_masked_canvas,
        "segment_and_ocr_hybrid_page": layout_onnx.segment_and_ocr_hybrid_page,
        "HybridPageResult": layout_onnx.HybridPageResult,
        "ExtractedFigure": layout_onnx.ExtractedFigure,
        "detect_bordered_tables": layout_onnx.detect_bordered_tables,
        "extract_scanned_table_item": layout_onnx.extract_scanned_table_item,
        "recover_toc_page_lines": recovery.recover_toc_page_lines,
        "ocr_toc_margin_hints": ocr.ocr_toc_margin_hints,
        "load_or_run_ocr": ocr.load_or_run_ocr,
        "LineBox": ocr.LineBox,
        "PageTextResult": ocr.PageTextResult,
        "run_pipeline": pipeline.run_pipeline,
        "convert_reflowable_book": pipeline.convert_reflowable_book,
        "convert_hybrid_illustrated_book": pipeline.convert_hybrid_illustrated_book,
        "convert_visual_photo_book": pipeline.convert_visual_photo_book,
        "convert_image_folder_to_epub": image_folder.convert_image_folder_to_epub,
        "preprocess_photo_page": image_folder.preprocess_photo_page,
        "convert_images_with_vlm_to_epub": vlm_ocr.convert_images_with_vlm_to_epub,
        "LocalVlmOcrServer": vlm_ocr.LocalVlmOcrServer,
        "resolve_preset_options": presets.resolve_preset_options,
        "BookMetadata": structure.BookMetadata,
        "TocEntry": structure.TocEntry,
        "record_pipeline_error": diagnostics.record_pipeline_error,
        "build_cache_fingerprint": diagnostics.build_cache_fingerprint,
        "validate_or_reset_cache": diagnostics.validate_or_reset_cache,
        "load_jsonl_cache_records": diagnostics.load_jsonl_cache_records,
        "clean_pages_and_infer_offset": layout.clean_pages_and_infer_offset,
        "GuiAppState": gui_server.GuiAppState,
    }
    try:
        from rapid_layout import RapidLayout, RapidLayoutInput  # type: ignore

        targets["RapidLayout"] = RapidLayout
        targets["RapidLayoutInput"] = RapidLayoutInput
    except ImportError:
        pass
    return targets


def _accepted_kwargs_for(fn: Any) -> tuple[set[str], bool]:
    sig = inspect.signature(fn)
    params: set[str] = set()
    has_var_kw = False
    for name, p in sig.parameters.items():
        if name == "self":
            continue
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
        elif p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            params.add(name)
    return params, has_var_kw


def find_invalid_call_kwargs_in_tree(
    tree: ast.AST,
    targets: dict[str, Any],
    filename: str = "<snippet>",
) -> list[str]:
    """Validate explicit kwargs on calls matching `targets` against live `inspect.signature`."""
    errors: list[str] = []
    sigs = {name: _accepted_kwargs_for(fn) for name, fn in targets.items()}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            cname = node.func.id
        elif isinstance(node.func, ast.Attribute):
            cname = node.func.attr
        else:
            continue
        if cname not in sigs:
            continue
        accepted, has_var_kw = sigs[cname]
        if has_var_kw:
            continue
        for kw in node.keywords:
            if kw.arg is None:
                continue  # **dict unpacking handled separately when statically resolvable
            if kw.arg not in accepted:
                errors.append(
                    f"{filename}:{node.lineno}: {cname}() got unexpected kwarg {kw.arg!r} "
                    f"(allowed: {sorted(accepted)})"
                )
    return errors


def find_silent_except_pass(tree: ast.AST, filename: str) -> list[str]:
    """Detect bare `except:` or `except Exception:` whose body is solely `pass` or `continue`."""
    hits: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        is_bare = node.type is None
        is_broad = isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
        if not (is_bare or is_broad):
            continue
        if len(node.body) == 1 and isinstance(node.body[0], (ast.Pass, ast.Continue)):
            kind = "pass" if isinstance(node.body[0], ast.Pass) else "continue"
            lbl = "bare except" if is_bare else f"except {node.type.id}"
            hits.append(f"{filename}:{node.lineno}: {lbl}: {kind}")
    return hits


class TestPass0Guardrails(unittest.TestCase):
    def test_static_signature_gate_all_internal_call_sites(self) -> None:
        targets = _build_guarded_callables()
        errors: list[str] = []
        for py_file in sorted(PKG_DIR.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=py_file.name)
            errors.extend(find_invalid_call_kwargs_in_tree(tree, targets, py_file.name))
        self.assertEqual(errors, [], "Signature gate violations:\n" + "\n".join(errors))

    def test_signature_gate_catches_bogus_kwargs(self) -> None:
        targets = _build_guarded_callables()
        bogus_snippets = [
            "ocr_masked_canvas(rgb, [], 10, 10, 10.0, 10.0, is_narrow_sidebar=True)",
            "convert_image_folder_to_epub(a, b, c, photo_preprocess=True)",
            "run_pipeline(a, b, c, nonexistent_flag=123)",
            "load_or_run_ocr(a, [0], c, norm, bad_dpi_opt=300)",
        ]
        if "RapidLayoutInput" in targets:
            bogus_snippets.append("RapidLayoutInput(use_cuda=True)")
        for snip in bogus_snippets:
            tree = ast.parse(snip, filename="<bogus>")
            errs = find_invalid_call_kwargs_in_tree(tree, targets, "<bogus>")
            self.assertTrue(errs, f"Signature gate failed to catch bogus kwarg in: {snip}")

    def test_gui_server_forwards_only_valid_kwargs_and_preset_fields(self) -> None:
        # Validate gui_server._resolve_exec_options keys match downstream callables
        eff = gui_server.GuiAppState._resolve_exec_options({"preset": "photographed-pages"})
        self.assertIn("preprocess_photos", eff)
        self.assertNotIn("photo_preprocess", eff)
        self.assertIn("bleed_clean", eff)
        self.assertIn("do_dewarp", eff)
        self.assertIn("skip_blank_pages", eff)
        self.assertIn("photo_bleed_clip", eff)

        img_params, _ = _accepted_kwargs_for(image_folder.convert_image_folder_to_epub)
        for k in ("mode", "ocr_mode", "dpi", "workers", "use_cache", "do_dewarp", "bleed_strength", "preprocess_photos", "skip_blank_pages", "no_covers", "photo_bleed_clip", "ocr_engine"):
            self.assertIn(k, img_params)

    def test_no_silent_except_pass_in_production_paths(self) -> None:
        guarded_files = [
            "ocr.py",
            "layout_onnx.py",
            "pipeline.py",
            "vlm_ocr.py",
            "image_folder.py",
            "gui_server.py",
            "recovery.py",
            "layer_check.py",
            "vision.py",
            "cli.py",
        ]
        violations: list[str] = []
        for fn in guarded_files:
            path = PKG_DIR / fn
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=fn)
            violations.extend(find_silent_except_pass(tree, fn))
        self.assertEqual(violations, [], "Silent except-pass/continue found:\n" + "\n".join(violations))

    def test_error_log_and_cross_platform_path_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            tok = diagnostics.set_active_error_log_dir(wd / "logs")
            try:
                sample = (
                    r"Failed opening C:\Users\alice\Documents\secret.pdf "
                    "and /home/alice/work/foo.png and /Users/bob/Desktop/bar.jpg"
                )
                diagnostics.record_pipeline_error("ocr", "test_event", RuntimeError(sample), level="warn")
            finally:
                diagnostics.reset_active_error_log_dir(tok)
            log_path = wd / "logs" / "pipeline_errors.jsonl"
            self.assertTrue(log_path.is_file())
            raw = log_path.read_text(encoding="utf-8")
            self.assertNotIn("alice", raw)
            self.assertNotIn("bob", raw)
            self.assertNotIn(r"C:\Users", raw)
            self.assertNotIn("/home/", raw)
            self.assertNotIn("/Users/", raw)
            rec = json.loads(raw.splitlines()[-1])
            self.assertEqual(rec["component"], "ocr")
            self.assertEqual(rec["action"], "test_event")
            self.assertEqual(rec["error_type"], "RuntimeError")

    def test_cache_fingerprint_invalidates_on_engine_dpi_flags_or_schema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            cache = wd / "ocr_cache.jsonl"
            tok = diagnostics.set_active_error_log_dir(wd / "logs")
            try:
                fp_classic = diagnostics.build_cache_fingerprint(
                    engine_name="classic",
                    model_version="tess5",
                    dpi=240,
                    preprocessing_flags={"bleed_strength": "soft", "do_deskew": True},
                )
                cache.write_text('{"pdf_page": 1, "text": "stale"}\n', encoding="utf-8")
                self.assertFalse(diagnostics.validate_or_reset_cache(cache, fp_classic, use_cache=True))
                # Write fresh entry matching fp_classic
                cache.write_text('{"pdf_page": 1, "text": "fresh"}\n', encoding="utf-8")
                self.assertTrue(diagnostics.validate_or_reset_cache(cache, fp_classic, use_cache=True))
                self.assertTrue(cache.exists())

                # Switching classic -> glm-ocr must invalidate
                fp_glm = diagnostics.build_cache_fingerprint(
                    engine_name="glm-ocr",
                    model_version="GLM-OCR-Q8_0.gguf",
                    dpi=240,
                    preprocessing_flags={"bleed_strength": "soft", "do_deskew": True},
                )
                self.assertNotEqual(fp_classic["fingerprint"], fp_glm["fingerprint"])
                self.assertFalse(diagnostics.validate_or_reset_cache(cache, fp_glm, use_cache=True))
                self.assertFalse(cache.exists())

                # Changing preprocessing flag must invalidate
                cache.write_text('{"pdf_page": 1, "text": "glm"}\n', encoding="utf-8")
                fp_glm_strong = diagnostics.build_cache_fingerprint(
                    engine_name="glm-ocr",
                    model_version="GLM-OCR-Q8_0.gguf",
                    dpi=240,
                    preprocessing_flags={"bleed_strength": "strong", "do_deskew": True},
                )
                self.assertFalse(diagnostics.validate_or_reset_cache(cache, fp_glm_strong, use_cache=True))
                self.assertFalse(cache.exists())

                # Changing schema version must invalidate
                cache.write_text('{"pdf_page": 1, "text": "glm2"}\n', encoding="utf-8")
                fp_schema = diagnostics.build_cache_fingerprint(
                    engine_name="glm-ocr",
                    model_version="GLM-OCR-Q8_0.gguf",
                    dpi=240,
                    preprocessing_flags={"bleed_strength": "strong", "do_deskew": True},
                    schema_version="9.9.9",
                )
                self.assertFalse(diagnostics.validate_or_reset_cache(cache, fp_schema, use_cache=True))
                self.assertFalse(cache.exists())

                # Invalidation events recorded in logs/pipeline_errors.jsonl
                log_lines = (wd / "logs" / "pipeline_errors.jsonl").read_text(encoding="utf-8").splitlines()
                actions = [json.loads(ln)["action"] for ln in log_lines]
                self.assertIn("cache_invalidated", actions)
            finally:
                diagnostics.reset_active_error_log_dir(tok)

    def test_load_or_run_ocr_invalidates_stale_engine_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            import pypdfium2 as pdfium

            fake_pdf = wd / "doc.pdf"
            pdoc = pdfium.PdfDocument.new()
            pdoc.new_page(200, 200)
            pdoc.save(str(fake_pdf))
            pdoc.close()
            cache = wd / "ocr_cache.jsonl"
            stale_meta = diagnostics.build_cache_fingerprint(
                engine_name="glm-ocr",
                model_version="old",
                dpi=240,
                pdf_path=fake_pdf,
                preprocessing_flags={"mode": "embedded", "lang": "spa", "do_deskew": True, "do_dewarp": False, "bleed_strength": "soft", "skip_bg_norm": False, "psm_overrides": []},
            )
            cache.write_text('{"pdf_page": 1, "width": 10, "height": 10, "source": "stale", "score_selected": 1.0, "score_embedded": 1.0, "lines": []}\n', encoding="utf-8")
            cache.with_suffix(".meta.json").write_text(json.dumps(stale_meta), encoding="utf-8")

            # Calling load_or_run_ocr with empty page_indices and classic engine must still reset stale cache
            norm = SpanishNormalizer(enable_symspell=False)
            tok = diagnostics.set_active_error_log_dir(wd / "logs")
            try:
                ocr.load_or_run_ocr(
                    fake_pdf,
                    [],
                    cache,
                    norm,
                    mode="embedded",
                    dpi=240,
                    lang="spa",
                    ocr_engine="classic",
                    use_cache=True,
                )
            finally:
                diagnostics.reset_active_error_log_dir(tok)
            self.assertFalse(cache.exists())
            new_meta = json.loads(cache.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(new_meta["engine_name"], "classic")
            self.assertEqual(new_meta["cache_schema_ver"], diagnostics.CACHE_SCHEMA_VERSION)


if __name__ == "__main__":
    unittest.main()
