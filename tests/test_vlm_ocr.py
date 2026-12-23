"""Unit tests for GLM-OCR default, PaddleOCR-VL-1.6 alternative, loop/markup guards, and auto recommendations."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pdf2epub_local.bootstrap import ASSET_MANIFEST
from pdf2epub_local.normalize import SpanishNormalizer
from pdf2epub_local.presets import get_preset
from pdf2epub_local.vlm_ocr import (
    _render_para_with_sup_links,
    assess_vlm_recommendation,
    detect_vlm_repetition_loop,
    normalize_vlm_markup,
    resolve_default_vlm_engine,
    split_vlm_body_and_footnotes,
)


class TestVlmOcrGuards(unittest.TestCase):
    def test_normalize_vlm_latex_and_html_superscripts(self) -> None:
        raw = r'en el gobierno”,\(^{35}\) y luego $^{40}$ más <sup>12</sup> y texto^{49}.'
        out = normalize_vlm_markup(raw)
        self.assertIn("³⁵", out)
        self.assertIn("⁴⁰", out)
        self.assertIn("¹²", out)
        self.assertIn("⁴⁹", out)
        self.assertNotIn(r"\(^{35}\)", out)
        self.assertNotIn("<sup>", out)

    def test_detect_repetition_loops_and_clean_text(self) -> None:
        norm = SpanishNormalizer(enable_symspell=False)
        clean = (
            "Cuando el ejército comenzó con bombardeos contra la población quedó claro "
            "que no se trataba de un grupo aislado sino de comunidades enteras en Chiapas "
            "que exigían justicia, democracia y libertad para todos los pueblos indígenas."
        )
        is_loop, _ = detect_vlm_repetition_loop(clean, norm)
        self.assertFalse(is_loop)

        bleed_loop = "© algiq(1900) " + " ".join(["alssw1920 zobobib zobobib"] * 18)
        is_loop, reason = detect_vlm_repetition_loop(bleed_loop, norm)
        self.assertTrue(is_loop, f"Expected loop on bleed_loop, got {reason}")

        counting = " ".join(f"el {n} de enero," for n in range(195, 220))
        is_loop, reason = detect_vlm_repetition_loop(counting, norm)
        self.assertTrue(is_loop, f"Expected loop on counting, got {reason}")

        math_loop = "\n".join([r"$$4n\div3\times4$$"] * 10)
        is_loop, reason = detect_vlm_repetition_loop(math_loop, norm)
        self.assertTrue(is_loop, f"Expected loop on math_loop, got {reason}")

    def test_glm_plain_digit_and_merged_footnote_splitting_and_linking(self) -> None:
        blocks = [
            "Idealizarlos como muchos hacen, es favorecer a la confusión.21 Y otros citan la UNAM”.22",
            "Además consultan a 523 comunidades indígenas”.[57]",
            "21 Jacobo, Romero César, Los altos de Chiapas, Planeta, México, 1994, p. 51.\n22 La Jornada, 6 de febrero de 2000.",
            "85 Marcos en Le Bot, Yvon, Op. Cit., p. 302. 86 Por su carácter clandestino, resulta difícil afirmar una cifra exacta en 1994.",
        ]
        body, fns = split_vlm_body_and_footnotes(blocks)
        self.assertEqual(len(body), 2)
        self.assertEqual([lbl for lbl, _ in fns], ["21", "22", "85", "86"])

        linked: set[tuple[int, str]] = set()
        html1 = _render_para_with_sup_links(body[0], 29, {"21", "22"}, linked)
        self.assertIn('href="#fn-29-21"', html1)
        self.assertIn('href="#fn-29-22"', html1)
        html2 = _render_para_with_sup_links(body[1], 81, {"57"}, linked)
        self.assertIn('href="#fn-81-57"', html2)
        self.assertEqual(len(linked), 3)

    def test_glm_default_resolution_and_auto_recommendations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertIsNone(resolve_default_vlm_engine(root))

            # Create fake llama-server + both GLM-OCR and PaddleOCR-VL files -> GLM-OCR wins!
            llama_dir = root / "llama"
            llama_dir.mkdir(parents=True)
            (llama_dir / "llama-server.exe").write_bytes(b"stub")
            (llama_dir / "llama-server").write_bytes(b"stub")
            gdir = root / "models" / "glm_ocr"
            gdir.mkdir(parents=True)
            (gdir / "GLM-OCR-Q8_0.gguf").write_bytes(b"GGUF")
            (gdir / "mmproj-GLM-OCR-Q8_0.gguf").write_bytes(b"GGUF")
            pdir = root / "models" / "paddleocr_vl_16"
            pdir.mkdir(parents=True)
            (pdir / "PaddleOCR-VL-1.6-GGUF.gguf").write_bytes(b"GGUF")
            (pdir / "PaddleOCR-VL-1.6-GGUF-mmproj.gguf").write_bytes(b"GGUF")
            (pdir / "chat_template.jinja").write_text("{{messages}}", encoding="utf-8")

            self.assertEqual(resolve_default_vlm_engine(root), "glm-ocr")

            rec_img = assess_vlm_recommendation(input_kind="image_folder", toolset_dir=root)
            self.assertTrue(rec_img["recommended"])
            self.assertEqual(rec_img["level"], "strong")
            self.assertTrue(rec_img["installed"])

            rec_scan = assess_vlm_recommendation(
                input_kind="pdf",
                preflight={"born_digital_pct": 0.0, "ocr_needed_pages_est": 120, "n_pages": 120, "archetype": "text_reflowable_1col"},
                toolset_dir=root / "empty",
            )
            self.assertTrue(rec_scan["recommended"])
            self.assertFalse(rec_scan["installed"])
            self.assertIn("setup --include-vlm", rec_scan["action_hint"])

            rec_dig = assess_vlm_recommendation(
                input_kind="pdf",
                preflight={"born_digital_pct": 99.5, "ocr_needed_pages_est": 1, "n_pages": 400, "archetype": "text_reflowable_1col"},
                toolset_dir=root / "empty",
            )
            self.assertFalse(rec_dig["recommended"])
            self.assertEqual(rec_dig["level"], "none")

            rec_lowconf = assess_vlm_recommendation(input_kind="pdf", avg_ocr_conf=64.0, toolset_dir=root / "empty")
            self.assertTrue(rec_lowconf["recommended"])

    def test_bootstrap_manifest_includes_glm_ocr_default_and_paddle_alt(self) -> None:
        by_id = {a.asset_id: a for a in ASSET_MANIFEST}
        for aid in (
            "glm_ocr_q8_model",
            "glm_ocr_q8_mmproj",
            "paddleocr_vl_16_model",
            "paddleocr_vl_16_mmproj",
            "paddleocr_vl_16_template",
            "llama_server_cuda",
            "llama_cudart_cuda",
            "llama_server_vulkan",
        ):
            self.assertIn(aid, by_id)
            self.assertTrue(by_id[aid].optional)
        self.assertGreaterEqual(len(by_id["glm_ocr_q8_model"].sources), 4)
        self.assertEqual(by_id["glm_ocr_q8_model"].license, "MIT")
        self.assertGreaterEqual(len(by_id["paddleocr_vl_16_model"].sources), 3)
        self.assertEqual(get_preset("photographed-pages").ocr_engine, "auto")
        self.assertEqual(get_preset("born-digital").ocr_engine, "classic")


if __name__ == "__main__":
    unittest.main()
