"""Unit tests for PaddleOCR-VL-1.6 markup normalization, loop guards, and manifest entries."""

from __future__ import annotations

import unittest

from pdf2epub_local.bootstrap import ASSET_MANIFEST
from pdf2epub_local.normalize import SpanishNormalizer
from pdf2epub_local.presets import get_preset
from pdf2epub_local.vlm_ocr import detect_vlm_repetition_loop, normalize_vlm_markup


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

        # Bleed-through ngram loop (alssw1920 zobobib)
        bleed_loop = "© algiq(1900) " + " ".join(["alssw1920 zobobib zobobib"] * 18)
        is_loop, reason = detect_vlm_repetition_loop(bleed_loop, norm)
        self.assertTrue(is_loop, f"Expected loop on bleed_loop, got {reason}")

        # Monotonic counting hallucination (203 de enero, 204 de enero...)
        counting = " ".join(f"el {n} de enero," for n in range(195, 220))
        is_loop, reason = detect_vlm_repetition_loop(counting, norm)
        self.assertTrue(is_loop, f"Expected loop on counting, got {reason}")

        # Repeated LaTeX math lines
        math_loop = "\n".join([r"$$4n\div3\times4$$"] * 10)
        is_loop, reason = detect_vlm_repetition_loop(math_loop, norm)
        self.assertTrue(is_loop, f"Expected loop on math_loop, got {reason}")

    def test_bootstrap_manifest_includes_optional_paddleocr_vl_and_preset(self) -> None:
        by_id = {a.asset_id: a for a in ASSET_MANIFEST}
        for aid in (
            "paddleocr_vl_16_model",
            "paddleocr_vl_16_mmproj",
            "paddleocr_vl_16_template",
            "llama_server_cuda",
            "llama_cudart_cuda",
            "llama_server_vulkan",
        ):
            self.assertIn(aid, by_id)
            self.assertTrue(by_id[aid].optional)
        self.assertEqual(len(by_id["paddleocr_vl_16_model"].sources), 2)
        self.assertEqual(get_preset("photographed-pages").ocr_engine, "auto")


if __name__ == "__main__":
    unittest.main()
