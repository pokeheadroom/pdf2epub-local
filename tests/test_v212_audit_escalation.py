"""Unit tests for v2.12 (Pass 2) sliding-window corruption audit and targeted escalation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pdf2epub_local.normalize import SpanishNormalizer  # noqa: E402
from pdf2epub_local.recovery import (  # noqa: E402
    assess_embedded_ocr_health,
    detect_sliding_window_corruption,
    sauvola_bleed_preprocess,
)


class TestV212AuditAndEscalation(unittest.TestCase):
    def setUp(self) -> None:
        self.norm_es = SpanishNormalizer(enable_symspell=False)

    def test_sliding_window_flags_ezln_p24_bleed_through_despite_clean_bottom(self) -> None:
        ezln_p24_lines = [
            "18",
            "EZLN: análisis 1arxisi",
            "Se Una Liha",
            "las crecientes movilizaciones que se suse; daa",
            "de México y el carácter combativo que ¿stas Miles ivtaad",
            "Un estallido social de magni¿udes CRA",
            "¡ : a $50, Cor",
            "GENT dls",
            "ble Si Cin.",
            # Clean bottom paragraphs that previously diluted the page average to 0.9144
            "El movimiento social creció durante los meses siguientes en todo el país.",
            "Las comunidades organizadas defendieron sus derechos históricos y culturales.",
            "En diversas ciudades se llevaron a cabo marchas y foros de discusión.",
            "La sociedad civil respondió con solidaridad frente a los acontecimientos.",
            "Estos procesos marcaron un cambio profundo en la historia política de México.",
        ]
        sw = detect_sliding_window_corruption(ezln_p24_lines, self.norm_es, lang="es")
        self.assertTrue(sw["flagged"], f"Expected ezln p.24 bleed-through to fail sliding window: {sw}")
        self.assertGreater(sw["worst_noise_ratio"], 0.30)

    def test_sliding_window_stays_green_on_clean_spanish_and_english_prose(self) -> None:
        clean_es = [
            "En 1994 el levantamiento en Chiapas abrió un debate profundo sobre la democracia.",
            "Las organizaciones sociales de México plantearon demandas concretas de justicia.",
            "Durante los años siguientes, el diálogo con el gobierno avanzó lentamente.",
        ]
        sw_es = detect_sliding_window_corruption(clean_es, self.norm_es, lang="es")
        self.assertFalse(sw_es["flagged"], f"False positive on clean Spanish prose: {sw_es}")

        clean_en = [
            "The book was first published in London in 1946 by Hollis and Carter.",
            "Leon Trotsky worked on the final chapters during his exile in Mexico City.",
            "Historical documents from 1929 to 1940 reveal extensive archival notes.",
        ]
        sw_en = detect_sliding_window_corruption(clean_en, None, lang="en")
        self.assertFalse(sw_en["flagged"], f"False positive on clean English prose: {sw_en}")

    def test_embedded_ocr_health_catches_ligatures_fused_apostrophe_and_superscript(self) -> None:
        noisy_en = (
            "The official letter from 20'h August mentioned ofJoseph Stalin and his plans. "
            "The oficial attack on Trotsky soon extended to literature with a tendency1 "
            "that caused terrible suferings across the continent."
        )
        eh = assess_embedded_ocr_health(noisy_en, None, lang="en")
        self.assertFalse(eh["healthy"])
        self.assertTrue(eh["recommend_vlm"])
        self.assertIn("missing_ligature", eh["flagged_signals"])
        self.assertIn("fused_words", eh["flagged_signals"])
        self.assertIn("apostrophe_digit_artifact", eh["flagged_signals"])
        self.assertIn("inline_superscript_digit", eh["flagged_signals"])

        clean_en = (
            "The official letter from August 20, 1936 discussed Joseph Stalin and his policies. "
            "The official attack on Trotsky extended to literature with a clear political tendency."
        )
        eh_clean = assess_embedded_ocr_health(clean_en, None, lang="en")
        self.assertTrue(eh_clean["healthy"], f"Unexpected unhealthy embedded check: {eh_clean}")

    def test_sauvola_bleed_preprocess_lifts_faint_bleed_keeping_dark_ink(self) -> None:
        import numpy as np

        img = np.full((120, 120, 3), 232, dtype=np.uint8)
        # Faint reverse-side bleed-through (~205 gray)
        img[20:40, 20:90] = 205
        # Dark foreground ink (~35 gray)
        img[60:80, 20:90] = 35
        out = sauvola_bleed_preprocess(img)
        self.assertEqual(out.shape, (120, 120))
        self.assertGreater(float(out[25:35, 30:80].mean()), 240.0)
        self.assertLess(float(out[65:75, 30:80].mean()), 80.0)


if __name__ == "__main__":
    unittest.main()
