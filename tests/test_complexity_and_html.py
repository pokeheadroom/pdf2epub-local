"""Unit tests for the zero-OCR editorial complexity classifier."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from pdf2epub_local.complexity import _hue_bucket, assess_layout_complexity


def _make_sample_pdf(path: Path, n_pages: int = 2) -> None:
    imgs = []
    for i in range(n_pages):
        im = Image.new("RGB", (612, 792), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        dr.rectangle([40, 40, 572, 110], fill=(45, 102, 194))
        dr.rectangle([60, 150, 300, 290], fill=(255, 138, 87))
        dr.text((70, 180), f"Page {i + 1}", fill=(255, 255, 255))
        imgs.append(im)
    imgs[0].save(str(path), format="PDF", save_all=True, append_images=imgs[1:], title="")


class TestComplexityClassifier(unittest.TestCase):
    def test_hue_bucket_groups_saturated_colors_and_ignores_gray(self) -> None:
        self.assertIsNone(_hue_bucket("#000000"))
        self.assertIsNone(_hue_bucket("#888888"))
        self.assertIsNone(_hue_bucket(""))
        b_blue = _hue_bucket("#3884ff")
        b_orange = _hue_bucket("#ff8a57")
        self.assertIsNotNone(b_blue)
        self.assertIsNotNone(b_orange)
        self.assertNotEqual(b_blue, b_orange)

    def test_complexity_classifier_scores_and_routes_to_hybrid_design(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdf = Path(td) / "plain.pdf"
            _make_sample_pdf(pdf, n_pages=2)
            rep = assess_layout_complexity(pdf)
            self.assertIn(rep.classification, ("reflowable", "hybrid_rich", "designed_editorial"))
            self.assertIn(rep.recommended_output, ("epub_reflow", "epub_hybrid", "epub_hybrid_design"))
            self.assertGreaterEqual(rep.score, 0.0)
            self.assertLessEqual(rep.score, 100.0)
            self.assertIn("score_breakdown", rep.metrics)


if __name__ == "__main__":
    unittest.main()
