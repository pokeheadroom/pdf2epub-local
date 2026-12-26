"""Unit tests for the editorial complexity classifier, standalone HTML exporter, and FXL-editorial EPUB3."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

from pdf2epub_local.complexity import _hue_bucket, assess_layout_complexity
from pdf2epub_local.html_export import export_designed_html, export_editorial_fxl_epub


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


class TestComplexityAndHtmlExport(unittest.TestCase):
    def test_hue_bucket_groups_saturated_colors_and_ignores_gray(self) -> None:
        self.assertIsNone(_hue_bucket("#000000"))
        self.assertIsNone(_hue_bucket("#888888"))
        self.assertIsNone(_hue_bucket(""))
        b_blue = _hue_bucket("#3884ff")
        b_orange = _hue_bucket("#ff8a57")
        self.assertIsNotNone(b_blue)
        self.assertIsNotNone(b_orange)
        self.assertNotEqual(b_blue, b_orange)

    def test_complexity_classifier_scores_plain_image_pdf_low(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdf = Path(td) / "plain.pdf"
            _make_sample_pdf(pdf, n_pages=2)
            rep = assess_layout_complexity(pdf)
            self.assertIn(rep.classification, ("reflowable", "hybrid_rich", "designed_editorial"))
            self.assertGreaterEqual(rep.score, 0.0)
            self.assertLessEqual(rep.score, 100.0)
            self.assertIn("score_breakdown", rep.metrics)

    def test_export_designed_html_folder_and_single_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdf = Path(td) / "sample.pdf"
            _make_sample_pdf(pdf, n_pages=2)
            out_html = Path(td) / "out.html"
            res = export_designed_html(pdf, out_html, dpi=96, single_file=False)
            self.assertEqual(res["pages"], 2)
            self.assertTrue(out_html.exists())
            txt = out_html.read_text(encoding="utf-8")
            self.assertIn("out_pages/page_0001.jpg", txt)
            self.assertIn('class="text-layer"', txt)
            self.assertTrue((Path(td) / "out_pages" / "page_0002.jpg").exists())

            out_sf = Path(td) / "single.html"
            res_sf = export_designed_html(pdf, out_sf, dpi=72, single_file=True)
            self.assertTrue(res_sf["single_file"])
            self.assertIn("data:image/jpeg;base64,", out_sf.read_text(encoding="utf-8"))

    def test_export_editorial_fxl_epub_structure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdf = Path(td) / "sample.pdf"
            _make_sample_pdf(pdf, n_pages=2)
            out_ep = Path(td) / "editorial.epub"
            res = export_editorial_fxl_epub(pdf, out_ep, dpi=96, title="Manual Test")
            self.assertEqual(res["mode"], "editorial_fxl_epub3")
            self.assertEqual(res["pages"], 2)
            with zipfile.ZipFile(out_ep) as zf:
                opf = zf.read("OEBPS/content.opf").decode("utf-8")
                self.assertIn("rendition:layout", opf)
                self.assertIn("pre-paginated", opf)
                css = zf.read("OEBPS/styles/book.css").decode("utf-8")
                self.assertIn(".fxl-text-layer", css)
                p1 = zf.read("OEBPS/page_0001.xhtml").decode("utf-8")
                self.assertIn('class="fxl-stage"', p1)
                self.assertIn("images/page_0001.jpg", p1)


if __name__ == "__main__":
    unittest.main()
