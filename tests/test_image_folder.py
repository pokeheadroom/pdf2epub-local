"""Unit tests for image_folder.py and image-only scan forensics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from click.testing import CliRunner
from PIL import Image, ImageDraw

from pdf2epub_local.cli import main
from pdf2epub_local.forensics import inspect_pdf
from pdf2epub_local.image_folder import (
    assemble_images_to_pdf,
    discover_images,
    natural_sort_key,
    preprocess_photo_page,
)


def _make_text_page_image(path: Path, *, landscape: bool = False) -> None:
    size = (900, 600) if landscape else (600, 900)
    im = Image.new("RGB", size, color=(242, 238, 228))
    draw = ImageDraw.Draw(im)
    y = 90
    for _ in range(18):
        draw.rectangle([70, y, size[0] - 70, y + 12], fill=(22, 22, 22))
        y += 32
    im.save(path, format="JPEG", quality=90)


def _make_blank_page_image(path: Path) -> None:
    rng = np.random.default_rng(42)
    arr = np.clip(242 + rng.normal(0, 2.5, size=(900, 600, 3)), 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=90)


class TestImageFolderSupport(unittest.TestCase):
    def test_natural_sort_and_discover_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["page_10.jpg", "page_2.jpg", "page_1.png", ".hidden.jpg", "notes.txt"]:
                (root / name).write_bytes(b"stub")
            work = root / "_work"
            work.mkdir()
            (work / "ignored.jpg").write_bytes(b"stub")

            found = discover_images(root)
            self.assertEqual([p.name for p in found], ["page_1.png", "page_2.jpg", "page_10.jpg"])
            self.assertLess(natural_sort_key(Path("img_2.jpg")), natural_sort_key(Path("img_10.jpg")))

    def test_preprocess_detects_blank_and_rotates_landscape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blank_src = root / "p1_blank.jpg"
            text_src = root / "p2_text.jpg"
            _make_blank_page_image(blank_src)
            _make_text_page_image(text_src, landscape=True)

            r_blank = preprocess_photo_page(blank_src, root / "out_blank.jpg", 1)
            r_text = preprocess_photo_page(text_src, root / "out_text.jpg", 2)

            self.assertTrue(r_blank.is_blank)
            self.assertFalse(r_text.is_blank)
            self.assertTrue(r_text.rotated_portrait)
            self.assertGreater(r_text.height, r_text.width)

    def test_assemble_pdf_and_forensics_image_only_scan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pages = []
            for i in range(5):
                p = root / f"page_{i + 1}.jpg"
                _make_text_page_image(p)
                pages.append(p)
            pdf_out = root / "assembled.pdf"
            assemble_images_to_pdf(pages, pdf_out, dpi=200)
            self.assertTrue(pdf_out.exists())
            self.assertGreater(pdf_out.stat().st_size, 1000)

            forensics = inspect_pdf(pdf_out, sample_metrics_all=True)
            self.assertEqual(forensics.n_pages, 5)
            # Middle pages (2, 3, 4) have no embedded text but strong ink contrast -> body_1col, NOT blank
            middle_roles = [forensics.pages[i].role for i in (1, 2, 3)]
            self.assertEqual(middle_roles, ["body_1col", "body_1col", "body_1col"])
            self.assertEqual(forensics.archetype, "text_reflowable_1col")

    def test_cli_convert_routes_directory_to_image_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "scans"
            img_dir.mkdir()
            _make_text_page_image(img_dir / "01.jpg")
            out_epub = root / "out.epub"

            runner = CliRunner()
            with mock.patch("pdf2epub_local.cli.convert_image_folder_to_epub") as mock_fn:
                mock_fn.return_value = {"epubcheck": {"ok": True, "skipped": True}}
                result = runner.invoke(
                    main,
                    ["convert", str(img_dir), "-o", str(out_epub), "--no-photo-preprocess", "--keep-blank-pages"],
                )
                self.assertEqual(result.exit_code, 0, result.output)
                mock_fn.assert_called_once()
                _, kwargs = mock_fn.call_args
                self.assertFalse(kwargs["preprocess_photos"])
                self.assertFalse(kwargs["skip_blank_pages"])


if __name__ == "__main__":
    unittest.main()
