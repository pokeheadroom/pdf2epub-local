"""Regression tests for generalized v2.10 fixes (zero book-specific hardcoding)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pdf2epub_local.epub_builder import EpubChapter, write_epub3
from pdf2epub_local.forensics import BookForensics, PageProfile
from pdf2epub_local.layout import clean_pages_and_infer_offset
from pdf2epub_local.normalize import SpanishNormalizer, detect_document_language
from pdf2epub_local.ocr import LineBox, PageTextResult
from pdf2epub_local.pipeline import _detect_chapter_heading, _leading_chapter_num
from pdf2epub_local.recovery import audit_epub_text_quality
from pdf2epub_local.structure import (
    BookMetadata,
    clean_filename_to_title,
    filter_junk_bookmarks,
    infer_title_from_front_pages,
    is_junk_metadata_author,
    is_junk_metadata_title,
    parse_printed_toc,
)


class TestV210GeneralizedFixes(unittest.TestCase):
    def test_junk_metadata_filters_and_filename_fallback(self) -> None:
        for bad_t in ("", "layout_draft:layout_draft.qxd.qxd", "01-FRONT.qxd", "Untitled", "scan_001.pdf"):
            self.assertTrue(is_junk_metadata_title(bad_t), f"Expected junk title: {bad_t!r}")
        for good_t in ("A Short History of Print", "Crónica del poder", "Integración y Conocimiento"):
            self.assertFalse(is_junk_metadata_title(good_t), f"Unexpected junk title: {good_t!r}")

        for bad_a in ("", "usuario", "Administrador", "qw", "Contents", "An Appraisal Of The Man", "admin@example.com"):
            self.assertTrue(is_junk_metadata_author(bad_a), f"Expected junk author: {bad_a!r}")
        for good_a in ("Leon Trotsky", "Bernal Díaz del Castillo", "Frances Stonor Saunders"):
            self.assertFalse(is_junk_metadata_author(good_a), f"Unexpected junk author: {good_a!r}")

        cleaned = clean_filename_to_title("Sample_Book_Title_(Author_Name)_(z-library.sk, 1lib.sk, z-lib.sk).pdf")
        self.assertEqual(cleaned, "Sample Book Title (Author Name)")
        self.assertNotIn("z-library", cleaned.lower())

        t_front, src_front = infer_title_from_front_pages(
            {1: "CONTENTS\nIntroduction 7", 2: "ON ART AND SOCIETY\nEdited Essays"},
            fallback_filename="fallback_book.pdf",
        )
        self.assertEqual(src_front, "front_matter_page_2")
        self.assertIn("ON ART AND SOCIETY", t_front)

        t_fb, src_fb = infer_title_from_front_pages({}, fallback_filename="My_Article_2025.pdf")
        self.assertEqual((t_fb, src_fb), ("My Article 2025", "cleaned_filename_fallback"))

    def test_language_detection_and_normalizer_switching(self) -> None:
        en_txt = (
            "The history of the modern state shows that the institutions which were built in the nineteenth century "
            "are not easily transformed by a single decree, and their defenders will always argue that reform is better."
        )
        es_txt = (
            "La historia del estado moderno demuestra que las instituciones que fueron construidas durante el siglo "
            "pasado no se transforman fácilmente por un solo decreto, y sus defensores siempre sostienen que es mejor."
        )
        pt_txt = (
            "A história do estado moderno mostra que as instituições que não são transformadas facilmente pelo governo "
            "também dependem das forças sociais em movimento, com muito esforço coletivo pela emancipação dos povos."
        )
        fr_txt = (
            "L'histoire de l'État moderne montre que les institutions qui sont établies dans cette période ne peuvent "
            "pas être changées sans un grand mouvement avec nous et pour tous les citoyens dans le pays."
        )
        self.assertEqual(detect_document_language(en_txt), "en")
        self.assertEqual(detect_document_language(es_txt), "es")
        self.assertEqual(detect_document_language(pt_txt), "pt")
        self.assertEqual(detect_document_language(fr_txt), "fr")

        norm = SpanishNormalizer(enable_symspell=True)
        norm.set_language("en")
        self.assertEqual(norm.normalize_line("note de! example and a! test"), "note de! example and a! test")
        self.assertIsNone(norm.sym)

    def test_filter_junk_scan_bookmarks(self) -> None:
        junk = [(1, f"_{i:03d}", i) for i in range(1, 20)] + [(1, "868", 20)]
        self.assertEqual(filter_junk_bookmarks(junk), [])
        real = [(1, "Introduction", 5), (1, "Chapter I: Origins", 12), (2, "Section A", 20)]
        self.assertEqual(len(filter_junk_bookmarks(real)), 3)
        mixed = real + [(1, "001", 2), (1, "page_002", 3)]
        self.assertEqual(len(filter_junk_bookmarks(mixed)), 3)

    def test_toc_dotted_leaders_with_dates_and_header_skip(self) -> None:
        norm = SpanishNormalizer(enable_symspell=False)
        lines_p2 = [
            LineBox(50, 40, 200, 56, "Índice"),
            LineBox(50, 80, 460, 94, "I. Primer ensayo sobre historia . . . . . . . . 13"),
            LineBox(50, 98, 220, 112, "14 de abril de 2002"),
            LineBox(50, 120, 460, 134, "II. Nuevas notas sobre el tema."),
            LineBox(50, 138, 460, 152, "Los objetivos principales . . . . . . . . . . . 27"),
            LineBox(50, 156, 220, 170, "21 de abril de 2004"),
            LineBox(50, 180, 460, 194, "ÍNDICE 9"),
            LineBox(50, 200, 460, 214, "8TÍTULO EN MAYÚSCULAS DEL LIBRO"),
        ]
        entries = parse_printed_toc([(2, lines_p2, 500.0)], norm, offset=-9, page_heights_by_page={2: 700.0})
        self.assertEqual(len(entries), 2)
        self.assertTrue(entries[0].title.startswith("I. Primer ensayo"))
        self.assertIn("14 de abril de 2002", entries[0].title)
        self.assertTrue(entries[1].title.startswith("II. Nuevas notas"))
        self.assertIn("Los objetivos principales", entries[1].title)
        self.assertIn("21 de abril de 2004", entries[1].title)
        self.assertEqual(entries[1].pdf_page, 18)

    def test_negative_printed_page_offset_supported(self) -> None:
        norm = SpanishNormalizer(enable_symspell=False)
        pages = {}
        for pno in range(4, 12):
            printed = pno + 9  # pdf=4 -> printed=13 => offset = -9
            pages[pno] = PageTextResult(
                pdf_page=pno, width=400.0, height=600.0, source="born_digital",
                score_selected=1.0, score_embedded=1.0, score_tesseract=None,
                deskew_angle=0.0, rotated_cw=0,
                lines=[
                    LineBox(40, 20, 360, 34, f"{printed} HEADER DE EJEMPLO", font_size=9.0),
                    LineBox(40, 100, 360, 114, "Texto del cuerpo en una línea normal.", font_size=10.5),
                ],
            )
        _cleaned, off = clean_pages_and_infer_offset(pages, norm, is_two_col_book=False)
        self.assertEqual(off, -9)

    def test_multilingual_chapter_headings_and_leading_num(self) -> None:
        ok1, h1, _ = _detect_chapter_heading("CHAPTER III. The Turning Point")
        self.assertTrue(ok1)
        self.assertEqual(h1, "CHAPTER III")
        ok2, h2, _ = _detect_chapter_heading("PART I: Critical Theory")
        self.assertTrue(ok2)
        self.assertEqual(h2, "PART I")
        ok3, _, _ = _detect_chapter_heading("Part of the reason we began early was simple.")
        self.assertFalse(ok3)
        self.assertEqual(_leading_chapter_num("IV. Something"), 4)
        self.assertEqual(_leading_chapter_num("CHAPTER XII: Next"), 12)

    def test_epub_builder_never_empty_title_and_localizes_nav(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "sample.epub"
            meta = BookMetadata(title="", language="en")
            write_epub3(
                ep,
                meta=meta,
                chapters=[EpubChapter(id="c1", filename="ch_001.xhtml", title="Intro", body_html="<p>The quick brown fox jumps over the lazy dog.</p>")],
                assets=[],
                nav_entries=[("Intro", "ch_001.xhtml", 1)],
                landmarks=[("bodymatter", "Text", "ch_001.xhtml")],
            )
            import zipfile
            with zipfile.ZipFile(ep) as z:
                opf = z.read("OEBPS/content.opf").decode("utf-8")
                nav = z.read("OEBPS/nav.xhtml").decode("utf-8")
            self.assertIn("<dc:title>Untitled</dc:title>", opf)
            self.assertIn("<dc:language>en</dc:language>", opf)
            self.assertIn("<h1>Contents</h1>", nav)
            aud = audit_epub_text_quality(ep, SpanishNormalizer(enable_symspell=False))
            self.assertTrue(aud["ok"])

    def test_dotted_initials_not_flagged_as_spaced_ocr_or_stutter(self) -> None:
        from pdf2epub_local.recovery import detect_letter_spacing_anomaly

        # Citation `"A A. G."` and name-index `"A. M.: 212"` must not false-positive
        sample_cite = "56. Lenin, A A. G. Shlyápnikov, 28 de noviembre de 1914. 57. Lenin, A A. G. Shlyápnikov, 23 de agosto de 1915."
        self.assertFalse(detect_letter_spacing_anomaly(sample_cite)["flagged"])
        sample_idx = "Abramovich, R.: 325. Buiko, A. M.: 212. Bujarin, N. I.: 27, 545. Milyutin, V. P.: 714. " * 4
        self.assertFalse(detect_letter_spacing_anomaly(sample_idx)["flagged"])

    def test_toc_continuation_with_wrapped_numbers_and_justified_line_merge(self) -> None:
        from pdf2epub_local.pdf_backend import RawWordBox, group_words_into_lines
        from pdf2epub_local.pipeline import _is_toc_continuation_text

        p3_txt = "XI. Tema uno.\n¿Qué significa? . . . . . . . . .\n179\nXII. Tema dos.\nSubtítulo . . . . . . . .\n193\nGlosario . . . . . . . . . .\n219"
        self.assertTrue(_is_toc_continuation_text(p3_txt))

        words = [
            RawWordBox(78.2, 358.0, 129.0, 368.8, "pertinentes"),
            RawWordBox(148.0, 360.5, 167.7, 368.8, "para"),
            RawWordBox(186.8, 360.8, 200.2, 365.9, "sus"),
            RawWordBox(219.3, 357.8, 267.1, 367.8, "realidades,"),
            RawWordBox(325.9, 357.8, 538.0, 368.8, "vigente en el mundo."),
        ]
        lines = group_words_into_lines(words)
        texts = [ln.text for ln in lines]
        self.assertIn("pertinentes para sus realidades,", texts)
        self.assertIn("vigente en el mundo.", texts)

    def test_standalone_document_auto_skips_covers_and_repeating_badge_stripped(self) -> None:
        from pdf2epub_local.pipeline import _is_standalone_document

        pages = [
            PageProfile(
                pdf_page=i + 1, width=612, height=792, rotation=0, chars=3000, words=450,
                images=1, has_smask=False, born_digital_text=True, mean_gray=240, std_gray=35,
                mean_sat=5, midtone_ratio=0.05, photo_score=0.03, blur_laplacian=300, cols_est=2, gutter_x_frac=0.5,
                role="cover" if i == 0 else "body_2col",
            )
            for i in range(15)
        ]
        bf = BookForensics(
            path="article.pdf", filename="article.pdf", size_mb=0.6, n_pages=15, is_mrc_pdf=False,
            source_creator="Word", source_archive_url=None, metadata_raw={}, metadata_clean={},
            metadata_issues=[], embedded_toc=[], median_width=612, median_height=792,
            archetype="text_reflowable_2col", pages=pages, stats={},
        )
        self.assertTrue(_is_standalone_document(bf, 1.0, no_covers=False))
        bf.n_pages = 200
        self.assertFalse(_is_standalone_document(bf, 1.0, no_covers=False))

        norm = SpanishNormalizer(enable_symspell=False)
        ocr_p = {
            pno: PageTextResult(
                pdf_page=pno, width=612.0, height=792.0, source="born_digital",
                score_selected=1.0, score_embedded=1.0, score_tesseract=None, deskew_angle=0.0, rotated_cw=0,
                lines=[
                    LineBox(493.0, 20.8, 535.0, 38.5, "N° 7", is_bold=True, font_size=26.0),
                    LineBox(78.0, 200.0, 300.0, 212.0, "Texto real del documento.", font_size=11.0),
                ],
            )
            for pno in range(1, 5)
        }
        cleaned, _ = clean_pages_and_infer_offset(ocr_p, norm, is_two_col_book=False)
        for cp in cleaned:
            self.assertNotIn("N° 7", " ".join(p.text for p in cp.body_paragraphs))


if __name__ == "__main__":
    unittest.main()
