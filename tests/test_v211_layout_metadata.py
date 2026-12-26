"""Unit tests for v2.11 (Pass 1) layout, caption masking, footnotes, anchors, spreads & metadata."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pdf2epub_local.layout import (  # noqa: E402
    _join_lines_into_paragraphs,
    _split_column_footnotes,
    clean_pages_and_infer_offset,
    compute_consensus_folio_offset,
    is_horizontal_spread,
    split_horizontal_spread_lines,
)
from pdf2epub_local.normalize import SpanishNormalizer, disambiguate_stray_closing_quotes  # noqa: E402
from pdf2epub_local.ocr import LineBox, PageTextResult  # noqa: E402
from pdf2epub_local.pdf_backend import RawWordBox, group_words_into_lines  # noqa: E402
from pdf2epub_local.structure import (  # noqa: E402
    is_half_title_or_imprint_block,
    is_junk_metadata_author,
    is_truncated_title_string,
    sanitize_metadata_title,
    split_cover_title_and_author,
)


class TestV211LayoutAndMetadata(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = SpanishNormalizer(enable_symspell=False)

    def test_column_scoped_justified_word_burst_order(self) -> None:
        words: list[RawWordBox] = []
        # Populate 2-column body lines above and below so gutter detection sees both columns
        for row_i in range(6):
            y0 = 100.0 + row_i * 16.0
            words.append(RawWordBox(78.0, y0, 290.0, y0 + 11.0, "izquierda linea de ejemplo regular", font_size=11.0))
            words.append(RawWordBox(326.0, y0, 538.0, y0 + 11.0, "derecha linea de ejemplo regular", font_size=11.0))
        # Stretched justified line in col 1 with baseline jitter (`realidades,` slightly above `para`/`sus`)
        y_jit = 196.0
        words.extend([
            RawWordBox(78.2, y_jit, 129.0, y_jit + 10.8, "pertinentes", font_size=11.0),
            RawWordBox(148.0, y_jit + 2.5, 167.7, y_jit + 10.8, "para", font_size=11.0),
            RawWordBox(186.8, y_jit + 2.8, 200.2, y_jit + 7.9, "sus", font_size=11.0),
            RawWordBox(219.3, y_jit - 0.2, 267.1, y_jit + 9.8, "realidades,", font_size=11.0),
            RawWordBox(286.1, y_jit + 2.9, 290.4, y_jit + 7.8, "e", font_size=11.0),
            RawWordBox(325.9, y_jit - 0.2, 538.0, y_jit + 10.8, "vigente en el mundo actual", font_size=11.0),
        ])
        lines = group_words_into_lines(words)
        joined_texts = [ln.text for ln in lines]
        self.assertIn("pertinentes para sus realidades, e", joined_texts)
        self.assertNotIn("para", joined_texts)
        self.assertNotIn("sus", joined_texts)

    def test_horizontal_spread_detection_and_split(self) -> None:
        lines = [
            LineBox(80, 120, 480, 134, "Columna izquierda página par"),
            LineBox(80, 140, 480, 154, "Segundo párrafo izquierda"),
            LineBox(700, 120, 1100, 134, "Columna derecha página impar"),
            LineBox(700, 140, 1100, 154, "Segundo párrafo derecha"),
        ]
        self.assertTrue(is_horizontal_spread(lines, 1224.0, 792.0))
        left, right = split_horizontal_spread_lines(lines, 1224.0)
        self.assertEqual(len(left), 2)
        self.assertEqual(len(right), 2)
        self.assertAlmostEqual(right[0].x0, 88.0, delta=0.5)
        self.assertFalse(is_horizontal_spread(lines, 612.0, 792.0))

    def test_midword_soft_hyphen_and_stray_closing_quote(self) -> None:
        col = [
            LineBox(38.0, 400.0, 312.5, 410.6, "bién se introdujo el chasis para placas múltiples, así como me-", font_size=8.2),
            LineBox(38.0, 415.1, 312.8, 425.6, "canismos para cambiar las placas mediante un sistema de", font_size=8.2),
            LineBox(38.0, 429.8, 312.5, 440.3, 'alcanzaban 1/1000 de segundo." Por esos mismos años,', font_size=8.2),
        ]
        paras = _join_lines_into_paragraphs(col, self.norm, 47, 45)
        self.assertEqual(len(paras), 1)
        self.assertIn("mecanismos", paras[0].text)
        self.assertNotIn("me-", paras[0].text)
        self.assertIn("segundo. Por", paras[0].text)
        # Balanced quotes must remain untouched
        balanced, n_rem = disambiguate_stray_closing_quotes('Dijo: "hola mundo." Luego salió.')
        self.assertEqual(n_rem, 0)
        self.assertEqual(balanced, 'Dijo: "hola mundo." Luego salió.')
        # Stray closing curly quote must be cleared
        fixed, n_rem2 = disambiguate_stray_closing_quotes("alcanzaban 1/1000 de segundo.” Por esos años.")
        self.assertEqual(n_rem2, 1)
        self.assertEqual(fixed, "alcanzaban 1/1000 de segundo. Por esos años.")
        self.assertTrue(self.norm.can_dehyphenate("mejora", "miento"))
        self.assertFalse(self.norm.can_dehyphenate("zaristas", "estalinistas"))

    def test_hybrid_numbered_and_unnumbered_footnotes(self) -> None:
        # Case A: numbered footnotes with dot & fs=1.0 (ClearScan heights drop from 13.1 to 9.4)
        col_a = [
            LineBox(88, 500 + i * 15.5, 505, 513.1 + i * 15.5, f"Línea de texto normal número {i} en la página.", font_size=1.0)
            for i in range(12)
        ] + [
            LineBox(99, 728.6, 418, 738.0, "56. Lenin, A A. G. Shlyápnikov, 28 de noviembre de 1914.", font_size=1.0),
            LineBox(99, 739.8, 408, 749.2, "57. Lenin, A A. G. Shlyápnikov, 23 de agosto de 1915.", font_size=1.0),
        ]
        body_a, fns_a = _split_column_footnotes(col_a, 842.0)
        self.assertEqual(len(fns_a), 2)
        self.assertTrue(fns_a[0].text.startswith("56."))
        self.assertEqual(len(body_a), 12)

        # Case B: unnumbered bottom publisher note (Trotsky Lit p.31 geometry)
        col_b = [
            LineBox(26, 380 + i * 12.2, 316, 389.7 + i * 12.2, f"Body prose line {i} discussing literature and theory.", font_size=7.6)
            for i in range(11)
        ] + [
            LineBox(26, 514.2, 316, 523.9, "Materialistic dialectics are", font_size=7.6),
            LineBox(35, 535.0, 311, 542.8, "Originally published in Moscow, Literature and Revolution was", font_size=8.2),
            LineBox(27, 544.1, 294, 551.8, "translated into English by Rose Strunsky and appeared in 1925.", font_size=8.2),
        ]
        body_b, fns_b = _split_column_footnotes(col_b, 576.0)
        self.assertEqual(len(fns_b), 2)
        self.assertIn("Materialistic dialectics are", body_b[-1].text)
        self.assertIn("Originally published", fns_b[0].text)

    def test_consensus_folio_offset_beyond_two_with_outliers(self) -> None:
        # pdf_page - printed_folio = -3 (e.g. pdf 563 -> printed 566), plus two OCR outliers
        pairs = [(p, p + 3) for p in range(20, 60)] + [(30, 99), (45, 2)]
        self.assertEqual(compute_consensus_folio_offset(pairs, max_abs_offset=30), -3)
        # Ensure clean_pages_and_infer_offset propagates offset=-3 without clamping to 2
        pages = {}
        for pno in range(20, 30):
            pages[pno] = PageTextResult(
                pdf_page=pno,
                width=595.0,
                height=842.0,
                source="born_digital",
                score_selected=1.0,
                score_embedded=1.0,
                score_tesseract=None,
                deskew_angle=0.0,
                rotated_cw=0,
                lines=[
                    LineBox(88, 40, 120, 52, str(pno + 3), font_size=10.0),
                    LineBox(88, 120, 500, 134, "Texto del cuerpo principal del libro.", font_size=11.0),
                ],
            )
        _cps, off = clean_pages_and_infer_offset(pages, self.norm)
        self.assertEqual(off, -3)

    def test_cover_split_metadata_sanitization_and_half_title(self) -> None:
        # Sparse cover with fs=1.0 ClearScan heights (Stalin p.2)
        cov = [
            LineBox(100, 100, 260, 125.9, "STALIN", font_size=1.0),
            LineBox(90, 150, 280, 163.0, "AN APPRAISAL OF THE MAN", font_size=1.0),
            LineBox(105, 168, 265, 181.0, "AND HIS INFLUENCE", font_size=1.0),
            LineBox(120, 260, 240, 268.8, "LEON TROTSKY", font_size=1.0),
            LineBox(150, 480, 210, 487.1, "London", font_size=1.0),
        ]
        title, auths = split_cover_title_and_author(cov, 579.0)
        self.assertIn("STALIN", title)
        self.assertNotIn("TROTSKY", title)
        self.assertEqual(auths, ["Leon Trotsky"])

        # Underscored / truncated metadata cleanup
        self.assertEqual(
            sanitize_metadata_title("TROTSKY on Literature _and Art Edited with an introduct"),
            "TROTSKY on Literature and Art",
        )
        self.assertTrue(is_truncated_title_string("TROTSKY on Literature _and Art Edited with an introduct"))

        # Garbled running header / subtitle rejected as author
        self.assertTrue(is_junk_metadata_author("Anális Mrxista De Una Lucha"))

        # Half-title / publisher imprint detection
        self.assertTrue(is_half_title_or_imprint_block("COLECCION"))
        self.assertTrue(is_half_title_or_imprint_block("DE EDITORES MEXICANOS UNIDOS, S. A."))
        self.assertTrue(is_half_title_or_imprint_block("L. GONZALEZ OBREGON No. 5-B MEXICO 1, D."))
        self.assertFalse(is_half_title_or_imprint_block("En el año de 1910 comenzó una gran transformación social en todo el país."))


if __name__ == "__main__":
    unittest.main()
