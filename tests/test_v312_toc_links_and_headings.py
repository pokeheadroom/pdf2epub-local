"""Regression tests for v3.1.2 TOC anchor linking, heading integrity, headers, dates & fxl crash."""

from __future__ import annotations

import inspect
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

from unittest.mock import patch

from pdf2epub_local import __version__, pipeline
from pdf2epub_local.design_style import (
    _CALLOUT_LABEL_RE,
    assemble_pullquote_blocks,
    classify_semantic_paragraph,
)
from pdf2epub_local.layout import (
    _DATE_ONLY_HEAD_RE,
    _is_header_or_folio_line,
    _join_lines_into_paragraphs,
    clean_pages_and_infer_offset,
)
from pdf2epub_local.normalize import SpanishNormalizer
from pdf2epub_local.ocr import LineBox, PageTextResult
from pdf2epub_local.pdf_backend import RawWordBox, _join_segment_boxes
from pdf2epub_local.structure import (
    _JUNK_AUTHORS,
    extract_back_cover_blurb,
    extract_metadata_cascade,
    parse_printed_toc,
)


class _DummyPage:
    def get_size(self) -> tuple[float, float]:
        return (595.0, 842.0)

    def close(self) -> None:
        pass


class TestV312TocLinksAndHeadings(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = SpanishNormalizer("es")

    def test_version_is_3_1_2(self) -> None:
        self.assertGreaterEqual(tuple(int(x) for x in __version__.split(".")[:3]), (3, 1, 2))

    def test_convert_visual_photo_book_accepts_no_covers(self) -> None:
        sig = inspect.signature(pipeline.convert_visual_photo_book)
        self.assertIn("no_covers", sig.parameters)
        self.assertIs(sig.parameters["no_covers"].default, False)

    def test_parse_printed_toc_preserves_trailing_o_0_and_skips_headers_and_colophon(self) -> None:
        p3_lines = [
            LineBox(60, 40, 500, 55, "Editorial Demo", font_size=10.0),
            LineBox(60, 65, 500, 80, "Impreso en talleres", font_size=10.0),
            LineBox(240, 420, 340, 442, "Índice", font_size=16.0, is_bold=True),
            LineBox(60, 470, 490, 484, "El trabajo . . . . . . . . . . . . . . . . . . 10", font_size=11.0),
            LineBox(60, 492, 490, 506, "El sistema crediticio . . . . . . . . . . . . . 24", font_size=11.0),
            LineBox(60, 514, 490, 528, "1930 . . . . . . . . . . . . . . . . . . . . . . . 402", font_size=11.0),
        ]
        p4_lines = [
            LineBox(60, 30, 520, 41, "León Trotsky — Programa de Transición", font_size=8.0),
            LineBox(60, 100, 490, 114, "El proletariado . . . . . . . . . . . . . . . . 30", font_size=11.0),
        ]
        p5_lines = [
            LineBox(60, 30, 520, 41, "León Trotsky — Programa de Transición", font_size=8.0),
            LineBox(60, 100, 490, 114, "La cuestión campesina . . . . . . . . . . . . 45", font_size=11.0),
        ]
        entries = parse_printed_toc(
            [(3, p3_lines, 595.0), (4, p4_lines, 595.0), (5, p5_lines, 595.0)],
            self.norm,
            offset=0,
            page_heights_by_page={3: 842.0, 4: 842.0, 5: 842.0},
        )
        titles = [e.title for e in entries]
        self.assertIn("El trabajo", titles)
        self.assertIn("El sistema crediticio", titles)
        self.assertIn("1930", titles)
        self.assertIn("El proletariado", titles)
        self.assertIn("La cuestión campesina", titles)
        joined = " | ".join(titles)
        self.assertNotIn("Editorial Demo", joined)
        self.assertNotIn("Impreso en talleres", joined)
        self.assertNotIn("León Trotsky — Programa de Transición", joined)

    def test_junk_authors_and_back_catalog_rejection(self) -> None:
        for bad in ("toshiba", "acer", "hp", "obras escogidas", "obras completas", "selected works"):
            self.assertIn(bad, _JUNK_AUTHORS)
        catalog_lines = [
            LineBox(50, 80, 500, 96, "Consulta también nuestras otras series:", font_size=12.0),
            LineBox(50, 110, 500, 126, "• Obras escogidas tomo 1", font_size=11.0),
            LineBox(50, 132, 500, 148, "• Obras escogidas tomo 2", font_size=11.0),
            LineBox(50, 154, 500, 170, "• Obras escogidas tomo 3", font_size=11.0),
            LineBox(50, 176, 500, 192, "• Obras escogidas tomo 4", font_size=11.0),
        ]
        self.assertEqual(extract_back_cover_blurb(catalog_lines, 595.0, 842.0, self.norm), "")

    def test_metadata_cascade_excludes_toc_and_dot_leader_pages_from_description(self) -> None:
        forensics = SimpleNamespace(
            metadata_clean={"title": "Libro Demo", "author": "Toshiba"},
            metadata_issues=[],
            pages=[SimpleNamespace(born_digital_text=False, chars=0)],
            filename="demo.pdf",
            source_archive_url="",
            barcodes=[],
            n_pages=1,
            page_count=1,
            source_path="",
        )
        toc_front = (
            "Prólogo . . . . . . . . . . 9\n"
            "Capítulo uno . . . . . . . . . . 15\n"
            "Capítulo dos . . . . . . . . . . 30\n" + (" . . . . . . . . . . 40\n" * 12)
        )
        with (
            patch("pdf2epub_local.structure.render_page_rgb", return_value=None),
            patch("pdf2epub_local.structure.extract_barcodes", return_value=[]),
        ):
            meta = extract_metadata_cascade(
                forensics=forensics,
                pdf_doc=[_DummyPage()],
                ocr_back_lines=[],
                front_texts={4: toc_front},
                colophon_texts={},
                normalizer=self.norm,
            )
        self.assertEqual(meta.authors, [])
        self.assertEqual(meta.description, "")

    def test_date_only_header_guards_and_promotion(self) -> None:
        for dt in ("27 abril", "7 diciembre", "18-28 febrero", "Fines de marzo", "April 1938"):
            if dt != "April 1938":
                self.assertIsNotNone(_DATE_ONLY_HEAD_RE.match(dt), f"Should match {dt}")
        self.assertIsNotNone(_DATE_ONLY_HEAD_RE.match("abril"))
        ln_dt = LineBox(60, 45, 160, 60, "27 abril", font_size=11.0, is_bold=True)
        is_hf, _ = _is_header_or_folio_line(ln_dt, 595.0, 842.0, page_med_fs=11.0)
        self.assertFalse(is_hf)

        # Repeating "abril" header across 3 pages must NOT delete "27 abril" date stamp on page 4
        def _mk_res(pno: int, lines: list[LineBox]) -> PageTextResult:
            return PageTextResult(
                pdf_page=pno,
                width=595.0,
                height=842.0,
                source="born_digital",
                score_selected=1.0,
                score_embedded=1.0,
                score_tesseract=None,
                deskew_angle=0.0,
                rotated_cw=0,
                lines=lines,
            )

        pages = {}
        for pno in (1, 2, 3):
            pages[pno] = _mk_res(
                pno,
                [
                    LineBox(60, 40, 200, 52, "abril", font_size=10.0),
                    LineBox(60, 120, 520, 134, "Texto normal del cuerpo del documento en esta página.", font_size=11.0),
                ],
            )
        pages[4] = _mk_res(
            4,
            [
                LineBox(60, 45, 160, 60, "27 abril", font_size=11.0, is_bold=True),
                LineBox(60, 66, 520, 80, "Acontecimiento histórico registrado ese día.", font_size=11.0),
            ],
        )
        cleaned, _ = clean_pages_and_infer_offset(pages, self.norm)
        cp4 = next(cp for cp in cleaned if cp.pdf_page == 4)
        self.assertTrue(any("27 abril" in p.text for p in cp4.body_paragraphs))
        for p in cp4.body_paragraphs:
            if p.text.strip() == "27 abril":
                self.assertEqual(p.kind, "p")

        # Bold date line forces paragraph break from following sentence
        paras = _join_lines_into_paragraphs(
            [
                LineBox(60, 100, 160, 114, "27 abril", font_size=11.0, is_bold=True),
                LineBox(60, 117, 520, 131, "Texto siguiente en la misma cadencia vertical.", font_size=11.0),
            ],
            self.norm,
            pdf_page=4,
            printed_page=4,
        )
        self.assertEqual(len(paras), 2)

    def test_long_split_headers_and_multiline_display_heading_promotion(self) -> None:
        def _mk_res(pno: int, lines: list[LineBox]) -> PageTextResult:
            return PageTextResult(
                pdf_page=pno,
                width=595.0,
                height=842.0,
                source="born_digital",
                score_selected=1.0,
                score_embedded=1.0,
                score_tesseract=None,
                deskew_angle=0.0,
                rotated_cw=0,
                lines=lines,
            )

        long_hdr = "Capítulo sobre la crisis económica mundial y las tareas del proletariado internacional en la época imperialista"
        pages = {}
        for pno in (1, 2, 3):
            pages[pno] = _mk_res(
                pno,
                [
                    LineBox(60, 30, 520, 40, long_hdr, font_size=9.0),
                    LineBox(60, 120, 520, 134, "Cuerpo del libro con suficiente texto para inferir tamaño medio.", font_size=11.0),
                ],
            )
        # Page 4 carries a split substring of the long header in top band + a 14-word 2-line display title
        pages[4] = _mk_res(
            4,
            [
                LineBox(60, 30, 360, 40, "crisis económica mundial y las tareas del proletariado", font_size=9.0),
                LineBox(60, 150, 520, 168, "Las condiciones objetivas de la situación actual y la tarea inmediata de", font_size=15.0, is_bold=True),
                LineBox(60, 174, 420, 192, "construir una dirección revolucionaria", font_size=15.0, is_bold=True),
                LineBox(60, 220, 520, 234, "El desarrollo posterior confirma esta tendencia histórica con claridad.", font_size=11.0),
            ],
        )
        cleaned, _ = clean_pages_and_infer_offset(pages, self.norm)
        cp4 = next(cp for cp in cleaned if cp.pdf_page == 4)
        all_txt = " ".join(p.text for p in cp4.body_paragraphs)
        self.assertNotIn("crisis económica mundial y las tareas", all_txt)
        h2s = [p.text for p in cp4.body_paragraphs if p.kind == "h2"]
        self.assertEqual(len(h2s), 1)
        self.assertIn("construir una dirección revolucionaria", h2s[0])

    def test_join_segment_boxes_does_not_glue_standalone_romance_words(self) -> None:
        seg = [
            RawWordBox(10, 10, 70, 22, "capitalismo"),
            RawWordBox(71.5, 10, 77, 22, "y"),
            RawWordBox(78.5, 10, 120, 22, "programa"),
            RawWordBox(121.5, 10, 127, 22, "o"),
            RawWordBox(128.5, 10, 145, 22, "por"),
        ]
        joined = _join_segment_boxes(seg, avg_h=12.0, fragmented_row=False)
        self.assertEqual(joined, "capitalismo y programa o por")

    def test_callout_and_hyperlink_blue_pullquote_guards(self) -> None:
        self.assertIsNone(_CALLOUT_LABEL_RE.match("ejemplo, Hitler logró consolidar el régimen."))
        self.assertIsNotNone(_CALLOUT_LABEL_RE.match("Ejemplo 1: Caso práctico"))
        self.assertIsNotNone(_CALLOUT_LABEL_RE.match("Ejemplo: Caso práctico"))
        self.assertNotEqual(classify_semantic_paragraph("ejemplo, Hitler logró consolidar el régimen."), "callout")

        link_para = SimpleNamespace(
            kind="p",
            text="“Enlace editorial largo citado en portada”",
            color_hex="#0563c1",
            font_size=11.0,
            is_italic=False,
            is_bold=False,
            x0=60.0,
            x1=420.0,
            y0=100.0,
            y1=116.0,
        )
        blocks = assemble_pullquote_blocks([link_para], page_w=595.0)
        self.assertEqual(len(blocks), 1)
        self.assertFalse(getattr(blocks[0], "is_pullquote", False))

    def test_normalize_legacy_quotes_pua_bullets_and_balanced_single_quotes(self) -> None:
        out = self.norm.normalize_line("\uf0b7 \u201eL\u2019agonie\u201f 'economía' \uf0a7 \uf0d8 \uf0fc")
        self.assertIn("•", out)
        self.assertIn("▸", out)
        self.assertIn("✓", out)
        self.assertNotIn("\uf0b7", out)
        self.assertNotIn("\uf0a7", out)
        self.assertNotIn('"', out)
        self.assertIn("'L'agonie'", out)
        self.assertIn("'economía'", out)

    def test_vlm_ocr_header_cap_and_dot_leader_cleanup(self) -> None:
        vlm_src = Path(pipeline.__file__).resolve().parent / "vlm_ocr.py"
        txt = vlm_src.read_text(encoding="utf-8")
        self.assertIn("4 <= len(nk) <= 180", txt)
        self.assertIn(r're.sub(r"(?:\.\s*){4,}", " ", b_clean)', txt)
        cleaned = re.sub(r"(?:\.\s*){4,}", " ", "Capítulo uno . . . . . . . . . . 12")
        self.assertNotIn(". . . .", cleaned)


if __name__ == "__main__":
    unittest.main()
