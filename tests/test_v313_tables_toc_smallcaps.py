from __future__ import annotations

import unittest
import numpy as np

from pdf2epub_local.layout import _is_header_or_folio_line, clean_pages_and_infer_offset
from pathlib import Path
from unittest.mock import patch
import tempfile

from pdf2epub_local.layout_onnx import detect_bordered_tables, extract_scanned_table_item
from pdf2epub_local.normalize import (
    SpanishNormalizer,
    collapse_spaced_letters,
    is_mixed_case_ocr_token,
    repair_smallcaps_mixed_case,
)
from pdf2epub_local.ocr import LineBox, PageTextResult
from pdf2epub_local.pipeline import (
    _enrich_metadata_from_title_and_colophon,
    _is_toc_continuation_text,
)
from pdf2epub_local.recovery import score_text_candidate
from types import SimpleNamespace
from pdf2epub_local.structure import BookMetadata, parse_printed_toc


class TestSmallCapsAndOcrNormalization(unittest.TestCase):
    def test_is_mixed_case_ocr_token(self) -> None:
        self.assertTrue(is_mixed_case_ocr_token("pEReGRiNaCiOnES"))
        self.assertTrue(is_mixed_case_ocr_token("LaBeRiNtO"))
        self.assertFalse(is_mixed_case_ocr_token("Peregrinaciones"))
        self.assertFalse(is_mixed_case_ocr_token("CONACYT"))
        self.assertFalse(is_mixed_case_ocr_token("McDonald"))

    def test_repair_smallcaps_mixed_case(self) -> None:
        out, n = repair_smallcaps_mixed_case("EL LaBeRiNtO DE pEReGRiNaCiOnES")
        self.assertGreaterEqual(n, 2)
        self.assertEqual(out, "EL Laberinto DE peregrinaciones")

    def test_collapse_spaced_letters(self) -> None:
        out, n = collapse_spaced_letters("I N T R O D U C C I Ó N")
        self.assertEqual(n, 1)
        self.assertEqual(out, "INTRODUCCIÓN")
        # Must not collapse normal Spanish prose with single-letter conjunctions
        prose = "El camino y la fe o la ruta a pie"
        out2, n2 = collapse_spaced_letters(prose)
        self.assertEqual(n2, 0)
        self.assertEqual(out2, prose)

    def test_spanish_ocr_glyph_rules(self) -> None:
        norm = SpanishNormalizer()
        self.assertEqual(norm.clean_paragraph("caminos 0 senderos"), "caminos o senderos")
        self.assertEqual(norm.clean_paragraph("en la región] norte"), "en la región norte")
        self.assertEqual(norm.clean_paragraph("Cuapro 11"), "Cuadro 11")
        self.assertEqual(norm.clean_paragraph("CUAPRO 1"), "CUADRO 1")
        res = norm.clean_paragraph("La peregrinacién anual")
        self.assertIn("peregrinación", res)

    def test_mixed_case_scoring_penalty(self) -> None:
        norm = SpanishNormalizer()
        clean = "Las peregrinaciones en el desierto mexicano forman redes rituales."
        noisy = "Las pEReGRiNaCiOnES en el dEsIeRtO mExIcAnO forman rEdEs rItUaLeS."
        self.assertGreater(
            score_text_candidate(clean, 90.0, norm),
            score_text_candidate(noisy, 90.0, norm) + 0.15,
        )


class TestBorderedTableDetector(unittest.TestCase):
    def test_detects_synthetic_bordered_grid(self) -> None:
        img = np.full((1200, 900, 3), 255, dtype=np.uint8)
        x0, x1 = 120, 780
        y0, y1 = 300, 720
        for y in (y0, 390, 500, 610, y1):
            img[y - 2 : y + 2, x0:x1] = 20
        for x in (x0, 340, 560, x1):
            img[y0:y1, x - 2 : x + 2] = 20

        boxes = detect_bordered_tables(img)
        self.assertEqual(len(boxes), 1)
        bx0, by0, bx1, by1 = boxes[0]
        self.assertAlmostEqual(bx0, 120.0, delta=25.0)
        self.assertAlmostEqual(bx1, 780.0, delta=25.0)
        self.assertAlmostEqual(by0, 300.0, delta=25.0)
        self.assertAlmostEqual(by1, 720.0, delta=25.0)

    def test_ignores_plain_text_lines_without_grid(self) -> None:
        img = np.full((1200, 900, 3), 255, dtype=np.uint8)
        for y in range(150, 950, 35):
            img[y : y + 6, 120:760] = 30
        boxes = detect_bordered_tables(img)
        self.assertEqual(boxes, [])

    def test_table_outer_border_completeness_fallback(self) -> None:
        # Top border starts far down inside the crop (simulating a missed top header row) -> must fall back to JPEG
        img = np.full((600, 900, 3), 255, dtype=np.uint8)
        for y in (180, 300, 420, 580):
            img[y - 2 : y + 2, 20:880] = 20
        for x in (20, 450, 880):
            img[180:580, x - 2 : x + 2] = 20
        with tempfile.TemporaryDirectory() as td:
            res = extract_scanned_table_item(
                img, [0.0, 0.0, 900.0, 600.0], 900, 600, 450.0, 300.0, Path(td), pno=12, table_idx=1
            )
            self.assertEqual(res["html"], "")
            self.assertTrue(res["img_file"].endswith(".jpg"))
            self.assertTrue((Path(td) / res["img_file"]).exists())

    def test_table_bullet_corruption_fallback(self) -> None:
        img = np.full((400, 900, 3), 255, dtype=np.uint8)
        for y in (10, 120, 250, 390):
            img[y - 2 : y + 2, 10:890] = 20
        for x in (10, 450, 890):
            img[10:390, x - 2 : x + 2] = 20
        fake_tsv = {"text": ['"Secretario', '"Tesorero', ":•Aguador"], "conf": [92.0, 92.0, 92.0]}
        with (
            tempfile.TemporaryDirectory() as td,
            patch("pdf2epub_local.layout_onnx.pytesseract.image_to_data", return_value=fake_tsv),
            patch("pdf2epub_local.layout_onnx.pytesseract.image_to_string", return_value="Secretario"),
        ):
            res = extract_scanned_table_item(
                img, [0.0, 0.0, 900.0, 400.0], 900, 400, 450.0, 200.0, Path(td), pno=52, table_idx=1
            )
            self.assertEqual(res["html"], "")
            self.assertTrue(res["img_file"].endswith(".jpg"))


class TestLeaderlessTocAndHeadings(unittest.TestCase):
    def test_toc_continuation_and_leaderless_parse(self) -> None:
        cont_text = (
            "III. RITUALES DEL DESIERTO 85\n"
            "El camino hacia el santuario 87\n"
            "Música y danza votiva 102\n"
            "IV. CONCLUSIONES 134\n"
            "Bibliografía 148\n"
        )
        self.assertTrue(_is_toc_continuation_text(cont_text))

        lines = [
            LineBox(x0=200, y0=50, x1=280, y1=65, text="ÍNDICE", font_size=12, is_bold=True),
            LineBox(x0=70, y0=110, x1=190, y1=122, text="INTRODUCCIÓN", font_size=10),
            LineBox(x0=360, y0=110, x1=372, y1=122, text="9", font_size=10),
            LineBox(x0=70, y0=140, x1=260, y1=152, text="I. EL ESPACIO RITUAL 1995", font_size=10),
            LineBox(x0=355, y0=140, x1=372, y1=152, text="23", font_size=10),
            LineBox(x0=70, y0=170, x1=270, y1=182, text="I1. CAMINOS Y SANTUARIOS", font_size=10),
            LineBox(x0=355, y0=170, x1=372, y1=182, text="59", font_size=10),
        ]
        entries = parse_printed_toc([(10, lines, 450.0)], SpanishNormalizer(), offset=2)
        self.assertGreaterEqual(len(entries), 3)
        titles = [e.title for e in entries]
        pages = [e.printed_page for e in entries]
        self.assertEqual(pages[:3], [9, 23, 59])
        self.assertTrue(any("II." in t for t in titles))

    def test_toc_row0_uppercase_chapter_and_monotonic_margin_hint_repair(self) -> None:
        lines = [
            LineBox(x0=55, y0=52, x1=278, y1=66, text="III. CONSTRUCCIÓN SOCIAL DE LAS IMÁGENES SANTAS", font_size=10),
            LineBox(x0=80, y0=155, x1=220, y1=166, text="LA HUMANIZACIÓN", font_size=10),
            LineBox(x0=372, y0=156, x1=385, y1=166, text="91", font_size=10),
            LineBox(x0=55, y0=191, x1=202, y1=205, text="IV. PEREGRINAR POR EL DESIERTO", font_size=10),
            LineBox(x0=372, y0=193, x1=385, y1=204, text="86", font_size=10),
            LineBox(x0=80, y0=228, x1=260, y1=240, text="Caminos hacia Real de Catorce", font_size=10),
            LineBox(x0=372, y0=229, x1=385, y1=240, text="94", font_size=10),
        ]
        hints = {10: {"right_digits": [(0.094, "73"), (0.316, "93")]}}
        entries = parse_printed_toc([(10, lines, 450.0)], SpanishNormalizer(), offset=2, margin_hints_by_page=hints, page_heights_by_page={10: 628.0})
        self.assertEqual([(e.printed_page, e.level) for e in entries[:3]], [(73, 1), (91, 2), (93, 1)])
        self.assertIn("III.", entries[0].title)

    def test_header_guard_and_scanned_heading_promotion(self) -> None:
        intro_ln = LineBox(x0=150, y0=45, x1=300, y1=60, text="INTRODUCCIÓN", font_size=0.0)
        is_hdr, _folio = _is_header_or_folio_line(intro_ln, pw=450.0, ph=600.0)
        self.assertFalse(is_hdr)
        # Running header at yc=0.030 IS stripped; CUADRO 1 & unique section heading at yc=0.085-0.092 are NOT
        rh_ln = LineBox(x0=60, y0=12, x1=360, y1=24, text="LA ORGANIZACIÓN RELIGIOSA", font_size=6.2)
        self.assertTrue(_is_header_or_folio_line(rh_ln, pw=450.0, ph=626.0)[0])
        c1_ln = LineBox(x0=180, y0=49, x1=260, y1=58, text="CUADRO 1", font_size=7.6)
        self.assertFalse(_is_header_or_folio_line(c1_ln, pw=450.0, ph=626.0)[0])
        sec_ln = LineBox(x0=60, y0=52, x1=320, y1=63, text="INTEGRACIÓN DE NUEVOS PEREGRINOS", font_size=10.3)
        self.assertFalse(_is_header_or_folio_line(sec_ln, pw=450.0, ph=634.0)[0])

        ocr_pages: dict[int, PageTextResult] = {}
        for pno in range(11, 16):
            lines = [
                LineBox(x0=380, y0=30, x1=395, y1=40, text=str(pno - 2), font_size=0.0),
                LineBox(
                    x0=70,
                    y0=100,
                    x1=350,
                    y1=114,
                    text="I. EL DESIERTO Y SUS CAMINOS"
                    if pno == 11
                    else "Texto normal del párrafo que continúa con más palabras para establecer el cuerpo.",
                    font_size=10.0,
                    par_id=1,
                ),
                LineBox(
                    x0=70,
                    y0=145,
                    x1=380,
                    y1=159,
                    par_id=2,
                    text="En el norte de México las rutas rituales articulan comunidades rurales.",
                    font_size=10.0,
                ),
            ]
            ocr_pages[pno] = PageTextResult(
                pdf_page=pno,
                width=450.0,
                height=600.0,
                source="ocr",
                score_selected=0.9,
                score_embedded=0.0,
                score_tesseract=0.9,
                deskew_angle=0.0,
                rotated_cw=0,
                lines=lines,
            )
        cleaned, _offset = clean_pages_and_infer_offset(ocr_pages, SpanishNormalizer())
        h_paras = [p for p in cleaned[0].body_paragraphs if p.kind in ("h1", "h2", "h3")]
        self.assertTrue(any("DESIERTO" in p.text for p in h_paras))


class TestMetadataColophonAndBoilerplate(unittest.TestCase):
    def test_colophon_year_and_publisher_override_scan_year(self) -> None:
        for scan_yr in ("2021", "2024"):
            meta = BookMetadata(title="Obra de prueba", authors=["Autora"], year=scan_yr, publisher="")
            colophon = (
                "Primera edición, 2008\n"
                "D.R. © El Colegio de San Luis, A.C.\n"
                "ISBN 978-607-7601-00-5\n"
                f"Digitized by Internet Archive in {scan_yr}\n"
            )
            _enrich_metadata_from_title_and_colophon(
                meta,
                title_text="",
                colophon_text=colophon,
                forensics=SimpleNamespace(metadata_raw={}, source_archive_url=""),
            )
            self.assertEqual(meta.year, "2008")
            self.assertIn("Colegio de San Luis", meta.publisher)


if __name__ == "__main__":
    unittest.main()
