"""Comprehensive stdlib unit tests for pdf2epub-local v0.2.0."""

from __future__ import annotations

import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

from pdf2epub_local.epub_builder import EpubAsset, EpubChapter, _safe_oebps_href, write_epub3
from pdf2epub_local.forensics import (
    PageProfile,
    _classify_page_role,
    audit_metadata_value,
    compute_image_metrics_from_rgb,
    estimate_column_layout_from_words,
)
from pdf2epub_local.layout import (
    CleanParagraph,
    CleanedPage,
    _stitch_two_paragraphs,
    clean_pages_and_infer_offset,
    merge_cross_page_paragraphs,
    roman_to_int,
)
from pdf2epub_local.normalize import (
    SpanishNormalizer,
    clean_catalog_title,
    is_plausible_caption,
    resolve_accented_name,
    strip_leader_noise,
)
from pdf2epub_local.ocr import LineBox, PageTextResult
from pdf2epub_local.pdf_backend import RawWordBox, group_words_into_lines
from pdf2epub_local.pipeline import _enrich_metadata_from_title_and_colophon, _redact_report_paths
from pdf2epub_local.structure import (
    BookMetadata,
    extract_back_cover_blurb,
    extract_isbns_from_text,
    is_alphabetical_name_index_page,
    isbn10_valid,
    isbn13_valid,
    normalize_author_name,
    parse_printed_toc,
    textrank_summary,
)
from pdf2epub_local.validator import discover_epubcheck
from pdf2epub_local.vision import (
    auto_trim_scanner_borders,
    dewarp_polynomial_baselines,
    normalize_background_gray,
)


class TestNormalizationAndOCRFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.norm = SpanishNormalizer(enable_symspell=True)

    def test_de_bang_and_punct_lookahead(self) -> None:
        self.assertEqual(self.norm.normalize_line("a la luz de! propio curso"), "a la luz del propio curso")
        self.assertEqual(self.norm.normalize_line("fue a! norte y e! sur"), "fue al norte y el sur")

    def test_missing_space_after_period_not_abbrev(self) -> None:
        self.assertEqual(
            self.norm.normalize_line("Luis N. Morones.Político característico"),
            "Luis N. Morones. Político característico",
        )
        self.assertEqual(self.norm.normalize_line("Editorial Porrúa, S.A. de C.V."), "Editorial Porrúa, S.A. de C.V.")
        self.assertEqual(self.norm.normalize_line("https://archive.org/details/example"), "https://archive.org/details/example")

    def test_capitulo_no_double_counting_pingpong(self) -> None:
        self.norm.stats.clear()
        self.assertEqual(self.norm.normalize_line("CAPÍTULO III"), "CAPÍTULO III")
        self.assertEqual(self.norm.normalize_line("Capítulo IV"), "Capítulo IV")
        self.assertEqual(self.norm.stats.get("rule:cap_smallcaps_fix", 0), 0)
        # Malformed variants DO get fixed once
        self.assertEqual(self.norm.normalize_line("CAP{TUL0 IM"), "CAPÍTULO III")
        self.assertEqual(self.norm.normalize_line("CAPÍTULO Il"), "CAPÍTULO II")
        self.assertEqual(self.norm.stats.get("rule:cap_smallcaps_fix", 0), 1)
        self.assertEqual(self.norm.stats.get("rule:roman_im_to_iii", 0), 1)

    def test_leading_digit_repair_dict_verified(self) -> None:
        self.assertEqual(self.norm.repair_leading_digit_tokens("los 0idores y el 1estigo dijeron 1an pronto"), "los oidores y el testigo dijeron tan pronto")
        # Keep genuine codes/unknown alphanumeric strings intact
        self.assertEqual(self.norm.repair_leading_digit_tokens("1abcxyz 0zxy"), "1abcxyz 0zxy")

    def test_leader_noise_and_catalog_title(self) -> None:
        self.assertEqual(strip_leader_noise("Índice 0oococccoocoooooooa 12"), "Índice 12")
        self.assertEqual(strip_leader_noise("arrecifes oooooconoonnncoco 5"), "arrecifes 5")
        self.assertEqual(clean_catalog_title("México : fotografía y revolución"), "México: fotografía y revolución")

    def test_colonial_whitelist_preserved(self) -> None:
        out = self.norm.clean_paragraph("desta mesma manera hizimos en Tenochtitlan con los teules")
        self.assertIn("desta", out)
        self.assertIn("mesma", out)
        self.assertIn("hizimos", out)
        self.assertIn("teules", out)

    def test_plate_caption_gating(self) -> None:
        self.assertFalse(is_plausible_caption("he S Lo MÉXICO E A e 1] > . e : IÑ L A lr 2 parlar = ¡ao E y E y 5", self.norm))
        self.assertFalse(is_plausible_caption("$ .. a E [Or mr popa Lo 8 ye EA A A e e A AA A eS Mz 07 757 gl y 0 7 Tór a LR O TA", self.norm))
        self.assertTrue(
            is_plausible_caption(
                "Mapa de Orozco y Berra, que marca el movimiento militar de Cortés en torno a Tenochtitlan",
                self.norm,
            )
        )

    def test_resolve_accented_name(self) -> None:
        self.assertEqual(
            resolve_accented_name("Miguel Angel Berumen", ["Texto: Miguel Ángel Berumen", "Texto: Laura González"]),
            "Miguel Ángel Berumen",
        )


class TestForensicsAndVision(unittest.TestCase):
    def test_metadata_mojibake_and_nfd(self) -> None:
        clean, issues = audit_metadata_value("subject", "bad\x00\x01ƒ†‡ˆ‰Š‹ŒŽ")
        self.assertEqual(clean, "")
        self.assertTrue(issues)

        nfc, issues2 = audit_metadata_value("title", "Me\u0301xico : fotografi\u0301a")
        self.assertEqual(nfc, "México : fotografía")
        self.assertTrue(any("NFD" in i for i in issues2))

    def test_cream_paper_not_photo(self) -> None:
        # Cream paper ~205 with crisp dark ink strokes every 16 px
        img = np.full((300, 220, 3), (208, 200, 185), dtype=np.uint8)
        for y in range(25, 275, 14):
            img[y : y + 3, 25:195] = (30, 28, 25)
        metrics = compute_image_metrics_from_rgb(img)
        self.assertLess(metrics["photo_score"], 0.15)

    def test_bleed_suppression_modes(self) -> None:
        gray = np.full((240, 200), 215, dtype=np.uint8)
        gray[60:80, 30:170] = 190  # faint verso bleed
        gray[100:115, 30:170] = 45  # real ink
        soft = normalize_background_gray(gray, bleed_strength="soft")
        strong = normalize_background_gray(gray, bleed_strength="strong")
        # Strong bleed suppression pushes faint bleed closer to white than soft mode
        self.assertGreaterEqual(float(strong[65:75, 50:150].mean()), float(soft[65:75, 50:150].mean()))
        self.assertLess(float(strong[105:110, 50:150].mean()), 60.0)

    def test_dewarp_and_border_trim_shapes(self) -> None:
        canvas = np.full((300, 260, 3), 240, dtype=np.uint8)
        canvas[:, :6] = 10
        canvas[:, -6:] = 10
        trimmed, px = auto_trim_scanner_borders(canvas, max_trim_frac=0.05)
        self.assertEqual(px["left"], 6)
        self.assertEqual(px["right"], 6)
        gray = np.full((300, 300), 255, dtype=np.uint8)
        out, amp = dewarp_polynomial_baselines(gray)
        self.assertEqual(out.shape, gray.shape)
        self.assertEqual(amp, 0.0)

    def test_column_detection_and_line_grouping(self) -> None:
        words = []
        for row in range(20):
            y0 = 80 + row * 18
            words.append(RawWordBox(30, y0, 140, y0 + 10, "izquierda"))
            words.append(RawWordBox(220, y0, 340, y0 + 10, "derecha"))
        cols, gutter = estimate_column_layout_from_words(words, 370, 580)
        self.assertEqual(cols, 2)
        self.assertIsNotNone(gutter)
        lines = group_words_into_lines(words[:4])
        self.assertEqual(len(lines), 4)

    def test_name_index_role_detection(self) -> None:
        pp = PageProfile(
            pdf_page=700, width=360, height=590, rotation=0, chars=1200, words=200,
            images=3, has_smask=True, born_digital_text=False, mean_gray=225, std_gray=40,
            mean_sat=4, midtone_ratio=0.04, photo_score=0.01, blur_laplacian=300, cols_est=2, gutter_x_frac=0.5,
        )
        self.assertEqual(
            _classify_page_role(pp, 699, 748, "ÍNDICE DE NOMBRES PROPIOS\nCortés, Hernán, 12, 45"),
            "name_index",
        )


class TestStructureAndLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.norm = SpanishNormalizer(enable_symspell=True)

    def test_isbn_checksums(self) -> None:
        self.assertTrue(isbn13_valid("9789700774763"))
        self.assertTrue(isbn13_valid("9786074552935"))
        self.assertFalse(isbn13_valid("9789700773310"))  # publisher typo example
        self.assertTrue(isbn10_valid("0-306-40615-2"))
        found = extract_isbns_from_text("ISBN 978-970-07-7331-0 / ISBN 978-970-07-7476-3", "colophon")
        self.assertEqual([r["isbn"] for r in found], ["9789700774763"])

    def test_author_normalization_and_title_typo(self) -> None:
        self.assertEqual(normalize_author_name("León, Luis L., 1890-1981"), "Luis L. León")
        from pdf2epub_local.forensics import BookForensics
        bf = BookForensics(
            path="book.pdf", filename="book.pdf", size_mb=1.0, n_pages=10, is_mrc_pdf=True,
            source_creator="", source_archive_url=None, metadata_raw={}, metadata_clean={},
            metadata_issues=[], embedded_toc=[], median_width=360, median_height=590,
            archetype="text_reflowable_2col",
        )
        meta = BookMetadata(title="historia verdadera de la conquista de la neuva espana")
        _enrich_metadata_from_title_and_colophon(meta, "CONQUISTA DE LA NUEVA\nESPAÑA", "2007", bf)
        self.assertEqual(meta.title, "Historia verdadera de la conquista de la Nueva España")

    def test_alphabetical_index_filter_and_toc_margin_hints(self) -> None:
        self.assertTrue(is_alphabetical_name_index_page("ÍNDICE DE NOMBRES PROPIOS\nAguilar, Jerónimo de, 12, 34"))
        self.assertFalse(is_alphabetical_name_index_page("ÍNDICE\nPrólogo .... 7\nCapítulo I .... 15"))

        lines = [
            LineBox(30, 120, 260, 132, "Prólogo", conf=90),
            LineBox(30, 160, 320, 172, "Las maniobras y los actos", conf=90),
            LineBox(30, 200, 320, 212, '"...el bloque incondicional..." 13', conf=90),
            LineBox(30, 240, 320, 252, '"...el lodo de la calumnia..." 377', conf=90),
        ]
        hints = {
            479: {
                "right_digits": [(126 / 600.0, "7"), (166 / 600.0, "7")],
                "left_roman": [(206 / 600.0, "I."), (246 / 600.0, "IV.")],
            }
        }
        entries = parse_printed_toc([(479, lines, 400.0)], self.norm, offset=0, margin_hints_by_page=hints, page_heights_by_page={479: 600.0})
        self.assertEqual(len(entries), 4)
        self.assertEqual(entries[0].printed_page, 7)
        self.assertTrue(entries[2].title.startswith("I. "))
        self.assertTrue(entries[3].title.startswith("IV. "))

    def test_sumario_top_numbered_toc(self) -> None:
        lines = [
            LineBox(30, 100, 300, 112, "Presentación", conf=95),
            LineBox(360, 100, 390, 112, "15", conf=95),
            LineBox(55, 118, 250, 128, "Claudio X. González", conf=95),
            LineBox(30, 145, 300, 157, "Introducción", conf=95),
            LineBox(360, 145, 390, 157, "19", conf=95),
            LineBox(55, 163, 250, 173, "Miguel Ángel Berumen", conf=95),
        ]
        entries = parse_printed_toc([(13, lines, 420.0)], self.norm, offset=2)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].printed_page, 15)
        self.assertEqual(entries[0].pdf_page, 17)
        self.assertIn("Claudio X. González", entries[0].title)

    def test_blurb_extraction_and_textrank(self) -> None:
        lines = [
            LineBox(60, 180, 340, 192, "Esta crónica histórica reúne testimonios fundamentales del siglo pasado.", conf=95),
            LineBox(60, 196, 340, 208, "A lo largo de sus páginas el autor analiza las reformas agrarias y los", conf=95),
            LineBox(60, 212, 340, 224, "debates políticos que moldearon a las instituciones modernas de México.", conf=95),
            LineBox(60, 228, 340, 240, "Esta edición incluye el prólogo original y el aparato crítico completo.", conf=95),
            LineBox(365, 180, 370, 360, "Diseño: Vertical Credit", conf=90),
        ]
        blurb = extract_back_cover_blurb(lines, 400, 600, self.norm)
        self.assertIn("reformas agrarias", blurb)
        self.assertNotIn("Vertical Credit", blurb)
        tr = textrank_summary(blurb + " " + blurb, max_sentences=2)
        self.assertTrue(len(tr) >= 50)

    def test_cross_column_and_page_stitch(self) -> None:
        p1 = CleanParagraph(text="entonces comen-", pdf_page=1, printed_page=1)
        p2 = CleanParagraph(text="zamos a caminar.", pdf_page=1, printed_page=1)
        self.assertTrue(_stitch_two_paragraphs(p1, p2, self.norm))
        self.assertEqual(p1.text, "entonces comenzamos a caminar.")

        cp1 = CleanedPage(pdf_page=1, printed_page=1, running_header="", cols=1, body_paragraphs=[CleanParagraph(text="una frase incompleta", pdf_page=1, printed_page=1)])
        cp2 = CleanedPage(pdf_page=2, printed_page=2, running_header="", cols=1, body_paragraphs=[CleanParagraph(text="que termina aquí.", pdf_page=2, printed_page=2)])
        merged = merge_cross_page_paragraphs([cp1, cp2], self.norm)
        self.assertEqual(merged[0].body_paragraphs[0].text, "una frase incompleta que termina aquí.")
        self.assertEqual(len(merged[1].body_paragraphs), 0)

    def test_roman_and_header_offset(self) -> None:
        self.assertEqual(roman_to_int("CLXXXIV"), 184)
        pages = {}
        for pno in range(10, 18):
            pages[pno] = PageTextResult(
                pdf_page=pno, width=400, height=600, source="tesseract_bgnorm",
                score_selected=0.95, score_embedded=0.9, score_tesseract=0.95,
                deskew_angle=0.0, rotated_cw=0,
                lines=[
                    LineBox(180, 20, 220, 32, str(pno - 5), conf=95),
                    LineBox(40, 100, 360, 114, "Texto de ejemplo en español moderno.", conf=95),
                ],
            )
        _cleaned, offset = clean_pages_and_infer_offset(pages, self.norm)
        self.assertEqual(offset, 5)


class TestEpubBuilderAndSecurity(unittest.TestCase):
    def test_safe_oebps_href_rejects_traversal(self) -> None:
        self.assertEqual(_safe_oebps_href("images/cover.jpg"), "images/cover.jpg")
        with self.assertRaises(ValueError):
            _safe_oebps_href("../../etc/passwd")
        with self.assertRaises(ValueError):
            _safe_oebps_href("../META-INF/evil.xml")

    def test_write_epub3_structure_and_xml(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "sample.epub"
            meta = BookMetadata(title="Libro de prueba", authors=["Autor Ejemplo"], isbn_primary="9786074552935", description="Resumen de prueba.")
            chapters = [EpubChapter(id="ch1", filename="ch_001.xhtml", title="Capítulo I", body_html='    <p id="pg_1">Hola mundo.</p>')]
            assets = [EpubAsset(id="cover-img", href="images/cover.jpg", media_type="image/jpeg", data=b"\xff\xd8\xff\xd9", properties="cover-image")]
            info = write_epub3(
                out, meta=meta, chapters=chapters, assets=assets,
                nav_entries=[("Capítulo I", "ch_001.xhtml", 1)],
                landmarks=[("bodymatter", "Texto", "ch_001.xhtml")],
                page_list=[("1", "ch_001.xhtml#pg_1")],
            )
            self.assertEqual(info["uid"], "urn:isbn:9786074552935")
            with zipfile.ZipFile(out, "r") as zf:
                infos = zf.infolist()
                self.assertEqual(infos[0].filename, "mimetype")
                self.assertEqual(infos[0].compress_type, zipfile.ZIP_STORED)
                self.assertEqual(zf.read("mimetype"), b"application/epub+zip")
                for nm in ("META-INF/container.xml", "OEBPS/content.opf", "OEBPS/nav.xhtml", "OEBPS/toc.ncx", "OEBPS/ch_001.xhtml"):
                    ET.fromstring(zf.read(nm))

    def test_redact_report_paths(self) -> None:
        raw = {"cover": {"path": r"C:\secret\folder\cover.jpg"}, "epubcheck": {"json_report": "/home/user/out.epubcheck.json"}}
        red = _redact_report_paths(raw)
        self.assertEqual(red["cover"]["path"], "cover.jpg")
        self.assertEqual(red["epubcheck"]["json_report"], "out.epubcheck.json")

    def test_discover_epubcheck_missing(self) -> None:
        res = discover_epubcheck(Path("/nonexistent/epubcheck.jar"))
        # Either None or found via env/PATH — never raises
        self.assertTrue(res is None or isinstance(res, tuple))


class TestLayerCheckAndHybridLayout(unittest.TestCase):
    def test_classify_page_layer_mode(self) -> None:
        from pdf2epub_local.layer_check import classify_page_layer_mode

        self.assertEqual(
            classify_page_layer_mode(has_smask=False, is_ocr_overlay=False, n_images=0, has_full_page_image=False, visible_chars=5),
            "blank",
        )
        self.assertEqual(
            classify_page_layer_mode(has_smask=False, is_ocr_overlay=False, n_images=0, has_full_page_image=False, visible_chars=400),
            "native_text_only",
        )
        self.assertEqual(
            classify_page_layer_mode(has_smask=False, is_ocr_overlay=False, n_images=2, has_full_page_image=False, visible_chars=300),
            "native_separated",
        )
        self.assertEqual(
            classify_page_layer_mode(has_smask=True, is_ocr_overlay=True, n_images=2, has_full_page_image=True, visible_chars=0),
            "flattened_raster",
        )

    def test_expand_to_enclosing_frame(self) -> None:
        import cv2
        from pdf2epub_local.layout_onnx import expand_to_enclosing_frame

        canvas = np.full((600, 500, 3), 255, dtype=np.uint8)
        # Draw a solid dark printed frame enclosing photo + ad copy below it
        cv2.rectangle(canvas, (100, 60), (400, 500), (20, 20, 20), thickness=3)
        cv2.rectangle(canvas, (130, 90), (370, 340), (120, 110, 100), thickness=-1)
        expanded = expand_to_enclosing_frame(canvas, [130, 90, 370, 340])
        # Should expand close to (100, 60, 400, 500)
        self.assertLessEqual(expanded[0], 110)
        self.assertLessEqual(expanded[1], 70)
        self.assertGreaterEqual(expanded[2], 390)
        self.assertGreaterEqual(expanded[3], 485)

    def test_merge_nested_photo_plate_keeps_outside_column(self) -> None:
        from pdf2epub_local.layout_onnx import merge_nested_photo_plate

        canvas = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        boxes = [
            [80, 150, 350, 350],    # sub-photo 1
            [370, 150, 650, 350],   # sub-photo 2
            [80, 380, 650, 620],    # sub-photo 3
            [80, 650, 350, 880],    # sub-photo 4
            [120, 90, 610, 140],    # interior newspaper headline
            [720, 500, 950, 900],   # outside Spanish commentary column
        ]
        classes = ["image", "image", "image", "image", "doc_title", "text"]
        scores = [0.9, 0.9, 0.9, 0.9, 0.9, 0.95]
        merged = merge_nested_photo_plate(canvas, boxes, classes, scores)
        self.assertEqual(len(merged), 1)
        self.assertLessEqual(merged[0][2], 715)  # Must NEVER swallow outside commentary column
        self.assertLessEqual(merged[0][1], 95)   # Includes interior headline

    def test_panoramic_pair_detection(self) -> None:
        from pdf2epub_local.layout_onnx import ExtractedFigure, HybridPageResult, can_stitch_panoramic_pair

        ev = HybridPageResult(
            pdf_page=6, width_pt=600, height_pt=700, img_w=1280, img_h=1500, is_two_col=False,
            figures=[ExtractedFigure("f1", "a.jpg", [630, 10, 1278, 1450], 648, 1440, is_full_bleed=False, pdf_pages=[6])],
        )
        od = HybridPageResult(
            pdf_page=7, width_pt=600, height_pt=700, img_w=1280, img_h=1500, is_two_col=False,
            figures=[ExtractedFigure("f2", "b.jpg", [0, 10, 1250, 1470], 1250, 1460, is_full_bleed=True, pdf_pages=[7])],
        )
        self.assertTrue(can_stitch_panoramic_pair(ev, od))
        od_bad = HybridPageResult(
            pdf_page=7, width_pt=600, height_pt=700, img_w=1280, img_h=1500, is_two_col=False,
            figures=[ExtractedFigure("f2", "b.jpg", [200, 10, 1200, 1470], 1000, 1460, is_full_bleed=True, pdf_pages=[7])],
        )
        self.assertFalse(can_stitch_panoramic_pair(ev, od_bad))

    def test_enhance_faint_gray_text(self) -> None:
        from pdf2epub_local.layout_onnx import _enhance_faint_gray_text

        gray = np.full((200, 200), 245, dtype=np.uint8)
        gray[50:58, 20:180] = 175  # faint gray caption ink
        out = _enhance_faint_gray_text(gray)
        self.assertLess(float(out[52:56, 40:160].mean()), float(gray[52:56, 40:160].mean()))

    def test_remove_dotted_leaders_and_roman_monotonicity(self) -> None:
        from pdf2epub_local.recovery import enforce_roman_monotonicity, remove_dotted_leaders
        from pdf2epub_local.structure import TocEntry

        gray = np.full((120, 400), 255, dtype=np.uint8)
        # Draw a horizontal dotted leader of 12 tiny dots
        for x in range(60, 320, 20):
            gray[60:64, x : x + 4] = 20
        cleaned = remove_dotted_leaders(gray)
        self.assertGreater(float(cleaned[59:65, 60:320].mean()), 250.0)

        entries = [
            TocEntry('I. "...bloque..."', 13, 13, 1),
            TocEntry('II. "...Huerta..."', 137, 137, 1),
            TocEntry('III. "...verdades..."', 237, 237, 1),
            TocEntry('IV. "...calumnia..."', 377, 377, 1),
            TocEntry('"...agricultura..."', 425, 425, 2),
        ]
        fixed = enforce_roman_monotonicity(entries)
        self.assertEqual(fixed, 1)
        self.assertTrue(entries[4].title.startswith("V. "))

    def test_running_footer_stripped(self) -> None:
        from pdf2epub_local.layout import _is_header_or_folio_line

        is_hf1, f1 = _is_header_or_folio_line(LineBox(20, 710, 220, 720, "26 México: fotografía y revolución"), 600, 750)
        is_hf2, f2 = _is_header_or_folio_line(LineBox(450, 710, 580, 720, "Introducción 25"), 600, 750)
        # Leading-digit non-repeating footer is handled by Pass-0 repeated_footers (protects footnotes!)
        is_fn, _ffn = _is_header_or_folio_line(LineBox(30, 700, 350, 712, "1 D. Cecilio A. Robelo, en su diccionario, p. 376."), 600, 750)
        self.assertEqual((is_hf1, f1), (False, None))
        self.assertEqual((is_hf2, f2), (True, 25))
        self.assertFalse(is_fn)

    def test_panorama_seam_equalization(self) -> None:
        from pdf2epub_local.layout_onnx import equalize_panorama_seam

        left = np.full((200, 300, 3), 180, dtype=np.uint8)
        right = np.full((200, 300, 3), 210, dtype=np.uint8)
        l_out, r_out = equalize_panorama_seam(left, right, blend_px=48)
        diff_before = abs(float(left[:, -1, :].mean()) - float(right[:, 0, :].mean()))
        diff_after = abs(float(l_out[:, -1, :].mean()) - float(r_out[:, 0, :].mean()))
        self.assertLess(diff_after, diff_before * 0.5)

    def test_inline_footnote_linking(self) -> None:
        from pdf2epub_local.pipeline import _render_paragraphs_html

        paras = [CleanParagraph(text="Llegamos a la ciudad,1 donde descansamos.", pdf_page=10, printed_page=1)]
        fns = [CleanParagraph(text="Nota aclaratoria.", kind="footnote", pdf_page=10, printed_page=1, footnote_num="1")]
        html_out, n_links = _render_paragraphs_html(paras, fns)
        self.assertEqual(n_links, 1)
        self.assertIn('href="#fn-10-1"', html_out)
        self.assertIn('href="#fnref-10-1"', html_out)

    def test_native_separated_xobject_extraction(self) -> None:
        """Build a minimal born-digital PDF containing text + an embedded RGB image and extract it losslessly."""
        from pdf2epub_local.pdf_backend import extract_native_page_images

        w, h = 100, 100
        img_bytes = bytes([180, 90, 60] * (w * h))
        objects = [
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] /Resources << /XObject << /Im1 4 0 R >> /Font << /F1 5 0 R >> >> /Contents 6 0 R >>\nendobj\n",
            f"4 0 obj\n<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length {len(img_bytes)} >>\nstream\n".encode("ascii")
            + img_bytes
            + b"\nendstream\nendobj\n",
            b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        ]
        stream = b"BT /F1 12 Tf 40 360 Td (Hello native PDF) Tj ET\nq 120 0 0 120 40 200 cm /Im1 Do Q\n"
        objects.append(f"6 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream\nendobj\n")
        pdf = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for o in objects:
            offsets.append(len(pdf))
            pdf.extend(o)
        xref_pos = len(pdf)
        pdf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
        for off in offsets[1:]:
            pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        pdf.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "native.pdf"
            p.write_bytes(bytes(pdf))
            extracted = extract_native_page_images(p, 0, Path(td) / "imgs", min_px=80)
            self.assertEqual(len(extracted), 1)
            self.assertEqual((extracted[0]["width"], extracted[0]["height"]), (100, 100))

    def test_rapidocr_mixed_case_capitulo_repair(self) -> None:
        norm = SpanishNormalizer(enable_symspell=False)
        self.assertEqual(norm.normalize_line("CAPíruLo I"), "CAPÍTULO I")
        self.assertEqual(norm.normalize_line("CaPftuLo IV"), "Capítulo IV")




class TestV05KnownIssuesFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.norm = SpanishNormalizer(enable_symspell=True)

    def test_cross_engine_token_consensus_p6_and_p9(self) -> None:
        """Breaks both Tesseract faint-gray errors (p.6) and RapidOCR stray-letter artifacts (p.9)."""
        from pdf2epub_local.recovery import fuse_cross_engine_lines

        tess_lines = [
            LineBox(40, 100, 360, 114, "Francisco |. Madero en la retónca política", conf=95.0),
            LineBox(40, 120, 360, 134, "México: fotografía y revolución", conf=94.0),
        ]
        # Detector-ordered RapidOCR lines with uncalibrated 99.5% confidence and stray `r`
        ro_lines = [
            LineBox(40, 120, 360, 134, "México: fotografía y r revolución", conf=99.5),
            LineBox(40, 100, 360, 114, "Francisco I. Madero en la retórica política", conf=99.2),
        ]
        fused, stats = fuse_cross_engine_lines(tess_lines, ro_lines, self.norm)
        self.assertEqual(len(fused), 2)
        self.assertEqual(fused[0].text, "Francisco I. Madero en la retórica política")
        self.assertEqual(fused[1].text, "México: fotografía y revolución")
        self.assertGreaterEqual(stats["tokens_repaired"], 2)

    def test_toc_printed_page_proximity_and_interpolation(self) -> None:
        """Fixes ch_003 (mis-OCR'd CAPÍTULO XXXIV on p.5) linking to CAPÍTULO II instead of misfiring to ch_005."""
        from pdf2epub_local.pipeline import resolve_toc_chapter_links
        from pdf2epub_local.structure import TocEntry

        toc_entries = [
            TocEntry("CAPÍTULO I. De cómo salimos de Cuba", printed_page=1, pdf_page=15, level=1),
            TocEntry("CAPÍTULO II. De lo que nos aconteció en Yucatán", printed_page=5, pdf_page=19, level=1),
            TocEntry("CAPÍTULO III. Cómo llegamos a Campeche", printed_page=9, pdf_page=23, level=1),
            TocEntry("CAPÍTULO IV. De la batalla en Potonchán", printed_page=13, pdf_page=27, level=1),
        ]
        emitted = [
            ("ch_001.xhtml", "Prólogo / Introducción", []),
            ("ch_002.xhtml", "CAPÍTULO I. De cómo salimos de Cuba", [1, 2, 3, 4]),
            ("ch_003.xhtml", "CAPÍTULO XXXIV. De lo que nos aconteció", [5, 6, 7, 8]),  # OCR typo on heading!
            ("ch_004.xhtml", "CAPÍTULO III. Cómo llegamos a Campeche", [9, 10, 11, 12]),
            ("ch_005.xhtml", "CAPÍTULO IV. De la batalla en Potonchán", [13, 14, 15]),
        ]
        hrefs = resolve_toc_chapter_links(toc_entries, emitted)
        self.assertEqual(hrefs, ["ch_002.xhtml", "ch_003.xhtml", "ch_004.xhtml", "ch_005.xhtml"])

        # Also test monotonic chapter-number interpolation when printed_page is None
        toc_no_pg = [
            TocEntry("CAPÍTULO I", printed_page=None, pdf_page=None, level=1),
            TocEntry("CAPÍTULO II", printed_page=None, pdf_page=None, level=1),
            TocEntry("CAPÍTULO III", printed_page=None, pdf_page=None, level=1),
        ]
        emitted_no_pg = [
            ("ch_001.xhtml", "CAPÍTULO I", []),
            ("ch_002.xhtml", "CAPÍTULO XXXIV", []),
            ("ch_003.xhtml", "CAPÍTULO III", []),
        ]
        self.assertEqual(resolve_toc_chapter_links(toc_no_pg, emitted_no_pg), ["ch_001.xhtml", "ch_002.xhtml", "ch_003.xhtml"])

    def test_superscript_callout_detection_and_unicode_linking(self) -> None:
        """Detects upper-45% superscript CCs after words (ignoring accents above vowels) and links Unicode superscripts."""
        from pdf2epub_local.pipeline import _render_paragraphs_html
        from pdf2epub_local.recovery import detect_superscript_callouts_in_page

        # Synthesize a 200x600 grayscale page with one body line at y=80..120 (lh=40)
        gray = np.full((200, 600), 250, dtype=np.uint8)
        # Main word body ink in lower 55% (x=40..180, y=98..118)
        gray[98:118, 40:180] = 25
        # Spanish acute accent directly above a vowel (x=95..103, y=86..92) -> should be ignored!
        gray[86:92, 95:103] = 25
        # Tiny superscript digit strictly in upper 45% to the right of the word (x=192..204, y=82..96)
        gray[82:96, 192:204] = 25
        # Second word after superscript (x=220..360, y=98..118)
        gray[98:118, 220:360] = 25

        lines = [LineBox(40.0, 80.0, 360.0, 120.0, "Tenochtitlán donde descansamos", conf=90.0)]
        # Mock digit recognizer so test is deterministic without requiring Tesseract binary
        new_lines, n_inj = detect_superscript_callouts_in_page(
            gray, lines, pw_pt=600.0, ph_pt=200.0, missing_fn_nums={"1"}, digit_recognizer=lambda _crop: "1"
        )
        self.assertEqual(n_inj, 1)
        self.assertIn("¹", new_lines[0].text)

        paras = [CleanParagraph(text=new_lines[0].text, pdf_page=10, printed_page=1)]
        fns = [CleanParagraph(text="Nota del cronista.", kind="footnote", pdf_page=10, printed_page=1, footnote_num="1")]
        html_out, n_links = _render_paragraphs_html(paras, fns)
        self.assertEqual(n_links, 1)
        self.assertIn('href="#fn-10-1"', html_out)
        self.assertIn('href="#fnref-10-1"', html_out)

    def test_panorama_curved_gutter_shadow_equalization(self) -> None:
        """Row-wise vertical low-pass equalization softens curved spine shadows + vertical brightness gradients."""
        from pdf2epub_local.layout_onnx import equalize_panorama_seam

        h, w = 240, 320
        # Vertical gradient: bright sky (220) at top -> darker ground (120) at bottom
        vert = np.linspace(220.0, 120.0, h, dtype=np.float32)[:, None, None]
        left = np.repeat(np.repeat(vert, w, axis=1), 3, axis=2)
        right = left * 1.12  # Right page slightly brighter overall

        # Add curved scanner gutter shadow darkening the inner 90 px on both pages
        x_l = np.linspace(0.0, 1.0, 90, dtype=np.float32)[None, :, None]
        left[:, -90:, :] *= (1.0 - 0.25 * (x_l ** 2))
        right[:, :90, :] *= (1.0 - 0.18 * ((1.0 - x_l) ** 2))

        left_u8 = np.clip(left, 0, 255).astype(np.uint8)
        right_u8 = np.clip(right, 0, 255).astype(np.uint8)

        l_out, r_out = equalize_panorama_seam(left_u8, right_u8, blend_px=120)
        seam_diff_before = float(np.abs(left_u8[:, -1, :].astype(np.float32) - right_u8[:, 0, :].astype(np.float32)).mean())
        seam_diff_after = float(np.abs(l_out[:, -1, :].astype(np.float32) - r_out[:, 0, :].astype(np.float32)).mean())
        self.assertLess(seam_diff_after, seam_diff_before * 0.45)
        # Inner fold darkening on left page should be noticeably lifted toward outer reference
        self.assertGreater(float(l_out[:, -5:, :].mean()), float(left_u8[:, -5:, :].mean()) + 8.0)

    def test_exact_y_coordinate_inset_anchoring(self) -> None:
        """Anchors inset figures at exact vertical y-boundary instead of naive len(paras) // 2."""
        from pdf2epub_local.layout_onnx import ExtractedFigure
        from pdf2epub_local.pipeline import compute_inset_anchor_index

        paras = [
            CleanParagraph(text="Párrafo uno.", x0=40, y0=80, x1=360, y1=160),
            CleanParagraph(text="Párrafo dos.", x0=40, y0=175, x1=360, y1=260),
            CleanParagraph(text="Párrafo tres.", x0=40, y0=275, x1=360, y1=360),
            CleanParagraph(text="Párrafo cuatro.", x0=40, y0=480, x1=360, y1=560),
        ]
        # Inset figure sitting vertically at y=370..470 (between para 3 and para 4)
        fig_low = ExtractedFigure("f1", "a.jpg", [180, 740, 420, 940], 240, 200, pdf_pages=[47])
        idx_low = compute_inset_anchor_index(fig_low, paras, img_w=800, img_h=1200, width_pt=400.0, height_pt=600.0)
        self.assertEqual(idx_low, 3)

        # Inset figure sitting vertically at y=10..70 (strictly above para 1)
        fig_top = ExtractedFigure("f2", "b.jpg", [180, 20, 420, 140], 240, 120, pdf_pages=[47])
        idx_top = compute_inset_anchor_index(fig_top, paras, img_w=800, img_h=1200, width_pt=400.0, height_pt=600.0)
        self.assertEqual(idx_top, 0)

    def test_onnx_execution_provider_detection(self) -> None:
        import os
        from pdf2epub_local.ocr import detect_onnx_execution_providers

        old = os.environ.get("PDF2EPUB_ONNX_DEVICE")
        try:
            os.environ["PDF2EPUB_ONNX_DEVICE"] = "cpu"
            self.assertEqual(detect_onnx_execution_providers(), ["CPUExecutionProvider"])
            os.environ["PDF2EPUB_ONNX_DEVICE"] = "auto"
            provs = detect_onnx_execution_providers()
            self.assertIn("CPUExecutionProvider", provs)
        finally:
            if old is None:
                os.environ.pop("PDF2EPUB_ONNX_DEVICE", None)
            else:
                os.environ["PDF2EPUB_ONNX_DEVICE"] = old

    def test_native_separated_flate_cmyk_and_smask_extraction(self) -> None:
        """Validates FlateDecode + /SMask alpha compositing onto white and DeviceCMYK extraction."""
        import zlib
        from PIL import Image
        from pdf2epub_local.pdf_backend import extract_native_page_images

        w, h = 90, 90
        # RGB image: pure red (220, 20, 20) Flate-compressed
        rgb_raw = zlib.compress(bytes([220, 20, 20] * (w * h)))
        # SMask: left half alpha=0 (transparent -> white), right half alpha=255 (opaque -> red)
        smask_arr = np.zeros((h, w), dtype=np.uint8)
        smask_arr[:, w // 2 :] = 255
        smask_raw = zlib.compress(smask_arr.tobytes())
        # CMYK image: pure cyan (255, 0, 0, 0) Flate-compressed
        cmyk_raw = zlib.compress(bytes([255, 0, 0, 0] * (w * h)))

        objects = [
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 500] /Resources << /XObject << /Im1 4 0 R /Im2 6 0 R >> /Font << /F1 7 0 R >> >> /Contents 8 0 R >>\nendobj\n",
            f"4 0 obj\n<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /SMask 5 0 R /Length {len(rgb_raw)} >>\nstream\n".encode("ascii")
            + rgb_raw
            + b"\nendstream\nendobj\n",
            f"5 0 obj\n<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /Length {len(smask_raw)} >>\nstream\n".encode("ascii")
            + smask_raw
            + b"\nendstream\nendobj\n",
            f"6 0 obj\n<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceCMYK /BitsPerComponent 8 /Filter /FlateDecode /Length {len(cmyk_raw)} >>\nstream\n".encode("ascii")
            + cmyk_raw
            + b"\nendstream\nendobj\n",
            b"7 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        ]
        stream = b"BT /F1 12 Tf 40 460 Td (Born-digital mixed PDF) Tj ET\nq 120 0 0 120 40 280 cm /Im1 Do Q\nq 120 0 0 120 260 280 cm /Im2 Do Q\n"
        objects.append(f"8 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream\nendobj\n")

        pdf = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for o in objects:
            offsets.append(len(pdf))
            pdf.extend(o)
        xref_pos = len(pdf)
        pdf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
        for off in offsets[1:]:
            pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        pdf.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "native_smask_cmyk.pdf"
            p.write_bytes(bytes(pdf))
            out_dir = Path(td) / "imgs"
            extracted = extract_native_page_images(p, 0, out_dir, min_px=80)
            self.assertEqual(len(extracted), 2)
            # First image: left half transparent -> composited to white (~255), right half red
            im1 = np.array(Image.open(out_dir / extracted[0]["filename"]))
            self.assertGreater(float(im1[45, 15, :].mean()), 245.0)
            self.assertGreater(int(im1[45, 75, 0]), 200)
            self.assertLess(int(im1[45, 75, 1]), 40)
            # Second image: CMYK cyan -> low red, high green/blue
            im2 = np.array(Image.open(out_dir / extracted[1]["filename"]))
            self.assertLess(int(im2[45, 45, 0]), 40)
            self.assertGreater(int(im2[45, 45, 2]), 200)


    def test_panorama_sky_halo_guard(self) -> None:
        """Seam equalization must reduce seam jump without darkening bright sky above dark foreground."""
        from pdf2epub_local.layout_onnx import equalize_panorama_seam

        h, w = 240, 200
        left = np.full((h, w, 3), 220, dtype=np.uint8)
        right = np.full((h, w, 3), 220, dtype=np.uint8)
        left[h // 2 :, :] = 70
        right[h // 2 :, :] = 70
        for x in range(w - 50, w):
            dist = (w - 1 - x) / 50.0
            drop = int(38 * (1.0 - dist) ** 2)
            left[:, x] = np.clip(left[:, x].astype(np.int32) - drop, 0, 255).astype(np.uint8)
        for x in range(0, 50):
            dist = x / 50.0
            drop = int(20 * (1.0 - dist) ** 2)
            right[:, x] = np.clip(right[:, x].astype(np.int32) - drop, 0, 255).astype(np.uint8)

        eq_l, eq_r = equalize_panorama_seam(left, right)
        raw_jump = abs(float(left[:, -4:].mean()) - float(right[:, :4].mean()))
        eq_jump = abs(float(eq_l[:, -4:].mean()) - float(eq_r[:, :4].mean()))
        self.assertLessEqual(eq_jump, raw_jump + 0.5)
        sky_drop_l = float(np.max(left[: h // 2, -60:].astype(np.float32) - eq_l[: h // 2, -60:].astype(np.float32)))
        sky_drop_r = float(np.max(right[: h // 2, :60].astype(np.float32) - eq_r[: h // 2, :60].astype(np.float32)))
        self.assertLessEqual(max(sky_drop_l, sky_drop_r), 20.0)

    def test_stage2_trigger_p9_split_reading_order_and_ort_threads(self) -> None:
        """Tightened Stage-2 trigger, p.9 3-line split consensus, and 2-col reading order."""
        from pdf2epub_local.normalize import SpanishNormalizer
        from pdf2epub_local.ocr import LineBox
        from pdf2epub_local.pipeline import should_escalate_hybrid_page
        from pdf2epub_local.recovery import fuse_cross_engine_lines, _format_reading_order_sample

        norm = SpanishNormalizer()

        clean_lines = [
            LineBox(text="La revolución mexicana transformó la sociedad y la política nacional.", x0=100, y0=100 + i * 40, x1=900, y1=130 + i * 40, conf=95.0)
            for i in range(8)
        ]
        self.assertFalse(should_escalate_hybrid_page(clean_lines, norm))

        pipe_lines = list(clean_lines)
        pipe_lines[2] = LineBox(text="aparece el presidente Francisco |. Madero", x0=100, y0=180, x1=900, y1=210, conf=94.6)
        self.assertTrue(should_escalate_hybrid_page(pipe_lines, norm))

        tess_p9 = [
            LineBox(text="México: fotografía y revolución", x0=200, y0=400, x1=700, y1=430, conf=96.0),
            LineBox(text="Dirección de investigación", x0=200, y0=445, x1=650, y1=475, conf=95.0),
            LineBox(text="MIGUEL ÁNGEL BERUMEN", x0=200, y0=490, x1=680, y1=520, conf=96.0),
        ]
        rapid_p9 = [
            LineBox(text="México: fotografía y r revolución", x0=200, y0=402, x1=702, y1=432, conf=99.0),
            LineBox(text="Dirección de", x0=200, y0=446, x1=410, y1=476, conf=98.0),
            LineBox(text="investigación", x0=420, y0=447, x1=650, y1=477, conf=98.0),
            LineBox(text="MIGUEL ÁNGEL BERUMEN", x0=200, y0=491, x1=682, y1=521, conf=99.0),
        ]
        fused, _ = fuse_cross_engine_lines(tess_p9, rapid_p9, norm)
        joined = " ".join(l.text for l in fused)
        self.assertIn("México: fotografía y revolución", joined)
        self.assertNotIn("y r revolución", joined)
        self.assertIn("Dirección de investigación", joined)

        two_col = []
        for idx in range(5):
            two_col.append(LineBox(text=f"RIGHT_{idx}", x0=560, y0=100 + idx * 45, x1=950, y1=130 + idx * 45, conf=95.0))
            two_col.append(LineBox(text=f"LEFT_{idx}", x0=50, y0=102 + idx * 45, x1=450, y1=132 + idx * 45, conf=95.0))
        sample = _format_reading_order_sample(two_col, pw_pt=1000.0)
        self.assertLess(sample.index("LEFT_4"), sample.index("RIGHT_0"))

    def test_superscript_lookbehind_punct_and_multidigit(self) -> None:
        """_link_inline_footnotes handles *, ?, ! lookbehind and 1-3 digit footnote IDs."""
        from pdf2epub_local.pipeline import _link_inline_footnotes

        cases = [
            ('como los vio muchas veces".**16 No he encontrado', 17, {"16"}, "fn-17-16"),
            ("de la cortesanía bernaldina.'*18 Todavía", 17, {"18"}, "fn-17-18"),
            ("el cual le llamaban Tezcateptica,?12 y,", 67, {"12"}, "fn-67-12"),
            ('los mesmos yndios".10 No era', 16, {"10"}, "fn-16-10"),
            ("habían hablado pocos días había.20 De lo cual", 85, {"20"}, "fn-85-20"),
        ]
        for body, pg, avail, expected_id in cases:
            linked_keys: set[tuple[int, str]] = set()
            linked = _link_inline_footnotes(body, pg, avail, linked_keys)
            self.assertIn(f'href="#{expected_id}"', linked)
            self.assertEqual(len(linked_keys), 1)

    def test_rapid_layout_gpu_engine_cfg_and_warning(self) -> None:
        """RapidLayoutInput receives engine_cfg={'use_cuda': True} (not top-level kwargs) and warns on fallback."""
        import os
        import sys
        import types
        import warnings
        from pdf2epub_local import layout_onnx, ocr as ocr_mod

        captured = []

        class FakeModelType:
            PP_DOC_LAYOUTV3 = "pp_doc_layoutv3"

        class FakeRapidLayoutInput:
            def __init__(self, **kwargs):
                captured.append(kwargs)
                if "use_cuda" in kwargs or "use_dml" in kwargs:
                    raise TypeError("top-level use_cuda/use_dml not supported")
                self.kwargs = kwargs

        class FakeRapidLayout:
            def __init__(self, cfg=None):
                if cfg and cfg.kwargs.get("engine_cfg"):
                    raise RuntimeError("mock GPU init failure")

        fake_mod = types.SimpleNamespace(
            RapidLayout=FakeRapidLayout,
            RapidLayoutInput=FakeRapidLayoutInput,
            ModelType=FakeModelType,
        )
        old_mod = sys.modules.get("rapid_layout")
        old_checked = layout_onnx._LAYOUT_CHECKED
        old_engine = layout_onnx._LAYOUT_ENGINE
        old_env = os.environ.get("PDF2EPUB_ONNX_DEVICE")
        old_detect = ocr_mod.detect_onnx_execution_providers
        try:
            sys.modules["rapid_layout"] = fake_mod
            layout_onnx._LAYOUT_CHECKED = False
            layout_onnx._LAYOUT_ENGINE = None
            ocr_mod.detect_onnx_execution_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
            os.environ["PDF2EPUB_ONNX_DEVICE"] = "cuda"
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                eng = layout_onnx.get_optional_layout_engine()
            self.assertIsNotNone(eng)
            self.assertTrue(any(c.get("engine_cfg") == {"use_cuda": True} for c in captured))
            self.assertTrue(all("use_cuda" not in c and "use_dml" not in c for c in captured))
            self.assertTrue(any("RapidLayout GPU provider init" in str(w.message) for w in wlist))
        finally:
            ocr_mod.detect_onnx_execution_providers = old_detect
            layout_onnx._LAYOUT_CHECKED = old_checked
            layout_onnx._LAYOUT_ENGINE = old_engine
            if old_mod is None:
                sys.modules.pop("rapid_layout", None)
            else:
                sys.modules["rapid_layout"] = old_mod
            if old_env is None:
                os.environ.pop("PDF2EPUB_ONNX_DEVICE", None)
            else:
                os.environ["PDF2EPUB_ONNX_DEVICE"] = old_env

    def test_toc_monotonic_guard_and_long_chapter(self) -> None:
        """Front-matter ch_001 is excluded for CAPÍTULO entries, 120-page chapters stay intact, and Tier-2 misfires are blocked."""
        from pdf2epub_local.pipeline import resolve_toc_chapter_links
        from pdf2epub_local.structure import TocEntry

        chapters_cronica = [
            ("ch_001.xhtml", "Las maniobras", list(range(7, 13))),
            ("ch_002.xhtml", "I. Los inicios", list(range(13, 136))),
            ("ch_003.xhtml", "II. El apogeo", list(range(136, 240))),
        ]
        toc_cronica = [
            TocEntry(title="Las maniobras", printed_page=7, pdf_page=7),
            TocEntry(title="I. Los inicios", printed_page=13, pdf_page=13),
            TocEntry(title="II. El apogeo", printed_page=136, pdf_page=136),
        ]
        resolved = resolve_toc_chapter_links(toc_cronica, chapters_cronica)
        self.assertEqual(resolved, ["ch_001.xhtml", "ch_002.xhtml", "ch_003.xhtml"])

        chapters_long = [
            ("ch_001.xhtml", "Introducción", list(range(1, 5))),
        ] + [
            (f"ch_{i+1:03d}.xhtml", f"CAPÍTULO {i}", [4 + i * 3, 5 + i * 3])
            for i in range(1, 25)
        ]
        chapters_long[3] = ("ch_004.xhtml", "Texto corrido sin encabezado", [13, 14])
        toc_long = [
            TocEntry(title="Introducción", printed_page=1, pdf_page=1),
            TocEntry(title="CAPÍTULO I", printed_page=7, pdf_page=7),
            TocEntry(title="CAPÍTULO II", printed_page=10, pdf_page=10),
            TocEntry(title="CAPÍTULO III", printed_page=13, pdf_page=13),
        ]
        res_long = resolve_toc_chapter_links(toc_long, chapters_long)
        self.assertNotEqual(res_long[3], "ch_001.xhtml")
        self.assertEqual(res_long[3], "ch_004.xhtml")

    def test_group_words_dedup_and_gap_aware_joining(self) -> None:
        """Per-glyph boxes with kerning-overlapping duplicate bigrams collapse back to clean words."""
        glyphs = [
            RawWordBox(10.0, 10.0, 15.0, 18.0, "N"),
            RawWordBox(15.5, 10.0, 20.0, 18.0, "u"),
            RawWordBox(20.4, 10.0, 24.5, 18.0, "e"),
            RawWordBox(24.9, 10.0, 29.0, 18.0, "v"),
            RawWordBox(29.3, 10.0, 33.5, 18.0, "a"),
            # Space gap (> 2.2pt)
            RawWordBox(38.0, 10.0, 44.0, 18.0, "Yo"),
            RawWordBox(43.6, 10.0, 49.0, 18.0, "Yo"),
            RawWordBox(49.4, 10.0, 52.5, 18.0, "r"),
            RawWordBox(52.8, 10.0, 57.0, 18.0, "k"),
        ]
        lines = group_words_into_lines(glyphs)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0].text, "Nueva York")

    def test_detect_letter_spacing_anomaly_and_ocr_score_penalty(self) -> None:
        """Detects spaced-letter runs and duplicate bigrams without flagging normal Spanish or initials."""
        from pdf2epub_local.ocr import _score_quality
        from pdf2epub_local.recovery import detect_letter_spacing_anomaly

        norm = SpanishNormalizer(enable_symspell=False)
        clean = "Durante los momentos culminantes de la guerra fría, el Gobierno invirtió recursos en cultura."
        self.assertFalse(detect_letter_spacing_anomaly(clean, norm)["flagged"])

        initials = "[*] He soñado con T. S. Eliot y J. F. Kennedy. (N. del T.)"
        self.assertFalse(detect_letter_spacing_anomaly(initials, norm)["flagged"])

        legit_dup = "En la la ciudad, no no se dijo nada más."
        self.assertFalse(detect_letter_spacing_anomaly(legit_dup, norm)["flagged"])

        spaced = "c o m p r o m e t i d o s e n e s e m o m e n t o. N u e v a Yo Yo r k"
        res_sp = detect_letter_spacing_anomaly(spaced, norm)
        self.assertTrue(res_sp["flagged"])
        self.assertIn("spaced_letter_runs", res_sp["reasons"])
        self.assertIn("high_single_alpha_ratio", res_sp["reasons"])
        self.assertIn("dup_bigram_stutter", res_sp["reasons"])

        stutter_only = "Título original: Wh Wh o P a i d t h e P ip ip e r? Th Th e"
        self.assertTrue(detect_letter_spacing_anomaly(stutter_only, norm)["flagged"])

        self.assertGreater(_score_quality(clean, norm), _score_quality(spaced, norm) + 0.4)

    def test_audit_epub_text_quality_and_cli(self) -> None:
        """EPUB text quality auditor catches fragmented pg_N slices, synopsis, and opf description."""
        from click.testing import CliRunner
        from pdf2epub_local.cli import main as cli_main
        from pdf2epub_local.recovery import audit_epub_text_quality

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            clean_epub = td_p / "clean.epub"
            bad_epub = td_p / "bad.epub"
            meta = BookMetadata(title="Prueba", authors=["Autora"], description="Una descripción normal en español.")
            write_epub3(
                clean_epub,
                meta=meta,
                chapters=[
                    EpubChapter(
                        id="ch1",
                        filename="ch_001.xhtml",
                        title="Cap 1",
                        body_html='<p><span id="pg_1" epub:type="pagebreak"/>Texto limpio con palabras normales y claras en español.</p>',
                    )
                ],
                assets=[],
                nav_entries=[("Cap 1", "ch_001.xhtml", 1)],
                landmarks=[("bodymatter", "Texto", "ch_001.xhtml")],
            )
            norm = SpanishNormalizer(enable_symspell=False)
            ok_rep = audit_epub_text_quality(clean_epub, norm)
            self.assertTrue(ok_rep["ok"])
            self.assertEqual(ok_rep["flagged_pages_count"], 0)

            bad_meta = BookMetadata(
                title="Prueba Rota",
                authors=["Autora"],
                description="L a t e o r í a d e q u e m u c h o s i n t e l e c t u a l e s",
            )
            write_epub3(
                bad_epub,
                meta=bad_meta,
                chapters=[
                    EpubChapter(
                        id="syn",
                        filename="synopsis.xhtml",
                        title="Sinopsis",
                        body_html="<p>L a t e o r í a d e q u e m u c h o s i n t e l e c t u a l e s</p>",
                    ),
                    EpubChapter(
                        id="ch1",
                        filename="ch_001.xhtml",
                        title="Cap 1",
                        body_html=(
                            '<p><span id="pg_189" epub:type="pagebreak"/>Este párrafo anterior está perfectamente escrito en español.</p>'
                            '<p><span id="pg_190" epub:type="pagebreak"/>c o m p r o m e t i d o s e n N u e v a Yo Yo r k.</p>'
                        ),
                    ),
                ],
                assets=[],
                nav_entries=[("Cap 1", "ch_001.xhtml", 1)],
                landmarks=[("bodymatter", "Texto", "ch_001.xhtml")],
            )
            bad_rep = audit_epub_text_quality(bad_epub, norm)
            self.assertFalse(bad_rep["ok"])
            self.assertEqual([p["printed_page"] for p in bad_rep["flagged_pages"]], [190])
            self.assertEqual([f["file"] for f in bad_rep["flagged_files"]], ["OEBPS/synopsis.xhtml"])
            self.assertIsNotNone(bad_rep["opf_description"])

            runner = CliRunner()
            r_ok = runner.invoke(cli_main, ["audit", str(clean_epub)])
            self.assertEqual(r_ok.exit_code, 0)
            r_bad = runner.invoke(cli_main, ["audit", str(bad_epub)])
            self.assertEqual(r_bad.exit_code, 1)

    def test_bold_heading_promotion_and_style_break(self) -> None:
        """Bold larger chapter titles split cleanly from body epigraphs and promote to h2/h3."""
        norm = SpanishNormalizer(enable_symspell=False)
        pages = {
            1: PageTextResult(
                pdf_page=1, width=600, height=800, source="born_digital",
                score_selected=1.0, score_embedded=1.0, score_tesseract=None,
                deskew_angle=0.0, rotated_cw=0,
                lines=[
                    LineBox(60, 120, 260, 148, "Capítulo Uno", font_size=28.0, is_bold=True),
                    LineBox(60, 156, 520, 176, "Este es el texto normal de un párrafo suficientemente largo para fijar la mediana tipográfica.", font_size=20.0),
                    LineBox(60, 200, 220, 220, "Subtítulo en negrita", font_size=20.0, is_bold=True),
                    LineBox(60, 226, 520, 246, "Otro párrafo corrido del libro digital con más de cuarenta caracteres de texto limpio.", font_size=20.0),
                ],
            ),
        }
        cleaned, _off = clean_pages_and_infer_offset(pages, norm, is_two_col_book=False)
        kinds = [(p.kind, p.text, p.is_bold) for p in cleaned[0].body_paragraphs]
        self.assertEqual(kinds[0][0], "h2")
        self.assertEqual(kinds[0][1], "Capítulo Uno")
        self.assertEqual(kinds[1][0], "p")
        self.assertEqual(kinds[2][0], "h3")
        self.assertEqual(kinds[2][1], "Subtítulo en negrita")
        self.assertEqual(kinds[3][0], "p")

    def test_born_digital_sparse_pdf_not_misclassified_and_preflight(self) -> None:
        """A born-digital PDF with sparse endnote pages stays text_reflowable_1col and passes pre-flight."""
        from pdf2epub_local.preflight import run_preflight_check

        def _write_digital_pdf(out_path: Path) -> None:
            objs: list[bytes] = []
            def add(b: bytes) -> int:
                objs.append(b)
                return len(objs)

            # Reserve ids: 1=Catalog, 2=Pages, 3=F1, 4=F2, 5=Outlines
            for _ in range(5):
                objs.append(b"")
            page_ids: list[int] = []
            for i in range(1, 21):
                body = (
                    "Durante la guerra fria se escribieron documentos extensos con notas al final [1]."
                    if i <= 10
                    else f"[{i}] Nota breve."
                )
                stream = (
                    f"BT /F2 18 Tf 60 760 Td (Seccion {i}) Tj ET\n"
                    f"BT /F1 11 Tf 60 720 Td ({body}) Tj ET\n"
                ).encode("latin-1")
                cid = add(f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream")
                pid = add(
                    f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                    f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {cid} 0 R >>".encode("ascii")
                )
                page_ids.append(pid)
            bm1 = add(f"<< /Title (Seccion 1) /Parent 5 0 R /Dest [{page_ids[0]} 0 R /Fit] /Next 0 0 R >>".encode("ascii"))
            bm2 = add(f"<< /Title (Notas) /Parent 5 0 R /Dest [{page_ids[10]} 0 R /Fit] /Prev {bm1} 0 R >>".encode("ascii"))
            objs[bm1 - 1] = f"<< /Title (Seccion 1) /Parent 5 0 R /Dest [{page_ids[0]} 0 R /Fit] /Next {bm2} 0 R >>".encode("ascii")
            objs[0] = b"<< /Type /Catalog /Pages 2 0 R /Outlines 5 0 R >>"
            kids = " ".join(f"{p} 0 R" for p in page_ids)
            objs[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
            objs[2] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
            objs[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"
            objs[4] = f"<< /Type /Outlines /First {bm1} 0 R /Last {bm2} 0 R /Count 2 >>".encode("ascii")

            buf = bytearray(b"%PDF-1.4\n")
            offsets = [0]
            for idx, body_b in enumerate(objs, start=1):
                offsets.append(len(buf))
                buf.extend(f"{idx} 0 obj\n".encode("ascii"))
                buf.extend(body_b)
                buf.extend(b"\nendobj\n")
            xref_pos = len(buf)
            buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
            for off in offsets[1:]:
                buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
            buf.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
            out_path.write_bytes(bytes(buf))

        with tempfile.TemporaryDirectory() as td:
            pdf_p = Path(td) / "digital_notes.pdf"
            _write_digital_pdf(pdf_p)
            pf = run_preflight_check(pdf_p)
            self.assertEqual(pf["archetype"], "text_reflowable_1col")
            self.assertEqual(pf["recommended_route"], "reflow_digital_fast")
            self.assertEqual(pf["ocr_needed_pages_est"], 0)
            self.assertEqual(pf["bookmarks_count"], 2)
            self.assertGreater(pf["typography_sample"]["bold_lines"], 0)


    def test_v061_curly_apostrophe_and_compound_hyphen_polish(self) -> None:
        """Upper-zone curly apostrophes stay on their word/line and compound hyphens are preserved."""
        from pdf2epub_local.layout import _join_lines_into_paragraphs
        from pdf2epub_local.normalize import SpanishNormalizer
        from pdf2epub_local.ocr import LineBox
        from pdf2epub_local.pdf_backend import RawWordBox, group_words_into_lines

        words = [
            RawWordBox(x0=50.0, y0=485.3, x1=250.0, y1=498.6, text="Royal Historical Society"),
            RawWordBox(x0=250.5, y0=485.8, x1=252.8, y1=489.6, text="’"),
            RawWordBox(x0=253.2, y0=489.0, x1=258.5, y1=498.6, text="s"),
            RawWordBox(x0=263.0, y0=485.3, x1=420.0, y1=498.6, text="Gladstone Prize."),
        ]
        grouped = group_words_into_lines(words)
        self.assertEqual(len(grouped), 1)
        self.assertIn("Society", grouped[0].text)
        self.assertIn("’", grouped[0].text)

        norm = SpanishNormalizer(enable_symspell=True)
        self.assertFalse(norm.can_dehyphenate("zaristas", "estalinistas"))
        self.assertFalse(norm.can_dehyphenate("político", "militar"))
        self.assertTrue(norm.can_dehyphenate("comenza", "mos"))
        self.assertTrue(norm.can_dehyphenate("inter", "nacional"))

        lines = [
            LineBox(
                x0=50.0, y0=100.0, x1=540.0, y1=114.0,
                text="de estrategias zaristas-",
                style_runs=[["de estrategias zaristas-", False, False]],
            ),
            LineBox(
                x0=50.0, y0=118.0, x1=520.0, y1=132.0,
                text="estalinistas en la política",
                style_runs=[["estalinistas ", False, False], ["en la política", False, True]],
            ),
        ]
        paras = _join_lines_into_paragraphs(lines, norm, pdf_page=2, printed_page=190)
        self.assertEqual(len(paras), 1)
        self.assertIn("zaristas-estalinistas", paras[0].text)
        self.assertIsNotNone(paras[0].style_runs)
        joined_runs = "".join(r[0] for r in (paras[0].style_runs or []))
        self.assertIn("zaristas-estalinistas", joined_runs)

    def test_v061_final_endnote_page_not_back_cover(self) -> None:
        """Final digital page holding endnote content is kept in body flow rather than skipped as back_cover."""
        from pdf2epub_local.forensics import PageProfile, _classify_page_role

        note_text = "[42] Doug Henwood, Wall Street: How It Works and for Whom, Verso, Londres, 1997, p. 114. <<"
        p_endnote = PageProfile(
            pdf_page=1689, width=595.0, height=842.0, rotation=0,
            chars=len(note_text), words=16, images=0, has_smask=False,
            born_digital_text=True, mean_gray=250.0, std_gray=18.0,
            mean_sat=0.0, midtone_ratio=0.0, photo_score=0.0, blur_laplacian=200.0,
            cols_est=1, gutter_x_frac=None,
        )
        self.assertNotEqual(_classify_page_role(p_endnote, 1688, 1689, note_text), "back_cover")

        p_cover = PageProfile(
            pdf_page=100, width=595.0, height=842.0, rotation=0,
            chars=12, words=2, images=1, has_smask=False,
            born_digital_text=False, mean_gray=120.0, std_gray=40.0,
            mean_sat=15.0, midtone_ratio=0.4, photo_score=0.65, blur_laplacian=150.0,
            cols_est=1, gutter_x_frac=None,
        )
        self.assertEqual(_classify_page_role(p_cover, 99, 100, "ISBN 123"), "back_cover")

    def test_v061_gui_diff_summary_live_links_without_preflight(self) -> None:
        """Synthetic 2-page PDF internal link is mapped to dest_page=2 and counted in GUI diff-summary before preflight."""
        from pdf2epub_local.gui_server import GuiAppState
        from pdf2epub_local.pdf_backend import extract_page_links, open_pdf

        objs = [
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>\nendobj\n",
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 500] /Resources << /Font << /F1 5 0 R >> >> /Contents 6 0 R /Annots [7 0 R] >>\nendobj\n",
            b"4 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 500] /Resources << /Font << /F1 5 0 R >> >> /Contents 8 0 R >>\nendobj\n",
            b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
            b"6 0 obj\n<< /Length 44 >>\nstream\nBT /F1 12 Tf 50 400 Td (Ver nota [1]) Tj ET\nendstream\nendobj\n",
            b"7 0 obj\n<< /Type /Annot /Subtype /Link /Rect [100 395 140 415] /Dest [4 0 R /Fit] >>\nendobj\n",
            b"8 0 obj\n<< /Length 44 >>\nstream\nBT /F1 12 Tf 50 400 Td ([1] Endnote.) Tj ET\nendstream\nendobj\n",
        ]
        pdf = bytearray(b"%PDF-1.4\n")
        offs = [0]
        for o in objs:
            offs.append(len(pdf))
            pdf.extend(o)
        xref_pos = len(pdf)
        pdf.extend(f"xref\n0 {len(offs)}\n0000000000 65535 f \n".encode("ascii"))
        for off in offs[1:]:
            pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        pdf.extend(f"trailer\n<< /Size {len(offs)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "links_2p.pdf"
            p.write_bytes(bytes(pdf))
            doc = open_pdf(p)
            try:
                links = extract_page_links(doc, 0)
            finally:
                doc.close()
            self.assertEqual(len(links), 1)
            self.assertEqual(links[0]["dest_page"], 2)

            st = GuiAppState()
            job = st._register_pdf(p)
            self.assertIsNotNone(job)
            assert job is not None
            st._ocr_cache_mem[job.job_id] = {1: {"lines": [{"text": "Ver nota [1]", "conf": 100.0}]}}
            self.assertFalse(job.preflight)
            dsum = st.get_page_diff_summary(job.job_id, 1)
            self.assertEqual(dsum.get("pdf_links"), 1)


    def test_v061_spacing_style_runs_centered_caption_and_para_gap(self) -> None:
        """Guillemets/brackets/punct normalize across style_runs, centered captions stay unified, and 1.39x gaps split."""
        from pdf2epub_local.layout import _join_lines_into_paragraphs, clean_pages_and_infer_offset
        from pdf2epub_local.normalize import SpanishNormalizer
        from pdf2epub_local.ocr import LineBox, PageTextResult

        norm = SpanishNormalizer(enable_symspell=True)
        # 1. Style-run boundary + guillemet/bracket/punctuation spacing
        l_runs = [
            LineBox(
                x0=50.0, y0=100.0, x1=540.0, y1=114.0,
                text="la revista Ramparts [*] : « ¡Vaya por Dios! , caso [3]» .",
                style_runs=[
                    ["la revista ", False, False],
                    ["Ramparts ", False, True],
                    ["[*] : « ¡Vaya por Dios! , caso [3]» .", False, False],
                ],
            ),
        ]
        p_runs = _join_lines_into_paragraphs(l_runs, norm, pdf_page=326, printed_page=326)
        self.assertEqual(len(p_runs), 1)
        joined = "".join(r[0] for r in (p_runs[0].style_runs or []))
        self.assertEqual(joined, "la revista Ramparts[*]: «¡Vaya por Dios!, caso[3]».")
        self.assertEqual(p_runs[0].text, "la revista Ramparts[*]: «¡Vaya por Dios!, caso[3]».")

        # 2. Centered caption below full-width prose stays unified (p.190 geometry)
        l_cap = [
            LineBox(x0=50.5, y0=100.0, x1=544.5, y1=113.0, text="Primera línea de cuerpo completa."),
            LineBox(x0=50.5, y0=118.0, x1=544.2, y1=131.0, text="Segunda línea de cuerpo completa."),
            LineBox(x0=138.2, y0=640.9, x1=457.3, y1=653.2, text="El teniente Michael Josselson, Berlín, 1948, cuando era"),
            LineBox(x0=153.1, y0=658.7, x1=442.6, y1=669.2, text="oficial de Asuntos Culturales del Gobierno Militar"),
            LineBox(x0=142.1, y0=676.9, x1=452.3, y1=690.1, text="Americano. Poco después sería reclutado para la CIA."),
        ]
        p_cap = _join_lines_into_paragraphs(l_cap, norm, pdf_page=190, printed_page=190)
        self.assertEqual(len(p_cap), 2)
        self.assertIn("Gobierno Militar Americano.", p_cap[1].text)

        # 3. Block-paragraph gap (1.39x pitch) after terminal period splits cleanly (p.372 geometry)
        l_bio = [
            LineBox(x0=50.6, y0=449.2, x1=544.4, y1=462.6, text="Modernism, le llevó a escribir su primer libro, un"),
            LineBox(x0=50.6, y0=467.2, x1=544.9, y1=479.7, text="éxito internacional traducido a más de diez idiomas,"),
            LineBox(x0=50.1, y0=485.3, x1=482.6, y1=498.6, text="ganador del Royal Historical Society’s Prize."),
            LineBox(x0=50.6, y0=510.4, x1=544.4, y1=523.8, text="Otros de sus libros son Hawkwood y La mujer que"),
            LineBox(x0=50.2, y0=528.5, x1=544.5, y1=541.8, text="mató a Mussolini, una biografía muy celebrada."),
        ]
        p_bio = _join_lines_into_paragraphs(l_bio, norm, pdf_page=372, printed_page=372)
        self.assertEqual(len(p_bio), 2)
        self.assertTrue(p_bio[1].text.startswith("Otros de sus libros"))

        # 4. Short bold all-caps chapter title at top margin (e.g. "PEN") is preserved as h2
        res_pen = PageTextResult(
            pdf_page=308, width=595, height=842,
            lines=[
                LineBox(x0=277.5, y0=54.3, x1=317.2, y1=67.7, text="PEN", is_bold=True, font_size=28.0),
                LineBox(x0=51.3, y0=201.4, x1=544.3, y1=214.8, text="1964 fue mal año para los combatientes.", font_size=20.0),
                LineBox(x0=50.5, y0=219.4, x1=544.5, y1=232.8, text="Los mitos en los que confiaban cayeron.", font_size=20.0),
            ],
            source="embedded", score_selected=1.0, score_embedded=1.0, score_tesseract=0.0,
            deskew_angle=0.0, rotated_cw=0,
        )
        cp_list, _ = clean_pages_and_infer_offset({308: res_pen}, norm, is_two_col_book=False)
        self.assertEqual(cp_list[0].body_paragraphs[0].text, "PEN")
        self.assertEqual(cp_list[0].body_paragraphs[0].kind, "h2")

    def test_v061_native_image_gap_anchor_single_col(self) -> None:
        """Single-column pages anchor top portraits at 0 and mid-page photos cleanly between body and caption."""
        from pdf2epub_local.layout import CleanParagraph
        from pdf2epub_local.layout_onnx import ExtractedFigure
        from pdf2epub_local.pipeline import compute_inset_anchor_index

        paras_190 = [
            CleanParagraph(text="Body 1", kind="p", pdf_page=190, x0=50.3, y0=53.2, x1=544.8, y1=155.0),
            CleanParagraph(text="Body 2", kind="p", pdf_page=190, x0=50.2, y0=162.7, x1=545.0, y1=286.8),
            CleanParagraph(text="Caption", kind="p", pdf_page=190, x0=138.2, y0=640.9, x1=457.3, y1=690.1),
        ]
        fig_190 = ExtractedFigure(
            fig_id="nat-190-1", filename="native_190_1.jpg",
            bbox_px=[92, 302, 503, 607], width=570, height=423, is_full_bleed=False, pdf_pages=[190],
        )
        self.assertEqual(compute_inset_anchor_index(fig_190, paras_190, 595, 842, 595.3, 841.9), 2)

        paras_372 = [
            CleanParagraph(text="Bio 1", kind="p", pdf_page=372, x0=50.1, y0=385.7, x1=544.7, y1=419.4),
            CleanParagraph(text="Bio 2", kind="p", pdf_page=372, x0=49.8, y0=431.2, x1=546.9, y1=498.6),
        ]
        fig_372 = ExtractedFigure(
            fig_id="nat-372-1", filename="native_372_1.jpg",
            bbox_px=[198, 64, 398, 363], width=200, height=300, is_full_bleed=False, pdf_pages=[372],
        )
        self.assertEqual(compute_inset_anchor_index(fig_372, paras_372, 595, 842, 595.3, 841.9), 0)


    def test_hybrid_illustrated_book_initializes_recovery_events(self) -> None:
        """Regression test: convert_hybrid_illustrated_book must not raise NameError for reflow_recovery_events."""
        from unittest.mock import patch

        from pdf2epub_local.forensics import inspect_pdf
        from pdf2epub_local.normalize import SpanishNormalizer
        from pdf2epub_local.ocr import LineBox, PageTextResult
        from pdf2epub_local.pipeline import convert_hybrid_illustrated_book

        # Build a minimal 5-page born-digital PDF
        n_pages = 5
        objs = [
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            (
                f"2 0 obj\n<< /Type /Pages /Kids [{' '.join(f'{3 + i * 2} 0 R' for i in range(n_pages))}] "
                f"/Count {n_pages} >>\nendobj\n"
            ).encode("ascii"),
        ]
        font_obj_num = 3 + n_pages * 2
        for i in range(n_pages):
            page_num = 3 + i * 2
            content_num = page_num + 1
            stream = f"BT /F1 12 Tf 50 400 Td (Pagina {i + 1} de prueba con texto digital.) Tj ET".encode("ascii")
            objs.append(
                f"{page_num} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 500] "
                f"/Resources << /Font << /F1 {font_obj_num} 0 R >> >> /Contents {content_num} 0 R >>\nendobj\n".encode("ascii")
            )
            objs.append(
                f"{content_num} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
                + stream
                + b"\nendstream\nendobj\n"
            )
        objs.append(f"{font_obj_num} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".encode("ascii"))

        pdf = bytearray(b"%PDF-1.4\n")
        offs = [0]
        for o in objs:
            offs.append(len(pdf))
            pdf.extend(o)
        xref_pos = len(pdf)
        pdf.extend(f"xref\n0 {len(offs)}\n0000000000 65535 f \n".encode("ascii"))
        for off in offs[1:]:
            pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        pdf.extend(f"trailer\n<< /Size {len(offs)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            pdf_path = td_path / "sample_hybrid.pdf"
            pdf_path.write_bytes(bytes(pdf))
            out_epub = td_path / "sample_hybrid.epub"
            work_dir = td_path / "work"
            work_dir.mkdir()

            forensics = inspect_pdf(pdf_path, sample_metrics_all=True)
            fake_ocr = {
                i + 1: PageTextResult(
                    pdf_page=i + 1,
                    width=500.0,
                    height=500.0,
                    source="embedded",
                    score_selected=1.0,
                    score_embedded=1.0,
                    score_tesseract=0.0,
                    deskew_angle=0.0,
                    rotated_cw=0,
                    lines=[LineBox(x0=50.0, y0=80.0, x1=420.0, y1=96.0, text=f"Página {i + 1} de prueba con texto digital.")],
                )
                for i in range(n_pages)
            }

            normalizer = SpanishNormalizer(enable_symspell=False)
            with (
                patch("pdf2epub_local.pipeline.get_optional_layout_engine", return_value=object()),
                patch("pdf2epub_local.pipeline.load_or_run_ocr", return_value=fake_ocr),
                patch("pdf2epub_local.pipeline.validate_epub", return_value={"ok": True, "errors": 0, "warnings": 0}),
            ):
                res = convert_hybrid_illustrated_book(
                    pdf_path=pdf_path,
                    out_epub=out_epub,
                    work_dir=work_dir,
                    forensics=forensics,
                    normalizer=normalizer,
                    workers=1,
                )

            self.assertEqual(res["mode"], "hybrid_reflow_with_figures")
            self.assertEqual(res["recovery_events_count"], 0)
            self.assertEqual(res["recovery_events"], [])
            self.assertTrue(out_epub.exists())

    def test_hybrid_two_col_journal_preserves_page1_and_column_order(self) -> None:
        """2-column born-digital articles keep Page 1 (title+authors above 2-col body) and read left col before right col."""
        from pdf2epub_local.layout import clean_pages_and_infer_offset
        from pdf2epub_local.normalize import SpanishNormalizer
        from pdf2epub_local.ocr import LineBox, PageTextResult

        pw, ph = 595.0, 842.0
        lines_p1 = [
            LineBox(x0=120, y0=100, x1=475, y1=116, text="CONOCIMIENTOS O BARBARIE: ARGUMENTOS", is_bold=True, font_size=13.0),
            LineBox(x0=360, y0=220, x1=540, y1=233, text="Rene Ramirez Gallegos", is_bold=True, font_size=10.0),
            LineBox(x0=55, y0=360, x1=195, y1=372, text="RECIBIDO: 17/10/2018", font_size=9.0),
        ]
        for idx in range(6):
            y = 440 + idx * 16
            lines_p1.append(LineBox(x0=55, y0=y, x1=275, y1=y + 12, text=f"Columna izquierda linea {idx + 1} del texto.", font_size=9.5))
            lines_p1.append(LineBox(x0=315, y0=y, x1=540, y1=y + 12, text=f"Columna derecha linea {idx + 1} del texto.", font_size=9.5))

        res1 = PageTextResult(
            pdf_page=1, width=pw, height=ph, source="embedded",
            score_selected=1.0, score_embedded=1.0, score_tesseract=0.0,
            deskew_angle=0.0, rotated_cw=0, lines=lines_p1,
        )
        cleaned, _ = clean_pages_and_infer_offset({1: res1}, SpanishNormalizer(enable_symspell=False), is_two_col_book=True)
        self.assertEqual(cleaned[0].cols, 2)
        joined = " || ".join(p.text for p in cleaned[0].body_paragraphs)
        # Title & right-aligned author appear BEFORE left column, and left column appears BEFORE right column
        self.assertLess(joined.index("Rene Ramirez Gallegos"), joined.index("Columna izquierda linea 1"))
        self.assertLess(joined.index("Columna izquierda linea 6"), joined.index("Columna derecha linea 1"))

    def test_no_hardcoded_stale_version_strings_in_source(self) -> None:
        """Guardrail: only __init__.py (and cache schema constants) may hold literal 2.x.y version strings."""
        import re as _re

        src_root = Path(__file__).resolve().parent.parent / "src" / "pdf2epub_local"
        allowed_files = {"__init__.py", "vlm_ocr.py"}
        hits: list[str] = []
        for p in sorted(src_root.rglob("*")):
            if not p.is_file() or p.suffix not in (".py", ".html", ".js"):
                continue
            if p.name in allowed_files:
                continue
            for idx, ln in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if p.suffix == ".py" and ln.lstrip().startswith("#"):
                    continue
                if _re.search(r"(?<![0-9])2\.(?:0|1)\.\d+\b", ln):
                    hits.append(f"{p.relative_to(src_root)}:{idx}: {ln.strip()}")
        self.assertEqual(hits, [], f"Hardcoded stale version strings found: {hits}")

    def test_short_article_reflow_preserves_page1_and_clean_digits(self) -> None:
        """Regression + guardrail: short 2-col articles keep Page 1 in reflow mode and do not split tabular digits like 2018."""
        from unittest.mock import patch

        from pdf2epub_local.forensics import inspect_pdf
        from pdf2epub_local.normalize import SpanishNormalizer
        from pdf2epub_local.ocr import PageTextResult, extract_embedded_lines
        from pdf2epub_local.pdf_backend import open_pdf
        from pdf2epub_local.pipeline import convert_reflowable_book

        def _write_2col_pdf(path: Path) -> None:
            W, H = 595.28, 841.89
            ops = [
                f"BT /F2 12 Tf 1 0 0 1 110 {H - 100:.2f} Tm (CONOCIMIENTOS O BARBARIE EN AMERICA LATINA) Tj ET",
                f"BT /F1 9.5 Tf 1 0 0 1 55 {H - 160:.2f} Tm (RECIBIDO: 17/10/2018  ACEPTADO: 25/10/2018) Tj ET",
            ]
            for idx in range(10):
                y = H - 220 - idx * 16
                ops.append(
                    f"BT /F1 9.5 Tf 1 0 0 1 55 {y:.2f} Tm (1. En este 2018 linea izquierda {idx + 1} del ensayo academico.) Tj ET"
                )
                ops.append(
                    f"BT /F1 9.5 Tf 1 0 0 1 {W / 2 + 16:.2f} {y:.2f} Tm (Columna derecha linea {idx + 1} sobre autonomia en 2018.) Tj ET"
                )
            stream = ("\n".join(ops) + "\n").encode("latin-1")
            objs = [
                b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
                b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
                (
                    f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W:.2f} {H:.2f}] "
                    f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>\nendobj\n"
                ).encode("ascii"),
                b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
                b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n",
                b"6 0 obj\n<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"endstream\nendobj\n",
            ]
            out = bytearray(b"%PDF-1.4\n")
            offsets = [0]
            for obj in objs:
                offsets.append(len(out))
                out.extend(obj)
            xref_pos = len(out)
            out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
            for off in offsets[1:]:
                out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
            out.extend(
                f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
            )
            path.write_bytes(bytes(out))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            pdf_p = td_p / "short_article.pdf"
            epub_p = td_p / "short_article.epub"
            wdir = td_p / "work"
            wdir.mkdir()

            _write_2col_pdf(pdf_p)

            forensics = inspect_pdf(pdf_p, sample_metrics_all=True)
            doc = open_pdf(pdf_p)
            pw, ph, lns = extract_embedded_lines(doc, 0)
            doc.close()
            raw_joined = " ".join(l.text for l in lns)
            self.assertIn("17/10/2018", raw_joined)
            self.assertIn("25/10/2018", raw_joined)
            self.assertIn("2018", raw_joined)
            self.assertNotIn("201 8", raw_joined)
            self.assertNotIn("1 7/", raw_joined)

            ocr_map = {
                1: PageTextResult(
                    pdf_page=1, width=pw, height=ph, source="embedded",
                    score_selected=1.0, score_embedded=1.0, score_tesseract=0.0,
                    deskew_angle=0.0, rotated_cw=0, lines=lns,
                )
            }
            with (
                patch("pdf2epub_local.pipeline.load_or_run_ocr", return_value=ocr_map),
                patch("pdf2epub_local.pipeline.validate_epub", return_value={"ok": True, "errors": 0, "warnings": 0}),
            ):
                rep = convert_reflowable_book(
                    pdf_path=pdf_p, out_epub=epub_p, work_dir=wdir,
                    forensics=forensics, normalizer=SpanishNormalizer(enable_symspell=False),
                    workers=1,
                )
            self.assertGreater(rep["total_body_words"], 40)
            self.assertTrue(epub_p.exists())

if __name__ == "__main__":
    unittest.main()
