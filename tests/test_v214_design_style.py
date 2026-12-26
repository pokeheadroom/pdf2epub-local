"""Unit tests for v2.14 design-aware EPUB3 styling, dividers, callouts, and hybrid tables."""

from __future__ import annotations

import unittest

from pdf2epub_local.design_style import (
    BookDesignProfile,
    _contrast_ratio,
    _ensure_wcag_aa,
    build_clean_html_table_from_words,
    classify_semantic_paragraph,
    is_sparse_divider_page,
    render_dynamic_epub_css,
)
from pdf2epub_local.epub_builder import REFLOW_CSS
from pdf2epub_local.ocr import LineBox
from pdf2epub_local.pdf_backend import RawWordBox


class TestV214DesignStyle(unittest.TestCase):
    def test_wcag_aa_darkens_bright_accent(self) -> None:
        # Bright sky blue (56, 132, 255) has low contrast on cream paper; must darken to >= 4.5:1
        dark = _ensure_wcag_aa((56, 132, 255))
        self.assertGreaterEqual(_contrast_ratio(dark, (253, 252, 248)), 4.5)

    def test_render_dynamic_epub_css_sans_spaced(self) -> None:
        prof = BookDesignProfile(
            font_class="sans",
            paragraph_style="spaced",
            accent_hex="#1d5bbf",
            accent_tint_hex="#eef3fa",
            accent_soft_hex="#d8e4f5",
            is_designed=True,
        )
        css = render_dynamic_epub_css(REFLOW_CSS, prof)
        self.assertIn("sans-serif", css)
        self.assertIn("text-indent: 0;", css)
        self.assertIn("0 0 0.85em 0", css)
        self.assertIn(".part-divider", css)
        self.assertIn("aside.callout", css)
        self.assertIn("blockquote.pullquote", css)
        self.assertIn("table.data-table", css)
        self.assertIn("#1d5bbf", css)

    def test_is_sparse_divider_page(self) -> None:
        div_lines = [
            LineBox(160, 260, 450, 294, "I. EL TIEMPO PREHISPÁNICO", font_size=24.0),
            LineBox(230, 310, 380, 330, "Ignacio Bernal", font_size=14.0),
        ]
        self.assertTrue(is_sparse_divider_page(div_lines, 612.0, 792.0))

        body_lines = [
            LineBox(60, 100 + i * 22, 540, 114 + i * 22, f"Una oración completa de texto número {i} en esta página.", font_size=11.0)
            for i in range(10)
        ]
        self.assertFalse(is_sparse_divider_page(body_lines, 612.0, 792.0))

    def test_classify_semantic_paragraph(self) -> None:
        self.assertEqual(classify_semantic_paragraph("CONSEJO DE ORO: Revisa tus fuentes antes de publicar."), "callout")
        self.assertEqual(classify_semantic_paragraph("En resumen, el periodismo ciudadano fortalece la democracia."), "callout")
        self.assertEqual(classify_semantic_paragraph("Actividad 2. Realiza una lectura detallada de tres diarios."), "callout")
        self.assertEqual(
            classify_semantic_paragraph(
                "“Solamente en un régimen de libertad se puede formar una opinión pública crítica.”",
                is_italic=True,
            ),
            "pullquote",
        )
        self.assertEqual(classify_semantic_paragraph("En gran medida, esta práctica surgió con internet."), "p")

    def test_build_clean_html_table_grid_and_merged_fallback(self) -> None:
        # Clean 3x3 grid -> returns real HTML <table>
        words = [
            RawWordBox(60, 100, 140, 114, "ColA"),
            RawWordBox(240, 100, 320, 114, "ColB"),
            RawWordBox(420, 100, 500, 114, "ColC"),
            RawWordBox(60, 130, 140, 144, "Row1A"),
            RawWordBox(240, 130, 320, 144, "Row1B"),
            RawWordBox(420, 130, 500, 144, "Row1C"),
            RawWordBox(60, 160, 140, 174, "Row2A"),
            RawWordBox(240, 160, 320, 174, "Row2B"),
            RawWordBox(420, 160, 500, 174, "Row2C"),
        ]
        html = build_clean_html_table_from_words(words, [50.0, 90.0, 520.0, 190.0])
        self.assertIsNotNone(html)
        self.assertIn('<table class="data-table">', html)
        self.assertIn("<th>ColA</th>", html)
        self.assertIn("<td>Row2C</td>", html)

        # Heavily sparse / merged-rowspan table (>= 35% blank cells) -> returns None for figure fallback
        sparse_words = [
            RawWordBox(60, 100, 140, 114, "Tratado"),
            RawWordBox(240, 100, 320, 114, "Art"),
            RawWordBox(420, 100, 500, 114, "Resumen"),
            RawWordBox(60, 130, 140, 144, "Pacto"),
            RawWordBox(240, 130, 320, 144, "19"),
            RawWordBox(420, 130, 500, 144, "Texto1"),
            RawWordBox(240, 160, 320, 174, "29"),
            RawWordBox(240, 190, 320, 204, "30"),
            RawWordBox(420, 190, 500, 204, "Texto3"),
        ]
        self.assertIsNone(build_clean_html_table_from_words(sparse_words, [50.0, 90.0, 520.0, 220.0]))

        # Diagram/schema with half-empty header & vertical single-letter fragments -> returns None
        diag_words = [
            RawWordBox(260, 100, 380, 114, "ESQUEMA"),
            RawWordBox(60, 130, 160, 144, "PRIMER"),
            RawWordBox(260, 130, 360, 144, "SEGUNDO"),
            RawWordBox(60, 160, 70, 174, "e"),
            RawWordBox(60, 180, 70, 194, "j"),
            RawWordBox(60, 200, 70, 214, "e"),
            RawWordBox(60, 220, 70, 234, "m"),
            RawWordBox(60, 240, 70, 254, "p"),
            RawWordBox(60, 260, 70, 274, "l"),
            RawWordBox(260, 160, 360, 174, "Detalle"),
            RawWordBox(260, 180, 360, 194, "Bloque"),
            RawWordBox(260, 200, 360, 214, "Valor"),
            RawWordBox(260, 220, 360, 234, "Nota"),
            RawWordBox(260, 240, 360, 254, "Dato"),
            RawWordBox(260, 260, 360, 274, "Texto"),
        ]
        self.assertIsNone(build_clean_html_table_from_words(diag_words, [50.0, 90.0, 420.0, 290.0]))

    def test_heading_promotion_rejects_prose_fragments(self) -> None:
        from pdf2epub_local.layout import clean_pages_and_infer_offset
        from pdf2epub_local.normalize import SpanishNormalizer
        from pdf2epub_local.ocr import LineBox, PageTextResult

        def _make_page(pno: int, lines: list[LineBox]) -> PageTextResult:
            return PageTextResult(
                pdf_page=pno,
                width=612.0,
                height=792.0,
                source="born_digital",
                score_selected=1.0,
                score_embedded=1.0,
                score_tesseract=None,
                deskew_angle=0.0,
                rotated_cw=0,
                lines=lines,
            )

        # Provide enough normal body lines so median font size is 11pt
        p1_lines = [
            LineBox(60, 100 + i * 24, 520, 114 + i * 24, "Este es un párrafo normal de cuerpo con suficiente longitud textual para muestreo.", font_size=11.0, is_bold=False)
            for i in range(6)
        ]
        p2_lines = [
            LineBox(60, 120, 500, 134, "Pero, ¿qué es el periodismo ciudadano? De acuerdo con Bowman y", font_size=11.5, is_bold=True),
        ]
        p3_lines = [
            LineBox(60, 120, 500, 136, "que no sea homogénea, conformista, conservadora, incapaz de criticar", font_size=14.0, is_bold=True),
        ]
        p4_lines = [
            LineBox(60, 120, 350, 134, "https://example.org/informe", font_size=11.5, is_bold=True),
        ]
        p5_lines = [
            LineBox(60, 120, 500, 134, "3. La entrevista es el género periodístico más sencillo de realizar hoy.", font_size=11.5, is_bold=True),
        ]
        p6_lines = [
            LineBox(60, 120, 320, 138, "VIII. Tesis sobre la revolución", font_size=15.0, is_bold=True),
        ]
        p7_lines = [
            LineBox(60, 120, 220, 134, "¿Y ahora qué?", font_size=11.5, is_bold=True),
        ]
        pages, _ = clean_pages_and_infer_offset(
            {
                1: _make_page(1, p1_lines),
                2: _make_page(2, p2_lines),
                3: _make_page(3, p3_lines),
                4: _make_page(4, p4_lines),
                5: _make_page(5, p5_lines),
                6: _make_page(6, p6_lines),
                7: _make_page(7, p7_lines),
            },
            SpanishNormalizer(),
        )
        kinds = {p.text.strip(): p.kind for cp in pages[1:] for p in cp.body_paragraphs}
        self.assertEqual(kinds["Pero, ¿qué es el periodismo ciudadano? De acuerdo con Bowman y"], "p")
        self.assertEqual(kinds["que no sea homogénea, conformista, conservadora, incapaz de criticar"], "p")
        self.assertEqual(kinds["https://example.org/informe"], "p")
        self.assertEqual(kinds["3. La entrevista es el género periodístico más sencillo de realizar hoy."], "p")
        self.assertEqual(kinds["VIII. Tesis sobre la revolución"], "h2")
        self.assertEqual(kinds["¿Y ahora qué?"], "h3")

    def test_pullquote_citation_and_smask_layer_mode(self) -> None:
        from pdf2epub_local.design_style import assemble_pullquote_blocks, wcag_safe_color_hex
        from pdf2epub_local.layer_check import classify_page_layer_mode
        from pdf2epub_local.layout import CleanParagraph

        # Discrete SMask illustration beside born-digital text -> native_separated (not flattened OCR!)
        self.assertEqual(
            classify_page_layer_mode(
                has_smask=True, is_ocr_overlay=False, n_images=2, has_full_page_image=False, visible_chars=800
            ),
            "native_separated",
        )
        # Full-page MRC scan with SMask + OCR overlay -> still flattened_raster
        self.assertEqual(
            classify_page_layer_mode(
                has_smask=True, is_ocr_overlay=True, n_images=2, has_full_page_image=True, visible_chars=0
            ),
            "flattened_raster",
        )

        # WCAG darkening for bright orange & blue PDF text colors
        self.assertGreaterEqual(_contrast_ratio(tuple(int(wcag_safe_color_hex("#ff8b59")[i:i+2], 16) for i in (1, 3, 5)), (253, 252, 248)), 4.5)
        self.assertGreaterEqual(_contrast_ratio(tuple(int(wcag_safe_color_hex("#3884ff")[i:i+2], 16) for i in (1, 3, 5)), (253, 252, 248)), 4.5)

        # Side-column attribution interleaved mid-quote must become <cite>, NOT part of the quote!
        paras = [
            CleanParagraph("“Solamente en un régimen de libertad", x0=261, y0=100, x1=520, y1=140, is_italic=True, font_size=18.0, color_hex="#ff8b59"),
            CleanParagraph("que no sea homogénea, conformista", x0=261, y0=155, x1=520, y1=195, is_bold=True, is_italic=True, font_size=18.0, color_hex="#ff8b59"),
            CleanParagraph("Mario Bunge", kind="h2", x0=116, y0=210, x1=240, y1=230, is_bold=True, is_italic=True, font_size=18.0, color_hex="#3884ff"),
            CleanParagraph("saben que éstos son impotentes", x0=261, y0=210, x1=512, y1=235, is_italic=True, font_size=18.0, color_hex="#ff8b59"),
            CleanParagraph("Filósofo de la ciencia", x0=158, y0=240, x1=242, y1=258, is_italic=True, font_size=12.0, color_hex="#3884ff"),
            CleanParagraph("sin la ayuda de los medios de comunicación”", x0=261, y0=245, x1=490, y1=270, is_italic=True, font_size=18.0, color_hex="#ff8b59"),
            CleanParagraph("Texto de cuerpo normal posterior.", x0=126, y0=420, x1=520, y1=440, font_size=12.0),
        ]
        blocks = assemble_pullquote_blocks(paras, page_w=612.0)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].sem_kind, "pullquote")
        self.assertNotIn("Mario Bunge", blocks[0].merged_text)
        self.assertIn("sin la ayuda de los medios de comunicación”", blocks[0].merged_text)
        self.assertEqual(blocks[0].cite_text, "Mario Bunge · Filósofo de la ciencia")
        self.assertEqual(blocks[1].para.text, "Texto de cuerpo normal posterior.")

        # Side callout badge (`CONSEJO DE ORO`) must NOT become the quote's <cite>; trailing author must!
        p50 = [
            CleanParagraph("“Mantén un paso medio; escúchese usted en una grabación.”", x0=201, y0=280, x1=507, y1=350, is_bold=True, font_size=12.0, color_hex="#3884ff"),
            CleanParagraph("CONSEJO DE ORO", x0=84, y0=343, x1=168, y1=380, font_size=25.0, color_hex="#ff8a57"),
            CleanParagraph("- Daphne Keats", x0=383, y0=410, x1=528, y1=435, font_size=25.0, color_hex="#ff8b59"),
            CleanParagraph("ESCRITORA AUSTRALIANA", x0=394, y0=440, x1=530, y1=455, is_italic=True, font_size=15.0, color_hex="#ff8b59"),
        ]
        b50 = assemble_pullquote_blocks(p50, page_w=612.0)
        self.assertEqual(b50[0].sem_kind, "pullquote")
        self.assertEqual(b50[0].cite_text, "Daphne Keats · ESCRITORA AUSTRALIANA")
        self.assertEqual(b50[1].para.text, "CONSEJO DE ORO")

    def test_descender_word_order_glued_footnotes_lists_and_cards(self) -> None:
        from pdf2epub_local.design_style import (
            AssembledBlock,
            classify_semantic_paragraph,
            group_semantic_cards_and_lists,
        )
        from pdf2epub_local.layout import CleanParagraph, _explode_numbered_footnotes
        from pdf2epub_local.pdf_backend import RawWordBox, group_words_into_lines

        # 1. Descender word `que` on an 18pt line must keep exact left-to-right order (`libres que a los`)
        words = [
            RawWordBox(405.3, 268.1, 441.2, 282.8, "libres", font_size=18.0),
            RawWordBox(446.7, 272.1, 469.2, 286.1, "que", font_size=18.0),
            RawWordBox(474.6, 272.1, 481.2, 282.8, "a", font_size=18.0),
            RawWordBox(486.8, 268.1, 504.5, 282.8, "los", font_size=18.0),
            # Add enough 11pt body lines so global median height is smaller than 18pt display line
            RawWordBox(60, 420, 120, 431, "cuerpo", font_size=11.0),
            RawWordBox(130, 420, 180, 431, "normal", font_size=11.0),
            RawWordBox(60, 440, 120, 451, "texto", font_size=11.0),
            RawWordBox(130, 440, 180, 451, "base", font_size=11.0),
        ]
        lines = group_words_into_lines(words)
        self.assertEqual(lines[0].text, "libres que a los")

        # 2. Glued footnotes without dot/space (`4Cfr. ... 5Cfr. ...`) must explode cleanly
        fns = _explode_numbered_footnotes([
            CleanParagraph(
                "4Cfr. Espiritusanto, Óscar, Periodismo ciudadano, 2011, p.11. 5Cfr. Bowman, Shayne y Willis, Chris, We Media, 2003, p.99.",
                kind="footnote",
            )
        ])
        self.assertEqual(len(fns), 2)
        self.assertEqual(fns[0].footnote_num, "4")
        self.assertEqual(fns[1].footnote_num, "5")
        self.assertTrue(fns[0].text.startswith("Cfr."))
        self.assertTrue(fns[1].text.startswith("Cfr."))

        # 3. Quoted movie/book title inside opening blurb must NOT be classified as pull-quote
        self.assertEqual(
            classify_semantic_paragraph(
                "“La chica del dragón tatuado” (2011) David Fincher, es una película que nos adentra al dilema ético acerca del uso de las fuentes."
            ),
            "p",
        )

        # 4. EN RESUMEN -> summary_card (real <ul><li>); sequential 1./2. -> ol_list (real <ol><li>)
        blocks = [
            AssembledBlock(para=CleanParagraph("EN RESUMEN:", font_size=20.0, color_hex="#ff8a57")),
            AssembledBlock(para=CleanParagraph("Primer punto importante de síntesis editorial.")),
            AssembledBlock(para=CleanParagraph("Segundo punto clave para el lector.")),
            AssembledBlock(para=CleanParagraph("1. Título: explicación inicial.", style_runs=[("1. Título: ", True, False), ("explicación inicial.", False, False)])),
            AssembledBlock(para=CleanParagraph("2. Cuerpo: desarrollo claro.", style_runs=[("2. Cuerpo: ", True, False), ("desarrollo claro.", False, False)])),
        ]
        nodes, _ = group_semantic_cards_and_lists(blocks)
        self.assertEqual(nodes[0].kind, "summary_card")
        self.assertEqual(len(nodes[0].items or []), 2)
        self.assertEqual(nodes[1].kind, "ol_list")
        self.assertEqual(len(nodes[1].items or []), 2)
        self.assertEqual(nodes[1].item_strips, [3, 3])


if __name__ == "__main__":
    unittest.main()
