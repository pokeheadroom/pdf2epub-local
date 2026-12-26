"""Regression tests for upstream spread splitting, silent subprocesses, cover/colophon hygiene, and foliate-js GUI routes."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from pdf2epub_local.diagnostics import hidden_subprocess_kwargs, install_silent_pytesseract
from pdf2epub_local.gui_server import GuiAppState, start_gui_server
from pdf2epub_local.normalize import SpanishNormalizer
from pdf2epub_local.ocr import LineBox
from pdf2epub_local.pdf_backend import RawWordBox
from pdf2epub_local.spread_split import detect_text_gutter, detect_visual_gutter
from pdf2epub_local.structure import extract_back_cover_blurb, split_cover_title_and_author


class TestSpreadSplitAndSilent(unittest.TestCase):
    def test_detect_visual_gutter_spread_vs_negative_controls(self) -> None:
        # Positive: synthetic 2-page spread with dark binding crease shifted slightly left (x=0.48)
        rng = np.random.default_rng(7)
        spread = np.full((500, 800), 255, dtype=np.uint8)
        for yy in range(60, 440, 18):
            spread[yy:yy + 6, 55:345] = 40
            spread[yy:yy + 6, 425:740] = 40
        spread[40:460, 381:387] = 110  # dark vertical spine crease around 0.48
        res = detect_visual_gutter(spread)
        self.assertTrue(res["has_gutter"])
        self.assertTrue(res["two_sided"])
        self.assertAlmostEqual(res["split_x_frac"], 0.48, delta=0.025)

        # Negative 1: wide bar chart
        chart = np.full((500, 800), 255, dtype=np.uint8)
        for bx in range(40, 760, 40):
            chart[100 + (bx % 120):440, bx:bx + 25] = 60
        chart[438:442, 30:770] = 0
        self.assertFalse(detect_visual_gutter(chart)["has_gutter"])

        # Negative 2: photo texture
        photo = np.clip(120 + rng.normal(0, 30, (500, 800)), 0, 255).astype(np.uint8)
        self.assertFalse(detect_visual_gutter(photo)["has_gutter"])

        # Negative 3: single-page landscape text slide with irregular word spacing crossing center
        slide = np.full((500, 800), 255, dtype=np.uint8)
        for yy in range(70, 420, 22):
            xx = 50 + int(rng.integers(0, 18))
            while xx < 720:
                wl = int(rng.integers(24, 58))
                slide[yy:yy + 8, xx:min(740, xx + wl)] = 35
                xx += wl + int(rng.integers(7, 15))
        self.assertFalse(detect_visual_gutter(slide)["has_gutter"])

    def test_detect_text_gutter_picks_center_inside_wide_gap(self) -> None:
        words = [
            RawWordBox(x0=60, y0=100, x1=180, y1=114, text="LeftColOne"),
            RawWordBox(x0=190, y0=100, x1=320, y1=114, text="LeftColTwo"),
            RawWordBox(x0=60, y0=130, x1=300, y1=144, text="LeftParagraph"),
            RawWordBox(x0=740, y0=100, x1=860, y1=114, text="RightColOne"),
            RawWordBox(x0=870, y0=100, x1=1020, y1=114, text="RightColTwo"),
            RawWordBox(x0=740, y0=130, x1=980, y1=144, text="RightParagraph"),
        ]
        res = detect_text_gutter(words, 1224.0, 792.0)
        self.assertTrue(res["has_gutter"])
        self.assertAlmostEqual(res["split_x_frac"], 0.50, delta=0.005)

        # Negative: continuous wide lines spanning center
        wide = [
            RawWordBox(x0=50, y0=100 + i * 24, x1=1150, y1=114 + i * 24, text="WideLineText")
            for i in range(6)
        ]
        self.assertFalse(detect_text_gutter(wide, 1224.0, 792.0)["has_gutter"])

    def test_cover_authors_above_larger_title(self) -> None:
        lines = [
            LineBox(100, 80, 400, 98, "Daniel Cosío Villegas", font_size=14.0),
            LineBox(120, 102, 380, 120, "Ignacio Bernal", font_size=14.0),
            LineBox(110, 124, 390, 142, "Luis González", font_size=14.0),
            LineBox(90, 220, 410, 256, "Historia mínima", font_size=30.0),
            LineBox(120, 260, 380, 296, "de México", font_size=30.0),
        ]
        title, authors = split_cover_title_and_author(lines, 616.0)
        self.assertEqual(title, "Historia mínima de México")
        self.assertEqual(authors, ["Daniel Cosío Villegas", "Ignacio Bernal", "Luis González"])

        # Logo monogram ('E' with huge font size) must not poison max_sz, and title fragments above title must not become authors
        poster_lines = [
            LineBox(100, 120, 320, 140, "MANUAL DE", font_size=14.0),
            LineBox(90, 150, 380, 190, "PERIODISMO CIUDADANO", font_size=28.0),
            LineBox(90, 200, 380, 222, "Y COMBATE A LAS", font_size=14.0),
            LineBox(40, 480, 120, 560, "E", font_size=55.0),
        ]
        pt, pa = split_cover_title_and_author(poster_lines, 792.0)
        self.assertEqual(pa, [])
        self.assertIn("PERIODISMO CIUDADANO", pt)

    def test_back_cover_blurb_rejects_printer_colophon(self) -> None:
        norm = SpanishNormalizer(enable_symspell=False)
        lines = [
            LineBox(60, 200, 340, 214, "Se terminó de imprimir esta tercera", conf=95.0),
            LineBox(60, 218, 340, 232, "reimpresión el 14 de abril de 1977 en", conf=95.0),
            LineBox(60, 236, 340, 250, "los talleres de Imprenta Madero, S. A.,", conf=95.0),
            LineBox(60, 254, 340, 268, "50 000 ejemplares. Cuidaron de la edición", conf=95.0),
            LineBox(60, 272, 340, 286, "Alberto Dallal y Francisco Muñoz.", conf=95.0),
        ]
        self.assertEqual(extract_back_cover_blurb(lines, 400.0, 600.0, norm), "")

    def test_normalize_bridges_ocr_speck_across_hyphen(self) -> None:
        norm = SpanishNormalizer(enable_symspell=False)
        self.assertEqual(norm.normalize_line("solu- '' ciones"), "soluciones")
        self.assertEqual(norm.normalize_line("los ge-. nerales"), "los generales")
        self.assertEqual(norm.normalize_line("de cul-: tivos"), "de cultivos")

    def test_hidden_subprocess_kwargs_and_pytesseract(self) -> None:
        kw = hidden_subprocess_kwargs()
        if sys.platform == "win32":
            self.assertTrue(int(kw.get("creationflags", 0)) & subprocess.CREATE_NO_WINDOW)
            install_silent_pytesseract()
            import pytesseract

            pt_kw = pytesseract.pytesseract.subprocess_args(include_stdout=True)
            self.assertTrue(int(pt_kw.get("creationflags", 0)) & subprocess.CREATE_NO_WINDOW)
        else:
            self.assertEqual(kw, {})

    def test_gui_server_serves_foliate_and_blocks_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ep = root / "sample.epub"
            with zipfile.ZipFile(ep, "w") as z:
                z.writestr("mimetype", "application/epub+zip")
            pdf = root / "sample.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            rep = root / "sample.report.json"
            rep.write_text(json.dumps({"offset_pdf_minus_printed": 2}), encoding="utf-8")

            st = GuiAppState(output_dir=root)
            job = st.register_existing_result(str(pdf), str(ep), str(root), str(rep))
            srv, port = start_gui_server(st, port=0)
            base = f"http://127.0.0.1:{port}"
            try:
                for p, want_ct in (
                    ("/static/epub_reader.js", "text/javascript"),
                    ("/static/vendor/foliate-js/view.js", "text/javascript"),
                    ("/static/vendor/foliate-js/vendor/zip.js", "text/javascript"),
                    (f"/api/inspect/epub-meta?job_id={job.job_id}&token={st.token}", "application/json"),
                    (f"/api/inspect/epub-file?job_id={job.job_id}&token={st.token}", "application/epub+zip"),
                ):
                    with urllib.request.urlopen(base + p, timeout=5) as r:
                        self.assertIn(want_ct, r.headers.get("Content-Type", ""))
                        self.assertGreater(len(r.read()), 0)
                for bad in ("/static/../__init__.py", "/static/vendor/../../__init__.py"):
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(base + bad, timeout=5)
                    self.assertIn(ctx.exception.code, (400, 404))
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
