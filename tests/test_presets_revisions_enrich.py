"""Unit tests for presets, review-export/apply-revisions, genre dicts, and metadata enrichment."""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from click.testing import CliRunner
from PIL import Image, ImageDraw

from pdf2epub_local.cli import main
from pdf2epub_local.forensics import inspect_pdf
from pdf2epub_local.image_folder import assemble_images_to_pdf
from pdf2epub_local.metadata_enrich import BookMetadataRecord, enrich_epub_metadata
from pdf2epub_local.presets import PRESET_NAMES, get_preset, resolve_preset_options
from pdf2epub_local.revisions import (
    apply_revisions_to_epub,
    export_review_flags,
    load_genre_dictionary,
)


def _build_minimal_epub(path: Path) -> None:
    opf = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:12345678-1234-5678-1234-567812345678</dc:identifier>
    <dc:title>Draft_scan</dc:title>
    <dc:language>es</dc:language>
  </metadata>
  <manifest>
    <item id="ch1" href="ch_001.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="ch1"/>
  </spine>
</package>"""
    ch1 = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><title>Capítulo 1</title></head>
<body>
  <p>El moyimiento del EZLN en Chiapas y las xOrmas organizativas del neozapatismo.</p>
</body>
</html>"""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("OEBPS/content.opf", opf.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/ch_001.xhtml", ch1.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)


class TestPresetsRevisionsAndEnrich(unittest.TestCase):
    def test_presets_and_override_precedence(self) -> None:
        self.assertIn("auto", PRESET_NAMES)
        self.assertIn("scanned-no-ocr", PRESET_NAMES)
        self.assertIn("photographed-pages", PRESET_NAMES)
        self.assertIn("born-digital", PRESET_NAMES)

        p = get_preset("photographed-pages")
        self.assertTrue(p.no_covers)
        self.assertFalse(p.photo_bleed_clip)
        self.assertEqual(p.bleed_strength, "soft")
        self.assertEqual(p.mode, "reflow")

        merged = resolve_preset_options("photographed-pages", {"dpi": 300, "no_covers": False, "mode": None})
        self.assertEqual(merged["dpi"], 300)
        self.assertFalse(merged["no_covers"])
        self.assertEqual(merged["mode"], "reflow")

    def test_review_export_apply_revisions_and_genre_dict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            epub = root / "sample.epub"
            flags_path = root / "review_flags.json"
            revised = root / "revised.epub"
            dict_dir = root / "dicts"
            _build_minimal_epub(epub)

            exported = export_review_flags(epub, flags_path, genre_tags=["historia_mexico"], dict_dir=dict_dir)
            tokens = {f["token"]: f for f in exported["flags"]}
            self.assertIn("moyimiento", tokens)
            self.assertIn("xOrmas", tokens)
            self.assertIn("EZLN", tokens)
            self.assertEqual(tokens["xOrmas"]["category"], "mixed_case_artifact")
            self.assertTrue(tokens["EZLN"]["estimated_real_word"])

            # Simulate an external LLM/agent resolving the flags
            for f in exported["flags"]:
                if f["token"] == "moyimiento":
                    f["resolution"] = {"action": "replace", "replacement": "movimiento", "add_to_genre_dict": ""}
                elif f["token"] == "xOrmas":
                    f["resolution"] = {"action": "replace", "replacement": "formas", "add_to_genre_dict": ""}
                elif f["token"] in ("EZLN", "neozapatismo"):
                    f["resolution"] = {"action": "keep_and_learn", "replacement": "", "add_to_genre_dict": "historia_mexico"}
            flags_path.write_text(json.dumps(exported, ensure_ascii=False, indent=2), encoding="utf-8")

            res = apply_revisions_to_epub(epub, flags_path, revised, dict_dir=dict_dir, default_genre="historia_mexico")
            self.assertEqual(res["applied_replacements"], 2)
            self.assertIn("historia_mexico.json", res["updated_genre_dictionaries"])

            with zipfile.ZipFile(revised, "r") as zf:
                self.assertEqual(zf.namelist()[0], "mimetype")
                html = zf.read("OEBPS/ch_001.xhtml").decode("utf-8")
                self.assertIn("movimiento", html)
                self.assertIn("formas", html)
                self.assertNotIn("moyimiento", html)

            # Verify learned terms are recognized on subsequent runs
            learned = load_genre_dictionary(["historia_mexico"], dict_dir=dict_dir)
            self.assertIn("ezln", learned)
            recheck = export_review_flags(revised, genre_tags=["historia_mexico"], dict_dir=dict_dir)
            self.assertNotIn("EZLN", {f["token"] for f in recheck["flags"]})

    def test_enrich_existing_epub_metadata_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            epub = root / "existing.epub"
            out = root / "enriched.epub"
            _build_minimal_epub(epub)

            rec = BookMetadataRecord(
                title="EZLN: análisis marxista de una lucha",
                authors=["Rubén Rivera Álvarez"],
                isbn="9786070000001",
                publisher="Centro Marx",
                description="Análisis histórico y político del movimiento neozapatista en Chiapas.",
                subjects=["Historia de México", "Marxismo"],
                cover_url=None,
                source="test_fixture",
            )
            res = enrich_epub_metadata(epub, out, metadata=rec, fetch_cover=False, overwrite_existing=True)
            self.assertTrue(res["enriched"])
            self.assertIn("title", res["updated_fields"])
            self.assertIn("description", res["updated_fields"])

            with zipfile.ZipFile(out, "r") as zf:
                opf = zf.read("OEBPS/content.opf").decode("utf-8")
                self.assertIn("EZLN: análisis marxista de una lucha", opf)
                self.assertIn("Rubén Rivera Álvarez", opf)
                self.assertIn("Historia de México", opf)
                self.assertIn("urn:isbn:9786070000001", opf)

    def test_forensics_no_covers_flag_and_cli_presets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = []
            for i in range(3):
                p = root / f"p{i+1}.jpg"
                im = Image.new("RGB", (600, 900), (242, 240, 235))
                draw = ImageDraw.Draw(im)
                for y in range(100, 750, 35):
                    draw.rectangle([70, y, 530, y + 12], fill=(20, 20, 20))
                im.save(p, format="JPEG", quality=90)
                imgs.append(p)
            pdf = root / "nocover.pdf"
            assemble_images_to_pdf(imgs, pdf, dpi=200)
            f = inspect_pdf(pdf, sample_metrics_all=True, no_covers=True)
            self.assertEqual([pg.role for pg in f.pages], ["body_1col", "body_1col", "body_1col"])

        runner = CliRunner()
        r = runner.invoke(main, ["presets"])
        self.assertEqual(r.exit_code, 0)
        self.assertIn("photographed-pages", r.output)


    def test_recurring_entity_registry_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            epub = root / "hist.epub"
            flags_path = root / "flags.json"
            revised = root / "revised.epub"
            dict_dir = root / "dicts"
            _build_minimal_epub(epub)
            # Inject recurring org + historical figure OCR aliases
            with zipfile.ZipFile(epub, "r") as zin:
                items = {n: zin.read(n) for n in zin.namelist()}
            items["OEBPS/ch_001.xhtml"] = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                "<p>El gzLn y el EZLN fueron analizados por LeBor y EZLN en Chiapas.</p>"
                "</body></html>"
            ).encode("utf-8")
            with zipfile.ZipFile(epub, "w") as zout:
                zout.writestr("mimetype", items["mimetype"], compress_type=zipfile.ZIP_STORED)
                for k, v in items.items():
                    if k != "mimetype":
                        zout.writestr(k, v, compress_type=zipfile.ZIP_DEFLATED)

            exported = export_review_flags(epub, flags_path, genre_tags=["historia_mexico"], dict_dir=dict_dir)
            self.assertGreaterEqual(exported["recurring_entity_count"], 1)
            exported["entity_registry"] = [
                {"canonical": "EZLN", "entity_type": "organization", "aliases": ["gzLn"], "no_translate": True},
                {"canonical": "LeBot", "entity_type": "historical_figure", "aliases": ["LeBor"], "no_translate": True},
            ]
            flags_path.write_text(json.dumps(exported, ensure_ascii=False, indent=2), encoding="utf-8")

            res = apply_revisions_to_epub(epub, flags_path, revised, dict_dir=dict_dir, default_genre="historia_mexico")
            self.assertEqual(res["applied_entity_normalizations"], 2)
            with zipfile.ZipFile(revised, "r") as zf:
                body = zf.read("OEBPS/ch_001.xhtml").decode("utf-8")
                self.assertIn("LeBot", body)
                self.assertNotIn("LeBor", body)
                self.assertNotIn("gzLn", body)


    def test_sensitivity_profiles_and_cli_default(self) -> None:
        from pdf2epub_local.revisions import SENSITIVITY_PROFILES

        self.assertIn("balanced", SENSITIVITY_PROFILES)
        self.assertIn("strict", SENSITIVITY_PROFILES)
        self.assertIn("relaxed", SENSITIVITY_PROFILES)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            epub = root / "sens.epub"
            _build_minimal_epub(epub)
            strict_res = export_review_flags(epub, sensitivity="strict", dict_dir=root / "d")
            bal_res = export_review_flags(epub, sensitivity="balanced", dict_dir=root / "d")
            rel_res = export_review_flags(epub, sensitivity="relaxed", dict_dir=root / "d")

            self.assertEqual(bal_res["sensitivity"], "balanced")
            self.assertGreaterEqual(strict_res["total_flags"], bal_res["total_flags"])
            self.assertGreaterEqual(bal_res["total_flags"], rel_res["total_flags"])

            # CLI default sensitivity should be balanced
            runner = CliRunner()
            out_json = root / "cli_flags.json"
            r = runner.invoke(main, ["review-export", str(epub), "-o", str(out_json)])
            self.assertEqual(r.exit_code, 0, r.output)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["sensitivity"], "balanced")
            self.assertFalse(payload["verify_entities"])

    def test_verify_entities_via_wikidata_mocked(self) -> None:
        from unittest.mock import patch
        from pdf2epub_local.revisions import verify_entities_via_wikidata

        fake_hits = {
            "Yvon Le Bot": {
                "authority": "wikidata",
                "authority_id": "wikidata:Q3574120",
                "label": "Yvon Le Bot",
                "description": "sociólogo francés",
                "concepturi": "http://www.wikidata.org/entity/Q3574120",
                "aliases": [],
                "candidates": [{"authority_id": "wikidata:Q3574120", "label": "Yvon Le Bot", "description": "sociólogo francés"}],
                "verified": True,
            },
            "EZLN": {
                "authority": "wikidata",
                "authority_id": "wikidata:Q188590",
                "label": "Ejército Zapatista de Liberación Nacional",
                "description": "grupo guerrillero mexicano",
                "concepturi": "http://www.wikidata.org/entity/Q188590",
                "aliases": [],
                "candidates": [
                    {"authority_id": "wikidata:Q188590", "label": "Ejército Zapatista de Liberación Nacional", "description": "grupo guerrillero mexicano"},
                    {"authority_id": "wikidata:Q999999", "label": "EZLN alt", "description": "disambiguation"},
                ],
                "verified": True,
            },
        }

        def _fake_lookup(name: str, *, language: str = "es", timeout: float = 8.0):
            return fake_hits.get(name)

        entities = [
            {"canonical": "Yvon Le Bot", "entity_type": "historical_figure", "recurrence_count": 4, "no_translate": True},
            {"canonical": "EZLN", "entity_type": "organization", "recurrence_count": 26, "no_translate": True},
            {"canonical": "UnknownOcrToken", "entity_type": "historical_figure", "recurrence_count": 2, "no_translate": True},
        ]
        with patch("pdf2epub_local.revisions.verify_entity_wikidata", side_effect=_fake_lookup):
            out = verify_entities_via_wikidata(entities, language="es", delay_s=0.0)

        self.assertTrue(out[0]["verified"])
        self.assertEqual(out[0]["authority_id"], "wikidata:Q3574120")
        self.assertEqual(out[0]["notes"], "sociólogo francés")
        self.assertTrue(out[1]["verified"])
        self.assertEqual(len(out[1]["authority_candidates"]), 2)
        self.assertNotIn("verified", out[2])

    def test_gui_image_folder_and_presets_endpoints(self) -> None:
        import inspect
        import urllib.request
        from pdf2epub_local.gui_server import GuiAppState, start_gui_server
        from pdf2epub_local.image_folder import convert_image_folder_to_epub

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "book_photos"
            img_dir.mkdir()
            for i in range(2):
                im = Image.new("RGB", (400, 600), (245, 243, 238))
                im.save(img_dir / f"page_{i+1:02d}.jpg", format="JPEG")

            state = GuiAppState(output_dir=root / "out", toolset_dir=root / "tools")
            srv, port = start_gui_server(state, port=0)
            try:
                base = f"http://127.0.0.1:{port}"
                hdr = {"X-PDF2EPUB-Token": state.token, "Content-Type": "application/json"}

                # Check HTML exposes + Add Image Folder, Preset selector, Engine (glm-ocr), No Covers, recommendation prompt, setup/update modal, icon, and v2.1.0 badge
                html_txt = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
                self.assertIn("Add Image Folder", html_txt)
                self.assertIn("opt-preset", html_txt)
                self.assertIn("opt-engine", html_txt)
                self.assertIn("glm-ocr", html_txt)
                self.assertIn("vlm-rec-banner", html_txt)
                self.assertIn("vlm-rec-modal", html_txt)
                self.assertIn("btn-setup-updates", html_txt)
                self.assertIn("update-modal", html_txt)
                self.assertIn("opt-no-covers", html_txt)
                self.assertIn("/favicon.svg", html_txt)
                from pdf2epub_local import __version__ as _cur_ver
                self.assertIn(f"v{_cur_ver}", html_txt)

                # GET /favicon.svg preserved
                fav = urllib.request.urlopen(f"{base}/favicon.svg")
                self.assertEqual(fav.status, 200)

                # GET /api/presets
                req = urllib.request.Request(f"{base}/api/presets", headers={"X-PDF2EPUB-Token": state.token})
                presets_data = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
                by_name = {p["name"]: p for p in presets_data["presets"]}
                self.assertIn("photographed-pages", by_name)
                self.assertIn("scanned-no-ocr", by_name)
                self.assertEqual(by_name["photographed-pages"]["bleed_strength"], "soft")
                self.assertFalse(by_name["photographed-pages"]["photo_bleed_clip"])
                self.assertTrue(by_name["photographed-pages"]["no_covers"])

                # Guard against kwarg drift with convert_image_folder_to_epub()
                sig = inspect.signature(convert_image_folder_to_epub)
                for expected_kw in ("preprocess_photos", "skip_blank_pages", "bleed_strength", "do_dewarp", "no_covers", "photo_bleed_clip"):
                    self.assertIn(expected_kw, sig.parameters)

                # POST /api/queue/add-image-folder
                body = json.dumps({"folder": str(img_dir), "recursive": False}).encode("utf-8")
                req = urllib.request.Request(f"{base}/api/queue/add-image-folder", data=body, headers=hdr, method="POST")
                added_data = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
                self.assertEqual(len(added_data["added"]), 1)
                self.assertEqual(added_data["added"][0]["input_kind"], "image_folder")
                self.assertEqual(added_data["added"][0]["n_pages"], 2)

                # Smart add_folder() fallback on image-only directory
                state.clear_queue()
                req = urllib.request.Request(
                    f"{base}/api/queue/add-folder",
                    data=json.dumps({"folder": str(img_dir), "recursive": False}).encode("utf-8"),
                    headers=hdr,
                    method="POST",
                )
                fb_data = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
                self.assertEqual(len(fb_data["added"]), 1)
                self.assertEqual(fb_data["added"][0]["input_kind"], "image_folder")

                # GET /api/state exposes input_kind, vlm_status, and vlm_recommendation
                req = urllib.request.Request(f"{base}/api/state", headers={"X-PDF2EPUB-Token": state.token})
                st_data = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
                self.assertIn("vlm_status", st_data)
                self.assertEqual(st_data["jobs"][0]["input_kind"], "image_folder")
                self.assertFalse(st_data["jobs"][0]["has_inspect_pdf"])
                self.assertTrue(st_data["jobs"][0]["vlm_recommendation"]["recommended"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_v102_duplicate_fn_ids_and_titlecase_headers_and_ocr_score(self) -> None:
        from pdf2epub_local.layout import CleanParagraph, clean_pages_and_infer_offset
        from pdf2epub_local.normalize import SpanishNormalizer
        from pdf2epub_local.ocr import LineBox, PageTextResult, _score_quality
        from pdf2epub_local.pipeline import _render_paragraphs_html

        # 1. Duplicate OCR'd footnote numbers on the same page produce strictly unique IDs
        paras = [CleanParagraph(text="Texto de ejemplo 2.", kind="p", pdf_page=29, printed_page=23)]
        fns = [
            CleanParagraph(text="Primera nota.", kind="footnote", pdf_page=29, printed_page=23, footnote_num="2"),
            CleanParagraph(text="Segunda nota.", kind="footnote", pdf_page=29, printed_page=23, footnote_num="2"),
        ]
        html_out, _n_links = _render_paragraphs_html(paras, fns)
        self.assertIn('id="fn-29-2"', html_out)
        self.assertIn('id="fn-29-2-2"', html_out)

        # 2. Title-Case running header `Introducción 5` strips cleanly and emits printed_page=5
        norm = SpanishNormalizer()
        pages = {}
        for i in range(1, 8):
            pages[i + 6] = PageTextResult(
                pdf_page=i + 6, width=400.0, height=600.0, source="tesseract_bgnorm",
                score_selected=0.9, score_embedded=0.0, score_tesseract=0.9,
                deskew_angle=0.0, rotated_cw=0,
                lines=[
                    LineBox(x0=20, y0=18, x1=380, y1=34, text=f"Introducción {i}", conf=95.0, font_size=10.0),
                    LineBox(x0=20, y0=90, x1=380, y1=110, text="Párrafo de prueba en español.", conf=95.0, font_size=12.0),
                ],
            )
        cleaned, off = clean_pages_and_infer_offset(pages, norm, is_two_col_book=False)
        self.assertEqual(off, 6)
        p5 = [cp for cp in cleaned if cp.pdf_page == 11][0]
        self.assertEqual(p5.printed_page, 5)
        self.assertTrue(all("Introducción 5" not in p.text for p in p5.body_paragraphs))

        # 3. Artifact-aware OCR scorer penalizes garbled mid-word punctuation/digits sharply
        clean_txt = "Un estallido social de magnitudes incontrolables y organizaciones sociales en Chiapas."
        garbled_txt = "Un estallido social de magnisudes SNtrola9:es y ogax:izaciones solares en Criajas."
        self.assertGreater(_score_quality(clean_txt, norm), _score_quality(garbled_txt, norm) + 0.15)
        from pdf2epub_local.recovery import should_escalate_hybrid_page
        garbled_lines = [LineBox(x0=10, y0=10, x1=300, y1=30, text=garbled_txt, conf=92.0)]
        self.assertTrue(should_escalate_hybrid_page(garbled_lines, norm))


if __name__ == "__main__":
    unittest.main()
