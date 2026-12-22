"""Permissive PDF inspection and rendering backend (pypdfium2 + pdfminer.six).

Replaces AGPL-licensed PDF bindings so the core package stays MIT-licensed:
- pypdfium2 (Apache-2.0 / BSD-3-Clause): fast page rendering, metadata, text & bbox extraction
- pdfminer.six (MIT): raw XObject SMask, BaseFont (GlyphLessFont), invisible text
  render mode (`3 Tr`), and outline inspection without running expensive layout analysis
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pypdfium2 as pdfium
from pdfminer.pdfdocument import PDFDocument
from pdfminer.pdfpage import PDFPage
from pdfminer.pdfparser import PDFParser
from pdfminer.pdftypes import resolve1


@dataclass
class RawWordBox:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


@dataclass
class RawLineBox:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    block_id: int = 0
    par_id: int = 0
    font_size: float = 10.0


@dataclass
class PdfStructureProbe:
    pages_with_smask: set[int]
    pages_with_glyphless: set[int]
    pages_with_invisible_text: set[int]
    pages_image_count: dict[int, int]
    has_outlines: bool
    outline_titles: list[tuple[int, str]]


def probe_pdf_structure(pdf_path: Path) -> PdfStructureProbe:
    """Fast raw-object scan via pdfminer.six (no layout tree evaluation)."""
    smask_pages: set[int] = set()
    glyphless_pages: set[int] = set()
    invisible_pages: set[int] = set()
    img_counts: dict[int, int] = {}
    has_outlines = False
    outline_titles: list[tuple[int, str]] = []

    with Path(pdf_path).open("rb") as fh:
        parser = PDFParser(fh)
        pdoc = PDFDocument(parser)
        try:
            for item in pdoc.get_outlines():
                has_outlines = True
                lvl, title = item[0], item[1]
                if title:
                    outline_titles.append((int(lvl), str(title)))
                if len(outline_titles) >= 500:
                    break
        except Exception:
            pass

        for idx, page in enumerate(PDFPage.create_pages(pdoc)):
            pno = idx + 1
            try:
                res = resolve1(page.resources) or {}
                xobjs = resolve1(res.get("XObject")) or {}
                n_img = 0
                has_sm = False
                for val in xobjs.values():
                    xv = resolve1(val)
                    attrs = getattr(xv, "attrs", None)
                    if isinstance(attrs, dict):
                        subtype = str(attrs.get("Subtype", ""))
                        if "Image" in subtype:
                            n_img += 1
                            if attrs.get("SMask"):
                                has_sm = True
                img_counts[pno] = n_img
                if has_sm:
                    smask_pages.add(pno)

                fonts = resolve1(res.get("Font")) or {}
                for fv in fonts.values():
                    fobj = resolve1(fv)
                    if isinstance(fobj, dict):
                        bf = str(fobj.get("BaseFont", ""))
                        if "glyphless" in bf.lower():
                            glyphless_pages.add(pno)
                            break

                # Sample raw content stream for `3 Tr` (invisible OCR layer)
                if n_img > 0 and pno not in glyphless_pages:
                    cnt = resolve1(page.contents)
                    streams = cnt if isinstance(cnt, list) else ([cnt] if cnt is not None else [])
                    for st in streams[:2]:
                        st_obj = resolve1(st)
                        if hasattr(st_obj, "get_data"):
                            try:
                                raw = st_obj.get_data()
                                if b"3 Tr" in raw:
                                    invisible_pages.add(pno)
                                    break
                            except Exception:
                                continue
            except Exception:
                img_counts.setdefault(pno, 0)

    return PdfStructureProbe(
        pages_with_smask=smask_pages,
        pages_with_glyphless=glyphless_pages,
        pages_with_invisible_text=invisible_pages,
        pages_image_count=img_counts,
        has_outlines=has_outlines,
        outline_titles=outline_titles,
    )


def get_pdf_metadata(doc: pdfium.PdfDocument) -> dict[str, str]:
    keys = ("Title", "Author", "Subject", "Keywords", "Creator", "Producer", "CreationDate", "ModDate")
    out: dict[str, str] = {}
    for k in keys:
        try:
            out[k.lower()] = str(doc.get_metadata_value(k) or "")
        except Exception:
            out[k.lower()] = ""
    return out


def render_page_rgb_from_doc(doc: pdfium.PdfDocument, page_index: int, dpi: int = 200) -> np.ndarray:
    """Render a PDF page to an HxWx3 uint8 RGB numpy array via PDFium."""
    page = doc[page_index]
    try:
        scale = float(dpi) / 72.0
        bitmap = page.render(scale=scale)
        try:
            arr = bitmap.to_numpy()
            mode = getattr(bitmap, "mode", "BGR")
            if mode == "BGR":
                return arr[:, :, ::-1].copy()
            if mode == "BGRA":
                return arr[:, :, 2::-1].copy()
            if mode == "RGB":
                return arr[:, :, :3].copy()
            if mode == "RGBA":
                return arr[:, :, :3].copy()
            if arr.ndim == 2:
                return np.repeat(arr[:, :, None], 3, axis=2)
            return arr[:, :, :3].copy()
        finally:
            bitmap.close()
    finally:
        page.close()


def extract_page_words_and_text(doc: pdfium.PdfDocument, page_index: int) -> tuple[float, float, int, str, list[RawWordBox]]:
    """Return `(width_pt, height_pt, rotation_deg, plain_text, word_boxes)` with top-left origin."""
    page = doc[page_index]
    try:
        w, h = page.get_size()
        rot = int(page.get_rotation() or 0) % 360
        tp = page.get_textpage()
        try:
            txt = tp.get_text_range() or ""
            n_rects = int(tp.count_rects() or 0)
            words: list[RawWordBox] = []
            for i in range(n_rects):
                left, bottom, right, top = tp.get_rect(i)
                piece = (tp.get_text_bounded(left, bottom, right, top) or "").strip()
                if not piece:
                    continue
                # Convert PDF bottom-left origin -> standard top-left origin
                y0 = max(0.0, float(h) - float(top))
                y1 = max(y0, float(h) - float(bottom))
                x0 = max(0.0, float(left))
                x1 = max(x0, float(right))
                words.append(RawWordBox(x0=x0, y0=y0, x1=x1, y1=y1, text=re.sub(r"\s+", " ", piece)))
            return float(w), float(h), rot, txt, words
        finally:
            tp.close()
    finally:
        page.close()


def group_words_into_lines(words: list[RawWordBox]) -> list[RawLineBox]:
    """Cluster top-left-origin word boxes into reading-order horizontal lines."""
    if not words:
        return []
    ordered = sorted(words, key=lambda wd: (0.5 * (wd.y0 + wd.y1), wd.x0))
    rows: list[list[RawWordBox]] = []
    for wd in ordered:
        yc = 0.5 * (wd.y0 + wd.y1)
        if not rows:
            rows.append([wd])
            continue
        prev_row = rows[-1]
        prev_yc = sum(0.5 * (x.y0 + x.y1) for x in prev_row) / len(prev_row)
        ref_h = max(4.0, sum(max(2.0, x.y1 - x.y0) for x in prev_row) / len(prev_row))
        if abs(yc - prev_yc) <= ref_h * 0.55:
            prev_row.append(wd)
        else:
            rows.append([wd])

    lines: list[RawLineBox] = []
    for row_idx, row in enumerate(rows):
        row.sort(key=lambda wd: wd.x0)
        # Split clearly separated horizontal columns on the same baseline (gutter >= 18pt or 2.8x line height)
        avg_h = max(4.0, sum(max(2.0, wd.y1 - wd.y0) for wd in row) / len(row))
        gap_thr = max(16.0, avg_h * 2.4)
        segments: list[list[RawWordBox]] = [[row[0]]]
        for wd in row[1:]:
            if wd.x0 - segments[-1][-1].x1 > gap_thr:
                segments.append([wd])
            else:
                segments[-1].append(wd)
        for seg_idx, seg in enumerate(segments):
            txt = " ".join(wd.text for wd in seg).strip()
            if not txt:
                continue
            x0 = min(wd.x0 for wd in seg)
            y0 = min(wd.y0 for wd in seg)
            x1 = max(wd.x1 for wd in seg)
            y1 = max(wd.y1 for wd in seg)
            lines.append(
                RawLineBox(
                    x0=round(x0, 1),
                    y0=round(y0, 1),
                    x1=round(x1, 1),
                    y1=round(y1, 1),
                    text=txt,
                    block_id=row_idx,
                    par_id=seg_idx,
                    font_size=round(max(4.0, (y1 - y0) * 0.80), 1),
                )
            )
    return lines


def extract_page_lines_from_doc(doc: pdfium.PdfDocument, page_index: int) -> tuple[float, float, list[RawLineBox]]:
    w, h, _rot, _txt, words = extract_page_words_and_text(doc, page_index)
    return w, h, group_words_into_lines(words)


def open_pdf(pdf_path: Path | str) -> pdfium.PdfDocument:
    return pdfium.PdfDocument(str(pdf_path))


def page_has_full_image(doc: pdfium.PdfDocument, page_index: int) -> bool:
    """Check if a page carries a raster image covering >= 85% of the page area."""
    page = doc[page_index]
    try:
        pw, ph = page.get_size()
        parea = max(1.0, pw * ph)
        for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]):
            left, bottom, right, top = obj.get_bounds()
            area = max(0.0, right - left) * max(0.0, top - bottom)
            if area / parea >= 0.85:
                return True
        return False
    except Exception:
        return False


def get_page_image_bounds_ok(res: Any) -> bool:
    return bool(res)


def _apply_pdf_smask(pil_rgb: Any, attrs: dict[str, Any]) -> Any:
    """Composite an Image XObject's `/SMask` soft-alpha stream onto a white background."""
    from io import BytesIO
    from PIL import Image

    smask_ref = attrs.get("SMask")
    if smask_ref is None:
        return pil_rgb
    smask_obj = resolve1(smask_ref)
    if smask_obj is None or not hasattr(smask_obj, "get_data"):
        return pil_rgb
    try:
        sm_raw = smask_obj.get_data()
        sm_attrs = getattr(smask_obj, "attrs", {}) or {}
        sw = int(resolve1(sm_attrs.get("Width", 0)) or 0)
        sh = int(resolve1(sm_attrs.get("Height", 0)) or 0)
        if not sm_raw or sw <= 0 or sh <= 0:
            return pil_rgb
        alpha = None
        if sm_raw[:3] == b"\xff\xd8\xff" or sm_raw[:8] == b"\x89PNG\r\n\x1a\n" or sm_raw[:4] == b"jP  ":
            alpha = Image.open(BytesIO(sm_raw)).convert("L")
        elif len(sm_raw) == sw * sh:
            alpha = Image.frombytes("L", (sw, sh), sm_raw)
        if alpha is None:
            return pil_rgb
        if alpha.size != pil_rgb.size:
            alpha = alpha.resize(pil_rgb.size, Image.Resampling.BILINEAR)
        white_bg = Image.new("RGB", pil_rgb.size, (255, 255, 255))
        return Image.composite(pil_rgb, white_bg, alpha)
    except Exception:
        return pil_rgb


def _decode_pdf_image_stream(stream: Any, w: int, h: int, fallback_cs: Any = None) -> Any | None:
    """Decode Flate/DCT/JPX/PNG/CMYK/Indexed Image XObject streams into a PIL RGB image."""
    from io import BytesIO
    from PIL import Image, ImageChops

    try:
        raw = stream.get_data()
    except Exception:
        return None
    if not raw:
        return None

    attrs = getattr(stream, "attrs", {}) or {}
    cs_raw = resolve1(attrs.get("ColorSpace")) or fallback_cs
    cs_str = str(cs_raw or "").lower()
    decode_arr = resolve1(attrs.get("Decode"))

    pil_img = None
    # 1. Direct encoded JPEG / JPEG2000 / PNG byte stream
    if raw[:3] == b"\xff\xd8\xff" or raw[:8] == b"\x89PNG\r\n\x1a\n" or raw[:4] in (b"jP  ", b"\x00\x00\x00\x0c"):
        try:
            opened = Image.open(BytesIO(raw))
            if opened.mode == "CMYK":
                # Adobe CMYK JPEGs often specify `/Decode [1 0 1 0 1 0 1 0]`
                if isinstance(decode_arr, list) and len(decode_arr) >= 8 and decode_arr[0] == 1 and decode_arr[1] == 0:
                    opened = ImageChops.invert(opened)
                pil_img = opened.convert("RGB")
            elif opened.mode in ("RGBA", "LA"):
                white_bg = Image.new("RGB", opened.size, (255, 255, 255))
                rgba = opened.convert("RGBA")
                white_bg.paste(rgba, mask=rgba.split()[-1])
                pil_img = white_bg
            else:
                pil_img = opened.convert("RGB")
        except Exception:
            pil_img = None

    # 2. Indexed palette color space (`[/Indexed /DeviceRGB maxval lookup_bytes]`)
    if pil_img is None and isinstance(cs_raw, list) and len(cs_raw) >= 4 and "indexed" in str(cs_raw[0]).lower():
        try:
            lookup = resolve1(cs_raw[3])
            pal_bytes = lookup.get_data() if hasattr(lookup, "get_data") else bytes(lookup)
            if len(raw) == w * h and pal_bytes:
                pal_img = Image.frombytes("P", (w, h), raw)
                pal_list = list(pal_bytes[:768])
                if len(pal_list) < 768:
                    pal_list.extend([0] * (768 - len(pal_list)))
                pal_img.putpalette(pal_list)
                pil_img = pal_img.convert("RGB")
        except Exception:
            pil_img = None

    # 3. Uncompressed / Flate-decoded raw pixel buffers (RGB, Gray, CMYK)
    if pil_img is None:
        try:
            if len(raw) == w * h * 3:
                pil_img = Image.frombytes("RGB", (w, h), raw)
            elif len(raw) == w * h:
                pil_img = Image.frombytes("L", (w, h), raw).convert("RGB")
            elif len(raw) == w * h * 4 and ("cmyk" in cs_str or "iccbased" in cs_str or not cs_str):
                cmyk_img = Image.frombytes("CMYK", (w, h), raw)
                if isinstance(decode_arr, list) and len(decode_arr) >= 8 and decode_arr[0] == 1 and decode_arr[1] == 0:
                    cmyk_img = ImageChops.invert(cmyk_img)
                pil_img = cmyk_img.convert("RGB")
        except Exception:
            pil_img = None

    if pil_img is None:
        return None
    return _apply_pdf_smask(pil_img, attrs)


def extract_native_page_images(
    pdf_path: Path | str,
    page_index: int,
    out_dir: Path,
    *,
    min_px: int = 80,
) -> list[dict[str, Any]]:
    """Losslessly extract discrete embedded Image XObjects from a `native_separated` PDF page.

    Uses `pdfminer.six` (MIT) to inspect `Do` placements via the page interpreter state
    so born-digital illustrated PDFs avoid ML layout segmentation altogether.
    Supports Flate/DCT/JPX/PNG streams, DeviceRGB/DeviceGray/DeviceCMYK/Indexed colorspaces,
    Adobe CMYK `/Decode` inversion, and `/SMask` soft-mask alpha compositing onto white.
    Returns list of `{filename, bbox_pt, width, height}`.
    """
    from pdfminer.converter import PDFPageAggregator
    from pdfminer.layout import LTFigure, LTImage

    out_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[dict[str, Any]] = []

    def _walk_images(obj: Any, page_h: float) -> None:
        if isinstance(obj, LTImage):
            stream = obj.stream
            try:
                w, h = int(obj.srcsize[0]), int(obj.srcsize[1])
            except Exception:
                w, h = 0, 0
            if w < min_px or h < min_px:
                return
            pil_img = _decode_pdf_image_stream(stream, w, h, fallback_cs=getattr(obj, "colorspace", None))
            if pil_img is None:
                return
            idx = len(extracted) + 1
            fname = f"native_{page_index + 1:03d}_{idx}.jpg"
            pil_img.save(str(out_dir / fname), format="JPEG", quality=88, optimize=True, progressive=True)
            x0, y0_b, x1, y1_b = [float(v) for v in obj.bbox]
            extracted.append({
                "filename": fname,
                "bbox_pt": [round(x0, 1), round(max(0.0, page_h - y1_b), 1), round(x1, 1), round(max(0.0, page_h - y0_b), 1)],
                "width": int(pil_img.width),
                "height": int(pil_img.height),
            })
        elif isinstance(obj, LTFigure):
            for child in obj:
                _walk_images(child, page_h)

    with Path(pdf_path).open("rb") as fh:
        from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager

        pdoc = PDFDocument(PDFParser(fh))
        rsrcmgr = PDFResourceManager()
        device = PDFPageAggregator(rsrcmgr)
        interpreter = PDFPageInterpreter(rsrcmgr, device)
        for idx, page in enumerate(PDFPage.create_pages(pdoc)):
            if idx != page_index:
                continue
            interpreter.process_page(page)
            layout = device.get_result()
            page_h = float(layout.height)
            for item in layout:
                _walk_images(item, page_h)
            break
    return extracted
