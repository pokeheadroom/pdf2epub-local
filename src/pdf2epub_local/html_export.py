"""Editorial Standalone HTML and Fixed-Layout EPUB3 (`pre-paginated`) exporters.

Built purely on permissive libraries (`pypdfium2` Apache-2.0/BSD + Pillow MIT-CMU) — zero GPL.
Preserves 100% of a designed magazine/manual/textbook's visual layout (exact typography, colors,
badges, tables, diagrams, sidebars, posters) alongside an aligned transparent PDFium text layer
so every page remains searchable, selectable, copyable, Ctrl+F-able, screen-reader friendly,
and link-clickable.
"""

from __future__ import annotations

import base64
import html as html_mod
import io
import json
import time
from pathlib import Path
from typing import Any

from PIL import Image

from .diagnostics import record_pipeline_error
from .epub_builder import BookMetadata, EpubAsset, EpubChapter, write_epub3
from .pdf_backend import (
    extract_page_links,
    extract_page_words_and_text,
    extract_pdf_bookmarks,
    get_pdf_metadata,
    open_pdf,
    render_page_rgb_from_doc,
)
from .validator import validate_epub

_FXL_EDITORIAL_CSS = """\
@page { margin: 0; }
html, body {
  margin: 0;
  padding: 0;
  width: 100%;
  height: 100%;
  overflow: hidden;
  background: #ffffff;
}
.fxl-stage {
  position: relative;
  width: 100%;
  height: 100%;
  overflow: hidden;
}
.fxl-bg {
  position: absolute;
  left: 0;
  top: 0;
  width: 100%;
  height: 100%;
  display: block;
  user-select: none;
  -webkit-user-select: none;
  pointer-events: none;
}
.fxl-text-layer {
  position: absolute;
  left: 0;
  top: 0;
  width: 100%;
  height: 100%;
  z-index: 2;
  overflow: hidden;
}
.fxl-w {
  position: absolute;
  color: transparent;
  line-height: 1;
  white-space: pre;
  transform-origin: left top;
  user-select: text;
  -webkit-user-select: text;
  cursor: text;
}
.fxl-w::selection {
  background: rgba(45, 102, 194, 0.28);
  color: transparent;
}
.fxl-link {
  position: absolute;
  z-index: 3;
  display: block;
  background: transparent;
}
.fxl-link:hover {
  background: rgba(45, 102, 194, 0.12);
  outline: 1px solid rgba(45, 102, 194, 0.45);
}
"""


def _esc(s: str) -> str:
    return html_mod.escape(s or "", quote=True)


def _render_page_jpeg_bytes(doc: Any, page_index: int, dpi: int, quality: int = 86) -> tuple[bytes, int, int]:
    rgb = render_page_rgb_from_doc(doc, page_index, dpi=dpi)
    im = Image.fromarray(rgb)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True, progressive=True)
    return buf.getvalue(), im.width, im.height


def _build_text_and_link_spans(
    words: list[Any],
    links: list[dict[str, Any]],
    pw_pt: float,
    ph_pt: float,
    vp_h: int,
    *,
    is_epub: bool = False,
) -> str:
    parts: list[str] = []
    inv_w = 100.0 / max(1.0, pw_pt)
    inv_h = 100.0 / max(1.0, ph_pt)
    for wd in words:
        t = (wd.text or "").strip()
        if not t:
            continue
        left_p = max(0.0, min(99.5, float(wd.x0) * inv_w))
        top_p = max(0.0, min(99.5, float(wd.y0) * inv_h))
        w_p = max(0.2, min(100.0 - left_p, float(wd.x1 - wd.x0) * inv_w))
        h_pt = max(4.0, float(wd.y1 - wd.y0))
        h_p = max(0.3, float(h_pt) * inv_h)
        # Approximate font size relative to viewport height (or container height in standalone HTML)
        fs_val = f"{max(6.0, round(h_pt * vp_h / max(1.0, ph_pt) * 0.90, 1))}px" if is_epub else f"{max(0.4, round(h_p * 0.88, 3))}cqh"
        parts.append(
            f'<span class="fxl-w" style="left:{left_p:.3f}%;top:{top_p:.3f}%;'
            f'width:{w_p:.3f}%;height:{h_p:.3f}%;font-size:{fs_val};">{_esc(t)}</span>'
        )
    for lk in links:
        bbox = lk.get("bbox_pt") or lk.get("rect")
        if not bbox or len(bbox) != 4:
            continue
        lx0, ly0, lx1, ly1 = [float(v) for v in bbox]
        left_p = max(0.0, min(99.5, lx0 * inv_w))
        top_p = max(0.0, min(99.5, ly0 * inv_h))
        w_p = max(0.4, min(100.0 - left_p, (lx1 - lx0) * inv_w))
        h_p = max(0.4, min(100.0 - top_p, (ly1 - ly0) * inv_h))
        uri = str(lk.get("uri") or "").strip()
        dest = lk.get("dest_page")
        if uri and uri.lower().startswith(("http://", "https://", "mailto:")):
            ext_attrs = "" if is_epub else ' target="_blank" rel="noopener"'
            parts.append(
                f'<a class="fxl-link" href="{_esc(uri)}"{ext_attrs} '
                f'aria-label="{_esc(uri)}" style="left:{left_p:.3f}%;top:{top_p:.3f}%;'
                f'width:{w_p:.3f}%;height:{h_p:.3f}%;"></a>'
            )
        elif dest is not None:
            href = f"page_{int(dest):04d}.xhtml" if is_epub else f"#page-{int(dest)}"
            parts.append(
                f'<a class="fxl-link" href="{_esc(href)}" aria-label="Página {int(dest)}" '
                f'style="left:{left_p:.3f}%;top:{top_p:.3f}%;width:{w_p:.3f}%;height:{h_p:.3f}%;"></a>'
            )
    return "".join(parts)


def _resolve_toc_items(doc: Any, n: int) -> list[dict[str, Any]]:
    """Return bookmark TOC entries, falling back to printed `TOC`/`ÍNDICE` pages when absent."""
    bookmarks = extract_pdf_bookmarks(doc)
    if bookmarks:
        return [
            {"level": int(lvl), "title": str(t).strip(), "page": int(pg)}
            for lvl, t, pg in bookmarks
            if 1 <= int(pg) <= n and str(t).strip()
        ]
    try:
        import re as _re
        from .normalize import SpanishNormalizer
        from .ocr import extract_embedded_lines
        from .structure import TOC_HEAD_MULTILANG_RE, is_alphabetical_name_index_page, parse_printed_toc

        toc_pages_info: list[tuple[int, list[Any], float]] = []
        toc_heights: dict[int, float] = {}
        in_toc = False
        for idx in range(min(n, 20)):
            pno = idx + 1
            pw, ph, lines = extract_embedded_lines(doc, idx)
            if not lines:
                in_toc = False
                continue
            txt = "\n".join(ln.text for ln in lines)
            has_head = bool(TOC_HEAD_MULTILANG_RE.search(txt[:320])) and not is_alphabetical_name_index_page(txt)
            pag_hits = len(_re.findall(r"(?:/\s*)?p[aá]g\.?\s*\d{1,4}\b", txt, _re.I))
            dotted_hits = len(_re.findall(r"[.·…]{3,}\s*\d{1,4}\b", txt))
            if has_head or (in_toc and (pag_hits >= 3 or dotted_hits >= 3) and not is_alphabetical_name_index_page(txt)):
                toc_pages_info.append((pno, lines, pw))
                toc_heights[pno] = ph
                in_toc = True
            else:
                in_toc = False
        if not toc_pages_info:
            return []
        norm = SpanishNormalizer(enable_symspell=False)
        parsed = parse_printed_toc(toc_pages_info, norm, offset=0, page_heights_by_page=toc_heights)
        items: list[dict[str, Any]] = []
        for ent in parsed:
            pg_raw = int(getattr(ent, "pdf_page", None) or getattr(ent, "printed_page", 0) or 0)
            title_t = str(getattr(ent, "title", "") or "").strip()
            if 1 <= pg_raw <= n and title_t:
                lvl = max(1, min(3, int(getattr(ent, "level", 1) or 1)))
                items.append({"level": lvl, "title": title_t, "page": pg_raw})
        return items
    except Exception as exc:
        record_pipeline_error("html_export", "printed_toc_fallback_failed", exc, level="warn")
        return []


def export_designed_html(
    pdf_path: Path | str,
    out_html: Path | str,
    *,
    dpi: int = 150,
    jpeg_quality: int = 86,
    single_file: bool = False,
    title: str | None = None,
) -> dict[str, Any]:
    """Export a designed PDF to a self-contained offline HTML viewer with selectable text & links.

    When `single_file=False` (default), writes `<out_html>` plus `<stem>_pages/page_0001.jpg`.
    When `single_file=True`, embeds every page JPEG as a base64 data URI inside one HTML file.
    """
    t0 = time.time()
    src = Path(pdf_path)
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    pages_dir = out.parent / f"{out.stem}_pages"
    if not single_file:
        pages_dir.mkdir(parents=True, exist_ok=True)

    doc = open_pdf(src)
    try:
        n = len(doc)
        pdf_meta = get_pdf_metadata(doc)
        doc_title = (title or pdf_meta.get("title") or src.stem).strip()
        toc_items = _resolve_toc_items(doc, n)

        page_sections: list[str] = []
        total_bytes = 0
        total_words = 0

        for idx in range(n):
            pno = idx + 1
            img_bytes, iw, ih = _render_page_jpeg_bytes(doc, idx, dpi=dpi, quality=jpeg_quality)
            total_bytes += len(img_bytes)
            if single_file:
                b64 = base64.b64encode(img_bytes).decode("ascii")
                img_src = f"data:image/jpeg;base64,{b64}"
            else:
                fname = f"page_{pno:04d}.jpg"
                (pages_dir / fname).write_bytes(img_bytes)
                img_src = f"{pages_dir.name}/{fname}"

            pw_pt, ph_pt, _rot, _txt, words = extract_page_words_and_text(doc, idx)
            total_words += len(words)
            try:
                links = extract_page_links(doc, idx)
            except Exception:
                links = []
            overlay = _build_text_and_link_spans(words, links, pw_pt, ph_pt, ih, is_epub=False)
            ratio = f"{pw_pt:.2f} / {ph_pt:.2f}"
            page_sections.append(
                f'<section class="sheet" id="page-{pno}" data-page="{pno}" style="aspect-ratio:{ratio};">'
                f'<img class="bg" src="{_esc(img_src)}" alt="Página {pno}" loading="lazy"/>'
                f'<div class="text-layer">{overlay}</div>'
                f'<span class="pg-badge" aria-hidden="true">{pno}</span>'
                f'</section>'
            )

        toc_json = json.dumps(toc_items, ensure_ascii=False).replace("</", "<\\/")
        html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{_esc(doc_title)}</title>
<style>
:root {{
  --bg: #1e2128;
  --bar: #15181e;
  --fg: #e5e7eb;
  --muted: #9ca3af;
  --accent: #3b82f6;
  --border: #2e3340;
  --page-w: 840px;
}}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; background: var(--bg); color: var(--fg); font-family: system-ui, -apple-system, "Segoe UI", Arial, sans-serif; }}
header.toolbar {{
  position: sticky; top: 0; z-index: 40;
  display: flex; align-items: center; gap: 10px;
  padding: 8px 14px; background: var(--bar); border-bottom: 1px solid var(--border);
  flex-wrap: wrap;
}}
header.toolbar .title {{ font-weight: 600; font-size: 14px; margin-right: auto; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 42vw; }}
header.toolbar button, header.toolbar input {{
  background: #252a34; color: var(--fg); border: 1px solid var(--border);
  border-radius: 6px; padding: 4px 10px; font-size: 13px; cursor: pointer;
}}
header.toolbar button:hover {{ border-color: var(--accent); }}
header.toolbar input#pgInput {{ width: 58px; text-align: center; cursor: text; }}
.layout {{ display: flex; min-height: calc(100vh - 46px); }}
aside.toc {{
  width: 260px; flex-shrink: 0; background: #191c22; border-right: 1px solid var(--border);
  padding: 12px; overflow-y: auto; max-height: calc(100vh - 46px); position: sticky; top: 46px;
}}
aside.toc.hidden {{ display: none; }}
aside.toc h2 {{ margin: 0 0 8px 0; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
aside.toc a {{
  display: block; color: var(--fg); text-decoration: none; font-size: 13px;
  padding: 4px 6px; border-radius: 4px; line-height: 1.35;
}}
aside.toc a:hover {{ background: #262c38; color: #ffffff; }}
aside.toc a.lvl-2 {{ padding-left: 16px; color: #cbd5e1; }}
aside.toc a.lvl-3 {{ padding-left: 28px; color: #94a3b8; font-size: 12px; }}
main.pages {{
  flex: 1; padding: 20px; display: flex; flex-direction: column; align-items: center; gap: 22px;
}}
main.pages.spread {{
  flex-direction: row; flex-wrap: wrap; justify-content: center; align-items: flex-start; gap: 12px;
}}
section.sheet {{
  position: relative; width: min(var(--page-w), 94vw); container-type: size;
  background: #ffffff; box-shadow: 0 8px 28px rgba(0,0,0,0.45); border-radius: 2px; overflow: hidden;
}}
main.pages.spread section.sheet {{ width: min(calc(var(--page-w) * 0.62), 46vw); }}
section.sheet img.bg {{
  position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain;
  user-select: none; -webkit-user-select: none; pointer-events: none;
}}
.text-layer {{ position: absolute; inset: 0; z-index: 2; }}
.fxl-w {{
  position: absolute; color: transparent; line-height: 1; white-space: pre;
  user-select: text; -webkit-user-select: text; cursor: text;
}}
.fxl-w::selection {{ background: rgba(59,130,246,0.32); color: transparent; }}
.fxl-link {{ position: absolute; z-index: 3; display: block; }}
.fxl-link:hover {{ background: rgba(59,130,246,0.14); outline: 1px solid rgba(59,130,246,0.5); }}
.pg-badge {{
  position: absolute; right: 8px; bottom: 6px; z-index: 4;
  background: rgba(15,23,42,0.6); color: #e2e8f0; font-size: 11px;
  padding: 2px 6px; border-radius: 4px; pointer-events: none; opacity: 0.0; transition: opacity 0.15s;
}}
section.sheet:hover .pg-badge {{ opacity: 1.0; }}
@media print {{
  body {{ background: #fff; }}
  header.toolbar, aside.toc, .pg-badge {{ display: none !important; }}
  main.pages {{ padding: 0; gap: 0; display: block; }}
  section.sheet {{ width: 100% !important; box-shadow: none; break-after: page; page-break-after: always; }}
}}
</style>
</head>
<body>
<header class="toolbar">
  <button id="tocBtn" title="Contenido">☰ Contenido</button>
  <span class="title">{_esc(doc_title)}</span>
  <button id="prevBtn" title="Anterior">←</button>
  <input id="pgInput" type="number" min="1" max="{n}" value="1" aria-label="Página"/>
  <span style="font-size:12px;color:var(--muted);">/ {n}</span>
  <button id="nextBtn" title="Siguiente">→</button>
  <button id="zoomOut" title="Alejar">−</button>
  <button id="zoomIn" title="Acercar">+</button>
  <button id="spreadBtn" title="Vista de 1 o 2 páginas">2 págs</button>
</header>
<div class="layout">
  <aside class="toc" id="tocPanel"><h2>Contenido</h2><div id="tocList"></div></aside>
  <main class="pages" id="pagesWrap">
{chr(10).join(page_sections)}
  </main>
</div>
<script>
(() => {{
  const total = {n};
  const toc = {toc_json};
  const tocPanel = document.getElementById('tocPanel');
  const tocList = document.getElementById('tocList');
  if (!toc.length) {{
    tocPanel.classList.add('hidden');
  }} else {{
    toc.forEach(item => {{
      const a = document.createElement('a');
      a.href = '#page-' + item.page;
      a.className = 'lvl-' + Math.min(3, Math.max(1, item.level || 1));
      a.textContent = item.title + ' · ' + item.page;
      tocList.appendChild(a);
    }});
  }}
  let pageW = 840;
  let cur = 1;
  const pgInput = document.getElementById('pgInput');
  const wrap = document.getElementById('pagesWrap');
  const go = (p) => {{
    cur = Math.max(1, Math.min(total, p));
    pgInput.value = String(cur);
    const el = document.getElementById('page-' + cur);
    if (el) el.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
  }};
  document.getElementById('tocBtn').onclick = () => tocPanel.classList.toggle('hidden');
  document.getElementById('prevBtn').onclick = () => go(cur - 1);
  document.getElementById('nextBtn').onclick = () => go(cur + 1);
  pgInput.onchange = () => go(parseInt(pgInput.value || '1', 10));
  document.getElementById('zoomOut').onclick = () => {{ pageW = Math.max(480, pageW - 100); document.documentElement.style.setProperty('--page-w', pageW + 'px'); }};
  document.getElementById('zoomIn').onclick = () => {{ pageW = Math.min(1400, pageW + 100); document.documentElement.style.setProperty('--page-w', pageW + 'px'); }};
  document.getElementById('spreadBtn').onclick = () => wrap.classList.toggle('spread');
  window.addEventListener('keydown', (e) => {{
    if (e.target && e.target.tagName === 'INPUT') return;
    if (e.key === 'ArrowRight' || e.key === 'PageDown') go(cur + 1);
    if (e.key === 'ArrowLeft' || e.key === 'PageUp') go(cur - 1);
  }});
}})();
</script>
</body>
</html>
"""
        out.write_text(html_doc, encoding="utf-8")
        return {
            "mode": "editorial_html",
            "output": out.name,
            "pages": n,
            "words_indexed": total_words,
            "toc_entries": len(toc_items),
            "single_file": single_file,
            "images_mb": round(total_bytes / (1024 * 1024), 2),
            "html_mb": round(out.stat().st_size / (1024 * 1024), 2),
            "elapsed_s": round(time.time() - t0, 1),
        }
    finally:
        doc.close()


def export_editorial_fxl_epub(
    pdf_path: Path | str,
    out_epub: Path | str,
    *,
    dpi: int = 160,
    jpeg_quality: int = 86,
    epubcheck_jar: Path | None = None,
    title: str | None = None,
    language: str = "es",
) -> dict[str, Any]:
    """Export a designed PDF to a valid EPUB3 Fixed-Layout (`pre-paginated`) with selectable text overlay."""
    t0 = time.time()
    src = Path(pdf_path)
    out = Path(out_epub)
    doc = open_pdf(src)
    try:
        n = len(doc)
        if n == 0:
            raise ValueError("PDF has zero pages")
        pdf_meta = get_pdf_metadata(doc)
        doc_title = (title or pdf_meta.get("title") or src.stem).strip()
        authors = [pdf_meta["author"].strip()] if (pdf_meta.get("author") or "").strip() else []
        toc_items = _resolve_toc_items(doc, n)

        assets: list[EpubAsset] = []
        chapters: list[EpubChapter] = []
        page_list: list[tuple[str, str]] = []
        vp_w, vp_h = 0, 0
        total_words = 0

        for idx in range(n):
            pno = idx + 1
            img_bytes, iw, ih = _render_page_jpeg_bytes(doc, idx, dpi=dpi, quality=jpeg_quality)
            if pno == 1:
                vp_w, vp_h = iw, ih
            aid = f"fxl-bg-{pno:04d}"
            href = f"images/page_{pno:04d}.jpg"
            props = "cover-image" if pno == 1 else ""
            assets.append(EpubAsset(id=aid, href=href, media_type="image/jpeg", data=img_bytes, properties=props))

            pw_pt, ph_pt, _rot, _txt, words = extract_page_words_and_text(doc, idx)
            total_words += len(words)
            try:
                links = extract_page_links(doc, idx)
            except Exception:
                links = []
            overlay = _build_text_and_link_spans(words, links, pw_pt, ph_pt, vp_h, is_epub=True)
            body_html = (
                f'  <div class="fxl-stage">\n'
                f'    <img class="fxl-bg" src="{_esc(href)}" alt="Página {pno}"/>\n'
                f'    <div class="fxl-text-layer">{overlay}</div>\n'
                f'  </div>'
            )
            spread = "center" if pno == 1 else ("left" if pno % 2 == 0 else "right")
            fname = f"page_{pno:04d}.xhtml"
            chapters.append(
                EpubChapter(
                    id=f"pg-{pno:04d}",
                    filename=fname,
                    title=f"Página {pno}",
                    body_html=body_html,
                    spread=spread,
                )
            )
            page_list.append((str(pno), fname))

        nav_entries: list[tuple[str, str, int]] = [
            (it["title"], f"page_{int(it['page']):04d}.xhtml", max(1, min(3, int(it["level"]))))
            for it in toc_items
            if 1 <= int(it["page"]) <= n
        ]
        if not nav_entries:
            nav_entries = [(doc_title, "page_0001.xhtml", 1)]
        landmarks = [("cover", "Portada", "page_0001.xhtml"), ("bodymatter", "Inicio", "page_0001.xhtml")]

        meta = BookMetadata(title=doc_title, authors=authors, language=language)
        epub_info = write_epub3(
            out,
            meta=meta,
            chapters=chapters,
            assets=assets,
            nav_entries=nav_entries,
            landmarks=landmarks,
            page_list=page_list,
            fixed_layout=True,
            viewport=(vp_w, vp_h),
            cover_asset_id="fxl-bg-0001",
            custom_css=_FXL_EDITORIAL_CSS,
        )
        ec = (
            validate_epub(out, epubcheck_jar)
            if (epubcheck_jar and Path(epubcheck_jar).exists())
            else {"ok": True, "skipped": True, "fatal": 0, "errors": 0, "warnings": 0}
        )
        return {
            "mode": "editorial_fxl_epub3",
            "epub": epub_info,
            "pages": n,
            "words_indexed": total_words,
            "toc_entries": len(nav_entries),
            "viewport": [vp_w, vp_h],
            "epubcheck": ec,
            "elapsed_s": round(time.time() - t0, 1),
        }
    except Exception as exc:
        record_pipeline_error("html_export", "fxl_editorial_failed", exc, level="error")
        raise
    finally:
        doc.close()
