"""Standards-compliant EPUB3 packager (both Reflowable & Fixed-Layout).

Writes the ZIP container directly (uncompressed `mimetype` entry FIRST, per EPUB3 spec)
with path-traversal guards on internal archive hrefs so every generated file passes
W3C EPUBCheck cleanly.
"""

from __future__ import annotations

import html
import posixpath
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .structure import BookMetadata


@dataclass
class EpubChapter:
    id: str
    filename: str  # e.g. "ch_001.xhtml"
    title: str
    body_html: str
    toc_level: int = 1
    in_toc: bool = True
    properties: str = ""
    spread: str = ""  # FXL only: "left" | "right" | "center"


@dataclass
class EpubAsset:
    id: str
    href: str  # e.g. "images/cover.jpg"
    media_type: str
    data: bytes
    properties: str = ""


REFLOW_CSS = """\
@charset "UTF-8";
body {
  font-family: Georgia, "Palatino Linotype", "Book Antiqua", Palatino, serif;
  line-height: 1.55;
  margin: 0 1em;
  padding: 0;
  text-align: justify;
  hyphens: auto;
  -webkit-hyphens: auto;
}
h1, h2, h3 {
  font-family: Georgia, "Palatino Linotype", serif;
  line-height: 1.25;
  text-align: center;
  page-break-after: avoid;
  break-after: avoid;
  margin: 1.4em 0 0.8em 0;
}
h1 { font-size: 1.5em; font-weight: bold; letter-spacing: 0.02em; }
h2 { font-size: 1.22em; font-weight: bold; font-style: normal; }
h3 { font-size: 1.05em; font-weight: bold; font-style: normal; text-align: left; }
p {
  margin: 0 0 0.35em 0;
  text-indent: 1.35em;
}
p.first, p.noindent, .synopsis p, .colophon p, .caption {
  text-indent: 0;
}
.cover-page {
  margin: 0;
  padding: 0;
  text-align: center;
}
.cover-page img {
  max-width: 100%;
  max-height: 98vh;
  height: auto;
  width: auto;
}
.title-page {
  text-align: center;
  margin-top: 12%;
}
.title-page .book-author { font-size: 1.05em; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 1.4em; }
.title-page .book-title { font-size: 1.85em; font-weight: bold; margin-bottom: 0.4em; }
.title-page .book-subtitle { font-size: 1.1em; font-style: italic; margin-bottom: 1.8em; }
.title-page .book-edition, .title-page .book-publisher { font-size: 0.92em; margin-top: 0.6em; text-indent: 0; }
.synopsis {
  margin: 1.5em auto;
  padding: 1em 1.2em;
  border-top: 1px solid #888;
  border-bottom: 1px solid #888;
  max-width: 34em;
}
.synopsis h1 { font-size: 1.2em; margin-top: 0; }
.synopsis p { margin-bottom: 0.7em; text-align: left; }
.synopsis .meta-table {
  margin-top: 1em;
  font-size: 0.86em;
  border-collapse: collapse;
  width: 100%;
}
.synopsis .meta-table td { padding: 0.25em 0.4em; vertical-align: top; }
.synopsis .meta-table td.lbl { font-weight: bold; width: 32%; }
.plate-figure {
  text-align: center;
  margin: 1.2em 0;
  page-break-inside: avoid;
}
.plate-figure img {
  max-width: 100%;
  height: auto;
}
.plate-figure.panorama img {
  width: 100%;
  height: auto;
}
.plate-ref {
  font-size: 0.84em;
  font-style: italic;
  color: #555;
  text-indent: 0;
  margin: 0.6em 0 0.25em 0;
  text-align: center;
}
.caption {
  font-size: 0.88em;
  font-style: italic;
  text-align: center;
  margin-top: 0.4em;
}
section.footnotes {
  margin-top: 2em;
  padding-top: 0.7em;
  border-top: 1px solid #999;
  font-size: 0.86em;
  line-height: 1.4;
}
section.footnotes h2 { text-align: left; font-size: 1em; font-style: normal; font-weight: bold; margin: 0 0 0.5em 0; }
aside.footnote { margin: 0.3em 0; }
aside.footnote p { text-indent: 0; }
a.noteref { text-decoration: none; font-size: 0.78em; vertical-align: super; line-height: 0; color: inherit; }
a.fn-back { text-decoration: none; margin-left: 0.35em; font-size: 0.85em; }
.plate-figure.inset { max-width: 82%; margin: 1em auto; }
.toc-list a { text-decoration: none; color: inherit; }
.toc-list a:hover { text-decoration: underline; }
.toc-list { list-style: none; padding-left: 0; }
.toc-list li { margin: 0.3em 0; text-align: left; }
.toc-list li.lvl2 { padding-left: 1.4em; font-size: 0.94em; }
.toc-pg { float: right; font-style: italic; margin-left: 0.8em; }
.back-note { font-size: 0.82em; color: #555; margin-top: 1.2em; border-top: 1px dotted #aaa; padding-top: 0.5em; text-indent: 0; }
"""

FXL_CSS = """\
@charset "UTF-8";
html, body {
  margin: 0;
  padding: 0;
  overflow: hidden;
  background: #ffffff;
}
.fxl-page {
  position: relative;
  margin: 0;
  padding: 0;
  overflow: hidden;
}
.fxl-page img {
  position: absolute;
  top: 0;
  left: 0;
  width: 100%;
  height: 100%;
  object-fit: contain;
}
"""


def _esc(s: str) -> str:
    return html.escape(s or "", quote=True)


def _safe_oebps_href(href: str) -> str:
    """Ensure archive paths remain strictly relative inside `OEBPS/`."""
    norm = posixpath.normpath((href or "").replace("\\", "/")).lstrip("/")
    if not norm or norm == "." or norm.startswith("..") or "/../" in f"/{norm}/":
        raise ValueError(f"Unsafe EPUB archive href rejected: {href!r}")
    return norm


def _wrap_xhtml(
    title: str,
    body: str,
    css_href: str = "styles/book.css",
    lang: str = "es",
    viewport: tuple[int, int] | None = None,
    body_class: str = "",
) -> bytes:
    vp_tag = f'\n    <meta name="viewport" content="width={viewport[0]}, height={viewport[1]}"/>' if viewport else ""
    cls_attr = f' class="{_esc(body_class)}"' if body_class else ""
    doc = f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="{_esc(lang)}" lang="{_esc(lang)}">
  <head>
    <meta charset="UTF-8"/>
    <title>{_esc(title)}</title>{vp_tag}
    <link rel="stylesheet" type="text/css" href="{_esc(css_href)}"/>
  </head>
  <body{cls_attr}>
{body}
  </body>
</html>
'''
    return doc.encode("utf-8")


_NAV_LABELS: dict[str, tuple[str, str, str]] = {
    "es": ("Índice", "Puntos de referencia", "Páginas"),
    "en": ("Contents", "Landmarks", "Pages"),
    "pt": ("Sumário", "Pontos de referência", "Páginas"),
    "fr": ("Sommaire", "Repères", "Pages"),
}


def _build_nav_xhtml(
    title: str,
    nav_entries: list[tuple[str, str, int]],
    landmarks: list[tuple[str, str, str]],
    page_list: list[tuple[str, str]],
    lang: str = "es",
) -> bytes:
    nav_title, lm_title, pl_title = _NAV_LABELS.get((lang or "es").lower(), _NAV_LABELS["es"])
    toc_lines = []
    in_sub = False
    for i, (label, href, lvl) in enumerate(nav_entries):
        nxt_lvl = nav_entries[i + 1][2] if i + 1 < len(nav_entries) else 1
        if lvl == 2 and not in_sub:
            if not toc_lines:
                toc_lines.append(f'        <li><a href="{_esc(href)}">{_esc(label)}</a></li>')
                continue
            if toc_lines[-1].endswith("</li>"):
                toc_lines[-1] = toc_lines[-1][:-5]
            toc_lines.append("          <ol>")
            in_sub = True
        if lvl == 2:
            toc_lines.append(f'            <li><a href="{_esc(href)}">{_esc(label)}</a></li>')
            if nxt_lvl == 1:
                toc_lines.append("          </ol>\n        </li>")
                in_sub = False
        else:
            if in_sub:
                toc_lines.append("          </ol>\n        </li>")
                in_sub = False
            toc_lines.append(f'        <li><a href="{_esc(href)}">{_esc(label)}</a></li>')
    if in_sub:
        toc_lines.append("          </ol>\n        </li>")

    lm_html = "\n".join(
        f'        <li><a epub:type="{_esc(etype)}" href="{_esc(href)}">{_esc(lbl)}</a></li>'
        for etype, lbl, href in landmarks
    )
    pl_section = ""
    if page_list:
        pl_items = "\n".join(
            f'        <li><a href="{_esc(href)}">{_esc(lbl)}</a></li>'
            for lbl, href in page_list
        )
        pl_section = (
            '\n    <nav epub:type="page-list" id="page-list" hidden="hidden">\n'
            f'      <h2>{_esc(pl_title)}</h2>\n      <ol>\n'
            f"{pl_items}\n      </ol>\n    </nav>"
        )

    body = f'''    <nav epub:type="toc" id="toc">
      <h1>{_esc(nav_title)}</h1>
      <ol>
{chr(10).join(toc_lines)}
      </ol>
    </nav>
    <nav epub:type="landmarks" id="landmarks" hidden="hidden">
      <h2>{_esc(lm_title)}</h2>
      <ol>
{lm_html}
      </ol>
    </nav>{pl_section}'''
    return _wrap_xhtml(f"{nav_title} — {title}", body, css_href="styles/book.css", lang=lang)


def _build_ncx(book_uid: str, title: str, nav_entries: list[tuple[str, str, int]]) -> bytes:
    pts = []
    for idx, (label, href, _lvl) in enumerate(nav_entries, start=1):
        pts.append(
            f'    <navPoint id="np-{idx}" playOrder="{idx}">\n'
            f'      <navLabel><text>{_esc(label)}</text></navLabel>\n'
            f'      <content src="{_esc(href)}"/>\n'
            f'    </navPoint>'
        )
    ncx = f'''<?xml version="1.0" encoding="UTF-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head>
    <meta name="dtb:uid" content="{_esc(book_uid)}"/>
    <meta name="dtb:depth" content="1"/>
    <meta name="dtb:totalPageCount" content="0"/>
    <meta name="dtb:maxPageNumber" content="0"/>
  </head>
  <docTitle><text>{_esc(title)}</text></docTitle>
  <navMap>
{chr(10).join(pts)}
  </navMap>
</ncx>
'''
    return ncx.encode("utf-8")


def write_epub3(
    out_path: Path,
    meta: BookMetadata,
    chapters: list[EpubChapter],
    assets: list[EpubAsset],
    nav_entries: list[tuple[str, str, int]],
    landmarks: list[tuple[str, str, str]],
    page_list: list[tuple[str, str]] | None = None,
    fixed_layout: bool = False,
    viewport: tuple[int, int] | None = None,
    cover_asset_id: str = "cover-img",
    custom_css: str | None = None,
) -> dict[str, Any]:
    page_list = page_list or []
    book_uid = f"urn:isbn:{meta.isbn_primary}" if meta.isbn_primary else f"urn:uuid:{uuid.uuid4()}"
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    safe_assets = [(a, _safe_oebps_href(a.href)) for a in assets]
    safe_chapters = [(ch, _safe_oebps_href(ch.filename)) for ch in chapters]

    safe_title = (meta.title or "").strip() or "Untitled"
    css_bytes = ((FXL_CSS if fixed_layout else (custom_css or REFLOW_CSS))).encode("utf-8")
    nav_bytes = _build_nav_xhtml(safe_title, nav_entries, landmarks, page_list, lang=meta.language)
    ncx_bytes = _build_ncx(book_uid, safe_title, nav_entries)

    meta_lines = [
        f'    <dc:identifier id="uid">{_esc(book_uid)}</dc:identifier>',
        f'    <dc:title>{_esc(safe_title)}</dc:title>',
        f'    <dc:language>{_esc(meta.language)}</dc:language>',
        f'    <meta property="dcterms:modified">{modified}</meta>',
    ]
    if meta.subtitle:
        meta_lines.append(f'    <dc:title id="subtitle">{_esc(meta.subtitle)}</dc:title>')
        meta_lines.append('    <meta refines="#subtitle" property="title-type">subtitle</meta>')
    for i, a in enumerate(meta.authors):
        meta_lines.append(f'    <dc:creator id="cre{i}">{_esc(a)}</dc:creator>')
        meta_lines.append(f'    <meta refines="#cre{i}" property="role" scheme="marc:relators">aut</meta>')
    for i, c in enumerate(meta.contributors):
        meta_lines.append(f'    <dc:contributor id="con{i}">{_esc(c)}</dc:contributor>')
    if meta.publisher:
        meta_lines.append(f'    <dc:publisher>{_esc(meta.publisher)}</dc:publisher>')
    if meta.year:
        meta_lines.append(f'    <dc:date>{_esc(meta.year)}</dc:date>')
    if meta.description:
        meta_lines.append(f'    <dc:description>{_esc(meta.description)}</dc:description>')
    for subj in meta.subjects:
        meta_lines.append(f'    <dc:subject>{_esc(subj)}</dc:subject>')
    if meta.collection:
        meta_lines.append(f'    <meta property="belongs-to-collection" id="col0">{_esc(meta.collection)}</meta>')
        meta_lines.append('    <meta refines="#col0" property="collection-type">series</meta>')
    if meta.archive_url:
        meta_lines.append(f'    <dc:source>{_esc(meta.archive_url)}</dc:source>')
    if cover_asset_id and any(a.id == cover_asset_id for a, _ in safe_assets):
        meta_lines.append(f'    <meta name="cover" content="{_esc(cover_asset_id)}"/>')
    if fixed_layout:
        meta_lines.extend([
            '    <meta property="rendition:layout">pre-paginated</meta>',
            '    <meta property="rendition:orientation">auto</meta>',
            '    <meta property="rendition:spread">landscape</meta>',
        ])

    manifest = [
        '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        '    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
        '    <item id="css" href="styles/book.css" media-type="text/css"/>',
    ]
    for a, href in safe_assets:
        prop = f' properties="{_esc(a.properties)}"' if a.properties else ""
        manifest.append(f'    <item id="{_esc(a.id)}" href="{_esc(href)}" media-type="{_esc(a.media_type)}"{prop}/>')
    for ch, fname in safe_chapters:
        prop = f' properties="{_esc(ch.properties)}"' if ch.properties else ""
        manifest.append(f'    <item id="{_esc(ch.id)}" href="{_esc(fname)}" media-type="application/xhtml+xml"{prop}/>')

    spine = []
    for ch, _ in safe_chapters:
        props_list = []
        if fixed_layout and ch.spread in ("left", "right", "center"):
            props_list.append(f"rendition:page-spread-{ch.spread}")
        p_attr = f' properties="{" ".join(props_list)}"' if props_list else ""
        spine.append(f'    <itemref idref="{_esc(ch.id)}"{p_attr}/>')

    opf = f'''<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid" prefix="rendition: http://www.idpf.org/vocab/rendition/#">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
{chr(10).join(meta_lines)}
  </metadata>
  <manifest>
{chr(10).join(manifest)}
  </manifest>
  <spine toc="ncx">
{chr(10).join(spine)}
  </spine>
</package>
'''.encode("utf-8")

    container = b'''<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
'''

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(out_path), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/nav.xhtml", nav_bytes)
        zf.writestr("OEBPS/toc.ncx", ncx_bytes)
        zf.writestr("OEBPS/styles/book.css", css_bytes)
        for a, href in safe_assets:
            zf.writestr(f"OEBPS/{href}", a.data)
        for ch, fname in safe_chapters:
            vp = viewport if fixed_layout else None
            bcls = "fxl-page" if fixed_layout else ""
            ch_bytes = _wrap_xhtml(ch.title, ch.body_html, css_href="styles/book.css", lang=meta.language, viewport=vp, body_class=bcls)
            zf.writestr(f"OEBPS/{fname}", ch_bytes)

    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
    return {
        "path": str(out_path.name),
        "size_mb": size_mb,
        "chapters": len(chapters),
        "assets": len(assets),
        "nav_entries": len(nav_entries),
        "page_list_entries": len(page_list),
        "fixed_layout": fixed_layout,
        "uid": book_uid,
    }


def make_synopsis_html(meta: BookMetadata) -> str:
    paras_html = "\n".join(f"      <p>{_esc(p)}</p>" for p in meta.description.split("\n\n") if p.strip())
    rows = []
    if meta.authors:
        rows.append(("Autor(es)", ", ".join(meta.authors)))
    if meta.contributors:
        rows.append(("Colaboradores", "; ".join(meta.contributors)))
    if meta.edition:
        rows.append(("Edición", meta.edition))
    if meta.publisher:
        rows.append(("Editorial", meta.publisher))
    if meta.collection:
        rows.append(("Colección", meta.collection))
    if meta.year:
        rows.append(("Año", meta.year))
    if meta.city:
        rows.append(("Lugar", meta.city))
    if meta.isbn_all:
        rows.append(("ISBN", " / ".join(f"{r['isbn']} ({r['source'].split('(')[0].strip()})" for r in meta.isbn_all)))
    rows.append(("Fuente descripción", meta.description_source or "N/D"))
    table_html = "\n".join(
        f'        <tr><td class="lbl">{_esc(k)}</td><td>{_esc(v)}</td></tr>'
        for k, v in rows
    )
    return f'''    <section class="synopsis">
      <h1>Descripción de la obra</h1>
{paras_html}
      <table class="meta-table">
{table_html}
      </table>
    </section>'''


def make_title_page_html(meta: BookMetadata) -> str:
    parts = ['    <section class="title-page">']
    if meta.authors:
        parts.append(f'      <p class="book-author">{_esc(" · ".join(meta.authors))}</p>')
    parts.append(f'      <p class="book-title">{_esc(meta.title)}</p>')
    if meta.subtitle:
        parts.append(f'      <p class="book-subtitle">{_esc(meta.subtitle)}</p>')
    if meta.edition:
        parts.append(f'      <p class="book-edition">{_esc(meta.edition)}</p>')
    if meta.collection:
        parts.append(f'      <p class="book-edition">{_esc(meta.collection)}</p>')
    if meta.publisher:
        pub = f"{meta.publisher}" + (f" — {meta.city}" if meta.city else "") + (f", {meta.year}" if meta.year else "")
        parts.append(f'      <p class="book-publisher">{_esc(pub)}</p>')
    parts.append("    </section>")
    return "\n".join(parts)
