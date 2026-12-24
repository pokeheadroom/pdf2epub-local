"""Opt-in Foobar-style book metadata, cover, synopsis, and genre enrichment for EPUB3.

Works on both newly generated and already-finished EPUB3 files using public,
non-AGPL book metadata APIs (Open Library primary, Google Books fallback) with
zero external dependencies beyond Python stdlib.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from . import __version__ as _APP_VERSION

_USER_AGENT = f"pdf2epub-local/{_APP_VERSION} (https://github.com/pokeheadroom/pdf2epub-local)"
_ISBN_CLEAN_RE = re.compile(r"[^0-9Xx]")
_ISBN_EXTRACT_RE = re.compile(r"\b(?:97[89][- ]?)?\d[- ]?\d{2,5}[- ]?\d{2,7}[- ]?[\dXx]\b")


@dataclass
class BookMetadataRecord:
    title: str | None = None
    authors: list[str] = field(default_factory=list)
    isbn: str | None = None
    publisher: str | None = None
    published_date: str | None = None
    description: str | None = None
    subjects: list[str] = field(default_factory=list)
    cover_url: str | None = None
    source: str = "manual"


def clean_isbn(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = _ISBN_CLEAN_RE.sub("", raw).upper()
    return cleaned if len(cleaned) in (10, 13) else None


def _http_get_json(url: str, *, timeout: float = 10.0) -> dict[str, Any] | None:
    if not url.startswith("https://"):
        return None
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def _http_get_bytes(url: str, *, timeout: float = 12.0) -> bytes | None:
    if not url.startswith("https://"):
        return None
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = resp.read()
            return data if len(data) > 512 else None
    except Exception:
        return None


def _lookup_open_library(*, isbn: str | None, title: str | None, author: str | None, timeout: float = 10.0) -> BookMetadataRecord | None:
    isbn_clean = clean_isbn(isbn)
    if isbn_clean:
        ed = _http_get_json(f"https://openlibrary.org/isbn/{isbn_clean}.json", timeout=timeout)
        if ed:
            rec = BookMetadataRecord(
                title=ed.get("title"),
                isbn=isbn_clean,
                publisher=(ed.get("publishers") or [None])[0],
                published_date=ed.get("publish_date"),
                cover_url=f"https://covers.openlibrary.org/b/isbn/{isbn_clean}-L.jpg?default=false",
                source="openlibrary",
            )
            # Pull synopsis & subjects from parent Work if linked
            works = ed.get("works") or []
            if works and isinstance(works[0], dict) and works[0].get("key"):
                work = _http_get_json(f"https://openlibrary.org{works[0]['key']}.json", timeout=timeout)
                if work:
                    desc = work.get("description")
                    if isinstance(desc, dict):
                        desc = desc.get("value")
                    if isinstance(desc, str) and desc.strip():
                        rec.description = desc.strip()
                    subs = work.get("subjects") or []
                    rec.subjects = [str(s).strip() for s in subs[:12] if str(s).strip()]
            # Pull author names
            for a in (ed.get("authors") or [])[:4]:
                if isinstance(a, dict) and a.get("key"):
                    ad = _http_get_json(f"https://openlibrary.org{a['key']}.json", timeout=timeout)
                    if ad and ad.get("name"):
                        rec.authors.append(str(ad["name"]).strip())
            return rec

    if title:
        params = {"title": title, "limit": "3"}
        if author:
            params["author"] = author
        q = urllib.parse.urlencode(params)
        sr = _http_get_json(f"https://openlibrary.org/search.json?{q}", timeout=timeout)
        docs = (sr or {}).get("docs") or []
        if docs:
            d = docs[0]
            cover_id = d.get("cover_i")
            found_isbns = d.get("isbn") or []
            rec = BookMetadataRecord(
                title=d.get("title"),
                authors=[str(a) for a in (d.get("author_name") or [])[:4]],
                isbn=clean_isbn(found_isbns[0]) if found_isbns else None,
                publisher=(d.get("publisher") or [None])[0],
                published_date=str(d.get("first_publish_year")) if d.get("first_publish_year") else None,
                subjects=[str(s) for s in (d.get("subject") or [])[:12]],
                cover_url=f"https://covers.openlibrary.org/b/id/{cover_id}-L.jpg" if cover_id else None,
                source="openlibrary_search",
            )
            if d.get("key"):
                work = _http_get_json(f"https://openlibrary.org{d['key']}.json", timeout=timeout)
                if work:
                    desc = work.get("description")
                    if isinstance(desc, dict):
                        desc = desc.get("value")
                    if isinstance(desc, str) and desc.strip():
                        rec.description = desc.strip()
            return rec
    return None


def _lookup_google_books(*, isbn: str | None, title: str | None, author: str | None, timeout: float = 10.0) -> BookMetadataRecord | None:
    isbn_clean = clean_isbn(isbn)
    if isbn_clean:
        q = f"isbn:{isbn_clean}"
    elif title:
        q = f"intitle:{title}" + (f"+inauthor:{author}" if author else "")
    else:
        return None
    url = f"https://www.googleapis.com/books/v1/volumes?{urllib.parse.urlencode({'q': q, 'maxResults': '3'})}"
    data = _http_get_json(url, timeout=timeout)
    items = (data or {}).get("items") or []
    if not items:
        return None
    vi = items[0].get("volumeInfo") or {}
    img_links = vi.get("imageLinks") or {}
    cover = img_links.get("large") or img_links.get("medium") or img_links.get("thumbnail")
    if isinstance(cover, str) and cover.startswith("http://"):
        cover = "https://" + cover[7:]
    found_isbn = isbn_clean
    if not found_isbn:
        for ident in vi.get("industryIdentifiers") or []:
            if ident.get("type") in ("ISBN_13", "ISBN_10"):
                found_isbn = clean_isbn(ident.get("identifier"))
                if found_isbn:
                    break
    return BookMetadataRecord(
        title=vi.get("title"),
        authors=[str(a) for a in (vi.get("authors") or [])[:4]],
        isbn=found_isbn,
        publisher=vi.get("publisher"),
        published_date=vi.get("publishedDate"),
        description=vi.get("description"),
        subjects=[str(c) for c in (vi.get("categories") or [])[:12]],
        cover_url=cover,
        source="google_books",
    )


def lookup_book_metadata(
    *,
    isbn: str | None = None,
    title: str | None = None,
    author: str | None = None,
    timeout: float = 10.0,
) -> BookMetadataRecord | None:
    """Query Open Library first, falling back to Google Books to fill missing fields."""
    ol = _lookup_open_library(isbn=isbn, title=title, author=author, timeout=timeout)
    if ol and ol.description and ol.subjects and ol.cover_url:
        return ol
    gb = _lookup_google_books(isbn=isbn, title=title, author=author, timeout=timeout)
    if ol and gb:
        return BookMetadataRecord(
            title=ol.title or gb.title,
            authors=ol.authors or gb.authors,
            isbn=ol.isbn or gb.isbn,
            publisher=ol.publisher or gb.publisher,
            published_date=ol.published_date or gb.published_date,
            description=ol.description or gb.description,
            subjects=ol.subjects or gb.subjects,
            cover_url=ol.cover_url or gb.cover_url,
            source="openlibrary+google_books",
        )
    return ol or gb


def _extract_epub_identifiers(opf_xml: str) -> tuple[str | None, str | None, str | None]:
    isbn = None
    for m in _ISBN_EXTRACT_RE.finditer(opf_xml):
        cand = clean_isbn(m.group(0))
        if cand:
            isbn = cand
            break
    tm = re.search(r"<dc:title[^>]*>(.*?)</dc:title>", opf_xml, re.S | re.I)
    am = re.search(r"<dc:creator[^>]*>(.*?)</dc:creator>", opf_xml, re.S | re.I)
    title = re.sub(r"\s+", " ", tm.group(1)).strip() if tm else None
    author = re.sub(r"\s+", " ", am.group(1)).strip() if am else None
    return isbn, title, author


def _upsert_dc_tag(opf_xml: str, tag: str, value: str, *, overwrite: bool = False) -> tuple[str, bool]:
    pat = re.compile(rf"(<dc:{tag}\b[^>]*>)(.*?)(</dc:{tag}>)", re.S | re.I)
    m = pat.search(opf_xml)
    escaped = xml_escape(value.strip())
    if m:
        if not overwrite and m.group(2).strip():
            return opf_xml, False
        return pat.sub(rf"\g<1>{escaped}\g<3>", opf_xml, count=1), True
    # Insert before </metadata>
    insert = f"    <dc:{tag}>{escaped}</dc:{tag}>\n  </metadata>"
    new_xml, n = re.subn(r"</metadata>", insert, opf_xml, count=1, flags=re.I)
    return new_xml, n > 0


def enrich_epub_metadata(
    epub_path: Path,
    out_epub: Path,
    *,
    metadata: BookMetadataRecord | dict[str, Any] | None = None,
    isbn: str | None = None,
    title: str | None = None,
    author: str | None = None,
    fetch_cover: bool = True,
    overwrite_existing: bool = False,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Enrich an existing or newly generated EPUB3 with metadata, genres, synopsis, and cover."""
    epub_path = Path(epub_path)
    out_epub = Path(out_epub)
    out_epub.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(epub_path, "r") as zin:
        opf_name = next((n for n in zin.namelist() if n.endswith(".opf")), None)
        if not opf_name:
            raise ValueError(f"No .opf package document found in {epub_path.name}")
        opf_xml = zin.read(opf_name).decode("utf-8", errors="replace")
        found_isbn, found_title, found_author = _extract_epub_identifiers(opf_xml)

    rec: BookMetadataRecord | None = None
    if isinstance(metadata, BookMetadataRecord):
        rec = metadata
    elif isinstance(metadata, dict):
        rec = BookMetadataRecord(**{k: v for k, v in metadata.items() if k in BookMetadataRecord.__dataclass_fields__})
    else:
        rec = lookup_book_metadata(
            isbn=isbn or found_isbn,
            title=title or found_title,
            author=author or found_author,
            timeout=timeout,
        )

    if rec is None:
        return {
            "enriched": False,
            "source_epub": epub_path.name,
            "reason": "No matching book record found via Open Library or Google Books.",
            "query": {"isbn": isbn or found_isbn, "title": title or found_title, "author": author or found_author},
        }

    updated_fields: list[str] = []
    if rec.title:
        opf_xml, ch = _upsert_dc_tag(opf_xml, "title", rec.title, overwrite=overwrite_existing)
        if ch:
            updated_fields.append("title")
    if rec.authors:
        opf_xml, ch = _upsert_dc_tag(opf_xml, "creator", ", ".join(rec.authors), overwrite=overwrite_existing)
        if ch:
            updated_fields.append("creator")
    if rec.publisher:
        opf_xml, ch = _upsert_dc_tag(opf_xml, "publisher", rec.publisher, overwrite=overwrite_existing)
        if ch:
            updated_fields.append("publisher")
    if rec.description:
        opf_xml, ch = _upsert_dc_tag(opf_xml, "description", rec.description, overwrite=overwrite_existing)
        if ch:
            updated_fields.append("description")
    if rec.isbn and rec.isbn not in opf_xml:
        insert = f'    <dc:identifier id="isbn">urn:isbn:{xml_escape(rec.isbn)}</dc:identifier>\n  </metadata>'
        opf_xml, n = re.subn(r"</metadata>", insert, opf_xml, count=1, flags=re.I)
        if n > 0:
            updated_fields.append("isbn")
    if rec.subjects:
        existing_subs = {s.strip().lower() for s in re.findall(r"<dc:subject[^>]*>(.*?)</dc:subject>", opf_xml, re.S | re.I)}
        added_subs = 0
        for sub in rec.subjects:
            if sub.strip().lower() not in existing_subs:
                insert = f"    <dc:subject>{xml_escape(sub.strip())}</dc:subject>\n  </metadata>"
                opf_xml, n = re.subn(r"</metadata>", insert, opf_xml, count=1, flags=re.I)
                if n > 0:
                    existing_subs.add(sub.strip().lower())
                    added_subs += 1
        if added_subs:
            updated_fields.append(f"subjects({added_subs})")

    cover_bytes: bytes | None = None
    if fetch_cover and rec.cover_url:
        cover_bytes = _http_get_bytes(rec.cover_url, timeout=timeout)

    opf_dir = Path(opf_name).parent
    cover_zip_path = str((opf_dir / "images" / "cover.jpg").as_posix()).lstrip("./")

    if cover_bytes is not None:
        if "images/cover.jpg" not in opf_xml:
            item_tag = '    <item id="cover-image" href="images/cover.jpg" media-type="image/jpeg" properties="cover-image"/>\n  </manifest>'
            opf_xml, _ = re.subn(r"</manifest>", item_tag, opf_xml, count=1, flags=re.I)
        updated_fields.append("cover_image")

    with zipfile.ZipFile(epub_path, "r") as zin, zipfile.ZipFile(out_epub, "w") as zout:
        if "mimetype" in zin.namelist():
            zout.writestr("mimetype", zin.read("mimetype"), compress_type=zipfile.ZIP_STORED)
        written_cover = False
        for info in zin.infolist():
            if info.filename == "mimetype":
                continue
            if info.filename == opf_name:
                zout.writestr(info.filename, opf_xml.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
            elif cover_bytes is not None and info.filename == cover_zip_path:
                zout.writestr(info.filename, cover_bytes, compress_type=zipfile.ZIP_DEFLATED)
                written_cover = True
            else:
                zout.writestr(info.filename, zin.read(info.filename), compress_type=zipfile.ZIP_DEFLATED)
        if cover_bytes is not None and not written_cover:
            zout.writestr(cover_zip_path, cover_bytes, compress_type=zipfile.ZIP_DEFLATED)

    return {
        "enriched": True,
        "source_epub": epub_path.name,
        "output_epub": out_epub.name,
        "metadata_source": rec.source,
        "updated_fields": updated_fields,
        "metadata": asdict(rec),
    }
