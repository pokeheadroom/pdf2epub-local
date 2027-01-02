"""Non-LLM bibliographic metadata, ISBN validation, cover/back-cover description
extraction (with extractive TextRank fallback), and dual-mode printed TOC parser.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import networkx as nx

from .forensics import BookForensics, NAME_INDEX_HEAD_RE
from .layout import is_horizontal_spread, roman_to_int, split_horizontal_spread_lines
from .normalize import SpanishNormalizer, clean_catalog_title, detect_document_language, strip_leader_noise
from .ocr import LineBox
from .vision import extract_barcodes, render_page_rgb

TOC_HEAD_MULTILANG_RE = re.compile(
    r"^\s*(?:\d{1,4}\s+)?(?:[ií]ndice(?:\s+de\s+materias|\s+general|\s+anal[ií]tico)?|"
    r"sumario|contenido|tabla\s+de\s+materias|table\s+of\s+contents|contents|"
    r"sum[aá]rio|sommaire|table\s+des\s+mati[eè]res)\b",
    re.I | re.M,
)

_TOC_ONLY_HEADER_RE = re.compile(
    r"^(?:\d{1,4}\s+)?(?:[ií]ndice(?:\s+de\s+materias|\s+general)?|sumario|contenido|"
    r"table\s+of\s+contents|contents|sum[aá]rio|sommaire|table\s+des\s+mati[eè]res|"
    r"p[aá]g(?:ina|\.)?|page)(?:\s+\d{1,4})?$",
    re.I,
)

_TOC_DATE_OR_BYLINE_RE = re.compile(
    r"^(?:\d{1,2}\s+de\s+[a-záéíóúüñ]+\s+de\s+\d{4}|"
    r"[A-Za-z]+\s+\d{1,2},?\s+\d{4}|"
    r"\d{1,2}\s+[A-Za-z]+\s+\d{4}|"
    r"(?:por|by)\s+.{3,65})$",
    re.I,
)

_JUNK_TITLE_EXT_RE = re.compile(
    r"\.(?:qxd|indd|pmd|doc|docx|rtf|odt|pdf|ps|eps|tif|tiff|jpg|jpeg|png|bmp|txt|html?)(?:\.(?:qxd|indd|pdf))?$",
    re.I,
)
_JUNK_TITLE_PREFIX_RE = re.compile(
    r"^(?:untitled|sin\s+t[ií]tulo|microsoft\s+word\s*[-–:]|document\d*|documento\d*|page\s*\d+|scan\s*\d*)\b",
    re.I,
)
_JUNK_AUTHORS = frozenset({
    "usuario", "user", "admin", "administrador", "administrator", "owner", "default",
    "guest", "invitado", "author", "autor", "unknown", "desconocido", "pc", "hp",
    "dell", "lenovo", "toshiba", "acer", "asus", "compaq", "hewlett-packard",
    "packard bell", "vaio", "thinkpad", "windows", "mac", "root", "test", "n/a", "none", "anonymous",
    "anónimo", "anonimo", "student", "alumno", "contents", "table of contents",
    "index", "índice", "indice", "sumario", "contenido", "foreword", "preface",
    "prefacio", "introduction", "introducción", "introduccion", "prólogo", "prologo",
    "chapter", "capítulo", "capitulo", "copyright", "acknowledgements", "acknowledgments",
    "agradecimientos", "bibliography", "bibliografía", "bibliografia", "notes", "notas",
    "appendix", "apéndice", "apendice", "glossary", "glosario", "sommaire", "sumário",
    "obras escogidas", "obras completas", "selected works", "collected works",
    "oeuvres choisies", "obras reunidas",
})
_JUNK_AUTHOR_WORD_RE = re.compile(
    r"\b(?:contents|foreword|preface|introduction|introducci[oó]n|appraisal|influence|"
    r"chapter|cap[ií]tulo|edition|edici[oó]n|copyright|printed|published|press|books?|"
    r"university|universidad|revista|journal|volume|vol\.|issue|issn|isbn|recibido|"
    r"aceptado|editorial|biblioteca|library|archive|www\.|http|@|"
    r"an[aá]lis\w*|marxist\w*|mrxist\w*|lucha|revoluci[oó]n|historia|cr[oó]nica|estudio|ensayo|teor[ií]a|"
    r"london|new\s+york|m[eé]xico|barcelona|madrid|paris|buenos\s+aires)\b",
    re.I,
)
_HALF_TITLE_IMPRINT_RE = re.compile(
    r"(?:\beditores?\s+(?:mexicanos|unidos|[a-záéíóúüñ]+)\b|\bcolecci[oó]n\b|\bs\.\s*a\.(?:\s+de\s+c\.\s*v\.)?|\bno\.\s*\d+\s*[-–]?\s*[a-z]?\b|\bd\.\s*f\.?\b|\bprinted\s+in\b|\bimpreso\s+en\b|\bpublicado\s+por\b|\bpublished\s+by\b|\bisbn\b|\bcopyright\b)",
    re.I,
)


def sanitize_metadata_title(raw: str) -> str:
    """Clean raw PDF metadata/inferred titles: collapse stray underscores, trim editor tails, reject mid-word truncation."""
    s = unicodedata.normalize("NFC", raw or "").strip()
    if not s:
        return ""
    # Collapse stray underscores inserted between words (e.g. "Literature _and Art" -> "Literature and Art")
    s = re.sub(r"\s*_+\s*", " ", s)
    # Strip trailing "Edited with an introduction by ..." byline tails (including truncated "introduct")
    s = re.sub(
        r"\s+(?:edited\s+(?:with\s+an\s+introduct\w*(?:\s+by\b)?)?|translated\s+by|with\s+an\s+introduct\w*(?:\s+by\b)?).*$",
        "",
        s,
        flags=re.I,
    )
    s = re.sub(r"\s+", " ", s).strip(" .,:;-–—_")
    # Reject obviously mid-word truncated strings (e.g., "...introduct" / "...by Pau")
    if re.search(r"\b(?:introduct|edit|translat|bibliogr|histori|revoluc)\s*$", s, re.I):
        return ""
    return clean_catalog_title(s)


def is_truncated_title_string(raw: str) -> bool:
    """Return True if a title string appears truncated mid-word or ends on a dangling preposition/stub."""
    s = (raw or "").strip()
    if not s:
        return True
    if re.search(r"\b(?:edited\s+with\s+an\s+introduct\w*|by\s+[A-Z][a-z]{1,2}|and|the|of|de|la|el|en|por|con)\s*$", s, re.I):
        if len(s) >= 42:
            return True
    if "_" in s and re.search(r"\s_[a-z]", s):
        return True
    return False


def is_half_title_or_imprint_block(text: str, *, allow_all_caps_title: bool = True) -> bool:
    """Detect isolated half-title / publisher-imprint lines so they don't pollute `ch_001` opening prose."""
    t = re.sub(r"\s+", " ", (text or "")).strip()
    if not t or len(t) > 120:
        return False
    if _HALF_TITLE_IMPRINT_RE.search(t):
        return True
    if allow_all_caps_title:
        # Very short all-caps title/imprint fragments (e.g. "COLECCION", "LA REVOLUCION MEXICANA")
        alpha = [c for c in t if c.isalpha()]
        if len(alpha) >= 4 and len(t) <= 45 and (sum(1 for c in alpha if c.isupper()) / len(alpha)) >= 0.90 and not t.endswith((".", "!", "?")):
            return True
    return False


def _looks_like_person_name_line(cand: str) -> bool:
    s = re.sub(r"\s+", " ", (cand or "")).strip(" .,;:")
    if not s or len(s) < 5 or len(s) > 52:
        return False
    if is_junk_metadata_author(s):
        return False
    toks = s.split()
    if not (2 <= len(toks) <= 5):
        return False
    connectors = {"de", "la", "del", "las", "los", "van", "von", "da", "do", "dos", "das", "y", "e", "and"}
    edge_stop = connectors | {"a", "el", "en", "por", "para", "con", "un", "una", "al", "the", "of", "to", "for", "in", "on", "manual", "guía", "libro", "historia", "combate", "periodismo"}
    alpha_toks = [t for t in toks if any(c.isalpha() for c in t)]
    if len(alpha_toks) < 2:
        return False
    # Reject title fragments that start/end with prepositions/articles/conjunctions (`"Manual De"`, `"Y Combate A Las"`)
    if alpha_toks[0].lower().strip(".,;:") in edge_stop or alpha_toks[-1].lower().strip(".,;:") in edge_stop:
        return False
    # Reject garbled vowel-starved OCR words (counting `y` as a vowel for names like Trotsky/Lynch)
    for t in alpha_toks:
        tl = t.lower().strip(".,;:")
        if tl in connectors or len(tl) <= 2:
            continue
        vowels = sum(1 for c in tl if c in "aeiouyáéíóúü")
        if len(tl) >= 4 and vowels / len(tl) < 0.22:
            return False
    if any(not (t[0].isupper() or t.lower() in connectors) for t in alpha_toks):
        # Allow all-caps names like "LEON TROTSKY"
        if not s.isupper():
            return False
    return True


_TITLE_CONT_TAIL_RE = re.compile(
    r"\b(?:de|del|la|las|el|los|y|e|a|en|por|para|con|un|una|al|the|of|and|to|for|in|an|on|with|des|du|et|les|le)\s*$",
    re.I,
)


def split_cover_title_and_author(lines: list[LineBox], ph: float) -> tuple[str, list[str]]:
    """Split sparse cover/title-page lines into `(title, [authors])` when size drops >= 18%.

    Uses visual bbox height (`y1 - y0`) whenever PDF font_size is missing/constant (e.g. ClearScan `fs=1.0`).
    """
    usable = []
    for ln in sorted(lines, key=lambda x: (x.y0, x.x0)):
        t = sanitize_metadata_title(ln.text)
        if not t or len(t) < 3:
            continue
        # Skip 1-2 letter publisher logos / stray monograms (e.g. `CM` misread as `E`) so they never skew `max_sz`
        if sum(1 for c in t if c.isalpha()) < 3:
            continue
        if re.search(r"^(?:front\s+cover|back\s+cover|previous\s+double\s+page|page\s*\d+|isbn|copyright|\d+$)", t, re.I):
            continue
        if ph > 0 and (ln.y0 < ph * 0.04 or ln.y1 > ph * 0.96) and len(t) <= 24:
            continue
        eff_sz = max(float(ln.font_size) if float(ln.font_size or 0) > 2.0 else 0.0, float(ln.y1 - ln.y0))
        if eff_sz <= 1.0:
            continue
        usable.append((eff_sz, ln.y0, t))
    if not usable or len(usable) > 12:
        return "", []

    # Check if smaller person-name lines (authors) sit *above* a clearly larger title block
    max_sz = max(x[0] for x in usable)
    first_tall_idx = next((i for i, x in enumerate(usable) if x[0] >= max_sz * 0.85), 0)
    pre_authors: list[str] = []
    start_idx = 0
    if first_tall_idx > 0:
        above = usable[:first_tall_idx]
        if all(x[0] <= max_sz * 0.78 for x in above) and all(_looks_like_person_name_line(x[2]) for x in above):
            pre_authors = [x[2].title() if x[2].isupper() else x[2] for x in above]
            start_idx = first_tall_idx

    title_parts: list[str] = []
    authors: list[str] = list(pre_authors)
    prev_sz = max_sz
    in_author_zone = False
    for sz, _y0, txt in usable[start_idx:]:
        # Check explicit "by/edited by/por"
        m_by = re.match(r"^(?:edited\s+(?:with\s+an\s+introduction\s+)?by|by|por)\s+(.+)$", txt, re.I)
        if m_by:
            cand_a = m_by.group(1).strip(" .,;:")
            if _looks_like_person_name_line(cand_a):
                authors.append(cand_a.title() if cand_a.isupper() else cand_a)
            in_author_zone = True
            continue
        # Size drop >= 18% relative to the last title line (or max title line)
        # Never treat a line following a dangling preposition/article ("Y COMBATE A LAS" -> "FAKE NEWS") as an author!
        prev_open_title = bool(title_parts and _TITLE_CONT_TAIL_RE.search(title_parts[-1]))
        if title_parts and not in_author_zone and not prev_open_title and sz <= prev_sz * 0.82:
            if _looks_like_person_name_line(txt):
                authors.append(txt.title() if txt.isupper() else txt)
                in_author_zone = True
                continue
        if not in_author_zone:
            if sz >= max_sz * 0.42 and not is_half_title_or_imprint_block(txt, allow_all_caps_title=False):
                title_parts.append(txt)
                prev_sz = min(prev_sz, sz)
        elif _looks_like_person_name_line(txt) and not authors:
            authors.append(txt.title() if txt.isupper() else txt)

    title_out = sanitize_metadata_title(" ".join(title_parts))
    return title_out, authors
_JUNK_BOOKMARK_RE = re.compile(
    r"^(?:[_-]?\d{1,6}(?:\.[a-z0-9]{2,4})?|(?:page|p[aá]g\.?|pag\.?|p\.|img|scan|fig|plate|sheet|leaf|folio)[_-]?\s*\d{1,6}(?:\.[a-z0-9]{2,4})?)$",
    re.I,
)
_BIBLIO_LINE_RE = re.compile(
    r"(?:\bdisponible\s+en\b|https?://|\bwww\.|\broutledge\b|\bdoi\s*:|\bpp?\.\s*\d+\s*[-–]\s*\d+|\bissn\b|\bisbn\b)",
    re.I,
)


def is_junk_metadata_title(raw: str) -> bool:
    """Return True if a PDF Title tag looks like a DTP/OS filename or placeholder."""
    s = unicodedata.normalize("NFC", raw or "").strip()
    if not s:
        return True
    alpha = [c for c in s if c.isalpha()]
    if len(alpha) < 2:
        return True
    if _JUNK_TITLE_EXT_RE.search(s) or _JUNK_TITLE_PREFIX_RE.search(s):
        return True
    if re.search(r"[:/\\][^ ]*\.(?:qxd|indd|pmd|doc|docx|pdf)\b", s, re.I):
        return True
    if " " not in s and ("_" in s or ":" in s) and re.search(r"\d|\.", s):
        return True
    return False


def is_junk_metadata_author(raw: str) -> bool:
    """Return True if a PDF Author tag or candidate looks like an OS account, stub, or heading."""
    s = unicodedata.normalize("NFC", raw or "").strip()
    if not s:
        return True
    low = re.sub(r"\s+", " ", s).lower().strip(" .,:;-–—")
    if low in _JUNK_AUTHORS:
        return True
    alpha = [c for c in s if c.isalpha()]
    if len(alpha) <= 2:
        return True
    if re.search(r"[\d!|]|https?://|www\.|@|\.(?:qxd|indd|doc|docx|pdf|jpg|png)$", s, re.I):
        return True
    if _JUNK_AUTHOR_WORD_RE.search(s) or _HALF_TITLE_IMPRINT_RE.search(s):
        return True
    # Reject garbled vowel-starved OCR words (counting `y` as vowel for names like Trotsky/Lynch)
    toks = [re.sub(r"[^a-záéíóúüñ]", "", t.lower()) for t in s.split()]
    toks = [t for t in toks if len(t) >= 4]
    if any(sum(1 for c in t if c in "aeiouyáéíóúü") / len(t) < 0.22 for t in toks):
        return True
    if any(re.match(r"^(?:mr|bx|cf|df|gz|kr|mrx|pz|qx|zr)", t) and len(t) >= 5 for t in toks):
        return True
    if len(s.split()) >= 4 and sum(1 for t in s.lower().split() if t in {"de", "la", "el", "un", "una", "del", "los", "las"}) >= 2:
        return True
    return False


def clean_filename_to_title(filename: str) -> str:
    """Turn a raw PDF filename into a clean, human-readable fallback title."""
    stem = re.sub(r"\.(?:pdf|epub)$", "", (filename or "").strip(), flags=re.I)
    # Strip common library/mirror parentheticals and Anna's Archive hashes
    stem = re.sub(r"\s*\((?:z-library|1lib|z-lib|libgen|anna)[^)]*\)", "", stem, flags=re.I)
    stem = re.sub(r"\s*--\s*(?:anna'?s?\s+archive|epublibre|[0-9a-f]{24,40}).*$", "", stem, flags=re.I)
    stem = re.sub(r"\s*[._]?(?:z-library|1lib|z-lib)(?:[._][a-z]{2,4})*", "", stem, flags=re.I)
    stem = re.sub(r"\s*,\s*$", "", stem)
    stem = stem.replace("+", " ").replace("_", " ")
    stem = re.sub(r"\s*--\s*", " — ", stem)
    stem = re.sub(r"\s*,\s*,+", ", ", stem)
    stem = re.sub(r"\s+", " ", stem).strip(" ._-–—,;")
    if not stem:
        return "Untitled"
    return stem[:140]


def infer_title_from_pdf_fonts(doc: Any, page_index: int = 0) -> tuple[str, str]:
    """Extract the largest-font title cluster from page 1 of a born-digital article/book."""
    from .pdf_backend import extract_page_lines_from_doc

    try:
        _pw, ph, lines = extract_page_lines_from_doc(doc, page_index)
    except Exception:
        return "", ""
    if not lines or ph <= 0:
        return "", ""

    hdr_noise_re = re.compile(
        r"^(?:n[°º]\s*\d+|vol\.?\s*\d+|issn\b|isbn\b|año\s*\d+|recibido\b|aceptado\b|doi\s*:|www\.|http|@|\d+$)",
        re.I,
    )
    cands = []
    for ln in sorted(lines, key=lambda x: (x.y0, x.x0)):
        txt = re.sub(r"\s+", " ", (ln.text or "")).strip(" |·•")
        if len(txt) < 4 or hdr_noise_re.search(txt):
            continue
        if ln.y0 < ph * 0.065 and len(txt) <= 24:
            continue
        alpha = [c for c in txt if c.isalpha()]
        if len(alpha) < 3 or (len(alpha) / max(1, len(txt))) < 0.55:
            continue
        cands.append((ln.font_size, ln.y0, txt))
    if not cands:
        return "", ""
    all_fs = sorted(c[0] for c in cands)
    med_fs = all_fs[len(all_fs) // 2]
    max_fs = max(c[0] for c in cands)
    if max_fs < max(11.5, med_fs * 1.18):
        return "", ""
    # Take the top contiguous block whose font size is within 90% of the dominant title font
    # (excluding tiny subtitle/journal masthead lines separated far below)
    top_lines = [c for c in cands if c[0] >= max_fs * 0.90 and c[1] <= ph * 0.55]
    if not top_lines:
        return "", ""
    cluster: list[tuple[float, float, str]] = [top_lines[0]]
    for item in top_lines[1:6]:
        if item[1] - cluster[-1][1] <= max(36.0, max_fs * 2.4):
            cluster.append(item)
        else:
            break
    joined = clean_catalog_title(" ".join(c[2] for c in cluster))
    if len(joined) >= 4 and not is_junk_metadata_title(joined):
        return joined[:180], f"pdf_font_heading_p{page_index + 1}"
    return "", ""


def infer_title_from_front_pages(front_texts: dict[int, str], fallback_filename: str = "") -> tuple[str, str]:
    """Infer a non-empty book/article title from early title pages or cleaned filename."""
    skip_re = re.compile(
        r"^(?:contents|table\s+of\s+contents|[ií]ndice|sumario|copyright|©|isbn|issn|"
        r"all\s+rights\s+reserved|derechos\s+reservados|first\s+edition|primera\s+edici[oó]n|"
        r"printed\s+in|impreso\s+en|published\s+by|publicado\s+por|edited\s+by|translated\s+by|"
        r"www\.|http|@|recibido|aceptado|front\s+cover|back\s+cover|previous\s+double\s+page|"
        r"vol\.\s*\d+|n[°º]\s*\d+|p[aá]g|page\s*\d+|\d+)$",
        re.I,
    )
    for pno in sorted(k for k in front_texts if 1 <= k <= 6):
        raw = (front_texts.get(pno) or "").strip()
        if not raw or len(raw) > 650:
            continue
        if TOC_HEAD_MULTILANG_RE.search(raw[:160]) or re.search(r"isbn\s*[:\-]?\s*[\dX\-]{10,}|copyright\s*©|dep[oó]sito\s+legal", raw, re.I):
            continue
        good_lines: list[str] = []
        for ln in raw.splitlines():
            cl = re.sub(r"\s+", " ", ln).strip(" |·•")
            if len(cl) < 4 or len(cl) > 120:
                continue
            if skip_re.search(cl):
                continue
            alpha = [c for c in cl if c.isalpha()]
            if len(alpha) < 3 or (len(alpha) / max(1, len(cl))) < 0.55:
                continue
            good_lines.append(cl)
            if len(good_lines) >= 4:
                break
        if good_lines:
            joined = clean_catalog_title(" ".join(good_lines))
            if len(joined) >= 4 and not is_junk_metadata_title(joined):
                return joined[:160], f"front_matter_page_{pno}"
    fb = clean_filename_to_title(fallback_filename)
    return fb, "cleaned_filename_fallback"


def filter_junk_bookmarks(bms: list[tuple[int, str, int]]) -> list[tuple[int, str, int]]:
    """Drop numeric/scan-filename PDF bookmarks (`_003`, `868`, `page_012`, `IMG_001`).

    If >= 70% of a bookmark list (>= 8 entries) consists of auto-generated page/scan
    labels, discard the entire list so it never pollutes chapter splitting or EPUB nav.
    """
    if not bms:
        return []
    junk_flags = [bool(_JUNK_BOOKMARK_RE.match((t or "").strip())) for _lvl, t, _pg in bms]
    if len(bms) >= 8 and (sum(junk_flags) / len(bms)) >= 0.70:
        return []
    return [bm for bm, is_j in zip(bms, junk_flags) if not is_j]


@dataclass
class TocEntry:
    title: str
    printed_page: int | None
    pdf_page: int | None
    level: int = 1
    raw: str = ""


@dataclass
class BookMetadata:
    title: str
    subtitle: str = ""
    authors: list[str] = field(default_factory=list)
    contributors: list[str] = field(default_factory=list)
    publisher: str = ""
    collection: str = ""
    edition: str = ""
    year: str = ""
    city: str = ""
    language: str = "es"
    isbn_primary: str = ""
    isbn_all: list[dict[str, str]] = field(default_factory=list)
    description: str = ""
    description_source: str = ""
    archive_url: str = ""
    subjects: list[str] = field(default_factory=list)
    provenance: list[str] = field(default_factory=list)


def isbn13_valid(digits: str) -> bool:
    d = re.sub(r"\D", "", digits)
    if len(d) != 13 or not d.startswith(("978", "979")):
        return False
    s = sum(int(d[i]) * (1 if i % 2 == 0 else 3) for i in range(12))
    check = (10 - (s % 10)) % 10
    return check == int(d[12])


def isbn10_valid(digits: str) -> bool:
    d = re.sub(r"[^0-9X]", "", digits.upper())
    if len(d) != 10:
        return False
    s = sum((10 - i) * (10 if d[i] == "X" else int(d[i])) for i in range(10))
    return s % 11 == 0


def normalize_author_name(raw: str) -> str:
    """Convert inverted library catalog forms like 'León, Luis L., 1890-1981' -> 'Luis L. León'."""
    s = unicodedata.normalize("NFC", raw).strip()
    s = re.sub(r",?\s*\d{4}\s*[-–]\s*\d{0,4}\s*\.?$", "", s).strip()
    if "," in s:
        parts = [p.strip() for p in s.split(",", 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            return f"{parts[1]} {parts[0]}"
    return s


def extract_isbns_from_text(text: str, source_label: str) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    for m in re.finditer(r"(?:ISBN(?:-1[03])?\s*[:\-]?\s*)?(97[89][-\s]?\d{1,5}[-\s]?\d{1,7}[-\s]?\d{1,6}[-\s]?\d)", text, re.I):
        raw = re.sub(r"\D", "", m.group(1))
        if isbn13_valid(raw) and raw not in seen:
            seen.add(raw)
            found.append({"isbn": raw, "source": source_label})
    for m in re.finditer(r"ISBN\s*[:\-]?\s*(\d{1,5}[-\s]\d{1,7}[-\s]\d{1,6}[-\s][\dXx])", text, re.I):
        raw = re.sub(r"[^0-9X]", "", m.group(1).upper())
        if len(raw) == 10 and isbn10_valid(raw) and raw not in seen:
            seen.add(raw)
            found.append({"isbn": raw, "source": source_label})
    return found


def textrank_summary(text: str, max_sentences: int = 4) -> str:
    """100% deterministic extractive TextRank summary (TF-IDF cosine + networkx PageRank)."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)) if 55 <= len(s.strip()) <= 360]
    if not sents:
        return re.sub(r"\s+", " ", text).strip()[:600]
    if len(sents) <= max_sentences:
        return " ".join(sents)

    stopwords = {
        "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por", "un", "para",
        "con", "no", "una", "su", "al", "lo", "como", "más", "pero", "sus", "le", "ya", "o",
        "este", "sí", "porque", "esta", "entre", "cuando", "muy", "sin", "sobre", "también",
        "me", "hasta", "hay", "donde", "quien", "desde", "todo", "nos", "durante", "todos",
        "uno", "les", "ni", "contra", "otros", "ese", "eso", "ante", "ellos", "e", "esto",
        "mí", "antes", "algunos", "qué", "unos", "yo", "otro", "otras", "otra", "él", "tanto",
        "esa", "estos", "mucho", "quienes", "nada", "muchos", "cual", "poco", "ella", "estar",
        "estas", "algunas", "algo", "nosotros", "mi", "mis", "tú", "te", "ti", "tu", "tus",
        "había", "fue", "era", "son", "ser", "han", "sido", "habían",
        "the", "and", "of", "to", "in", "that", "is", "was", "for", "with", "as", "his",
        "on", "be", "at", "by", "this", "had", "not", "are", "but", "from", "or", "have",
        "an", "they", "which", "one", "were", "their", "been", "would", "there", "will",
    }

    tok_lists = []
    df: Counter[str] = Counter()
    for s in sents[:80]:
        toks = [t.lower() for t in re.findall(r"[a-záéíóúüñ]{3,}", s) if t.lower() not in stopwords]
        tok_lists.append(toks)
        for t in set(toks):
            df[t] += 1

    n = len(tok_lists)
    vecs = []
    for toks in tok_lists:
        tf = Counter(toks)
        v = {t: c * math.log((n + 1) / (df[t] + 1)) for t, c in tf.items()}
        norm = math.sqrt(sum(val * val for val in v.values())) or 1.0
        vecs.append({t: val / norm for t, val in v.items()})

    g = nx.Graph()
    for i in range(n):
        g.add_node(i)
    for i in range(n):
        for j in range(i + 1, n):
            common = set(vecs[i]) & set(vecs[j])
            if not common:
                continue
            sim = sum(vecs[i][t] * vecs[j][t] for t in common)
            if sim > 0.05:
                g.add_edge(i, j, weight=sim)

    try:
        ranks = nx.pagerank(g, weight="weight")
    except Exception:
        ranks = {i: 1.0 / (i + 1) for i in range(n)}
    top_idxs = sorted(sorted(ranks, key=lambda k: ranks[k], reverse=True)[:max_sentences])
    return " ".join(sents[i] for i in top_idxs)


def is_alphabetical_name_index_page(text: str) -> bool:
    """Detect back-of-book alphabetical name/subject indexes so they aren't merged into Chapter TOC."""
    t = text or ""
    if NAME_INDEX_HEAD_RE.search(t[:400]):
        return True
    # Heuristic: heavy presence of `Surname, FirstName, 123, 456` or cross-ref `(V.: ...)` entries
    cross_refs = len(re.findall(r"\(\s*V\.?\s*:", t))
    comma_num_lists = len(re.findall(r"[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+,\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+.{0,28}\b\d{1,3},\s*\d{1,3}\b", t))
    return cross_refs >= 2 or comma_num_lists >= 5


def extract_back_cover_blurb(lines: list[LineBox], pw: float, ph: float, normalizer: SpanishNormalizer) -> str:
    """Extract clean publisher blurb from back cover, dropping vertical credits, barcodes, logos & addresses."""
    if not lines:
        return ""
    horiz = [
        ln for ln in lines
        if (ln.x1 - ln.x0) > max(35.0, (ln.y1 - ln.y0) * 1.4)
        and ln.conf >= 45.0
    ]
    # Reject printer's colophons and back-catalog / series link lists so they never masquerade as a publisher synopsis blurb
    full_low = " ".join(normalizer.normalize_line(ln.text) for ln in horiz).lower()
    bullet_lines = sum(1 for ln in horiz if ln.text.strip()[:1] in ("•", "\uf0b7", "\uf0a7", "▪", "◦"))
    if bullet_lines >= 4 and bullet_lines >= len(horiz) * 0.18:
        return ""
    if re.search(r"consulta\s+tambi[eé]n\s+nuestras\s+otras\s+series", full_low):
        return ""
    colophon_hits = len(re.findall(
        r"se\s+termin[oó]\s+de\s+imprimir|en\s+los\s+talleres\s+de|\bejemplares\b|"
        r"cuidaron\s+de\s+la\s+edici[oó]n|impreso\s+y\s+hecho\s+en|ach[eè]ve\s+d['’]imprimer|"
        r"impresso\s+em|typeset\s+in|printed\s+and\s+bound\s+in",
        full_low,
    ))
    if colophon_hits >= 2 and len(full_low) < 700:
        return ""
    skip_re = re.compile(
        r"(^9\s*78|^isbn|librer[ií]a\s+porr[uú]a|justo\s+sierra|ciudad\s+de\s+m[eé]xico|"
        r"editores\s+mexicanos\s+unidos|gobierno\s+federal|conaculta|direcci[oó]n\s+general\s+de\s+publicaciones|"
        r"fundaci[oó]n\s+televisa|lunwerg|cultura\s+al\s+alcance|desde\s+1900|d\.?\s*c\.?\s*public\s+library|"
        r"petworth\s+library|dclibrary|dise[nñ]o\s*:|fotograf[ií]a\s*:|la\s+edici[oó]n\s+de\s+esta\s+obra\s+ha\s+sido\s+posible|"
        r"se\s+termin[oó]\s+de\s+imprimir|en\s+los\s+talleres\s+de|\bejemplares\b|cuidaron\s+de\s+la\s+edici[oó]n)",
        re.I,
    )
    body_lines = []
    for ln in sorted(horiz, key=lambda x: (x.y0, x.x0)):
        t = normalizer.normalize_line(ln.text)
        if not t or len(t) < 4:
            continue
        if skip_re.search(t):
            continue
        if (ln.y1 - ln.y0) > ph * 0.036 and ln.y0 < ph * 0.35:
            continue
        alpha = [c for c in t if c.isalpha()]
        if alpha and sum(1 for c in alpha if c.isupper()) / len(alpha) > 0.78 and len(t) < 70:
            continue
        if len(alpha) / max(1, len(t)) < 0.62:
            continue
        if len(t) < 12 and not (t[0].islower() and t.endswith((".", "!", "?", "”", '"'))):
            continue
        body_lines.append((ln, t))

    if len(body_lines) < 4:
        return ""

    med_x0 = sorted(ln.x0 for ln, _ in body_lines)[len(body_lines) // 2]
    med_h = sorted((ln.y1 - ln.y0) for ln, _ in body_lines)[len(body_lines) // 2]
    prose_lines = [(ln, t) for ln, t in body_lines if abs(ln.x0 - med_x0) < pw * 0.25 and (ln.y1 - ln.y0) <= med_h * 1.45]
    if len(prose_lines) < 4:
        prose_lines = body_lines

    paras: list[str] = []
    cur = ""
    prev_ln: LineBox | None = None
    for ln, t in prose_lines:
        if prev_ln is None:
            cur = t
        else:
            dy = ln.y0 - prev_ln.y0
            indented = (ln.x0 - med_x0) > med_h * 0.6
            if dy > med_h * 2.2 or (indented and re.search(r"[.!?\"”]\s*$", cur)):
                if cur.strip():
                    paras.append(normalizer.clean_paragraph(cur))
                cur = t
            elif cur.endswith("-") and t and t[0].isalpha():
                cur = cur[:-1] + t
            else:
                cur = cur + " " + t
        prev_ln = ln
    if cur.strip():
        paras.append(normalizer.clean_paragraph(cur))

    good_paras = [p for p in paras if len(p) >= 60]
    blurb = "\n\n".join(good_paras)
    return blurb if len(blurb) >= 140 else ""


def parse_printed_toc(
    toc_lines_by_page: list[tuple[int, list[LineBox], float]],
    normalizer: SpanishNormalizer,
    offset: int | None,
    margin_hints_by_page: dict[int, dict[str, list[tuple[float, str]]]] | None = None,
    page_heights_by_page: dict[int, float] | None = None,
) -> list[TocEntry]:
    """Parse printed TOC pages (`ÍNDICE`, `ÍNDICE DE MATERIAS`, `Sumario`).

    Handles two common book-TOC layouts:
    1. Classic dotted-leader TOCs (`CAPÍTULO I. Cómo... ...... 1`), including wrapped multi-line entries.
    2. Modern author-annotated Sumarios, where the printed page number sits on the FIRST line.

    Optionally accepts bleed-suppressed margin OCR hints (`right_digits`, `left_roman`) per PDF page.
    """
    margin_hints_by_page = margin_hints_by_page or {}
    page_heights_by_page = page_heights_by_page or {}
    entries: list[TocEntry] = []
    pending_title = ""
    all_rows_flat: list[tuple[list[LineBox], str, int | None, str, float, str, bool, int | None]] = []
    toc_page_nos = {p for p, _l, _w in toc_lines_by_page}

    # Pre-detect repeating TOC-page running headers (including mixed-case headers spanning multiple TOC pages)
    toc_hdr_counts: Counter[str] = Counter()
    for _pno_h, _lns_h, _pw_h in toc_lines_by_page:
        _ph_h = page_heights_by_page.get(_pno_h, 0.0) or max((ln.y1 for ln in _lns_h), default=1.0)
        _top_lns = [ln for ln in _lns_h if (0.5 * (ln.y0 + ln.y1)) / max(1.0, _ph_h) < 0.095]
        _seen_th: set[str] = set()
        for _ln_h in _top_lns:
            _tk = re.sub(r"\s+", " ", re.sub(r"[^a-záéíóúüñ\s]+", " ", _ln_h.text.strip().lower())).strip()
            if len(_tk) >= 15 and _tk not in _seen_th:
                _seen_th.add(_tk)
                toc_hdr_counts[_tk] += 1
    repeated_toc_hdrs = {k for k, v in toc_hdr_counts.items() if v >= 2}
    _all_toc_fs = [ln.font_size for _p, _ls, _w in toc_lines_by_page for ln in _ls if ln.font_size and ln.font_size > 0]
    med_toc_fs = float(sorted(_all_toc_fs)[len(_all_toc_fs) // 2]) if _all_toc_fs else 0.0

    for pno, lines, pw in toc_lines_by_page:
        page_text = "\n".join(ln.text for ln in lines)
        if is_alphabetical_name_index_page(page_text):
            continue

        ph = page_heights_by_page.get(pno, 0.0) or max((ln.y1 for ln in lines), default=1.0)
        # Split horizontal 2-page spread TOC pages (e.g. `1224x792`) into left half then right half
        if is_horizontal_spread(lines, pw, ph):
            l_half, r_half = split_horizontal_spread_lines(lines, pw)
            sub_pages = [(l_half, pw * 0.5), (r_half, pw * 0.5)]
        else:
            sub_pages = [(lines, pw)]

        hints = margin_hints_by_page.get(pno, {})
        right_hints = hints.get("right_digits", [])
        left_hints = hints.get("left_roman", [])

        rows_with_pw: list[tuple[list[LineBox], float]] = []
        for sub_lines, sub_pw in sub_pages:
            sorted_ln = sorted(sub_lines, key=lambda l: (l.y0, l.x0))
            sub_rows: list[list[LineBox]] = []
            for ln in sorted_ln:
                if not sub_rows:
                    sub_rows.append([ln])
                    continue
                prev_row = sub_rows[-1]
                prev_yc = 0.5 * (prev_row[0].y0 + prev_row[0].y1)
                cur_yc = 0.5 * (ln.y0 + ln.y1)
                row_h = max(6.0, prev_row[0].y1 - prev_row[0].y0)
                if abs(cur_yc - prev_yc) <= row_h * 0.65:
                    prev_row.append(ln)
                else:
                    sub_rows.append([ln])
            for sr in sub_rows:
                rows_with_pw.append((sr, sub_pw))

        page_rows_start = len(all_rows_flat)
        saw_dot_on_page = False
        for row_idx, (row, pw) in enumerate(rows_with_pw):
            row.sort(key=lambda l: l.x0)
            row_yc_frac = (0.5 * (row[0].y0 + row[0].y1)) / max(1.0, ph)
            raw_joined = " ".join(l.text.strip() for l in row)
            joined = strip_leader_noise(normalizer.normalize_line(raw_joined))
            joined = re.sub(r"\s+", " ", joined).strip()
            if not joined:
                continue
            if _TOC_ONLY_HEADER_RE.match(joined):
                # Discard pre-heading colophon/editorial lines on a mixed TOC opener page (e.g. p.3 below colophon)
                if not saw_dot_on_page and len(all_rows_flat) > page_rows_start:
                    del all_rows_flat[page_rows_start:]
                continue
            if re.match(r"^\d{1,4}$", joined):
                continue
            # Skip running TOC page headers (e.g. `8BOOK TITLE...`, `10 BOOK TITLE...`)
            has_dot_leader = bool(re.search(r"(?:\.\s*){3,}|…|·{3,}|ooo|000", raw_joined, re.I))
            if has_dot_leader:
                saw_dot_on_page = True
            if (row_idx == 0 or row_yc_frac < 0.095) and not has_dot_leader:
                _row_nk = re.sub(r"\s+", " ", re.sub(r"[^a-záéíóúüñ\s]+", " ", raw_joined.lower())).strip()
                _row_fs = max((float(l.font_size or 0.0) for l in row), default=0.0)
                if _row_nk in repeated_toc_hdrs or (
                    row_yc_frac < 0.065 and med_toc_fs > 0 and 0 < _row_fs <= med_toc_fs * 0.80
                ):
                    continue
                m_hdr_run = re.match(r"^(?:\d{1,4}\s*)?([A-ZÁÉÍÓÚÜÑ][A-ZÁÉÍÓÚÜÑ\s:.,'’\"“-]{8,})(?:\s+\d{1,4})?$", joined)
                has_right_pg = len(row) >= 2 and bool(re.match(r"^\d{1,4}$", row[-1].text.strip())) and row[-1].x0 > pw * 0.56
                is_chap_prefix = bool(
                    re.match(
                        r"^(?:(?:[IVXLCDM]+|TIT|TII|IIl|Ill|I1|Il|1I|1l|lI)\.(?=\s|$)|(?:CAP[IÍ]TULO|CHAPTER|CHAPITRE|PARTE|PART|SECCI[OÓ]N|SECTION)\b)",
                        joined,
                        re.I,
                    )
                )
                if m_hdr_run and not has_right_pg and not is_chap_prefix:
                    alpha_h = [c for c in m_hdr_run.group(1) if c.isalpha()]
                    if alpha_h and (sum(1 for c in alpha_h if c.isupper()) / len(alpha_h)) >= 0.85:
                        continue

            page_num: int | None = None
            title_part = joined
            right_tok = row[-1].text.strip()
            if len(row) >= 2 and re.match(r"^\d{1,4}$", right_tok) and row[-1].x0 > pw * 0.56:
                pv = int(right_tok)
                if 1 <= pv <= 2000:
                    page_num = pv
                    title_part = strip_leader_noise(normalizer.normalize_line(" ".join(l.text.strip() for l in row[:-1])))
            else:
                m_slash_pg = re.search(r"\s*/\s*p[aá]g\.?\s*(\d{1,4})\s*$", joined, re.I)
                m_tail = None if m_slash_pg else re.search(
                    r"(?:(?:[ \t]+)?(?:[.…·,;:_]{2,}|[o0c]{3,})+[ \t.…·,;:_]*|[ \t]+)(\d{1,4}|[IVX]{1,5})\s*$",
                    joined,
                )
                if m_slash_pg:
                    pv = int(m_slash_pg.group(1))
                    if 1 <= pv <= 2000:
                        page_num = pv
                        title_part = joined[: m_slash_pg.start()].strip()
                elif m_tail:
                    cand = m_tail.group(1)
                    p_val = int(cand) if cand.isdigit() else roman_to_int(cand)
                    has_leader = bool(re.search(r"(?:\.\s*){2,}|…|·{2,}|ooo|000|\s{2,}", raw_joined[: max(0, len(raw_joined) - len(cand))]))
                    is_year_like = (1800 <= (p_val or 0) <= 2099) and not has_leader
                    if p_val is not None and 1 <= p_val <= 2000 and not is_year_like and (has_leader or row[-1].x1 > pw * 0.60):
                        page_num = p_val
                        title_part = joined[: m_tail.start()].strip()

            # Recover/cross-check right-margin digit OCR hints (300-DPI crop) for faint or misread page numbers.
            # Always prefer the closest vertical match inside the band, and store the candidate for monotonicity repair.
            best_rh_pv: int | None = None
            if right_hints:
                best_rh = min(
                    (h for h in right_hints if abs(h[0] - row_yc_frac) <= 0.016),
                    key=lambda h: abs(h[0] - row_yc_frac),
                    default=None,
                )
                if best_rh is not None:
                    pv_rh = int(best_rh[1])
                    if 1 <= pv_rh <= 2000:
                        best_rh_pv = pv_rh
            if page_num is None and best_rh_pv is not None:
                page_num = best_rh_pv

            # Recover faint Roman numeral prefix from targeted left-margin OCR hints
            roman_hint = ""
            if left_hints:
                best_lh = min(
                    (h for h in left_hints if abs(h[0] - row_yc_frac) <= 0.016),
                    key=lambda h: abs(h[0] - row_yc_frac),
                    default=None,
                )
                if best_lh is not None:
                    roman_hint = best_lh[1]

            title_part = re.sub(r"[\s.…·_]+$", "", title_part)
            title_part = re.sub(r"\s+(?:[o0c.…·,;:]{4,}|(?:oo|\.\.){2,}[a-z0-9.…]*)$", "", title_part, flags=re.I).strip()
            title_part = strip_leader_noise(title_part)
            # Never emit a bare TOC header word left after stripping its trailing page number
            if _TOC_ONLY_HEADER_RE.match(title_part):
                continue
            title_part = re.sub(r"^(?:C[aá][pr][iíft][rtu][uú][lL][oó]|CAP[IÍf][rRtTuU]?[Ll][O0]|CAP[IÍ]TUL[O0])\s+", "CAPÍTULO ", title_part, flags=re.I)
            title_part = re.sub(r"^CAPÍTULO\s+(?:Il|1I|1l|lI|11)\b", "CAPÍTULO II", title_part, flags=re.I)
            title_part = re.sub(r"^CAPÍTULO\s+(?:IM|IIl|Ill|111|IIIl|TII)\b", "CAPÍTULO III", title_part, flags=re.I)
            title_part = re.sub(r"^CAPÍTULO\s+[l1]\b", "CAPÍTULO I", title_part, flags=re.I)
            title_part = re.sub(r"^CAPÍTULO\s+([IVXLCDM]+)[.,]?\s*", lambda m: f"CAPÍTULO {m.group(1).upper()}. ", title_part, flags=re.I)
            title_part = re.sub(r"^(?:Il|I1|1I|1l|lI)\.\s+(?=[A-ZÁÉÍÓÚÑ])", "II. ", title_part)
            title_part = re.sub(r"^(?:IIl|Ill|II1|1II|IIIl|TII)\.\s+(?=[A-ZÁÉÍÓÚÑ])", "III. ", title_part)
            all_rows_flat.append((row, joined, page_num, title_part, float(row[0].x0), roman_hint, has_dot_leader, best_rh_pv))

    if not all_rows_flat:
        return entries

    # Cross-check non-monotonic parsed page numbers against 300-DPI right-margin hints (fixes e.g. `93` misread as `86` between 91 and 94)
    for idx_r in range(len(all_rows_flat)):
        _rw, _jn, _pg, _tp, _x0, _rm, _dl, _rh_pv = all_rows_flat[idx_r]
        if _pg is None or _rh_pv is None or _pg == _rh_pv:
            continue
        prev_pg = next((all_rows_flat[k][2] for k in range(idx_r - 1, -1, -1) if all_rows_flat[k][2] is not None), None)
        next_pg = next((all_rows_flat[k][2] for k in range(idx_r + 1, len(all_rows_flat)) if all_rows_flat[k][2] is not None), None)
        cur_ok = (prev_pg is None or _pg >= prev_pg) and (next_pg is None or _pg <= next_pg)
        rh_ok = (prev_pg is None or _rh_pv >= prev_pg) and (next_pg is None or _rh_pv <= next_pg)
        if not cur_ok and rh_ok:
            all_rows_flat[idx_r] = (_rw, _jn, _rh_pv, _tp, _x0, _rm, _dl, _rh_pv)

    num_rows = [r for r in all_rows_flat if r[2] is not None]
    dot_leader_rows = sum(1 for r in num_rows if r[6])
    base_x = min(r[4] for r in num_rows) if num_rows else 0.0
    sub_indented = sum(
        1 for i in range(1, len(all_rows_flat))
        if all_rows_flat[i][2] is None and all_rows_flat[i - 1][2] is not None and all_rows_flat[i][4] > base_x + 8.0
    )
    has_wrap_clues = sum(
        1 for r in all_rows_flat
        if r[2] is None and (r[3].endswith("-") or r[3].count("“") > r[3].count("”") or r[3].count('"') % 2 == 1)
    )
    first_has_num = bool(all_rows_flat and all_rows_flat[0][2] is not None)
    last_has_num = bool(all_rows_flat and all_rows_flat[-1][2] is not None)
    has_date_subtitles = sum(1 for r in all_rows_flat if r[2] is None and _TOC_DATE_OR_BYLINE_RE.match(r[3].strip()))
    sumario_style = (
        (sub_indented >= 2)
        and (has_wrap_clues == 0)
        and (dot_leader_rows < max(2, len(num_rows) // 3))
        and (has_date_subtitles < max(2, len(num_rows) // 3))
        and (first_has_num or not last_has_num)
    )

    _lvl1_re = re.compile(
        r"^(?:CAP[IÍ]TULO|CHAPTER|CHAPITRE|AGRADECIMIENTOS|ACKNOWLEDGEMENTS?|PR[OÓ]LOGO|PREFACE|PREFACIO|FOREWORD|"
        r"INTRODUCCI[OÓ]N|INTRODUCTION|PRESENTACI[OÓ]N|CONCLUSI[OÓ]N(?:ES)?|CONCLUSIONS?|EP[IÍ]LOGO|EPILOGUE|"
        r"CR[EÉ]DITOS|[IÍ]NDICE|PARTE|PART|(?:PRIMERA|SEGUNDA|TERCERA|CUARTA|QUINTA)\s+PARTE|"
        r"GLOSARIO|GLOSSARY|CRONOLOG[IÍ]A|APPENDIX|AP[EÉ]NDICE|BIBLIOGRAF[IÍ]A|BIBLIOGRAPHY|"
        r"INDEX|[IVXLCDM]+\.)",
        re.I,
    )

    if sumario_style:
        chap_prefix = ""
        for _row, joined, page_num, title_part, x0, _rh, _dl, _rh_pv in all_rows_flat:
            if not title_part:
                continue
            if re.match(r"^(?:CAP[IÍ]TULO|CHAPTER)\s+[IVXLCDM\d]+\.?$", title_part.strip(), re.I) and page_num is None:
                chap_prefix = title_part.strip().rstrip(".")
                continue
            if page_num is not None:
                full_t = f"{chap_prefix}. {title_part}" if chap_prefix else title_part
                chap_prefix = ""
                pdf_pg = (page_num + offset) if offset is not None else None
                lvl = 1 if _lvl1_re.match(full_t) else 2
                entries.append(TocEntry(title=full_t, printed_page=page_num, pdf_page=pdf_pg, level=lvl, raw=joined))
            elif entries and x0 > base_x + 6.0 and len(title_part) <= 90:
                prev_t = entries[-1].title
                unclosed_q = (prev_t.count('"') % 2 == 1) or (prev_t.count("“") > prev_t.count("”"))
                if prev_t.endswith("-") and title_part[0].isalpha():
                    entries[-1].title = f"{prev_t[:-1]}{title_part}"
                elif unclosed_q or title_part[0].islower():
                    entries[-1].title = f"{prev_t} {title_part}"
                elif len(prev_t) < 130:
                    entries[-1].title = f"{prev_t} — {title_part}"
        return entries

    def _dehyphen_join(prev: str, nxt: str) -> str:
        if not prev:
            return nxt
        if prev.endswith("-") and nxt and nxt[0].isalpha():
            return prev[:-1] + nxt
        return prev + " " + nxt

    pending_roman = ""
    for _row, joined, page_num, title_part, _x0, roman_hint, _dl, _rh_pv in all_rows_flat:
        if roman_hint and not pending_roman and not re.match(r"^(?:[IVXLCDM]+\.|CAP[IÍ]TULO|CHAPTER)", title_part, re.I):
            pending_roman = roman_hint
        if page_num is not None:
            full_title = _dehyphen_join(pending_title, title_part).strip()
            full_title = re.sub(r"\s+", " ", full_title)
            full_title = re.sub(r"^(?:L|l)\s+(?=[“\"'«*])", "I. ", full_title)
            full_title = re.sub(r"^(?:TL|TI|IL)\.?\s+(?=[“\"'«*])", "II. ", full_title)
            full_title = re.sub(r"^(?:TIT|TII|IIl|III)\.?\s+(?=[“\"'«*])", "III. ", full_title)
            full_title = re.sub(r"^1\.\s+(?=[A-ZÁÉÍÓÚÜÑ]{2,})", "I. ", full_title)
            full_title = re.sub(r"^(?:IT|TI|TL|Il|1I)\.\s+(?=[A-ZÁÉÍÓÚÜÑ]{2,})", "II. ", full_title)
            full_title = re.sub(r"^(?:TIT|TII|IIl)\.?\s+(?=[A-ZÁÉÍÓÚÜÑ]{2,})", "III. ", full_title)
            full_title = re.sub(r"^TV\.\s+(?=[A-ZÁÉÍÓÚÜÑ]{2,})", "IV. ", full_title)
            if pending_roman and not re.match(r"^(?:[IVXLCDM]+\.|CAP[IÍ]TULO|CHAPTER|PR[OÓ]LOGO)", full_title, re.I):
                full_title = f"{pending_roman} {full_title}"
            full_title = re.sub(r"\*{2,}\s*", "", full_title)
            full_title = re.sub(r"[«“”]\s*\.{1,4}\s*", "“...", full_title)
            full_title = re.sub(r"([“\"«])\s*[\*«“\.]{2,}\s*", r"\1...", full_title)
            full_title = re.sub(r'^"\s+', '"...', full_title)
            full_title = strip_leader_noise(full_title)
            if len(full_title) >= 3 and not _TOC_ONLY_HEADER_RE.match(full_title):
                pdf_pg = (page_num + offset) if offset is not None else None
                level = 1 if _lvl1_re.match(full_title) else 2
                entries.append(TocEntry(title=full_title, printed_page=page_num, pdf_page=pdf_pg, level=level, raw=joined))
            pending_title = ""
            pending_roman = ""
        else:
            # Attach standalone date/byline lines (e.g. `14 de abril de 2002`) to the previous entry
            # rather than prepending them onto the NEXT entry's title!
            if entries and not pending_title and _TOC_DATE_OR_BYLINE_RE.match(title_part.strip()):
                if len(entries[-1].title) < 160:
                    entries[-1].title = f"{entries[-1].title} — {title_part.strip()}"
                continue
            if len(title_part) >= 1 and not (re.search(r"\.\s*$", title_part) and len(title_part.split()) <= 2):
                pending_title = _dehyphen_join(pending_title, title_part).strip()
    from .recovery import enforce_roman_monotonicity

    enforce_roman_monotonicity(entries)
    return entries


def extract_metadata_cascade(
    forensics: BookForensics,
    pdf_doc: Any,
    ocr_back_lines: list[LineBox],
    front_texts: dict[int, str],
    colophon_texts: dict[int, str],
    normalizer: SpanishNormalizer,
) -> BookMetadata:
    """Assemble verified metadata with full source provenance (never blindly trusting filename/PDF tags)."""
    raw_title = forensics.metadata_clean.get("title", "")
    provenance_notes: list[str] = list(forensics.metadata_issues or [])
    if raw_title and (is_junk_metadata_title(raw_title) or is_truncated_title_string(raw_title)):
        provenance_notes.append(f"title from PDF metadata discarded as junk/truncated: '{raw_title}'")
        cleaned_title = ""
    else:
        cleaned_title = sanitize_metadata_title(raw_title)

    if not cleaned_title:
        inferred_t, t_src = "", ""
        if pdf_doc is not None and forensics.pages and forensics.pages[0].born_digital_text and forensics.pages[0].chars >= 400:
            inferred_t, t_src = infer_title_from_pdf_fonts(pdf_doc, page_index=0)
        if not inferred_t:
            inferred_t, t_src = infer_title_from_front_pages(front_texts, fallback_filename=getattr(forensics, "filename", ""))
        cleaned_title = inferred_t
        provenance_notes.append(f"title inferred via {t_src}: '{cleaned_title}'")

    sample_lang_txt = "\n".join(v for _, v in sorted(front_texts.items()))
    detected_lang = detect_document_language(sample_lang_txt, default="es")

    meta = BookMetadata(
        title=cleaned_title,
        language=detected_lang,
        archive_url=forensics.source_archive_url or "",
        provenance=provenance_notes,
    )

    raw_author = forensics.metadata_clean.get("author", "")
    if raw_author:
        norm_a = normalize_author_name(raw_author)
        if is_junk_metadata_author(raw_author) or is_junk_metadata_author(norm_a):
            meta.provenance.append(f"author from PDF metadata discarded as junk/generic: '{raw_author}'")
        else:
            meta.authors.append(norm_a)
            meta.provenance.append(f"author from PDF metadata normalized: '{raw_author}' -> '{meta.authors[-1]}'")

    n_pages = len(pdf_doc)
    last_rgb = render_page_rgb(pdf_doc, n_pages - 1, dpi=200)
    barcodes = extract_barcodes(last_rgb)
    for bc in barcodes:
        if bc["format"] == "EAN13" and isbn13_valid(bc["text"]):
            meta.isbn_all.append({"isbn": bc["text"], "source": f"back_cover_barcode (pdf p.{n_pages})"})
            meta.provenance.append(f"Decoded valid EAN-13 ISBN barcode on back cover: {bc['text']}")

    for pno, txt in colophon_texts.items():
        for rec in extract_isbns_from_text(txt, f"colophon (pdf p.{pno})"):
            if all(r["isbn"] != rec["isbn"] for r in meta.isbn_all):
                meta.isbn_all.append(rec)
                meta.provenance.append(f"Extracted valid ISBN from colophon pdf p.{pno}: {rec['isbn']}")

    if meta.isbn_all:
        col_isbns = [r["isbn"] for r in meta.isbn_all if r["source"].startswith("colophon")]
        meta.isbn_primary = col_isbns[0] if col_isbns else meta.isbn_all[0]["isbn"]

    last_page = pdf_doc[n_pages - 1]
    try:
        pw, ph = last_page.get_size()
    finally:
        last_page.close()
    blurb = extract_back_cover_blurb(ocr_back_lines, float(pw), float(ph), normalizer)
    if blurb:
        meta.description = blurb
        meta.description_source = f"back_cover_blurb (pdf p.{n_pages})"
        meta.provenance.append(f"Description extracted from back cover ({len(blurb)} chars)")
    else:
        # Exclude TOC / index / `Pág. N`-dense pages from TextRank front-matter synopsis
        clean_front_chunks: list[str] = []
        for _fpno, fv in sorted(front_texts.items()):
            if not fv or TOC_HEAD_MULTILANG_RE.search(fv) or is_alphabetical_name_index_page(fv):
                continue
            if len(re.findall(r"(?:\.\s*){4,}\s*\d+", fv)) >= 2:
                continue
            if len(re.findall(r"(?:/\s*)?p[aá]g\.?\s*\d+", fv, re.I)) >= 3:
                continue
            clean_front_chunks.extend(ln for ln in fv.splitlines() if not _BIBLIO_LINE_RE.search(ln))
        combined_front = "\n".join(clean_front_chunks)
        if len(combined_front) >= 250:
            meta.description = textrank_summary(combined_front, max_sentences=4)
            meta.description_source = "extractive_textrank_front_matter"
            meta.provenance.append("Description generated via deterministic TextRank over front matter")

    if meta.description:
        cleaned_desc = re.sub(r"\b(?:[A-Z]{2,6}\s+Librar(?:y|ies)|WITHDRAWN)\s*[A-Za-z0-9_-]{0,16}\b", "", meta.description, flags=re.I)
        cleaned_desc = re.sub(r"https?://archive\.org/\S+", "", cleaned_desc, flags=re.I)
        cleaned_desc = re.sub(r"\b([A-Za-záéíóúüñ]{2,})-\s+([a-záéíóúüñ]{2,})\b", r"\1\2", cleaned_desc)
        cleaned_desc = normalizer.clean_paragraph(cleaned_desc)
        meta.description = re.sub(r"\s+", " ", cleaned_desc).strip()
    return meta
