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
from .layout import roman_to_int
from .normalize import SpanishNormalizer, clean_catalog_title, strip_leader_noise
from .ocr import LineBox
from .vision import extract_barcodes, render_page_rgb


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
    skip_re = re.compile(
        r"(^9\s*78|^isbn|librer[ií]a\s+porr[uú]a|justo\s+sierra|ciudad\s+de\s+m[eé]xico|"
        r"editores\s+mexicanos\s+unidos|gobierno\s+federal|conaculta|direcci[oó]n\s+general\s+de\s+publicaciones|"
        r"fundaci[oó]n\s+televisa|lunwerg|cultura\s+al\s+alcance|desde\s+1900|d\.?\s*c\.?\s*public\s+library|"
        r"petworth\s+library|dclibrary|dise[nñ]o\s*:|fotograf[ií]a\s*:|la\s+edici[oó]n\s+de\s+esta\s+obra\s+ha\s+sido\s+posible)",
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
    all_rows_flat: list[tuple[list[LineBox], str, int | None, str, float, str]] = []

    for pno, lines, pw in toc_lines_by_page:
        page_text = "\n".join(ln.text for ln in lines)
        if is_alphabetical_name_index_page(page_text):
            continue

        ph = page_heights_by_page.get(pno, 0.0) or max((ln.y1 for ln in lines), default=1.0)
        hints = margin_hints_by_page.get(pno, {})
        right_hints = hints.get("right_digits", [])
        left_hints = hints.get("left_roman", [])

        sorted_ln = sorted(lines, key=lambda l: (l.y0, l.x0))
        rows: list[list[LineBox]] = []
        for ln in sorted_ln:
            if not rows:
                rows.append([ln])
                continue
            prev_row = rows[-1]
            prev_yc = 0.5 * (prev_row[0].y0 + prev_row[0].y1)
            cur_yc = 0.5 * (ln.y0 + ln.y1)
            row_h = max(6.0, prev_row[0].y1 - prev_row[0].y0)
            if abs(cur_yc - prev_yc) <= row_h * 0.65:
                prev_row.append(ln)
            else:
                rows.append([ln])

        for row in rows:
            row.sort(key=lambda l: l.x0)
            row_yc_frac = (0.5 * (row[0].y0 + row[0].y1)) / max(1.0, ph)
            raw_joined = " ".join(l.text.strip() for l in row)
            joined = strip_leader_noise(normalizer.normalize_line(raw_joined))
            joined = re.sub(r"\s+", " ", joined).strip()
            if not joined:
                continue
            if re.match(r"^(?:\d{1,4}\s+)?(?:[ií]ndice(?:\s+de\s+materias)?|sumario|contenido|p[aá]g\.?)\s*$", joined, re.I):
                continue
            if re.match(r"^\d{1,4}$", joined):
                continue

            page_num: int | None = None
            title_part = joined
            right_tok = row[-1].text.strip()
            if len(row) >= 2 and re.match(r"^\d{1,4}$", right_tok) and row[-1].x0 > pw * 0.62:
                pv = int(right_tok)
                if 1 <= pv <= 900:
                    page_num = pv
                    title_part = strip_leader_noise(normalizer.normalize_line(" ".join(l.text.strip() for l in row[:-1])))
            else:
                m_tail = re.search(r"(?:[\s.…·,;:_o0c]{2,}|\s+)(\d{1,4}|[IVX]{1,5})\s*$", joined)
                if m_tail:
                    cand = m_tail.group(1)
                    p_val = int(cand) if cand.isdigit() else roman_to_int(cand)
                    has_leader = bool(re.search(r"[.…·]{2,}|ooo|000|\s{2,}", joined[: m_tail.start() + 3]))
                    if p_val is not None and 1 <= p_val <= 900 and (has_leader or row[-1].x1 > pw * 0.72):
                        page_num = p_val
                        title_part = joined[: m_tail.start()].strip()

            # Check targeted right-margin digit OCR hints if page number was hidden by faint bleed-through
            if page_num is None and right_hints:
                for hy, hval in right_hints:
                    if abs(hy - row_yc_frac) <= 0.014:
                        pv = int(hval)
                        if 1 <= pv <= 900:
                            page_num = pv
                            break

            # Recover faint Roman numeral prefix from targeted left-margin OCR hints
            roman_hint = ""
            if left_hints:
                for hy, rval in left_hints:
                    if abs(hy - row_yc_frac) <= 0.014:
                        roman_hint = rval
                        break

            title_part = re.sub(r"[\s.…·_]+$", "", title_part)
            title_part = re.sub(r"\s+(?:[o0c.…·,;:]{4,}|(?:oo|\.\.){2,}[a-z0-9.…]*)$", "", title_part, flags=re.I).strip()
            title_part = strip_leader_noise(title_part)
            title_part = re.sub(r"^(?:C[aá][pr][iíft][rtu][uú][lL][oó]|CAP[IÍf][rRtTuU]?[Ll][O0]|CAP[IÍ]TUL[O0])\s+", "CAPÍTULO ", title_part, flags=re.I)
            title_part = re.sub(r"^CAPÍTULO\s+(?:Il|1I|1l|lI|11)\b", "CAPÍTULO II", title_part, flags=re.I)
            title_part = re.sub(r"^CAPÍTULO\s+(?:IM|IIl|Ill|111|IIIl|TII)\b", "CAPÍTULO III", title_part, flags=re.I)
            title_part = re.sub(r"^CAPÍTULO\s+[l1]\b", "CAPÍTULO I", title_part, flags=re.I)
            title_part = re.sub(r"^CAPÍTULO\s+([IVXLCDM]+)[.,]?\s*", lambda m: f"CAPÍTULO {m.group(1).upper()}. ", title_part, flags=re.I)
            all_rows_flat.append((row, joined, page_num, title_part, float(row[0].x0), roman_hint))

    if not all_rows_flat:
        return entries

    num_rows = [r for r in all_rows_flat if r[2] is not None]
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
    sumario_style = (sub_indented >= 2) and (has_wrap_clues == 0) and (first_has_num or not last_has_num)

    if sumario_style:
        chap_prefix = ""
        for _row, joined, page_num, title_part, x0, _rh in all_rows_flat:
            if not title_part:
                continue
            if re.match(r"^CAP[IÍ]TULO\s+[IVXLCDM]+\.?$", title_part.strip(), re.I) and page_num is None:
                chap_prefix = title_part.strip().rstrip(".")
                continue
            if page_num is not None:
                full_t = f"{chap_prefix}. {title_part}" if chap_prefix else title_part
                chap_prefix = ""
                pdf_pg = (page_num + offset) if offset is not None else None
                entries.append(TocEntry(title=full_t, printed_page=page_num, pdf_page=pdf_pg, level=1, raw=joined))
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
    for _row, joined, page_num, title_part, _x0, roman_hint in all_rows_flat:
        if roman_hint and not pending_roman and not re.match(r"^(?:[IVXLCDM]+\.|CAP[IÍ]TULO)", title_part, re.I):
            pending_roman = roman_hint
        if page_num is not None:
            full_title = _dehyphen_join(pending_title, title_part).strip()
            full_title = re.sub(r"\s+", " ", full_title)
            full_title = re.sub(r"^(?:L|l)\s+(?=[“\"'«*])", "I. ", full_title)
            full_title = re.sub(r"^(?:TL|TI|IL)\.?\s+(?=[“\"'«*])", "II. ", full_title)
            full_title = re.sub(r"^(?:TIT|TII|IIl|III)\.?\s+(?=[“\"'«*])", "III. ", full_title)
            if pending_roman and not re.match(r"^(?:[IVXLCDM]+\.|CAP[IÍ]TULO|PR[OÓ]LOGO)", full_title, re.I):
                full_title = f"{pending_roman} {full_title}"
            full_title = re.sub(r"\*{2,}\s*", "", full_title)
            full_title = re.sub(r"[«“”]\s*\.{1,4}\s*", "“...", full_title)
            full_title = re.sub(r"([“\"«])\s*[\*«“\.]{2,}\s*", r"\1...", full_title)
            full_title = re.sub(r'^"\s+', '"...', full_title)
            full_title = strip_leader_noise(full_title)
            if len(full_title) >= 3:
                pdf_pg = (page_num + offset) if offset is not None else None
                level = (
                    1
                    if re.match(
                        r"^(?:CAP[IÍ]TULO|PR[OÓ]LOGO|INTRODUCCI[OÓ]N|PRESENTACI[OÓ]N|CR[EÉ]DITOS|[IÍ]NDICE|PARTE|[IVX]+\.)",
                        full_title,
                        re.I,
                    )
                    else 2
                )
                entries.append(TocEntry(title=full_title, printed_page=page_num, pdf_page=pdf_pg, level=level, raw=joined))
            pending_title = ""
            pending_roman = ""
        else:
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
    meta = BookMetadata(
        title=clean_catalog_title(raw_title),
        archive_url=forensics.source_archive_url or "",
    )
    if forensics.metadata_issues:
        meta.provenance.extend(forensics.metadata_issues)

    raw_author = forensics.metadata_clean.get("author", "")
    if raw_author:
        meta.authors.append(normalize_author_name(raw_author))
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
        combined_front = "\n".join(v for _, v in sorted(front_texts.items()))
        if len(combined_front) >= 250:
            meta.description = textrank_summary(combined_front, max_sentences=4)
            meta.description_source = "extractive_textrank_front_matter"
            meta.provenance.append("Description generated via deterministic TextRank over front matter")

    return meta
