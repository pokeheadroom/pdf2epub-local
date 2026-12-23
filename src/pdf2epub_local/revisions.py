"""Coherence review export, iterative EPUB revision, recurring entity registry, and genre dictionaries.

Zero-LLM core: identifies low-confidence OCR suspects AND out-of-vocabulary
historical figures, organizations, and cultural/domain terms, tracks recurring
proper entities across the full text (marked ``no_translate: true`` with OCR
alias mappings), exports a structured JSON contract (``review_flags.json``) for
external LLM/agent or human review, applies approved revisions + entity alias
normalizations back into the EPUB 3, and saves verified terms and entities into
genre-scoped local dictionaries for future conversions.
"""

from __future__ import annotations

import json
import re
import time
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .normalize import SpanishNormalizer

_WORD_TOKEN_RE = re.compile(r"\b[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,}\b")
_MIXED_CASE_INNER_RE = re.compile(
    r"^[a-záéíóúüñ]+[A-ZÁÉÍÓÚÜÑ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ]*$"
    r"|^[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+[A-ZÁÉÍÓÚÜÑ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ]*$"
)
_DOT_LEADER_GARBLE_RE = re.compile(r"[a-z]{14,}")
_PARA_RE = re.compile(r"(<p\b[^>]*>)(.*?)(</p>)", re.S | re.I)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_PAGEBREAK_RE = re.compile(r'epub:type="pagebreak"[^>]*title="([^"]+)"', re.I)
_ROMAN_RE = re.compile(r"^[IVXLCDM]{1,7}$")



SENSITIVITY_PROFILES: dict[str, dict[str, Any]] = {
    "balanced": {
        "min_token_len": 4,
        "min_entity_recurrence": 2,
        "flag_short_acronyms": False,
        "description": "Default balanced sensitivity: flags OCR artifacts, mixed-case errors, and OOV historical/cultural terms (>=4 chars) while skipping common <=3-char acronyms.",
    },
    "strict": {
        "min_token_len": 3,
        "min_entity_recurrence": 1,
        "flag_short_acronyms": True,
        "description": "High sensitivity: flags shorter (>=3-char) OOV tokens and single-occurrence proper names for exhaustive proofing.",
    },
    "relaxed": {
        "min_token_len": 5,
        "min_entity_recurrence": 3,
        "flag_short_acronyms": False,
        "description": "Low noise: focuses on longer (>=5-char) OOV words and high-recurrence (>=3) entities.",
    },
}

_WIKIDATA_UA = "pdf2epub-local/1.0 (https://github.com/pokeheadroom/pdf2epub-local)"


def verify_entity_wikidata(
    name: str,
    *,
    language: str = "es",
    timeout: float = 8.0,
) -> dict[str, Any] | None:
    """Opt-in lookup of a historical figure, organization, or place via Wikidata CC0 API."""
    q = name.strip()
    if not q:
        return None
    params = urllib.parse.urlencode(
        {
            "action": "wbsearchentities",
            "search": q,
            "language": language,
            "uselang": language,
            "format": "json",
            "limit": "3",
        }
    )
    url = f"https://www.wikidata.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": _WIKIDATA_UA, "Accept": "application/json"})
    payload: dict[str, Any] | None = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if isinstance(data, dict) and "search" in data:
                        payload = data
                        break
        except Exception:
            pass
        if attempt == 0:
            time.sleep(0.6)
    if not payload:
        return None

    hits = payload.get("search") or []
    if not hits:
        return None
    top = hits[0]
    candidates = [
        {
            "authority_id": f"wikidata:{h.get('id', '')}",
            "label": str(h.get("label") or ""),
            "description": str(h.get("description") or ""),
        }
        for h in hits[:3]
        if h.get("id")
    ]
    return {
        "authority": "wikidata",
        "authority_id": f"wikidata:{top.get('id', '')}",
        "label": str(top.get("label") or q),
        "description": str(top.get("description") or ""),
        "concepturi": str(top.get("concepturi") or ""),
        "aliases": [str(a) for a in (top.get("aliases") or [])[:6]],
        "candidates": candidates,
        "verified": True,
    }


def verify_entities_via_wikidata(
    entities: list[dict[str, Any]],
    *,
    language: str = "es",
    limit: int = 15,
    timeout: float = 8.0,
    delay_s: float = 0.35,
) -> list[dict[str, Any]]:
    """Enrich top recurring entity_registry entries with Wikidata CC0 authority records."""
    cache: dict[str, dict[str, Any] | None] = {}
    enriched: list[dict[str, Any]] = []
    queried = 0
    for ent in entities:
        item = dict(ent)
        canon = str(item.get("canonical", "")).strip()
        if canon and queried < limit:
            key = canon.lower()
            if key not in cache:
                if queried > 0 and delay_s > 0:
                    time.sleep(delay_s)
                cache[key] = verify_entity_wikidata(canon, language=language, timeout=timeout)
                queried += 1
            hit = cache[key]
            if hit:
                item["authority_id"] = hit["authority_id"]
                item["authority_label"] = hit["label"]
                item["authority_description"] = hit["description"]
                if len(hit.get("candidates") or []) > 1:
                    item["authority_candidates"] = hit["candidates"]
                item["verified"] = True
                if not item.get("notes") and hit["description"]:
                    item["notes"] = hit["description"]
        enriched.append(item)
    return enriched

def default_dict_dir() -> Path:
    return Path.home() / ".pdf2epub_local" / "dictionaries"


def _slugify_genre(genre: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", genre.strip().lower()).strip("_")
    return slug or "general"


@dataclass
class RecurringEntity:
    canonical: str
    entity_type: str  # "historical_figure" | "organization" | "place" | "domain_term"
    recurrence_count: int = 1
    aliases: list[str] = field(default_factory=list)
    no_translate: bool = True
    notes: str = ""


def load_genre_dictionary(genres: list[str] | None, *, dict_dir: Path | None = None) -> set[str]:
    """Load lowercase canonical terms (including entity registry names) from genre JSON files."""
    if not genres:
        return set()
    base = Path(dict_dir) if dict_dir else default_dict_dir()
    vocab: set[str] = set()
    for g in genres:
        p = base / f"{_slugify_genre(g)}.json"
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            for term in data.get("terms", []):
                if isinstance(term, str) and term.strip():
                    vocab.add(term.strip().lower())
            for ent in data.get("entity_registry", []):
                if isinstance(ent, dict) and str(ent.get("canonical", "")).strip():
                    canon = str(ent["canonical"]).strip()
                    vocab.add(canon.lower())
                    for part in canon.split():
                        if len(part) >= 2:
                            vocab.add(part.lower())
        except Exception:
            continue
    return vocab


def load_genre_entity_aliases(genres: list[str] | None, *, dict_dir: Path | None = None) -> dict[str, str]:
    """Load OCR alias -> canonical entity mappings from genre dictionaries."""
    if not genres:
        return {}
    base = Path(dict_dir) if dict_dir else default_dict_dir()
    aliases: dict[str, str] = {}
    for g in genres:
        p = base / f"{_slugify_genre(g)}.json"
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            for ent in data.get("entity_registry", []):
                if not isinstance(ent, dict):
                    continue
                canon = str(ent.get("canonical", "")).strip()
                if not canon:
                    continue
                for alias in ent.get("aliases", []):
                    a = str(alias).strip()
                    if a and a != canon:
                        aliases[a] = canon
        except Exception:
            continue
    return aliases


def save_terms_to_genre_dictionary(
    genre: str,
    terms: list[str],
    *,
    entities: list[dict[str, Any]] | None = None,
    dict_dir: Path | None = None,
) -> Path:
    """Merge new canonical terms and recurring historical/org entities into a genre JSON file."""
    base = Path(dict_dir) if dict_dir else default_dict_dir()
    base.mkdir(parents=True, exist_ok=True)
    slug = _slugify_genre(genre)
    target = base / f"{slug}.json"
    existing_terms: set[str] = set()
    existing_entities: dict[str, dict[str, Any]] = {}

    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            existing_terms = {str(t).strip() for t in data.get("terms", []) if str(t).strip()}
            for ent in data.get("entity_registry", []):
                if isinstance(ent, dict) and str(ent.get("canonical", "")).strip():
                    k = str(ent["canonical"]).strip().lower()
                    existing_entities[k] = dict(ent)
        except Exception:
            existing_terms = set()
            existing_entities = {}

    for t in terms:
        clean = t.strip()
        if clean:
            existing_terms.add(clean)

    for ent in entities or []:
        canon = str(ent.get("canonical", "")).strip()
        if not canon:
            continue
        k = canon.lower()
        prev = existing_entities.get(k)
        new_aliases = [str(a).strip() for a in (ent.get("aliases") or []) if str(a).strip() and str(a).strip() != canon]
        if prev:
            merged_aliases = sorted(set(prev.get("aliases") or []) | set(new_aliases))
            prev["aliases"] = merged_aliases
            if ent.get("entity_type"):
                prev["entity_type"] = str(ent["entity_type"])
            if ent.get("notes"):
                prev["notes"] = str(ent["notes"])
            prev["no_translate"] = True
        else:
            existing_entities[k] = {
                "canonical": canon,
                "entity_type": str(ent.get("entity_type") or "historical_figure"),
                "aliases": sorted(set(new_aliases)),
                "no_translate": True,
                "notes": str(ent.get("notes") or ""),
            }
        existing_terms.add(canon)

    payload = {
        "schema_version": 2,
        "genre": slug,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "term_count": len(existing_terms),
        "entity_count": len(existing_entities),
        "terms": sorted(existing_terms, key=lambda s: s.lower()),
        "entity_registry": sorted(existing_entities.values(), key=lambda e: e["canonical"].lower()),
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


@dataclass
class ReviewFlag:
    id: str
    token: str
    category: str  # "historical_cultural_oov" | "mixed_case_artifact" | "ocr_suspect"
    estimated_real_word: bool
    confidence: float
    epub_file: str
    paragraph_index: int
    page_hint: str | None
    context_snippet: str
    suggested_candidates: list[str]
    genre_tags: list[str]
    resolution: dict[str, str]


def _extract_opf_subjects(zf: zipfile.ZipFile) -> list[str]:
    for name in zf.namelist():
        if name.endswith(".opf"):
            raw = zf.read(name).decode("utf-8", errors="replace")
            return [m.strip() for m in re.findall(r"<dc:subject[^>]*>(.*?)</dc:subject>", raw, re.S | re.I) if m.strip()]
    return []


def _simple_candidates(token: str, known_vocab: set[str], max_candidates: int = 3) -> list[str]:
    """Fast 1-edit candidate lookup against the loaded dictionary (zero heavy deps)."""
    low = token.lower()
    if len(low) < 3 or len(low) > 22:
        return []
    hits: list[str] = []
    alphabet = "abcdefghijklmnopqrstuvwxyzáéíóúüñ"
    seen: set[str] = set()
    for i in range(len(low)):
        cand = low[:i] + low[i + 1 :]
        if cand in known_vocab and cand not in seen:
            seen.add(cand)
            hits.append(cand)
            if len(hits) >= max_candidates:
                return hits
    for i in range(len(low)):
        prefix, suffix = low[:i], low[i + 1 :]
        for ch in alphabet:
            if ch == low[i]:
                continue
            cand = prefix + ch + suffix
            if cand in known_vocab and cand not in seen:
                seen.add(cand)
                hits.append(cand)
                if len(hits) >= max_candidates:
                    return hits
    return hits


def export_review_flags(
    epub_path: Path,
    out_json: Path | None = None,
    *,
    genre_tags: list[str] | None = None,
    dict_dir: Path | None = None,
    max_flags: int = 500,
    sensitivity: str = "balanced",
    verify_entities: bool = False,
    authority_lang: str = "es",
) -> dict[str, Any]:
    """Scan an EPUB3 for low-confidence OCR suspects and recurring historical/cultural entities."""
    epub_path = Path(epub_path)
    prof_key = sensitivity.strip().lower()
    if prof_key not in SENSITIVITY_PROFILES:
        raise ValueError(f"Unknown sensitivity '{sensitivity}'. Choose from: {', '.join(SENSITIVITY_PROFILES)}")
    prof = SENSITIVITY_PROFILES[prof_key]
    min_tok_len = int(prof["min_token_len"])
    min_ent_rec = int(prof["min_entity_recurrence"])
    flag_short_acr = bool(prof["flag_short_acronyms"])
    norm = SpanishNormalizer(enable_symspell=False)
    base_vocab: set[str] = {str(k).lower() for k in getattr(norm, "words", {}).keys()}

    flags: list[ReviewFlag] = []
    proper_entity_counts: Counter[str] = Counter()
    org_entity_counts: Counter[str] = Counter()

    with zipfile.ZipFile(epub_path, "r") as zf:
        opf_subjects = _extract_opf_subjects(zf)
        merged_genres = list(dict.fromkeys([*(genre_tags or []), *opf_subjects]))
        custom_vocab = load_genre_dictionary(merged_genres, dict_dir=dict_dir)
        known_aliases = load_genre_entity_aliases(merged_genres, dict_dir=dict_dir)
        known_vocab = base_vocab | custom_vocab

        xhtml_files = sorted(
            n for n in zf.namelist()
            if n.endswith(".xhtml") and not n.endswith(("nav.xhtml", "cover.xhtml", "title.xhtml"))
        )
        flag_counter = 0

        for xname in xhtml_files:
            raw = zf.read(xname).decode("utf-8", errors="replace")
            current_page: str | None = None
            for p_idx, m in enumerate(_PARA_RE.finditer(raw), start=1):
                inner_html = m.group(2)
                pb = _PAGEBREAK_RE.search(inner_html)
                if pb:
                    current_page = pb.group(1)
                plain = re.sub(r"\s+", " ", _TAG_STRIP_RE.sub(" ", inner_html)).strip()
                if not plain:
                    continue

                seen_in_para: set[str] = set()
                for tm in _WORD_TOKEN_RE.finditer(plain):
                    tok = tm.group(0)
                    low = tok.lower()

                    # Track recurring capitalized figures & uppercase orgs across the full text
                    if tok.isupper() and len(tok) >= 3 and not _ROMAN_RE.match(tok):
                        org_entity_counts[tok] += 1
                    elif tok[0].isupper() and not tok.isupper() and len(tok) >= 4 and not norm.is_known_word(low):
                        proper_entity_counts[tok] += 1

                    # Check if token is a known OCR alias from the genre entity registry
                    if tok in known_aliases:
                        flag_counter += 1
                        start_c = max(0, tm.start() - 60)
                        end_c = min(len(plain), tm.end() + 60)
                        flags.append(
                            ReviewFlag(
                                id=f"flag_{flag_counter:04d}",
                                token=tok,
                                category="ocr_suspect",
                                estimated_real_word=False,
                                confidence=0.15,
                                epub_file=xname,
                                paragraph_index=p_idx,
                                page_hint=current_page,
                                context_snippet=plain[start_c:end_c].strip(),
                                suggested_candidates=[known_aliases[tok]],
                                genre_tags=merged_genres,
                                resolution={
                                    "action": "replace",
                                    "replacement": known_aliases[tok],
                                    "add_to_genre_dict": merged_genres[0] if merged_genres else "",
                                },
                            )
                        )
                        continue

                    if low in seen_in_para or low in known_vocab or norm.is_known_word(tok) or _ROMAN_RE.match(tok):
                        continue
                    if tok.isupper() and len(tok) <= 3 and not flag_short_acr:
                        continue

                    category: str | None = None
                    est_real = False
                    conf = 0.55

                    if _MIXED_CASE_INNER_RE.match(tok):
                        category = "mixed_case_artifact"
                        est_real = False
                        conf = 0.25
                    elif tok[0].isupper() and not tok.isupper() and len(tok) >= min_tok_len:
                        category = "historical_cultural_oov"
                        est_real = True
                        conf = 0.62
                    elif tok.isupper() and len(tok) >= 4:
                        category = "historical_cultural_oov"
                        est_real = True
                        conf = 0.68
                    elif _DOT_LEADER_GARBLE_RE.match(low) and len(low) >= 16:
                        category = "ocr_suspect"
                        est_real = False
                        conf = 0.15
                    elif len(tok) >= min_tok_len:
                        vowel_ratio = sum(1 for c in low if c in "aeiouáéíóúü") / float(len(low))
                        if 0.25 <= vowel_ratio <= 0.70 and re.match(r"^[a-záéíóúüñ]+$", low):
                            cands = _simple_candidates(tok, known_vocab, max_candidates=3)
                            if cands:
                                category = "ocr_suspect"
                                est_real = False
                                conf = 0.38
                            else:
                                category = "historical_cultural_oov"
                                est_real = True
                                conf = 0.58
                        else:
                            category = "ocr_suspect"
                            est_real = False
                            conf = 0.20

                    if category is None:
                        continue

                    seen_in_para.add(low)
                    cands = _simple_candidates(tok, known_vocab, max_candidates=3)
                    start_c = max(0, tm.start() - 60)
                    end_c = min(len(plain), tm.end() + 60)
                    snippet = plain[start_c:end_c].strip()

                    flag_counter += 1
                    flags.append(
                        ReviewFlag(
                            id=f"flag_{flag_counter:04d}",
                            token=tok,
                            category=category,
                            estimated_real_word=est_real,
                            confidence=conf,
                            epub_file=xname,
                            paragraph_index=p_idx,
                            page_hint=current_page,
                            context_snippet=snippet,
                            suggested_candidates=cands,
                            genre_tags=merged_genres,
                            resolution={
                                "action": "",
                                "replacement": "",
                                "add_to_genre_dict": merged_genres[0] if merged_genres else "",
                            },
                        )
                    )
                    if len(flags) >= max_flags:
                        break
                if len(flags) >= max_flags:
                    break
            if len(flags) >= max_flags:
                break

    # Build recurring entity_registry (historical figures & organizations appearing >= 2 times)
    entity_registry: list[dict[str, Any]] = []
    for org, cnt in org_entity_counts.most_common(40):
        if cnt >= min_ent_rec:
            entity_registry.append(
                asdict(RecurringEntity(canonical=org, entity_type="organization", recurrence_count=cnt))
            )
    for fig, cnt in proper_entity_counts.most_common(60):
        if cnt >= min_ent_rec:
            entity_registry.append(
                asdict(RecurringEntity(canonical=fig, entity_type="historical_figure", recurrence_count=cnt))
            )

    if verify_entities and entity_registry:
        entity_registry = verify_entities_via_wikidata(entity_registry, language=authority_lang)

    counts_by_cat: dict[str, int] = {}
    for f in flags:
        counts_by_cat[f.category] = counts_by_cat.get(f.category, 0) + 1

    payload: dict[str, Any] = {
        "schema_version": 2,
        "epub": epub_path.name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sensitivity": prof_key,
        "verify_entities": verify_entities,
        "genre_tags": merged_genres,
        "total_flags": len(flags),
        "counts_by_category": counts_by_cat,
        "recurring_entity_count": len(entity_registry),
        "instructions_for_external_reviewer": (
            "1) Populate entity_registry entries (canonical historical figures, organizations, places with "
            "no_translate=true and any OCR misspellings in aliases[] — aliases are normalized book-wide). "
            "2) Fill flag resolution.action with 'replace' (set replacement), 'keep_and_learn', or 'ignore'. "
            "Then run: pdf2epub-local apply-revisions <EPUB> --flags <THIS_FILE> -o <REVISED_EPUB>."
        ),
        "entity_registry": entity_registry,
        "flags": [asdict(f) for f in flags],
    }

    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return payload


def apply_revisions_to_epub(
    epub_path: Path,
    flags_json: Path,
    out_epub: Path,
    *,
    dict_dir: Path | None = None,
    default_genre: str | None = None,
) -> dict[str, Any]:
    """Apply resolved review_flags.json edits + recurring entity alias normalizations into an EPUB3."""
    epub_path = Path(epub_path)
    flags_json = Path(flags_json)
    out_epub = Path(out_epub)
    out_epub.parent.mkdir(parents=True, exist_ok=True)

    data = json.loads(flags_json.read_text(encoding="utf-8"))
    flags = data.get("flags", [])
    entities = data.get("entity_registry", [])
    doc_genres = data.get("genre_tags") or []
    fallback_genre = default_genre or (doc_genres[0] if doc_genres else "general")

    # 1. Book-wide alias map from recurring entity_registry (historical figures, orgs, etc.)
    global_entity_aliases: dict[str, str] = {}
    entities_to_save: list[dict[str, Any]] = []
    for ent in entities:
        if not isinstance(ent, dict):
            continue
        canon = str(ent.get("canonical", "")).strip()
        if not canon:
            continue
        entities_to_save.append(ent)
        for alias in ent.get("aliases") or []:
            a = str(alias).strip()
            if a and a != canon:
                global_entity_aliases[a] = canon

    # 2. Paragraph-scoped replacements & learned terms from flags
    replacements_by_loc: dict[tuple[str, int], list[tuple[str, str]]] = {}
    learned_by_genre: dict[str, list[str]] = {}

    for item in flags:
        res = item.get("resolution") or {}
        action = str(res.get("action", "")).strip().lower()
        token = str(item.get("token", "")).strip()
        if not token or not action or action == "ignore":
            continue

        genre = str(res.get("add_to_genre_dict", "")).strip() or fallback_genre
        if action == "replace":
            rep = str(res.get("replacement", "")).strip()
            if rep:
                loc = (str(item.get("epub_file", "")), int(item.get("paragraph_index", 0)))
                replacements_by_loc.setdefault(loc, []).append((token, rep))
                if genre:
                    learned_by_genre.setdefault(genre, []).append(rep)
        elif action == "keep_and_learn":
            learned_by_genre.setdefault(genre, []).append(token)

    applied_flag_replacements = 0
    applied_entity_normalizations = 0
    modified_files: list[str] = []

    with zipfile.ZipFile(epub_path, "r") as zin, zipfile.ZipFile(out_epub, "w") as zout:
        if "mimetype" in zin.namelist():
            zout.writestr("mimetype", zin.read("mimetype"), compress_type=zipfile.ZIP_STORED)

        for info in zin.infolist():
            if info.filename == "mimetype":
                continue
            raw_bytes = zin.read(info.filename)
            if info.filename.endswith(".xhtml") and not info.filename.endswith(("nav.xhtml", "cover.xhtml", "title.xhtml")):
                html = raw_bytes.decode("utf-8", errors="replace")
                p_counter = 0
                file_changed = False

                def _sub_para(match: re.Match[str]) -> str:
                    nonlocal p_counter, applied_flag_replacements, applied_entity_normalizations, file_changed
                    p_counter += 1
                    body = match.group(2)

                    # Apply book-wide entity alias normalizations (e.g., gzLn -> EZLN, LeBor -> LeBot)
                    for alias, canon in global_entity_aliases.items():
                        pat = re.compile(rf"(?<![A-Za-zÁÉÍÓÚÜÑáéíóúüñ]){re.escape(alias)}(?![A-Za-zÁÉÍÓÚÜÑáéíóúüñ])")
                        body, n = pat.subn(canon, body)
                        if n > 0:
                            applied_entity_normalizations += n
                            file_changed = True

                    # Apply paragraph-specific flag edits
                    edits = replacements_by_loc.get((info.filename, p_counter))
                    if edits:
                        for old_tok, new_tok in edits:
                            pat = re.compile(rf"(?<![A-Za-zÁÉÍÓÚÜÑáéíóúüñ]){re.escape(old_tok)}(?![A-Za-zÁÉÍÓÚÜÑáéíóúüñ])")
                            body, n = pat.subn(new_tok, body, count=1)
                            if n > 0:
                                applied_flag_replacements += n
                                file_changed = True

                    return f"{match.group(1)}{body}{match.group(3)}"

                new_html = _PARA_RE.sub(_sub_para, html)
                if file_changed:
                    modified_files.append(info.filename)
                    raw_bytes = new_html.encode("utf-8")

            zout.writestr(info.filename, raw_bytes, compress_type=zipfile.ZIP_DEFLATED)

    updated_dicts: dict[str, dict[str, int]] = {}
    if entities_to_save:
        learned_by_genre.setdefault(fallback_genre, [])
    for g, terms in learned_by_genre.items():
        ents = entities_to_save if g == fallback_genre else []
        saved_path = save_terms_to_genre_dictionary(g, terms, entities=ents, dict_dir=dict_dir)
        updated_dicts[saved_path.name] = {"terms_added": len(set(terms)), "entities_saved": len(ents)}

    return {
        "source_epub": epub_path.name,
        "revised_epub": out_epub.name,
        "applied_replacements": applied_flag_replacements,
        "applied_entity_normalizations": applied_entity_normalizations,
        "total_edits": applied_flag_replacements + applied_entity_normalizations,
        "modified_files": modified_files,
        "updated_genre_dictionaries": updated_dicts,
    }
