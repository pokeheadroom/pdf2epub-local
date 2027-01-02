"""Deterministic, non-LLM Spanish post-OCR normalization & repair engine.

Combines:
1. ftfy mojibake fixing + Unicode NFC normalization + control-char stripping
2. Non-overlapping, context-guarded regex rules for Spanish OCR artifacts
   (inverted punctuation, `de! propio`, `Morones.Político`, digits-in-words,
   malformed small-caps `CarítuLo`, `{NDICE`, `CAPÍTULO IM`, etc.)
3. Leading-digit OCR swaps validated strictly against the Spanish frequency dictionary
4. SymSpellPy edit-distance-1 accent repair backed by hermitdave/FrequencyWords
   `es_50k.txt` (CC BY-SA 4.0) with proper-noun and colonial/archaic Spanish guards.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path

import ftfy
from symspellpy import SymSpell, Verbosity

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_FREQ_FILE = DATA_DIR / "es_50k.txt"

# Malformed small-caps OCR variants of "Capítulo" / "CAPÍTULO" (incl. RapidOCR `CAPíruLo`, `CaPftuLo`)
_BAD_CAP_RE = re.compile(
    r"\b(C[aá][pr][iíft][rtu][uú][lL][oó]|CAP[IÍ\{f][rRtTuU]?[lL][O0]|CAP[IÍ\{]TUL[O0]|Ca[pr][fíi][Tt]u[Ll][Oo]|C[aá]p[iíft][rRtT][uú][lL][oó])\b",
    re.I,
)


def _fix_bad_capitulo(m: re.Match[str]) -> str:
    raw = m.group(1)
    if raw in ("CAPÍTULO", "Capítulo", "capítulo"):
        return raw
    upper_count = sum(1 for c in raw if c.isupper())
    return "CAPÍTULO" if upper_count >= 4 else "Capítulo"


# Exact word-level or pattern-level conservative OCR repairs for Spanish books.
# Note: Rules requiring non-word boundaries (like `de!`) use explicit whitespace/punct lookarounds.
SAFE_REGEX_RULES: list[tuple[str, re.Pattern[str], object]] = [
    ("brace_indice", re.compile(r"(?:(?<=^)|(?<=\s))[\{\(\[]\s*NDICE\b"), "ÍNDICE"),
    ("cap_smallcaps_fix", _BAD_CAP_RE, _fix_bad_capitulo),
    ("de_bang_to_del", re.compile(r"(?:(?<=^)|(?<=[\s\"“«(]))de!(?=\s|$|[.,;:!?])"), "del"),
    ("al_bang_to_al", re.compile(r"(?:(?<=^)|(?<=[\s\"“«(]))a!(?=\s|$|[.,;:!?])"), "al"),
    ("el_bang_to_el", re.compile(r"(?:(?<=^)|(?<=[\s\"“«(]))e!(?=\s|$|[.,;:!?])"), "el"),
    ("roman_il_to_ii", re.compile(r"\b(CAP[IÍ]TULO)\s+(?:Il|1I|1l|lI|11)\b", re.I), r"\1 II"),
    ("roman_im_to_iii", re.compile(r"\b(CAP[IÍ]TULO)\s+(?:IM|IIl|Ill|111|IIIl|TII)\b", re.I), r"\1 III"),
    ("roman_l_to_i", re.compile(r"\b(CAP[IÍ]TULO)\s+[l1]\b", re.I), r"\1 I"),
    ("l_as_i_bang", re.compile(r"(?:(?<=^)|(?<=[\s\"“«(]))j([A-ZÁÉÍÓÚÑ][a-záéíóúñ]{2,})"), r"¡\1"),
    ("semi_as_i_bang", re.compile(r"(?:(?<=^)|(?<=[\s\"“«(]));([A-ZÁÉÍÓÚÑ][a-záéíóúñ]{2,})"), r"¡\1"),
    ("digit6_to_o_acute", re.compile(r"(?<=[bcdfghjklmnñpqrstvwxyzBCDFGHJKLMNÑPQRSTVWXYZ])6(?=[bcdfghjklmnñpqrstvwxyzBCDFGHJKLMNÑPQRSTVWXYZaeiouáéíóú])"), "ó"),
    ("digit0_to_o_in_word", re.compile(r"(?<=[a-záéíóúñA-ZÁÉÍÓÚÑ]{2})0(?=[a-záéíóúñA-ZÁÉÍÓÚÑ])"), "o"),
    ("digit0_as_es_conjunction", re.compile(r"(\b[a-záéíóúüñ]{2,}\s+)0(?=\s+[a-záéíóúüñ]{2,}\b)"), r"\1o"),
    ("pound_g_error", re.compile(r"£([a-záéíóúñ]{3,})"), r"g\1"),
    ("curly_apostrophe_noise", re.compile(r"(?<=[a-záéíóúñ])['’`´](?=\s|[,.;:!?]|$)"), ""),
    ("stray_pipe_edge", re.compile(r"(?:^|\s)\|(?=\s|$)"), " "),
    ("cuapro_to_cuadro", re.compile(r"\bCua[bp]ro(?=\s+\d+\b)"), "Cuadro"),
    ("CUAPRO_TO_CUADRO", re.compile(r"\bCUA[BP]RO(?=\s+\d+\b)"), "CUADRO"),
    ("cuapro_lower_to_cuadro", re.compile(r"\bcua[bp]ro(?=\s+\d+\b)"), "cuadro"),
    ("double_quote_dup", re.compile(r'""+'), '"'),
    ("double_period_typo", re.compile(r"(?<!\.)\.\.(?!\.)"), "."),
    ("space_before_punct", re.compile(r"[ \t]+([,.;:!?…])"), r"\1"),
    ("space_after_open_guillemet", re.compile(r"«[ \t]+"), "«"),
    ("space_before_close_guillemet", re.compile(r"[ \t]+»"), "»"),
    ("space_after_open_inv", re.compile(r"([¿¡])[ \t]+"), r"\1"),
    ("space_after_open_paren", re.compile(r"\([ \t]+"), "("),
    ("space_before_close_paren", re.compile(r"[ \t]+\)"), ")"),
    ("space_before_bracket_ref", re.compile(r"(?<=\S)[ \t]+(\[(?:\d{1,4}|\*+)\])"), r"\1"),
    ("space_after_bracket_ref_punct", re.compile(r"(\[(?:\d{1,4}|\*+)\])[ \t]+([,.;:!?…»”\)\]])"), r"\1\2"),
    ("missing_space_after_comma_word", re.compile(r",([a-záéíóúüñ]{2,})"), r", \1"),
    # Fix missing space after sentence-ending period before capitalized word (e.g. `Morones.Político`),
    # avoiding short abbreviations (`S.A.`, `D.F.`) and lowercase domain extensions (`.org`).
    ("missing_space_after_period", re.compile(r"(?<=[a-záéíóúüñ]{3})\.(?=[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,})"), ". "),
]

# Detect dotted-leader OCR noise strings such as `0oococccoocoooooooa` or `oooooconoonnncoco`
LEADER_NOISE_RE = re.compile(r"(?i)\b[o0cn]{7,}[a-z0-9]{0,4}\b")

# Archaic/colonial Spanish forms common in early-modern chronicles.
# Never "correct" these with a modern frequency dictionary!
HISTORICAL_WHITELIST = {
    "desta", "deste", "destos", "destas", "dello", "dellos", "dellas", "della",
    "mesmo", "mesma", "mesmos", "mesmas", "agora", "ansí", "ansimesmo", "assí",
    "asimesmo", "cuasi", "vuestra", "merced", "semanera", "hiziere", "hizimos",
    "truxo", "truximos", "trujeron", "vido", "vide", "ovieron", "hubimos",
    "avino", "avinieron", "jagueyes", "jagüeyes", "papas", "teules", "uichilobos",
    "tenuztitlán", "tenustitlan", "tenochtitlan", "tatelulco", "tlaltelulco",
    "potonchan", "potonchán", "champotón", "cotoche", "ulúa", "zempoala", "cempoala",
    "tlaxcala", "tlaxcaltecas", "guatemuz", "guatemoc", "cuauhtémoc", "montezuma",
    "moctezuma", "malinche", "malintzin", "aguilar", "grijalva", "alvarado", "sandoval",
    "narváez", "velázquez", "pedrarias", "olíd", "olid", "tapia", "dávila", "garay",
    "callista", "callismo", "callistas", "obregonista", "obregonistas", "carrancista",
    "carrancistas", "villista", "villistas", "zapatista", "zapatistas", "huertista",
    "maderista", "maderistas", "reyista", "reyistas", "orozquista", "orozquistas",
    "porfirista", "porfiriato", "cardenismo", "cardenista", "constitucionalista",
    "constitucionalistas", "agrarismo", "agrarista", "magonismo", "magonista",
    "nahuatl", "náhuatl", "huitzilopochtli", "quetzalcóatl", "mexica", "mexicas",
    "oidor", "oidores", "potosí", "chihuahua", "coahuila", "sonora", "veracruz",
    "zacatecas", "guanajuato", "morelos", "guerrero", "oaxaca", "tabasco", "yucatán",
    "campeche", "jalisco", "michoacán", "tamaulipas", "durango", "sinaloa", "chapultepec",
}


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))


def clean_catalog_title(title: str) -> str:
    """Normalize library-catalog spacing such as `'Title : subtitle'` -> `'Title: subtitle'`."""
    s = unicodedata.normalize("NFC", title or "").strip()
    s = re.sub(r"\s+([:;])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s


def strip_leader_noise(text: str) -> str:
    """Remove OCR'd dotted-leader runs such as `0oococccoocoooooooa` from headings/TOC lines."""
    return re.sub(r"\s{2,}", " ", LEADER_NOISE_RE.sub(" ", text)).strip()


_OPEN_QUOTES = ('"', "“", "«")
_CLOSE_QUOTES = ('"', "”")
_STRAY_SUP_QUOTE_RE = re.compile(r"([.,;])([\"”])(?=\s+(?:[A-ZÁÉÍÓÚÜÑ¡¿]|$)|$)")


_CAMELCASE_ALLOW = frozenset({
    "mcgraw", "macmillan", "javascript", "typescript", "opencv", "github",
    "youtube", "epubcheck", "latex", "indesign", "powerpoint", "playstation",
    "iphone", "ipad", "macos", "ios", "postscript", "wordperfect", "pagebreak",
})
_ES_LOWER_CONNECTORS = frozenset({
    "a", "al", "con", "de", "del", "e", "el", "en", "entre", "hacia",
    "la", "las", "los", "o", "para", "por", "sin", "sobre", "u", "y",
})


def is_mixed_case_ocr_token(tok: str) -> bool:
    """Return True if a >=4-letter token shows alternating small-caps OCR casing (e.g. NuEstRa, CamINos)."""
    if len(tok) < 4 or not tok.isalpha():
        return False
    if tok.lower() in _CAMELCASE_ALLOW:
        return False
    # Exclude valid Roman numerals (e.g. XVIII) or all-upper / all-lower / normal Titlecase
    if tok.isupper() or tok.islower() or (tok[0].isupper() and tok[1:].islower()):
        return False
    # Internal uppercase after index 0 alongside at least one lowercase char
    has_up = any(c.isupper() for c in tok[1:])
    has_lo = any(c.islower() for c in tok)
    if not (has_up and has_lo):
        return False
    # Allow simple two-part CamelCase like `McDonald` only if it starts with Mc/Mac
    if tok.startswith(("Mc", "Mac")) and tok[2:].isalpha():
        return False
    return True


def repair_smallcaps_mixed_case(text: str) -> tuple[str, int]:
    """Repair small-caps OCR alternating-case artifacts (e.g. `NuEstRa MadRE`, `CamINos HaCIa`, `expresiOn`)."""
    if not text:
        return text, 0
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return text, 0
    upper_share = sum(1 for c in alpha if c.isupper()) / len(alpha)
    words = text.split()
    cap_start_share = sum(1 for w in words if w and w[0].isupper()) / max(1, len(words))
    heading_like = (upper_share >= 0.45 and cap_start_share >= 0.45) or upper_share >= 0.65
    all_caps_line = upper_share >= 0.80 and len(words) >= 2

    fixed_count = 0

    def _fix_tok(m: re.Match[str]) -> str:
        nonlocal fixed_count
        tok = m.group(0)
        if not is_mixed_case_ocr_token(tok):
            return tok
        fixed_count += 1
        # Lowercase-start mixed-case in prose (e.g. `expresiOn`, `chamAnica`, `investigaciOn`)
        if tok[0].islower() and not all_caps_line:
            return tok.lower()
        if all_caps_line:
            return tok.upper()
        if heading_like:
            lo = tok.lower()
            if m.start() > 0 and lo in _ES_LOWER_CONNECTORS:
                return lo
            return tok[0].upper() + tok[1:].lower()
        # Mid-sentence uppercase-start mixed-case (e.g. `PApaAGos`, `GoNZÁLEz`)
        return tok[0].upper() + tok[1:].lower()

    out = re.sub(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{4,}", _fix_tok, text)
    return out, fixed_count


def collapse_spaced_letters(text: str) -> tuple[str, int]:
    """Collapse runs of >=4 single uppercase letters separated by single spaces (e.g. `P A N C H I T O`)."""
    if not text or " " not in text:
        return text, 0
    count = 0

    def _join_run(m: re.Match[str]) -> str:
        nonlocal count
        raw = m.group(0)
        letters = raw.split()
        if len(letters) < 4:
            return raw
        count += 1
        return "".join(letters)

    out = re.sub(r"(?<![A-Za-zÁÉÍÓÚÜÑáéíóúüñ])(?:[A-ZÁÉÍÓÚÜÑ]\s){3,}[A-ZÁÉÍÓÚÜÑ](?![A-Za-zÁÉÍÓÚÜÑáéíóúüñ])", _join_run, text)
    return out, count


def disambiguate_stray_closing_quotes(text: str) -> tuple[str, int]:
    """Strip lone closing double-quote artifacts OCR'd from superscript digits (`segundo." Por`).

    Only removes a `"`/`”` directly after `.`, `,`, or `;` when there is NO matching opening
    quote (`"`, `“`, `«`) earlier in the same sentence or paragraph (never touching genuine
    closed dialogue or multi-sentence quotations).
    """
    if not text or ('"' not in text and "”" not in text):
        return text, 0
    # Fast check: if balanced smart quotes or even straight quotes with opening before closing, preserve
    removed = 0
    out_chars: list[str] = []
    pos = 0
    for m in _STRAY_SUP_QUOTE_RE.finditer(text):
        q_pos = m.start(2)
        q_ch = m.group(2)
        before = text[:q_pos]
        # Does any unmatched opening quote exist before this position?
        has_open = False
        if q_ch == "”":
            if before.count("“") > before.count("”"):
                has_open = True
        else:
            # Straight quote `"`: unmatched if odd count before this position
            if before.count('"') % 2 == 1 or before.count("“") > before.count("”") or before.count("«") > before.count("»"):
                has_open = True
        if has_open:
            continue
        out_chars.append(text[pos : m.start(2)])
        pos = m.end(2)
        removed += 1
    if not removed:
        return text, 0
    out_chars.append(text[pos:])
    return "".join(out_chars), removed


_SPANISH_ONLY_RULES = frozenset({
    "brace_indice",
    "cap_smallcaps_fix",
    "de_bang_to_del",
    "al_bang_to_al",
    "el_bang_to_el",
    "roman_il_to_ii",
    "roman_im_to_iii",
    "roman_l_to_i",
    "l_as_i_bang",
    "semi_as_i_bang",
    "digit6_to_o_acute",
    "pound_g_error",
    "space_after_open_guillemet",
    "space_before_close_guillemet",
    "space_after_open_inv",
})

_LANG_STOPWORDS: dict[str, frozenset[str]] = {
    "es": frozenset({
        "de", "la", "que", "el", "en", "los", "del", "se", "las", "por", "un", "para",
        "con", "una", "su", "al", "lo", "como", "más", "mas", "pero", "sus", "le", "ya",
        "este", "esta", "entre", "cuando", "muy", "sin", "sobre", "también", "tambien",
        "hasta", "donde", "desde", "todo", "todos", "esta", "estos", "estas", "había",
        "fue", "era", "son", "ser", "han", "sido", "habían", "nos", "porque", "contra",
    }),
    "en": frozenset({
        "the", "and", "of", "to", "in", "that", "is", "was", "for", "with", "as", "his",
        "on", "be", "at", "by", "this", "had", "not", "are", "but", "from", "or", "have",
        "an", "they", "which", "one", "you", "were", "their", "been", "would", "there",
        "will", "more", "when", "into", "who", "its", "only", "could", "what", "about",
    }),
    "pt": frozenset({
        "de", "que", "em", "um", "uma", "para", "com", "não", "nao", "os", "as", "do",
        "da", "dos", "das", "por", "mais", "mas", "como", "foi", "são", "sao", "está",
        "pelo", "pela", "pelos", "pelas", "muito", "nos", "nas", "se", "ao", "aos",
        "ou", "ele", "ela", "eles", "elas", "isso", "isto", "esse", "essa", "entre",
        "também", "tambem", "sobre", "depois", "sem", "mesmo", "quando", "onde", "até",
    }),
    "fr": frozenset({
        "de", "la", "le", "les", "des", "et", "en", "un", "une", "du", "dans", "pour",
        "que", "qui", "est", "pas", "sur", "plus", "par", "avec", "tout", "mais", "nous",
        "vous", "ils", "elles", "sont", "cette", "ces", "son", "ses", "leur", "leurs",
        "comme", "aussi", "entre", "être", "avoir", "aux", "fait", "même", "sans", "chez",
    }),
}

_ISO_TO_TESS = {"es": "spa", "en": "eng", "pt": "por", "fr": "fra"}


def detect_document_language(text: str, default: str = "es") -> str:
    """Detect primary document language (`es`, `en`, `pt`, `fr`) via function-word voting.

    Deterministic and dependency-free; returns `default` when text is too short or ambiguous.
    """
    toks = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñàèìòùâêîôûãõçÀÈÌÒÙÂÊÎÔÛÃÕÇ]+", (text or "").lower())
    if len(toks) < 25:
        return default
    counts = {lang: 0 for lang in _LANG_STOPWORDS}
    for tok in toks[:6000]:
        for lang, sw in _LANG_STOPWORDS.items():
            if tok in sw:
                counts[lang] += 1
    # Boost unambiguous diacritic/orthographic markers per language
    sample = " " + " ".join(toks[:6000]) + " "
    if "ç" in sample or "ã" in sample or "õ" in sample:
        counts["pt"] += 6
    if "ñ" in sample or "¿" in (text or "")[:8000] or "¡" in (text or "")[:8000]:
        counts["es"] += 6
    if "ê" in sample and "cette" in sample:
        counts["fr"] += 6
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    best_lang, best_hits = ranked[0]
    runner_hits = ranked[1][1]
    if best_hits < 8 or best_hits < max(runner_hits + 3, int(runner_hits * 1.15)):
        return default
    return best_lang


def tesseract_lang_for_iso(iso_lang: str, tessdata_dir: Path | None = None) -> str:
    """Map ISO-639-1 language to an installed Tesseract `.traineddata` code, with clean fallback."""
    import os

    target = _ISO_TO_TESS.get((iso_lang or "es").lower(), "spa")
    cand_dirs: list[Path] = []
    if tessdata_dir is not None:
        cand_dirs.append(Path(tessdata_dir))
    env_td = os.environ.get("TESSDATA_PREFIX", "").strip()
    if env_td:
        cand_dirs.append(Path(env_td))
    try:
        from .bootstrap import get_default_toolset_dir

        cand_dirs.append(get_default_toolset_dir() / "tessdata")
    except ImportError:
        cand_dirs = cand_dirs
    for sys_d in (
        Path(r"C:\Program Files\Tesseract-OCR\tessdata"),
        Path("/usr/share/tesseract-ocr/5/tessdata"),
        Path("/usr/share/tesseract-ocr/4.00/tessdata"),
        Path("/usr/share/tessdata"),
    ):
        cand_dirs.append(sys_d)

    for code in (target, "eng", "spa"):
        for d in cand_dirs:
            if (d / f"{code}.traineddata").is_file():
                return code
    return target


class SpanishNormalizer:
    """Fast, auditable, non-LLM post-OCR normalizer (language-aware for es/en/pt/fr)."""

    def __init__(self, freq_file: Path | None = DEFAULT_FREQ_FILE, enable_symspell: bool = True, language: str = "es"):
        self.language = (language or "es").lower()
        self.words: dict[str, int] = {}
        self.sym: SymSpell | None = None
        if self.language == "es" and freq_file and Path(freq_file).exists():
            sym = SymSpell(max_dictionary_edit_distance=1, prefix_length=7)
            for line in Path(freq_file).read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    w = parts[0].lower()
                    freq = int(parts[1])
                    self.words[w] = freq
                    if enable_symspell and len(w) >= 2:
                        sym.create_dictionary_entry(w, freq)
            if enable_symspell:
                self.sym = sym
        self.stats: Counter[str] = Counter()

    def set_language(self, language: str, freq_file: Path | None = DEFAULT_FREQ_FILE, enable_symspell: bool = True) -> None:
        """Switch normalizer language cleanly once document language is detected."""
        new_lang = (language or "es").lower()
        if new_lang == self.language:
            return
        self.language = new_lang
        if new_lang == "es" and not self.words and freq_file and Path(freq_file).exists():
            sym = SymSpell(max_dictionary_edit_distance=1, prefix_length=7)
            for line in Path(freq_file).read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    w = parts[0].lower()
                    freq = int(parts[1])
                    self.words[w] = freq
                    if enable_symspell and len(w) >= 2:
                        sym.create_dictionary_entry(w, freq)
            if enable_symspell:
                self.sym = sym
        elif new_lang != "es":
            self.words = {}
            self.sym = None

    def is_known_word(self, token: str) -> bool:
        tl = token.lower()
        return tl in self.words or tl in HISTORICAL_WHITELIST

    def dict_hit_rate(self, text: str) -> float:
        toks = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,}", text)
        if not toks:
            return 0.0
        hits = sum(1 for t in toks if self.is_known_word(t))
        return hits / len(toks)

    def normalize_line(self, text: str) -> str:
        if not text:
            return ""
        # Preserve Word legacy single-quote / apostrophe glyphs (`„` U+201E / `‟` U+201F) before ftfy uncurls them to `"`
        s = text.replace("\u201e", "\u2018").replace("\u201f", "\u2019")
        # Map Wingdings / Symbol Private Use Area bullets to standard Unicode bullets
        s = s.replace("\uf0b7", "•").replace("\uf0a7", "•").replace("\uf0d8", "▸").replace("\uf0fc", "✓")
        s = ftfy.fix_text(s)
        s = unicodedata.normalize("NFC", s)
        s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff\ufffd]", "", s)
        s = s.replace("\u00ad", "")
        s = s.replace("\u00a0", " ")
        for name, pat, repl in SAFE_REGEX_RULES:
            if self.language != "es" and name in _SPANISH_ONLY_RULES:
                continue
            if name == "curly_apostrophe_noise":
                # Keep closing single quote/apostrophe when balanced with an opening quote (e.g. 'economía')
                if s.count("'") >= 2 or "\u2018" in s or re.search(r"(?:^|[\s(])['’][A-Za-zÁÉÍÓÚÜÑáéíóúüñ]", s):
                    continue
            if callable(repl):
                changed = 0

                def _wrap(m: re.Match[str], _fn=repl) -> str:
                    nonlocal changed
                    out = _fn(m)
                    if out != m.group(0):
                        changed += 1
                    return out

                s = pat.sub(_wrap, s)
                if changed:
                    self.stats[f"rule:{name}"] += changed
            else:
                s_new, count = pat.subn(repl, s)
                if count:
                    self.stats[f"rule:{name}"] += count
                    s = s_new
        # Dictionary-verified repair for OCR punctuation specks across broken hyphens
        # (e.g. `solu- '' ciones` -> `soluciones`, `ge-. nerales` -> `generales`, `cul-: tivos` -> `cultivos`).
        if self.language == "es" and self.words and "-" in s:
            def _fix_speck_hyphen(m: re.Match[str]) -> str:
                left, right = m.group(1), m.group(2)
                joined = left + right
                if self.is_known_word(joined):
                    self.stats["rule:hyphen_ocr_speck"] += 1
                    return joined
                return m.group(0)

            s = re.sub(
                r"\b([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,})-\s*[.,:;'’‘\"`*•·\-–—]{1,3}\s+([a-záéíóúüñ]{2,})\b",
                _fix_speck_hyphen,
                s,
            )
        # Strip stray OCR closing bracket glued to a word when no opening bracket exists on the line
        if "]" in s and "[" not in s:
            s_nb, nb_cnt = re.subn(r"(?<=[A-Za-zÁÉÍÓÚÜÑáéíóúüñ])\](?=\s|$|[.,;:!?])", "", s)
            if nb_cnt:
                self.stats["rule:stray_close_bracket"] += nb_cnt
                s = s_nb
        s, sp_cnt = collapse_spaced_letters(s)
        if sp_cnt:
            self.stats["rule:spaced_letters_collapse"] += sp_cnt
        s, sc_cnt = repair_smallcaps_mixed_case(s)
        if sc_cnt:
            self.stats["rule:smallcaps_mixed_case_fix"] += sc_cnt
        s = re.sub(r"[ \t]{2,}", " ", s).strip()
        return s

    def repair_leading_digit_tokens(self, text: str) -> str:
        """Repair OCR tokens like `0idores`, `1estigo`, `1an` strictly when dictionary-verified."""
        if self.language != "es" or not self.words:
            return text

        def _fix_ld(m: re.Match[str]) -> str:
            tok = m.group(0)
            lead, rest = tok[0], tok[1:]
            if len(rest) < 2 or not rest.islower():
                return tok
            cands = ("o", "O") if lead == "0" else ("t", "l", "i") if lead == "1" else ()
            for ch in cands:
                cand = ch + rest
                cl = cand.lower()
                if (cl in self.words and self.words[cl] >= 200) or cl in HISTORICAL_WHITELIST:
                    self.stats["swap:leading_digit"] += 1
                    return cand
            return tok

        return re.sub(r"\b[01][a-záéíóúüñ]{2,}\b", _fix_ld, text)

    def repair_obvious_tokens(self, text: str) -> str:
        """Conservative SymSpell + classic glyph-swap correction (edit-dist 1 only)."""
        if self.language != "es":
            return text
        text = self.repair_leading_digit_tokens(text)
        if not self.sym:
            return text

        def _fix_tok(m: re.Match[str]) -> str:
            tok = m.group(0)
            if len(tok) < 5 or tok[0].isupper() or tok.isupper():
                return tok
            tl = tok.lower()
            if self.is_known_word(tl):
                return tok
            for bad, good in [("rn", "m"), ("I", "l"), ("1", "l"), ("cl", "d"), ("vv", "w"), ("ii", "u"), ("nb", "mb"), ("cién", "ción"), ("cien", "ción"), ("fas", "ías"), ("ld", "ló"), ("ia", "úa"), ("inb", "mb")]:
                if bad in tok:
                    cand = tok.replace(bad, good, 1)
                    if cand.lower() in self.words and self.words[cand.lower()] >= 500:
                        self.stats["swap:glyph"] += 1
                        return cand
            sugs = self.sym.lookup(tl, Verbosity.TOP, max_edit_distance=1)
            if sugs:
                best = sugs[0]
                if best.distance == 1 and best.count >= 25000 and best.term[0] == tl[0]:
                    if not (tl.endswith(("aba", "ían", "aron", "eron", "ste", "mos", "ría")) and best.term[:-1] != tl[:-1]):
                        if strip_accents(best.term) == strip_accents(tl):
                            self.stats["symspell:accent"] += 1
                            return best.term
            return tok

        return re.sub(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,}", _fix_tok, text)

    def clean_paragraph(self, text: str) -> str:
        s = self.normalize_line(text)
        s = self.repair_obvious_tokens(s)
        return s

    _BOUND_PREFIXES = frozenset({
        "anti", "auto", "contra", "entre", "extra", "hiper", "infra", "inter",
        "macro", "micro", "multi", "para", "post", "pre", "semi", "sobre",
        "sub", "super", "tele", "trans", "ultra", "vice",
    })
    _BOUND_SUFFIXES = frozenset({
        "miento", "mientos", "ción", "ciones", "sión", "siones", "mente",
        "dad", "dades", "tad", "tades", "ble", "bles", "ez", "eza",
        "anza", "anzas", "encia", "encias", "ancia", "ancias",
        "oso", "osa", "osos", "osas", "ismo", "ismos",
    })
    _COMPOUND_STEM_RE = re.compile(
        r"(?:istas?|ismos?|icos?|icas?|anos?|anas?|enses?|ales?|ivos?|ivas?|arios?|arias?|cr[aá]t(?:as?|icos?|icas?))$",
        re.I,
    )

    def _is_independent_word(self, tok: str) -> bool:
        lo = tok.lower()
        if self.is_known_word(lo):
            return True
        if len(lo) >= 5 and lo.endswith("s") and self.is_known_word(lo[:-1]):
            return True
        if len(lo) >= 6 and self._COMPOUND_STEM_RE.search(lo):
            return True
        return False

    def can_dehyphenate(self, left: str, right: str) -> bool:
        """Decide whether `left-` + `right` should merge without a hyphen."""
        if not left or not right:
            return False
        if not left[-1].isalpha() or not right[0].isalpha():
            return False
        merged = (left + right).lower()
        if self.is_known_word(merged):
            return True
        if right.lower() in self._BOUND_SUFFIXES:
            return True
        # Preserve hyphen when joining two independently valid words/stems (e.g. zaristas-estalinistas)
        if (
            len(left) >= 4
            and len(right) >= 4
            and left.lower() not in self._BOUND_PREFIXES
            and self._is_independent_word(left)
            and self._is_independent_word(right)
        ):
            return False
        return True


def is_plausible_caption(text: str, normalizer: SpanishNormalizer, min_dict_hit: float = 0.55) -> bool:
    """Reject map-contour OCR gibberish while keeping real Spanish plate captions."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if len(cleaned) < 12:
        return False
    toks = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,}", cleaned)
    if len(toks) < 3:
        return False
    raw_parts = cleaned.split()
    single_char_frac = sum(1 for t in raw_parts if len(t) == 1) / max(1, len(raw_parts))
    if single_char_frac > 0.28:
        return False
    # Reject symbol/contour clutter (`$`, brackets, isolated pipes, stray digits)
    weird = len(re.findall(r"[\[\]\{\}\|\\=~<>^_\$]", cleaned))
    if weird >= 1:
        return False
    digit_toks = sum(1 for t in raw_parts if re.search(r"\d", t) and not re.match(r"^(?:1[0-9]{3}|20[0-9]{2}|[0-9]{1,3}[.,]?)$", t))
    if digit_toks >= 2:
        return False
    # Require real multi-letter words (prevents short uppercase map abbreviations passing dict-hit)
    real_long = sum(1 for t in toks if len(t) >= 4 and normalizer.is_known_word(t))
    if len(raw_parts) >= 5 and real_long < max(2, int(0.32 * len(toks))):
        return False
    return normalizer.dict_hit_rate(cleaned) >= min_dict_hit


def resolve_accented_name(name: str, reference_names: list[str]) -> str:
    """Prefer accented spelling (e.g. `'Miguel Ángel Berumen'`) when matched unaccented."""
    key = strip_accents(name).lower().strip()
    for ref in reference_names:
        bare = re.sub(r"^[^:]{1,25}:\s*", "", ref).strip()
        if strip_accents(bare).lower() == key and bare != name:
            # Prefer the form containing more diacritics
            if sum(1 for c in bare if ord(c) > 127) > sum(1 for c in name if ord(c) > 127):
                return bare
    return name
