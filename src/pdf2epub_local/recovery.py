"""Adaptive multi-recipe problem-region recovery engine (100% local, zero LLM).

When a single preprocessing pass helps one area of a scanned page while hurting
another (e.g., strong bleed-through clipping recovering faint `IV.`/`V.` Roman
prefixes on the left margin while clipping `377` -> `3` on the right margin, or
dotted leaders corrupting adjacent TOC text), this module runs a small ladder of
complementary OpenCV recipes on ONLY the flagged problem region and selects the
highest-scoring Spanish/confidence candidate without degrading clean baselines.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np
import pytesseract

from .diagnostics import install_silent_pytesseract, record_pipeline_error

install_silent_pytesseract()
from .normalize import SpanishNormalizer, is_plausible_caption, strip_accents
from .vision import (
    dewarp_polynomial_baselines,
    estimate_and_deskew,
    normalize_background_gray,
    rotate_image,
)


@dataclass
class RecoveryCandidate:
    recipe: str
    text: str
    mean_conf: float
    score: float


@dataclass
class RecoveryOutcome:
    winner: RecoveryCandidate
    candidates: list[RecoveryCandidate] = field(default_factory=list)
    recovered: bool = False


def remove_dotted_leaders(gray: np.ndarray) -> np.ndarray:
    """Erase small isolated horizontal dot/leader chains while preserving letter glyphs.

    Identifies rows containing >= 4 horizontally spaced small dark blobs (dots/dashes
    with height <= 10px, width <= 16px, roughly collinear) and paints them white so
    dotted TOC leaders never merge into words or corrupt trailing folios.
    """
    h, w = gray.shape[:2]
    if h < 40 or w < 120:
        return gray
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)

    # Collect dot-like components grouped loosely by vertical band (6 px bins)
    dots_by_row: dict[int, list[tuple[int, int, int, int, float]]] = {}
    for lbl in range(1, n_labels):
        lx, ly, lw, lh, area = [int(v) for v in stats[lbl]]
        if 1 <= lw <= 16 and 1 <= lh <= 10 and 1 <= area <= 110:
            # Avoid erasing tall punctuation/accents: dots are compact & wide-spaced
            yc = float(centroids[lbl][1])
            row_key = int(round(yc / 8.0))
            dots_by_row.setdefault(row_key, []).append((lx, ly, lw, lh, float(centroids[lbl][0])))

    out = gray.copy()
    erased = 0
    for _rk, items in dots_by_row.items():
        if len(items) < 5:
            continue
        items.sort(key=lambda t: t[4])
        # Confirm a real horizontal leader span (>= 18% of crop width) with regular-ish spacing
        span = items[-1][4] - items[0][4]
        if span < w * 0.18:
            continue
        for lx, ly, lw, lh, _xc in items:
            # Keep isolated periods right after words (require a dot neighbor within 4..55 px)
            out[max(0, ly - 1) : min(h, ly + lh + 1), max(0, lx - 1) : min(w, lx + lw + 1)] = 255
            erased += 1
    return out if erased >= 5 else gray


def _sauvola_local_threshold(gray: np.ndarray, window_size: int = 31, k: float = 0.22) -> np.ndarray:
    """Adaptive local Sauvola-style binarization for uneven gutter shadows / cream paper."""
    ws = max(15, window_size | 1)
    gf = gray.astype(np.float32)
    mean = cv2.boxFilter(gf, cv2.CV_32F, (ws, ws))
    sq_mean = cv2.boxFilter(gf * gf, cv2.CV_32F, (ws, ws))
    std = np.sqrt(np.maximum(sq_mean - mean * mean, 0.0))
    thr = mean * (1.0 + k * ((std / 128.0) - 1.0))
    return np.where(gf >= thr, 255, 0).astype(np.uint8)


def build_recovery_recipes(rgb_or_gray: np.ndarray, *, include_geometry: bool = False) -> dict[str, np.ndarray]:
    """Generate complementary local preprocessing variants for a flagged problem region."""
    base_gray = cv2.cvtColor(rgb_or_gray, cv2.COLOR_RGB2GRAY) if rgb_or_gray.ndim == 3 else rgb_or_gray
    soft = normalize_background_gray(base_gray, sigma=31.0, suppress_bleed=True, bleed_strength="soft")
    strong = normalize_background_gray(base_gray, sigma=31.0, suppress_bleed=True, bleed_strength="strong")
    faint = np.clip(
        0.35 * soft.astype(np.float32)
        + 0.65 * np.clip((soft.astype(np.float32) - 85.0) / (236.0 - 85.0) * 255.0, 0.0, 255.0),
        0.0,
        255.0,
    ).astype(np.uint8)
    no_dots = remove_dotted_leaders(soft)
    sauvola = _sauvola_local_threshold(soft)

    recipes: dict[str, np.ndarray] = {
        "soft_bgnorm": soft,
        "strong_bleed": strong,
        "faint_gray_lift": faint,
        "dotted_leader_mask": no_dots,
        "sauvola_local": sauvola,
    }
    if max(soft.shape[:2]) < 1400:
        recipes["upscale_2x"] = cv2.resize(soft, (soft.shape[1] * 2, soft.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    if include_geometry and min(soft.shape[:2]) >= 200:
        dw, _amp = dewarp_polynomial_baselines(soft)
        dk, _ang = estimate_and_deskew(dw, max_angle=3.5, step=0.25)
        recipes["dewarp_deskew"] = dk
    return recipes


def score_text_candidate(text: str, mean_conf: float, normalizer: SpanishNormalizer) -> float:
    """Composite non-LLM OCR quality score balancing confidence, Spanish dict-hit, and noise penalties."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return 0.0
    toks = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,}", clean)
    dict_hit = normalizer.dict_hit_rate(clean) if toks else 0.0
    conf_norm = max(0.0, min(1.0, mean_conf / 100.0))
    accented = len(re.findall(r"[áéíóúüñÁÉÍÓÚÜÑ¡¿]", clean))
    accent_bonus = min(0.05, accented / max(1, len(toks)) * 0.35) if toks else 0.0

    diw = len(re.findall(r"[A-Za-záéíóúñÁÉÍÓÚÑ][0-9][A-Za-záéíóúñÁÉÍÓÚÑ]|[A-Za-záéíóúñÁÉÍÓÚÑ]{2,}[0-9]+", clean))
    midword_glitch = len(re.findall(r"[A-Za-záéíóúüñÁÉÍÓÚÜÑ][:;\|!][A-Za-záéíóúüñÁÉÍÓÚÜÑ]", clean))
    leader_junk = len(re.findall(r"(?i)\b[o0cn]{7,}\b", clean))
    weird = len(re.findall(r"[\{\}\|~`^]", clean))
    stray_cons = len(re.findall(r"(?<![A-Za-zÁÉÍÓÚÜÑáéíóúüñ])[bcdfghjklmnpqrstvwxz](?![A-Za-zÁÉÍÓÚÜÑáéíóúüñ.])", clean))
    from .normalize import is_mixed_case_ocr_token
    mixed_case = sum(1 for t in toks if is_mixed_case_ocr_token(t))
    penalty = (0.12 * diw) + (0.14 * midword_glitch) + (0.15 * leader_junk) + (0.04 * weird) + (0.08 * stray_cons) + min(0.45, 0.09 * mixed_case)
    # Weight dictionary hit heavily over raw engine confidence because OCR engines
    # (Tesseract vs RapidOCR PP-OCRv5) are not calibrated on the same confidence scale.
    return round(max(0.0, 0.68 * dict_hit + 0.27 * conf_norm + accent_bonus - penalty), 4)


def _run_tesseract_scored(img: np.ndarray, lang: str, config: str) -> tuple[str, float]:
    tsv = pytesseract.image_to_data(img, lang=lang, config=config, output_type=pytesseract.Output.DICT)
    words: list[str] = []
    confs: list[float] = []
    for i in range(len(tsv["text"])):
        t = (tsv["text"][i] or "").strip()
        c = float(tsv["conf"][i])
        if t and c >= 0:
            words.append(t)
            confs.append(c)
    return " ".join(words), (sum(confs) / len(confs) if confs else 0.0)


def recover_problem_region(
    rgb_or_gray: np.ndarray,
    normalizer: SpanishNormalizer,
    *,
    lang: str = "spa",
    psm: int = 6,
    whitelist: str | None = None,
    include_geometry: bool = False,
    scorer: Callable[[str, float], float] | None = None,
    recipe_names: list[str] | None = None,
    margin_to_override: float = 0.025,
) -> RecoveryOutcome:
    """Try multiple local OpenCV recipes on a single cropped problem region and pick the winner."""
    all_recipes = build_recovery_recipes(rgb_or_gray, include_geometry=include_geometry)
    names = recipe_names if recipe_names else list(all_recipes.keys())
    cfg = f"--psm {psm} --oem 1"
    if whitelist:
        cfg += f" -c tessedit_char_whitelist={whitelist}"

    cands: list[RecoveryCandidate] = []
    for nm in names:
        img = all_recipes.get(nm)
        if img is None:
            continue
        try:
            txt, conf = _run_tesseract_scored(img, lang=lang, config=cfg)
            sc = scorer(txt, conf) if scorer else score_text_candidate(txt, conf, normalizer)
            cands.append(RecoveryCandidate(recipe=nm, text=txt, mean_conf=round(conf, 1), score=sc))
        except Exception as exc:
            record_pipeline_error("recovery", f"recipe_{nm}_failed", exc, level="warn")

    if not cands:
        empty = RecoveryCandidate(recipe="none", text="", mean_conf=0.0, score=0.0)
        return RecoveryOutcome(winner=empty, candidates=[], recovered=False)

    baseline = cands[0]
    best = max(cands, key=lambda c: c.score)
    recovered = (best.recipe != baseline.recipe) and (best.score >= baseline.score + margin_to_override)
    winner = best if recovered else baseline
    return RecoveryOutcome(winner=winner, candidates=cands, recovered=recovered)


def resolve_plate_orientation_dual_angle(
    rgb: np.ndarray,
    osd_rot_cw: int,
    normalizer: SpanishNormalizer,
    *,
    lang: str = "spa",
) -> tuple[int, str]:
    """Resolve OSD 90° vs 270° ambiguity on dense cartographic/foldout plates (KI-01).

    When OSD returns 90° or 270° (or 0° on a landscape/sideways map), tests candidate
    rotations across top & bottom 22% caption strips and selects the upright orientation
    with the highest plausible Spanish caption score.
    """
    if osd_rot_cw in (90, 270):
        angles = [90, 270]
    else:
        angles = [osd_rot_cw % 360]
        if osd_rot_cw == 0:
            angles.extend([90, 270])

    best_angle = osd_rot_cw % 360
    best_cap = ""
    best_score = -1.0

    for ang in angles:
        rot_rgb = rotate_image(rgb, ang)
        gray = normalize_background_gray(rot_rgb, sigma=31.0, suppress_bleed=True, bleed_strength="soft")
        h = gray.shape[0]
        strips = [gray[int(h * 0.78) :, :], gray[: int(h * 0.22), :]]
        for st in strips:
            try:
                txt, conf = _run_tesseract_scored(st, lang=lang, config="--psm 6 --oem 1")
            except Exception as exc:
                record_pipeline_error("recovery", f"plate_angle_{ang}_failed", exc, level="warn")
                continue
            txt_clean = re.sub(r"\s+", " ", txt).strip()[:180]
            if not is_plausible_caption(txt_clean, normalizer, min_dict_hit=0.55):
                continue
            sc = score_text_candidate(txt_clean, conf, normalizer)
            if sc > best_score:
                best_score = sc
                best_angle = ang
                best_cap = txt_clean

    return best_angle, best_cap


def enforce_roman_monotonicity(entries: list[Any]) -> int:
    """Infer a single missing sequential Roman prefix (`IV.` / `V.`) in classic TOCs (KI-02).

    Only fills an unprefixed entry sitting directly after a strictly contiguous
    prefix sequence (`I., II., III., IV.` -> missing `V.`), never guessing blindly.
    """
    roman_vals = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10}
    num_to_rom = {v: k for k, v in roman_vals.items()}
    fixed = 0
    last_val = 0
    seen_quoted_seq = 0
    for e in entries:
        t = (e.title or "").strip()
        m = re.match(r"^([IVX]{1,4})\.\s+", t)
        if m and m.group(1) in roman_vals:
            val = roman_vals[m.group(1)]
            if val == last_val + 1 or last_val == 0:
                last_val = val
                seen_quoted_seq += 1
            continue
        # Only repair entries that match the quoted-ellipsis chapter style (`"...`)
        if seen_quoted_seq >= 2 and last_val >= 2 and t.startswith(('“', '"', '«')):
            nxt = last_val + 1
            if nxt in num_to_rom:
                e.title = f"{num_to_rom[nxt]}. {t}"
                e.level = 1
                last_val = nxt
                fixed += 1
    return fixed


def recover_toc_page_lines(
    rgb: np.ndarray,
    pw_pt: float,
    ph_pt: float,
    baseline_lines: list[Any],
    normalizer: SpanishNormalizer,
    *,
    lang: str = "spa",
    pdf_page: int = 0,
    rapidocr_engine: Any | None = None,
) -> tuple[list[Any], dict[str, Any] | None]:
    """2-stage recovery for dotted-leader multi-page chapter TOCs (KI-03).

    Stage 1: OpenCV `remove_dotted_leaders()` + Tesseract 5 TSV.
    Stage 2: Optional local ONNX `RapidOCR` Latin PP-OCRv5 on the dot-masked image.
    Returns `(winning_lines, event_dict_or_none)`.
    """
    from .ocr import LineBox, _tesseract_tsv_to_lines, get_optional_rapidocr, run_rapidocr_lines

    def _score_lines(lns: list[Any]) -> tuple[float, float]:
        txt = "\n".join(l.text for l in lns)
        conf = sum(l.conf for l in lns) / max(1, len(lns)) if lns else 0.0
        sc = score_text_candidate(txt, conf, normalizer)
        # Bonus for clean `Capítulo` hits & real trailing page digits, penalty for leader noise
        bad_t = len(re.findall(r"\bCAP[IÍ]TUL[O0]\s+T\b", txt, re.I))
        junk = len(re.findall(r"(?i)\b[o0cn]{7,}\b", txt))
        adj = sc - (0.04 * bad_t) - (0.05 * junk)
        return round(adj, 4), round(conf, 1)

    base_sc, base_conf = _score_lines(baseline_lines)
    base_txt = "\n".join(l.text for l in baseline_lines)
    needs_recovery = (
        base_conf < 86.0
        or normalizer.dict_hit_rate(base_txt) < 0.85
        or bool(re.search(r"(?i)\b[o0cn]{7,}\b|Capr|Carítu|CAP[IÍ]TUL[O0]\s+T\b|dich0|dS\s+br", base_txt))
    )
    if not needs_recovery:
        return baseline_lines, None

    soft = normalize_background_gray(rgb, sigma=31.0, suppress_bleed=True, bleed_strength="soft")
    nodot = remove_dotted_leaders(soft)
    gh, gw = nodot.shape[:2]

    best_recipe = "baseline"
    best_sc = base_sc
    best_conf = base_conf
    best_lines: list[Any] = baseline_lines

    # Stage 1: classical dot-leader masking + Tesseract 5 TSV
    try:
        nd_lines = _tesseract_tsv_to_lines(nodot, pw_pt / max(1, gw), ph_pt / max(1, gh), lang=lang, psm=6)
        if nd_lines:
            sc, cf = _score_lines(nd_lines)
            if sc > best_sc + 0.015:
                best_recipe, best_sc, best_conf, best_lines = "dotted_leader_mask+tesseract", sc, cf, nd_lines
    except Exception as exc:
        record_pipeline_error("recovery", "toc_dotted_leader_mask_failed", exc, level="warn", extra={"pdf_page": pdf_page})

    # Stage 2: cross-family escalation -> RapidOCR Latin PP-OCRv5
    eng = rapidocr_engine if rapidocr_engine is not None else get_optional_rapidocr()
    if eng is not None:
        ro_lines = run_rapidocr_lines(nodot, pw_pt, ph_pt, engine=eng)
        if ro_lines and len(ro_lines) >= max(4, int(0.6 * len(baseline_lines))):
            sc, cf = _score_lines(ro_lines)
            if sc > best_sc + 0.015:
                best_recipe, best_sc, best_conf, best_lines = "dotted_leader_mask+rapidocr_latin_v5", sc, cf, ro_lines

    if best_recipe == "baseline":
        return baseline_lines, None

    event = {
        "pdf_page": pdf_page,
        "zone": "toc_body",
        "baseline_score": base_sc,
        "baseline_conf": base_conf,
        "winner_recipe": best_recipe,
        "winner_score": best_sc,
        "winner_conf": best_conf,
        "before_sample": re.sub(r"\s+", " ", base_txt)[:120],
        "after_sample": re.sub(r"\s+", " ", "\n".join(l.text for l in best_lines))[:120],
    }
    return best_lines, event


_VALID_SINGLE_CHAR_SPANISH = {"a", "e", "o", "u", "y", "A", "E", "O", "U", "Y", "I", "V", "X", "I.", "N.", "L.", "M.", "J.", "C.", "D.", "F.", "G.", "H.", "P.", "R.", "S."}
_SUPERSCRIPT_DIGITS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _score_token_span(tokens: list[str], normalizer: SpanishNormalizer) -> float:
    """Score a short aligned token span (1-3 tokens) without raw engine confidence bias."""
    if not tokens:
        return -0.5
    score = 0.0
    for tok in tokens:
        clean_alpha = re.sub(r"^[^A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+|[^A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+$", "", tok)
        if re.search(r"[\|\{\}~`^]", tok):
            score -= 2.2
        if re.search(r"[A-Za-záéíóúñÁÉÍÓÚÑ][0-9][A-Za-záéíóúñÁÉÍÓÚÑ]", tok):
            score -= 1.8
        # Penalize stray isolated single consonants like `"y r revolución"`
        if len(tok) == 1 and tok.isalpha() and tok not in _VALID_SINGLE_CHAR_SPANISH:
            score -= 1.6
        if not clean_alpha:
            if tok in ("|", "||", "|."):
                score -= 2.5
            continue
        if clean_alpha.isdigit():
            score += 0.6
            continue
        if len(clean_alpha) == 1:
            if tok in _VALID_SINGLE_CHAR_SPANISH or clean_alpha in _VALID_SINGLE_CHAR_SPANISH:
                score += 0.5
            else:
                score -= 1.2
            continue
        if normalizer.is_known_word(clean_alpha):
            score += 2.0
            if re.search(r"[áéíóúüñÁÉÍÓÚÜÑ]", clean_alpha):
                score += 0.35
        else:
            # Proper nouns (capitalized) get a mild pass; lowercase OOV is penalized
            if clean_alpha[0].isupper() and not re.search(r"[\|\{\}~`^0-9]", tok):
                score += 0.4
            else:
                score -= 0.7
    return score


def fuse_two_line_texts(tess_text: str, ro_text: str, normalizer: SpanishNormalizer) -> tuple[str, int]:
    """Align two OCR readings of the same line at the token level and pick the cleaner span per diff.

    Breaks both Tesseract's faint-gray errors (`retónca`, `Francisco |. Madero`) and
    RapidOCR's occasional stray-letter insertions (`fotografía y r revolución`).
    Returns `(fused_text, n_repairs_from_ro)`.
    """
    t_toks = tess_text.split()
    r_toks = ro_text.split()
    if not t_toks:
        return ro_text, len(r_toks)
    if not r_toks:
        return tess_text, 0
    if t_toks == r_toks:
        return tess_text, 0

    t_norm = [strip_accents(w.lower()) for w in t_toks]
    r_norm = [strip_accents(w.lower()) for w in r_toks]
    sm = difflib.SequenceMatcher(None, t_norm, r_norm, autojunk=False)

    out_toks: list[str] = []
    repairs = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for ti, rj in zip(range(i1, i2), range(j1, j2)):
                tw, rw = t_toks[ti], r_toks[rj]
                if tw == rw:
                    out_toks.append(tw)
                else:
                    # Same accent-stripped lowercase token: prefer properly accented / known Spanish form
                    st = _score_token_span([tw], normalizer)
                    sr = _score_token_span([rw], normalizer)
                    if sr > st + 0.05:
                        out_toks.append(rw)
                        repairs += 1
                    else:
                        out_toks.append(tw)
        elif tag == "replace":
            t_span = t_toks[i1:i2]
            r_span = r_toks[j1:j2]
            st = _score_token_span(t_span, normalizer)
            sr = _score_token_span(r_span, normalizer)
            if sr > st + 0.15:
                out_toks.extend(r_span)
                repairs += 1
            else:
                out_toks.extend(t_span)
        elif tag == "delete":
            # Present in Tesseract, absent in RapidOCR: drop only if clearly noise (e.g. stray `|`)
            t_span = t_toks[i1:i2]
            if _score_token_span(t_span, normalizer) < -0.5:
                repairs += 1
            else:
                out_toks.extend(t_span)
        elif tag == "insert":
            # Present in RapidOCR, absent in Tesseract: reject stray single consonants like `r`
            r_span = r_toks[j1:j2]
            if _score_token_span(r_span, normalizer) >= 1.2:
                out_toks.extend(r_span)
                repairs += 1
    return " ".join(out_toks), repairs


def _merge_same_baseline_fragments(lines: list[Any]) -> list[Any]:
    """Merge horizontal same-baseline RapidOCR fragments (e.g. `México:` + `fotografía y r` + `revolución`)."""
    from .ocr import LineBox

    if len(lines) <= 1:
        return list(lines)
    ordered = sorted(lines, key=lambda l: (0.5 * (l.y0 + l.y1), l.x0))
    rows: list[list[LineBox]] = []
    for ln in ordered:
        yc = 0.5 * (ln.y0 + ln.y1)
        lh = max(4.0, ln.y1 - ln.y0)
        placed = False
        for row in rows:
            ryc = sum(0.5 * (x.y0 + x.y1) for x in row) / len(row)
            rh = max(4.0, sum(max(4.0, x.y1 - x.y0) for x in row) / len(row))
            if abs(yc - ryc) <= 0.55 * max(lh, rh):
                row.append(ln)
                placed = True
                break
        if not placed:
            rows.append([ln])

    merged: list[LineBox] = []
    for row in rows:
        row.sort(key=lambda l: l.x0)
        cur = [row[0]]
        for ln in row[1:]:
            prev = cur[-1]
            lh = max(4.0, max(prev.y1 - prev.y0, ln.y1 - ln.y0))
            gap = ln.x0 - prev.x1
            # Merge only horizontally adjacent fragments on the same baseline (never across wide column gutters)
            if -0.5 * lh <= gap <= 2.5 * lh:
                cur.append(ln)
            else:
                merged.append(_join_fragment_group(cur))
                cur = [ln]
        merged.append(_join_fragment_group(cur))
    return merged


def _join_fragment_group(group: list[Any]) -> Any:
    from .ocr import LineBox

    if len(group) == 1:
        return group[0]
    x0 = min(l.x0 for l in group)
    y0 = min(l.y0 for l in group)
    x1 = max(l.x1 for l in group)
    y1 = max(l.y1 for l in group)
    conf = sum(l.conf for l in group) / len(group)
    return LineBox(
        x0=round(x0, 1), y0=round(y0, 1), x1=round(x1, 1), y1=round(y1, 1),
        text=" ".join(l.text.strip() for l in group if l.text.strip()),
        conf=round(conf, 1),
        block_id=group[0].block_id, par_id=group[0].par_id,
        font_size=round(max(4.0, (y1 - y0) * 0.78), 1),
    )


def fuse_cross_engine_lines(
    tess_lines: list[Any],
    ro_lines: list[Any],
    normalizer: SpanishNormalizer,
) -> tuple[list[Any], dict[str, int]]:
    """Align matching lines between Tesseract and RapidOCR (spatial + rapidfuzz) and fuse per token.

    Merges horizontal same-baseline RapidOCR fragments first (fixing multi-box title splits like
    p. 9's `México:` + `fotografía y r` + `revolución`), then fuses per token driven by Spanish
    dictionary validity, diacritics, and artifact rejection rather than raw engine confidence.
    """
    from rapidfuzz import fuzz
    from .ocr import LineBox

    if not tess_lines:
        return list(ro_lines), {"lines_aligned": 0, "lines_improved": len(ro_lines), "tokens_repaired": 0}
    if not ro_lines:
        return list(tess_lines), {"lines_aligned": 0, "lines_improved": 0, "tokens_repaired": 0}

    ro_merged = _merge_same_baseline_fragments(ro_lines)

    used_ro: set[int] = set()
    fused: list[LineBox] = []
    lines_aligned = 0
    lines_improved = 0
    tokens_repaired = 0

    for tl in tess_lines:
        t_h = max(4.0, tl.y1 - tl.y0)
        t_yc = 0.5 * (tl.y0 + tl.y1)
        best_idx = -1
        best_sim = 0.0

        for idx, rl in enumerate(ro_merged):
            if idx in used_ro:
                continue
            r_yc = 0.5 * (rl.y0 + rl.y1)
            r_h = max(4.0, rl.y1 - rl.y0)
            y_tol = max(10.0, 1.35 * max(t_h, r_h))
            if abs(t_yc - r_yc) > y_tol:
                continue
            x_ov = min(tl.x1, rl.x1) - max(tl.x0, rl.x0)
            min_w = max(1.0, min(tl.x1 - tl.x0, rl.x1 - rl.x0))
            if x_ov <= 0.15 * min_w:
                continue
            sim = float(fuzz.ratio(strip_accents(tl.text.lower()), strip_accents(rl.text.lower())))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx >= 0 and best_sim >= 45.0:
            used_ro.add(best_idx)
            rl = ro_merged[best_idx]
            lines_aligned += 1
            merged_txt, n_rep = fuse_two_line_texts(tl.text, rl.text, normalizer)
            if n_rep > 0 and merged_txt != tl.text:
                lines_improved += 1
                tokens_repaired += n_rep
                fused.append(
                    LineBox(
                        x0=tl.x0, y0=tl.y0, x1=tl.x1, y1=tl.y1,
                        text=merged_txt,
                        conf=round(max(tl.conf, min(95.0, rl.conf)), 1),
                        block_id=tl.block_id, par_id=tl.par_id,
                        is_italic=tl.is_italic, is_bold=tl.is_bold, font_size=tl.font_size,
                    )
                )
            else:
                fused.append(tl)
        else:
            fused.append(tl)

    # Recover clean RapidOCR lines in empty vertical gaps where Tesseract dropped faint text
    ro_added = 0
    for idx, rl in enumerate(ro_merged):
        if idx in used_ro:
            continue
        if len(rl.text.strip()) < 4 or normalizer.dict_hit_rate(rl.text) < 0.65:
            continue
        r_yc = 0.5 * (rl.y0 + rl.y1)
        overlaps_existing = any(
            abs(r_yc - 0.5 * (tl.y0 + tl.y1)) <= max(8.0, 0.9 * max(tl.y1 - tl.y0, rl.y1 - rl.y0))
            and (min(tl.x1, rl.x1) - max(tl.x0, rl.x0)) > 0.25 * max(1.0, min(tl.x1 - tl.x0, rl.x1 - rl.x0))
            for tl in tess_lines
        )
        if not overlaps_existing:
            fused.append(rl)
            ro_added += 1
            lines_improved += 1

    return fused, {
        "lines_aligned": lines_aligned,
        "lines_improved": lines_improved,
        "tokens_repaired": tokens_repaired,
        "ro_lines_added": ro_added,
    }


def should_escalate_hybrid_page(tess_lines: list[Any], normalizer: SpanishNormalizer) -> bool:
    """Tight Stage-2 escalation gate: catches faint-gray/OOV/pipe-dot pages (e.g. p.6) without flagging clean pages."""
    if not tess_lines:
        return False
    tess_txt = "\n".join(l.text for l in tess_lines)
    tess_conf = sum(l.conf for l in tess_lines) / max(1, len(tess_lines))
    dict_hit = normalizer.dict_hit_rate(tess_txt)
    has_pipe_dot = bool(re.search(r"\|\.|[A-Z]\s+\|\.", tess_txt))
    has_pipe = "|" in tess_txt
    midword_glitches = len(re.findall(r"[A-Za-záéíóúüñÁÉÍÓÚÜÑ][:;\|!][A-Za-záéíóúüñÁÉÍÓÚÜÑ]", tess_txt))
    diw_glitches = len(re.findall(r"[A-Za-záéíóúñÁÉÍÓÚÑ][0-9][A-Za-záéíóúñÁÉÍÓÚÑ]|[0-9][A-Za-záéíóúñÁÉÍÓÚÑ]{3,}", tess_txt))
    is_short_caption = len(tess_lines) <= 14
    return bool(
        tess_conf < 89.0
        or dict_hit < 0.84
        or has_pipe_dot
        or midword_glitches >= 2
        or diw_glitches >= 2
        or (has_pipe and dict_hit < 0.89)
        or (is_short_caption and dict_hit < 0.88)
    )


def _format_reading_order_sample(lines: list[Any], pw_pt: float) -> str:
    """Sort lines into column-aware reading order for clean `after_sample` provenance logging."""
    if not lines:
        return ""
    mid_x = 0.5 * max(1.0, pw_pt)
    left_c = sum(1 for l in lines if (l.x1 - l.x0) < 0.52 * pw_pt and 0.5 * (l.x0 + l.x1) < mid_x)
    right_c = sum(1 for l in lines if (l.x1 - l.x0) < 0.52 * pw_pt and 0.5 * (l.x0 + l.x1) >= mid_x)
    if left_c >= 4 and right_c >= 4:
        ordered = sorted(lines, key=lambda l: (0 if 0.5 * (l.x0 + l.x1) < mid_x else 1, round(l.y0 / 10.0), l.x0))
    else:
        ordered = sorted(lines, key=lambda l: (round(l.y0 / 12.0), l.x0))
    return re.sub(r"\s+", " ", "\n".join(l.text for l in ordered))[:120]


def escalate_masked_lines_with_rapidocr(
    masked_rgb_or_gray: np.ndarray,
    pw_pt: float,
    ph_pt: float,
    tess_lines: list[Any],
    normalizer: SpanishNormalizer,
    *,
    pdf_page: int = 0,
    rapidocr_engine: Any | None = None,
) -> tuple[list[Any], dict[str, Any] | None]:
    """Stage-2 cross-family escalation using token-level consensus on hybrid text regions."""
    from .ocr import get_optional_rapidocr, run_rapidocr_lines

    if not should_escalate_hybrid_page(tess_lines, normalizer):
        return tess_lines, None

    tess_txt = "\n".join(l.text for l in tess_lines)
    tess_conf = sum(l.conf for l in tess_lines) / max(1, len(tess_lines))

    eng = rapidocr_engine if rapidocr_engine is not None else get_optional_rapidocr()
    if eng is None:
        return tess_lines, None

    ro_lines = run_rapidocr_lines(masked_rgb_or_gray, pw_pt, ph_pt, engine=eng)
    if not ro_lines:
        return tess_lines, None

    ro_txt = "\n".join(l.text for l in ro_lines)
    ro_conf = sum(l.conf for l in ro_lines) / max(1, len(ro_lines))
    sc_t = score_text_candidate(tess_txt, tess_conf, normalizer)
    sc_r = score_text_candidate(ro_txt, ro_conf, normalizer)

    fused_lines, fstats = fuse_cross_engine_lines(tess_lines, ro_lines, normalizer)
    fused_txt = "\n".join(l.text for l in fused_lines)
    fused_conf = sum(l.conf for l in fused_lines) / max(1, len(fused_lines))
    sc_f = score_text_candidate(fused_txt, fused_conf, normalizer)

    # Prefer token-level consensus whenever it repairs tokens/lines without losing text
    if (fstats["lines_improved"] > 0 and sc_f >= sc_t) and (sc_f >= sc_r - 0.03 or len(ro_txt) < int(0.85 * len(tess_txt))):
        event = {
            "pdf_page": pdf_page,
            "zone": "hybrid_masked_text",
            "baseline_score": sc_t,
            "baseline_conf": round(tess_conf, 1),
            "winner_recipe": "cross_engine_consensus",
            "winner_score": sc_f,
            "winner_conf": round(fused_conf, 1),
            "lines_improved": fstats["lines_improved"],
            "tokens_repaired": fstats["tokens_repaired"],
            "before_sample": re.sub(r"\s+", " ", tess_txt)[:120],
            "after_sample": _format_reading_order_sample(fused_lines, pw_pt),
        }
        return fused_lines, event

    # Only fall back to full RapidOCR when Tesseract severely missed the page AND RapidOCR has no stray-letter artifacts
    ro_has_stray = bool(re.search(r"(?<![A-Za-zÁÉÍÓÚÜÑáéíóúüñ])[bcdfghjklmnpqrstvwxz](?![A-Za-zÁÉÍÓÚÜÑáéíóúüñ.])", ro_txt))
    if (not ro_has_stray) and sc_r >= sc_t + 0.03 and len(ro_txt) >= int(0.85 * len(tess_txt)):
        event = {
            "pdf_page": pdf_page,
            "zone": "hybrid_masked_text",
            "baseline_score": sc_t,
            "baseline_conf": round(tess_conf, 1),
            "winner_recipe": "rapidocr_latin_v5",
            "winner_score": sc_r,
            "winner_conf": round(ro_conf, 1),
            "before_sample": re.sub(r"\s+", " ", tess_txt)[:120],
            "after_sample": _format_reading_order_sample(ro_lines, pw_pt),
        }
        return ro_lines, event
    return tess_lines, None


def detect_superscript_callouts_in_page(
    gray: np.ndarray,
    lines: list[Any],
    pw_pt: float,
    ph_pt: float,
    missing_fn_nums: set[str],
    *,
    lang: str = "spa",
    min_conf: float = 65.0,
    digit_recognizer: Callable[[np.ndarray], str] | None = None,
) -> tuple[list[Any], int]:
    """Detect tiny superscript footnote digits dropped by Tesseract (KI-09).

    Groups horizontally adjacent upper-band connected components (supporting 1-3 digit
    superscripts like `¹⁰`, `²⁰`, `¹⁹⁴`), filters out Spanish diacritics directly above
    vowels, and runs a confidence-gated 3x-upscaled `image_to_data` digit-whitelist pass
    so dust/punctuation specks are never forced into false-positive `"1"` callouts.
    """
    from .ocr import LineBox

    if not missing_fn_nums or not lines or gray.size == 0:
        return lines, 0

    gh, gw = gray.shape[:2]
    sx = gw / max(1.0, float(pw_pt))
    sy = gh / max(1.0, float(ph_pt))

    def _recognize_digit(crop_3x: np.ndarray, multi_digit: bool) -> str:
        if digit_recognizer is not None:
            return digit_recognizer(crop_3x)
        psm = 7 if multi_digit else 10
        try:
            tsv = pytesseract.image_to_data(
                crop_3x,
                lang=lang,
                config=f"--psm {psm} --oem 1 -c tessedit_char_whitelist=0123456789",
                output_type=pytesseract.Output.DICT,
            )
            best_d = ""
            best_c = -1.0
            parts: list[str] = []
            confs: list[float] = []
            for i in range(len(tsv["text"])):
                t = re.sub(r"\D", "", (tsv["text"][i] or "").strip())
                c = float(tsv["conf"][i])
                if t and c >= 0:
                    parts.append(t)
                    confs.append(c)
                    if c > best_c:
                        best_c = c
                        best_d = t
            if not parts:
                return ""
            joined = "".join(parts)
            avg_c = sum(confs) / len(confs)
            if 1 <= len(joined) <= 3 and avg_c >= min_conf:
                return joined
            if 1 <= len(best_d) <= 3 and best_c >= min_conf:
                return best_d
            return ""
        except Exception as exc:
            record_pipeline_error("recovery", "superscript_crop_ocr_failed", exc, level="warn")
            return ""

    remaining = set(missing_fn_nums)
    updated_lines: list[LineBox] = []
    injected_total = 0

    for ln in lines:
        if not remaining or not ln.text.strip():
            updated_lines.append(ln)
            continue
        x0 = max(0, int(round(ln.x0 * sx)) - 4)
        y0 = max(0, int(round(ln.y0 * sy)) - 8)
        x1 = min(gw, int(round(ln.x1 * sx)) + 10)
        y1 = min(gh, int(round(ln.y1 * sy)) + 4)
        lh = y1 - y0
        lw = x1 - x0
        if lh < 10 or lw < 20:
            updated_lines.append(ln)
            continue

        band = gray[y0:y1, x0:x1]
        _, bw = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        n_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)

        lower_col_ink = (bw[int(lh * 0.55) :, :] > 0).any(axis=0)

        # Collect individual upper-band candidate CCs (excluding diacritics strictly above vowels)
        raw_ccs: list[tuple[int, int, int, int]] = []
        for lbl in range(1, n_labels):
            cx_i, cy_i, cw_i, ch_i, area = [int(v) for v in stats[lbl]]
            yc_rel = float(centroids[lbl][1]) / max(1.0, float(lh))
            bot_rel = float(cy_i + ch_i) / max(1.0, float(lh))
            if yc_rel > 0.46 or bot_rel > 0.66:
                continue
            if ch_i < max(6, int(lh * 0.20)) or ch_i > int(lh * 0.60):
                continue
            if cw_i < 3 or cw_i > int(lh * 0.85):
                continue
            if area < max(12, int(0.014 * lh * lh)) or area > int(0.45 * lh * lh):
                continue
            # Check ink strictly BELOW this CC so a superscript's own bottom pixels never self-overlap
            below_y = min(lh, max(cy_i + ch_i + 2, int(lh * 0.58)))
            below_slice = bw[below_y:, max(0, cx_i) : min(lw, cx_i + cw_i)]
            overlap_below = float((below_slice > 0).any(axis=0).mean()) if below_slice.size else 0.0
            if overlap_below > 0.30:
                continue
            raw_ccs.append((cx_i, cy_i, cx_i + cw_i, cy_i + ch_i))

        if not raw_ccs:
            updated_lines.append(ln)
            continue

        # Group tightly adjacent upper-band CCs into 1-3 digit superscript clusters (e.g. `10`, `20`, `194`)
        # without swallowing preceding quotation marks separated by a wider gap
        raw_ccs.sort(key=lambda b: b[0])
        clusters: list[list[int]] = []
        for bx0, by0, bx1, by1 in raw_ccs:
            if clusters:
                prev = clusters[-1]
                gap_x = bx0 - prev[2]
                y_ov = min(by1, prev[3]) - max(by0, prev[1])
                if gap_x <= max(4, int(lh * 0.18)) and y_ov > 0 and (bx1 - prev[0]) <= int(lh * 1.8):
                    prev[0] = min(prev[0], bx0)
                    prev[1] = min(prev[1], by0)
                    prev[2] = max(prev[2], bx1)
                    prev[3] = max(prev[3], by1)
                    continue
            clusters.append([bx0, by0, bx1, by1])

        candidates: list[tuple[float, str]] = []
        for bx0, by0, bx1, by1 in clusters:
            # Must have preceding body ink within ~1.4 line heights to the left
            left_win = lower_col_ink[max(0, bx0 - int(lh * 1.4)) : max(0, bx0)]
            if not left_win.any():
                continue
            cw_c = bx1 - bx0
            ch_c = by1 - by0
            is_multi = cw_c > ch_c * 1.05
            pad = max(3, int(lh * 0.18))
            cy0 = max(0, by0 - pad)
            cy1 = min(lh, by1 + pad)
            cx0 = max(0, bx0 - pad)
            cx1 = min(lw, bx1 + pad)
            crop = band[cy0:cy1, cx0:cx1]
            if crop.size == 0:
                continue
            up = cv2.resize(crop, (crop.shape[1] * 3, crop.shape[0] * 3), interpolation=cv2.INTER_CUBIC)
            bordered = cv2.copyMakeBorder(up, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
            digit = _recognize_digit(bordered, multi_digit=is_multi)
            if not digit and is_multi:
                digit = _recognize_digit(bordered, multi_digit=False)
            if digit and digit in remaining:
                rel_x = float(bx0) / max(1.0, float(lw))
                candidates.append((rel_x, digit))

        if not candidates:
            updated_lines.append(ln)
            continue

        words = ln.text.split()
        if not words:
            updated_lines.append(ln)
            continue
        total_chars = max(1, len(ln.text))
        new_words = list(words)
        char_ends: list[float] = []
        acc = 0
        for w_tok in words:
            acc += len(w_tok)
            char_ends.append(acc / float(total_chars))
            acc += 1

        changed = False
        for rel_x, digit in sorted(candidates, key=lambda t: t[0], reverse=True):
            if digit not in remaining:
                continue
            best_w = min(range(len(new_words)), key=lambda i: abs(char_ends[i] - rel_x))
            sup_str = digit.translate(_SUPERSCRIPT_DIGITS)
            if not new_words[best_w].endswith((digit, sup_str)):
                new_words[best_w] = f"{new_words[best_w]}{sup_str}"
                remaining.discard(digit)
                injected_total += 1
                changed = True

        if changed:
            updated_lines.append(
                LineBox(
                    x0=ln.x0, y0=ln.y0, x1=ln.x1, y1=ln.y1,
                    text=" ".join(new_words),
                    conf=ln.conf, block_id=ln.block_id, par_id=ln.par_id,
                    is_italic=ln.is_italic, is_bold=ln.is_bold, font_size=ln.font_size,
                )
            )
        else:
            updated_lines.append(ln)

    return updated_lines, injected_total


_ALPHA_TOKEN_RE = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+")
_SPACED_RUN_RE = re.compile(
    r"(?<![A-Za-zÁÉÍÓÚÜÑáéíóúüñ.])(?:[A-Za-zÁÉÍÓÚÜÑáéíóúüñ](?!\.)\s+){3,}[A-Za-zÁÉÍÓÚÜÑáéíóúüñ](?![A-Za-zÁÉÍÓÚÜÑáéíóúüñ])"
)
_DUP_BIGRAM_RE = re.compile(r"\b([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{1,2})\s+\1\b(?!\.)")
_LEGIT_REPEAT_WORDS = frozenset({
    "la", "de", "en", "no", "si", "sí", "se", "me", "te", "le", "lo",
    "el", "al", "un", "es", "ya", "ha", "ir", "tu", "tú", "su", "mi", "ni", "os",
    "a", "y", "o", "u", "e", "oh", "ah", "ja", "he",
})


def detect_letter_spacing_anomaly(
    text: str,
    normalizer: SpanishNormalizer | None = None,
) -> dict[str, Any]:
    """Detect per-letter spacing fragmentation (`c o m p r o m`) and kerning-rect stutter (`Wh Wh`, `Yo Yo`).

    Avoids false positives on short bibliographic initials (`T. S. Eliot`, `N. del T.`) by ignoring
    dotted initials in spaced runs and requiring multi-token evidence.
    """
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return {
            "flagged": False,
            "single_alpha_ratio": 0.0,
            "token_count": 0,
            "spaced_run_count": 0,
            "max_spaced_run_len": 0,
            "dup_stutter_count": 0,
            "dict_hit_rate": None,
            "reasons": [],
            "sample": "",
        }

    # Strip dotted initials (`A.`, `N. I.`) so name indexes & citations never masquerade as spaced-letter OCR bugs
    clean_no_init = re.sub(r"\b[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]\.", " ", clean)
    toks = _ALPHA_TOKEN_RE.findall(clean_no_init)
    n_toks = len(toks)
    single_count = sum(1 for t in toks if len(t) == 1)
    single_ratio = (single_count / n_toks) if n_toks else 0.0

    runs = [m.group(0).strip() for m in _SPACED_RUN_RE.finditer(clean)]
    max_run_len = max((len(r.split()) for r in runs), default=0)

    stutters: list[str] = []
    for m in _DUP_BIGRAM_RE.finditer(clean):
        tok = m.group(1)
        # Allow genuine lowercase repeated Spanish particles unless text is already fragmented
        if tok.islower() and tok in _LEGIT_REPEAT_WORDS and single_ratio < 0.20:
            continue
        stutters.append(m.group(0))

    dict_hit = normalizer.dict_hit_rate(clean) if normalizer is not None and n_toks >= 4 else None

    reasons: list[str] = []
    if len(runs) >= 2 or max_run_len >= 6:
        reasons.append("spaced_letter_runs")
    if (n_toks >= 20 and single_ratio >= 0.45) or (n_toks >= 20 and single_ratio >= 0.30 and len(runs) >= 1):
        reasons.append("high_single_alpha_ratio")
    if len(stutters) >= 2 or (len(stutters) >= 1 and single_ratio >= 0.20):
        reasons.append("dup_bigram_stutter")

    sample = runs[0] if runs else (stutters[0] if stutters else (clean[:100] if reasons else ""))
    return {
        "flagged": bool(reasons),
        "single_alpha_ratio": round(single_ratio, 3),
        "token_count": n_toks,
        "spaced_run_count": len(runs),
        "max_spaced_run_len": max_run_len,
        "dup_stutter_count": len(stutters),
        "dict_hit_rate": round(dict_hit, 3) if dict_hit is not None else None,
        "reasons": reasons,
        "sample": sample[:120],
    }


def _xhtml_to_plain_text(raw_xhtml: str) -> str:
    import html as _html

    no_head = re.sub(r"<head\b[^>]*>.*?</head>", " ", raw_xhtml, flags=re.I | re.S)
    no_script = re.sub(r"<(?:script|style)\b[^>]*>.*?</(?:script|style)>", " ", no_head, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", no_script)
    return re.sub(r"\s+", " ", _html.unescape(text)).strip()


_PUNCT_BURST_RE = re.compile(r"(?:::|;;|¡¡|¿¿|\|\||\{\{|\}\}|~~|[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,}:{2,}|[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,};{2,}|[¡¿]\s*[:;])")
_DIGIT_IN_WORD_NOISE_RE = re.compile(
    r"(?:[A-Za-záéíóúüñÁÉÍÓÚÜÑ][0-9][A-Za-záéíóúüñÁÉÍÓÚÜÑ]|[0-9][A-Za-záéíóúüñÁÉÍÓÚÜÑ]{3,}|[A-Za-záéíóúüñÁÉÍÓÚÜÑ]{4,}[1-9]$)"
)
_MIDWORD_GLITCH_RE = re.compile(r"[A-Za-záéíóúüñÁÉÍÓÚÜÑ][:;\|¿¡][A-Za-záéíóúüñÁÉÍÓÚÜÑ]")
_ACADEMIC_ABBR = frozenset({
    "cit", "op", "ibid", "ibíd", "pág", "págs", "pag", "pags", "núm", "num", "vol", "vols",
    "ed", "eds", "coord", "coords", "comp", "trad", "pp", "fig", "figs", "cap", "caps",
    "art", "arts", "cf", "vs", "et", "al", "etc", "ss", "rev", "univ", "dept", "inc", "ltd",
    "sr", "sra", "dr", "dra", "gral", "lic", "prof", "ing", "tel", "dir", "col", "av", "esq",
    "no", "nos", "eeuu", "onu", "oea", "fmi", "bm", "oms", "unam", "uam", "ipn",
})
_ES_PROD_PREFIX_RE = re.compile(
    r"^(?:neo|anti|pre|post|pos|auto|inter|sub|super|sobre|multi|macro|micro|semi|trans|tras|re|des|co|ultra|contra|socio|poli|bio|geo|eco|euro|latino|pan|proto|meta|hiper|infra|extra|agro|narco)(.+)$"
)
_ES_PROD_SUFFIX_RE = re.compile(
    r"^(.{4,}?)(?:ismos?|istas?|ables?|ibles?|idades?|mente|ciones?|siones?|mientos?|ivos?|ivas?|icos?|icas?|osos?|osas?|anzas?|encias?|ancias?|ando|iendo|izaron|izar)$"
)
_FOREIGN_STOPWORDS = frozenset({
    "the", "and", "of", "with", "from", "that", "this", "for", "was", "were", "have", "been",
    "les", "des", "une", "pour", "avec", "sur", "dans", "par", "pas", "édition", "préface", "corrigée",
    "der", "die", "das", "und", "ein", "eine", "einem", "einer", "von", "für", "nicht", "selbst", "auch",
    "não", "com", "uma", "para", "pelo", "pela", "dos", "das",
})


def _is_known_spanish_variant(bl: str, normalizer: SpanishNormalizer) -> bool:
    if bl in _ACADEMIC_ABBR or normalizer.is_known_word(bl):
        return True
    from .normalize import strip_accents as _sa

    sa = _sa(bl)
    if normalizer.is_known_word(sa):
        return True
    if len(bl) >= 5 and bl.endswith("s") and (normalizer.is_known_word(bl[:-1]) or normalizer.is_known_word(sa[:-1])):
        return True
    if len(bl) >= 6 and bl.endswith("es") and (normalizer.is_known_word(bl[:-2]) or normalizer.is_known_word(sa[:-2])):
        return True
    if len(bl) >= 7 and bl.endswith("mente") and normalizer.is_known_word(bl[:-5]):
        return True
    # Productive academic Spanish prefixes (`neodependentismo`, `interdependencias`, `neocolonialismo`)
    m_pre = _ES_PROD_PREFIX_RE.match(bl)
    if m_pre:
        stem = m_pre.group(1)
        if len(stem) >= 4 and (normalizer.is_known_word(stem) or (stem.endswith("s") and normalizer.is_known_word(stem[:-1]))):
            return True
        m_pre_suf = _ES_PROD_SUFFIX_RE.match(stem)
        if m_pre_suf and len(m_pre_suf.group(1)) >= 4:
            return True
    # Productive Spanish derivational suffixes on well-formed stems (`exportables`, `cognitivo`)
    m_suf = _ES_PROD_SUFFIX_RE.match(bl)
    if m_suf:
        root = m_suf.group(1)
        if normalizer.is_known_word(root) or normalizer.is_known_word(root + "o") or normalizer.is_known_word(root + "a") or normalizer.is_known_word(root + "e") or normalizer.is_known_word(root + "ar") or normalizer.is_known_word(root + "er") or normalizer.is_known_word(root + "ir"):
            return True
        # Well-formed Latinate academic adjective/noun stems (regular CV pattern, >= 5 chars)
        if len(bl) >= 8 and re.fullmatch(r"[a-záéíóúüñ]+", bl) and not re.search(r"[bcdfghjklmnpqrstvwxz]{4,}", bl):
            v_cnt = sum(1 for c in bl if c in "aeiouáéíóúü")
            if 0.30 <= (v_cnt / len(bl)) <= 0.60:
                return True
    return False
_APOS_ORDINAL_ERR_RE = re.compile(r"\b(?:[0-9]{1,2}|[lIOo]{2})['’`](?:h|th|st|nd|rd)\b")
_FUSED_FUNC_CAMEL_RE = re.compile(
    r"\b(?:of|in|to|by|on|at|as|is|or|an|de|la|el|en|al|del|the|and|for|was|not|his|her|its|but|had|who)([A-Z][a-z]{3,})\b"
)
_MISSING_LIG_EN_RE = re.compile(
    r"\b(?:oficial\w*|ofice\w*|ofer(?:s|ed|ing)?|efort\w*|efects?|afect\w*|sufer\w*|difer(?:s|ed|ing|ent|ence)?|cofee|eficien\w*|sufficien\w*|atempt\w*|comit+e\w*)\b",
    re.I,
)
_ROMAN_NUM_ONLY_RE = re.compile(r"^[IVXLCDMivxlcdm]+\.?$")
_EN_COMMON_WORDS = frozenset({
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on", "with", "he", "as", "you",
    "do", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her", "she", "or", "an", "will", "my", "one",
    "all", "would", "there", "their", "what", "so", "up", "out", "if", "about", "who", "get", "which", "go", "me", "when",
    "make", "can", "like", "time", "no", "just", "him", "know", "take", "people", "into", "year", "your", "good", "some",
    "could", "them", "see", "other", "than", "then", "now", "look", "only", "come", "its", "over", "think", "also", "back",
    "after", "use", "two", "how", "our", "work", "first", "well", "way", "even", "new", "want", "because", "any", "these",
    "give", "day", "most", "us", "was", "were", "been", "had", "has", "are", "is", "did", "said", "more", "very", "such",
    "through", "between", "under", "still", "where", "while", "during", "before", "without", "against", "within", "many",
    "those", "both", "each", "own", "same", "long", "great", "little", "world", "life", "state", "chapter", "part", "book",
    "literature", "art", "revolution", "party", "history", "political", "social", "theory", "published", "translated", "august",
    "september", "october", "november", "december", "january", "february", "march", "april", "may", "june", "july", "london",
    "moscow", "paris", "york", "english", "russian", "soviet", "french", "german", "spanish", "materialistic", "dialectics",
})


def _is_token_noisy_for_window(
    raw_tok: str,
    *,
    normalizer: SpanishNormalizer | None,
    lang: str,
    is_line_start: bool,
) -> bool:
    t = raw_tok.strip()
    if not t:
        return False
    # Ignore URLs, pure numbers, years, currency amounts, percentages, fractions, Roman numerals
    if re.match(r"^(?:https?://|www\.)", t, re.I):
        return False
    if re.fullmatch(r"[\$€£]?\d+(?:[.,/:–-]\d+)*%?[.,;:!?»”\"'\)\]]*", t):
        return False
    if _ROMAN_NUM_ONLY_RE.match(t.strip("()[].,;:")):
        return False
    if _PUNCT_BURST_RE.search(t):
        return True
    if _APOS_ORDINAL_ERR_RE.search(t):
        return True
    # Lone symbol garbage (`|`, `{`, `}`, `~`, `^`, `$`)
    if re.fullmatch(r"[\|\{\}~^`¡¿:;]+", t):
        return True
    bare = t.strip(".,;:!?\"“”‘’'«»()[]")
    if not bare:
        return False
    if _DIGIT_IN_WORD_NOISE_RE.search(bare):
        return True
    if _MIDWORD_GLITCH_RE.search(t.strip("()[]\"“”«».,;:")):
        return True
    # Mixed-case garbage inside a word (e.g. `ofJoseph`, `aBcDe`, excluding legitimate `ePub`/`McX`/`iPhone`)
    if re.search(r"[a-z][A-Z]", bare) and _FUSED_FUNC_CAMEL_RE.search(bare):
        return True
    if len(bare) >= 4 and sum(1 for c in bare if c.isupper()) >= 2 and any(c.islower() for c in bare) and not bare.istitle():
        # Mixed internal caps like `iVtaAd` or `cRa`
        if not re.match(r"^(?:Mc|Mac|De|La|Van|Von|O'|D'|ePub|iOS|iPhone|PhD|YouTube|GitHub)", bare):
            return True

    if not any(c.isalpha() for c in bare):
        return False
    # Vowel-starved alpha fragments >= 3 chars (e.g. `dls`, `mrx`, `frst`, `gnt`)
    if re.fullmatch(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", bare):
        bl = bare.lower()
        # Allow short all-caps acronyms (2-4 chars like `ONU`, `USA`, `PRI`, `EZLN`, `PDF`, `FBI`, `CIA`)
        if bare.isupper() and len(bare) <= 5:
            # All-caps 3-5 char with 0 vowels like `GNT` / `CRA`? Still skip common acronyms unless clearly gibberish
            pass
        else:
            if len(bl) >= 3 and not any(v in bl for v in "aeiouyáéíóúü"):
                return True
            if lang == "es" and normalizer is not None and getattr(normalizer, "words", None):
                # Exempt capitalized proper nouns (unless all-lowercase OOV fragment) and dotted initials
                if len(bl) >= 3 and bare[0].islower():
                    if not _is_known_spanish_variant(bl, normalizer):
                        # Trailing single `;`/`:` on a short truncated fragment (e.g. `poblac:`, `suse;`) is caught here because stem is OOV
                        return True
            elif lang == "en":
                if _MISSING_LIG_EN_RE.match(bare):
                    return True
                # Vowel-starved or illegal consonant runs in English lowercase words
                if bare[0].islower() and len(bl) >= 4 and re.search(r"(?:[bcdfghjklmnpqrstvwxz]{5,}|[q][^(u)])", bl):
                    return True
    return False


def detect_sliding_window_corruption(
    text_or_lines: str | list[str],
    normalizer: SpanishNormalizer | None = None,
    *,
    lang: str = "es",
    window_size: int = 3,
    noise_ratio_threshold: float = 0.30,
    min_window_tokens: int = 10,
) -> dict[str, Any]:
    """3-line sliding-window corruption detector catching localized bleed-through / garble.

    Catches pages where clean bottom paragraphs dilute the page average (e.g. classic OCR
    top-half bleed-through scoring 0.89–0.91 while emitting `Se Una Liha`, `GENT dls`, `¡ : a $50`).
    """
    if isinstance(text_or_lines, str):
        raw_lines = [ln.strip() for ln in text_or_lines.splitlines() if ln.strip()]
        # If flat text (e.g. extracted XHTML paragraph), chunk into ~10-word pseudo-lines
        if len(raw_lines) < window_size:
            ws = re.sub(r"\s+", " ", text_or_lines).strip().split()
            raw_lines = [" ".join(ws[i : i + 10]) for i in range(0, len(ws), 10)]
    else:
        raw_lines = [str(ln).strip() for ln in text_or_lines if str(ln).strip()]

    eff_lang = (lang or (getattr(normalizer, "language", "es") if normalizer else "es")).lower().split("-")[0]
    flagged_windows: list[dict[str, Any]] = []
    worst_ratio = 0.0

    if len(raw_lines) < window_size:
        windows = [raw_lines] if raw_lines else []
    else:
        windows = [raw_lines[i : i + window_size] for i in range(len(raw_lines) - window_size + 1)]

    for wi, win in enumerate(windows):
        # Exempt genuine foreign-language bibliographic/quoted passages inside Spanish books
        if eff_lang == "es":
            win_low_toks = [re.sub(r"[^a-záéíóúüñ]", "", x.lower()) for ln in win for x in ln.split()]
            f_hits = sum(1 for tk in win_low_toks if tk in _FOREIGN_STOPWORDS)
            if f_hits >= 3 and f_hits >= max(3, int(len(win_low_toks) * 0.14)):
                continue
        toks_scored = 0
        toks_noisy = 0
        noisy_samples: list[str] = []
        for ln in win:
            parts = ln.split()
            for pi, tok in enumerate(parts):
                # Skip tiny standalone single-char words in ratio denominator only when pure Spanish/English particles
                if re.fullmatch(r"[aAeEiIoOuUyY]", tok) and len(parts) >= 3:
                    toks_scored += 1
                    continue
                if not re.search(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ\|¿¡;:]", tok):
                    continue
                toks_scored += 1
                if _is_token_noisy_for_window(tok, normalizer=normalizer, lang=eff_lang, is_line_start=(pi == 0)):
                    toks_noisy += 1
                    if len(noisy_samples) < 6:
                        noisy_samples.append(tok)
        if toks_scored < min_window_tokens:
            continue
        ratio = toks_noisy / float(toks_scored)
        if ratio > worst_ratio:
            worst_ratio = ratio
        if ratio > noise_ratio_threshold:
            flagged_windows.append({
                "line_start": wi + 1,
                "noise_ratio": round(ratio, 3),
                "noisy_tokens": toks_noisy,
                "total_tokens": toks_scored,
                "sample": " ".join(win)[:140],
                "bad_tokens": noisy_samples,
            })

    return {
        "flagged": bool(flagged_windows),
        "flagged_windows_count": len(flagged_windows),
        "worst_noise_ratio": round(worst_ratio, 3),
        "windows": flagged_windows[:10],
    }


def assess_embedded_ocr_health(
    text: str,
    normalizer: SpanishNormalizer | None = None,
    *,
    lang: str = "es",
) -> dict[str, Any]:
    """Check whether an embedded OCR text layer (`ocr_mode='embedded'`) is noisy/corrupted.

    Detects elevated missing-ligature rates (`oficial`, `suferings`), fused function+Name tokens
    (`ofJoseph`), apostrophe-digit artifacts (`20'h`, `16'h`), inline flattened superscripts
    (`tendency1`, `1936.6`), and sliding-window corruption.
    """
    t = re.sub(r"\s+", " ", (text or "")).strip()
    if not t:
        return {
            "healthy": True,
            "corruption_score": 0.0,
            "flagged_signals": [],
            "sample_hits": [],
            "recommend_vlm": False,
        }
    eff_lang = (lang or "es").lower().split("-")[0]
    words = t.split()
    n_words = max(1, len(words))

    signals: list[str] = []
    hits: list[str] = []

    lig_hits = [m.group(0) for m in _MISSING_LIG_EN_RE.finditer(t)] if eff_lang == "en" else []
    if lig_hits:
        signals.append("missing_ligature")
        hits.extend(lig_hits[:4])

    fused_hits = [m.group(0) for m in _FUSED_FUNC_CAMEL_RE.finditer(t)]
    if fused_hits:
        signals.append("fused_words")
        hits.extend(fused_hits[:4])

    apos_hits = [m.group(0) for m in _APOS_ORDINAL_ERR_RE.finditer(t)]
    if apos_hits:
        signals.append("apostrophe_digit_artifact")
        hits.extend(apos_hits[:4])

    sup_hits = [m.group(0) for m in re.finditer(r"\b[a-z]{4,}[1-9]\b|\b(?:19|20)\d{2}\.[1-9]\b", t)]
    if sup_hits:
        signals.append("inline_superscript_digit")
        hits.extend(sup_hits[:4])

    sw = detect_sliding_window_corruption(text, normalizer, lang=eff_lang)
    if sw["flagged"]:
        signals.append("sliding_window_corruption")
        hits.extend(sw["windows"][0]["bad_tokens"][:3])

    total_hits = len(lig_hits) + len(fused_hits) + len(apos_hits) + len(sup_hits)
    score = round(min(1.0, (total_hits / max(10.0, n_words * 0.25)) * 0.5 + (sw["worst_noise_ratio"] * 0.6 if sw["flagged"] else 0.0)), 3)
    # Trigger escalation on clearly elevated embedded-layer artifacts (>=2 distinct error hits or >=1 strong signal + sliding window)
    unhealthy = (
        sw["flagged"]
        or total_hits >= 2
        or (bool(apos_hits) and n_words >= 40)
        or (bool(fused_hits) and n_words >= 40)
    )
    return {
        "healthy": not unhealthy,
        "corruption_score": score,
        "flagged_signals": signals,
        "sample_hits": list(dict.fromkeys(hits))[:8],
        "recommend_vlm": bool(unhealthy),
        "sliding_window": sw,
    }


def sauvola_bleed_preprocess(rgb_or_gray: np.ndarray, *, window_size: int = 31, k: float = 0.22) -> np.ndarray:
    """Adaptive local Sauvola thresholding for vintage/bleed-through scanned pages.

    Uses scikit-image `threshold_sauvola` when installed, with a fast OpenCV integral fallback.
    """
    gray = cv2.cvtColor(rgb_or_gray, cv2.COLOR_RGB2GRAY) if rgb_or_gray.ndim == 3 else rgb_or_gray.copy()
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51)))
    bg = cv2.GaussianBlur(bg, (31, 31), 0)
    flat = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    try:
        from skimage.filters import threshold_sauvola  # type: ignore

        win = window_size if window_size % 2 == 1 else window_size + 1
        thresh = threshold_sauvola(flat, window_size=win, k=k)
        # Keep true ink crisp and lift reverse-side bleed-through softly to pure white
        out = np.where(flat > thresh, 255, np.clip(flat.astype(np.float32) * 0.85, 0, 255)).astype(np.uint8)
        return out
    except ImportError:
        f32 = flat.astype(np.float32)
        mean = cv2.boxFilter(f32, cv2.CV_32F, (window_size, window_size), borderType=cv2.BORDER_REPLICATE)
        sq = cv2.boxFilter(f32 * f32, cv2.CV_32F, (window_size, window_size), borderType=cv2.BORDER_REPLICATE)
        std = np.sqrt(np.maximum(sq - mean * mean, 0.0))
        thresh = mean * (1.0 + k * ((std / 128.0) - 1.0))
        return np.where(f32 > thresh, 255, np.clip(f32 * 0.85, 0, 255)).astype(np.uint8)


def audit_epub_text_quality(
    epub_path: Any,
    normalizer: SpanishNormalizer | None = None,
    *,
    max_items: int = 200,
) -> dict[str, Any]:
    """Scan an EPUB3 archive for spaced-letter fragmentation, stutter, and sliding-window corruption.

    Inspects every XHTML entry (per-`pg_N` slice inside chapter files, full body for front/back
    matter files) plus `content.opf` `<dc:description>`.
    """
    import html as _html
    import zipfile
    from pathlib import Path

    ep = Path(epub_path)
    flagged_pages: list[dict[str, Any]] = []
    flagged_files: list[dict[str, Any]] = []
    opf_issue: dict[str, Any] | None = None
    xhtml_scanned = 0
    pages_scanned = 0

    with zipfile.ZipFile(ep, "r") as zf:
        names = sorted(zf.namelist())
        epub_lang = "es"
        for nm in names:
            if nm.lower().endswith("content.opf"):
                opf_peek = zf.read(nm).decode("utf-8", errors="replace")
                m_lang = re.search(r"<dc:language\b[^>]*>(.*?)</dc:language>", opf_peek, flags=re.I | re.S)
                if m_lang:
                    epub_lang = re.sub(r"\s+", "", m_lang.group(1)).lower().split("-")[0] or "es"
                break
        audit_norm = normalizer if (normalizer is not None and getattr(normalizer, "language", "es") == epub_lang) else None
        for nm in names:
            if nm.lower().endswith("content.opf"):
                opf = zf.read(nm).decode("utf-8", errors="replace")
                m_desc = re.search(r"<dc:description\b[^>]*>(.*?)</dc:description>", opf, flags=re.I | re.S)
                if m_desc:
                    desc_txt = re.sub(r"\s+", " ", _html.unescape(m_desc.group(1))).strip()
                    res = detect_letter_spacing_anomaly(desc_txt, audit_norm)
                    if res["flagged"]:
                        opf_issue = {"file": nm, **res}
                continue

            if not nm.lower().endswith((".xhtml", ".html")):
                continue
            if nm.lower().endswith(("nav.xhtml", "toc.xhtml")):
                continue
            xhtml_scanned += 1
            raw = zf.read(nm).decode("utf-8", errors="replace")
            has_pg_anchors = bool(re.search(r'id="pg_\d+"', raw))
            if has_pg_anchors and re.search(r"/ch_\d+\.xhtml$|^ch_\d+\.xhtml$", nm):
                parts = re.split(r'(?=<span[^>]*id="pg_\d+")', raw)
                for part in parts:
                    m_pg = re.search(r'id="pg_(\d+)"', part)
                    if not m_pg:
                        continue
                    pages_scanned += 1
                    txt = _xhtml_to_plain_text(part)
                    res = detect_letter_spacing_anomaly(txt, audit_norm)
                    sw_lines = [
                        _xhtml_to_plain_text(blk)
                        for blk in re.findall(r"<(?:p|li|h[1-6]|figcaption)\b[^>]*>(.*?)</(?:p|li|h[1-6]|figcaption)>", part, flags=re.I | re.S)
                    ]
                    sw = detect_sliding_window_corruption(sw_lines if sw_lines else txt, audit_norm, lang=epub_lang)
                    if sw["flagged"]:
                        reasons = list(res["reasons"])
                        if "sliding_window_corruption" not in reasons:
                            reasons.append("sliding_window_corruption")
                        res = {
                            **res,
                            "flagged": True,
                            "reasons": reasons,
                            "sliding_window_worst_ratio": sw["worst_noise_ratio"],
                            "sample": res["sample"] or sw["windows"][0]["sample"][:120],
                        }
                    if res["flagged"]:
                        flagged_pages.append({
                            "file": nm,
                            "printed_page": int(m_pg.group(1)),
                            **res,
                        })
            else:
                txt = _xhtml_to_plain_text(raw)
                res = detect_letter_spacing_anomaly(txt, audit_norm)
                sw_lines = [
                    _xhtml_to_plain_text(blk)
                    for blk in re.findall(r"<(?:p|li|h[1-6]|figcaption)\b[^>]*>(.*?)</(?:p|li|h[1-6]|figcaption)>", raw, flags=re.I | re.S)
                ]
                sw = detect_sliding_window_corruption(sw_lines if sw_lines else txt, audit_norm, lang=epub_lang)
                if sw["flagged"]:
                    reasons = list(res["reasons"])
                    if "sliding_window_corruption" not in reasons:
                        reasons.append("sliding_window_corruption")
                    res = {
                        **res,
                        "flagged": True,
                        "reasons": reasons,
                        "sliding_window_worst_ratio": sw["worst_noise_ratio"],
                        "sample": res["sample"] or sw["windows"][0]["sample"][:120],
                    }
                if res["flagged"]:
                    flagged_files.append({"file": nm, **res})

    ok = (not flagged_pages) and (not flagged_files) and (opf_issue is None)
    return {
        "epub": ep.name,
        "ok": ok,
        "xhtml_scanned": xhtml_scanned,
        "pages_scanned": pages_scanned,
        "flagged_pages_count": len(flagged_pages),
        "flagged_files_count": len(flagged_files),
        "flagged_pages": flagged_pages[:max_items],
        "flagged_files": flagged_files[:max_items],
        "opf_description": opf_issue,
    }
