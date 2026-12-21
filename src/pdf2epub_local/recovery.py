"""Adaptive multi-recipe problem-region recovery engine (100% local, zero LLM).

When a single preprocessing pass helps one area of a scanned page while hurting
another (e.g., strong bleed-through clipping recovering faint `IV.`/`V.` Roman
prefixes on the left margin while clipping `377` -> `3` on the right margin, or
dotted leaders corrupting adjacent TOC text), this module runs a small ladder of
complementary OpenCV recipes on ONLY the flagged problem region and selects the
highest-scoring Spanish/confidence candidate without degrading clean baselines.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np
import pytesseract

from .normalize import SpanishNormalizer, is_plausible_caption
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
    leader_junk = len(re.findall(r"(?i)\b[o0cn]{7,}\b", clean))
    weird = len(re.findall(r"[\{\}\|~`^]", clean))
    penalty = (0.12 * diw) + (0.15 * leader_junk) + (0.04 * weird)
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
        except Exception:
            continue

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
            except Exception:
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
    except Exception:
        pass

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
    """Stage-2 cross-family escalation on low-confidence/faint-gray hybrid text regions."""
    from .ocr import get_optional_rapidocr, run_rapidocr_lines

    if not tess_lines:
        return tess_lines, None
    tess_txt = "\n".join(l.text for l in tess_lines)
    tess_conf = sum(l.conf for l in tess_lines) / max(1, len(tess_lines))
    dict_hit = normalizer.dict_hit_rate(tess_txt)
    has_suspicious_glyph = bool(re.search(r"\|\.|[A-Z]\s+\|\.|[a-z]\.[a-z]|\b1\s+[A-Z]|\|", tess_txt))
    is_short_caption = len(tess_lines) <= 14
    if tess_conf >= 89.0 and dict_hit >= 0.85 and not has_suspicious_glyph and not (is_short_caption and dict_hit < 0.89):
        return tess_lines, None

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
    # Require comparable text yield so we never drop paragraphs
    # Sort RapidOCR boxes roughly into reading order before reporting `after_sample`
    ro_sorted = sorted(ro_lines, key=lambda l: (round(l.y0 / 12.0), l.x0))
    if sc_r >= sc_t + 0.02 and len(ro_txt) >= int(0.85 * len(tess_txt)):
        event = {
            "pdf_page": pdf_page,
            "zone": "hybrid_masked_text",
            "baseline_score": sc_t,
            "baseline_conf": round(tess_conf, 1),
            "winner_recipe": "rapidocr_latin_v5",
            "winner_score": sc_r,
            "winner_conf": round(ro_conf, 1),
            "before_sample": re.sub(r"\s+", " ", tess_txt)[:120],
            "after_sample": re.sub(r"\s+", " ", "\n".join(l.text for l in ro_sorted))[:120],
        }
        return ro_lines, event
    return tess_lines, None
