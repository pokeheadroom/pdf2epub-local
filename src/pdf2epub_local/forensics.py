"""Multi-layer PDF forensics, Unicode/mojibake auditing, and page/book classification.

Built on permissive PDF backends (`pypdfium2` + `pdfminer.six`) to handle born-digital
PDFs, standard scanned PDFs, and 3-layer MRC (Mixed Raster Content) scans such as
Internet Archive Scribe PDFs (background JPX + foreground JPX + 1-bit JBIG2 SMask).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .layer_check import classify_page_layer_mode, run_pdf_layer_check
from .pdf_backend import (
    RawWordBox,
    extract_page_words_and_text,
    get_pdf_metadata,
    open_pdf,
    page_has_full_image,
    probe_pdf_structure,
    render_page_rgb_from_doc,
)

WEIRD_MOJIBAKE_CHARS = set("ƒ†‡ˆ‰Š‹ŒŽ™š›œžŸ˛˙˚˘ˇ˝łŁ")

IA_BOILERPLATE_RE = re.compile(
    r"(digitized\s+by\s+the\s+internet\s+archive|kahle/austin\s+foundation|archive\.org/details/)",
    re.I,
)
TOC_HEAD_RE = re.compile(
    r"^\s*(?:[\{\[\(IÍií1|!]\s*)?(?:[ií]ndice(?:\s+de\s+materias|\s+general|\s+anal[ií]tico)?|sumario|contenido|tabla\s+de\s+materias|table\s+of\s+contents|contents|sum[aá]rio|sommaire|table\s+des\s+mati[eè]res)\b",
    re.I | re.M,
)
NAME_INDEX_HEAD_RE = re.compile(
    r"[ií]ndice\s+(?:de\s+nombres(?:\s+propios)?|onom[aá]stico|alfab[eé]tico|anal[ií]tico)",
    re.I,
)
COLOPHON_RE = re.compile(
    r"(isbn\s*[:\-]?\s*[0-9Xx\- ]{10,20}|derechos\s+reservados|dep[oó]sito\s+legal|copyright\s*©|primera\s+edici[oó]n|impreso\s+en\s+m[eé]xico|printed\s+in\s+mexico|se\s+termin[oó]\s+de\s+imprimir|se\s+acab[oó]\s+de\s+imprimir|ejemplares)",
    re.I,
)


@dataclass
class PageProfile:
    pdf_page: int
    width: float
    height: float
    rotation: int
    chars: int
    words: int
    images: int
    has_smask: bool
    born_digital_text: bool
    mean_gray: float
    std_gray: float
    mean_sat: float
    midtone_ratio: float
    photo_score: float
    blur_laplacian: float
    cols_est: int
    gutter_x_frac: float | None
    role: str = "unknown"
    text_sample: str = ""
    layer_mode: str = "flattened_raster"


@dataclass
class BookForensics:
    path: str
    filename: str
    size_mb: float
    n_pages: int
    is_mrc_pdf: bool
    source_creator: str
    source_archive_url: str | None
    metadata_raw: dict[str, str]
    metadata_clean: dict[str, str]
    metadata_issues: list[str]
    embedded_toc: list[Any]
    median_width: float
    median_height: float
    archetype: str  # "text_reflowable_1col" | "text_reflowable_2col" | "visual_photo_book"
    pages: list[PageProfile] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    source_fingerprint: str = ""
    layer_summary: dict[str, Any] = field(default_factory=dict)


def compute_pdf_fingerprint(pdf_path: Path) -> str:
    """Fast deterministic fingerprint (size + mtime_ns + SHA-256 of first/last 64 KB)."""
    p = Path(pdf_path)
    st = p.stat()
    h = hashlib.sha256()
    h.update(str(st.st_size).encode("ascii"))
    h.update(b":")
    h.update(str(st.st_mtime_ns).encode("ascii"))
    with p.open("rb") as fh:
        h.update(fh.read(65536))
        if st.st_size > 65536:
            fh.seek(max(0, st.st_size - 65536))
            h.update(fh.read(65536))
    return h.hexdigest()[:24]


def audit_metadata_value(key: str, raw: str) -> tuple[str, list[str]]:
    issues: list[str] = []
    if not raw:
        return "", issues
    ctrl = sum(1 for c in raw if ord(c) < 32 and c not in "\n\r\t")
    weird = sum(1 for c in raw if c in WEIRD_MOJIBAKE_CHARS)
    combining = sum(1 for c in raw if unicodedata.combining(c))
    if ctrl > 0 or weird >= 3 or (len(raw) > 12 and weird / len(raw) > 0.05):
        issues.append(f"{key}: corrupted/binary mojibake discarded (len={len(raw)}, ctrl={ctrl}, weird={weird})")
        return "", issues
    clean = unicodedata.normalize("NFC", raw).strip()
    if combining > 0:
        issues.append(f"{key}: normalized NFD combining diacritics ({combining}) -> NFC")
    clean = re.sub(r"\s+", " ", clean)
    return clean, issues


def estimate_column_layout_from_words(words: list[RawWordBox], w: float, h: float) -> tuple[int, float | None]:
    if len(words) < 30:
        return (0 if len(words) < 8 else 1), None
    body_words = [wd for wd in words if 0.09 * h < wd.y0 and wd.y1 < 0.91 * h]
    if len(body_words) < 25:
        return 1, None
    bins = np.zeros(100, dtype=np.int32)
    for wd in body_words:
        b0 = max(0, min(99, int(wd.x0 / max(1.0, w) * 100)))
        b1 = max(b0 + 1, min(100, int(np.ceil(wd.x1 / max(1.0, w) * 100))))
        bins[b0:b1] += 1
    left_mean = float(bins[10:43].mean())
    right_mean = float(bins[57:90].mean())
    mid_slice = bins[42:58]
    mid_min = int(mid_slice.min())
    mid_idx = int(42 + np.argmin(mid_slice))
    if left_mean > 6 and right_mean > 6 and mid_min <= max(1, int(0.10 * min(left_mean, right_mean))):
        return 2, round(mid_idx / 100.0, 3)
    return 1, None


def compute_image_metrics_from_rgb(rgb: np.ndarray) -> dict[str, float]:
    """Photo/blank/blur/color classification relative to page paper brightness (p85)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    mean_gray = float(gray.mean())
    std_gray = float(gray.std())
    mean_sat = float(hsv[:, :, 1].mean())
    my, mx = max(1, int(gray.shape[0] * 0.04)), max(1, int(gray.shape[1] * 0.04))
    inner = gray[my:-my, mx:-mx]
    p85 = float(np.percentile(inner, 85))
    midtone_ratio = float(((inner >= 45) & (inner < p85 - 22)).mean())
    # Relative-to-paper tile detector: immune to cream/yellowed paper (e.g. p85=201 vs 240).
    h12 = (inner.shape[0] // 12) * 12
    w12 = (inner.shape[1] // 12) * 12
    if h12 >= 24 and w12 >= 24:
        tiles = inner[:h12, :w12].reshape(h12 // 12, 12, w12 // 12, 12).transpose(0, 2, 1, 3)
        tile_means = tiles.mean(axis=(2, 3))
        tile_p90 = np.percentile(tiles, 90, axis=(2, 3))
        photo_tile_frac = float(((tile_means < p85 - 25.0) & (tile_p90 < p85 - 10.0)).mean())
    else:
        photo_tile_frac = midtone_ratio

    lap_var = float(cv2.Laplacian(inner, cv2.CV_64F).var())
    return {
        "mean_gray": round(mean_gray, 1),
        "std_gray": round(std_gray, 1),
        "mean_sat": round(mean_sat, 1),
        "midtone_ratio": round(midtone_ratio, 4),
        "photo_score": round(photo_tile_frac, 4),
        "blur_laplacian": round(lap_var, 1),
    }


def _classify_page_role(p: PageProfile, idx: int, n_pages: int, text: str, *, no_covers: bool = False) -> str:
    pno = idx + 1
    if not no_covers and pno == 1:
        return "cover"
    if not no_covers and pno == n_pages:
        has_endnote_body = (
            p.chars >= 60
            and p.photo_score < 0.14
            and (
                bool(re.search(r"(?:^|\n)\s*\[\d{1,4}\]\s+\S", text))
                or (p.born_digital_text and p.chars >= 120)
            )
        )
        if not has_endnote_body:
            return "back_cover"
    t_strip = text.strip()
    if pno <= 8 and IA_BOILERPLATE_RE.search(t_strip):
        return "ia_boilerplate"
    if p.photo_score >= 0.28 and p.chars < 260:
        return "illustration_map" if "mapa" in t_strip.lower() else "photo_plate"
    if p.photo_score >= 0.14 and p.chars >= 260:
        return "mixed_spread"
    if p.std_gray < 4.5 or (p.std_gray < 9.0 and p.chars < 25):
        return "blank"
    if (pno <= 16 or pno >= n_pages - 8) and COLOPHON_RE.search(t_strip) and p.chars < 1800:
        return "colophon"
    if pno >= n_pages - 80 and NAME_INDEX_HEAD_RE.search(t_strip[:350]):
        return "name_index"
    if (pno <= 24 or pno >= n_pages - 30) and (
        TOC_HEAD_RE.search(t_strip[:400])
        or (
            len(re.findall(r"(?:\.{3,}|…|\b\d{1,3}\s*$)", t_strip, re.M)) >= 5
            and len(re.findall(r"cap[ií]tulo", t_strip, re.I)) >= 3
        )
    ):
        return "toc"
    if p.chars < 200 and p.images > 0 and p.std_gray >= 10.0:
        if p.photo_score >= 0.12 or "mapa" in t_strip.lower():
            return "illustration_map"
        if len(t_strip) >= 8:
            return "section_divider"
        if p.chars == 0:
            # Image-only scan with no embedded OCR text layer yet, but
            # high-contrast ink (std_gray >= 10.0) — treat as scanned text.
            return "body_1col"
        return "blank"
    if p.cols_est >= 2:
        return "body_2col"
    return "body_1col"


def inspect_pdf(pdf_path: Path, sample_metrics_all: bool = True, *, no_covers: bool = False) -> BookForensics:
    pdf_path = Path(pdf_path)
    fingerprint = compute_pdf_fingerprint(pdf_path)
    layer_report = run_pdf_layer_check(pdf_path)
    probe = probe_pdf_structure(pdf_path)
    doc = open_pdf(pdf_path)
    try:
        n_pages = len(doc)
        raw_meta = get_pdf_metadata(doc)
        clean_meta: dict[str, str] = {}
        issues: list[str] = []
        for k, v in raw_meta.items():
            c, iss = audit_metadata_value(k, v)
            clean_meta[k] = c
            issues.extend(iss)

        creator = clean_meta.get("creator", "")
        kw = clean_meta.get("keywords", "")
        archive_url = None
        m = re.search(r"https?://archive\.org/details/\S+", kw)
        if m:
            archive_url = m.group(0)

        widths, heights = [], []
        pages: list[PageProfile] = []
        pages_with_smask = 0
        two_col_count = 0
        photo_heavy_count = 0
        mixed_count = 0
        digit_in_word = 0
        total_words = 0

        for idx in range(n_pages):
            pno = idx + 1
            pw, ph, rot, txt, words_boxes = extract_page_words_and_text(doc, idx)
            widths.append(pw)
            heights.append(ph)

            words_raw = re.findall(r"\S+", txt)
            c_len = len(txt.strip())
            w_len = len(words_raw)
            total_words += w_len
            for wd in words_raw:
                if re.search(r"[A-Za-záéíóúñÁÉÍÓÚÑ][0-9][A-Za-záéíóúñÁÉÍÓÚÑ]|[A-Za-záéíóúñÁÉÍÓÚÑ]{2,}[0-9]+", wd):
                    if not re.match(r"^(?:[0-9]+[a-zA-Z]{0,2}|1[0-9]{3}|20[0-9]{2}|[IVXLCDM]+)$", wd):
                        digit_in_word += 1

            n_imgs = probe.pages_image_count.get(pno, 0)
            has_smask = pno in probe.pages_with_smask
            if has_smask:
                pages_with_smask += 1

            is_ocr_layer = (pno in probe.pages_with_glyphless) or (pno in probe.pages_with_invisible_text)
            full_img = n_imgs > 0 and page_has_full_image(doc, idx)
            if not is_ocr_layer and full_img and pno in probe.pages_with_smask:
                is_ocr_layer = True
            born_dig = (not is_ocr_layer) and (c_len >= 20)
            p_layer_mode = classify_page_layer_mode(
                has_smask=has_smask,
                is_ocr_overlay=is_ocr_layer,
                n_images=n_imgs,
                has_full_page_image=full_img,
                visible_chars=c_len if born_dig else 0,
            )

            cols_est, gutter = estimate_column_layout_from_words(words_boxes, pw, ph)
            if cols_est >= 2:
                two_col_count += 1

            if sample_metrics_all or pno <= 20 or pno >= n_pages - 10 or c_len < 300:
                rgb = render_page_rgb_from_doc(doc, idx, dpi=30)
                img_m = compute_image_metrics_from_rgb(rgb)
            else:
                img_m = {
                    "mean_gray": 220.0,
                    "std_gray": 30.0,
                    "mean_sat": 5.0,
                    "midtone_ratio": 0.05,
                    "photo_score": 0.05,
                    "blur_laplacian": 200.0,
                }

            pp = PageProfile(
                pdf_page=pno,
                width=round(pw, 1),
                height=round(ph, 1),
                rotation=rot,
                chars=c_len,
                words=w_len,
                images=n_imgs,
                has_smask=has_smask,
                born_digital_text=born_dig,
                mean_gray=img_m["mean_gray"],
                std_gray=img_m["std_gray"],
                mean_sat=img_m["mean_sat"],
                midtone_ratio=img_m["midtone_ratio"],
                photo_score=img_m["photo_score"],
                blur_laplacian=img_m["blur_laplacian"],
                cols_est=cols_est,
                gutter_x_frac=gutter,
                text_sample=re.sub(r"\s+", " ", txt.strip())[:180],
                layer_mode=p_layer_mode,
            )
            pp.role = _classify_page_role(pp, idx, n_pages, txt, no_covers=no_covers)
            if pp.role == "photo_plate":
                photo_heavy_count += 1
            elif pp.role == "mixed_spread":
                mixed_count += 1
            pages.append(pp)

        median_w = float(np.median(widths)) if widths else 0.0
        median_h = float(np.median(heights)) if heights else 0.0
        is_mrc = pages_with_smask >= max(3, int(0.5 * n_pages))

        photo_frac = (photo_heavy_count + mixed_count) / max(1, n_pages)
        avg_chars = float(np.mean([p.chars for p in pages])) if pages else 0.0
        empty_frac = sum(1 for p in pages if p.chars < 100) / max(1, n_pages)
        born_digital_frac = sum(1 for p in pages if p.born_digital_text) / max(1, n_pages)

        is_unocred_text_scan = (
            total_words == 0
            and photo_frac < 0.15
            and sum(1 for p in pages if p.role == "body_1col") >= max(1, int(0.40 * n_pages))
        )
        if (
            (photo_frac >= 0.25 and avg_chars < 2600)
            or (
                empty_frac >= 0.12
                and avg_chars < 2100
                and not (born_digital_frac >= 0.80 and photo_frac < 0.10)
                and not is_unocred_text_scan
            )
            or (median_w / max(1.0, median_h) >= 0.78 and photo_frac >= 0.15)
        ):
            archetype = "visual_photo_book"
        elif two_col_count >= max(10, int(0.35 * n_pages)):
            archetype = "text_reflowable_2col"
        else:
            archetype = "text_reflowable_1col"

        role_counts = dict(Counter(p.role for p in pages))
        layer_counts = dict(Counter(p.layer_mode for p in pages))
        layer_summary: dict[str, Any] = {
            "page_layer_counts": layer_counts,
            "all_pages_flattened": layer_counts.get("flattened_raster", 0) >= max(1, int(0.9 * n_pages)),
            "has_native_separated_pages": layer_counts.get("native_separated", 0) > 0,
            "needs_figure_segmentation": (
                layer_counts.get("flattened_raster", 0) > 0
                and (photo_heavy_count + mixed_count) > 0
            ),
        }
        if layer_report is not None:
            layer_summary["pdf_inspector"] = asdict(layer_report)
        stats = {
            "total_words": total_words,
            "avg_chars_per_page": round(avg_chars, 1),
            "empty_or_sparse_pages": sum(1 for p in pages if p.chars < 100),
            "two_col_pages": two_col_count,
            "photo_plate_pages": photo_heavy_count,
            "mixed_spread_pages": mixed_count,
            "photo_fraction": round(photo_frac, 3),
            "digit_in_word_hits": digit_in_word,
            "digit_in_word_rate": round(digit_in_word / max(1, total_words), 5),
            "pages_with_smask": pages_with_smask,
            "born_digital_pages": sum(1 for p in pages if p.born_digital_text),
            "blurry_pages_count": sum(1 for p in pages if p.role.startswith("body") and p.blur_laplacian < 40.0),
            "role_counts": role_counts,
        }

        return BookForensics(
            path=str(pdf_path),
            filename=pdf_path.name,
            size_mb=round(pdf_path.stat().st_size / (1024 * 1024), 2),
            n_pages=n_pages,
            is_mrc_pdf=is_mrc,
            source_creator=creator,
            source_archive_url=archive_url,
            metadata_raw=raw_meta,
            metadata_clean=clean_meta,
            metadata_issues=issues,
            embedded_toc=probe.outline_titles,
            median_width=round(median_w, 1),
            median_height=round(median_h, 1),
            archetype=archetype,
            pages=pages,
            stats=stats,
            source_fingerprint=fingerprint,
            layer_summary=layer_summary,
        )
    finally:
        doc.close()


def save_forensics_cache(forensics: BookForensics, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(asdict(forensics), ensure_ascii=False, indent=2), encoding="utf-8")


def load_forensics_cache(pdf_path: Path, cache_path: Path) -> BookForensics | None:
    """Return cached `BookForensics` when source fingerprint matches."""
    if not cache_path.exists():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        expected_fp = compute_pdf_fingerprint(pdf_path)
        if data.get("source_fingerprint") != expected_fp:
            return None
        pages = [PageProfile(**p) for p in data.pop("pages", [])]
        bf = BookForensics(**data, pages=pages)
        return bf
    except Exception:
        return None
