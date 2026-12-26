"""Non-LLM classical computer-vision preprocessing, bleed-through suppression,
optional polynomial curve dewarping, cover cleanup, orientation detection,
and barcode decoding (OpenCV + scikit-image + zxing-cpp).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import zxingcpp
from PIL import Image

from .diagnostics import hidden_subprocess_kwargs, record_pipeline_error
from .pdf_backend import render_page_rgb_from_doc


def render_page_rgb(doc: Any, page_index: int, dpi: int = 300) -> np.ndarray:
    """Render page to RGB uint8 ndarray via the permissive PDFium backend."""
    return render_page_rgb_from_doc(doc, page_index, dpi=dpi)


def find_osd_tessdata_dir(explicit_dir: Path | None = None) -> Path | None:
    """Locate a tessdata directory containing `osd.traineddata` without hardcoded user paths."""
    candidates: list[Path] = []
    if explicit_dir:
        candidates.append(Path(explicit_dir))
    env_prefix = os.environ.get("TESSDATA_PREFIX")
    if env_prefix:
        candidates.append(Path(env_prefix))
    tess_bin = shutil.which("tesseract")
    if tess_bin:
        candidates.append(Path(tess_bin).resolve().parent / "tessdata")
    # Standard OS install roots resolved dynamically via environment variables
    prog_files = os.environ.get("ProgramFiles")
    if prog_files:
        candidates.append(Path(prog_files) / "Tesseract-OCR" / "tessdata")
    candidates.extend([
        Path("/usr/share/tesseract-ocr/5/tessdata"),
        Path("/usr/share/tesseract-ocr/4.00/tessdata"),
        Path("/usr/share/tessdata"),
        Path("/opt/homebrew/share/tessdata"),
        Path("/usr/local/share/tessdata"),
    ])
    for cand in candidates:
        if cand and (cand / "osd.traineddata").is_file():
            return cand
    return None


def normalize_background_gray(
    rgb_or_gray: np.ndarray,
    sigma: float = 31.0,
    target_white: float = 245.0,
    suppress_bleed: bool = True,
    bleed_strength: str = "soft",  # "soft" | "strong"
) -> np.ndarray:
    """Divide out uneven illumination/yellowed paper while preserving glyph edges.

    - `soft` mode preserves delicate anti-aliased strokes for Tesseract 5 LSTM.
    - `strong` mode applies tighter highlight clipping to suppress verso bleed-through
      on faint TOC/index pages (e.g., recovering faint Roman-numeral prefixes).
    """
    if rgb_or_gray.ndim == 3:
        gray = cv2.cvtColor(rgb_or_gray, cv2.COLOR_RGB2GRAY)
    else:
        gray = rgb_or_gray
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    norm = np.clip((gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * target_white, 0, 255)
    if suppress_bleed:
        if bleed_strength == "strong":
            # Adaptive verso suppression: push pixels close to local paper white strictly to 255
            # while maintaining smooth stroke interiors for faint serif glyphs.
            hi = 210.0
            lo = 95.0
            stretched = np.clip((norm - lo) / (hi - lo) * 255.0, 0.0, 255.0)
            norm = 0.25 * norm + 0.75 * stretched
        else:
            hi = 220.0
            lo = 70.0
            out = np.where(norm >= hi, 255.0, np.where(norm <= lo, norm * 0.85, (norm - lo) / (hi - lo) * 255.0))
            norm = 0.60 * norm + 0.40 * out
    return np.clip(norm, 0, 255).astype(np.uint8)


def estimate_and_deskew(gray: np.ndarray, max_angle: float = 3.5, step: float = 0.25) -> tuple[np.ndarray, float]:
    """Projection-profile variance maximization deskew (downsampled for speed)."""
    h, w = gray.shape[:2]
    scale = min(1.0, 900.0 / max(h, w))
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    _, inv = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    best_angle = 0.0
    best_score = -1.0
    sh, sw = inv.shape
    center = (sw / 2.0, sh / 2.0)
    angles = np.arange(-max_angle, max_angle + 1e-6, step)
    for ang in angles:
        mat = cv2.getRotationMatrix2D(center, float(ang), 1.0)
        rot = cv2.warpAffine(inv, mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = rot.sum(axis=1).astype(np.float64)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(ang)
    if abs(best_angle) < 0.3:
        return gray, 0.0
    full_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), best_angle, 1.0)
    deskewed = cv2.warpAffine(gray, full_mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)
    return deskewed, round(best_angle, 2)


def dewarp_polynomial_baselines(gray: np.ndarray, max_shift_px: float = 28.0) -> tuple[np.ndarray, float]:
    """Clean-room vertical baseline straightening for gently curved book-spine scans.

    Estimates vertical curvature across horizontal strips using connected-component
    text-line centroids and remaps columns smoothly when curvature exceeds 2 px.
    """
    h, w = gray.shape[:2]
    if h < 200 or w < 200:
        return gray, 0.0
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Dilate horizontally to form text-line bands
    kx = max(15, int(w * 0.03))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1))
    bands = cv2.dilate(bw, kernel, iterations=1)
    n_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(bands, connectivity=8)

    # Collect quadratic drift samples across wide text lines (x normalized to [0, 1])
    x_samples: list[float] = []
    dy_samples: list[float] = []
    n_cols = 12
    for lbl in range(1, n_labels):
        lx, ly, lw, lh, area = stats[lbl]
        if lw < w * 0.55 or lh < 6 or lh > max(40, h * 0.06) or area < lw * 2:
            continue
        strip_w = lw / n_cols
        ys: list[tuple[float, float]] = []
        for c in range(n_cols):
            sx0 = int(lx + c * strip_w)
            sx1 = int(min(lx + lw, lx + (c + 1) * strip_w))
            if sx1 <= sx0:
                continue
            sub = bw[ly : ly + lh, sx0:sx1]
            row_mass = sub.sum(axis=1)
            if row_mass.sum() <= 0:
                continue
            cy = float(np.dot(np.arange(lh), row_mass) / row_mass.sum())
            ys.append(((sx0 + sx1) * 0.5 / w, cy))
        if len(ys) < 6:
            continue
        ref_y = float(np.median([p[1] for p in ys]))
        for xn, cy in ys:
            dy = cy - ref_y
            if abs(dy) <= max_shift_px:
                x_samples.append(xn)
                dy_samples.append(dy)

    if len(x_samples) < 30:
        return gray, 0.0
    xs = np.array(x_samples, dtype=np.float64)
    dys = np.array(dy_samples, dtype=np.float64)
    coeffs = np.polyfit(xs, dys, deg=2)
    x_grid = np.linspace(0.0, 1.0, w, dtype=np.float64)
    curve = np.polyval(coeffs, x_grid)
    curve -= np.median(curve)
    amp = float(np.max(np.abs(curve)))
    if amp < 2.0 or amp > max_shift_px:
        return gray, 0.0

    map_x = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    map_y = np.arange(h, dtype=np.float32)[:, None] + curve.astype(np.float32)[None, :]
    rectified = cv2.remap(gray, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return rectified, round(amp, 2)


def detect_orientation_osd(gray: np.ndarray, tessdata_dir: Path | None = None) -> int:
    """Detect 0/90/180/270 degree CW rotation needed to make text upright via Tesseract OSD."""
    env = os.environ.copy()
    osd_dir = find_osd_tessdata_dir(tessdata_dir)
    if osd_dir:
        env["TESSDATA_PREFIX"] = str(osd_dir)
    try:
        with tempfile.TemporaryDirectory(prefix="pdf2epub_osd_") as td:
            tmp_path = Path(td) / "page.png"
            cv2.imwrite(str(tmp_path), gray)
            proc = subprocess.run(
                ["tesseract", str(tmp_path), "stdout", "--psm", "0"],
                capture_output=True,
                text=True,
                env=env,
                timeout=15,
                **hidden_subprocess_kwargs(),
            )
            m = re.search(r"Rotate:\s*(\d+)", (proc.stdout or "") + "\n" + (proc.stderr or ""))
            if m:
                return int(m.group(1)) % 360
    except Exception as exc:
        record_pipeline_error("vision", "osd_orientation_failed", exc, level="warn")
    return 0


def rotate_image(arr: np.ndarray, angle_cw: int) -> np.ndarray:
    a = angle_cw % 360
    if a == 90:
        return cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE)
    if a == 180:
        return cv2.rotate(arr, cv2.ROTATE_180)
    if a == 270:
        return cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return arr


def auto_trim_scanner_borders(rgb: np.ndarray, max_trim_frac: float = 0.04) -> tuple[np.ndarray, dict[str, int]]:
    """Trim dark/black/solid scanner edge strips without clipping cover art or typography."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    max_y = int(h * max_trim_frac)
    max_x = int(w * max_trim_frac)

    def _is_scanner_strip(line: np.ndarray) -> bool:
        return float(line.mean()) < 48.0 or (float(line.std()) < 4.5 and float(line.mean()) < 100.0)

    top = 0
    while top < max_y and _is_scanner_strip(gray[top, :]):
        top += 1
    bot = 0
    while bot < max_y and _is_scanner_strip(gray[h - 1 - bot, :]):
        bot += 1
    left = 0
    while left < max_x and _is_scanner_strip(gray[:, left]):
        left += 1
    right = 0
    while right < max_x and _is_scanner_strip(gray[:, w - 1 - right]):
        right += 1

    cropped = rgb[top : h - bot if bot else h, left : w - right if right else w]
    return cropped, {"top": top, "bottom": bot, "left": left, "right": right}


def extract_barcodes(rgb: np.ndarray) -> list[dict[str, Any]]:
    """Decode EAN-13 / UPC / Code-39 barcodes (any orientation) via zxing-cpp."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    out = []
    try:
        for res in zxingcpp.read_barcodes(bgr):
            pos = res.position
            xs = [pos.top_left.x, pos.top_right.x, pos.bottom_left.x, pos.bottom_right.x]
            ys = [pos.top_left.y, pos.top_right.y, pos.bottom_left.y, pos.bottom_right.y]
            out.append({
                "format": res.format.name,
                "text": res.text,
                "bbox": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
            })
    except Exception as exc:
        record_pipeline_error("vision", "barcode_decode_failed", exc, level="warn")
    return out


def save_cover_image(
    doc: Any,
    out_path: Path,
    page_index: int = 0,
    max_width: int = 1200,
    jpeg_quality: int = 88,
) -> dict[str, Any]:
    """Extract clean, high-resolution front cover preserving natural print colors."""
    rgb = render_page_rgb(doc, page_index, dpi=220)
    barcodes = extract_barcodes(rgb)
    trimmed, trim_px = auto_trim_scanner_borders(rgb, max_trim_frac=0.04)

    h, w = trimmed.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        trimmed = cv2.resize(trimmed, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(trimmed).save(str(out_path), format="JPEG", quality=jpeg_quality, optimize=True, progressive=True)
    return {
        "path": str(out_path),
        "width": int(trimmed.shape[1]),
        "height": int(trimmed.shape[0]),
        "trimmed_px": trim_px,
        "barcodes_on_cover": barcodes,
        "size_kb": round(out_path.stat().st_size / 1024.0, 1),
    }


def save_plate_image(
    doc: Any,
    page_index: int,
    out_path: Path,
    max_width: int = 1400,
    dpi: int = 180,
    jpeg_quality: int = 84,
    rotate_cw: int = 0,
    trim_borders: bool = True,
) -> dict[str, Any]:
    """Render an archival plate or fixed-layout page preserving tonal richness."""
    rgb = render_page_rgb(doc, page_index, dpi=dpi)
    if trim_borders:
        rgb, _ = auto_trim_scanner_borders(rgb, max_trim_frac=0.03)
    if rotate_cw:
        rgb = rotate_image(rgb, rotate_cw)
    h, w = rgb.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        rgb = cv2.resize(rgb, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(str(out_path), format="JPEG", quality=jpeg_quality, optimize=True, progressive=True)
    return {
        "path": str(out_path),
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "rotated_cw": rotate_cw,
        "size_kb": round(out_path.stat().st_size / 1024.0, 1),
    }
