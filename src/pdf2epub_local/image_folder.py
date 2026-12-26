"""Image-folder-to-EPUB3 preprocessing and PDF assembly (zero-LLM, zero-AGPL).

Converts a directory of photographed or scanned book pages (.jpg, .png, .webp,
.tif, .bmp) into a clean, deskewed, bleed-suppressed, blank-filtered PDF via
OpenCV + Pillow and hands it directly into ``pdf2epub_local.pipeline.run_pipeline``.
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .diagnostics import record_pipeline_error, reset_active_error_log_dir, set_active_error_log_dir
from .pipeline import run_pipeline

SUPPORTED_IMAGE_EXTS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
)

_NUM_SPLIT_RE = re.compile(r"(\d+)")


@dataclass
class PagePreprocessResult:
    index: int
    source_name: str
    output_path: str
    width: int
    height: int
    skew_deg: float
    ink_ratio: float
    is_blank: bool
    rotated_portrait: bool


def natural_sort_key(path: Path) -> list[int | str]:
    """Sort filenames naturally so ``page_2.jpg`` precedes ``page_10.jpg``."""
    parts = _NUM_SPLIT_RE.split(path.stem.lower())
    out: list[int | str] = []
    for part in parts:
        if part.isdigit():
            out.append(int(part))
        else:
            out.append(part)
    out.append(path.suffix.lower())
    return out


def discover_images(folder: Path, *, recursive: bool = False) -> list[Path]:
    """Return naturally sorted image files in ``folder``."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"Expected an existing directory of images: {folder.name}")

    skip_dirs = {"_work", "__pycache__", ".git", "preprocessed"}
    found: list[Path] = []
    if recursive:
        for root, dirs, files in os.walk(folder):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in skip_dirs]
            for fn in files:
                if fn.startswith("."):
                    continue
                p = Path(root) / fn
                if p.suffix.lower() in SUPPORTED_IMAGE_EXTS:
                    found.append(p)
    else:
        for p in folder.iterdir():
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_IMAGE_EXTS:
                found.append(p)

    found.sort(key=natural_sort_key)
    return found


def _remove_border_artifacts(gray: np.ndarray, bgr: np.ndarray) -> np.ndarray:
    """Suppress border-touching fingers, table edges, and dark spine shadows."""
    h, w = gray.shape
    cleaned = gray.copy()

    dark_mask = (cleaned < 130).astype(np.uint8)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    skin_mask = (
        (hsv[:, :, 0] <= 25)
        & (hsv[:, :, 1] >= 35)
        & (hsv[:, :, 1] <= 185)
        & (hsv[:, :, 2] >= 60)
    ).astype(np.uint8)

    border_zone = np.zeros((h, w), dtype=np.uint8)
    bw = max(8, int(w * 0.10))
    bh = max(8, int(h * 0.08))
    border_zone[:bh, :] = 1
    border_zone[-bh:, :] = 1
    border_zone[:, :bw] = 1
    border_zone[:, -bw:] = 1

    candidate = cv2.bitwise_or(dark_mask, cv2.bitwise_and(skin_mask, border_zone))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)

    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        touches_border = (x <= 2) or (y <= 2) or (x + cw >= w - 2) or (y + ch >= h - 2)
        if not touches_border:
            continue
        if area < (h * w * 0.35):
            cleaned[labels == lbl] = 255

    return cleaned


def _suppress_bleed_through_sauvola(flat: np.ndarray, *, window: int = 31, k: float = 0.30) -> np.ndarray:
    """Gentle Sauvola-guided bleed-through suppression.

    Pushes only clear reverse-side show-through well above the local Sauvola
    threshold to pure white (255) without eroding curved or light serif stems.
    """
    f32 = flat.astype(np.float32)
    mean = cv2.boxFilter(f32, ddepth=cv2.CV_32F, ksize=(window, window), borderType=cv2.BORDER_REPLICATE)
    sq_mean = cv2.boxFilter(f32 * f32, ddepth=cv2.CV_32F, ksize=(window, window), borderType=cv2.BORDER_REPLICATE)
    var = np.maximum(sq_mean - mean * mean, 0.0)
    std = np.sqrt(var)
    thresh = mean * (1.0 + k * ((std / 128.0) - 1.0))

    is_bg_or_bleed = (f32 > (thresh + 18.0)) & (f32 > 198.0)
    cleaned = np.where(is_bg_or_bleed, 255.0, f32)
    return np.clip(cleaned, 0, 255).astype(np.uint8)


def _estimate_skew_angle(gray: np.ndarray, max_abs_angle: float = 4.5) -> float:
    """Estimate small page skew in degrees using horizontal text-line blobs."""
    h, w = gray.shape
    y0, y1 = int(h * 0.08), int(h * 0.92)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0

    scale = min(1.0, 1000.0 / max(1, roi.shape[1]))
    if scale < 1.0:
        roi = cv2.resize(roi, (int(roi.shape[1] * scale), int(roi.shape[0] * scale)), interpolation=cv2.INTER_AREA)

    ink = (roi < 185).astype(np.uint8) * 255
    if int(np.count_nonzero(ink)) < 200:
        return 0.0

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    dilated = cv2.dilate(ink, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    angles: list[float] = []
    weights: list[float] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if cw < 60 or ch < 4 or cw < ch * 2.5:
            continue
        [vx, vy, _, _] = cv2.fitLine(cnt, cv2.DIST_L2, 0, 0.01, 0.01)
        vx_f, vy_f = float(vx[0]), float(vy[0])
        if abs(vx_f) < 1e-6:
            continue
        ang = float(np.degrees(np.arctan2(vy_f, vx_f)))
        if abs(ang) <= max_abs_angle:
            angles.append(ang)
            weights.append(float(cw))

    if len(angles) < 3:
        return 0.0

    order = np.argsort(angles)
    s_angles = np.array(angles)[order]
    s_weights = np.array(weights)[order]
    cum = np.cumsum(s_weights)
    mid_idx = int(np.searchsorted(cum, cum[-1] * 0.5))
    return float(s_angles[min(mid_idx, len(s_angles) - 1)])


def _rotate_white(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = gray.shape
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(
        gray,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def preprocess_photo_page(
    src_path: Path,
    out_path: Path,
    index: int,
    *,
    force_portrait: bool = True,
    max_long_edge: int = 2400,
    blank_ink_threshold: float = 0.0025,
    gamma: float = 1.0,
    photo_bleed_clip: bool = False,
) -> PagePreprocessResult:
    """Clean a single photographed/scanned book page for high-accuracy OCR."""
    with Image.open(src_path) as pil_im:
        pil_im = ImageOps.exif_transpose(pil_im).convert("RGB")
        w0, h0 = pil_im.size
        rotated_portrait = False
        if force_portrait and w0 > h0:
            pil_im = pil_im.rotate(-90, expand=True)
            rotated_portrait = True
        w, h = pil_im.size
        long_edge = max(w, h)
        if max_long_edge > 0 and long_edge > max_long_edge:
            scale = max_long_edge / float(long_edge)
            pil_im = pil_im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
        rgb = np.array(pil_im)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # 1. Suppress blue-pen doodles/marks before illumination normalization
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    blue_mask = (
        (hsv[:, :, 0] >= 95)
        & (hsv[:, :, 0] <= 145)
        & (hsv[:, :, 1] > 65)
        & (hsv[:, :, 2] < 235)
    ).astype(np.uint8) * 255
    if int(np.count_nonzero(blue_mask)) > 0:
        dil_blue = cv2.dilate(blue_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
        paper_bg = cv2.medianBlur(gray, 21)
        gray = np.where(dil_blue > 0, paper_bg, gray).astype(np.uint8)

    # 2. Gentle morphological illumination flattening (51x51 avoids ink halos & serif erosion)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (31, 31), 0)
    flat = cv2.divide(gray, np.maximum(bg, 1), scale=255)

    # 3. Remove border-touching dark table edges / fingers
    flat = _remove_border_artifacts(flat, bgr)

    # 4. Pre-stretch blank-page check inside central 84% content frame
    sh, sw = flat.shape
    cy0, cy1 = int(sh * 0.08), int(sh * 0.92)
    cx0, cx1 = int(sw * 0.08), int(sw * 0.92)
    center_flat = flat[cy0:cy1, cx0:cx1]
    ink_pixels = int(np.count_nonzero(center_flat < 165))
    ink_ratio = ink_pixels / float(max(1, center_flat.size))
    is_blank = ink_ratio < blank_ink_threshold

    if is_blank:
        sharp = np.full_like(flat, 255)
        skew_deg = 0.0
    else:
        # 5. Optional gentle Sauvola bleed-through lift (disabled by default to preserve thin serifs)
        work = _suppress_bleed_through_sauvola(flat) if photo_bleed_clip else flat

        # 6. Mild percentile stretch ONLY (no destructive gamma darkening or 215 hard white floor)
        lo = float(np.percentile(work, 0.3))
        hi = float(np.percentile(work, 96.0))
        if hi - lo >= 40.0:
            stretched = np.clip((work.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        else:
            stretched = work

        if photo_bleed_clip:
            blurred = cv2.GaussianBlur(stretched, (0, 0), sigmaX=1.0)
            sharp = cv2.addWeighted(stretched, 1.18, blurred, -0.18, 0)
        else:
            sharp = stretched

        if gamma != 1.0:
            lut = np.array([min(255, max(0, int(round(((i / 255.0) ** gamma) * 255.0)))) for i in range(256)], dtype=np.uint8)
            sharp = cv2.LUT(sharp, lut)

        if photo_bleed_clip:
            sharp = np.where(sharp >= 238, 255, sharp).astype(np.uint8)

        # 7. Deskew via text-line fitLine
        skew_deg = _estimate_skew_angle(sharp)
        if abs(skew_deg) >= 0.25:
            sharp = _rotate_white(sharp, skew_deg)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sharp, mode="L").save(out_path, format="JPEG", quality=92, optimize=True)

    return PagePreprocessResult(
        index=index,
        source_name=src_path.name,
        output_path=str(out_path),
        width=sw,
        height=sh,
        skew_deg=round(skew_deg, 3),
        ink_ratio=round(ink_ratio, 6),
        is_blank=is_blank,
        rotated_portrait=rotated_portrait,
    )


def _worker_preprocess(args: tuple[str, str, int, bool, int, float, float, bool]) -> dict[str, Any]:
    src, dst, idx, force_portrait, max_long_edge, blank_thresh, gamma, photo_bleed_clip = args
    res = preprocess_photo_page(
        Path(src),
        Path(dst),
        idx,
        force_portrait=force_portrait,
        max_long_edge=max_long_edge,
        blank_ink_threshold=blank_thresh,
        gamma=gamma,
        photo_bleed_clip=photo_bleed_clip,
    )
    return asdict(res)


def assemble_images_to_pdf(image_paths: list[Path], out_pdf: Path, *, dpi: int = 240) -> Path:
    """Assemble ordered image files into a multi-page PDF using Pillow (zero-AGPL)."""
    if not image_paths:
        raise ValueError("Cannot assemble PDF from an empty list of images.")

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    opened: list[Image.Image] = []
    try:
        for p in image_paths:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im)
                if im.mode not in ("RGB", "L"):
                    im = im.convert("RGB")
                else:
                    im = im.copy()
                opened.append(im)
        first, rest = opened[0], opened[1:]
        first.save(
            out_pdf,
            format="PDF",
            resolution=float(dpi),
            save_all=True,
            append_images=rest,
        )
    finally:
        for im in opened:
            try:
                im.close()
            except OSError as exc:
                record_pipeline_error("image_folder", "image_close_failed", exc, level="warn")

    return out_pdf


def convert_image_folder_to_epub(
    folder_path: Path,
    out_epub: Path,
    work_dir: Path,
    *,
    mode: str = "auto",
    ocr_mode: str = "always",
    dpi: int = 240,
    workers: int | None = None,
    use_cache: bool = True,
    preprocess_photos: bool = True,
    skip_blank_pages: bool = True,
    force_portrait: bool = True,
    photo_bleed_clip: bool = False,
    no_covers: bool = False,
    do_dewarp: bool = False,
    bleed_strength: str = "soft",
    epubcheck_jar: Path | None = None,
    tessdata_dir: Path | None = None,
    redact_paths: bool = True,
    recursive: bool = False,
    ocr_engine: str = "auto",
    toolset_dir: Path | None = None,
) -> dict[str, Any]:
    """Convert a folder of scanned/photographed book pages into a validated EPUB3.

    When `ocr_engine` is `"auto"`, `"vlm"`, `"glm-ocr"`, or `"paddle-vl"` and matching local
    GGUF assets are installed in the managed toolset, uses loopback `llama-server` with
    **GLM-OCR Q8_0 (MIT)** as the default engine (and `PaddleOCR-VL-1.6` as an optional alternative)
    plus automatic 3-tier anti-loop fallback.
    """
    folder_path = Path(folder_path)
    out_epub = Path(out_epub)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_tok = set_active_error_log_dir(work_dir / "logs")
    try:
        return _convert_image_folder_impl(
            folder_path,
            out_epub,
            work_dir,
            mode=mode,
            ocr_mode=ocr_mode,
            dpi=dpi,
            workers=workers,
            use_cache=use_cache,
            preprocess_photos=preprocess_photos,
            skip_blank_pages=skip_blank_pages,
            force_portrait=force_portrait,
            photo_bleed_clip=photo_bleed_clip,
            no_covers=no_covers,
            do_dewarp=do_dewarp,
            bleed_strength=bleed_strength,
            epubcheck_jar=epubcheck_jar,
            tessdata_dir=tessdata_dir,
            redact_paths=redact_paths,
            recursive=recursive,
            ocr_engine=ocr_engine,
            toolset_dir=toolset_dir,
        )
    finally:
        reset_active_error_log_dir(log_tok)


def _convert_image_folder_impl(
    folder_path: Path,
    out_epub: Path,
    work_dir: Path,
    *,
    mode: str = "auto",
    ocr_mode: str = "always",
    dpi: int = 240,
    workers: int | None = None,
    use_cache: bool = True,
    preprocess_photos: bool = True,
    skip_blank_pages: bool = True,
    force_portrait: bool = True,
    photo_bleed_clip: bool = False,
    no_covers: bool = False,
    do_dewarp: bool = False,
    bleed_strength: str = "soft",
    epubcheck_jar: Path | None = None,
    tessdata_dir: Path | None = None,
    redact_paths: bool = True,
    recursive: bool = False,
    ocr_engine: str = "auto",
    toolset_dir: Path | None = None,
) -> dict[str, Any]:

    images = discover_images(folder_path, recursive=recursive)
    if not images:
        raise ValueError(
            f"No supported images ({', '.join(sorted(SUPPORTED_IMAGE_EXTS))}) found in {folder_path.name}"
        )

    engine_choice = (ocr_engine or "auto").strip().lower()
    if engine_choice in ("auto", "vlm", "glm-ocr", "paddle-vl"):
        from .vlm_ocr import (
            convert_images_with_vlm_to_epub,
            is_vlm_available,
            resolve_default_vlm_engine,
        )

        target_eng: str | None
        if engine_choice in ("glm-ocr", "paddle-vl"):
            target_eng = engine_choice if is_vlm_available(engine_choice, toolset_dir) else None
        else:
            target_eng = resolve_default_vlm_engine(toolset_dir)

        if target_eng is not None:
            return convert_images_with_vlm_to_epub(
                folder_path,
                out_epub,
                work_dir,
                images=images,
                use_cache=use_cache,
                force_portrait=force_portrait,
                skip_blank_pages=skip_blank_pages,
                no_covers=no_covers,
                dpi=dpi,
                epubcheck_jar=epubcheck_jar,
                toolset_dir=toolset_dir,
                redact_paths=redact_paths,
                recursive=recursive,
                vlm_engine=target_eng,
            )
        if engine_choice in ("vlm", "glm-ocr", "paddle-vl"):
            req_name = "GLM-OCR Q8_0" if engine_choice in ("vlm", "glm-ocr") else "PaddleOCR-VL-1.6"
            vlm_flag = "paddle-vl" if engine_choice == "paddle-vl" else "glm-ocr"
            raise FileNotFoundError(
                f"{req_name} assets not found in toolset. "
                f"Download them in Tab 3 (Toolset & Models) or run `pdf2epub-local setup --include-vlm --vlm-model {vlm_flag}`, "
                "or pass --ocr-engine classic."
            )
        print(
            "  [Recommendation] Image folder detected — local GLM-OCR Q8_0 (1.37 GB, MIT) is strongly recommended "
            "for photographed pages (run `pdf2epub-local setup --include-vlm` or fetch in GUI Tab 3). "
            "Falling back to classic Tesseract + RapidOCR consensus.",
            flush=True,
        )

    n_workers = workers if workers is not None else max(1, min(8, (os.cpu_count() or 4) - 2))
    prep_dir = work_dir / "image_folder_pages"
    prep_manifest_path = work_dir / "image_folder_manifest.json"
    assembled_pdf = work_dir / f"{folder_path.name}_scans.pdf"

    page_records: list[dict[str, Any]] = []
    blank_filenames: list[str] = []

    if preprocess_photos:
        prep_dir.mkdir(parents=True, exist_ok=True)
        tasks = [
            (
                str(img_p),
                str(prep_dir / f"page_{idx:04d}.jpg"),
                idx,
                force_portrait,
                2400,
                0.0025,
                1.0,
                photo_bleed_clip,
            )
            for idx, img_p in enumerate(images, start=1)
        ]
        if n_workers > 1 and len(tasks) > 1:
            results_map: dict[int, dict[str, Any]] = {}
            with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks))) as ex:
                futs = {ex.submit(_worker_preprocess, t): t[2] for t in tasks}
                for fut in as_completed(futs):
                    rec = fut.result()
                    results_map[rec["index"]] = rec
            page_records = [results_map[i] for i in sorted(results_map)]
        else:
            page_records = [_worker_preprocess(t) for t in tasks]

        kept_paths: list[Path] = []
        for rec in page_records:
            if rec["is_blank"]:
                blank_filenames.append(rec["source_name"])
                if skip_blank_pages:
                    continue
            kept_paths.append(Path(rec["output_path"]))

        if not kept_paths:
            kept_paths = [Path(rec["output_path"]) for rec in page_records]
            blank_filenames = []
    else:
        kept_paths = list(images)
        for idx, img_p in enumerate(images, start=1):
            page_records.append(
                {
                    "index": idx,
                    "source_name": img_p.name,
                    "output_path": str(img_p),
                    "width": 0,
                    "height": 0,
                    "skew_deg": 0.0,
                    "ink_ratio": 1.0,
                    "is_blank": False,
                    "rotated_portrait": False,
                }
            )

    assemble_images_to_pdf(kept_paths, assembled_pdf, dpi=dpi)

    mean_abs_skew = (
        round(
            sum(abs(float(r.get("skew_deg", 0.0))) for r in page_records if not r.get("is_blank"))
            / max(1, sum(1 for r in page_records if not r.get("is_blank"))),
            3,
        )
        if preprocess_photos
        else 0.0
    )

    effective_mode = "reflow" if mode == "auto" else mode

    folder_summary: dict[str, Any] = {
        "source_type": "image_folder",
        "folder_name": folder_path.name,
        "total_images": len(images),
        "kept_pages": len(kept_paths),
        "blank_pages_skipped": len(blank_filenames) if skip_blank_pages else 0,
        "blank_filenames": blank_filenames,
        "preprocess_photos": preprocess_photos,
        "photo_bleed_clip": photo_bleed_clip,
        "skip_bg_norm": preprocess_photos,
        "no_covers": no_covers,
        "mean_abs_skew_deg": mean_abs_skew,
        "assembled_dpi": dpi,
        "effective_mode": effective_mode,
    }

    manifest_out = {
        "summary": folder_summary,
        "pages": [
            {k: (Path(v).name if redact_paths and k == "output_path" else v) for k, v in rec.items()}
            for rec in page_records
        ],
    }
    prep_manifest_path.write_text(json.dumps(manifest_out, ensure_ascii=False, indent=2), encoding="utf-8")

    res = run_pipeline(
        assembled_pdf,
        out_epub,
        work_dir,
        mode=effective_mode,
        ocr_mode=ocr_mode,
        dpi=dpi,
        workers=n_workers,
        use_cache=use_cache,
        do_dewarp=do_dewarp,
        bleed_strength=bleed_strength,
        epubcheck_jar=epubcheck_jar,
        tessdata_dir=tessdata_dir,
        redact_paths=redact_paths,
        no_covers=no_covers,
        skip_bg_norm=preprocess_photos,
        skip_photo_plates=(effective_mode == "reflow"),
    )
    res["image_folder_summary"] = folder_summary

    report_path = work_dir / "report.json"
    if report_path.exists():
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            rep["image_folder_summary"] = folder_summary
            report_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        except (OSError, ValueError) as exc:
            record_pipeline_error("image_folder", "report_update_failed", exc, work_dir=work_dir, level="warn")

    return res
