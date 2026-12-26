"""Multi-method text extraction & OCR quality router (beyond naive OCR).

Routing priority per page:
1. Born-digital visible vector text (PDFium word/line bounding boxes)
2. Background-normalized grayscale Tesseract 5 (`spa`, TSV bbox output)
   — parallelized via ProcessPoolExecutor with OMP_THREAD_LIMIT=1
3. Optional local ONNX neural OCR hook (`RapidOCR` when installed in the environment)
4. Embedded OCR quality auditor selecting the higher-scoring Spanish dictionary result
5. Specialized margin-crop OCR helpers for TOC pages (right-margin digits, left-margin Roman)
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pytesseract

from .diagnostics import (
    build_cache_fingerprint,
    install_silent_pytesseract,
    load_jsonl_cache_records,
    record_pipeline_error,
    validate_or_reset_cache,
)

install_silent_pytesseract()
from .normalize import SpanishNormalizer
from .pdf_backend import extract_page_lines_from_doc, open_pdf
from .vision import (
    detect_orientation_osd,
    dewarp_polynomial_baselines,
    estimate_and_deskew,
    normalize_background_gray,
    render_page_rgb,
    rotate_image,
)

# Optional zero-LLM local ONNX fallback (RapidOCR) — loaded lazily if installed.
_RAPIDOCR_ENGINE: Any = None
_RAPIDOCR_CHECKED = False


def detect_onnx_execution_providers() -> list[str]:
    """Detect available ONNX Runtime execution providers in priority order (CUDA > DirectML > CoreML > CPU).

    Respects `PDF2EPUB_ONNX_DEVICE` env var (`cpu`, `cuda`, `dml`, `auto`).
    """
    pref = os.environ.get("PDF2EPUB_ONNX_DEVICE", "auto").strip().lower()
    if pref == "cpu":
        return ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort  # type: ignore

        avail = list(ort.get_available_providers() or [])
    except Exception as exc:
        record_pipeline_error("onnx", "provider_probe_failed", exc, level="warn")
        return ["CPUExecutionProvider"]

    if pref == "cuda" and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if pref in ("dml", "directml") and "DmlExecutionProvider" in avail:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]

    ordered: list[str] = []
    for prov in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"):
        if prov in avail:
            ordered.append(prov)
    return ordered or ["CPUExecutionProvider"]


def get_optional_rapidocr(intra_op_num_threads: int | None = None) -> Any | None:
    """Lazily initialize RapidOCR with Apache-2.0 Latin `PP-OCRv5` mobile model (preserves Spanish accents!).

    Automatically enables CUDA or DirectML ONNX execution providers when available (unless
    `PDF2EPUB_ONNX_DEVICE=cpu`), falling back cleanly to CPU. Caps ONNX Runtime
    `intra_op_num_threads` / `inter_op_num_threads` when passed explicitly or via
    `PDF2EPUB_ORT_THREADS` to prevent CPU thread contention across parallel workers.
    """
    global _RAPIDOCR_ENGINE, _RAPIDOCR_CHECKED
    if _RAPIDOCR_CHECKED:
        return _RAPIDOCR_ENGINE
    _RAPIDOCR_CHECKED = True
    providers = detect_onnx_execution_providers()
    use_cuda = "CUDAExecutionProvider" in providers
    use_dml = (not use_cuda) and ("DmlExecutionProvider" in providers)
    env_threads = os.environ.get("PDF2EPUB_ORT_THREADS", "").strip()
    n_threads = intra_op_num_threads if intra_op_num_threads is not None else (int(env_threads) if env_threads.isdigit() else None)
    try:
        from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR  # type: ignore
        from .bootstrap import find_local_model_path

        base_params: dict[str, Any] = {
            "Rec.lang_type": LangRec.LATIN,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
        }
        unclip_env = os.environ.get("PDF2EPUB_RAPIDOCR_UNCLIP", "").strip()
        if unclip_env:
            try:
                uv = float(unclip_env)
                if 1.2 <= uv <= 3.0:
                    base_params["Det.unclip_ratio"] = uv
            except ValueError as uv_exc:
                record_pipeline_error("rapidocr", "invalid_unclip_env", uv_exc, level="warn")
        else:
            base_params["Det.unclip_ratio"] = 2.0
        for param_key, fname in (
            ("Det.model_path", "PP-OCRv6_det_small.onnx"),
            ("Cls.model_path", "ch_ppocr_mobile_v2.0_cls_mobile.onnx"),
            ("Rec.model_path", "latin_PP-OCRv5_rec_mobile.onnx"),
        ):
            mp = find_local_model_path(fname, pkg_fallback=None)
            if mp is not None:
                base_params[param_key] = str(mp)
        if n_threads is not None and n_threads >= 1:
            base_params["EngineConfig.onnxruntime.intra_op_num_threads"] = n_threads
            base_params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1
        if use_cuda or use_dml:
            gpu_params = dict(base_params)
            if use_cuda:
                gpu_params["EngineConfig.onnxruntime.use_cuda"] = True
            elif use_dml:
                gpu_params["EngineConfig.onnxruntime.use_dml"] = True
            try:
                _RAPIDOCR_ENGINE = RapidOCR(params=gpu_params)
                from .bootstrap import record_tool_event

                record_tool_event("rapidocr", "info", "runtime_loaded", f"Loaded with {'CUDA' if use_cuda else 'DirectML'}")
                return _RAPIDOCR_ENGINE
            except Exception as gpu_exc:
                from .bootstrap import record_tool_event

                record_tool_event("rapidocr", "warn", "gpu_fallback", f"{'CUDA' if use_cuda else 'DirectML'} init failed: {gpu_exc}")
                record_pipeline_error("rapidocr", "gpu_fallback", gpu_exc, level="warn", extra={"provider": "CUDA" if use_cuda else "DirectML"})
        _RAPIDOCR_ENGINE = RapidOCR(params=base_params)
        from .bootstrap import record_tool_event

        record_tool_event("rapidocr", "info", "runtime_loaded", "Loaded Latin PP-OCRv5 on CPU")
    except Exception as exc:
        from .bootstrap import record_tool_event

        record_tool_event("rapidocr", "warn", "primary_load_failed", str(exc))
        record_pipeline_error("rapidocr", "primary_load_failed", exc, level="warn")
        try:
            from rapidocr import RapidOCR  # type: ignore

            _RAPIDOCR_ENGINE = RapidOCR()
        except Exception as exc2:
            record_tool_event("rapidocr", "error", "runtime_load_failed", str(exc2))
            record_pipeline_error("rapidocr", "runtime_load_failed", exc2, level="error")
            _RAPIDOCR_ENGINE = None
    return _RAPIDOCR_ENGINE


def run_rapidocr_lines(
    img_gray_or_bgr: Any,
    pw_pt: float,
    ph_pt: float,
    *,
    engine: Any | None = None,
) -> list[LineBox]:
    """Run local ONNX RapidOCR (Latin PP-OCRv5) and return bbox-mapped `LineBox`es."""
    import cv2

    eng = engine if engine is not None else get_optional_rapidocr()
    if eng is None:
        return []
    gh, gw = img_gray_or_bgr.shape[:2]
    bgr = cv2.cvtColor(img_gray_or_bgr, cv2.COLOR_GRAY2BGR) if img_gray_or_bgr.ndim == 2 else img_gray_or_bgr
    try:
        res_ro = eng(bgr)
    except Exception as exc:
        record_pipeline_error("rapidocr", "inference_failed", exc, level="warn")
        return []
    txts = getattr(res_ro, "txts", None)
    boxes = getattr(res_ro, "boxes", None)
    scores = getattr(res_ro, "scores", None)
    if not txts or boxes is None or scores is None:
        return []
    sx, sy = pw_pt / max(1, gw), ph_pt / max(1, gh)
    out: list[LineBox] = []
    for txt, box, sc in zip(txts, boxes, scores):
        t = str(txt).strip()
        if not t:
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        y0, y1 = min(ys) * sy, max(ys) * sy
        out.append(
            LineBox(
                x0=round(min(xs) * sx, 1),
                y0=round(y0, 1),
                x1=round(max(xs) * sx, 1),
                y1=round(y1, 1),
                text=t,
                conf=round(float(sc) * 100.0, 1),
                font_size=round(max(4.0, (y1 - y0) * 0.78), 1),
            )
        )
    return out


@dataclass
class LineBox:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    conf: float = 100.0
    block_id: int = 0
    par_id: int = 0
    is_italic: bool = False
    is_bold: bool = False
    font_size: float = 10.0
    style_runs: list[list[Any]] | None = None
    color_hex: str = ""


@dataclass
class PageTextResult:
    pdf_page: int
    width: float
    height: float
    source: str  # "born_digital" | "tesseract_bgnorm" | "ia_embedded" | "skipped" | "rapidocr_onnx"
    score_selected: float
    score_embedded: float
    score_tesseract: float | None
    deskew_angle: float
    rotated_cw: int
    lines: list[LineBox] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def plain_text(self) -> str:
        return "\n".join(ln.text for ln in self.lines)


def _score_quality(text: str, normalizer: SpanishNormalizer) -> float:
    from .recovery import detect_letter_spacing_anomaly

    anom = detect_letter_spacing_anomaly(text)
    toks = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,}", text)
    if not toks:
        return 0.0
    dict_hit = normalizer.dict_hit_rate(text) if normalizer.words else 0.85
    repl = text.count("\ufffd")
    diw = len(
        re.findall(
            r"[A-Za-záéíóúñÁÉÍÓÚÑ][0-9][A-Za-záéíóúñÁÉÍÓÚÑ]|[A-Za-záéíóúñÁÉÍÓÚÑ]{2,}[0-9]+",
            text,
        )
    )
    weird_punct = len(re.findall(r"[\{\}\|~`^]", text))
    midword_glitch = len(re.findall(r"[A-Za-záéíóúüñÁÉÍÓÚÜÑ][:;\|!][A-Za-záéíóúüñÁÉÍÓÚÜÑ]", text))
    junk_toks = len(re.findall(r"\b\w*[:;|!]\w+\b", text))
    accented = len(re.findall(r"[áéíóúüñÁÉÍÓÚÜÑ¡¿]", text))
    accent_ratio = min(0.06, accented / max(1, len(toks)) * 0.4)

    spacing_pen = 0.65 if anom["flagged"] else (0.15 if anom["token_count"] >= 15 and anom["single_alpha_ratio"] >= 0.30 else 0.0)
    penalty = (
        (repl * 0.03)
        + (diw / max(1, len(toks)) * 2.4)
        + (weird_punct / max(1, len(toks)) * 0.9)
        + (midword_glitch / max(1, len(toks)) * 3.0)
        + (junk_toks / max(1, len(toks)) * 1.2)
        + spacing_pen
    )
    return round(max(0.0, dict_hit + accent_ratio - penalty), 4)


def extract_embedded_lines(doc: Any, page_index: int) -> tuple[float, float, list[LineBox]]:
    pw, ph, raw_lines = extract_page_lines_from_doc(doc, page_index)
    lines = [
        LineBox(
            x0=rl.x0,
            y0=rl.y0,
            x1=rl.x1,
            y1=rl.y1,
            text=rl.text,
            conf=100.0,
            block_id=rl.block_id,
            par_id=rl.par_id,
            is_italic=rl.is_italic,
            is_bold=rl.is_bold,
            font_size=rl.font_size,
            style_runs=[[t, b, it] for t, b, it in rl.style_runs] if rl.style_runs else None,
            color_hex=getattr(rl, "color_hex", "") or "",
        )
        for rl in raw_lines
    ]
    return pw, ph, lines


def _tesseract_tsv_to_lines(gray_img: Any, scale_to_pt_x: float, scale_to_pt_y: float, lang: str = "spa", psm: int = 3) -> list[LineBox]:
    config = f"--psm {psm} --oem 1 -c preserve_interword_spaces=0"
    tsv = pytesseract.image_to_data(gray_img, lang=lang, config=config, output_type=pytesseract.Output.DICT)
    grouped: dict[tuple[int, int, int], list[int]] = {}
    n = len(tsv["text"])
    for i in range(n):
        if int(tsv["level"][i]) != 5:
            continue
        word = (tsv["text"][i] or "").strip()
        if not word:
            continue
        conf = float(tsv["conf"][i])
        if conf < 0:
            continue
        key = (int(tsv["block_num"][i]), int(tsv["par_num"][i]), int(tsv["line_num"][i]))
        grouped.setdefault(key, []).append(i)

    lines: list[LineBox] = []
    for (blk, par, _ln), idxs in grouped.items():
        words = [tsv["text"][i].strip() for i in idxs]
        confs = [float(tsv["conf"][i]) for i in idxs]
        avg_conf = sum(confs) / max(1, len(confs))
        if avg_conf < 18.0 and len("".join(words)) <= 4:
            continue
        x0 = min(int(tsv["left"][i]) for i in idxs) * scale_to_pt_x
        y0 = min(int(tsv["top"][i]) for i in idxs) * scale_to_pt_y
        x1 = max(int(tsv["left"][i]) + int(tsv["width"][i]) for i in idxs) * scale_to_pt_x
        y1 = max(int(tsv["top"][i]) + int(tsv["height"][i]) for i in idxs) * scale_to_pt_y
        lines.append(
            LineBox(
                x0=round(x0, 1),
                y0=round(y0, 1),
                x1=round(x1, 1),
                y1=round(y1, 1),
                text=" ".join(words),
                conf=round(avg_conf, 1),
                block_id=blk,
                par_id=par,
                font_size=round(max(4.0, (y1 - y0) * 0.78), 1),
            )
        )
    return lines


def ocr_toc_margin_hints(
    pdf_path: Path,
    page_index: int,
    dpi: int = 300,
    lang: str = "spa",
) -> dict[str, list[tuple[float, str]]]:
    """Run multi-recipe bleed-suppressed margin OCR on a TOC page (KI-02).

    Votes across `soft_bgnorm`, `dotted_leader_mask`, `strong_bleed`, and `upscale_2x`
    independently on the left Roman-prefix margin and right folio-digit margin so
    aggressive bleed clipping never destroys faint digits like `377` -> `3`.
    """
    from .recovery import remove_dotted_leaders

    doc = open_pdf(pdf_path)
    try:
        rgb = render_page_rgb(doc, page_index, dpi=dpi)
    finally:
        doc.close()
    gray_soft = normalize_background_gray(rgb, sigma=31.0, suppress_bleed=True, bleed_strength="soft")
    gray_strong = normalize_background_gray(rgb, sigma=31.0, suppress_bleed=True, bleed_strength="strong")
    gray_nodot = remove_dotted_leaders(gray_soft)
    h, w = gray_soft.shape[:2]

    right_x0 = int(w * 0.76)
    left_x1 = int(w * 0.11)

    # Multi-recipe voting for right-margin folios (keep best conf per vertical row band)
    right_best: dict[int, tuple[float, float, str]] = {}
    for label, canvas in (("soft", gray_soft[:, right_x0:]), ("nodot", gray_nodot[:, right_x0:]), ("strong", gray_strong[:, right_x0:])):
        try:
            r_tsv = pytesseract.image_to_data(
                canvas,
                lang=lang,
                config="--psm 6 --oem 1 -c tessedit_char_whitelist=0123456789",
                output_type=pytesseract.Output.DICT,
            )
            for i in range(len(r_tsv["text"])):
                txt = (r_tsv["text"][i] or "").strip()
                conf = float(r_tsv["conf"][i])
                if txt.isdigit() and 1 <= int(txt) <= 999 and conf >= 35.0:
                    yc = (int(r_tsv["top"][i]) + 0.5 * int(r_tsv["height"][i])) / max(1, h)
                    band = int(round(yc / 0.012))
                    # Slight preference for longer multi-digit match when conf is comparable (avoids clipped `3` beating `377`)
                    rank = conf + (8.0 if len(txt) >= 2 else 0.0) + (3.0 if label == "soft" else 0.0)
                    prev = right_best.get(band)
                    if prev is None or rank > prev[0]:
                        right_best[band] = (rank, round(yc, 4), txt)
        except Exception as exc:
            record_pipeline_error("ocr_toc_margin", f"right_margin_{label}_failed", exc, level="warn", extra={"pdf_page": page_index + 1})
    right_digits = [(yc, txt) for _rk, yc, txt in sorted(right_best.values(), key=lambda x: x[1])]

    left_best: dict[int, tuple[float, float, str]] = {}
    for label, canvas in (("strong", gray_strong[:, :left_x1]), ("soft", gray_soft[:, :left_x1])):
        try:
            l_tsv = pytesseract.image_to_data(
                canvas,
                lang=lang,
                config="--psm 6 --oem 1 -c tessedit_char_whitelist=IVXL.",
                output_type=pytesseract.Output.DICT,
            )
            for i in range(len(l_tsv["text"])):
                txt = (l_tsv["text"][i] or "").strip()
                conf = float(l_tsv["conf"][i])
                norm_r = txt.upper().replace("IL", "II").replace("L", "I").rstrip(".")
                if norm_r in {"I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"} and conf >= 30.0:
                    yc = (int(l_tsv["top"][i]) + 0.5 * int(l_tsv["height"][i])) / max(1, h)
                    band = int(round(yc / 0.012))
                    rank = conf + (4.0 if label == "strong" else 0.0)
                    prev = left_best.get(band)
                    if prev is None or rank > prev[0]:
                        left_best[band] = (rank, round(yc, 4), f"{norm_r}.")
        except Exception as exc:
            record_pipeline_error("ocr_toc_margin", f"left_margin_{label}_failed", exc, level="warn", extra={"pdf_page": page_index + 1})
    left_roman = [(yc, txt) for _rk, yc, txt in sorted(left_best.values(), key=lambda x: x[1])]

    return {"right_digits": right_digits, "left_roman": left_roman}


def _worker_ocr_page(args: tuple[Any, ...]) -> dict[str, Any]:
    """Worker process function: renders via PDFium, normalizes bg (unless skip_bg_norm), optionally dewarps, deskews (with retry), runs Tesseract TSV."""
    os.environ["OMP_THREAD_LIMIT"] = "1"
    os.environ["PDF2EPUB_ORT_THREADS"] = "1"
    if len(args) >= 11:
        pdf_path, page_idx, dpi, lang, psm, do_deskew, check_osd, do_dewarp, bleed_strength, tessdata_str, skip_bg_norm = args[:11]
    else:
        pdf_path, page_idx, dpi, lang, psm, do_deskew, check_osd, do_dewarp, bleed_strength, tessdata_str = args[:10]
        skip_bg_norm = False
    doc = open_pdf(pdf_path)
    try:
        pw, ph, emb_lines = extract_embedded_lines(doc, page_idx)
        rgb = render_page_rgb(doc, page_idx, dpi=dpi)
    finally:
        doc.close()

    if skip_bg_norm:
        import cv2

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb.copy()
    else:
        gray = normalize_background_gray(rgb, sigma=31.0, target_white=245.0, suppress_bleed=True, bleed_strength=bleed_strength)
    rot_cw = 0
    if check_osd:
        td_path = Path(tessdata_str) if tessdata_str else None
        rot_cw = detect_orientation_osd(gray, tessdata_dir=td_path)
        if rot_cw in (90, 180, 270):
            gray = rotate_image(gray, rot_cw)
            if rot_cw in (90, 270):
                pw, ph = ph, pw

    if do_dewarp:
        gray, _amp = dewarp_polynomial_baselines(gray)

    undeskewed_gray = gray
    deskew_angle = 0.0
    if do_deskew:
        gray, deskew_angle = estimate_and_deskew(gray, max_angle=3.0, step=0.25)

    gh, gw = gray.shape[:2]
    lines = _tesseract_tsv_to_lines(gray, pw / max(1, gw), ph / max(1, gh), lang=lang, psm=psm)

    # Multi-pass deskew on/off retry when deskewing may have degraded curved lines
    avg_conf = sum(ln.conf for ln in lines) / max(1, len(lines)) if lines else 0.0
    if do_deskew and abs(deskew_angle) >= 0.25 and lines and avg_conf < 84.0:
        uh, uw = undeskewed_gray.shape[:2]
        alt_nd = _tesseract_tsv_to_lines(undeskewed_gray, pw / max(1, uw), ph / max(1, uh), lang=lang, psm=psm)
        if alt_nd:
            alt_conf = sum(ln.conf for ln in alt_nd) / max(1, len(alt_nd))
            if alt_conf > avg_conf + 2.5:
                lines = alt_nd
                avg_conf = alt_conf
                gray = undeskewed_gray
                deskew_angle = 0.0

    # Optional cross-engine local ONNX fallback if RapidOCR is installed & confidence is very low
    used_rapid = False
    worker_events: list[dict[str, Any]] = []
    if lines and avg_conf < 68.0:
        engine = get_optional_rapidocr()
        if engine is not None:
            try:
                res_ro = engine(gray)
                txts = getattr(res_ro, "txts", None)
                boxes = getattr(res_ro, "boxes", None)
                scores = getattr(res_ro, "scores", None)
                if txts and boxes is not None and scores is not None:
                    sx, sy = pw / max(1, gw), ph / max(1, gh)
                    alt_lines = []
                    for txt, box, sc in zip(txts, boxes, scores):
                        xs = [float(p[0]) for p in box]
                        ys = [float(p[1]) for p in box]
                        alt_lines.append(
                            LineBox(
                                x0=round(min(xs) * sx, 1),
                                y0=round(min(ys) * sy, 1),
                                x1=round(max(xs) * sx, 1),
                                y1=round(max(ys) * sy, 1),
                                text=str(txt).strip(),
                                conf=round(float(sc) * 100.0, 1),
                            )
                        )
                    if sum(l.conf for l in alt_lines) / max(1, len(alt_lines)) > avg_conf + 6.0:
                        lines = alt_lines
                        used_rapid = True
            except Exception as exc:
                worker_events.append({
                    "component": "rapidocr",
                    "action": "worker_fallback_failed",
                    "level": "warn",
                    "error": str(exc),
                    "pdf_page": page_idx + 1,
                })

    return {
        "pdf_page": page_idx + 1,
        "width": round(pw, 1),
        "height": round(ph, 1),
        "deskew_angle": deskew_angle,
        "rotated_cw": rot_cw,
        "used_rapidocr": used_rapid,
        "tess_lines": [asdict(ln) for ln in lines],
        "emb_lines": [asdict(ln) for ln in emb_lines],
        "events": worker_events,
    }


def load_or_run_ocr(
    pdf_path: Path,
    page_indices: list[int],
    cache_path: Path,
    normalizer: SpanishNormalizer,
    mode: str = "always",  # "always" | "auto" | "embedded"
    dpi: int = 280,
    lang: str = "spa",
    workers: int | None = None,
    check_osd_pages: set[int] | None = None,
    do_deskew: bool = True,
    do_dewarp: bool = False,
    bleed_strength: str = "soft",
    psm_overrides: dict[int, int] | None = None,
    tessdata_dir: Path | None = None,
    skip_bg_norm: bool = False,
    ocr_engine: str = "classic",
    model_version: str = "tesseract-5+rapidocr-ppocrv5",
    use_cache: bool = True,
    allow_targeted_escalation: bool = False,
    enable_vlm_escalation: bool = False,
) -> dict[int, PageTextResult]:
    """Run (or resume from fingerprinted JSONL cache) geometry-preserving OCR across requested pages."""
    check_osd_pages = check_osd_pages or set()
    psm_overrides = psm_overrides or {}
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 4) - 2))
    psm_sig = sorted((int(k), int(v)) for k, v in psm_overrides.items())
    cur_fp = build_cache_fingerprint(
        engine_name=ocr_engine,
        model_version=model_version,
        dpi=dpi,
        pdf_path=pdf_path,
        preprocessing_flags={
            "mode": mode,
            "lang": lang,
            "do_deskew": bool(do_deskew),
            "do_dewarp": bool(do_dewarp),
            "bleed_strength": bleed_strength,
            "skip_bg_norm": bool(skip_bg_norm),
            "psm_overrides": psm_sig,
        },
        extra={"ocr_ver": "2.11.0"},
    )
    validate_or_reset_cache(cache_path, cur_fp, use_cache=use_cache, component="ocr_cache")
    cached = load_jsonl_cache_records(cache_path, "pdf_page", component="ocr_cache")

    results: dict[int, PageTextResult] = {}
    todo_args: list[tuple[Any, ...]] = []
    td_str = str(tessdata_dir) if tessdata_dir else None

    doc = open_pdf(pdf_path)
    try:
        for idx in page_indices:
            pno = idx + 1
            if pno in cached:
                rec = cached[pno]
                results[pno] = PageTextResult(
                    pdf_page=pno,
                    width=rec["width"],
                    height=rec["height"],
                    source=rec["source"],
                    score_selected=rec["score_selected"],
                    score_embedded=rec["score_embedded"],
                    score_tesseract=rec.get("score_tesseract"),
                    deskew_angle=rec.get("deskew_angle", 0.0),
                    rotated_cw=rec.get("rotated_cw", 0),
                    lines=[LineBox(**x) for x in rec["lines"]],
                    notes=rec.get("notes", []),
                )
                continue

            pw, ph, emb_lines = extract_embedded_lines(doc, idx)
            emb_text = "\n".join(ln.text for ln in emb_lines)
            emb_score = _score_quality(emb_text, normalizer)
            if mode == "embedded":
                res = PageTextResult(
                    pdf_page=pno,
                    width=round(pw, 1),
                    height=round(ph, 1),
                    source="ia_embedded",
                    score_selected=emb_score,
                    score_embedded=emb_score,
                    score_tesseract=None,
                    deskew_angle=0.0,
                    rotated_cw=0,
                    lines=emb_lines,
                )
                results[pno] = res
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(asdict(res), ensure_ascii=False) + "\n")
                continue

            if mode == "auto" and emb_score >= 0.905 and len(emb_text) >= 350 and "\ufffd" not in emb_text:
                from .recovery import detect_letter_spacing_anomaly

                if not detect_letter_spacing_anomaly(emb_text)["flagged"]:
                    res = PageTextResult(
                        pdf_page=pno,
                        width=round(pw, 1),
                        height=round(ph, 1),
                        source="ia_embedded_highconf",
                        score_selected=emb_score,
                        score_embedded=emb_score,
                        score_tesseract=None,
                        deskew_angle=0.0,
                        rotated_cw=0,
                        lines=emb_lines,
                        notes=["Skipped re-OCR: embedded score >= 0.905"],
                    )
                    results[pno] = res
                    with cache_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(asdict(res), ensure_ascii=False) + "\n")
                    continue

            psm = psm_overrides.get(pno, 3)
            todo_args.append(
                (str(pdf_path), idx, dpi, lang, psm, do_deskew, pno in check_osd_pages, do_dewarp, bleed_strength, td_str, skip_bg_norm)
            )
    finally:
        doc.close()

    if todo_args:
        n_workers = max(1, min(workers, len(todo_args)))
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = {pool.submit(_worker_ocr_page, a): a[1] + 1 for a in todo_args}
            done = 0
            total = len(futs)
            with cache_path.open("a", encoding="utf-8") as fh:
                for fut in as_completed(futs):
                    pno = futs[fut]
                    done += 1
                    try:
                        raw = fut.result()
                        for w_ev in raw.get("events", []):
                            record_pipeline_error(
                                str(w_ev.get("component", "ocr")),
                                str(w_ev.get("action", "worker_event")),
                                str(w_ev.get("error", "")),
                                level=str(w_ev.get("level", "warn")),
                                extra={"pdf_page": w_ev.get("pdf_page", pno)},
                            )
                        tess_lines = [LineBox(**x) for x in raw["tess_lines"]]
                        emb_lines = [LineBox(**x) for x in raw["emb_lines"]]
                        tess_text = "\n".join(l.text for l in tess_lines)
                        emb_text = "\n".join(l.text for l in emb_lines)
                        t_score = _score_quality(tess_text, normalizer)
                        e_score = _score_quality(emb_text, normalizer)
                        notes: list[str] = []
                        if raw.get("used_rapidocr"):
                            chosen, src, sel_score = tess_lines, "rapidocr_onnx", t_score
                            notes.append("RapidOCR ONNX beat low-confidence Tesseract output")
                        elif t_score >= e_score - 0.015 or (len(tess_text) >= 0.85 * len(emb_text) and t_score >= 0.72):
                            chosen, src, sel_score = tess_lines, "tesseract_bgnorm", t_score
                        else:
                            chosen, src, sel_score = emb_lines, "ia_embedded_fallback", e_score
                            notes.append(f"Embedded won ({e_score:.3f} vs {t_score:.3f})")
                        if raw["rotated_cw"]:
                            notes.append(f"OSD rotated {raw['rotated_cw']}° CW")
                        res = PageTextResult(
                            pdf_page=pno,
                            width=raw["width"],
                            height=raw["height"],
                            source=src,
                            score_selected=sel_score,
                            score_embedded=e_score,
                            score_tesseract=t_score,
                            deskew_angle=raw["deskew_angle"],
                            rotated_cw=raw["rotated_cw"],
                            lines=chosen,
                            notes=notes,
                        )
                    except Exception as exc:
                        record_pipeline_error("ocr", "worker_page_failed", exc, level="error", extra={"pdf_page": pno})
                        res = PageTextResult(
                            pdf_page=pno,
                            width=0.0,
                            height=0.0,
                            source="error",
                            score_selected=0.0,
                            score_embedded=0.0,
                            score_tesseract=None,
                            deskew_angle=0.0,
                            rotated_cw=0,
                            notes=[f"OCR error: {exc}"],
                        )
                    results[pno] = res
                    fh.write(json.dumps(asdict(res), ensure_ascii=False) + "\n")
                    if done % 50 == 0 or done == total:
                        fh.flush()
                        print(
                            f"  [OCR] {done}/{total} pages processed (last=p{pno}, src={res.source}, score={res.score_selected:.3f})",
                            flush=True,
                        )

    # Optional targeted escalation helper: re-run flagged pages with Sauvola bleed-through recipe
    # or local GLM-OCR (if installed and enabled) and keep the higher-coherence result.
    flagged_for_escalation: list[int] = []
    if allow_targeted_escalation:
        from .recovery import assess_embedded_ocr_health, detect_sliding_window_corruption

        eff_iso = (normalizer.language if normalizer else "es") or "es"
        for pno_chk in sorted(results):
            r_chk = results[pno_chk]
            if not r_chk.lines or r_chk.source in ("error", "skipped"):
                continue
            lines_txt = [l.text for l in r_chk.lines]
            if r_chk.source.startswith("ia_embedded"):
                eh = assess_embedded_ocr_health("\n".join(lines_txt), normalizer, lang=eff_iso)
                if not eh["healthy"]:
                    flagged_for_escalation.append(pno_chk)
                    record_pipeline_error(
                        "embedded_health",
                        "noisy_embedded_layer",
                        f"p.{pno_chk} signals={eh['flagged_signals']} hits={eh['sample_hits'][:4]}",
                        level="warn",
                        extra={"pdf_page": pno_chk, "corruption_score": eh["corruption_score"]},
                    )
            else:
                sw = detect_sliding_window_corruption(lines_txt, normalizer, lang=eff_iso)
                if sw["flagged"]:
                    flagged_for_escalation.append(pno_chk)
                    record_pipeline_error(
                        "text_audit",
                        "sliding_window_flagged",
                        f"p.{pno_chk} worst_noise_ratio={sw['worst_noise_ratio']}",
                        level="warn",
                        extra={"pdf_page": pno_chk, "bad_tokens": sw["windows"][0]["bad_tokens"][:4]},
                    )

        if flagged_for_escalation:
            _escalate_flagged_pages(
                pdf_path,
                results,
                flagged_for_escalation,
                cache_path,
                normalizer,
                lang=lang,
                dpi=dpi,
                enable_vlm=enable_vlm_escalation,
            )

    return results


def _escalate_flagged_pages(
    pdf_path: Path,
    results: dict[int, PageTextResult],
    flagged_pnos: list[int],
    cache_path: Path,
    normalizer: SpanishNormalizer,
    *,
    lang: str = "spa",
    dpi: int = 240,
    enable_vlm: bool = False,
) -> int:
    """Escalate ONLY flagged pages via adaptive Sauvola bleed-through OCR (or optional GLM-OCR VLM)."""
    from .recovery import detect_sliding_window_corruption, sauvola_bleed_preprocess

    eff_iso = (normalizer.language if normalizer else "es") or "es"
    upgraded = 0
    vlm_used_pnos: set[int] = set()

    if enable_vlm:
        try:
            from .vlm_ocr import (
                LocalVlmOcrServer,
                _encode_pil_jpeg,
                detect_vlm_repetition_loop,
                is_glm_ocr_available,
                locate_glm_ocr_assets,
                normalize_vlm_markup,
            )
            from PIL import Image as _PILImage

            if is_glm_ocr_available():
                vlm_targets = list(flagged_pnos)
                max_auto_vlm = 40
                if len(vlm_targets) > max_auto_vlm:
                    # Keep targeted auto-escalation fast; prioritize worst pages and advise full-book VLM if widespread
                    vlm_targets = sorted(
                        vlm_targets,
                        key=lambda p: results[p].score_selected,
                    )[:max_auto_vlm]
                    record_pipeline_error(
                        "vlm_escalation",
                        "auto_vlm_budget_capped",
                        f"{len(flagged_pnos)} pages flagged; auto-escalating worst {max_auto_vlm} pages (use --ocr-engine glm-ocr for full-book VLM)",
                        level="warn",
                        extra={"total_flagged": len(flagged_pnos), "escalated": max_auto_vlm},
                    )
                assets = locate_glm_ocr_assets()
                doc_v = open_pdf(pdf_path)
                try:
                    with LocalVlmOcrServer(assets, engine="glm-ocr") as srv:
                        for pno in vlm_targets:
                            res_p = results[pno]
                            rgb = render_page_rgb(doc_v, pno - 1, dpi=min(240, max(180, dpi)))
                            jpg = _encode_pil_jpeg(_PILImage.fromarray(rgb), max_long_edge=1600, quality=90)
                            txt, _dt = srv.ocr_image(jpg, temperature=0.0, repeat_penalty=1.08, max_tokens=1536)
                            txt = normalize_vlm_markup(txt).strip()
                            is_lp, _why = detect_vlm_repetition_loop(txt, normalizer if eff_iso == "es" else None)
                            sw_new = detect_sliding_window_corruption(txt, normalizer, lang=eff_iso)
                            if txt and not is_lp:
                                cur_lines = [l.text for l in res_p.lines]
                                sw_old = detect_sliding_window_corruption(cur_lines, normalizer, lang=eff_iso)
                                if sw_new["worst_noise_ratio"] < sw_old["worst_noise_ratio"] or (not sw_new["flagged"] and sw_old["flagged"]) or res_p.source.startswith("ia_embedded"):
                                    new_raw = [ln.strip() for ln in txt.splitlines() if ln.strip()]
                                    ph_step = res_p.height / max(1, len(new_raw))
                                    res_p.lines = [
                                        LineBox(
                                            x0=round(res_p.width * 0.08, 1),
                                            y0=round(i * ph_step, 1),
                                            x1=round(res_p.width * 0.92, 1),
                                            y1=round((i + 0.85) * ph_step, 1),
                                            text=ln_t,
                                            conf=96.0,
                                            font_size=round(max(8.0, min(14.0, ph_step * 0.65)), 1),
                                        )
                                        for i, ln_t in enumerate(new_raw)
                                    ]
                                    res_p.source = "glm_ocr_escalated"
                                    res_p.score_selected = _score_quality(txt, normalizer)
                                    res_p.notes.append("Auto-escalated flagged page to local GLM-OCR")
                                    vlm_used_pnos.add(pno)
                                    upgraded += 1
                finally:
                    doc_v.close()
        except Exception as exc:
            record_pipeline_error("vlm_escalation", "glm_ocr_escalation_failed", exc, level="warn")

    # Classic Sauvola adaptive bleed-through fallback for any flagged page not resolved by VLM
    rem_pnos = [p for p in flagged_pnos if p not in vlm_used_pnos]
    max_auto_sauvola = 40
    if len(rem_pnos) > max_auto_sauvola:
        rem_pnos = sorted(rem_pnos, key=lambda p: results[p].score_selected)[:max_auto_sauvola]
        record_pipeline_error(
            "sauvola_escalation",
            "auto_sauvola_budget_capped",
            f"Capping Sauvola escalation to worst {max_auto_sauvola} remaining flagged pages",
            level="warn",
            extra={"total_remaining": len(flagged_pnos) - len(vlm_used_pnos), "escalated": max_auto_sauvola},
        )
    if rem_pnos:
        doc_s = open_pdf(pdf_path)
        try:
            for pno in rem_pnos:
                res_p = results[pno]
                rgb = render_page_rgb(doc_s, pno - 1, dpi=dpi)
                sauv = sauvola_bleed_preprocess(rgb)
                sh, sw_w = sauv.shape[:2]
                alt_lines = _tesseract_tsv_to_lines(
                    sauv,
                    res_p.width / max(1, sw_w),
                    res_p.height / max(1, sh),
                    lang=lang,
                    psm=3,
                )
                if not alt_lines:
                    continue
                cur_txt = "\n".join(l.text for l in res_p.lines)
                alt_txt = "\n".join(l.text for l in alt_lines)
                sw_old = detect_sliding_window_corruption(cur_txt, normalizer, lang=eff_iso)
                sw_new = detect_sliding_window_corruption(alt_txt, normalizer, lang=eff_iso)
                old_sc = _score_quality(cur_txt, normalizer)
                new_sc = _score_quality(alt_txt, normalizer)
                if (sw_new["worst_noise_ratio"] + 0.05 < sw_old["worst_noise_ratio"]) or (
                    not sw_new["flagged"] and sw_old["flagged"] and new_sc >= old_sc - 0.04
                ) or (res_p.source.startswith("ia_embedded") and new_sc > old_sc + 0.03):
                    res_p.lines = alt_lines
                    res_p.source = "tesseract_sauvola_escalated"
                    res_p.score_selected = new_sc
                    res_p.notes.append("Auto-escalated flagged page via adaptive Sauvola thresholding")
                    upgraded += 1
        except Exception as exc:
            record_pipeline_error("sauvola_escalation", "sauvola_escalation_failed", exc, level="warn")
        finally:
            doc_s.close()

    if upgraded > 0:
        try:
            with cache_path.open("w", encoding="utf-8") as fh_u:
                for pno_u in sorted(results):
                    fh_u.write(json.dumps(asdict(results[pno_u]), ensure_ascii=False) + "\n")
        except OSError as exc:
            record_pipeline_error("ocr_cache", "escalation_cache_rewrite_failed", exc, level="warn")
    return upgraded
