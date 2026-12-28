"""Optional local Vision-LLM OCR backend via llama-server (loopback-only).

Supports two permissive local GGUF engines sharing the exact same llama.cpp binary:
  - ``glm-ocr`` (**default in v2.0.0**): ggml-org/GLM-OCR-GGUF (Q8_0, 1.37 GB, MIT)
    — 0% loop rate on the 139-page photographed-book benchmark, fast, clean Spanish & footnotes.
  - ``paddle-vl`` (alternative): PaddlePaddle/PaddleOCR-VL-1.6-GGUF (1.73 GB, Apache-2.0)

Runs strictly on loopback (127.0.0.1) with zero cloud APIs.
Includes deterministic post-processing and a 3-tier anti-loop recovery ladder:
  1. Raw EXIF-oriented photo -> VLM (temp=0.0, repeat_penalty=1.08)
  2. Gentle illumination-flattened photo -> VLM (temp=0.15, repeat_penalty=1.22)
  3. Non-autoregressive RapidOCR Latin PP-OCRv5 (or Tesseract) fallback for that page
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .diagnostics import (
    build_cache_fingerprint,
    hidden_subprocess_kwargs,
    install_silent_pytesseract,
    load_jsonl_cache_records,
    record_pipeline_error,
    reset_active_error_log_dir,
    set_active_error_log_dir,
    validate_or_reset_cache,
)
from .epub_builder import EpubAsset, EpubChapter, write_epub3
from .normalize import SpanishNormalizer, strip_accents
from .structure import BookMetadata
from .validator import validate_epub

_ASCII_TO_SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_SUP_TO_ASCII = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def _esc(s: str) -> str:
    return html.escape(s or "", quote=True)


def _to_sup(digits: str) -> str:
    return digits.translate(_ASCII_TO_SUP)


def normalize_vlm_markup(text: str) -> str:
    """Convert LaTeX/HTML superscripts emitted by PaddleOCR-VL into Unicode superscripts."""
    if not text:
        return ""
    out = text
    # \(^{35}\) or \(^3\)
    out = re.sub(r"\\\(\s*\^\{\s*(\d{1,3})\s*\}\s*\\\)", lambda m: _to_sup(m.group(1)), out)
    out = re.sub(r"\\\(\s*\^\s*(\d{1,3})\s*\\\)", lambda m: _to_sup(m.group(1)), out)
    # $^{35}$ or $^3$
    out = re.sub(r"\$\s*\^\{\s*(\d{1,3})\s*\}\s*\$", lambda m: _to_sup(m.group(1)), out)
    out = re.sub(r"\$\s*\^\s*(\d{1,3})\s*\$", lambda m: _to_sup(m.group(1)), out)
    # <sup>35</sup>
    out = re.sub(r"<\s*sup\s*>\s*(\d{1,3})\s*<\s*/\s*sup\s*>", lambda m: _to_sup(m.group(1)), out, flags=re.I)
    # Bare ^{40} attached to text or punctuation
    out = re.sub(r"(?<=[.,;:»”\"')!?a-záéíóúüñA-ZÁÉÍÓÚÜÑ\s])\^\{\s*(\d{1,3})\s*\}", lambda m: _to_sup(m.group(1)), out)
    out = re.sub(r"^\s*\^\{\s*(\d{1,3})\s*\}", lambda m: _to_sup(m.group(1)), out, flags=re.M)
    # Strip stray empty inline LaTeX markers left behind
    out = re.sub(r"\\\(\s*\\\)", "", out)
    return out


def detect_vlm_repetition_loop(text: str, normalizer: SpanishNormalizer | None = None) -> tuple[bool, str]:
    """Detect autoregressive VLM repetition loops, counting runs, or bleed-through hallucinations."""
    t = (text or "").strip()
    if not t:
        return False, ""

    # 1. Runaway length on a single book page
    if len(t) > 4200:
        return True, f"runaway_length ({len(t)} chars)"

    toks = t.split()
    n_toks = len(toks)
    if n_toks >= 20:
        # 2. Repeated single token run (e.g. "zobobib zobobib zobobib...")
        run_len = 1
        for i in range(1, n_toks):
            if toks[i].lower() == toks[i - 1].lower():
                run_len += 1
                if run_len >= 6:
                    return True, f"consecutive_token_loop ({toks[i][:24]})"
            else:
                run_len = 1

        # 3. Repeated 2..6-token n-gram loop (e.g. "alssw1920 zobobib zobobib", "$$4n\\div3\\times4$$")
        low_toks = [x.lower() for x in toks]
        for k in (2, 3, 4, 5, 6):
            if n_toks < k * 4:
                continue
            ng_counts = Counter(tuple(low_toks[i : i + k]) for i in range(n_toks - k + 1))
            top_ng, top_c = ng_counts.most_common(1)[0]
            if top_c >= 6 and (top_c * k) / max(1, n_toks) >= 0.18:
                return True, f"ngram_loop_{k} ({' '.join(top_ng)[:32]} x{top_c})"

        # 4. Very low lexical diversity on long outputs
        uniq_ratio = len(set(low_toks)) / max(1, n_toks)
        if n_toks >= 80 and uniq_ratio < 0.28:
            return True, f"low_diversity (uniq={uniq_ratio:.2f})"

    # 5. Repeated short lines (e.g. repeated LaTeX math lines)
    lines = [ln.strip() for ln in t.splitlines() if len(ln.strip()) >= 6]
    if len(lines) >= 8:
        ln_top, ln_c = Counter(lines).most_common(1)[0]
        if ln_c >= 5:
            return True, f"repeated_line ({ln_top[:28]} x{ln_c})"

    # 6. Monotonic counting hallucination (e.g. "el 203 de enero, el 204 de enero, el 205 de enero...")
    nums = [int(m.group(0)) for m in re.finditer(r"\b\d{1,4}\b", t)]
    if len(nums) >= 8:
        inc_run = 1
        for i in range(1, len(nums)):
            if nums[i] == nums[i - 1] + 1:
                inc_run += 1
                if inc_run >= 6:
                    return True, f"counting_sequence_loop (around {nums[i]})"
            else:
                inc_run = 1

    # 7. Non-URL gibberish / bleed-through hallucination check
    if normalizer is not None and "http://" not in t.lower() and "https://" not in t.lower():
        alpha_words = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{3,}", t)
        if len(alpha_words) >= 35:
            dh = normalizer.dict_hit_rate(t)
            if dh < 0.42:
                return True, f"low_dict_gibberish (dict={dh:.2f})"

    return False, ""


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _locate_llama_server(toolset_dir: Path) -> Path | None:
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    for sub in ("llama-cuda", "llama-vulkan", "llama"):
        llama_dir = toolset_dir / sub
        if llama_dir.exists():
            for cand in sorted(llama_dir.rglob(exe_name)):
                if cand.is_file():
                    return cand
    sys_exe = shutil.which("llama-server")
    return Path(sys_exe) if sys_exe else None


def locate_glm_ocr_assets(toolset_dir: Path | None = None) -> dict[str, Path | None]:
    """Find llama-server binary and GLM-OCR-Q8_0 GGUF files inside managed toolset."""
    from .bootstrap import get_default_toolset_dir

    td = toolset_dir or get_default_toolset_dir()
    model_dir = td / "models" / "glm_ocr"

    def _find(fname: str) -> Path | None:
        for base in (model_dir, td / "models"):
            p = base / fname
            if p.is_file():
                return p
        return None

    return {
        "llama_server": _locate_llama_server(td),
        "model": _find("GLM-OCR-Q8_0.gguf"),
        "mmproj": _find("mmproj-GLM-OCR-Q8_0.gguf"),
        "chat_template": None,
    }


def locate_paddleocr_vl_assets(toolset_dir: Path | None = None) -> dict[str, Path | None]:
    """Find llama-server binary and PaddleOCR-VL-1.6-GGUF files inside managed toolset."""
    from .bootstrap import get_default_toolset_dir

    td = toolset_dir or get_default_toolset_dir()
    model_dir = td / "models" / "paddleocr_vl_16"

    def _find(fname: str) -> Path | None:
        for base in (model_dir, td / "models"):
            p = base / fname
            if p.is_file():
                return p
        return None

    return {
        "llama_server": _locate_llama_server(td),
        "model": _find("PaddleOCR-VL-1.6-GGUF.gguf"),
        "mmproj": _find("PaddleOCR-VL-1.6-GGUF-mmproj.gguf"),
        "chat_template": _find("chat_template.jinja"),
    }


def locate_vlm_assets(engine: str = "glm-ocr", toolset_dir: Path | None = None) -> dict[str, Path | None]:
    eng = (engine or "glm-ocr").strip().lower()
    if eng == "paddle-vl":
        return locate_paddleocr_vl_assets(toolset_dir)
    return locate_glm_ocr_assets(toolset_dir)


def is_glm_ocr_available(toolset_dir: Path | None = None) -> bool:
    assets = locate_glm_ocr_assets(toolset_dir)
    return all(assets[k] is not None for k in ("llama_server", "model", "mmproj"))


def is_paddleocr_vl_available(toolset_dir: Path | None = None) -> bool:
    assets = locate_paddleocr_vl_assets(toolset_dir)
    return all(assets[k] is not None for k in ("llama_server", "model", "mmproj", "chat_template"))


def resolve_default_vlm_engine(toolset_dir: Path | None = None) -> str | None:
    """Return preferred installed local VLM engine (`glm-ocr` default, else `paddle-vl`, else None)."""
    if is_glm_ocr_available(toolset_dir):
        return "glm-ocr"
    if is_paddleocr_vl_available(toolset_dir):
        return "paddle-vl"
    return None


def is_vlm_available(engine: str = "auto", toolset_dir: Path | None = None) -> bool:
    eng = (engine or "auto").strip().lower()
    if eng == "glm-ocr":
        return is_glm_ocr_available(toolset_dir)
    if eng == "paddle-vl":
        return is_paddleocr_vl_available(toolset_dir)
    return resolve_default_vlm_engine(toolset_dir) is not None


def assess_vlm_recommendation(
    *,
    input_kind: str = "pdf",
    preflight: dict[str, Any] | None = None,
    avg_ocr_conf: float | None = None,
    toolset_dir: Path | None = None,
) -> dict[str, Any]:
    """Return structured recommendation indicating whether GLM-OCR would greatly benefit this work."""
    glm_ok = is_glm_ocr_available(toolset_dir)
    signals: list[str] = []
    level = "none"
    reason = "Born-digital text is crisp; classic native extraction is fastest and lossless."

    if input_kind == "image_folder":
        level = "strong"
        signals.append("photographed_image_folder")
        reason = (
            "Photographed or image-folder pages detected — local GLM-OCR Q8_0 (1.37 GB, MIT) "
            "avoids severe lighting/skew OCR errors, keeps 0% loop rate, and captures footnotes cleanly."
        )
    elif preflight:
        bd_pct = float(preflight.get("born_digital_pct", 100.0))
        ocr_est = int(preflight.get("ocr_needed_pages_est", 0))
        n_pages = max(1, int(preflight.get("n_pages", 1)))
        arch = str(preflight.get("archetype", ""))
        spacing_pgs = preflight.get("spacing_anomaly_sample_pages") or []
        if bd_pct < 35.0 and ocr_est >= 5:
            level = "strong"
            signals.append(f"low_embedded_text ({bd_pct:.1f}% born-digital)")
            if arch == "visual_photo_book":
                signals.append("visual_photo_book")
            reason = (
                f"Mostly scanned/photographed document ({ocr_est}/{n_pages} pages need OCR) — "
                "local GLM-OCR Q8_0 (1.37 GB, MIT) is strongly recommended over CPU OCR alone."
            )
        elif bd_pct < 70.0 and ocr_est >= 15:
            level = "optional"
            signals.append(f"mixed_scans ({ocr_est}/{n_pages} pages need OCR)")
            reason = (
                f"Mixed document with {ocr_est} scanned pages — GLM-OCR Q8_0 (MIT) can improve "
                "hard or faded pages."
            )
        elif spacing_pgs and len(spacing_pgs) >= 3:
            level = "optional"
            signals.append(f"spacing_anomalies ({len(spacing_pgs)} sampled pp.)")
            reason = "Spacing anomalies detected on sampled pages; GLM-OCR is optional if OCR fallback struggles."

    if avg_ocr_conf is not None and avg_ocr_conf < 76.0:
        level = "strong"
        signals.append(f"low_ocr_confidence ({avg_ocr_conf:.1f}%)")
        reason = (
            f"Low OCR readability detected (avg conf {avg_ocr_conf:.1f}%) — "
            "switching to local GLM-OCR Q8_0 (1.37 GB, MIT) is strongly recommended."
        )

    if level == "strong":
        hint = (
            "Recommended: GLM-OCR is installed and will be used by default under Auto."
            if glm_ok
            else "Run `pdf2epub-local setup --include-vlm` or click 'Fetch Optional GLM-OCR (CUDA)' in GUI Tab 3."
        )
    elif level == "optional":
        hint = (
            "GLM-OCR is installed (select --ocr-engine glm-ocr or auto)."
            if glm_ok
            else "Optional: install GLM-OCR via `pdf2epub-local setup --include-vlm`."
        )
    else:
        hint = ""

    return {
        "recommended": level == "strong",
        "level": level,
        "engine": "glm-ocr",
        "installed": glm_ok,
        "signals": signals,
        "reason": reason,
        "action_hint": hint,
    }


class LocalVlmOcrServer:
    """Managed loopback-only llama-server subprocess for GLM-OCR or PaddleOCR-VL-1.6."""

    def __init__(
        self,
        assets: dict[str, Path | None],
        *,
        engine: str = "glm-ocr",
        port: int | None = None,
        ctx_size: int = 8192,
        n_gpu_layers: int = 99,
        log_path: Path | None = None,
    ) -> None:
        self.assets = assets
        self.engine = (engine or "glm-ocr").strip().lower()
        self.port = port or _pick_free_port()
        self.ctx_size = ctx_size
        self.n_gpu_layers = n_gpu_layers
        self.log_path = log_path
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None

    def __enter__(self) -> "LocalVlmOcrServer":
        llama_exe = self.assets["llama_server"]
        model = self.assets["model"]
        mmproj = self.assets["mmproj"]
        jinja = self.assets.get("chat_template")
        if not (llama_exe and model and mmproj):
            raise FileNotFoundError(f"Missing {self.engine} GGUF or llama-server assets in toolset.")
        if self.engine == "paddle-vl" and not jinja:
            raise FileNotFoundError("Missing chat_template.jinja required for PaddleOCR-VL-1.6.")

        cmd = [
            str(llama_exe),
            "-m", str(model),
            "--mmproj", str(mmproj),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.ctx_size),
            "-ngl", str(self.n_gpu_layers),
            "--temp", "0",
            "--repeat-penalty", "1.08",
            "--repeat-last-n", "96",
        ]
        if self.engine == "paddle-vl" and jinja:
            cmd.extend(["--jinja", "--chat-template-file", str(jinja)])
        win_kw = hidden_subprocess_kwargs()
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = self.log_path.open("w", encoding="utf-8")
            out_target = self._log_fh
        else:
            out_target = subprocess.DEVNULL
        self._proc = subprocess.Popen(
            cmd,
            stdout=out_target,
            stderr=subprocess.STDOUT,
            cwd=str(llama_exe.parent),
            **win_kw,
        )
        t0 = time.time()
        while time.time() - t0 < 90.0:
            if self._proc.poll() is not None:
                self.__exit__(None, None, None)
                raise RuntimeError(f"llama-server exited early with code {self._proc.returncode}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        return self
            except Exception:
                time.sleep(0.4)
        self.__exit__(None, None, None)
        raise TimeoutError("Timed out waiting for local llama-server /health")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=8)
            except (OSError, subprocess.TimeoutExpired) as exc_term:
                record_pipeline_error("vlm_server", "terminate_fallback_kill", exc_term, level="warn")
                try:
                    self._proc.kill()
                except OSError as exc_kill:
                    record_pipeline_error("vlm_server", "kill_failed", exc_kill, level="error")
            self._proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError as exc_close:
                record_pipeline_error("vlm_server", "log_close_failed", exc_close, level="warn")
            self._log_fh = None

    def ocr_image(
        self,
        img_jpeg_bytes: bytes,
        *,
        prompt: str | None = None,
        temperature: float = 0.0,
        repeat_penalty: float = 1.08,
        repeat_last_n: int = 96,
        max_tokens: int = 1536,
    ) -> tuple[str, float]:
        eff_prompt = prompt if prompt is not None else ("Text Recognition:" if self.engine == "glm-ocr" else "OCR:")
        model_id = "glm-ocr" if self.engine == "glm-ocr" else "paddleocr-vl-1.6"
        b64 = base64.b64encode(img_jpeg_bytes).decode("ascii")
        payload = {
            "model": model_id,
            "temperature": temperature,
            "repeat_penalty": repeat_penalty,
            "repeat_last_n": repeat_last_n,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": eff_prompt},
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(r.read().decode("utf-8"))
        txt = str(data["choices"][0]["message"]["content"] or "")
        return txt, time.time() - t0


PaddleOcrVlServer = LocalVlmOcrServer


def _encode_pil_jpeg(im: Image.Image, max_long_edge: int = 1600, quality: int = 90) -> bytes:
    w, h = im.size
    if max_long_edge > 0 and max(w, h) > max_long_edge:
        s = max_long_edge / float(max(w, h))
        im = im.resize((int(round(w * s)), int(round(h * s))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _gentle_flatten_rgb_to_jpeg(im_rgb: Image.Image, max_long_edge: int = 1600) -> bytes:
    rgb = np.array(im_rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51)))
    bg = cv2.GaussianBlur(bg, (31, 31), 0)
    flat = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    lo, hi = float(np.percentile(flat, 0.3)), float(np.percentile(flat, 96.0))
    if hi - lo >= 40.0:
        flat = np.clip((flat.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    out = Image.fromarray(flat, mode="L").convert("RGB")
    return _encode_pil_jpeg(out, max_long_edge=max_long_edge, quality=90)


def arbitrate_vlm_edge_page(
    im_rgb: Image.Image,
    glm_text: str,
    normalizer: SpanishNormalizer,
    *,
    toolset_dir: Path | None = None,
    lang: str = "es",
) -> tuple[str, str]:
    """Fallback single-page coherence arbitration: GLM-OCR vs PaddleOCR-VL-1.6 when flagged.

    Only called when primary VLM output still trips the sliding-window corruption detector
    or repetition-loop check. Returns `(winning_text, winning_tag)`.
    """
    from .recovery import detect_sliding_window_corruption

    if not is_paddleocr_vl_available(toolset_dir):
        return glm_text, "glm_ocr_q8"
    try:
        pad_assets = locate_paddleocr_vl_assets(toolset_dir)
        jpg = _encode_pil_jpeg(im_rgb, max_long_edge=1600, quality=90)
        with LocalVlmOcrServer(pad_assets, engine="paddle-vl") as srv_p:
            pad_txt, _dt = srv_p.ocr_image(jpg, temperature=0.0, repeat_penalty=1.10, max_tokens=1536)
        pad_txt = unicodedata.normalize("NFKC", normalize_vlm_markup(pad_txt)).strip()
        is_lp_p, _ = detect_vlm_repetition_loop(pad_txt, normalizer if lang == "es" else None)
        if not pad_txt or is_lp_p:
            return glm_text, "glm_ocr_q8"
        sw_g = detect_sliding_window_corruption(glm_text, normalizer, lang=lang)
        sw_p = detect_sliding_window_corruption(pad_txt, normalizer, lang=lang)
        dh_g = normalizer.dict_hit_rate(glm_text) if normalizer and lang == "es" else 0.5
        dh_p = normalizer.dict_hit_rate(pad_txt) if normalizer and lang == "es" else 0.5
        score_g = dh_g - sw_g["worst_noise_ratio"]
        score_p = dh_p - sw_p["worst_noise_ratio"]
        if score_p > score_g + 0.02:
            return pad_txt, "paddleocr_vl_arbitrated"
    except Exception as exc:
        record_pipeline_error("vlm_arbitration", "paddle_vl_arbitration_failed", exc, level="warn")
    return glm_text, "glm_ocr_q8"


def _fallback_non_autoregressive_ocr(im_rgb: Image.Image, normalizer: SpanishNormalizer) -> tuple[str, str]:
    """Guaranteed loop-free fallback using RapidOCR Latin PP-OCRv5 or Tesseract."""
    from .ocr import get_optional_rapidocr

    rgb = np.array(im_rgb)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    eng = get_optional_rapidocr()
    if eng is not None:
        try:
            out = eng(bgr)
            txts = getattr(out, "txts", None)
            boxes = getattr(out, "boxes", None)
            if txts and boxes is not None:
                items = []
                for t, box in zip(txts, boxes):
                    ys = [float(p[1]) for p in box]
                    xs = [float(p[0]) for p in box]
                    items.append((min(ys), min(xs), str(t).strip()))
                items.sort(key=lambda x: (round(x[0] / 22.0), x[1]))
                joined = "\n".join(x[2] for x in items if x[2])
                if joined.strip():
                    return joined, "rapidocr_fallback"
        except Exception as exc:
            record_pipeline_error("vlm_ocr", "rapidocr_fallback_failed", exc, level="warn")
    try:
        import pytesseract

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        install_silent_pytesseract()
        txt = pytesseract.image_to_string(gray, lang="spa", config="--oem 1 --psm 3")
        return txt.strip(), "tesseract_fallback"
    except Exception as exc:
        record_pipeline_error("vlm_ocr", "tesseract_fallback_failed", exc, level="error")
        return "", "fallback_empty"


def _strip_running_header_and_folio(
    lines: list[str],
    repeated_header_norms: set[str],
) -> tuple[list[str], int | None]:
    body = list(lines)
    folio: int | None = None
    removed = 0
    while body and removed < 3:
        head = body[0].strip()
        if not head:
            body.pop(0)
            continue
        if re.fullmatch(r"\d{1,4}", head):
            if folio is None:
                folio = int(head)
            body.pop(0)
            removed += 1
            continue
        if re.fullmatch(r"[ivxlcdmIVXLCDM]{1,6}", head) and len(head) <= 5:
            body.pop(0)
            removed += 1
            continue
        # Same-line "<folio> <running header>" or "<running header> <folio>" (common in GLM-OCR)
        m_fh = re.match(r"^(\d{1,4}|[ivxlcdmIVXLCDM]{1,6})\s+(.{4,80})$", head)
        if m_fh:
            rh_cand = re.sub(r"\s+", " ", re.sub(r"[^a-záéíóúüñ\s]+", " ", m_fh.group(2).lower())).strip()
            if rh_cand in repeated_header_norms:
                if m_fh.group(1).isdigit() and folio is None:
                    folio = int(m_fh.group(1))
                body.pop(0)
                removed += 1
                continue
        m_hf = re.match(r"^(.{4,80}?)\s+(\d{1,4})$", head)
        if m_hf:
            rh_cand = re.sub(r"\s+", " ", re.sub(r"[^a-záéíóúüñ\s]+", " ", m_hf.group(1).lower())).strip()
            if rh_cand in repeated_header_norms:
                if folio is None:
                    folio = int(m_hf.group(2))
                body.pop(0)
                removed += 1
                continue
        head_norm = re.sub(r"\s+", " ", re.sub(r"[^a-záéíóúüñ\s]+", " ", head.lower())).strip()
        if head_norm in repeated_header_norms and len(head) <= 85:
            body.pop(0)
            removed += 1
            continue
        # Strip repeated running header accidentally glued ahead of body text on the same line
        stripped_inline = False
        for rh in repeated_header_norms:
            if len(rh) >= 12 and head_norm.startswith(rh + " ") and len(head) > len(rh) + 12:
                n_rh_words = len(rh.split())
                parts = head.split()
                if len(parts) > n_rh_words:
                    body[0] = " ".join(parts[n_rh_words:]).strip()
                    stripped_inline = True
                    break
        if stripped_inline:
            removed += 1
            continue
        # Title-Case header immediately followed by standalone folio number
        if (
            len(body) >= 2
            and re.fullmatch(r"\d{1,4}", body[1].strip())
            and len(head) <= 65
            and not head.endswith((".", ",", ";", ":"))
        ):
            folio = int(body[1].strip())
            body.pop(0)
            body.pop(0)
            removed += 2
            continue
        break
    return body, folio


def _is_vlm_chapter_heading(block: str) -> tuple[bool, str]:
    t = re.sub(r"\s+", " ", block).strip()
    if not t or len(t) > 160:
        return False, ""
    if re.fullmatch(r"(?:Prefacio|Pr[oó]logo|Presentaci[oó]n|Introducci[oó]n|Anexo|Ap[eé]ndice|Ep[ií]logo|Bibliograf[ií]a(?:\s+y\s+fuentes(?:\s+de\s+consulta)?)?)", t, re.I):
        return True, t
    m_cap = re.match(r"^(CAP[IÍ]TULO\s+(?:PRIMERO|[IVXLCDM]+|\d+))\.?\s*(.*)$", t, re.I)
    if m_cap:
        return True, t
    m_rom = re.match(r"^([IVXLCDM]{1,4})\.?\s+([A-ZÁÉÍÓÚÜÑ].{4,130})$", t)
    if m_rom and len(t) <= 140 and not t.endswith((".", ",", ";")):
        return True, t
    return False, ""


_BIB_NOTE_RE = re.compile(
    r"(?:p\.|pp\.|op\.\s*cit\.|ib[ií]d|consultado|https?://|La\s+Jornada|Proceso|Planeta|Siglo\s+XXI|"
    r"México|enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre|\b(?:19|20)\d{2}\b)",
    re.I,
)


def _split_inline_merged_notes(lbl: str, text: str) -> list[tuple[str, str]]:
    """Split footnotes merged on one line (e.g., '...p. 302. 86 Por su carácter...')."""
    base_num = int(lbl) if lbl.isdigit() else 0
    parts = re.split(r"(?<=[.;])\s+(?=\d{1,3}\s+[A-ZÁÉÍÓÚÑ\"“«(\[])", text)
    if len(parts) <= 1:
        return [(lbl, text.strip())]
    out: list[tuple[str, str]] = [(lbl, parts[0].strip())]
    for chunk in parts[1:]:
        m = re.match(r"^(\d{1,3})\s+(.+)$", chunk.strip(), re.S)
        if m and base_num and base_num < int(m.group(1)) <= base_num + 5:
            base_num = int(m.group(1))
            out.append((m.group(1), m.group(2).strip()))
        else:
            prev_l, prev_t = out[-1]
            out[-1] = (prev_l, f"{prev_t} {chunk.strip()}")
    return out


def split_vlm_body_and_footnotes(blocks: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Separate body paragraphs from trailing footnotes (superscript or GLM-OCR plain ASCII)."""
    body = list(blocks)
    fns_rev: list[tuple[str, str]] = []

    while body:
        blk = body[-1].strip()
        if not blk:
            body.pop()
            continue
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines:
            body.pop()
            continue

        # 1. Unicode superscript-led footnote block
        if re.match(r"^[⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3}\s+", lines[0]):
            cur_fns: list[tuple[str, str]] = []
            for ln in lines:
                m_sup = re.match(r"^([⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3})\s+(.+)$", ln)
                if m_sup:
                    cur_fns.extend(_split_inline_merged_notes(m_sup.group(1).translate(_SUP_TO_ASCII), m_sup.group(2).strip()))
                elif cur_fns:
                    pl, pt = cur_fns[-1]
                    cur_fns[-1] = (pl, f"{pt} {ln}")
            if cur_fns:
                body.pop()
                fns_rev.extend(reversed(cur_fns))
                continue

        # 2. Plain ASCII footnote block emitted by GLM-OCR (supports single-newline multi-note blocks)
        parsed: list[tuple[str, str]] = []
        valid_tail = True
        for ln in lines:
            m_asc = re.match(r"^(\d{1,3})\s+([A-ZÁÉÍÓÚÑ\"“«(\[][^\n]{6,})$", ln)
            if m_asc:
                num = int(m_asc.group(1))
                rest = m_asc.group(2).strip()
                if not (1 <= num <= 250) or re.match(r"^(?:de|en|del|al|por|para|años|días|meses|horas|personas|millones|ciento)\b", rest, re.I):
                    if parsed:
                        pl, pt = parsed[-1]
                        parsed[-1] = (pl, f"{pt} {ln}")
                        continue
                    valid_tail = False
                    break
                parsed.extend(_split_inline_merged_notes(str(num), rest))
            elif parsed:
                pl, pt = parsed[-1]
                parsed[-1] = (pl, f"{pt} {ln}")
            else:
                valid_tail = False
                break

        if valid_tail and parsed and body[:-1]:
            earlier = "\n".join(body[:-1])
            any_supported = False
            for lbl, ftxt in parsed:
                inline_pat = re.compile(rf"(?:[.,;:!?\"”»’)\]]|[⁰¹²³⁴⁵⁶⁷⁸⁹])\s*(?:\[{re.escape(lbl)}\]|{re.escape(lbl)})(?![\d.,/%])")
                if _BIB_NOTE_RE.search(ftxt) or inline_pat.search(earlier):
                    any_supported = True
                    break
            if any_supported:
                body.pop()
                fns_rev.extend(reversed(parsed))
                continue
        break

    fns_rev.reverse()
    return body, fns_rev


def _render_para_with_sup_links(
    text: str,
    pno: int,
    fn_labels: set[str],
    linked: set[tuple[int, str]],
) -> str:
    if not fn_labels:
        return _esc(text)
    spans: list[tuple[int, int, str]] = []
    matched_lbls: set[str] = set()

    # 1. Unicode superscript callouts
    for m in re.finditer(r"([⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3})", text):
        lbl = m.group(1).translate(_SUP_TO_ASCII)
        if lbl in fn_labels and (pno, lbl) not in linked and lbl not in matched_lbls:
            spans.append((m.start(), m.end(), lbl))
            matched_lbls.add(lbl)

    # 2. Plain ASCII / bracketed callouts from GLM-OCR (e.g. 'confusión.21', 'gobierno". 35', 'indígenas”.[57]')
    if len(matched_lbls) < len(fn_labels):
        for lbl in sorted(fn_labels, key=lambda s: int(s)):
            if (pno, lbl) in linked or lbl in matched_lbls:
                continue
            pat_br = re.compile(rf"\[{re.escape(lbl)}\]")
            mb = pat_br.search(text)
            if mb and not any(not (mb.end() <= a or mb.start() >= b) for a, b, _ in spans):
                spans.append((mb.start(), mb.end(), lbl))
                matched_lbls.add(lbl)
                continue
            pat = re.compile(rf"(?<=[.,;:!?\"”»’)\]])(\s{{0,2}})({re.escape(lbl)})(?=$|[\s.,;:!?\"”»’)\]])")
            for m in pat.finditer(text):
                st, en = m.start(2), m.end(2)
                if any(not (en <= a or st >= b) for a, b, _ in spans):
                    continue
                if re.match(r"^\d", text[en : en + 4]):
                    continue
                spans.append((st, en, lbl))
                matched_lbls.add(lbl)
                break

    if not spans:
        return _esc(text)
    spans.sort(key=lambda x: x[0])
    out: list[str] = []
    pos = 0
    for st, en, lbl in spans:
        out.append(_esc(text[pos:st]))
        out.append(
            f'<a class="noteref" id="fnref-{pno}-{_esc(lbl)}" epub:type="noteref" '
            f'href="#fn-{pno}-{_esc(lbl)}"><sup>{_esc(lbl)}</sup></a>'
        )
        linked.add((pno, lbl))
        pos = en
    out.append(_esc(text[pos:]))
    return "".join(out)


def convert_images_with_vlm_to_epub(
    folder_path: Path,
    out_epub: Path,
    work_dir: Path,
    *,
    images: list[Path] | None = None,
    use_cache: bool = True,
    force_portrait: bool = True,
    skip_blank_pages: bool = True,
    no_covers: bool = False,
    dpi: int = 240,
    epubcheck_jar: Path | None = None,
    toolset_dir: Path | None = None,
    redact_paths: bool = True,
    recursive: bool = False,
    vlm_engine: str = "auto",
) -> dict[str, Any]:
    """Convert a folder of photographed/scanned book pages using local GLM-OCR (default) or PaddleOCR-VL-1.6."""
    from .image_folder import assemble_images_to_pdf, discover_images

    t0 = time.time()
    folder_path = Path(folder_path)
    out_epub = Path(out_epub)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_epub.parent.mkdir(parents=True, exist_ok=True)
    log_tok = set_active_error_log_dir(work_dir / "logs")
    try:
        return _convert_images_with_vlm_impl(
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
            vlm_engine=vlm_engine,
            t0=t0,
        )
    finally:
        reset_active_error_log_dir(log_tok)


def _convert_images_with_vlm_impl(
    folder_path: Path,
    out_epub: Path,
    work_dir: Path,
    *,
    images: list[Path] | None = None,
    use_cache: bool = True,
    force_portrait: bool = True,
    skip_blank_pages: bool = True,
    no_covers: bool = False,
    dpi: int = 240,
    epubcheck_jar: Path | None = None,
    toolset_dir: Path | None = None,
    redact_paths: bool = True,
    recursive: bool = False,
    vlm_engine: str = "auto",
    t0: float = 0.0,
) -> dict[str, Any]:
    from .image_folder import assemble_images_to_pdf, discover_images

    img_list = images if images is not None else discover_images(folder_path, recursive=recursive)
    if not img_list:
        raise ValueError(f"No supported images found in {folder_path.name}")

    req_eng = (vlm_engine or "auto").strip().lower()
    if req_eng in ("auto", "vlm"):
        eff_eng = resolve_default_vlm_engine(toolset_dir) or "glm-ocr"
    else:
        eff_eng = req_eng
    assets_paths = locate_vlm_assets(eff_eng, toolset_dir)
    needed_keys = ("llama_server", "model", "mmproj", "chat_template") if eff_eng == "paddle-vl" else ("llama_server", "model", "mmproj")
    if not all(assets_paths.get(k) is not None for k in needed_keys):
        raise FileNotFoundError(
            f"{eff_eng} assets missing from toolset. Download them in Tab 3 (Toolset & Models) or use --ocr-engine classic."
        )
    eng_label = "GLM-OCR-Q8_0" if eff_eng == "glm-ocr" else "PaddleOCR-VL-1.6"
    eng_tag = "glm_ocr_q8" if eff_eng == "glm-ocr" else "paddleocr_vl_1.6"

    normalizer = SpanishNormalizer(enable_symspell=True)
    print(f"\n=== pdf2epub-local ({eng_label}): {folder_path.name} ({len(img_list)} images) ===", flush=True)

    # Filter blanks using lightweight grayscale check (no destructive clipping)
    kept_imgs: list[Path] = []
    blank_names: list[str] = []
    for p in img_list:
        if skip_blank_pages:
            try:
                with Image.open(p) as im:
                    im = ImageOps.exif_transpose(im).convert("L")
                    im.thumbnail((400, 600))
                    arr = np.array(im)
                    if float(np.std(arr)) < 9.0:
                        blank_names.append(p.name)
                        continue
            except Exception as exc:
                record_pipeline_error("vlm_ocr", "blank_check_failed", exc, level="warn", extra={"file": p.name})
        kept_imgs.append(p)
    if not kept_imgs:
        kept_imgs = list(img_list)
        blank_names = []

    # Build lightweight assembled PDF so GUI Compare & Onion Skin tab works seamlessly!
    assembled_pdf = work_dir / f"{folder_path.name}_scans.pdf"
    if (not use_cache) or (not assembled_pdf.is_file()):
        print(f"  [VLM] Building inspection PDF ({len(kept_imgs)} pages)...", flush=True)
        assemble_images_to_pdf(kept_imgs, assembled_pdf, dpi=dpi)

    # Fingerprinted JSONL cache
    cache_jsonl = work_dir / "vlm_cache.jsonl"
    model_file = assets_paths.get("model")
    cur_fp = build_cache_fingerprint(
        engine_name=eff_eng,
        model_version=model_file.name if model_file is not None else eff_eng,
        dpi=dpi,
        preprocessing_flags={
            "force_portrait": bool(force_portrait),
            "skip_blank_pages": bool(skip_blank_pages),
            "max_long_edge": 1600,
        },
        extra={
            "count": len(kept_imgs),
            "names_sha256": hashlib.sha256("\n".join(p.name for p in kept_imgs).encode("utf-8")).hexdigest()[:16],
        },
    )
    cache_ok = validate_or_reset_cache(cache_jsonl, cur_fp, use_cache=use_cache, component="vlm_cache")
    cached = load_jsonl_cache_records(cache_jsonl, "page_idx", component="vlm_cache") if cache_ok else {}

    todo = [i for i in range(1, len(kept_imgs) + 1) if i not in cached]
    recovery_events: list[dict[str, Any]] = []
    if todo:
        print(f"  [VLM] Starting local llama-server ({eng_label}) for {len(todo)}/{len(kept_imgs)} pages...", flush=True)
        with LocalVlmOcrServer(assets_paths, engine=eff_eng, log_path=work_dir / "llama_server.log") as srv:
            with cache_jsonl.open("a", encoding="utf-8") as fh:
                for done_n, pno in enumerate(todo, start=1):
                    src_p = kept_imgs[pno - 1]
                    with Image.open(src_p) as im0:
                        im_rgb = ImageOps.exif_transpose(im0).convert("RGB")
                        if force_portrait and im_rgb.size[0] > im_rgb.size[1]:
                            im_rgb = im_rgb.rotate(-90, expand=True)
                        raw_jpg = _encode_pil_jpeg(im_rgb, max_long_edge=1600, quality=90)
                        txt, dt = srv.ocr_image(raw_jpg, temperature=0.0, repeat_penalty=1.08, max_tokens=1536)
                        txt = unicodedata.normalize("NFKC", normalize_vlm_markup(txt))
                        src_tag = eng_tag
                        is_loop, reason = detect_vlm_repetition_loop(txt, normalizer)
                        if not is_loop and eff_eng == "glm-ocr":
                            from .recovery import detect_sliding_window_corruption

                            sw_v = detect_sliding_window_corruption(txt, normalizer, lang="es")
                            if sw_v["flagged"]:
                                arb_txt, arb_tag = arbitrate_vlm_edge_page(
                                    im_rgb, txt, normalizer, toolset_dir=toolset_dir, lang="es"
                                )
                                if arb_tag != "glm_ocr_q8":
                                    txt = arb_txt
                                    src_tag = arb_tag
                                    recovery_events.append({
                                        "pdf_page": pno,
                                        "zone": "vlm_arbitration",
                                        "reason": f"sliding_window={sw_v['worst_noise_ratio']}",
                                        "winner_recipe": arb_tag,
                                        "after_sample": re.sub(r"\s+", " ", txt)[:120],
                                    })

                        if is_loop:
                            # Attempt 2: gentle illumination flatten + stronger repeat penalty
                            flat_jpg = _gentle_flatten_rgb_to_jpeg(im_rgb, max_long_edge=1600)
                            txt2, dt2 = srv.ocr_image(flat_jpg, temperature=0.15, repeat_penalty=1.22, repeat_last_n=128, max_tokens=1200)
                            txt2 = unicodedata.normalize("NFKC", normalize_vlm_markup(txt2))
                            dt += dt2
                            is_loop2, reason2 = detect_vlm_repetition_loop(txt2, normalizer)
                            if not is_loop2 and txt2.strip():
                                txt = txt2
                                src_tag = f"{eng_tag}_flat_retry"
                                recovery_events.append({
                                    "pdf_page": pno,
                                    "zone": "vlm_page",
                                    "reason": reason,
                                    "winner_recipe": src_tag,
                                    "after_sample": re.sub(r"\s+", " ", txt)[:120],
                                })
                            else:
                                # Attempt 3: non-autoregressive RapidOCR / Tesseract fallback (zero loops!)
                                fb_txt, fb_tag = _fallback_non_autoregressive_ocr(im_rgb, normalizer)
                                if fb_txt.strip():
                                    txt = fb_txt
                                    src_tag = fb_tag
                                recovery_events.append({
                                    "pdf_page": pno,
                                    "zone": "vlm_page",
                                    "reason": f"{reason} -> {reason2}",
                                    "winner_recipe": src_tag,
                                    "after_sample": re.sub(r"\s+", " ", txt)[:120],
                                })

                    rec = {"page_idx": pno, "file": src_p.name, "time_s": round(dt, 2), "source": src_tag, "text": txt}
                    cached[pno] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if done_n % 15 == 0 or done_n == len(todo):
                        fh.flush()
                        print(f"  [VLM] {done_n}/{len(todo)} pages done (last=p.{pno}, src={src_tag}, {dt:.2f}s)", flush=True)

    # Pass 0: detect repeated top running headers across pages (language-agnostic!)
    top_counts: Counter[str] = Counter()
    for pno in sorted(cached):
        lines = [ln.strip() for ln in (cached[pno].get("text") or "").splitlines() if ln.strip()]
        seen_p: set[str] = set()
        for head in lines[:2]:
            nk = re.sub(r"\s+", " ", re.sub(r"[^a-záéíóúüñ\s]+", " ", head.lower())).strip()
            if 4 <= len(nk) <= 180 and nk not in seen_p:
                seen_p.add(nk)
                top_counts[nk] += 1
    repeated_headers = {k for k, v in top_counts.items() if v >= 3}

    # Assemble structured chapters + unique footnote IDs + bidirectional superscript links
    chapters_data: list[dict[str, Any]] = [{"title": "Portadilla / Inicio", "items": [], "fns": [], "pgs": []}]
    seen_ch_norms: set[str] = set()
    total_words = 0
    total_fns = 0
    total_fn_links = 0
    source_counts: Counter[str] = Counter()

    for pno in range(1, len(kept_imgs) + 1):
        rec = cached.get(pno, {})
        source_counts[rec.get("source", "missing")] += 1
        raw_txt = normalize_vlm_markup((rec.get("text") or "").strip())
        if not raw_txt:
            continue
        raw_lines = [l.rstrip() for l in raw_txt.splitlines()]
        clean_lines, folio = _strip_running_header_and_folio(raw_lines, repeated_headers)
        blocks = [b.strip() for b in re.split(r"\n\s*\n+", "\n".join(clean_lines)) if b.strip()]
        body_blks, fns = split_vlm_body_and_footnotes(blocks)
        if not body_blks and not fns:
            continue

        # Detect genuine chapter headings in first 2 blocks of page
        for bi in range(min(2, len(body_blks))):
            is_ch, ch_t = _is_vlm_chapter_heading(body_blks[bi])
            if is_ch:
                # Merge optional standalone Roman numeral `II` + next title block
                if re.fullmatch(r"[IVXLCDM]{1,4}\.?", ch_t) and bi + 1 < len(body_blks) and len(body_blks[bi + 1]) <= 120:
                    ch_t = f"{ch_t.rstrip('.')}. {body_blks.pop(bi + 1).strip()}"
                ch_norm = re.sub(r"[^a-z0-9]+", " ", strip_accents(ch_t.lower())).strip()
                if ch_norm not in seen_ch_norms:
                    if chapters_data[-1]["items"]:
                        chapters_data.append({"title": ch_t, "items": [], "fns": [], "pgs": []})
                    else:
                        chapters_data[-1]["title"] = ch_t
                    seen_ch_norms.add(ch_norm)
                    body_blks.pop(bi)
                    break

        cur = chapters_data[-1]
        if folio is not None:
            cur["pgs"].append(folio)
        fn_labels = {lbl for lbl, _ in fns}
        cur["items"].append(("pb", pno, folio, None, None))
        for b in body_blks:
            b_clean = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", b)
            # Collapse raw TOC dot-leader runs emitted by plain-text VLM transcription
            b_clean = re.sub(r"(?:\.\s*){4,}", " ", b_clean)
            b_clean = re.sub(r"\s+", " ", b_clean).strip()
            total_words += len(b_clean.split())
            cur["items"].append(("p", pno, folio, b_clean, fn_labels))
        for lbl, ftxt in fns:
            cur["fns"].append((pno, lbl, re.sub(r"\s+", " ", ftxt).strip()))
            total_fns += 1

    # Cover image from page 1
    with Image.open(kept_imgs[0]) as im_c:
        im_c = ImageOps.exif_transpose(im_c).convert("RGB")
        if force_portrait and im_c.size[0] > im_c.size[1]:
            im_c = im_c.rotate(-90, expand=True)
        cover_bytes = _encode_pil_jpeg(im_c, max_long_edge=1200, quality=86)
        (work_dir / "cover.jpg").write_bytes(cover_bytes)

    assets = [EpubAsset(id="cover-img", href="images/cover.jpg", media_type="image/jpeg", data=cover_bytes, properties="cover-image")]
    epub_chapters = [
        EpubChapter(id="cover", filename="cover.xhtml", title="Portada", body_html='    <div class="cover-page"><img src="images/cover.jpg" alt="Portada"/></div>')
    ]
    nav_entries: list[tuple[str, str, int]] = [("Portada", "cover.xhtml", 1)]
    page_list: list[tuple[str, str]] = []
    seen_pbs: set[int] = set()

    for ci, ch in enumerate(chapters_data, start=1):
        fname = f"ch_{ci:03d}.xhtml"
        parts = [f"    <h1>{_esc(ch['title'])}</h1>"]
        linked_keys: set[tuple[int, str]] = set()
        pending_pb = ""
        for kind, pno, folio, btxt, fn_labels in ch["items"]:
            if kind == "pb":
                if folio is not None and folio not in seen_pbs:
                    seen_pbs.add(folio)
                    pending_pb = f'<span id="pg_{folio}" epub:type="pagebreak" role="doc-pagebreak" aria-label="Página {folio}"/>'
                    page_list.append((str(folio), f"{fname}#pg_{folio}"))
            else:
                rtxt = _render_para_with_sup_links(btxt, pno, fn_labels, linked_keys)
                parts.append(f"    <p>{pending_pb}{rtxt}</p>")
                pending_pb = ""
        total_fn_links += len(linked_keys)
        if ch["fns"]:
            parts.append('    <section class="footnotes" epub:type="footnotes"><h2>Notas</h2>')
            seen_ids: set[str] = set()
            used_back: set[tuple[int, str]] = set()
            for pno, lbl, ftxt in ch["fns"]:
                base_id = f"fn-{pno}-{lbl}"
                fid = base_id
                dn = 2
                while fid in seen_ids:
                    fid = f"{base_id}-{dn}"
                    dn += 1
                seen_ids.add(fid)
                back = ""
                if (pno, lbl) in linked_keys and (pno, lbl) not in used_back:
                    used_back.add((pno, lbl))
                    back = f' <a class="fn-back" href="#fnref-{pno}-{_esc(lbl)}" aria-label="Volver">↩</a>'
                parts.append(f'      <aside class="footnote" id="{_esc(fid)}" epub:type="footnote"><p><strong>{_esc(lbl)}.</strong> {_esc(ftxt)}{back}</p></aside>')
            parts.append("    </section>")
        epub_chapters.append(EpubChapter(id=f"ch-{ci:03d}", filename=fname, title=ch["title"], body_html="\n".join(parts)))
        nav_entries.append((ch["title"], fname, 1))

    meta = BookMetadata(title=folder_path.name.replace("_", " "), language="es", authors=[])
    epub_info = write_epub3(
        out_epub,
        meta,
        epub_chapters,
        assets,
        nav_entries,
        [("cover", "Portada", "cover.xhtml"), ("bodymatter", "Inicio", "ch_001.xhtml")],
        page_list=page_list,
    )
    ec = validate_epub(out_epub, json_out=out_epub.with_suffix(".epubcheck.json"), jar_path=epubcheck_jar)

    try:
        from .recovery import audit_epub_text_quality

        text_audit = audit_epub_text_quality(out_epub, normalizer, max_items=100)
    except Exception as exc:
        text_audit = {"ok": False, "error": str(exc)}

    folder_summary = {
        "source_type": "image_folder",
        "folder_name": folder_path.name,
        "total_images": len(img_list),
        "kept_pages": len(kept_imgs),
        "blank_pages_skipped": len(blank_names),
        "blank_filenames": blank_names,
        "ocr_engine": eff_eng,
        "no_covers": no_covers,
        "assembled_dpi": dpi,
        "effective_mode": "vlm",
    }

    rep: dict[str, Any] = {
        "mode": f"vlm_{eng_tag}",
        "elapsed_s": round(time.time() - t0, 1),
        "epub": {
            "path": out_epub.name if redact_paths else str(out_epub),
            "size_mb": round(out_epub.stat().st_size / (1024 * 1024), 2),
            "chapters": len(epub_chapters) - 1,
            **{k: v for k, v in epub_info.items() if k != "path"},
        },
        "total_body_words": total_words,
        "toc_parsed_count": len(epub_chapters) - 1,
        "toc_links_created": len(epub_chapters) - 1,
        "footnotes_isolated": total_fns,
        "footnote_links_created": total_fn_links,
        "ocr_source_counts": dict(source_counts),
        "recovery_events_count": len(recovery_events),
        "recovery_events": recovery_events[:50],
        "offset_pdf_minus_printed": 0,
        "epubcheck": ec,
        "text_audit": text_audit,
        "image_folder_summary": folder_summary,
        "forensics_summary": {"archetype": "image_folder_vlm", "n_pages": len(kept_imgs)},
    }
    report_path = out_epub.with_suffix(".report.json")
    report_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    (work_dir / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"  [DONE] {out_epub.name} | size={rep['epub']['size_mb']} MB | "
        f"ch={len(epub_chapters) - 1} | fn={total_fn_links}/{total_fns} | "
        f"loops_mitigated={len(recovery_events)} | "
        f"epubcheck ok={ec.get('ok')} (E={ec.get('errors')}, W={ec.get('warnings')}) | {rep['elapsed_s']}s",
        flush=True,
    )
    return rep
