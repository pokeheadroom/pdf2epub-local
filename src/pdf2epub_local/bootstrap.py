"""Optimal local toolset & ONNX model bootstrapper (zero LLM, permissive-only).

Supports multiple ways to obtain every required model/tool:
1. Automatic HTTPS download across **2+ verified official mirror URLs** (domain-allowlisted,
   with failover logging when a primary mirror fails or times out).
2. **Manual local file import** (`import_local_asset`) if the user already has the file
   on disk — validates file extension, format integrity (real ONNX Runtime graph load for
   `.onnx`, JAR/ZIP structure for EPUBCheck, size/checksum for `.traineddata`), and SHA-256.
3. **Structured diagnostic debug log** (`toolset_debug.jsonl`) recording every download
   attempt, mirror failover, rejected/mismatched import, and runtime tool load failure.

Nothing is downloaded silently during CLI conversion or unit tests.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import threading
import urllib.parse
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

ALLOWED_DOWNLOAD_HOSTS = frozenset({
    "www.modelscope.cn",
    "modelscope.cn",
    "huggingface.co",
    "github.com",
    "raw.githubusercontent.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "cdn.jsdelivr.net",
    "fastly.jsdelivr.net",
    "gcore.jsdelivr.net",
})

# Official CDN redirect suffixes used by ModelScope, Hugging Face Xet/LFS, and GitHub Releases
ALLOWED_DOWNLOAD_SUFFIXES = (
    ".modelscope.cn",
    ".hf.co",
    ".huggingface.co",
    ".githubusercontent.com",
)


def _is_allowed_host(host: str) -> bool:
    h = host.lower().rstrip(".")
    return h in ALLOWED_DOWNLOAD_HOSTS or any(h.endswith(sfx) for sfx in ALLOWED_DOWNLOAD_SUFFIXES)

_LOG_LOCK = threading.Lock()


@dataclass(frozen=True)
class ToolsetSource:
    label: str
    url: str
    verify_pinned_hash: bool = True
    note: str = ""


@dataclass(frozen=True)
class ToolsetAsset:
    asset_id: str
    label: str
    category: str  # "onnx_layout" | "onnx_ocr" | "tessdata" | "epubcheck"
    filename: str
    rel_dest: str  # relative path inside toolset_dir
    sources: tuple[ToolsetSource, ...]
    license: str
    size_mb: float
    sha256: str = ""  # primary pinned SHA-256
    extract_zip: bool = False
    description: str = ""
    accepted_exts: tuple[str, ...] = ()
    optional: bool = False

    @property
    def url(self) -> str:
        return self.sources[0].url if self.sources else ""


ASSET_MANIFEST: tuple[ToolsetAsset, ...] = (
    ToolsetAsset(
        asset_id="pp_doc_layoutv3",
        label="PP-DocLayoutV3 (ONNX)",
        category="onnx_layout",
        filename="pp_doc_layoutv3.onnx",
        rel_dest="models/pp_doc_layoutv3.onnx",
        sources=(
            ToolsetSource(
                label="ModelScope (RapidAI v1.2.0)",
                url="https://www.modelscope.cn/models/RapidAI/RapidLayout/resolve/v1.2.0/onnx/pp_doc_layout/pp_doc_layoutv3.onnx",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="ModelScope API v1 (RapidAI v1.2.0)",
                url="https://www.modelscope.cn/api/v1/models/RapidAI/RapidLayout/repo?Revision=v1.2.0&FilePath=onnx/pp_doc_layout/pp_doc_layoutv3.onnx",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Hugging Face (PaddlePaddle official)",
                url="https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_onnx/resolve/main/inference.onnx",
                verify_pinned_hash=False,
                note="Official PaddlePaddle ONNX export; verified via ONNX Runtime graph load.",
            ),
            ToolsetSource(
                label="ModelScope (PaddlePaddle official)",
                url="https://www.modelscope.cn/models/PaddlePaddle/PP-DocLayoutV3_onnx/resolve/master/inference.onnx",
                verify_pinned_hash=False,
                note="Official PaddlePaddle ONNX mirror; verified via ONNX Runtime graph load.",
            ),
            ToolsetSource(
                label="ModelScope (RapidAI master)",
                url="https://www.modelscope.cn/models/RapidAI/RapidLayout/resolve/master/onnx/pp_doc_layout/pp_doc_layoutv3.onnx",
                verify_pinned_hash=True,
            ),
        ),
        license="Apache-2.0",
        size_mb=124.5,
        sha256="250dbad1dfb9e4983fab75e1bf5085cd56ec3f41d5c7d0f8623ec74856e7aa67",
        accepted_exts=(".onnx",),
        description="Figure/photo/caption segmentation for hybrid illustrated books.",
    ),
    ToolsetAsset(
        asset_id="pp_ocrv6_det_small",
        label="PP-OCRv6 Det Small (ONNX)",
        category="onnx_ocr",
        filename="PP-OCRv6_det_small.onnx",
        rel_dest="models/PP-OCRv6_det_small.onnx",
        sources=(
            ToolsetSource(
                label="ModelScope (RapidAI v3.10.0)",
                url="https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="ModelScope API v1 (RapidAI v3.10.0)",
                url="https://www.modelscope.cn/api/v1/models/RapidAI/RapidOCR/repo?Revision=v3.10.0&FilePath=onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Hugging Face (PaddlePaddle official)",
                url="https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/main/inference.onnx",
                verify_pinned_hash=False,
                note="Official PaddlePaddle ONNX export (Apache-2.0); verified via ONNX Runtime graph load.",
            ),
            ToolsetSource(
                label="ModelScope (PaddlePaddle official)",
                url="https://www.modelscope.cn/models/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/master/inference.onnx",
                verify_pinned_hash=False,
                note="Official PaddlePaddle ONNX mirror; verified via ONNX Runtime graph load.",
            ),
            ToolsetSource(
                label="ModelScope (RapidAI master)",
                url="https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/master/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx",
                verify_pinned_hash=True,
            ),
        ),
        license="Apache-2.0",
        size_mb=9.5,
        sha256="090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
        accepted_exts=(".onnx",),
        description="Text detector for Stage-2 RapidOCR consensus escalation.",
    ),
    ToolsetAsset(
        asset_id="pp_ocr_cls_mobile",
        label="PP-OCR Angle Cls Mobile (ONNX)",
        category="onnx_ocr",
        filename="ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        rel_dest="models/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        sources=(
            ToolsetSource(
                label="ModelScope (RapidAI v3.10.0)",
                url="https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="ModelScope API v1 (RapidAI v3.10.0)",
                url="https://www.modelscope.cn/api/v1/models/RapidAI/RapidOCR/repo?Revision=v3.10.0&FilePath=onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Hugging Face (SWHL/RapidOCR)",
                url="https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv1/ch_ppocr_mobile_v2.0_cls_infer.onnx",
                verify_pinned_hash=False,
                note="Official RapidOCR author mirror; verified via ONNX Runtime graph load.",
            ),
            ToolsetSource(
                label="ModelScope (RapidAI master)",
                url="https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/master/onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
                verify_pinned_hash=True,
            ),
        ),
        license="Apache-2.0",
        size_mb=0.6,
        sha256="e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
        accepted_exts=(".onnx",),
        description="180-degree line orientation classifier for Stage-2 RapidOCR.",
    ),
    ToolsetAsset(
        asset_id="latin_pp_ocrv5_rec_mobile",
        label="Latin PP-OCRv5 Rec Mobile (ONNX)",
        category="onnx_ocr",
        filename="latin_PP-OCRv5_rec_mobile.onnx",
        rel_dest="models/latin_PP-OCRv5_rec_mobile.onnx",
        sources=(
            ToolsetSource(
                label="ModelScope (RapidAI v3.10.0)",
                url="https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile.onnx",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="ModelScope API v1 (RapidAI v3.10.0)",
                url="https://www.modelscope.cn/api/v1/models/RapidAI/RapidOCR/repo?Revision=v3.10.0&FilePath=onnx/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile.onnx",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Hugging Face (monkt/paddleocr-onnx)",
                url="https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/latin/rec.onnx",
                verify_pinned_hash=False,
                note="Community ONNX export (Apache-2.0); verified via ONNX Runtime graph load.",
            ),
            ToolsetSource(
                label="ModelScope (RapidAI master)",
                url="https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/master/onnx/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile.onnx",
                verify_pinned_hash=True,
            ),
        ),
        license="Apache-2.0",
        size_mb=7.5,
        sha256="b20bd37c168a570f583afbc8cd7925603890efbcdc000a59e22c269d160b5f5a",
        accepted_exts=(".onnx",),
        description="Spanish/Latin diacritic-preserving neural recognizer.",
    ),
    ToolsetAsset(
        asset_id="tessdata_spa",
        label="Tesseract Spanish (tessdata_fast)",
        category="tessdata",
        filename="spa.traineddata",
        rel_dest="tessdata/spa.traineddata",
        sources=(
            ToolsetSource(
                label="GitHub Raw (tessdata_fast)",
                url="https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/spa.traineddata",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="jsDelivr CDN (tessdata_fast)",
                url="https://cdn.jsdelivr.net/gh/tesseract-ocr/tessdata_fast@main/spa.traineddata",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Fastly jsDelivr CDN",
                url="https://fastly.jsdelivr.net/gh/tesseract-ocr/tessdata_fast@main/spa.traineddata",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Gcore jsDelivr CDN",
                url="https://gcore.jsdelivr.net/gh/tesseract-ocr/tessdata_fast@main/spa.traineddata",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="GitHub Direct (tessdata_fast)",
                url="https://github.com/tesseract-ocr/tessdata_fast/raw/main/spa.traineddata",
                verify_pinned_hash=True,
            ),
        ),
        license="Apache-2.0",
        size_mb=2.2,
        sha256="6f2e04d02774a18f01bed44b1111f2cd7f3ba7ac9dc4373cd3f898a40ea6b464",
        accepted_exts=(".traineddata",),
        description="Fast Spanish LSTM model for Tesseract 5 OCR.",
    ),
    ToolsetAsset(
        asset_id="tessdata_eng",
        label="Tesseract English (tessdata_fast)",
        category="tessdata",
        filename="eng.traineddata",
        rel_dest="tessdata/eng.traineddata",
        sources=(
            ToolsetSource(
                label="GitHub Raw (tessdata_fast)",
                url="https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="jsDelivr CDN (tessdata_fast)",
                url="https://cdn.jsdelivr.net/gh/tesseract-ocr/tessdata_fast@main/eng.traineddata",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Fastly jsDelivr CDN",
                url="https://fastly.jsdelivr.net/gh/tesseract-ocr/tessdata_fast@main/eng.traineddata",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Gcore jsDelivr CDN",
                url="https://gcore.jsdelivr.net/gh/tesseract-ocr/tessdata_fast@main/eng.traineddata",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="GitHub Direct (tessdata_fast)",
                url="https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata",
                verify_pinned_hash=True,
            ),
        ),
        license="Apache-2.0",
        size_mb=3.9,
        sha256="7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
        accepted_exts=(".traineddata",),
        description="Fast English LSTM model for mixed-language captions/credits.",
    ),
    ToolsetAsset(
        asset_id="tessdata_osd",
        label="Tesseract Orientation/Script (osd)",
        category="tessdata",
        filename="osd.traineddata",
        rel_dest="tessdata/osd.traineddata",
        sources=(
            ToolsetSource(
                label="GitHub Raw (tessdata_fast)",
                url="https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/osd.traineddata",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="jsDelivr CDN (tessdata_fast)",
                url="https://cdn.jsdelivr.net/gh/tesseract-ocr/tessdata_fast@main/osd.traineddata",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Fastly jsDelivr CDN",
                url="https://fastly.jsdelivr.net/gh/tesseract-ocr/tessdata_fast@main/osd.traineddata",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Gcore jsDelivr CDN",
                url="https://gcore.jsdelivr.net/gh/tesseract-ocr/tessdata_fast@main/osd.traineddata",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="GitHub Direct (tessdata_fast)",
                url="https://github.com/tesseract-ocr/tessdata_fast/raw/main/osd.traineddata",
                verify_pinned_hash=True,
            ),
        ),
        license="Apache-2.0",
        size_mb=10.1,
        sha256="9cf5d576fcc47564f11265841e5ca839001e7e6f38ff7f7aacf46d15a96b00ff",
        accepted_exts=(".traineddata",),
        description="Page rotation detection (0/90/180/270 degrees).",
    ),
    ToolsetAsset(
        asset_id="epubcheck_5_4_0",
        label="W3C EPUBCheck v5.4.0",
        category="epubcheck",
        filename="epubcheck-5.4.0.zip",
        rel_dest="epubcheck/epubcheck-5.4.0.zip",
        sources=(
            ToolsetSource(
                label="GitHub Releases (w3c/epubcheck)",
                url="https://github.com/w3c/epubcheck/releases/download/v5.4.0/epubcheck-5.4.0.zip",
                verify_pinned_hash=True,
            ),
        ),
        license="BSD-3-Clause",
        size_mb=31.6,
        sha256="33350c61038e71dfb3d45a76aed04bf5481e6d5500cb780f6e98db8bbd15a28c",
        extract_zip=True,
        accepted_exts=(".zip", ".jar"),
        description="Official W3C EPUB3 validator (download zip or import local .zip / epubcheck.jar).",
    ),
    ToolsetAsset(
        asset_id="glm_ocr_q8_model",
        label="GLM-OCR Q8_0 (GGUF · Default VLM)",
        category="vlm_model",
        filename="GLM-OCR-Q8_0.gguf",
        rel_dest="models/glm_ocr/GLM-OCR-Q8_0.gguf",
        sources=(
            ToolsetSource(
                label="Hugging Face (ggml-org official)",
                url="https://huggingface.co/ggml-org/GLM-OCR-GGUF/resolve/main/GLM-OCR-Q8_0.gguf",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="ModelScope (ggml-org mirror)",
                url="https://www.modelscope.cn/models/ggml-org/GLM-OCR-GGUF/resolve/master/GLM-OCR-Q8_0.gguf",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="ModelScope API v1 (ggml-org)",
                url="https://www.modelscope.cn/api/v1/models/ggml-org/GLM-OCR-GGUF/repo?Revision=master&FilePath=GLM-OCR-Q8_0.gguf",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Hugging Face (direct download)",
                url="https://huggingface.co/ggml-org/GLM-OCR-GGUF/resolve/main/GLM-OCR-Q8_0.gguf?download=true",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Hugging Face (mradermacher GGUF)",
                url="https://huggingface.co/mradermacher/GLM-OCR-GGUF/resolve/main/GLM-OCR.Q8_0.gguf",
                verify_pinned_hash=False,
                note="Alternate community Q8_0 GGUF export; verified via GGUF magic header.",
            ),
        ),
        license="MIT",
        size_mb=906.4,
        sha256="45bc244a6446aff850521dc41f18bc8d7105ad5f0c2c8c28af04e7cc4f4d50b1",
        accepted_exts=(".gguf",),
        optional=True,
        description="Recommended default local Vision-LLM OCR model for photographed or low-readability pages (0% loop rate on 139-page benchmark, clean Spanish/footnotes/URLs).",
    ),
    ToolsetAsset(
        asset_id="glm_ocr_q8_mmproj",
        label="GLM-OCR Q8_0 Vision Projector (mmproj)",
        category="vlm_model",
        filename="mmproj-GLM-OCR-Q8_0.gguf",
        rel_dest="models/glm_ocr/mmproj-GLM-OCR-Q8_0.gguf",
        sources=(
            ToolsetSource(
                label="Hugging Face (ggml-org official)",
                url="https://huggingface.co/ggml-org/GLM-OCR-GGUF/resolve/main/mmproj-GLM-OCR-Q8_0.gguf",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="ModelScope (ggml-org mirror)",
                url="https://www.modelscope.cn/models/ggml-org/GLM-OCR-GGUF/resolve/master/mmproj-GLM-OCR-Q8_0.gguf",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="ModelScope API v1 (ggml-org)",
                url="https://www.modelscope.cn/api/v1/models/ggml-org/GLM-OCR-GGUF/repo?Revision=master&FilePath=mmproj-GLM-OCR-Q8_0.gguf",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Hugging Face (direct download)",
                url="https://huggingface.co/ggml-org/GLM-OCR-GGUF/resolve/main/mmproj-GLM-OCR-Q8_0.gguf?download=true",
                verify_pinned_hash=True,
            ),
        ),
        license="MIT",
        size_mb=462.0,
        sha256="9c4b58e33e316ed142eb5dcb41abec3844d3e6e5dc361ffb782c3fa9d175141f",
        accepted_exts=(".gguf",),
        optional=True,
        description="Matching multimodal vision projector required alongside GLM-OCR Q8_0 (GGUF).",
    ),
    ToolsetAsset(
        asset_id="paddleocr_vl_16_model",
        label="PaddleOCR-VL-1.6 (GGUF · Alternative)",
        category="vlm_model",
        filename="PaddleOCR-VL-1.6-GGUF.gguf",
        rel_dest="models/paddleocr_vl_16/PaddleOCR-VL-1.6-GGUF.gguf",
        sources=(
            ToolsetSource(
                label="Hugging Face (PaddlePaddle official)",
                url="https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/resolve/main/PaddleOCR-VL-1.6-GGUF.gguf",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="ModelScope (PaddlePaddle official)",
                url="https://www.modelscope.cn/models/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/resolve/master/PaddleOCR-VL-1.6-GGUF.gguf",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="ModelScope API v1 (PaddlePaddle)",
                url="https://www.modelscope.cn/api/v1/models/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/repo?Revision=master&FilePath=PaddleOCR-VL-1.6-GGUF.gguf",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Hugging Face (direct download)",
                url="https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/resolve/main/PaddleOCR-VL-1.6-GGUF.gguf?download=true",
                verify_pinned_hash=True,
            ),
        ),
        license="Apache-2.0",
        size_mb=892.4,
        sha256="f3ae46ec885050acf4b3d31944431e1fd90d50664fb09126af4a3c050ba14ee8",
        accepted_exts=(".gguf",),
        optional=True,
        description="Optional alternative Vision-LLM OCR model for photographed book pages (shares the same llama.cpp server).",
    ),
    ToolsetAsset(
        asset_id="paddleocr_vl_16_mmproj",
        label="PaddleOCR-VL-1.6 Vision Projector (mmproj)",
        category="vlm_model",
        filename="PaddleOCR-VL-1.6-GGUF-mmproj.gguf",
        rel_dest="models/paddleocr_vl_16/PaddleOCR-VL-1.6-GGUF-mmproj.gguf",
        sources=(
            ToolsetSource(
                label="Hugging Face (PaddlePaddle official)",
                url="https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/resolve/main/PaddleOCR-VL-1.6-GGUF-mmproj.gguf",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="ModelScope (PaddlePaddle official)",
                url="https://www.modelscope.cn/models/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/resolve/master/PaddleOCR-VL-1.6-GGUF-mmproj.gguf",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="ModelScope API v1 (PaddlePaddle)",
                url="https://www.modelscope.cn/api/v1/models/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/repo?Revision=master&FilePath=PaddleOCR-VL-1.6-GGUF-mmproj.gguf",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Hugging Face (direct download)",
                url="https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/resolve/main/PaddleOCR-VL-1.6-GGUF-mmproj.gguf?download=true",
                verify_pinned_hash=True,
            ),
        ),
        license="Apache-2.0",
        size_mb=840.9,
        sha256="204d757d7610d9b3faab10d506d69e5b244e32bf765e2bab2d0167e65e0a058a",
        accepted_exts=(".gguf",),
        optional=True,
        description="Matching multimodal vision projector required alongside PaddleOCR-VL-1.6 (GGUF).",
    ),
    ToolsetAsset(
        asset_id="paddleocr_vl_16_template",
        label="PaddleOCR-VL-1.6 Chat Template",
        category="vlm_model",
        filename="chat_template.jinja",
        rel_dest="models/paddleocr_vl_16/chat_template.jinja",
        sources=(
            ToolsetSource(
                label="Hugging Face (PaddlePaddle official)",
                url="https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/resolve/main/chat_template.jinja",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="ModelScope (PaddlePaddle official)",
                url="https://www.modelscope.cn/models/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/resolve/master/chat_template.jinja",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="ModelScope API v1 (PaddlePaddle)",
                url="https://www.modelscope.cn/api/v1/models/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/repo?Revision=master&FilePath=chat_template.jinja",
                verify_pinned_hash=True,
            ),
            ToolsetSource(
                label="Hugging Face (direct download)",
                url="https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/resolve/main/chat_template.jinja?download=true",
                verify_pinned_hash=True,
            ),
        ),
        license="Apache-2.0",
        size_mb=0.01,
        sha256="1369e43952c7a84e834be95732d65111e96cbefe30aa32a4826eca344f5ef939",
        accepted_exts=(".jinja",),
        optional=True,
        description="Required prompt template for llama-server --jinja with PaddleOCR-VL-1.6.",
    ),
    ToolsetAsset(
        asset_id="llama_server_cuda",
        label="llama.cpp Server (Windows CUDA 12.4)",
        category="vlm_runtime",
        filename="llama-b13642-bin-win-cuda-12.4-x64.zip",
        rel_dest="llama-cuda/llama-b13642-bin-win-cuda-12.4-x64.zip",
        sources=(
            ToolsetSource(
                label="GitHub Releases (ggml-org/llama.cpp b13642)",
                url="https://github.com/ggml-org/llama.cpp/releases/download/b13642/llama-b13642-bin-win-cuda-12.4-x64.zip",
                verify_pinned_hash=True,
            ),
        ),
        license="MIT",
        size_mb=390.8,
        sha256="0bd93a63cb6f7bdaf1e2d30bccce1588f92619a384e9ae48468dfacf44ab8087",
        extract_zip=True,
        accepted_exts=(".zip",),
        optional=True,
        description="Optional local NVIDIA GPU runtime for PaddleOCR-VL-1.6 (pair with CUDA runtime zip below).",
    ),
    ToolsetAsset(
        asset_id="llama_cudart_cuda",
        label="llama.cpp CUDA 12.4 Runtime DLLs",
        category="vlm_runtime",
        filename="cudart-llama-bin-win-cuda-12.4-x64.zip",
        rel_dest="llama-cuda/cudart-llama-bin-win-cuda-12.4-x64.zip",
        sources=(
            ToolsetSource(
                label="GitHub Releases (ggml-org/llama.cpp b13642)",
                url="https://github.com/ggml-org/llama.cpp/releases/download/b13642/cudart-llama-bin-win-cuda-12.4-x64.zip",
                verify_pinned_hash=True,
            ),
        ),
        license="NVIDIA Redistributable",
        size_mb=373.3,
        sha256="8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
        extract_zip=True,
        accepted_exts=(".zip",),
        optional=True,
        description="CUDA 12.4 runtime DLLs extracted alongside llama.cpp CUDA server.",
    ),
    ToolsetAsset(
        asset_id="llama_server_vulkan",
        label="llama.cpp Server (Windows Vulkan x64)",
        category="vlm_runtime",
        filename="llama-b13642-bin-win-vulkan-x64.zip",
        rel_dest="llama-vulkan/llama-b13642-bin-win-vulkan-x64.zip",
        sources=(
            ToolsetSource(
                label="GitHub Releases (ggml-org/llama.cpp b13642)",
                url="https://github.com/ggml-org/llama.cpp/releases/download/b13642/llama-b13642-bin-win-vulkan-x64.zip",
                verify_pinned_hash=True,
            ),
        ),
        license="MIT",
        size_mb=29.7,
        sha256="bc28e0f0d391e16449a807cea6ff3ab49b036aaab85c621f5e629d81a30db3b8",
        extract_zip=True,
        accepted_exts=(".zip",),
        optional=True,
        description="Lightweight Vulkan GPU runtime alternative for AMD/Intel/NVIDIA GPUs (29.7 MB).",
    ),
)

EXTERNAL_TOOLS: tuple[dict[str, str], ...] = (
    {
        "id": "tesseract",
        "label": "Tesseract OCR 5",
        "license": "Apache-2.0",
        "url": "https://github.com/UB-Mannheim/tesseract/wiki",
        "note": "Install system binary on PATH (Windows installer or OS package manager).",
    },
    {
        "id": "java",
        "label": "Java Runtime (JRE 17+)",
        "license": "GPL-2.0+CE",
        "url": "https://adoptium.net/",
        "note": "Optional — required only to run W3C EPUBCheck validation.",
    },
)


def get_default_toolset_dir() -> Path:
    """Resolve portable-first toolset directory without hardcoded machine paths."""
    env_dir = os.environ.get("PDF2EPUB_TOOLSET_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        portable_dir = exe_dir / "toolset"
        if portable_dir.exists() or (exe_dir / ".portable").exists():
            return portable_dir
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "pdf2epub-local" / "toolset"
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg) / "pdf2epub-local" / "toolset"


def get_toolset_log_path(toolset_dir: Path | None = None) -> Path:
    td = toolset_dir or get_default_toolset_dir()
    return td / "toolset_debug.jsonl"


def _basename_safe(val: str) -> str:
    return val.replace("\\", "/").rsplit("/", 1)[-1] if ("/" in val or "\\" in val) else val


def record_tool_event(
    component: str,
    level: str,
    action: str,
    detail: str,
    *,
    toolset_dir: Path | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append a structured diagnostic event to `toolset_debug.jsonl` for troubleshooting."""
    entry: dict[str, Any] = {
        "ts": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "component": component,
        "level": level.lower(),
        "action": action,
        "detail": detail,
    }
    if extra:
        entry["extra"] = extra
    try:
        log_path = get_toolset_log_path(toolset_dir)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with _LOG_LOCK:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass
    return entry


def read_tool_events(toolset_dir: Path | None = None, limit: int = 120) -> list[dict[str, Any]]:
    log_path = get_toolset_log_path(toolset_dir)
    if not log_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for ln in lines[-max(1, limit):]:
            if not ln.strip():
                continue
            try:
                out.append(json.loads(ln))
            except Exception:
                continue
    except Exception:
        return []
    return out


def clear_tool_events(toolset_dir: Path | None = None) -> None:
    log_path = get_toolset_log_path(toolset_dir)
    try:
        with _LOG_LOCK:
            if log_path.is_file():
                log_path.unlink()
    except Exception:
        pass


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_onnx_loadable(path: Path) -> tuple[bool, str]:
    """Validate that an `.onnx` file parses and loads cleanly in ONNX Runtime."""
    try:
        import onnxruntime as ort  # type: ignore

        so = ort.SessionOptions()
        so.log_severity_level = 4
        so.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        ins = [i.name for i in sess.get_inputs()]
        outs = [o.name for o in sess.get_outputs()]
        if not ins or not outs:
            return False, "ONNX graph has empty inputs or outputs"
        return True, f"ORT graph OK (inputs={len(ins)}, outputs={len(outs)})"
    except ImportError:
        # Fallback header sanity when onnxruntime extra isn't installed yet
        raw = path.read_bytes()[:4] if path.stat().st_size >= 4 else b""
        if len(raw) < 4 or path.stat().st_size < 100_000:
            return False, f"File too small ({path.stat().st_size} bytes) to be a valid ONNX model"
        return True, "ONNX Runtime not installed; basic size check passed"
    except Exception as exc:
        return False, f"ONNX Runtime failed to load model: {exc}"


def _verify_epubcheck_jar(path: Path) -> tuple[bool, str]:
    if not zipfile.is_zipfile(path):
        return False, "File is not a valid JAR/ZIP archive"
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            has_manifest = "META-INF/MANIFEST.MF" in names
            has_epubcheck_cls = any("epubcheck" in n.lower() for n in names)
            if not has_manifest or not has_epubcheck_cls:
                return False, "Archive does not appear to contain EPUBCheck classes/manifest"
            bad = zf.testzip()
            if bad is not None:
                return False, f"Corrupt JAR entry: {bad}"
        return True, "EPUBCheck JAR integrity OK"
    except Exception as exc:
        return False, f"Failed to inspect JAR: {exc}"


def _verify_epubcheck_zip(path: Path) -> tuple[bool, str]:
    if not zipfile.is_zipfile(path):
        return False, "File is not a valid ZIP archive"
    try:
        with zipfile.ZipFile(path, "r") as zf:
            if not any(n.lower().endswith("epubcheck.jar") for n in zf.namelist()):
                return False, "ZIP archive does not contain epubcheck.jar"
            bad = zf.testzip()
            if bad is not None:
                return False, f"Corrupt ZIP entry: {bad}"
        return True, "EPUBCheck ZIP archive OK"
    except Exception as exc:
        return False, f"Failed to inspect ZIP: {exc}"


def _verify_traineddata(path: Path) -> tuple[bool, str]:
    sz = path.stat().st_size
    if sz < 500_000:
        return False, f"File too small ({sz} bytes) to be a valid Tesseract .traineddata model"
    return True, f"Size OK ({round(sz / (1024 * 1024), 2)} MB)"


def validate_asset_file(
    asset: ToolsetAsset,
    path: Path,
    *,
    require_pinned_hash: bool = True,
) -> tuple[bool, str, str]:
    """Validate format, integrity, and optional pinned SHA-256 of a candidate file.

    Returns `(ok, detail_message, sha256_hex)`.
    """
    if not path.is_file():
        return False, f"File not found: {_basename_safe(str(path))}", ""
    sz = path.stat().st_size
    if sz == 0:
        return False, "File is empty (0 bytes)", ""
    ext = path.suffix.lower()
    if asset.accepted_exts and ext not in asset.accepted_exts:
        return False, f"Unexpected extension '{ext}' (expected {', '.join(asset.accepted_exts)})", ""

    digest = compute_sha256(path)
    hash_match = bool(asset.sha256 and digest.lower() == asset.sha256.lower())

    if asset.category in ("onnx_layout", "onnx_ocr"):
        ok_fmt, fmt_msg = _verify_onnx_loadable(path)
    elif asset.category == "tessdata":
        ok_fmt, fmt_msg = _verify_traineddata(path)
    elif asset.category == "epubcheck":
        ok_fmt, fmt_msg = _verify_epubcheck_jar(path) if ext == ".jar" else _verify_epubcheck_zip(path)
    elif asset.category == "vlm_model" and ext == ".gguf":
        with path.open("rb") as fh:
            hdr = fh.read(4)
        ok_fmt = hdr == b"GGUF"
        fmt_msg = "GGUF header OK" if ok_fmt else "File does not start with GGUF magic header"
    elif asset.category == "vlm_runtime" and ext == ".zip":
        if not zipfile.is_zipfile(path):
            ok_fmt, fmt_msg = False, "File is not a valid ZIP archive"
        else:
            with zipfile.ZipFile(path, "r") as zf:
                bad = zf.testzip()
            ok_fmt = bad is None
            fmt_msg = "llama.cpp ZIP archive OK" if ok_fmt else f"Corrupt ZIP entry: {bad}"
    else:
        ok_fmt, fmt_msg = True, "File present"

    if not ok_fmt:
        return False, fmt_msg, digest
    if require_pinned_hash and asset.sha256 and not hash_match:
        return (
            False,
            f"SHA-256 mismatch (expected {asset.sha256[:12]}..., got {digest[:12]}...). {fmt_msg}",
            digest,
        )
    if asset.sha256 and not hash_match:
        return True, f"Accepted alternate export (hash {digest[:12]}... != pinned {asset.sha256[:12]}...); {fmt_msg}", digest
    return True, f"Verified (sha256={digest[:12]}...); {fmt_msg}", digest


def _find_installed_package_onnx(pkg_name: str, filename: str) -> Path | None:
    try:
        spec = importlib.util.find_spec(pkg_name)
        if spec and spec.origin:
            root = Path(spec.origin).parent
            for p in root.rglob(filename):
                if p.is_file():
                    return p
    except Exception:
        return None
    return None


def _find_system_tessdata(filename: str) -> Path | None:
    candidates: list[Path] = []
    env_td = os.environ.get("TESSDATA_PREFIX", "").strip()
    if env_td:
        candidates.append(Path(env_td) / filename)
    tess_exe = shutil.which("tesseract")
    if tess_exe:
        tdir = Path(tess_exe).resolve().parent
        candidates.extend([tdir / "tessdata" / filename, tdir.parent / "share" / "tesseract-ocr" / "5" / "tessdata" / filename])
    if sys.platform == "win32":
        candidates.append(Path("C:/Program Files/Tesseract-OCR/tessdata") / filename)
    for c in candidates:
        if c.is_file():
            return c
    return None


def _find_epubcheck_jar(toolset_dir: Path) -> Path | None:
    env_jar = os.environ.get("EPUBCHECK_JAR", "").strip()
    if env_jar and Path(env_jar).is_file():
        return Path(env_jar)
    ep_dir = toolset_dir / "epubcheck"
    if ep_dir.exists():
        for p in ep_dir.rglob("epubcheck.jar"):
            if p.is_file():
                return p
    return None


def find_local_model_path(filename: str, pkg_fallback: str | None = None, toolset_dir: Path | None = None) -> Path | None:
    """Locate an ONNX model in the managed toolset directory first, then optional package cache."""
    td = toolset_dir or get_default_toolset_dir()
    managed = td / "models" / filename
    if managed.is_file():
        return managed
    if pkg_fallback:
        return _find_installed_package_onnx(pkg_fallback, filename)
    return None


def resolve_asset_path(asset: ToolsetAsset, toolset_dir: Path) -> tuple[Path | None, str]:
    """Return `(found_path, source_label)` for an asset across managed and system locations."""
    if asset.category == "epubcheck":
        jar = _find_epubcheck_jar(toolset_dir)
        if jar is not None:
            src = "toolset" if toolset_dir in jar.parents else "env"
            return jar, src
        cli = shutil.which("epubcheck")
        return (Path(cli), "system") if cli else (None, "missing")
    if asset.category == "vlm_runtime":
        exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
        if asset.asset_id == "llama_cudart_cuda":
            for sub in ("llama-cuda", "llama"):
                ldir = toolset_dir / sub
                if ldir.exists():
                    for p in ldir.rglob("cudart64*.dll"):
                        if p.is_file():
                            return p, "toolset"
        elif asset.asset_id == "llama_server_cuda":
            for sub in ("llama-cuda", "llama"):
                ldir = toolset_dir / sub
                if ldir.exists():
                    has_cuda = any(ldir.rglob("ggml-cuda*.dll")) or any(ldir.rglob("cudart64*.dll"))
                    has_vulkan = any(ldir.rglob("ggml-vulkan*.dll"))
                    if sub == "llama" and has_vulkan and not has_cuda:
                        continue
                    for p in ldir.rglob(exe_name):
                        if p.is_file():
                            return p, "toolset"
        elif asset.asset_id == "llama_server_vulkan":
            for sub in ("llama-vulkan", "llama"):
                ldir = toolset_dir / sub
                if ldir.exists():
                    has_cuda = any(ldir.rglob("ggml-cuda*.dll")) or any(ldir.rglob("cudart64*.dll"))
                    has_vulkan = any(ldir.rglob("ggml-vulkan*.dll"))
                    if sub == "llama" and has_cuda and not has_vulkan:
                        continue
                    for p in ldir.rglob(exe_name):
                        if p.is_file():
                            return p, "toolset"
        cli = shutil.which("llama-server")
        return (Path(cli), "system") if (cli and asset.asset_id != "llama_cudart_cuda") else (None, "missing")
    managed = toolset_dir / asset.rel_dest
    if managed.is_file():
        return managed, "toolset"
    if asset.category == "onnx_layout":
        p = _find_installed_package_onnx("rapid_layout", asset.filename)
        return (p, "package_cache") if p else (None, "missing")
    if asset.category == "onnx_ocr":
        p = _find_installed_package_onnx("rapidocr", asset.filename)
        return (p, "package_cache") if p else (None, "missing")
    if asset.category == "tessdata":
        p = _find_system_tessdata(asset.filename)
        return (p, "system") if p else (None, "missing")
    return None, "missing"


def inspect_toolset(toolset_dir: Path | None = None, verify_hashes: bool = False) -> dict[str, Any]:
    """Return complete inventory of managed assets, mirrors, extras, ORT providers, and debug logs."""
    td = toolset_dir or get_default_toolset_dir()
    assets_out: list[dict[str, Any]] = []
    missing_ids: list[str] = []
    missing_optional_ids: list[str] = []
    for asset in ASSET_MANIFEST:
        found, src = resolve_asset_path(asset, td)
        sha_ok: bool | None = None
        verify_msg = ""
        actual_mb = 0.0
        if found and found.is_file():
            actual_mb = round(found.stat().st_size / (1024 * 1024), 2)
            if verify_hashes and asset.sha256:
                if asset.category == "epubcheck" and found.suffix.lower() == ".jar":
                    ok_v, verify_msg = _verify_epubcheck_jar(found)
                    sha_ok = ok_v
                elif asset.extract_zip and found.suffix.lower() != ".zip":
                    # Asset's pinned sha256 is for the downloaded .zip archive, not the extracted .exe/.dll
                    orig_zip = td / asset.rel_dest
                    if orig_zip.is_file():
                        digest = compute_sha256(orig_zip)
                        sha_ok = digest.lower() == asset.sha256.lower()
                        verify_msg = "Archive SHA-256 verified" if sha_ok else f"Archive SHA-256 mismatch (got {digest[:12]}...)"
                        if not sha_ok:
                            record_tool_event(asset.asset_id, "warn", "verify_mismatch", verify_msg, toolset_dir=td)
                    else:
                        head = found.read_bytes()[:4]
                        sz = found.stat().st_size
                        is_bin = sz >= 4_096 and (head[:2] == b"MZ" or head == b"\x7fELF")
                        sha_ok = bool(is_bin)
                        verify_msg = "Extracted binary OK (archive verified at download)" if sha_ok else f"Invalid extracted binary ({found.name}, {sz} bytes)"
                        if not sha_ok:
                            record_tool_event(asset.asset_id, "warn", "verify_mismatch", verify_msg, toolset_dir=td)
                else:
                    digest = compute_sha256(found)
                    sha_ok = digest.lower() == asset.sha256.lower()
                    verify_msg = "SHA-256 verified" if sha_ok else f"SHA-256 mismatch (got {digest[:12]}...)"
                    if not sha_ok:
                        record_tool_event(asset.asset_id, "warn", "verify_mismatch", verify_msg, toolset_dir=td)
        else:
            if asset.optional:
                missing_optional_ids.append(asset.asset_id)
            else:
                missing_ids.append(asset.asset_id)
        item = {
            "asset_id": asset.asset_id,
            "label": asset.label,
            "category": asset.category,
            "filename": asset.filename,
            "rel_dest": asset.rel_dest,
            "url": asset.url,
            "sources": [asdict(s) for s in asset.sources],
            "source_count": len(asset.sources),
            "accepted_exts": list(asset.accepted_exts),
            "license": asset.license,
            "size_mb": asset.size_mb,
            "sha256": asset.sha256,
            "extract_zip": asset.extract_zip,
            "optional": asset.optional,
            "description": asset.description,
            "installed": found is not None and sha_ok is not False,
            "source": src,
            "resolved_name": found.name if found else "",
            "actual_mb": actual_mb,
            "sha256_ok": sha_ok,
            "verify_msg": verify_msg,
        }
        assets_out.append(item)

    extras = {}
    for mod in ("pdf_inspector", "rapid_layout", "rapidocr", "onnxruntime", "webview"):
        extras[mod] = importlib.util.find_spec(mod) is not None

    ort_providers: list[str] = []
    if extras["onnxruntime"]:
        try:
            from .ocr import detect_onnx_execution_providers

            ort_providers = detect_onnx_execution_providers()
        except Exception as exc:
            record_tool_event("onnxruntime", "warn", "provider_probe_failed", str(exc), toolset_dir=td)
            ort_providers = ["CPUExecutionProvider"]

    externals_out = []
    for ext in EXTERNAL_TOOLS:
        exe = shutil.which(ext["id"])
        externals_out.append({**ext, "installed": exe is not None, "resolved_name": Path(exe).name if exe else ""})

    by_id = {a["asset_id"]: a["installed"] for a in assets_out}
    llama_ok = bool(by_id.get("llama_server_cuda") or by_id.get("llama_server_vulkan"))
    glm_ok = bool(llama_ok and by_id.get("glm_ocr_q8_model") and by_id.get("glm_ocr_q8_mmproj"))
    paddle_ok = bool(
        llama_ok
        and by_id.get("paddleocr_vl_16_model")
        and by_id.get("paddleocr_vl_16_mmproj")
        and by_id.get("paddleocr_vl_16_template")
    )

    return {
        "toolset_dir": str(td),
        "log_path": str(get_toolset_log_path(td)),
        "assets": assets_out,
        "missing_asset_ids": missing_ids,
        "missing_optional_ids": missing_optional_ids,
        "vlm_status": {
            "llama_server": llama_ok,
            "glm_ocr": glm_ok,
            "paddle_vl": paddle_ok,
            "default_engine": "glm-ocr" if glm_ok else ("paddle-vl" if paddle_ok else "classic"),
        },
        "python_extras": extras,
        "onnx_providers": ort_providers,
        "external_tools": externals_out,
        "debug_log": read_tool_events(td, limit=80),
    }


def apply_toolset_env(toolset_dir: Path | None = None) -> dict[str, str]:
    """Export managed `tessdata/` and `epubcheck.jar` env vars when present and not already set."""
    td = toolset_dir or get_default_toolset_dir()
    applied: dict[str, str] = {}
    os.environ["PDF2EPUB_TOOLSET_DIR"] = str(td)
    applied["PDF2EPUB_TOOLSET_DIR"] = str(td)

    td_spa = td / "tessdata" / "spa.traineddata"
    if td_spa.is_file() and not os.environ.get("TESSDATA_PREFIX"):
        os.environ["TESSDATA_PREFIX"] = str(td / "tessdata")
        applied["TESSDATA_PREFIX"] = str(td / "tessdata")

    jar = _find_epubcheck_jar(td)
    if jar is not None and not os.environ.get("EPUBCHECK_JAR"):
        os.environ["EPUBCHECK_JAR"] = str(jar)
        applied["EPUBCHECK_JAR"] = str(jar)
    return applied


def _validate_download_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Refusing non-HTTPS download URL: {url}")
    host = (parsed.hostname or "").lower()
    if not _is_allowed_host(host):
        raise ValueError(f"Download host not in allowlist: {host}")


class _AllowlistedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        _validate_download_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            member_path = (dest_root / info.filename).resolve()
            if not str(member_path).startswith(str(dest_root) + os.sep) and member_path != dest_root:
                raise ValueError(f"Refusing unsafe zip member path: {info.filename}")
        zf.extractall(dest_root)


def import_local_asset(
    asset_id: str,
    source_path: Path | str,
    toolset_dir: Path | None = None,
    *,
    allow_alt_hash: bool = False,
) -> dict[str, Any]:
    """Validate and import a user-supplied local file for `asset_id` with diagnostic logging."""
    td = toolset_dir or get_default_toolset_dir()
    asset_map = {a.asset_id: a for a in ASSET_MANIFEST}
    if asset_id not in asset_map:
        msg = f"Unknown toolset asset_id: {asset_id}"
        record_tool_event(asset_id, "error", "import_rejected", msg, toolset_dir=td)
        raise KeyError(msg)
    asset = asset_map[asset_id]
    src = Path(source_path).expanduser()
    safe_name = _basename_safe(str(src))

    ok, detail, digest = validate_asset_file(asset, src, require_pinned_hash=not allow_alt_hash)
    if not ok:
        record_tool_event(asset_id, "error", "import_rejected", f"{safe_name}: {detail}", toolset_dir=td)
        raise ValueError(f"Rejected {safe_name} for {asset.label}: {detail}")

    dest = td / asset.rel_dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if asset.category == "epubcheck":
        if src.suffix.lower() == ".zip":
            _safe_extract_zip(src, dest.parent)
        else:
            jar_dest = dest.parent / "epubcheck.jar"
            shutil.copy2(src, jar_dest)
            sib_lib = src.parent / "lib"
            if sib_lib.is_dir():
                dst_lib = dest.parent / "lib"
                if dst_lib.exists():
                    shutil.rmtree(dst_lib)
                shutil.copytree(sib_lib, dst_lib)
    else:
        tmp = dest.with_suffix(dest.suffix + ".part")
        shutil.copy2(src, tmp)
        os.replace(tmp, dest)

    apply_toolset_env(td)
    record_tool_event(asset_id, "info", "import_ok", f"{safe_name}: {detail}", toolset_dir=td, extra={"sha256": digest})
    return {"asset_id": asset_id, "status": "imported", "source": "local_file", "detail": detail, "sha256": digest}


def download_asset(
    asset_id: str,
    toolset_dir: Path | None = None,
    *,
    force: bool = False,
    source_index: int | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Download an asset trying all configured official mirrors in order with full failover logging."""
    td = toolset_dir or get_default_toolset_dir()
    asset_map = {a.asset_id: a for a in ASSET_MANIFEST}
    if asset_id not in asset_map:
        raise KeyError(f"Unknown toolset asset_id: {asset_id}")
    asset = asset_map[asset_id]

    if not force:
        existing, src = resolve_asset_path(asset, td)
        if existing is not None:
            record_tool_event(asset_id, "info", "already_present", f"Found via {src} ({existing.name})", toolset_dir=td)
            return {"asset_id": asset_id, "status": "already_present", "source": src, "name": existing.name}

    sources_to_try = [asset.sources[source_index]] if (source_index is not None and 0 <= source_index < len(asset.sources)) else list(asset.sources)
    dest = td / asset.rel_dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    errors: list[str] = []

    for idx, src_entry in enumerate(sources_to_try):
        try:
            _validate_download_url(src_entry.url)
            record_tool_event(
                asset_id,
                "info",
                "download_attempt",
                f"Mirror {idx + 1}/{len(sources_to_try)}: {src_entry.label}",
                toolset_dir=td,
                extra={"url": src_entry.url},
            )
            opener = urllib.request.build_opener(_AllowlistedRedirectHandler())
            from . import __version__ as _app_ver
            req = urllib.request.Request(src_entry.url, headers={"User-Agent": f"pdf2epub-local/{_app_ver}"})
            downloaded = 0
            with opener.open(req, timeout=60) as resp, open(part, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb:
                        progress_cb({
                            "asset_id": asset_id,
                            "label": f"{asset.label} [{src_entry.label}]",
                            "downloaded": downloaded,
                            "total": total,
                            "pct": round(100.0 * downloaded / total, 1) if total > 0 else 0.0,
                        })
            # Rename `.part` -> `.check<ext>` so validate_asset_file() checks the REAL extension
            # (.onnx, .traineddata, .zip, .gguf, .jinja, .jar — fixes v2.1.0 `.part` GGUF bug!).
            val_ext = Path(asset.rel_dest).suffix.lower()
            check_p = dest.with_suffix(".check" + val_ext) if val_ext else part
            if check_p != part:
                os.replace(part, check_p)
            val_path = check_p

            ok, detail, digest = validate_asset_file(
                asset,
                val_path,
                require_pinned_hash=src_entry.verify_pinned_hash,
            )
            if not ok:
                val_path.unlink(missing_ok=True)
                raise ValueError(detail)

            os.replace(val_path, dest)
            if asset.extract_zip:
                _safe_extract_zip(dest, dest.parent)
                dest.unlink(missing_ok=True)
            apply_toolset_env(td)
            record_tool_event(
                asset_id,
                "info",
                "download_ok",
                f"Downloaded via {src_entry.label} ({downloaded} bytes). {detail}",
                toolset_dir=td,
                extra={"sha256": digest},
            )
            return {
                "asset_id": asset_id,
                "status": "downloaded",
                "mirror": src_entry.label,
                "bytes": downloaded,
                "sha256": digest,
                "detail": detail,
            }
        except Exception as exc:
            part.unlink(missing_ok=True)
            for tmp_ext in (".check.onnx", ".check.traineddata", ".check.zip", ".check.gguf", ".check.jinja", ".check.jar"):
                dest.with_suffix(tmp_ext).unlink(missing_ok=True)
            msg = f"{src_entry.label}: {exc}"
            errors.append(msg)
            record_tool_event(asset_id, "warn", "download_failed", msg, toolset_dir=td, extra={"url": src_entry.url})

    summary = f"All {len(sources_to_try)} mirror(s) failed for {asset.label}: " + " | ".join(errors) + ". Try importing a local file manually."
    record_tool_event(asset_id, "error", "download_exhausted", summary, toolset_dir=td)
    raise RuntimeError(summary)


def download_optimal_toolset(
    toolset_dir: Path | None = None,
    asset_ids: list[str] | None = None,
    *,
    force: bool = False,
    source_index: int | None = None,
    include_vlm: bool = False,
    vlm_model: str = "glm-ocr",
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Fetch all missing (or explicitly requested) optimal toolset assets.

    When `include_vlm=True`, `vlm_model` selects `"glm-ocr"` (default, 1.37 GB MIT),
    `"paddle-vl"` (1.73 GB Apache-2.0), or `"all"`.
    """
    td = toolset_dir or get_default_toolset_dir()
    if asset_ids:
        targets = asset_ids
    elif include_vlm:
        core_ids = [a.asset_id for a in ASSET_MANIFEST if not a.optional]
        runtime_ids = ["llama_server_cuda", "llama_cudart_cuda"]
        vm = (vlm_model or "glm-ocr").strip().lower()
        if vm == "paddle-vl":
            vlm_ids = ["paddleocr_vl_16_model", "paddleocr_vl_16_mmproj", "paddleocr_vl_16_template"]
        elif vm == "all":
            vlm_ids = [
                "glm_ocr_q8_model",
                "glm_ocr_q8_mmproj",
                "paddleocr_vl_16_model",
                "paddleocr_vl_16_mmproj",
                "paddleocr_vl_16_template",
            ]
        else:
            vlm_ids = ["glm_ocr_q8_model", "glm_ocr_q8_mmproj"]
        targets = core_ids + vlm_ids + runtime_ids
    else:
        targets = [a.asset_id for a in ASSET_MANIFEST if not a.optional]
    results: list[dict[str, Any]] = []
    for aid in targets:
        res = download_asset(aid, td, force=force, source_index=source_index, progress_cb=progress_cb)
        results.append(res)
    return results
