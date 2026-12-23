"""Shared configuration presets for pdf2epub-local (CLI and GUI).

Presets provide curated defaults for distinct source archetypes while allowing
any explicit CLI flag or GUI override to take precedence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ConversionPreset:
    name: str
    label: str
    description: str
    mode: str
    ocr_mode: str
    dpi: int
    bleed_strength: str
    do_dewarp: bool
    preprocess_photos: bool
    skip_blank_pages: bool
    photo_bleed_clip: bool
    no_covers: bool
    ocr_engine: str = "auto"  # "auto" | "glm-ocr" | "paddle-vl" | "classic"


PRESETS: dict[str, ConversionPreset] = {
    "auto": ConversionPreset(
        name="auto",
        label="Auto (Detect Archetype)",
        description="Inspect the input automatically and choose reflow, hybrid, or fixed-layout.",
        mode="auto",
        ocr_mode="always",
        dpi=280,
        bleed_strength="soft",
        do_dewarp=False,
        preprocess_photos=True,
        skip_blank_pages=True,
        photo_bleed_clip=False,
        no_covers=False,
    ),
    "scanned-no-ocr": ConversionPreset(
        name="scanned-no-ocr",
        label="Scanned Document (No OCR Layer)",
        description="Flatbed or image-only PDFs lacking an embedded text layer; forces reflowable OCR with strong bleed suppression.",
        mode="reflow",
        ocr_mode="always",
        dpi=280,
        bleed_strength="strong",
        do_dewarp=False,
        preprocess_photos=True,
        skip_blank_pages=True,
        photo_bleed_clip=True,
        no_covers=False,
    ),
    "photographed-pages": ConversionPreset(
        name="photographed-pages",
        label="Photographed Book Pages",
        description="Phone or camera book photos: defaults to local GLM-OCR-Q8_0 (MIT) when installed and recommends it when missing, falling back to gentle single-pass classic OCR + RapidOCR consensus.",
        mode="reflow",
        ocr_mode="always",
        dpi=240,
        bleed_strength="soft",
        do_dewarp=False,
        preprocess_photos=True,
        skip_blank_pages=True,
        photo_bleed_clip=False,
        no_covers=True,
        ocr_engine="auto",
    ),
    "born-digital": ConversionPreset(
        name="born-digital",
        label="Born-Digital PDF",
        description="Clean publisher-exported PDFs with native vector text; skips OCR and photo preprocessing.",
        mode="auto",
        ocr_mode="embedded",
        dpi=220,
        bleed_strength="soft",
        do_dewarp=False,
        ocr_engine="classic",
        preprocess_photos=False,
        skip_blank_pages=False,
        photo_bleed_clip=False,
        no_covers=False,
    ),
}

PRESET_NAMES: tuple[str, ...] = tuple(PRESETS.keys())


def get_preset(name: str) -> ConversionPreset:
    key = name.strip().lower()
    if key not in PRESETS:
        valid = ", ".join(PRESET_NAMES)
        raise ValueError(f"Unknown preset '{name}'. Choose from: {valid}")
    return PRESETS[key]


def resolve_preset_options(preset_name: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge preset defaults with explicit non-None user overrides."""
    base = asdict(get_preset(preset_name))
    if overrides:
        for k, v in overrides.items():
            if v is not None and k in base:
                base[k] = v
    return base


def list_presets_metadata() -> list[dict[str, Any]]:
    """Return JSON-serializable preset descriptors for GUI dropdowns or CLI help."""
    return [asdict(p) for p in PRESETS.values()]
