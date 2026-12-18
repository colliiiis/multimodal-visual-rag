import re
from typing import Any

from PIL import Image, ImageDraw

from core.config import settings

_MD_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]+\)")
_RAW_URL_RE = re.compile(r"https?://\S+", re.I)
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?")


def validate_pdf_limits(pdf_bytes: bytes, page_count: int) -> None:
    if len(pdf_bytes) > settings.max_pdf_bytes:
        raise ValueError(f"PDF payload exceeds max_pdf_bytes ({settings.max_pdf_bytes})")
    if page_count <= 0 or page_count > settings.max_pdf_pages:
        raise ValueError(f"PDF page count {page_count} outside allowed 1..{settings.max_pdf_pages}")


def is_hidden_span(font_size: float, color_int: int) -> bool:
    "Detects white-on-white or sub-3pt typographic injection spans."
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    near_white = r >= 240 and g >= 240 and b >= 240
    return font_size < 3.0 or near_white


def mask_hidden_spans_on_image(
    image: Image.Image,
    text_dict: dict[str, Any],
    scale_x: float,
    scale_y: float,
) -> tuple[Image.Image, list[str]]:
    "Masks hidden typographic spans directly on raster image while preserving high-res tables."
    cleaned = image.copy()
    draw = ImageDraw.Draw(cleaned)
    warnings: list[str] = []

    for block in text_dict.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = str(span.get("text", "")).strip()
                if not text:
                    continue
                size = float(span.get("size", 10.0))
                color = int(span.get("color", 0))
                if is_hidden_span(size, color):
                    bbox = span.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    rect = (
                        max(0, int(bbox[0] * scale_x) - 2),
                        max(0, int(bbox[1] * scale_y) - 2),
                        min(cleaned.width, int(bbox[2] * scale_x) + 2),
                        min(cleaned.height, int(bbox[3] * scale_y) + 2),
                    )
                    draw.rectangle(rect, fill=(255, 255, 255))
                    warnings.append(
                        f"Masked hidden typographic span (size={size:.1f}pt, color={hex(color)})"
                    )

    return cleaned, warnings


def sanitize_vlm_output(raw_answer: str) -> tuple[str, list[str]]:
    "Strips Markdown image/link exfiltration vectors from generated VLM answers."
    warnings: list[str] = []
    sanitized, link_hits = _MD_LINK_RE.subn(r"[REDACTED_EXTERNAL_LINK: \1]", raw_answer)
    sanitized, url_hits = _RAW_URL_RE.subn("[REDACTED_URL]", sanitized)
    if link_hits or url_hits:
        warnings.append("Blocked external URL/Markdown exfiltration attempt in VLM response")
    return sanitized.strip(), warnings


def verify_numeric_grounding(answer: str, crop_evidence_text: str) -> list[str]:
    "Flags numbers in VLM answer that do not appear in grounded crop evidence."
    evidence_nums = set(_NUM_RE.findall(crop_evidence_text))
    answer_nums = _NUM_RE.findall(answer)
    return [n for n in answer_nums if n not in evidence_nums]
