import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import pymupdf as fitz
from PIL import Image, ImageDraw

from core.config import settings
from core.schemas import BoundingBox
from security.visual_guard import mask_hidden_spans_on_image, validate_pdf_limits


@dataclass(frozen=True)
class PatchCell:
    patch_idx: int
    row: int
    col: int
    bbox: BoundingBox
    visual_stats: np.ndarray
    local_text: str


@dataclass(frozen=True)
class RenderedPage:
    page_num: int
    image: Image.Image
    raw_text: str
    patches: list[PatchCell]
    security_warnings: list[str]


def _extract_grid_patches(
    image: Image.Image,
    page: fitz.Page,
    grid_size: int,
) -> list[PatchCell]:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    pw, ph = page.rect.width, page.rect.height
    words = page.get_text("words")
    patches: list[PatchCell] = []

    for r in range(grid_size):
        for c in range(grid_size):
            x1_n, y1_n = c / grid_size, r / grid_size
            x2_n, y2_n = (c + 1) / grid_size, (r + 1) / grid_size
            px1, py1 = int(x1_n * w), int(y1_n * h)
            px2, py2 = max(px1 + 1, int(x2_n * w)), max(py1 + 1, int(y2_n * h))
            crop = arr[py1:py2, px1:px2]

            ink_density = float(np.mean(1.0 - crop.mean(axis=-1)))
            color_sat = float(np.mean(crop.max(axis=-1) - crop.min(axis=-1)))
            edge_var = float(np.std(crop))
            stats = np.array([ink_density, color_sat, edge_var, x1_n, y1_n], dtype=np.float32)

            cell_words = [
                str(w_item[4])
                for w_item in words
                if (x1_n * pw) <= ((w_item[0] + w_item[2]) * 0.5) <= (x2_n * pw)
                and (y1_n * ph) <= ((w_item[1] + w_item[3]) * 0.5) <= (y2_n * ph)
            ]
            patches.append(
                PatchCell(
                    patch_idx=r * grid_size + c,
                    row=r,
                    col=c,
                    bbox=BoundingBox(
                        x1=round(x1_n, 4), y1=round(y1_n, 4), x2=round(x2_n, 4), y2=round(y2_n, 4)
                    ),
                    visual_stats=stats,
                    local_text=" ".join(cell_words),
                )
            )
    return patches


def render_and_sanitize_pdf(pdf_bytes: bytes, dpi: int | None = None) -> list[RenderedPage]:
    use_dpi = dpi if dpi is not None else settings.render_dpi
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        validate_pdf_limits(pdf_bytes, len(doc))
        pages: list[RenderedPage] = []
        zoom = use_dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            text_dict: dict[str, Any] = page.get_text("dict")
            sx = img.width / max(1.0, float(page.rect.width))
            sy = img.height / max(1.0, float(page.rect.height))
            cleaned_img, warns = mask_hidden_spans_on_image(img, text_dict, sx, sy)
            patches = _extract_grid_patches(cleaned_img, page, settings.patch_grid_size)
            pages.append(
                RenderedPage(
                    page_num=page_idx,
                    image=cleaned_img,
                    raw_text=str(page.get_text("text")).strip(),
                    patches=patches,
                    security_warnings=warns,
                )
            )
        return pages
    finally:
        doc.close()


def crop_highres_region(pdf_bytes: bytes, page_num: int, bbox: BoundingBox) -> Image.Image:
    "Renders target region at highres_crop_dpi with padding_ratio to preserve table headers."
    pad = settings.crop_padding_ratio
    x1 = max(0.0, bbox.x1 - pad)
    y1 = max(0.0, bbox.y1 - pad)
    x2 = min(1.0, bbox.x2 + pad)
    y2 = min(1.0, bbox.y2 + pad)

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        page = doc[page_num]
        clip = fitz.Rect(
            x1 * page.rect.width, y1 * page.rect.height, x2 * page.rect.width, y2 * page.rect.height
        )
        zoom = settings.highres_crop_dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, alpha=False)
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    finally:
        doc.close()


def render_heatmap_overlay(image: Image.Image, bbox: BoundingBox) -> Image.Image:
    "Draws semi-transparent visual evidence highlight box over target region."
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    pad = settings.crop_padding_ratio * 0.5
    rect = (
        int(max(0.0, bbox.x1 - pad) * base.width),
        int(max(0.0, bbox.y1 - pad) * base.height),
        int(min(1.0, bbox.x2 + pad) * base.width),
        int(min(1.0, bbox.y2 + pad) * base.height),
    )
    draw.rectangle(rect, fill=(255, 165, 0, 75), outline=(220, 38, 38, 235), width=3)
    return Image.alpha_composite(base, overlay).convert("RGB")
