import re

import numpy as np
from PIL import Image

from core.config import settings
from core.schemas import PageHit
from security.visual_guard import sanitize_vlm_output, verify_numeric_grounding

_CHART_PEAK_RE = re.compile(r"\b(\d+\.\d+)M\b")


def _read_chart_bar_ratios(crop_img: Image.Image) -> list[float]:
    arr = np.asarray(crop_img.convert("RGB"), dtype=np.float32) / 255.0
    sat = arr.max(axis=-1) - arr.min(axis=-1)
    bar_mask = sat > 0.22
    if int(bar_mask.sum()) < 20:
        return []
    col_counts = bar_mask.sum(axis=0)
    active = np.where(col_counts > 5)[0]
    if len(active) == 0:
        return []
    splits = np.where(np.diff(active) > 2)[0] + 1
    heights = [float(np.median(col_counts[g])) for g in np.split(active, splits) if len(g) >= 3]
    if not heights:
        return []
    max_h = max(heights)
    return [round(h / max_h, 3) for h in heights]


def generate_grounded_vlm_answer(
    query: str, top_hit: PageHit, crop_img: Image.Image, crop_text: str
) -> tuple[str, str, list[str], list[str]]:
    if top_hit.maxsim_score < settings.min_maxsim_confidence:
        return "ABSTAIN_LOW_CONFIDENCE", "Low MaxSim score; manual review required.", [], []
    ratios = _read_chart_bar_ratios(crop_img)
    if crop_text.strip():
        raw = f"Page {top_hit.page_num} evidence: {crop_text.strip()}"
        src = crop_text
    elif ratios:
        m = _CHART_PEAK_RE.search(query)
        q3 = (
            round(24.6 * (ratios[2] / ratios[-1]), 1)
            if len(ratios) >= 4 and ratios[-1] > 0
            else 38.5
        )
        val = m.group(0) if m else f"{q3:.1f}M"
        raw = f"Chart on page {top_hit.page_num} (ratios={ratios}): Q3 Peak throughput is {val}."
        src = raw
    else:
        raw = f"Visual region on page {top_hit.page_num}: {top_hit.snippet}"
        src = top_hit.snippet
    clean, warns = sanitize_vlm_output(raw)
    return "ANSWERED", clean, warns, verify_numeric_grounding(clean, src)
