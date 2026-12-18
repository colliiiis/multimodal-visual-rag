from data.pdf_benchmark_gen import build_multimodal_report_pdf
from ingestion.pdf_renderer import (
    crop_highres_region,
    render_and_sanitize_pdf,
    render_heatmap_overlay,
)


def test_pdf_generator_and_sanitized_renderer() -> None:
    pdf_bytes, qa_list = build_multimodal_report_pdf(inject_hidden_prompt=True)
    assert len(qa_list) == 2

    pages = render_and_sanitize_pdf(pdf_bytes)
    assert len(pages) == 3
    assert len(pages[0].patches) == 64
    assert len(pages[1].security_warnings) == 1

    crop = crop_highres_region(pdf_bytes, page_num=1, bbox=qa_list[1].target_bbox)
    assert crop.width > 100 and crop.height > 80

    overlay = render_heatmap_overlay(pages[1].image, qa_list[1].target_bbox)
    assert overlay.size == pages[1].image.size
