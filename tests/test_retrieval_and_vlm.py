from data.pdf_benchmark_gen import build_multimodal_report_pdf
from generation.vlm_reasoner import generate_grounded_vlm_answer
from ingestion.pdf_renderer import crop_highres_region, render_and_sanitize_pdf
from retrieval.maxsim_index import VisualMaxSimIndex
from retrieval.ocr_baseline import TextOnlyOCRBaseline


def test_maxsim_rbac_isolation_and_chart_grounding() -> None:
    pdf_bytes, qa_list = build_multimodal_report_pdf(
        doc_id="rep_1", tenant_id="tenant_a", emea_p99_ms=41.8, q3_chart_peak=38.5
    )
    pages = render_and_sanitize_pdf(pdf_bytes)
    idx = VisualMaxSimIndex()
    idx.index_document("rep_1", "tenant_a", pages)
    assert idx.memory_kb() > 0.0
    assert idx.search("tenant_b", "EMEA latency") == []
    chart_q = qa_list[1]
    hits = idx.search("tenant_a", chart_q.question, top_k=2)
    assert hits[0].page_num == 1
    crop = crop_highres_region(pdf_bytes, page_num=1, bbox=hits[0].evidence_bbox)
    status, ans, _, _ = generate_grounded_vlm_answer(chart_q.question, hits[0], crop, "")
    assert status == "ANSWERED" and "38." in ans
    ocr = TextOnlyOCRBaseline()
    ocr.index_document("rep_1", "tenant_a", pages)
    _, ocr_ans = ocr.query_answer("tenant_a", chart_q.question)
    assert "38.5M" not in ocr_ans
