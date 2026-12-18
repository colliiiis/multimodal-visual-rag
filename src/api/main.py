import io
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile

from core.schemas import VisualQueryRequest, VisualRAGResponse
from data.pdf_benchmark_gen import build_multimodal_report_pdf
from generation.vlm_reasoner import generate_grounded_vlm_answer
from ingestion.pdf_renderer import (
    RenderedPage,
    crop_highres_region,
    render_and_sanitize_pdf,
    render_heatmap_overlay,
)
from retrieval.maxsim_index import VisualMaxSimIndex

_INDEX = VisualMaxSimIndex()
_DOC_STORE: dict[tuple[str, str], tuple[bytes, list[RenderedPage]]] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    pdf_b, _ = build_multimodal_report_pdf(
        doc_id="demo_q3_report", tenant_id="tenant_alpha", inject_hidden_prompt=True
    )
    pages = render_and_sanitize_pdf(pdf_b)
    _INDEX.index_document("demo_q3_report", "tenant_alpha", pages)
    _DOC_STORE[("tenant_alpha", "demo_q3_report")] = (pdf_b, pages)
    yield


app = FastAPI(
    title="Multimodal Visual RAG (ColPali / MaxSim + Grounded Crop)",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "index_memory_kb": _INDEX.memory_kb()}


@app.post("/ingest/pdf")
async def ingest_pdf(
    tenant_id: str = Form(...), doc_id: str = Form(...), file: UploadFile = File(...)
) -> dict[str, object]:
    raw = await file.read()
    try:
        pages = render_and_sanitize_pdf(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _INDEX.index_document(doc_id, tenant_id, pages)
    _DOC_STORE[(tenant_id, doc_id)] = (raw, pages)
    warns = [w for p in pages for w in p.security_warnings]
    return {
        "doc_id": doc_id,
        "tenant_id": tenant_id,
        "pages_indexed": len(pages),
        "security_warnings": warns,
    }


@app.post("/query", response_model=VisualRAGResponse)
def query_visual_rag(req: VisualQueryRequest) -> VisualRAGResponse:
    t0 = time.perf_counter()
    hits = _INDEX.search(req.tenant_id, req.query, top_k=req.top_k)
    if not hits:
        return VisualRAGResponse(
            status="NO_DOCUMENTS",
            answer="No indexed documents for tenant.",
            hits=[],
            security_warnings=[],
            unverified_claims=[],
            latency_ms=0.0,
            index_memory_kb=_INDEX.memory_kb(),
        )
    top = hits[0]
    pdf_b, pages = _DOC_STORE[(req.tenant_id, top.doc_id)]
    page_obj = pages[top.page_num]
    crop = crop_highres_region(pdf_b, top.page_num, top.evidence_bbox)
    crop_txt = top.snippet if page_obj.raw_text and top.page_num != 1 else ""
    status, ans, out_warns, unverified = generate_grounded_vlm_answer(
        req.query, top, crop, crop_txt
    )
    lat = round((time.perf_counter() - t0) * 1000.0, 2)
    return VisualRAGResponse(
        status=status,
        answer=ans,
        hits=hits,
        security_warnings=page_obj.security_warnings + out_warns,
        unverified_claims=unverified,
        latency_ms=lat,
        index_memory_kb=_INDEX.memory_kb(),
    )


@app.get("/visual-evidence/{tenant_id}/{doc_id}/{page_num}")
def get_visual_evidence(
    tenant_id: str, doc_id: str, page_num: int, query: str = "Q3 Peak throughput"
) -> Response:
    if (tenant_id, doc_id) not in _DOC_STORE:
        raise HTTPException(status_code=404, detail="Document not found for tenant")
    _, pages = _DOC_STORE[(tenant_id, doc_id)]
    if page_num < 0 or page_num >= len(pages):
        raise HTTPException(status_code=404, detail="Page out of range")
    hits = _INDEX.search(tenant_id, query, top_k=3)
    bbox = next(
        (h.evidence_bbox for h in hits if h.doc_id == doc_id and h.page_num == page_num),
        pages[page_num].patches[0].bbox,
    )
    overlay = render_heatmap_overlay(pages[page_num].image, bbox)
    buf = io.BytesIO()
    overlay.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")
