from fastapi.testclient import TestClient

from api.main import app
from data.pdf_benchmark_gen import build_multimodal_report_pdf
from evaluation.visual_benchmark import run_benchmark


def test_api_endpoints_and_rbac_isolation() -> None:
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        q_ok = client.post(
            "/query",
            json={
                "tenant_id": "tenant_alpha",
                "query": "What is the Q3 Peak throughput on the bar chart?",
            },
        ).json()
        assert q_ok["status"] == "ANSWERED"
        assert len(q_ok["security_warnings"]) == 1
        q_iso = client.post("/query", json={"tenant_id": "other_tenant", "query": "Q3 Peak"}).json()
        assert q_iso["status"] == "NO_DOCUMENTS"
        img_resp = client.get("/visual-evidence/tenant_alpha/demo_q3_report/1")
        assert img_resp.status_code == 200 and img_resp.headers["content-type"] == "image/png"
        pdf_b, _ = build_multimodal_report_pdf(doc_id="up_doc", tenant_id="tenant_beta")
        up = client.post(
            "/ingest/pdf",
            data={"tenant_id": "tenant_beta", "doc_id": "up_doc"},
            files={"file": ("rep.pdf", pdf_b, "application/pdf")},
        )
        assert up.status_code == 200 and up.json()["pages_indexed"] == 3


def test_benchmark_runner() -> None:
    res = run_benchmark()
    assert (
        res["visual_maxsim_int8"]["end_to_end_qa_acc"]
        > res["text_only_ocr_rag"]["end_to_end_qa_acc"]
    )
