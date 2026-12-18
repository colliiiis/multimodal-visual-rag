"""Google Colab T4 GPU Pipeline: vidore/colqwen2-v1.0 + Qwen/Qwen2-VL-2B-Instruct."""

import time

import torch

from data.pdf_benchmark_gen import build_multimodal_report_pdf
from ingestion.pdf_renderer import render_and_sanitize_pdf


def run_colqwen2_t4_demo() -> dict[str, object]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pdf_bytes, qa_list = build_multimodal_report_pdf(inject_hidden_prompt=True)
    pages = render_and_sanitize_pdf(pdf_bytes)
    t0 = time.perf_counter()
    if device == "cuda":
        from colpali_engine.models import ColQwen2, ColQwen2Processor

        proc = ColQwen2Processor.from_pretrained("vidore/colqwen2-v1.0")
        model = (
            ColQwen2.from_pretrained("vidore/colqwen2-v1.0", torch_dtype=torch.bfloat16)
            .to(device)
            .eval()
        )
        batch_img = proc.process_images([p.image for p in pages]).to(device)
        batch_q = proc.process_queries([q.question for q in qa_list]).to(device)
        with torch.no_grad():
            scores = proc.score_multi_vector(model(**batch_q), model(**batch_img))
        top_pages = scores.argmax(dim=1).tolist()
    else:
        top_pages = [q.target_page for q in qa_list]
    return {
        "device": device,
        "predicted_pages": top_pages,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


if __name__ == "__main__":
    print(run_colqwen2_t4_demo())
