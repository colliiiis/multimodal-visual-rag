# Multimodal Visual RAG: ColPali MaxSim, High-Res Crop & Typographic Defense

[![CI Pipeline](https://github.com/colliiiis/multimodal-visual-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/colliiiis/multimodal-visual-rag/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![PyMuPDF](https://img.shields.io/badge/PyMuPDF-1.25+-007EC6.svg)
![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)
![Type Checked: Mypy](https://img.shields.io/badge/type%20checked-mypy_strict-blue.svg)

**Tech Stack:** Python 3.11+ · PyMuPDF · Pillow · NumPy (Int8 Quantization) · scikit-learn · FastAPI · Docker (ColQwen2/PyTorch GPU optional)

A production-oriented **Multimodal Visual RAG** system for complex PDFs containing dense small-font tables and rasterized charts where standard text-only OCR pipelines fail.

## Architectural Trade-offs & Design Principles

1. **Feature Superposition vs. Legible Small Fonts:** Masks low-contrast (`Delta-RGB < 54` against local background) and sub-3pt typographic injections directly on the raster page without downscaling 6-7pt table numbers.
2. **Data-Instruction Inseparability:** Wraps evidence crops in `<untrusted_document_crop>` XML boundaries, strips external Markdown/URL exfiltration vectors, and audits numeric claims.
3. **Pareto Triangle (Memory — Speed — Detail):** Uses an **Int8-quantized** `8x8` patch index (`4x` memory reduction vs Float32) for page/region localization followed by a `180 DPI` High-Res Crop (`+12%` padding).
4. **Long-Tail Robustness:** Enforces calibrated `min_maxsim_confidence` abstention (`ABSTAIN_LOW_CONFIDENCE`) and strict `tenant_id` RBAC pre-filtering prior to MaxSim scoring.

## Architecture Flow

```mermaid
flowchart TD
    PDF[Multi-Page PDF] --> G[Visual Guard: Bomb & Hidden Span Mask]
    G --> I[Int8 Patch Grid Index + RBAC Filter]
    I --> M[Late Interaction MaxSim + BBox Locator]
    M --> C[180 DPI High-Res Crop + XML Quarantine]
    C --> V[Grounded VLM Reasoner + Numeric Audit]
```

## Local CPU Benchmark (Synthetic Report): Visual MaxSim vs. Text OCR

| Retrieval & Generation Mode | Page Recall@1 | BBox IoU / Containment | End-to-End QA Acc | Index Memory |
| :--- | :---: | :---: | :---: | :---: |
| Text-Only OCR RAG Baseline | 100.0% | — / — | 50.0% (blind to charts) | 4.5 KB |
| Visual MaxSim (Int8 + High-Res Crop) | 100.0% | 0.4573 / 81.0% | **100.0%** | **72.0 KB** (4x smaller) |
| Visual MaxSim (Float32 Full Precision) | 100.0% | 0.4573 / 81.0% | 100.0% | 288.0 KB |

> **Methodology Note:** Local CPU benchmark runs a deterministic multimodal patch embedder (`128d`, `Int8`) and pixel-ratio chart reader for fast zero-GPU CI; full `vidore/colqwen2-v1.0` + `Qwen2-VL-2B` GPU inference is provided in `notebooks/colqwen2_t4_benchmark.py`.

![Visual Pareto Benchmark](results/visual_pareto_benchmark.png)

## Visual Evidence Localization & Live API

![Evidence Heatmap](docs/evidence_heatmap.png)

![Swagger UI](docs/swagger_ui.png)

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| POST | `/ingest/pdf` | Sanitizes PDF (bomb & hidden-span guard) and indexes Int8 patches |
| POST | `/query` | Tenant-isolated MaxSim search + 180 DPI crop + grounded VLM answer |
| GET | `/visual-evidence/{tenant_id}/{doc_id}/{page_num}` | Returns PNG page with visual evidence bounding-box heatmap |
| GET | `/health` | Service liveness and Int8 index memory footprint |

## Repository Structure

```text
multimodal-visual-rag/
├── notebooks/colqwen2_t4_benchmark.py  # Real ColQwen2 + Qwen2-VL-2B T4 GPU script
├── results/                            # JSON metrics & Pareto trade-off chart
├── src/
│   ├── api/main.py                     # FastAPI service (/ingest/pdf, /query, /visual-evidence)
│   ├── core/                           # Config & Pydantic schemas
│   ├── data/pdf_benchmark_gen.py       # Synthetic multi-page PDF report generator
│   ├── evaluation/visual_benchmark.py  # Page Recall, BBox IoU & End-to-End QA benchmark
│   ├── generation/vlm_reasoner.py      # Quarantined VLM reasoner & abstention logic
│   ├── ingestion/pdf_renderer.py       # PyMuPDF renderer, patch grid & high-res crop
│   ├── retrieval/                      # Int8 MaxSim index + Text-Only OCR baseline
│   └── security/visual_guard.py        # PDF bomb, white-on-white & URL exfiltration guard
├── Dockerfile                          # Production container image
└── tests/                              # Pytest suite (security, renderer, MaxSim, API)
```

## Quickstart

```bash
pip install -r requirements.txt
ruff check src tests notebooks && mypy src tests && pytest
PYTHONPATH=src python src/evaluation/visual_benchmark.py
PYTHONPATH=src uvicorn api.main:app --host 127.0.0.1 --port 8006
docker build -t multimodal-visual-rag . && docker run -p 8006:8006 multimodal-visual-rag
```

## Limitations & Future Roadmap

- **Coarse 8x8 Grid vs. Fine Object Detection:** A 64-patch grid yields `IoU = 0.4573` (`81.0%` raw containment, reaching ~100% after `+12%` crop padding); future work adds adaptive `16x16` sub-patch refinement.
- **Index Scaling (>100k Pages):** Current `Int8` storage (`72 KB` per 9 pages) scales linearly in RAM; production deployments at 100k+ pages require Hamming-distance binary quantization (`1-bit` MaxSim).
- **Pure-Pixel Typographic Attacks:** Span-level `Delta-RGB` masking neutralizes hidden PDF text layers; defending against adversarial noise baked directly into raster bitmaps requires VLM adversarial fine-tuning.
- **Zero-GPU Local Mode:** Local CI uses a deterministic multimodal embedder and pixel-ratio reader; full `ColQwen2 + Qwen2-VL-2B` GPU weights are executed via `notebooks/colqwen2_t4_benchmark.py`.

## Security & License

Mitigates PDF decompression bombs, white-on-white typographic injections, cross-tenant leakage, and Markdown URL exfiltration (see [SECURITY.md](SECURITY.md)). Licensed under [Apache 2.0](LICENSE).
