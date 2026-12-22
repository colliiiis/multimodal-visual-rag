# Security & Privacy Threat Model — Multimodal Visual RAG

| Attack / Failure Vector | Mitigation Control | Module |
| :--- | :--- | :--- |
| PDF Decompression / Zip-Bomb DoS | Strict payload size (15 MB), page count (50), and DPI caps | src/security/visual_guard.py |
| Typographic Prompt Injection (Low-Contrast Delta-RGB < 54 / Sub-3pt) | Span color/size detection + raster whiteout masking before VLM | src/security/visual_guard.py |
| Cross-Tenant Document Leakage | Mandatory 	enant_id RBAC pre-filtering prior to MaxSim scoring | src/retrieval/maxsim_index.py |
| VLM Markdown / URL Exfiltration & Hallucination | <untrusted_document_crop> quarantine, regex URL stripping & numeric claim audit | src/generation/vlm_reasoner.py |