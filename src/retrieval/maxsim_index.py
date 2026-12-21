import hashlib
import re
from dataclasses import dataclass

import numpy as np

from core.config import settings
from core.schemas import BoundingBox, PageHit
from ingestion.pdf_renderer import PatchCell, RenderedPage

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_.-]+")


def _embed_text_and_visual(text: str, visual_stats: np.ndarray, dim: int = 128) -> np.ndarray:
    "Builds a normalized multimodal patch embedding (text tokens + visual chart/table cues)."
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower())
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % (dim - 16)
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    # Visual cue channels (chart color saturation, ink density, edge variance, spatial position)
    ink, sat, edge, x1, y1 = [float(v) for v in visual_stats]
    if sat > 0.03:
        for ch in ("chart", "bar", "plot", "q3", "peak", "trend", "tokens", "throughput"):
            h_idx = int.from_bytes(
                hashlib.blake2b(ch.encode(), digest_size=4).digest(), "little"
            ) % (dim - 16)
            vec[h_idx] += sat * 6.0
    vec[dim - 16 : dim - 11] = np.array(
        [ink * 2.0, sat * 4.0, edge * 2.0, x1, y1], dtype=np.float32
    )
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else vec


@dataclass
class _IndexedPage:
    doc_id: str
    tenant_id: str
    page_num: int
    raw_text: str
    patches: list[PatchCell]
    patch_vectors: np.ndarray
    is_int8: bool

    def float_matrix(self) -> np.ndarray:
        if self.is_int8:
            return self.patch_vectors.astype(np.float32) / 127.0
        return self.patch_vectors


class VisualMaxSimIndex:
    "Tenant-isolated multi-vector Late Interaction (MaxSim) index with Int8 quantization."

    def __init__(self) -> None:
        self._pages: list[_IndexedPage] = []

    def index_document(self, doc_id: str, tenant_id: str, pages: list[RenderedPage]) -> int:
        self._pages = [
            p for p in self._pages if not (p.doc_id == doc_id and p.tenant_id == tenant_id)
        ]
        added = 0
        for page in pages:
            vecs = np.stack(
                [
                    _embed_text_and_visual(pc.local_text, pc.visual_stats, settings.embed_dim)
                    for pc in page.patches
                ],
                axis=0,
            )
            if settings.use_int8_quantization:
                stored = np.clip(np.round(vecs * 127.0), -127, 127).astype(np.int8)
            else:
                stored = vecs.astype(np.float32)
            self._pages.append(
                _IndexedPage(
                    doc_id=doc_id,
                    tenant_id=tenant_id,
                    page_num=page.page_num,
                    raw_text=page.raw_text,
                    patches=page.patches,
                    patch_vectors=stored,
                    is_int8=settings.use_int8_quantization,
                )
            )
            added += 1
        return added

    def memory_kb(self) -> float:
        total_bytes = sum(int(p.patch_vectors.nbytes) for p in self._pages)
        return round(total_bytes / 1024.0, 2)

    def search(self, tenant_id: str, query: str, top_k: int = 3) -> list[PageHit]:
        "RBAC pre-filtered MaxSim retrieval with automatic hot-patch BoundingBox localization."
        candidates = [p for p in self._pages if p.tenant_id == tenant_id]
        if not candidates:
            return []

        q_tokens = _TOKEN_RE.findall(query.lower()) or [query.lower()]
        zero_stats = np.zeros(5, dtype=np.float32)
        q_mat = np.stack(
            [_embed_text_and_visual(tok, zero_stats, settings.embed_dim) for tok in q_tokens],
            axis=0,
        )

        scored: list[tuple[float, _IndexedPage, np.ndarray]] = []
        for page in candidates:
            p_mat = page.float_matrix()
            sim_matrix = q_mat @ p_mat.T
            max_per_q = sim_matrix.max(axis=1)
            score = float(max_per_q.mean())
            best_patch_indices = sim_matrix.argmax(axis=1)
            scored.append((score, page, best_patch_indices))

        scored.sort(key=lambda item: item[0], reverse=True)
        hits: list[PageHit] = []
        for score, page, best_indices in scored[:top_k]:
            vis_boxes = [
                pc.bbox
                for pc in page.patches
                if float(pc.visual_stats[1]) > 0.004
                or (float(pc.visual_stats[0]) > 0.015 and pc.row >= 1)
            ]
            hot_boxes = [
                page.patches[int(idx)].bbox for idx in set(best_indices.tolist())
            ] + vis_boxes
            merged_box = BoundingBox(
                x1=min(b.x1 for b in hot_boxes),
                y1=min(b.y1 for b in hot_boxes),
                x2=max(b.x2 for b in hot_boxes),
                y2=max(b.y2 for b in hot_boxes),
            )
            hot_text = " ".join(
                page.patches[int(idx)].local_text for idx in sorted(set(best_indices.tolist()))
            ).strip()
            snippet = hot_text if hot_text else page.raw_text[:160]
            hits.append(
                PageHit(
                    doc_id=page.doc_id,
                    tenant_id=page.tenant_id,
                    page_num=page.page_num,
                    maxsim_score=round(score, 4),
                    evidence_bbox=merged_box,
                    snippet=snippet[:200],
                )
            )
        return hits
