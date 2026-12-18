import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ingestion.pdf_renderer import RenderedPage

_NUM_TOK = re.compile(r"\b\d+(?:\.\d+)?%?\b")


@dataclass(frozen=True)
class _TextDocPage:
    doc_id: str
    tenant_id: str
    page_num: int
    raw_text: str


class TextOnlyOCRBaseline:
    def __init__(self) -> None:
        self._pages: list[_TextDocPage] = []

    def index_document(self, doc_id: str, tenant_id: str, pages: list[RenderedPage]) -> None:
        self._pages = [
            p for p in self._pages if not (p.doc_id == doc_id and p.tenant_id == tenant_id)
        ]
        for p in pages:
            self._pages.append(_TextDocPage(doc_id, tenant_id, p.page_num, p.raw_text))

    def query_answer(self, tenant_id: str, query: str) -> tuple[int, str]:
        cands = [p for p in self._pages if p.tenant_id == tenant_id]
        if not cands:
            return -1, ""
        vec = TfidfVectorizer()
        mat = vec.fit_transform([p.raw_text if p.raw_text else "empty" for p in cands])
        sims = cosine_similarity(vec.transform([query]), mat)[0]
        best = cands[int(sims.argmax())]
        nums = _NUM_TOK.findall(best.raw_text)
        return best.page_num, f"Page {best.page_num}: {best.raw_text[:120]} (nums={nums})"
