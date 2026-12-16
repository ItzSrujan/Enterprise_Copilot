from functools import lru_cache
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from backend.app.core.config import settings
from backend.app.rag.config import rag_config
from backend.app.rag.reranking.base import BaseReranker
from backend.app.observability.tracing import trace_rag_component


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str, device: str, max_length: int) -> CrossEncoder:
    return CrossEncoder(
        model_name,
        device=device,
        max_length=max_length,
    )


class CrossEncoderReranker(BaseReranker):
    def __init__(self):
        self.model = _load_cross_encoder(
            settings.reranker_model,
            settings.reranker_device,
            settings.reranker_max_length,
        )
        
    @trace_rag_component(name="Reranking", run_type="chain")
    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_n: int = 5
    ) -> list[Document]:
        if not query.strip() or not documents or top_n <= 0:
            return []
        
        pairs = [
            (query, document.page_content)
            for document in documents
        ]
        
        scores = self.model.predict(
            pairs,
            show_progress_bar=rag_config.reranker_show_progress_bar,
        )
        
        ranked = sorted(
            zip(documents, scores),
            key = lambda item: float(item[1]),
            reverse = True
        )
        
        results = []
        
        for document, score in ranked[:top_n]:
            document.metadata["reranker_score"] = float(score)
            results.append(document)
        
        return results
    