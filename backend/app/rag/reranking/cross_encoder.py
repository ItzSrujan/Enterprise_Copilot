import logging
import re
from functools import lru_cache
from pathlib import Path
import torch
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from backend.app.core.config import settings
from backend.app.rag.config import rag_config
from backend.app.rag.reranking.base import BaseReranker
from backend.app.observability.tracing import trace_rag_component

logger = logging.getLogger(__name__)


def resolve_reranker_device(
    requested_device: str | None = None,
    min_vram_mb: int | None = None,
) -> str:
    """
    Resolve reranker execution device from {"cpu", "cuda", "auto"} with safe CPU fallback.
    """
    raw = (requested_device if requested_device is not None else settings.reranker_device) or "cpu"
    normalized = raw.strip().lower()
    required_vram = min_vram_mb if min_vram_mb is not None else rag_config.reranker_min_vram_mb

    if normalized == "cpu":
        return "cpu"

    if normalized not in {"cuda", "auto"}:
        logger.warning("Unknown RERANKER_DEVICE=%r; falling back to 'cpu'.", raw)
        return "cpu"

    if not torch.cuda.is_available():
        if normalized == "cuda":
            logger.warning("RERANKER_DEVICE='cuda' requested, but CUDA is unavailable; falling back to 'cpu'.")
        return "cpu"

    try:
        free_bytes, _total_bytes = torch.cuda.mem_get_info()
        free_mb = free_bytes / (1024 * 1024)
        if free_mb < required_vram:
            logger.warning(
                "Insufficient free CUDA VRAM (%.0f MB < %d MB required); falling back to 'cpu'.",
                free_mb,
                required_vram,
            )
            return "cpu"
    except Exception as exc:
        logger.warning("Could not query CUDA VRAM (%s); falling back to 'cpu'.", exc)
        return "cpu"

    return "cuda"


@lru_cache(maxsize=4)
def _load_cross_encoder(
    model_name: str,
    device: str,
    max_length: int,
    use_fp16: bool = False,
) -> CrossEncoder:
    model_kwargs = {"torch_dtype": torch.float16} if (device.startswith("cuda") and use_fp16) else None
    try:
        model = CrossEncoder(
            model_name,
            device=device,
            max_length=max_length,
            model_kwargs=model_kwargs,
        )
    except TypeError:
        # Fallback for older sentence-transformers signatures without model_kwargs
        model = CrossEncoder(
            model_name,
            device=device,
            max_length=max_length,
        )
        if device.startswith("cuda") and use_fp16 and hasattr(model, "model"):
            model.model.half()
    return model


def _clean_document_title(file_name: str | None) -> str:
    if not file_name or not isinstance(file_name, str):
        return ""
    stem = Path(file_name.strip()).stem
    # Strip leading 32-char hex upload prefix if present (e.g. "<uuid>_DOC-ID_title")
    stem = re.sub(r"^[0-9a-f]{32}_", "", stem, flags=re.IGNORECASE)
    return stem.replace("_", " ").strip()


def format_reranker_passage(document: Document, enrich_context: bool = False) -> str:
    """
    Format a chunk document for CrossEncoder scoring.
    - Default (enrich_context=False): preserves `[section_heading]\\ncontent` behavior.
    - Enriched (enrich_context=True): prepends concise, deduplicated Document title,
      Type, and Section heading before the full chunk content.
    """
    meta = document.metadata or {}
    section_heading = meta.get("section_heading")
    heading_str = section_heading.strip() if isinstance(section_heading, str) and section_heading.strip() else ""

    if not enrich_context:
        if heading_str:
            return f"[{heading_str}]\n{document.page_content}"
        return document.page_content

    title = _clean_document_title(meta.get("file_name"))
    doc_type = meta.get("document_type")
    doc_type_str = (
        doc_type.strip()
        if isinstance(doc_type, str) and doc_type.strip() and doc_type.strip().lower() != "unknown"
        else ""
    )

    header_parts: list[str] = []
    if title:
        header_parts.append(f"Document: {title}")
    if doc_type_str:
        header_parts.append(f"Type: {doc_type_str}")
    if heading_str and heading_str.casefold() not in title.casefold():
        header_parts.append(f"Section: {heading_str}")

    if header_parts:
        return f"{' | '.join(header_parts)}\n{document.page_content}"
    return document.page_content


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    return "out of memory" in str(exc).lower()


class CrossEncoderReranker(BaseReranker):
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int | None = None,
        max_length: int | None = None,
        use_fp16: bool | None = None,
    ):
        self.model_name = model_name or settings.reranker_model
        self.device = resolve_reranker_device(device)
        self.max_length = max_length if max_length is not None else settings.reranker_max_length
        self.batch_size = batch_size if batch_size is not None else rag_config.reranker_batch_size
        self.use_fp16 = (
            (rag_config.reranker_use_fp16 if use_fp16 is None else use_fp16)
            and self.device.startswith("cuda")
        )
        self.model = _load_cross_encoder(
            self.model_name,
            self.device,
            self.max_length,
            self.use_fp16,
        )

    def _predict_scores(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int,
    ):
        try:
            with torch.inference_mode():
                return self.model.predict(
                    pairs,
                    batch_size=batch_size,
                    show_progress_bar=rag_config.reranker_show_progress_bar,
                )
        except TypeError:
            # Backward compatibility for mock models without batch_size kwarg
            with torch.inference_mode():
                return self.model.predict(
                    pairs,
                    show_progress_bar=rag_config.reranker_show_progress_bar,
                )

    @trace_rag_component(name="Reranking", run_type="chain")
    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_n: int = 5,
        enrich_context: bool | None = None,
        batch_size: int | None = None,
    ) -> list[Document]:
        if not query.strip() or not documents or top_n <= 0:
            return []

        use_enriched = (
            rag_config.enable_reranker_context_enrichment
            if enrich_context is None
            else enrich_context
        )
        effective_batch_size = max(
            1,
            batch_size if batch_size is not None else getattr(self, "batch_size", rag_config.reranker_batch_size),
        )
        effective_device = getattr(self, "device", "cpu")
        pairs = [
            (query, format_reranker_passage(document, enrich_context=use_enriched))
            for document in documents
        ]

        try:
            scores = self._predict_scores(pairs, batch_size=effective_batch_size)
        except RuntimeError as exc:
            if not (effective_device.startswith("cuda") and _is_cuda_oom(exc)):
                raise

            logger.warning(
                "CUDA OOM during CrossEncoder reranking (batch_size=%d); clearing cache and retrying.",
                effective_batch_size,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if effective_batch_size > 1:
                try:
                    scores = self._predict_scores(pairs, batch_size=1)
                except RuntimeError as retry_exc:
                    if not _is_cuda_oom(retry_exc):
                        raise
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    logger.warning("CUDA OOM persisted at batch_size=1; falling back to CPU.")
                    cpu_model = _load_cross_encoder(self.model_name, "cpu", self.max_length, False)
                    with torch.inference_mode():
                        scores = cpu_model.predict(
                            pairs,
                            batch_size=effective_batch_size,
                            show_progress_bar=rag_config.reranker_show_progress_bar,
                        )
            else:
                logger.warning("CUDA OOM at batch_size=1; falling back to CPU.")
                cpu_model = _load_cross_encoder(self.model_name, "cpu", self.max_length, False)
                with torch.inference_mode():
                    scores = cpu_model.predict(
                        pairs,
                        batch_size=1,
                        show_progress_bar=rag_config.reranker_show_progress_bar,
                    )
        
        ranked = sorted(
            zip(documents, scores),
            key = lambda item: float(item[1]),
            reverse = True
        )
        
        results = []
        
        for document, score in ranked[:top_n]:
            meta = dict(document.metadata or {})
            meta["reranker_score"] = float(score)
            results.append(Document(page_content=document.page_content, metadata=meta))
        
        return results
    