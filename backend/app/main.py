import logging
import threading
import time
from contextlib import asynccontextmanager

from backend.app.observability.langsmith import initialize_langsmith

# Initialize LangSmith tracing exactly once before importing modules that might instantiate LangChain components
langsmith_enabled = initialize_langsmith()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.api.router import api_router
from backend.app.api.v1.health import update_model_readiness
from backend.app.core.config import settings

logger = logging.getLogger(__name__)
_stop_event = threading.Event()


def _prewarm_rag_models() -> None:
    """Safely pre-warm embedding and CrossEncoder models in a background thread."""
    t0 = time.perf_counter()
    try:
        from backend.app.api.v1.chat import get_rag_pipeline
        from backend.app.rag.embeddings.factory import get_embeddings

        if _stop_event.is_set():
            return
        get_embeddings()
        update_model_readiness(embedding_ready=True)

        if _stop_event.is_set():
            return
        pipeline = get_rag_pipeline()
        reranker = getattr(getattr(pipeline, "retriever", None), "reranker", None)
        reranker_device = getattr(reranker, "device", None)
        elapsed = round(time.perf_counter() - t0, 2)
        update_model_readiness(
            reranker_ready=reranker is not None,
            reranker_device=reranker_device,
            status="ready",
            warmup_duration_s=elapsed,
            error=None,
        )
        logger.info("RAG models pre-warmed in %.2fs (reranker_device=%s)", elapsed, reranker_device)
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        update_model_readiness(
            status="degraded",
            warmup_duration_s=elapsed,
            error=type(exc).__name__,
        )
        logger.warning("Model pre-warming failed (%s); lazy loading remains active.", type(exc).__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _stop_event.clear()
    worker = threading.Thread(target=_prewarm_rag_models, name="rag-prewarm", daemon=True)
    worker.start()
    try:
        yield
    finally:
        _stop_event.set()


app = FastAPI(
    title="Enterprise Knowledge & Support Copilot",
    description="An enterprise support assistant powered by RAG and LangChain.",
    version="1.0.0",
    lifespan=lifespan,
)
cors_origins = [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(api_router, prefix = "/api/v1")

@app.get("/", tags = ["Root"])
def root():
    return {
        "message": "Enterprise Knowledge & Support Copilot API",
        "status": "running",
        "langsmith_enabled": langsmith_enabled
    }