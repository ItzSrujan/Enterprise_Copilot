import threading
from typing import Any
from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter(tags=["Health"])

_readiness_lock = threading.Lock()
MODEL_READINESS: dict[str, Any] = {
    "status": "warming",
    "embedding_ready": False,
    "reranker_ready": False,
    "reranker_device": None,
    "warmup_duration_s": None,
    "error": None,
}


def update_model_readiness(**updates: Any) -> None:
    """Thread-safe update helper for startup model readiness state."""
    with _readiness_lock:
        MODEL_READINESS.update(updates)


def get_model_readiness() -> dict[str, Any]:
    """Thread-safe snapshot of current model readiness state."""
    with _readiness_lock:
        return dict(MODEL_READINESS)


@router.get("/health")
def health_check():
    """Fast non-blocking liveness probe (independent of model readiness)."""
    return {
        "status": "healthy",
        "service": "enterprise-knowledge-support-copilot",
    }


@router.get("/health/ready")
def readiness_check():
    """
    Report RAG model initialization readiness separately from liveness.
    Returns HTTP 200 only when status == 'ready', and HTTP 503 while warming or degraded.
    """
    snapshot = get_model_readiness()
    status_code = 200 if snapshot.get("status") == "ready" else 503
    return JSONResponse(
        status_code=status_code,
        content={
            "service": "enterprise-knowledge-support-copilot",
            **snapshot,
        },
    )