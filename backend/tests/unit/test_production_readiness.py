from fastapi.testclient import TestClient

from backend.app.api.v1 import chat as chat_api
from backend.app.api.v1.health import (
    get_model_readiness,
    readiness_check,
    health_check,
    update_model_readiness,
)
from backend.app.auth.dependencies import get_current_user
from backend.app.db.session import get_db
from backend.app.main import app
from backend.app.models.user import User


def test_health_liveness_independent_of_readiness_and_503_until_ready():
    original = get_model_readiness()
    try:
        update_model_readiness(status="warming", embedding_ready=False, reranker_ready=False, error=None)
        assert health_check()["status"] == "healthy"
        resp_warming = readiness_check()
        assert resp_warming.status_code == 503

        update_model_readiness(status="degraded", embedding_ready=True, reranker_ready=False, error="RuntimeError")
        assert health_check()["status"] == "healthy"
        resp_degraded = readiness_check()
        assert resp_degraded.status_code == 503

        update_model_readiness(status="ready", embedding_ready=True, reranker_ready=True, reranker_device="cuda", error=None)
        resp_ready = readiness_check()
        assert resp_ready.status_code == 200
    finally:
        update_model_readiness(**original)


def test_chat_endpoint_failure_recovery_hides_internal_secrets(monkeypatch):
    class FailingPipeline:
        def __init__(self, exc):
            self._exc = exc

        def run(self, **kwargs):
            raise self._exc

    from types import SimpleNamespace

    fake_user = SimpleNamespace(id=1, email="qa@example.com", role="employee")
    app.dependency_overrides[get_current_user] = lambda: fake_user
    app.dependency_overrides[get_db] = lambda: None
    try:
        client = TestClient(app)
        for exc in (
            TimeoutError("OpenRouter timeout secret_key=sk-test-123"),
            RuntimeError("429 Too Many Requests: rate limit exceeded"),
            RuntimeError("401 Unauthorized: invalid api key sk-test-999"),
        ):
            monkeypatch.setattr(chat_api, "get_rag_pipeline", lambda e=exc: FailingPipeline(e))
            resp = client.post("/api/v1/chat", json={"question": "Test failure"})
            assert resp.status_code == 503
            body = resp.json()["detail"]
            assert "sk-test" not in body
            assert "Traceback" not in body
            assert "temporarily unavailable" in body.lower()
    finally:
        app.dependency_overrides.clear()
