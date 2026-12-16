import io
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException, UploadFile

from backend.app.api.v1 import documents as documents_api
from backend.app.core.config import settings


def test_calculate_upload_hash_accepts_file_within_limit(monkeypatch):
    monkeypatch.setattr(settings, "max_upload_size_mb", 1)
    payload = b"%PDF-1.4\n" + (b"A" * 1024)
    upload = UploadFile(filename="sample.pdf", file=io.BytesIO(payload))

    digest = documents_api.calculate_upload_hash(upload, max_bytes=1024 * 1024)

    assert len(digest) == 64
    assert upload.file.tell() == 0


def test_calculate_upload_hash_rejects_oversized_file_with_413(monkeypatch):
    monkeypatch.setattr(settings, "max_upload_size_mb", 1)
    payload = b"B" * (1024 * 1024 + 1)
    upload = UploadFile(filename="too_large.pdf", file=io.BytesIO(payload))

    with pytest.raises(HTTPException) as exc_info:
        documents_api.calculate_upload_hash(upload, max_bytes=1024 * 1024)

    assert exc_info.value.status_code == 413
    assert "1 MB" in exc_info.value.detail


def test_upload_document_returns_413_before_saving_or_creating_record(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "max_upload_size_mb", 1)
    monkeypatch.setattr(documents_api, "UPLOAD_DIR", tmp_path)

    payload = b"C" * (1024 * 1024 + 10)
    upload = UploadFile(filename="oversized.pdf", file=io.BytesIO(payload))
    mock_db = MagicMock()
    mock_user = MagicMock(id=1)

    with pytest.raises(HTTPException) as exc_info:
        documents_api.upload_document(
            file=upload,
            document_type="policies",
            db=mock_db,
            current_user=mock_user,
        )

    assert exc_info.value.status_code == 413
    mock_db.query.assert_not_called()
    assert list(tmp_path.rglob("*")) == []
