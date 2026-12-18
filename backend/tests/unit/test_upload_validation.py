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



def test_load_csv_and_load_document(tmp_path):
    from pathlib import Path
    from backend.app.rag.ingestion.loaders import load_csv, load_document

    csv_file = tmp_path / "tickets.csv"
    csv_file.write_text(
        "ticket_id,subject,resolution\nTCK-101,MFA locked,Reset MFA factor in KeyGate\n",
        encoding="utf-8",
    )
    docs = load_document(Path(csv_file))
    assert len(docs) == 1
    assert "ticket_id: TCK-101" in docs[0].page_content
    assert docs[0].metadata["ticket_id"] == "TCK-101"
    assert docs[0].metadata["row"] == 1
    assert docs[0].metadata["page"] == 0
    assert load_csv(Path(csv_file))[0].page_content == docs[0].page_content


def test_upload_document_accepts_csv_with_tickets_classification(tmp_path, monkeypatch):
    import io
    from starlette.datastructures import UploadFile
    from backend.app.api.v1 import documents as doc_api

    monkeypatch.setattr(doc_api, "UPLOAD_DIR", tmp_path)
    fake_db = MagicMock()
    fake_db.query.return_value.filter.return_value.first.return_value = None
    fake_user = MagicMock(id=1)

    created_doc = MagicMock(id=10, file_name="support_tickets.csv", document_type="tickets", status="completed")
    monkeypatch.setattr(doc_api, "create_document", lambda **kw: created_doc)
    monkeypatch.setattr(doc_api, "ingest_document", lambda db, doc: doc)

    upload = UploadFile(
        filename="support_tickets.csv",
        file=io.BytesIO(b"ticket_id,subject\nTCK-1,Login error\n"),
    )
    result = doc_api.upload_document(
        file=upload,
        document_type="tickets",
        db=fake_db,
        current_user=fake_user,
    )
    assert result.document_type == "tickets"
    assert result.file_name == "support_tickets.csv"
