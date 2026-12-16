import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from backend.app.models.chunk import Chunk
from backend.app.models.document import Document as DocumentModel
from backend.app.rag.retrieval.bm25 import BM25Retriever
from backend.app.rag.retrieval.fusion import reciprocal_rank_fusion
from backend.app.rag.retrieval.hybrid import HybridRetriever, refresh_hybrid_retrievers
from backend.app.rag.retrieval.tickets import TicketRetriever
from backend.app.rag.retrieval.vector import chunk_to_document, load_persisted_chunks
from backend.app.services.document_service import delete_document, ingest_document
from scripts.ingest import ingest_directory
from scripts.reindex import reindex_corpus


def _make_fake_chunk(chunk_id: int, content: str, file_name: str = "policy.pdf", page: int = 0) -> Chunk:
    return Chunk(
        id=chunk_id,
        content=content,
        embedding=[0.01] * 384,
        file_name=file_name,
        file_path=f"data/documents/policies/{file_name}",
        document_type="policies",
        page=page,
        meta_data={"file_name": file_name, "page": page, "custom_key": "preserved"},
    )


def _mock_session_factory(chunks_sequence: list[list[Chunk]]):
    call_idx = {"i": 0}

    def factory():
        idx = min(call_idx["i"], len(chunks_sequence) - 1)
        rows = chunks_sequence[idx]
        call_idx["i"] += 1

        session = MagicMock()
        session.__enter__ = MagicMock(return_value=session)
        session.__exit__ = MagicMock(return_value=False)
        scalars = MagicMock()
        scalars.all.return_value = rows
        execute_res = MagicMock()
        execute_res.scalars.return_value = scalars
        session.execute.return_value = execute_res
        return session

    return factory


def test_1_2_bm25_loads_persisted_chunks_with_canonical_chunk_id():
    chunks = [
        _make_fake_chunk(10, "UPI pending payment reconciliation steps."),
        _make_fake_chunk(25, "SLA P2 initial response target is 1 hour.", file_name="sla_policy.pdf"),
    ]
    factory = _mock_session_factory([chunks])
    hr = HybridRetriever(session_factory=factory)

    assert len(hr.documents) == 2
    results = hr.bm25_retriever.search("UPI pending reconciliation", k=2)
    assert len(results) == 2
    assert all(isinstance(d.metadata.get("chunk_id"), int) for d in results)
    assert results[0].metadata["chunk_id"] == 10
    assert results[0].metadata["custom_key"] == "preserved"


def test_3_vector_and_bm25_return_matching_ids_for_same_chunk():
    ch = _make_fake_chunk(42, "Failed payment reversal takes 5 business days.", file_name="reversal.pdf")
    vec_doc = chunk_to_document(ch)
    hr = HybridRetriever(session_factory=_mock_session_factory([[ch]]))
    bm25_doc = hr.bm25_retriever.search("reversal 5 business days", k=1)[0]

    assert vec_doc.metadata["chunk_id"] == bm25_doc.metadata["chunk_id"] == 42


def test_4_bm25_does_not_return_disk_only_documents():
    # Only chunk 7 is in PostgreSQL; disk PDFs (like updated_payment_reversal_policy) are NOT in DB
    db_chunk = _make_fake_chunk(7, "Order management lifecycle states.", file_name="order_management.pdf")
    hr = HybridRetriever(data_path="data/documents", session_factory=_mock_session_factory([[db_chunk]]))

    assert len(hr.documents) == 1
    results = hr.bm25_retriever.search("cryptocurrency or reversal 5 business days", k=5)
    assert all(d.metadata["chunk_id"] == 7 for d in results)


def test_5_empty_postgres_corpus_handled_safely():
    hr = HybridRetriever(session_factory=_mock_session_factory([[]]))
    assert hr.documents == []
    assert hr.bm25_retriever.search("any query", k=5) == []

    with patch("backend.app.rag.retrieval.hybrid.similarity_search", return_value=[]):
        assert hr.search("any query", k=5) == []


def test_6_7_bm25_refresh_includes_new_and_removes_deleted_chunks():
    ch0 = _make_fake_chunk(0, "General shipping delivery guide.", file_name="shipping.pdf")
    ch1 = _make_fake_chunk(1, "Original payment policy content.", file_name="payment_policy.pdf")
    ch2 = _make_fake_chunk(2, "New reversal policy 5 business days.", file_name="reversal.pdf")

    factory = _mock_session_factory([
        [ch0, ch1],          # init
        [ch0, ch1, ch2],     # after insert
        [ch0, ch2],          # after ch1 deleted
    ])
    hr = HybridRetriever(session_factory=factory)
    assert [d.metadata["chunk_id"] for d in hr.documents] == [0, 1]

    hr.refresh()
    assert [d.metadata["chunk_id"] for d in hr.documents] == [0, 1, 2]
    assert hr.bm25_retriever.search("reversal 5 business days", k=1)[0].metadata["chunk_id"] == 2

    hr.refresh()
    assert [d.metadata["chunk_id"] for d in hr.documents] == [0, 2]
    assert 1 not in [d.metadata["chunk_id"] for d in hr.bm25_retriever.search("Original payment policy", k=5)]


def test_8_failed_db_refresh_does_not_corrupt_existing_bm25_index():
    ch1 = _make_fake_chunk(10, "Payment troubleshooting runbook.", file_name="payment_troubleshooting.pdf")
    calls = {"n": 0}

    def flaky_factory():
        calls["n"] += 1
        if calls["n"] == 1:
            return _mock_session_factory([[ch1]])()
        raise RuntimeError("PostgreSQL connection dropped")

    hr = HybridRetriever(session_factory=flaky_factory)
    try:
        hr.refresh()
        assert False, "Expected RuntimeError on failed DB refresh"
    except RuntimeError:
        pass

    # Existing BM25 index remains intact and searchable
    res = hr.bm25_retriever.search("Payment troubleshooting", k=1)
    assert len(res) == 1
    assert res[0].metadata["chunk_id"] == 10


def test_9_concurrent_refresh_and_search_are_safe():
    ch1 = _make_fake_chunk(1, "Alpha payment policy.")
    ch2 = _make_fake_chunk(2, "Beta refund policy.")
    factory = _mock_session_factory([[ch1], [ch1, ch2]])
    hr = HybridRetriever(session_factory=factory)

    errors = []

    def do_refresh():
        try:
            for _ in range(10):
                hr.refresh()
        except Exception as exc:
            errors.append(exc)

    def do_search():
        try:
            for _ in range(20):
                res = hr.bm25_retriever.search("policy", k=2)
                assert all(isinstance(d.metadata.get("chunk_id"), int) for d in res)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=do_refresh)
    t2 = threading.Thread(target=do_search)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert errors == []


def test_10_ticket_retrieval_keeps_chunk_id_none():
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "tickets.csv")
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            f.write("ticket_id,issue,resolution,category,status\n")
            f.write("TKT-101,UPI payment pending for 20 minutes,Wait 15 minutes and verify bank status,payments,open\n")
        tkt = TicketRetriever(csv_path)
        hits = tkt.search("UPI payment pending", k=3)
        assert len(hits) > 0
        for doc in hits:
            assert doc.metadata["source_type"] == "support_ticket"
            assert doc.metadata["ticket_id"].startswith("TKT-")
            assert doc.metadata.get("chunk_id") is None


def test_11_12_rrf_preserves_chunk_ids_and_separates_tickets():
    vec_doc = Document(page_content="Pending UPI check.", metadata={"chunk_id": 9, "file_name": "payment_gateway.pdf"})
    bm25_doc = Document(page_content="Pending UPI check.", metadata={"chunk_id": 9, "file_name": "payment_gateway.pdf"})
    tkt1 = Document(page_content="Ticket TKT-1002", metadata={"source_type": "support_ticket", "ticket_id": "TKT-1002", "chunk_id": None})
    tkt2 = Document(page_content="Ticket TKT-1009", metadata={"source_type": "support_ticket", "ticket_id": "TKT-1009", "chunk_id": None})

    fused = reciprocal_rank_fusion([[vec_doc], [bm25_doc, tkt1, tkt2]])
    assert len(fused) == 3  # chunk 9 fused once; both tickets preserved separately
    assert fused[0].metadata["chunk_id"] == 9
    ticket_ids = {d.metadata.get("ticket_id") for d in fused[1:]}
    assert ticket_ids == {"TKT-1002", "TKT-1009"}


def test_13_14_15_16_ingest_and_reindex_dedup_modify_preserve_and_idempotency():
    with tempfile.TemporaryDirectory() as tmpdir:
        pol_dir = Path(tmpdir) / "policies"
        pol_dir.mkdir(parents=True)
        pdf_a = pol_dir / "a.pdf"
        pdf_a_dup = pol_dir / "a_copy.pdf"
        pdf_a.write_bytes(b"%PDF-1.4 fake bytes A")
        pdf_a_dup.write_bytes(b"%PDF-1.4 fake bytes A")

        # In-memory simulated DB state via mock session
        db_docs: list[DocumentModel] = []
        db_chunks: list[Chunk] = []
        next_ids = {"doc": 1, "chunk": 100}

        def make_fake_chunks(path: Path):
            raw = path.read_bytes().decode("utf-8", errors="ignore")
            return [Document(page_content=f"Content of {raw}", metadata={"file_name": path.name, "file_path": str(path), "document_type": "policies", "page": 0})]

        fake_emb = MagicMock()
        fake_emb.embed_documents.side_effect = lambda texts: [[0.1] * 384 for _ in texts]

        session = MagicMock()

        def exec_side_effect(stmt):
            sql_str = str(stmt)
            res = MagicMock()
            sc = MagicMock()
            if "FROM documents" in sql_str and "DELETE" not in sql_str:
                sc.all.return_value = list(db_docs)
            elif "FROM chunks" in sql_str and "DELETE" not in sql_str:
                sc.all.return_value = list(db_chunks)
            elif "DELETE FROM chunks" in sql_str:
                # remove chunks for updated path
                db_chunks[:] = [c for c in db_chunks if c.file_path != str(pdf_a)]
            res.scalars.return_value = sc
            return res

        def add_side_effect(obj):
            if isinstance(obj, DocumentModel):
                obj.id = next_ids["doc"]
                next_ids["doc"] += 1
                db_docs.append(obj)
            elif isinstance(obj, Chunk):
                obj.id = next_ids["chunk"]
                next_ids["chunk"] += 1
                db_chunks.append(obj)

        def add_all_side_effect(objs):
            for o in objs:
                add_side_effect(o)

        session.execute.side_effect = exec_side_effect
        session.add.side_effect = add_side_effect
        session.add_all.side_effect = add_all_side_effect

        with patch("scripts.ingest._load_clean_chunk", side_effect=make_fake_chunks), \
             patch("scripts.reindex._load_clean_chunk", side_effect=make_fake_chunks), \
             patch("scripts.ingest.get_embeddings", return_value=fake_emb), \
             patch("scripts.reindex.get_embeddings", return_value=fake_emb), \
             patch("scripts.ingest.refresh_hybrid_retrievers"), \
             patch("scripts.reindex.refresh_hybrid_retrievers"):
            # 13. Repeated ingestion avoids duplicates
            r1 = ingest_directory(data_dir=tmpdir, dry_run=False, db=session)
            assert r1["documents_created"] == 1
            assert r1["documents_skipped_duplicate_hash"] == 1
            assert r1["chunks_inserted"] == 1
            initial_chunk_id = db_chunks[0].id

            r2 = ingest_directory(data_dir=tmpdir, dry_run=False, db=session)
            assert r2["documents_created"] == 0
            assert r2["chunks_inserted"] == 0

            # 16. Repeated reindex is idempotent and preserves IDs (15)
            rx1 = reindex_corpus(data_dir=tmpdir, dry_run=False, db=session)
            assert rx1["unchanged_documents"] == 1
            assert rx1["changes_required"] is False
            assert db_chunks[0].id == initial_chunk_id

            # 14. Modify pdf_a -> reindex detects modification and updates chunks
            pdf_a.write_bytes(b"%PDF-1.4 fake bytes A MODIFIED")
            rx2 = reindex_corpus(data_dir=tmpdir, dry_run=False, db=session)
            assert rx2["updated_documents"] == 1
            assert rx2["chunks_deleted"] == 1
            assert rx2["chunks_inserted"] == 1
            assert "MODIFIED" in db_chunks[0].content


def test_17_failed_document_ingestion_rolls_back_and_does_not_refresh_bm25():
    mock_db = MagicMock()
    doc = DocumentModel(
        id=1,
        file_name="broken.pdf",
        file_path="data/documents/policies/broken.pdf",
        document_type="policies",
        status="pending",
        chunk_count=0,
        content_hash="abc",
    )
    mock_db.get.return_value = doc

    with patch("backend.app.services.document_service.load_pdf", side_effect=ValueError("Corrupt PDF")), \
         patch("backend.app.services.document_service.refresh_hybrid_retrievers") as mock_refresh:
        try:
            ingest_document(mock_db, doc)
            assert False, "Expected ValueError"
        except ValueError:
            pass

    mock_db.rollback.assert_called_once()
    mock_refresh.assert_not_called()
    assert doc.status == "failed"


def test_delete_document_refreshes_bm25_only_after_commit():
    mock_db = MagicMock()
    doc = DocumentModel(
        id=5,
        file_name="to_delete.pdf",
        file_path="non_existent_for_test.pdf",
        document_type="policies",
        status="completed",
        chunk_count=1,
        content_hash="def",
    )
    mock_db.get.return_value = doc

    with patch("backend.app.services.document_service.refresh_hybrid_retrievers") as mock_refresh:
        ok = delete_document(mock_db, 5)
        assert ok is True
        mock_db.commit.assert_called_once()
        mock_refresh.assert_called_once()
