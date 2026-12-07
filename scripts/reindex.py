import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings
from backend.app.db.session import SessionLocal
from backend.app.models.chunk import Chunk
from backend.app.models.document import Document
from backend.app.rag.embeddings.factory import get_embeddings
from backend.app.rag.retrieval.hybrid import refresh_hybrid_retrievers
from scripts.ingest import (
    _load_clean_chunk,
    calculate_file_hash,
    normalize_file_path,
)

logger = logging.getLogger(__name__)


def _chunks_match(existing_chunks: list[Chunk], generated_chunks: list) -> bool:
    """Compare persisted Chunk contents with newly generated chunks."""
    if len(existing_chunks) != len(generated_chunks):
        return False
    for db_ch, gen_ch in zip(existing_chunks, generated_chunks):
        if " ".join(db_ch.content.split()) != " ".join(gen_ch.page_content.split()):
            return False
    return True


def reindex_corpus(
    data_dir: str = "data/documents",
    dry_run: bool = False,
    prune_stale: bool = False,
    db: Session | None = None,
) -> dict[str, Any]:
    """
    Idempotently synchronize source PDFs under `data_dir` with PostgreSQL `documents`
    and `chunks` tables, preserving canonical Chunk IDs for unchanged chunks.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    pdf_files = sorted(root.rglob("*.pdf"))
    own_session = db is None
    session = db or SessionLocal()

    report: dict[str, Any] = {
        "dry_run": dry_run,
        "files_discovered": len(pdf_files),
        "unchanged_documents": 0,
        "new_documents": 0,
        "updated_documents": 0,
        "backfilled_documents": 0,
        "duplicate_content_skipped": [],
        "stale_records_detected": [],
        "stale_records_pruned": 0,
        "chunks_inserted": 0,
        "chunks_deleted": 0,
        "chunks_preserved": 0,
        "failed_files": [],
        "changes_required": False,
    }

    try:
        existing_docs = session.execute(select(Document)).scalars().all()
        docs_by_path = {normalize_file_path(d.file_path): d for d in existing_docs}
        docs_by_hash = {d.content_hash: d for d in existing_docs}

        existing_chunks = session.execute(select(Chunk).order_by(Chunk.id.asc())).scalars().all()
        chunks_by_path: dict[str, list[Chunk]] = {}
        for ch in existing_chunks:
            chunks_by_path.setdefault(normalize_file_path(ch.file_path), []).append(ch)

        disk_paths = {normalize_file_path(p) for p in pdf_files}
        embeddings = None
        seen_hashes_in_run: dict[str, str] = {}

        for pdf_path in pdf_files:
            rel_path = normalize_file_path(pdf_path)
            try:
                content_hash = calculate_file_hash(pdf_path)
                doc_by_path = docs_by_path.get(rel_path)
                doc_by_hash = docs_by_hash.get(content_hash)
                file_chunks = chunks_by_path.get(rel_path, [])

                # Duplicate content already handled by another path in DB or this run
                if content_hash in seen_hashes_in_run and seen_hashes_in_run[content_hash] != rel_path:
                    report["duplicate_content_skipped"].append({
                        "file_path": rel_path,
                        "duplicate_of": seen_hashes_in_run[content_hash],
                        "content_hash": content_hash,
                    })
                    if file_chunks:
                        report["chunks_preserved"] += len(file_chunks)
                    continue

                if doc_by_hash is not None and normalize_file_path(doc_by_hash.file_path) != rel_path:
                    report["duplicate_content_skipped"].append({
                        "file_path": rel_path,
                        "duplicate_of": normalize_file_path(doc_by_hash.file_path),
                        "content_hash": content_hash,
                    })
                    if file_chunks:
                        report["chunks_preserved"] += len(file_chunks)
                    continue

                seen_hashes_in_run[content_hash] = rel_path
                generated_chunks = _load_clean_chunk(pdf_path)
                if not generated_chunks:
                    raise ValueError(f"No chunks generated from '{rel_path}'.")

                # Case 1: Existing Document + matching hash + matching chunks -> NO-OP
                if (
                    doc_by_path is not None
                    and doc_by_path.content_hash == content_hash
                    and doc_by_path.status == "completed"
                    and _chunks_match(file_chunks, generated_chunks)
                ):
                    report["unchanged_documents"] += 1
                    report["chunks_preserved"] += len(file_chunks)
                    continue

                # Case 2: No Document record yet, but persisted chunks already match generated chunks
                if doc_by_path is None and file_chunks and _chunks_match(file_chunks, generated_chunks):
                    report["changes_required"] = True
                    report["backfilled_documents"] += 1
                    report["chunks_preserved"] += len(file_chunks)
                    if not dry_run:
                        doc_record = Document(
                            file_name=pdf_path.name,
                            file_path=rel_path,
                            document_type=pdf_path.parent.name,
                            status="completed",
                            chunk_count=len(file_chunks),
                            content_hash=content_hash,
                        )
                        session.add(doc_record)
                        session.commit()
                        session.refresh(doc_record)
                        docs_by_path[rel_path] = doc_record
                        docs_by_hash[content_hash] = doc_record
                    continue

                # Case 3: Modified document OR new document needing chunk embedding & persistence
                is_update = doc_by_path is not None or bool(file_chunks)
                report["changes_required"] = True
                if is_update:
                    report["updated_documents"] += 1
                    report["chunks_deleted"] += len(file_chunks)
                else:
                    report["new_documents"] += 1
                report["chunks_inserted"] += len(generated_chunks)

                if dry_run:
                    continue

                # Compute embeddings BEFORE deleting old chunks so failure preserves old data
                if embeddings is None:
                    embeddings = get_embeddings()
                texts = [c.page_content for c in generated_chunks]
                vectors = embeddings.embed_documents(texts)

                if file_chunks:
                    session.execute(delete(Chunk).where(Chunk.file_path == rel_path))

                new_chunk_records = [
                    Chunk(
                        content=c.page_content,
                        embedding=vec,
                        file_name=c.metadata.get("file_name", pdf_path.name),
                        file_path=rel_path,
                        document_type=c.metadata.get("document_type", pdf_path.parent.name),
                        page=c.metadata.get("page", 0),
                        meta_data=dict(c.metadata),
                    )
                    for c, vec in zip(generated_chunks, vectors)
                ]
                session.add_all(new_chunk_records)

                if doc_by_path is not None:
                    doc_by_path.file_name = pdf_path.name
                    doc_by_path.document_type = pdf_path.parent.name
                    doc_by_path.status = "completed"
                    doc_by_path.chunk_count = len(new_chunk_records)
                    doc_by_path.error_message = None
                    doc_by_path.content_hash = content_hash
                else:
                    doc_record = Document(
                        file_name=pdf_path.name,
                        file_path=rel_path,
                        document_type=pdf_path.parent.name,
                        status="completed",
                        chunk_count=len(new_chunk_records),
                        content_hash=content_hash,
                    )
                    session.add(doc_record)
                    docs_by_path[rel_path] = doc_record
                    docs_by_hash[content_hash] = doc_record

                session.commit()

            except Exception as exc:
                session.rollback()
                logger.exception("Failed to reindex %s", rel_path)
                report["failed_files"].append({"file_path": rel_path, "error": str(exc)})

        # Detect stale records whose file_path is no longer on disk
        stale_paths = sorted((set(docs_by_path.keys()) | set(chunks_by_path.keys())) - disk_paths)
        for sp in stale_paths:
            report["stale_records_detected"].append(sp)
            if prune_stale:
                report["changes_required"] = True
                if not dry_run:
                    try:
                        del_chunks = session.execute(delete(Chunk).where(Chunk.file_path == sp)).rowcount or 0
                        session.execute(delete(Document).where(Document.file_path == sp))
                        session.commit()
                        report["chunks_deleted"] += del_chunks
                        report["stale_records_pruned"] += 1
                    except Exception:
                        session.rollback()
                        raise

        if not dry_run and (report["chunks_inserted"] > 0 or report["chunks_deleted"] > 0):
            refresh_hybrid_retrievers()

        return report
    finally:
        if own_session:
            session.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Idempotently reindex PDF documents in PostgreSQL.")
    parser.add_argument("--data-dir", default="data/documents", help="Directory containing PDFs.")
    parser.add_argument("--dry-run", action="store_true", help="Report planned changes without modifying PostgreSQL.")
    parser.add_argument("--prune-stale", action="store_true", help="Delete DB records whose source files no longer exist on disk.")
    args = parser.parse_args()

    print(f"Target database: {settings.database_url}")
    print(f"Mode: {'DRY RUN' if args.dry_run else 'LIVE WRITE'} | prune_stale={args.prune_stale}")
    report = reindex_corpus(
        data_dir=args.data_dir,
        dry_run=args.dry_run,
        prune_stale=args.prune_stale,
    )

    print("\n=== REINDEX REPORT ===")
    for k, v in report.items():
        print(f"  {k}: {v}")
    if not report["changes_required"]:
        print("\nNo changes required.")


if __name__ == "__main__":
    main()
