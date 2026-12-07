import argparse
import hashlib
import logging
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings
from backend.app.db.session import SessionLocal
from backend.app.models.chunk import Chunk
from backend.app.models.document import Document
from backend.app.rag.embeddings.factory import get_embeddings
from backend.app.rag.ingestion.chunker import chunk_documents
from backend.app.rag.ingestion.cleaner import clean_documents
from backend.app.rag.ingestion.loaders import load_pdf
from backend.app.rag.ingestion.metadata import enrich_metadata
from backend.app.rag.retrieval.hybrid import refresh_hybrid_retrievers

logger = logging.getLogger(__name__)


def calculate_file_hash(file_path: Path) -> str:
    """Calculate SHA-256 hash of a file without loading it all into memory."""
    sha256 = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            sha256.update(block)
    return sha256.hexdigest()


def normalize_file_path(file_path: str | Path) -> str:
    """Normalize relative path separators consistently with Windows/POSIX storage."""
    return str(Path(file_path))


def _load_clean_chunk(pdf_path: Path) -> list:
    docs = load_pdf(pdf_path)
    for d in docs:
        d.metadata["file_path"] = normalize_file_path(pdf_path)
        d.metadata["file_name"] = pdf_path.name
    docs = clean_documents(docs)
    docs = enrich_metadata(docs)
    return chunk_documents(docs)


def ingest_directory(
    data_dir: str = "data/documents",
    dry_run: bool = False,
    db: Session | None = None,
) -> dict[str, Any]:
    """
    Discover PDFs under `data_dir`, parse/clean/chunk/embed them, and persist
    missing Document and Chunk records into PostgreSQL without duplicating existing records.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    pdf_files = sorted(root.rglob("*.pdf"))
    own_session = db is None
    session = db or SessionLocal()

    stats: dict[str, Any] = {
        "dry_run": dry_run,
        "files_discovered": len(pdf_files),
        "documents_created": 0,
        "documents_skipped_existing": 0,
        "documents_skipped_duplicate_hash": 0,
        "chunks_inserted": 0,
        "chunks_preserved": 0,
        "failed_files": [],
    }

    try:
        existing_docs = session.execute(select(Document)).scalars().all()
        docs_by_hash = {d.content_hash: d for d in existing_docs}
        docs_by_path = {normalize_file_path(d.file_path): d for d in existing_docs}

        existing_chunks = session.execute(select(Chunk).order_by(Chunk.id.asc())).scalars().all()
        chunks_by_path: dict[str, list[Chunk]] = {}
        for ch in existing_chunks:
            chunks_by_path.setdefault(normalize_file_path(ch.file_path), []).append(ch)

        embeddings = None

        for pdf_path in pdf_files:
            rel_path = normalize_file_path(pdf_path)
            try:
                content_hash = calculate_file_hash(pdf_path)

                if content_hash in docs_by_hash:
                    existing_doc = docs_by_hash[content_hash]
                    if normalize_file_path(existing_doc.file_path) == rel_path:
                        stats["documents_skipped_existing"] += 1
                    else:
                        stats["documents_skipped_duplicate_hash"] += 1
                    continue

                if rel_path in docs_by_path:
                    stats["documents_skipped_existing"] += 1
                    continue

                existing_file_chunks = chunks_by_path.get(rel_path, [])
                generated_chunks = _load_clean_chunk(pdf_path)
                if not generated_chunks:
                    raise ValueError(f"No chunks generated from '{rel_path}'.")

                if dry_run:
                    stats["documents_created"] += 1
                    if existing_file_chunks:
                        stats["chunks_preserved"] += len(existing_file_chunks)
                    else:
                        stats["chunks_inserted"] += len(generated_chunks)
                    docs_by_hash[content_hash] = Document(
                        file_name=pdf_path.name,
                        file_path=rel_path,
                        document_type=pdf_path.parent.name,
                        status="completed",
                        chunk_count=len(existing_file_chunks) or len(generated_chunks),
                        content_hash=content_hash,
                    )
                    continue

                if existing_file_chunks:
                    doc_record = Document(
                        file_name=pdf_path.name,
                        file_path=rel_path,
                        document_type=pdf_path.parent.name,
                        status="completed",
                        chunk_count=len(existing_file_chunks),
                        content_hash=content_hash,
                    )
                    session.add(doc_record)
                    session.commit()
                    session.refresh(doc_record)
                    docs_by_hash[content_hash] = doc_record
                    docs_by_path[rel_path] = doc_record
                    stats["documents_created"] += 1
                    stats["chunks_preserved"] += len(existing_file_chunks)
                    continue

                if embeddings is None:
                    embeddings = get_embeddings()

                texts = [c.page_content for c in generated_chunks]
                vectors = embeddings.embed_documents(texts)

                doc_record = Document(
                    file_name=pdf_path.name,
                    file_path=rel_path,
                    document_type=pdf_path.parent.name,
                    status="completed",
                    chunk_count=len(generated_chunks),
                    content_hash=content_hash,
                )
                session.add(doc_record)

                chunk_records = [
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
                session.add_all(chunk_records)
                session.commit()
                session.refresh(doc_record)

                docs_by_hash[content_hash] = doc_record
                docs_by_path[rel_path] = doc_record
                stats["documents_created"] += 1
                stats["chunks_inserted"] += len(chunk_records)

            except Exception as exc:
                session.rollback()
                logger.exception("Failed to ingest %s", rel_path)
                stats["failed_files"].append({"file_path": rel_path, "error": str(exc)})

        if not dry_run and stats["chunks_inserted"] > 0:
            refresh_hybrid_retrievers()

        return stats
    finally:
        if own_session:
            session.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDF documents into PostgreSQL.")
    parser.add_argument("--data-dir", default="data/documents", help="Directory containing PDFs.")
    parser.add_argument("--dry-run", action="store_true", help="Report planned changes without writing to PostgreSQL.")
    args = parser.parse_args()

    print(f"Target database: {settings.database_url}")
    print(f"Mode: {'DRY RUN' if args.dry_run else 'LIVE WRITE'}")
    report = ingest_directory(data_dir=args.data_dir, dry_run=args.dry_run)

    print("\n=== INGESTION REPORT ===")
    for k, v in report.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
