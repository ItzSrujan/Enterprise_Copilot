from collections.abc import Callable
from langchain_core.documents import Document
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db.session import SessionLocal
from backend.app.models import Chunk
from backend.app.rag.embeddings.factory import get_embeddings


def chunk_to_document(chunk: Chunk) -> Document:
    """
    Convert a persisted PostgreSQL Chunk record into a LangChain Document,
    preserving existing metadata and enforcing canonical chunk_id from primary key.
    """
    if chunk.id is None:
        raise ValueError("Persisted Chunk record must have a non-null primary key id.")

    metadata = dict(chunk.meta_data or {})
    metadata["file_name"] = chunk.file_name
    metadata["file_path"] = chunk.file_path
    metadata["document_type"] = chunk.document_type
    metadata["page"] = chunk.page
    metadata["chunk_id"] = chunk.id

    return Document(
        page_content=chunk.content,
        metadata=metadata,
    )


def load_persisted_chunks(
    session_factory: Callable[[], Session] = SessionLocal,
) -> list[Document]:
    """
    Load all persisted document chunks from PostgreSQL ordered by primary key.
    """
    with session_factory() as session:
        statement = select(Chunk).order_by(Chunk.id.asc())
        results = session.execute(statement).scalars().all()

    return [chunk_to_document(chunk) for chunk in results]


def store_chunk(documents: list[Document]) -> int:
    if not documents:
        return 0

    embeddings = get_embeddings()

    texts = [document.page_content for document in documents]
    vectors = embeddings.embed_documents(texts)

    records = []

    for docs, vector in zip(documents, vectors):
        metadata = docs.metadata

        record = Chunk(
            content=docs.page_content,
            embedding=vector,
            file_name=metadata.get("file_name", "unknown"),
            file_path=metadata.get("file_path", ""),
            document_type=metadata.get("document_type", "unknown"),
            page=metadata.get("page"),
            meta_data=metadata,
        )

        records.append(record)

    with SessionLocal() as session:
        session.add_all(records)
        session.commit()

    return len(records)


def similarity_search(
    query: str,
    k: int = 5,
) -> list[Document]:

    embeddings = get_embeddings()
    query_vector = embeddings.embed_query(query)

    with SessionLocal() as session:
        statement = (
            select(Chunk).order_by(
                Chunk.embedding.cosine_distance(query_vector)
            ).limit(k)
        )

        results = session.execute(statement).scalars().all()

    return [chunk_to_document(chunk) for chunk in results]
