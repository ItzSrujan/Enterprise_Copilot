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


from backend.app.rag.ingestion.chunker import _extract_section_heading


def load_persisted_chunks(
    session_factory: Callable[[], Session] = SessionLocal,
) -> list[Document]:
    """
    Load all persisted document chunks from PostgreSQL ordered by primary key,
    enriching missing section_heading metadata in file/chunk order.
    """
    with session_factory() as session:
        statement = select(Chunk).order_by(Chunk.id.asc())
        results = session.execute(statement).scalars().all()

    docs = [chunk_to_document(chunk) for chunk in results]
    last_heading_by_file: dict[str, str] = {}
    for doc in sorted(docs, key=lambda d: (str(d.metadata.get("file_name") or ""), int(d.metadata.get("chunk_id") or 0))):
        if doc.metadata.get("section_heading"):
            last_heading_by_file[str(doc.metadata.get("file_name") or "")] = str(doc.metadata["section_heading"])
            continue
        fname = str(doc.metadata.get("file_name") or "")
        detected = _extract_section_heading(doc.page_content)
        if detected:
            last_heading_by_file[fname] = detected
            doc.metadata["section_heading"] = detected
        elif fname in last_heading_by_file:
            doc.metadata["section_heading"] = last_heading_by_file[fname]

    return docs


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
            page=metadata.get("page") if metadata.get("page") is not None else 0,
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
    doc_type: str | None = None,
    file_name: str | None = None,
    query_vector: list[float] | None = None,
    session_factory: Callable[[], Session] = SessionLocal,
) -> list[Document]:
    if k <= 0:
        return []

    if query_vector is None:
        embeddings = get_embeddings()
        query_vector = embeddings.embed_query(query)

    distance_expr = Chunk.embedding.cosine_distance(query_vector)
    statement = select(Chunk, distance_expr.label("distance"))

    if doc_type:
        statement = statement.where(Chunk.document_type == doc_type)
    if file_name:
        statement = statement.where(Chunk.file_name == file_name)

    statement = statement.order_by(distance_expr).limit(k)

    with session_factory() as session:
        rows = session.execute(statement).all()

    documents = []
    for chunk, distance in rows:
        doc = chunk_to_document(chunk)
        if isinstance(distance, (int, float)):
            doc.metadata["vector_score"] = round(float(1.0 - distance), 6)
        documents.append(doc)
    return documents
