import re
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

_HEADING_RE = re.compile(r"^(?:\d+\.\s+[A-Z][^\n]{2,80}|[A-Z][A-Za-z0-9 ,/&:-]{3,60})$")


def _extract_section_heading(text: str) -> str | None:
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("Enterprise Knowledge") or stripped.startswith("Page "):
            continue
        if _HEADING_RE.match(stripped) and not stripped.endswith("."):
            return stripped
    return None


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150
) -> list[Document]:
    """
    Split documents into smaller retrieval-friendly chunks while preserving
    document titles and section headings in contextual metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
        separators = [
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )
    
    chunks = splitter.split_documents(documents)
    last_heading_by_file: dict[str, str] = {}
    for chunk in chunks:
        meta = dict(chunk.metadata or {})
        fname = str(meta.get("file_name") or meta.get("source") or "")
        detected = _extract_section_heading(chunk.page_content)
        if detected:
            last_heading_by_file[fname] = detected
            meta["section_heading"] = detected
        elif fname in last_heading_by_file:
            meta["section_heading"] = last_heading_by_file[fname]
        chunk.metadata = meta

    return chunks