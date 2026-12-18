import csv
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

def load_pdf(file_path: Path) -> list[Document]:
    """
    Load a single PDF and return its pages as LangChain Documents.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found : {file_path}")
    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got {file_path}")
    
    loader = PyPDFLoader(str(file_path))
    docs = loader.load()
    return docs

def load_all_pdfs(data_path: str) -> list[Document]:
    """
    Recursively load all PDFs from the given directory.
    """
    root_path = Path(data_path)
    
    if not root_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")
    
    pdf_files = list(root_path.rglob("*.pdf"))
    
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found inside: {root_path}")
    
    all_docs = []
    
    for pdf_file in pdf_files:
        documents = load_pdf(pdf_file)
        
        for document in documents:
            document.metadata["file_name"] = pdf_file.name
            document.metadata["file_path"] = str(pdf_file)
        
        all_docs.extend(documents)
    
    return all_docs     



def load_csv(file_path: Path) -> list[Document]:
    """
    Load a CSV file row-by-row into LangChain Documents.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found : {file_path}")
    if file_path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a CSV file, got {file_path}")

    docs: list[Document] = []
    with file_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader, start=1):
            parts = [
                f"{str(k).strip()}: {str(v).strip()}"
                for k, v in row.items()
                if k is not None and v is not None and str(v).strip()
            ]
            if not parts:
                continue
            metadata: dict = {"page": row_idx - 1, "row": row_idx, "source": str(file_path)}
            if row.get("ticket_id"):
                metadata["ticket_id"] = str(row["ticket_id"]).strip()
            docs.append(Document(page_content="\n".join(parts), metadata=metadata))
    return docs


def load_document(file_path: Path) -> list[Document]:
    """
    Load a single supported document (.pdf or .csv) into LangChain Documents.
    """
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(file_path)
    if suffix == ".csv":
        return load_csv(file_path)
    raise ValueError(f"Unsupported file format '{suffix}'. Only .pdf and .csv are supported.")