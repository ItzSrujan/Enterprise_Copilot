import re
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi


class BM25Retriever:
    def __init__(self, documents: list[Document]):
        self.documents = list(documents)

        if not self.documents:
            self.bm25 = None
            return

        tokenized_docs = [
            self._tokenize(document.page_content)
            for document in self.documents
        ]

        self._doc_token_sets = [set(tokens) for tokens in tokenized_docs]
        self.bm25 = BM25Okapi(tokenized_docs)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        # Strip punctuation and split hyphenated/slashed identifiers into clean tokens.
        return re.findall(r"[a-z0-9]+", text.lower())

    def search(
        self,
        query: str,
        k: int = 5,
        doc_type: str | None = None,
        file_name: str | None = None,
        require_match: bool = False,
    ) -> list[Document]:
        if not self.documents or self.bm25 is None or k <= 0:
            return []

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        query_token_set = set(tokenized_query)
        scores = self.bm25.get_scores(tokenized_query)

        candidate_indexes = []
        for index in range(len(self.documents)):
            if require_match and not (query_token_set & self._doc_token_sets[index]):
                continue
            doc = self.documents[index]
            metadata = doc.metadata or {}
            if doc_type and metadata.get("document_type") != doc_type:
                continue
            if file_name and metadata.get("file_name") != file_name:
                continue
            candidate_indexes.append(index)

        ranked_indexes = sorted(
            candidate_indexes,
            key=lambda index: (
                float(scores[index]),
                len(query_token_set & self._doc_token_sets[index]),
            ),
            reverse=True,
        )[:k]

        results = []
        for index in ranked_indexes:
            doc = self.documents[index]
            meta = dict(doc.metadata or {})
            meta["bm25_score"] = float(scores[index])
            results.append(Document(page_content=doc.page_content, metadata=meta))
        return results
