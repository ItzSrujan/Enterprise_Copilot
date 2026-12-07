from collections.abc import Sequence
from backend.app.rag.query.classification import classify_query
from backend.app.rag.query.rewriting import rewrite_query
from backend.app.observability.tracing import trace_rag_component

@trace_rag_component(name="Query Processing", run_type="chain")
def process_query(
    query: str,
    conversation_history: Sequence[dict[str, str]] | None = None
) -> dict[str, str]:
    query = query.strip()
    
    if not query:
        raise ValueError("Query cannot be empty")
    
    rewritten_query = rewrite_query(
        query = query,
        conversation_history = conversation_history
    )
    
    category = classify_query(query = rewritten_query)
    
    return{
        "original_query": query.strip(),
        "rewritten_query": rewritten_query,
        "category": category
    }