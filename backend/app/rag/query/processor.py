import json
import re
from collections.abc import Sequence
from functools import lru_cache

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from backend.app.core.config import settings
from backend.app.observability.cost_tracker import CostTrackingCallback
from backend.app.observability.tracing import trace_rag_component
from backend.app.rag.config import rag_config
from backend.app.rag.generation.llm import OpenRouterLLM
from backend.app.rag.query.classification import classify_query
from backend.app.rag.query.rewriting import rewrite_query

_expansion_callback = CostTrackingCallback()

QUERY_EXPANSION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a query expansion assistant for an enterprise RAG search system.

Given a complex, multi-part, or terminology-rich user question, generate up to {max_queries} concise, focused search queries that capture all sub-questions and alternative enterprise terminology.

RULES:
- Return ONLY a JSON array of strings (e.g. ["query 1", "query 2"]).
- Keep the primary intent intact.
- Do not invent facts or answer the question.
- Each query should be self-contained and suitable for hybrid vector + keyword retrieval.""",
        ),
        (
            "human",
            """User question:
{question}

JSON array of search queries:""",
        ),
    ]
)


def is_complex_query(query: str) -> bool:
    """Detect multi-part, comparative, or long/compound queries that benefit from LLM expansion."""
    cleaned = query.strip()
    if not cleaned:
        return False

    if cleaned.count("?") >= 2 or ";" in cleaned:
        return True

    if re.search(r"\b(compare|difference between|versus|vs\.?)\b", cleaned, flags=re.IGNORECASE):
        return True

    if re.search(r"\s+\b(and|or)\b\s+", cleaned, flags=re.IGNORECASE):
        parts = [p.strip() for p in re.split(r"\s+\b(?:and|or)\b\s+", cleaned, flags=re.IGNORECASE) if p.strip()]
        if len(parts) >= 2 and all(len(p.split()) >= 3 for p in parts):
            return True

    return len(cleaned.split()) >= rag_config.complex_query_min_words


class ExpandedQueries(BaseModel):
    queries: list[str] = Field(description="Focused standalone search sub-queries")


@lru_cache(maxsize=4)
def get_query_expansion_chain(model_name: str):
    llm = OpenRouterLLM(
        model=model_name,
        max_tokens=rag_config.query_expansion_max_tokens,
        temperature=rag_config.query_expansion_temperature,
    ).llm
    if "toolcall" in model_name.lower():
        return QUERY_EXPANSION_PROMPT | llm.bind_tools([ExpandedQueries], tool_choice="ExpandedQueries")
    return QUERY_EXPANSION_PROMPT | llm | StrOutputParser()


def expand_query(query: str, max_queries: int | None = None) -> list[str]:
    """
    Generate focused sub-queries for multi-part questions while preserving
    the original query first. Deterministic and zero-latency.
    """
    cleaned = query.strip()
    if not cleaned:
        return []

    limit = max_queries if max_queries is not None else rag_config.max_expanded_queries
    variants: list[str] = [cleaned]

    if not rag_config.enable_query_expansion or limit <= 1:
        return variants

    parts = [p.strip() for p in re.split(r"[?;]+", cleaned) if p.strip()]
    if len(parts) <= 1 and " and " in cleaned.lower():
        and_parts = [p.strip() for p in re.split(r"\s+\band\b\s+", cleaned, flags=re.IGNORECASE) if p.strip()]
        if len(and_parts) > 1 and all(len(p.split()) >= 3 for p in and_parts):
            parts = and_parts

    for part in parts:
        if len(variants) >= limit:
            break
        if len(part.split()) >= 3 and part.casefold() != cleaned.casefold():
            if part not in variants:
                variants.append(part)

    return variants[:limit]


def expand_query_with_llm(query: str, max_queries: int | None = None) -> list[str]:
    """
    Expand a complex query using the configured query-expansion LLM,
    falling back safely to deterministic sub-query expansion on error.
    """
    cleaned = query.strip()
    if not cleaned:
        return []

    limit = max_queries if max_queries is not None else rag_config.max_expanded_queries
    if not rag_config.enable_query_expansion or limit <= 1:
        return [cleaned]

    model_name = rag_config.query_expansion_model or settings.openrouter_model
    try:
        chain = get_query_expansion_chain(model_name)
        raw = chain.invoke(
            {"question": cleaned, "max_queries": limit},
            config={"callbacks": [_expansion_callback]},
        )
        if hasattr(raw, "tool_calls") and raw.tool_calls:
            parsed = raw.tool_calls[0].get("args", {}).get("queries", [])
        elif isinstance(raw, str):
            parsed = json.loads(raw.strip())
        else:
            parsed = json.loads(str(getattr(raw, "content", raw)).strip())

        if not isinstance(parsed, list):
            raise ValueError("Expansion LLM did not return a list of queries")

        variants: list[str] = [cleaned]
        for item in parsed:
            if len(variants) >= limit:
                break
            if isinstance(item, str):
                candidate = item.strip()
                if candidate and candidate.casefold() != cleaned.casefold() and candidate not in variants:
                    variants.append(candidate)
        return variants[:limit]
    except Exception:
        return expand_query(cleaned, max_queries=limit)


def decompose_multi_condition_query(query: str, max_subqueries: int = 3) -> list[str]:
    """
    Deterministically decompose multi-condition questions (2+ distinct clauses)
    into focused subqueries while preserving the original query first.
    Simple single-condition queries are returned unchanged as [query].
    """
    cleaned = query.strip()
    if not cleaned:
        return []

    raw_parts = [p.strip(" ?;.") for p in re.split(r"[?;]+", cleaned) if p.strip(" ?;.")]
    if len(raw_parts) <= 1:
        and_parts = [
            p.strip(" ?;.,")
            for p in re.split(r",?\s+\b(?:and|versus|vs\.?)\b\s+", cleaned, flags=re.IGNORECASE)
            if p.strip(" ?;.,")
        ]
        # Only split on 'and'/'versus' when at least two clauses look like substantive sub-conditions
        if (
            len(and_parts) >= 2
            and sum(1 for p in and_parts if len(p.split()) >= 4) >= 2
            and re.search(r"\b(what|which|how|who|when|where|can|does|is|are|should|why)\b", and_parts[1], flags=re.IGNORECASE)
        ):
            raw_parts = and_parts

    variants: list[str] = [cleaned]
    if len(raw_parts) <= 1:
        return variants

    for part in raw_parts:
        if len(variants) >= max_subqueries:
            break
        if len(part.split()) >= 4 and part.casefold() != cleaned.casefold() and part not in variants:
            variants.append(part)

    return variants[:max_subqueries]


@trace_rag_component(name="Query Processing", run_type="chain")
def process_query(
    query: str,
    conversation_history: Sequence[dict[str, str]] | None = None
) -> dict:
    query = query.strip()
    
    if not query:
        raise ValueError("Query cannot be empty")
    
    rewritten_query = rewrite_query(
        query = query,
        conversation_history = conversation_history
    )
    
    category = classify_query(query = rewritten_query)
    complex_flag = is_complex_query(rewritten_query)

    if rag_config.enable_query_expansion:
        if complex_flag:
            if rag_config.enable_llm_query_expansion:
                expanded_queries = expand_query_with_llm(rewritten_query)
            else:
                expanded_queries = expand_query(rewritten_query)
        else:
            expanded_queries = [rewritten_query]
    elif rag_config.enable_query_decomposition:
        expanded_queries = decompose_multi_condition_query(
            rewritten_query,
            max_subqueries=rag_config.max_expanded_queries,
        )
    else:
        expanded_queries = [rewritten_query]

    return {
        "original_query": query.strip(),
        "rewritten_query": rewritten_query,
        "expanded_queries": expanded_queries,
        "query_complexity": "complex" if complex_flag else "simple",
        "expansion_model": (rag_config.query_expansion_model or settings.openrouter_model) if complex_flag else None,
        "category": category,
    }