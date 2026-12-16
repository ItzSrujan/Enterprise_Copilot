import time
from collections.abc import Sequence

from backend.app.rag.chains import build_generation_chain
from backend.app.rag.prompts import RAG_PROMPT
from backend.app.rag.generation.llm import OpenRouterLLM
from backend.app.rag.citations.validator import validate_citations
from backend.app.rag.citations.grounding import validate_citation_grounding
from backend.app.rag.guardrails.hallucination import (
    enforce_hallucination_guardrail
)
from backend.app.observability.cost_tracker import CostTrackingCallback, get_active_request_id
from backend.app.observability.metrics import record_metric, record_event
from backend.app.observability.tracing import trace_rag_component

callback = CostTrackingCallback()

class RAGGenerator:
    """Generate grounded answers from retrieved documents."""
    def __init__(self) -> None:
        self.llm = OpenRouterLLM().llm
        
        self.chain = build_generation_chain(
            prompt = RAG_PROMPT,
            llm = self.llm  
        )
        
    @staticmethod
    def prepare_context(documents) -> tuple[str, list[dict]]:
        context_parts = []
        sources = []
        
        for index, document in enumerate(documents, start = 1):
            source_id = f"S{index}"
            metadata = document.metadata
            
            file_path = (
                metadata.get("file_path")
                or metadata.get("source")
                or "UNknown source"
            )
            
            page = metadata.get("page")
            page_number = page + 1 if isinstance(page, int) else None
            
            context_parts.append(
                f"[{source_id}]\n"
                f"Source: {file_path}\n"
                f"Page: {page_number or 'Unknown'}"
                f"Content: \n{document.page_content}"
            )
            
            sources.append(
                {
                    "source_id": source_id,
                    "file_path": file_path,
                    "file_name": metadata.get("file_name"),
                    "page": page_number
                }
            )
        
        return "\n\n".join(context_parts), sources

    @staticmethod
    def format_conversation_history(
        conversation_history: Sequence[dict[str, str]] | None
    ) -> str:
        if not conversation_history:
            return "No previous conversation."
        
        history_parts = []
        
        for message in conversation_history:
            role = message.get("role")
            content = message.get("content", "").strip()
            
            if role not in {"user", "assistant"} or not content:
                continue
            
            speaker = "User" if role == "user" else "Assistant"
            history_parts.append(f"{speaker}: {content}")
        
        if not history_parts:
            return "No previous conversation"
        
        return "\n".join(history_parts)

    
    @trace_rag_component(name="Answer Generation", run_type="chain")
    def generate(
        self,
        question: str,
        documents,
        conversation_history: Sequence[dict[str, str]] | None = None
    ) -> dict:

        if not question.strip():
            raise ValueError("Question must not be empty")

        # Handle cases where retrieval returns no documents.
        if not documents:
            fallback_answer = (
                "I could not find sufficient supporting information "
                "in the available documents."
            )

            guardrail_result = enforce_hallucination_guardrail(
                answer=fallback_answer,
                grounding_results=None,
                citations_result=None
            )

            return {
                "answer": guardrail_result["final_answer"],
                "original_answer": fallback_answer,
                "sources": [],
                "citations": [],
                "invalid_citations": [],
                "has_invalid_citations": False,
                "grounding_results": None,
                "guardrail_results": guardrail_result
            }

        # 1. Prepare retrieved context and source references.
        context, sources = self.prepare_context(documents)

        formatted_history = self.format_conversation_history(
            conversation_history
        )

        # 2. Generate the answer using streaming to capture model TTFT while buffering full output.
        chain_input = {
            "context": context,
            "question": question,
            "conversation_history": formatted_history,
        }
        chain_config = {
            "callbacks": [callback]
        }

        gen_start_time = time.perf_counter()
        ttft: float | None = None
        chunks: list[str] = []

        try:
            if hasattr(self.chain, "stream"):
                for chunk in self.chain.stream(chain_input, config=chain_config):
                    content = chunk if isinstance(chunk, str) else getattr(chunk, "content", "")
                    if content:
                        if ttft is None:
                            ttft = round(time.perf_counter() - gen_start_time, 6)
                        chunks.append(content)
                answer = "".join(chunks)
            else:
                answer = self.chain.invoke(chain_input, config=chain_config)
                ttft = round(time.perf_counter() - gen_start_time, 6)

            request_id = get_active_request_id()
            metadata = {"request_id": request_id} if request_id else {}

            if not isinstance(answer, str) or not answer.strip():
                record_event("generation_failed", {**metadata, "reason": "empty_response"})
                raise RuntimeError("LLM provider returned an empty response.")

            if ttft is not None:
                record_metric("ttft", ttft, "seconds", metadata)
            else:
                record_event("ttft_unavailable", {**metadata, "reason": "empty_content"})

        except Exception as exc:
            record_event(
                "generation_failed",
                {
                    "error_type": type(exc).__name__,
                    "request_id": get_active_request_id(),
                },
            )
            raise

        # 3. Validate citation references.
        citations_result = validate_citations(
            answer=answer,
            sources=sources
        )

        # 4. Verify whether each cited claim is supported.
        grounding_result = validate_citation_grounding(
            answer=answer,
            documents=documents,
            llm=self.llm
        )

        # 5. Apply hallucination guardrail.
        guardrail_result = enforce_hallucination_guardrail(
            answer=answer,
            grounding_results=grounding_result,
            citations_result=citations_result
        )

        return {
            "answer": guardrail_result["final_answer"],
            "original_answer": answer,
            "sources": sources,
            "citations": citations_result["citations"],
            "invalid_citations": citations_result["invalid_citations"],
            "has_invalid_citations": citations_result["has_invalid_citations"],
            "grounding_results": grounding_result,
            "guardrail_results": guardrail_result,
            "ttft": ttft,
        }