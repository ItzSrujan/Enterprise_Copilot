
import logging
import uuid
import time
from threading import Lock
from contextvars import ContextVar
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from backend.app.core.config import settings
from backend.app.observability.metrics import (
    record_event,
    record_metric,
)

logger = logging.getLogger(__name__)


@dataclass
class RequestCostTracker:
    """Aggregate LLM usage for a single RAG request."""

    request_id: str

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    input_cost: float = 0.0
    output_cost: float = 0.0
    total_cost: float = 0.0

    cost_available: bool = True
    llm_calls: int = 0
    llm_successful_calls: int = 0
    llm_failed_calls: int = 0
    llm_total_latency: float = 0.0
    llm_latency_calls: int = 0
    llm_retries: int = 0
    
    def add_usage(
        self,
        input_tokens: int,
        output_tokens: int,
        input_cost: float | None = None,
        output_cost: float | None = None,
    ) -> None:
        """Add one LLM call's usage to the request."""

        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += input_tokens + output_tokens
        self.llm_successful_calls += 1
        if self.llm_calls < self.llm_successful_calls:
            self.llm_calls = self.llm_successful_calls

        if input_cost is None or output_cost is None:
            self.cost_available = False
            return

        self.input_cost += input_cost
        self.output_cost += output_cost
        self.total_cost += input_cost + output_cost


_active_request_tracker: ContextVar[
    RequestCostTracker | None
] = ContextVar("active_request_tracker", default=None)

def get_active_request_id() -> str | None:
    """Return the request ID associated with the current context."""
    tracker = _active_request_tracker.get()
    return tracker.request_id if tracker else None

@contextmanager
def track_request_cost(
    request_id: str | None = None
) -> Iterator[RequestCostTracker]:
    """
    Create a request-scoped tracker.

    All CostTrackingCallback instances executed inside this
    context contribute to the same tracker.
    """

    tracker = RequestCostTracker(
        request_id=request_id or str(uuid.uuid4())
    )

    token = _active_request_tracker.set(tracker)

    try:
        yield tracker

    finally:
        try:
            metadata = {"request_id": tracker.request_id}

            record_metric(
                "request_input_tokens",
                tracker.input_tokens,
                "tokens",
                metadata,
            )

            record_metric(
                "request_output_tokens",
                tracker.output_tokens,
                "tokens",
                metadata,
            )

            record_metric(
                "request_total_tokens",
                tracker.total_tokens,
                "tokens",
                metadata,
            )

            record_metric(
                "request_llm_calls",
                tracker.llm_calls,
                "calls",
                metadata,
            )

            record_metric(
                "request_llm_successful_calls",
                tracker.llm_successful_calls,
                "calls",
                metadata,
            )

            record_metric(
                "request_llm_failed_calls",
                tracker.llm_failed_calls,
                "calls",
                metadata,
            )
            
            record_metric(
                "llm_total_latency",
                round(tracker.llm_total_latency, 6),
                "seconds",
                metadata,
            )

            record_metric(
                "llm_latency_calls",
                tracker.llm_latency_calls,
                "calls",
                metadata,
            )

            record_metric(
                "request_llm_retries",
                tracker.llm_retries,
                "calls",
                metadata,
            )

            if tracker.llm_calls == 0:
                tracker.cost_available = False

                record_event(
                    "request_usage_unavailable",
                    metadata,
                )

            elif not tracker.cost_available:
                record_event(
                    "request_cost_incomplete",
                    metadata,
                )
            
            else:
                record_metric(
                    "request_total_cost",
                    tracker.total_cost,
                    "USD",
                    metadata
                )

            logger.info(
                "Request cost summary | request_id=%s | "
                "llm_calls=%s | llm_successful_calls=%s | "
                "llm_failed_calls=%s | input_tokens=%s | "
                "output_tokens=%s | total_tokens=%s | "
                "cost_available=%s | total_cost_usd=%.8f",
                tracker.request_id,
                tracker.llm_calls,
                tracker.llm_successful_calls,
                tracker.llm_failed_calls,
                tracker.input_tokens,
                tracker.output_tokens,
                tracker.total_tokens,
                tracker.cost_available,
                tracker.total_cost,
            )

        finally:
            _active_request_tracker.reset(token)


class CostTrackingCallback(BaseCallbackHandler):
    """Capture token usage and aggregate request-level cost."""
    def __init__(self) -> None:
        self._llm_start_times: dict[str, float] = {}
        self._lock = Lock()
        
    @staticmethod
    def _deduplicate_model_name(model: str | None) -> str | None:
        """Fix streamed AIMessageChunk metadata concatenation (e.g. 'modelAmodelA' -> 'modelA')."""
        if not isinstance(model, str) or not model:
            return model
        n = len(model)
        for k in range(2, 10):
            if n % k == 0:
                part = model[: n // k]
                if part * k == model:
                    return part
        return model

    @staticmethod
    def extract_model(response: LLMResult) -> str | None:
        """Extract the model identifier."""

        llm_output = response.llm_output or {}

        model = llm_output.get("model_name")

        if model:
            return CostTrackingCallback._deduplicate_model_name(model)

        if response.generations:
            generation = response.generations[0][0]
            message = getattr(generation, "message", None)

            if message:
                metadata = (
                    getattr(message, "response_metadata", {}) or {}
                )

                return CostTrackingCallback._deduplicate_model_name(
                    metadata.get("model_name")
                    or metadata.get("model")
                )

        return None
    
    def _start_llm_call(self, run_id: Any) -> None:
        run_key = str(run_id) if run_id is not None else str(uuid.uuid4())

        with self._lock:
            if run_key in self._llm_start_times:
                return
            self._llm_start_times[run_key] = time.perf_counter()

        tracker = _active_request_tracker.get()
        if tracker is not None:
            tracker.llm_calls += 1


    def _finish_llm_call(self, run_id: Any) -> None:
        if run_id is None:
            return

        with self._lock:
            start_time = self._llm_start_times.pop(str(run_id), None)

        if start_time is None:
            return

        latency = time.perf_counter() - start_time
        tracker = _active_request_tracker.get()

        metadata = {}

        if tracker is not None:
            tracker.llm_total_latency += latency
            tracker.llm_latency_calls += 1
            metadata["request_id"] = tracker.request_id

        record_metric(
            "llm_call_latency",
            round(latency, 6),
            "seconds",
            metadata,
        )
    
    @staticmethod
    def extract_usage(response: LLMResult) -> dict[str, Any]:
        """Extract token usage from the LLM response."""

        usage = {}

        if response.generations:
            generation = response.generations[0][0]
            message = getattr(generation, "message", None)

            if message:
                usage = (
                    getattr(message, "usage_metadata", None) or {}
                )

                if not usage:
                    metadata = (
                        getattr(message, "response_metadata", {}) or {}
                    )
                    usage = metadata.get("token_usage") or {}

        if not usage:
            llm_output = response.llm_output or {}
            usage = llm_output.get("token_usage") or {}

        return usage if isinstance(usage, dict) else {}

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        **kwargs: Any,
    ) -> None:
        self._start_llm_call(kwargs.get("run_id"))

    def on_retry(
        self,
        retry_state: Any,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        """Capture actual retry attempts during LLM calls."""
        tracker = _active_request_tracker.get()
        attempt_number = getattr(retry_state, "attempt_number", 1)

        metadata: dict[str, Any] = {
            "attempt_number": attempt_number,
        }
        if run_id:
            metadata["run_id"] = str(run_id)
        if tracker is not None:
            tracker.llm_retries += 1
            metadata["request_id"] = tracker.request_id

        record_metric("llm_retry_count", 1, "count", metadata)
        record_event("llm_retry_attempt", metadata)
        logger.warning(
            "LLM retry attempt | run_id=%s | attempt=%s",
            run_id,
            attempt_number,
        )


    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        **kwargs: Any,
    ) -> None:
        self._start_llm_call(kwargs.get("run_id"))
        

    def on_llm_end(
        self,
        response: LLMResult,
        **kwargs: Any,
    ) -> None:
        """Capture token usage and update the active tracker."""
        self._finish_llm_call(kwargs.get("run_id"))
        usage = self.extract_usage(response)

        if not usage:
            tracker = _active_request_tracker.get()
            metadata = {}
            if tracker is not None:
                tracker.cost_available = False
                metadata["request_id"] = tracker.request_id

            record_event("llm_token_usage_unavailable", metadata)
            logger.warning("LLM token usage metadata unavailable.")
            return

        input_tokens = usage.get(
            "input_tokens",
            usage.get("prompt_tokens", 0),
        )

        output_tokens = usage.get(
            "output_tokens",
            usage.get("completion_tokens", 0),
        )

        if (
            type(input_tokens) is not int
            or type(output_tokens) is not int
            or input_tokens < 0
            or output_tokens < 0
        ):
            tracker = _active_request_tracker.get()
            metadata = {}
            if tracker is not None:
                tracker.cost_available = False
                metadata["request_id"] = tracker.request_id

            record_event("llm_token_usage_invalid", metadata)
            logger.warning("Invalid LLM token usage metadata.")
            return

        model = self.extract_model(response)
        configured_model = settings.openrouter_model

        input_cost = None
        output_cost = None

        input_price = settings.openrouter_input_price_per_million
        output_price = settings.openrouter_output_price_per_million

        # Apply pricing only when the response model matches
        # the model whose pricing has been configured.
        if (
            model == configured_model
            and input_price is not None
            and output_price is not None
            and input_price >= 0
            and output_price >= 0
        ):
            input_cost = input_tokens * input_price / 1_000_000
            output_cost = output_tokens * output_price / 1_000_000

        tracker = _active_request_tracker.get()

        if tracker is not None:
            tracker.add_usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                input_cost=input_cost,
                output_cost=output_cost,
            )

        record_metric("llm_input_tokens", input_tokens, "tokens")
        record_metric("llm_output_tokens", output_tokens, "tokens")
        record_metric(
            "llm_total_tokens",
            input_tokens + output_tokens,
            "tokens",
        )

        if input_cost is None or output_cost is None:
            logger.warning(
                "LLM cost unavailable | response_model=%s | "
                "configured_model=%s",
                model,
                configured_model,
            )
            return

        total_cost = input_cost + output_cost

        record_metric("llm_total_cost", total_cost, "USD")

        logger.info(
            "LLM usage recorded | model=%s | input=%s | "
            "output=%s | cost_usd=%.8f",
            model,
            input_tokens,
            output_tokens,
            total_cost,
        )
    
    def on_llm_error(
        self,
        error: BaseException,
        **kwargs: Any
    ) -> None:
        """Mark request cost as potentially incomplete after an LLM failure."""
        self._finish_llm_call(kwargs.get("run_id"))
        tracker = _active_request_tracker.get()
        
        metadata: dict[str, Any] = {
            "error_type": type(error).__name__
        }
        if tracker is not None:
            tracker.llm_failed_calls += 1
            tracker.cost_available = False
            metadata["request_id"] = tracker.request_id
        
        record_event(
            "llm_call_failed",
            metadata,
        )
        
        logger.warning(
            "LLM call failed | error_type = %s",
            type(error).__name__
        )