import logging, time, uuid

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from backend.app.observability.metrics import (
    record_event, record_metric
)

logger = logging.getLogger(__name__)

@dataclass
class RequestMetrics:
    """Store operational metrics for a single request"""
    request_id: str
    start_time: float
    
    latency: float = 0.0
    successful: bool = False
    error_type: str | None = None

@contextmanager
def track_request_metrics(
    request_id: str | None = None
) -> Iterator[RequestMetrics]:
    """
    Track request-level latency and success/failure.

    Records:
    - Total request latency
    - Request success count
    - Request failure count
    - Error type when a request fails
    """

    metrics = RequestMetrics(
        request_id=request_id or str(uuid.uuid4()),
        start_time=time.perf_counter(),
    )

    metadata = {
        "request_id": metrics.request_id,
    }

    try:
        yield metrics

        metrics.successful = True

    except Exception as exc:
        metrics.error_type = type(exc).__name__

        record_event(
            "request_failed",
            {
                **metadata,
                "error_type": metrics.error_type,
            },
        )

        raise

    finally:
        metrics.latency = round(
            time.perf_counter() - metrics.start_time,
            6,
        )

        record_metric(
            "request_latency",
            metrics.latency,
            "seconds",
            metadata,
        )

        if metrics.successful:
            record_metric(
                "request_success",
                1,
                "count",
                metadata,
            )

            record_event(
                "request_completed",
                metadata,
            )

        else:
            record_metric(
                "request_error",
                1,
                "count",
                metadata,
            )

        logger.info(
            "Request metrics | request_id=%s | "
            "latency=%.6f | successful=%s | error_type=%s",
            metrics.request_id,
            metrics.latency,
            metrics.successful,
            metrics.error_type,
        )