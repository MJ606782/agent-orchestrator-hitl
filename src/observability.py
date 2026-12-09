from contextlib import contextmanager
from typing import Any
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)


class InMemoryTraceStore(SpanExporter):
    """Stores finished OpenTelemetry spans so FastAPI and Streamlit can render trace trees."""

    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []

    def export(self, spans) -> SpanExportResult:
        for span in spans:
            duration_ms = round((span.end_time - span.start_time) / 1_000_000, 2)
            self.spans.append(
                {
                    "name": span.name,
                    "trace_id": format(span.context.trace_id, "032x"),
                    "span_id": format(span.context.span_id, "016x"),
                    "parent_span_id": format(span.parent.span_id, "016x") if span.parent else None,
                    "duration_ms": duration_ms,
                    "status": span.status.status_code.name,
                    "attributes": dict(span.attributes or {}),
                }
            )
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


TRACE_STORE = InMemoryTraceStore()

_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(TRACE_STORE))
trace.set_tracer_provider(_provider)

TRACER = trace.get_tracer("agent-orchestrator-hitl")


@contextmanager
def trace_step(span_name: str, attributes: dict[str, Any] | None = None):
    """Context manager wrapping any graph node or agent call in an OpenTelemetry span."""
    with TRACER.start_as_current_span(span_name) as span:
        if attributes:
            for key, value in attributes.items():
                span.set_attribute(key, str(value))
        yield span