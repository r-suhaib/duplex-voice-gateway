"""Structured JSON logging with per-request and per-session trace_id correlation."""

import logging
import sys
import uuid

import structlog


def configure_logging(log_level: str = "INFO") -> None:
    """Configure stdlib logging and structlog to emit structured JSON lines."""
    level = getattr(logging, log_level.upper(), logging.INFO)

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
        force=True,
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )


def new_trace_id() -> str:
    """Generate a new UUID4 trace identifier."""
    return str(uuid.uuid4())


def bind_trace_context(
    *,
    trace_id: str,
    session_id: str | None = None,
    turn_id: str | None = None,
) -> None:
    """Bind correlation identifiers to the current async execution context."""
    fields: dict[str, str] = {"trace_id": trace_id}
    if session_id is not None:
        fields["session_id"] = session_id
    if turn_id is not None:
        fields["turn_id"] = turn_id
    structlog.contextvars.bind_contextvars(**fields)


def clear_trace_context() -> None:
    """Clear all bound correlation identifiers from the current async context."""
    structlog.contextvars.clear_contextvars()


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a typed structlog logger bound to the given module name."""
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
