"""Structured JSON logging with request correlation IDs and secret redaction."""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_REDACTED_KEYS = frozenset(
    {
        "api_key",
        "authorization",
        "x-api-key",
        "password",
        "secret",
        "token",
        "access_token",
        "vllm_api_key",
    }
)


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: ("[REDACTED]" if str(k).lower() in _REDACTED_KEYS else _redact(v)) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON for log aggregators."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", request_id_var.get()),
            "message": record.getMessage(),
        }
        event = getattr(record, "event", None)
        if event is not None:
            payload["event"] = event
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(_redact(fields))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    """Install structured JSON logging on the root logger idempotently."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(numeric_level)

    handler: logging.Handler | None = None
    for existing in root.handlers:
        if getattr(existing, "_aether_json", False):
            handler = existing
            break

    if handler is None:
        handler = logging.StreamHandler(sys.stdout)
        handler._aether_json = True  # type: ignore[attr-defined]
        root.handlers.clear()
        root.addHandler(handler)

    handler.setLevel(numeric_level)
    handler.setFormatter(JsonLogFormatter())


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    message: str,
    **fields: Any,
) -> None:
    """Emit a structured JSON log line with redacted key-value fields."""
    logger.log(
        level,
        message,
        extra={"event": event, "request_id": request_id_var.get(), "fields": fields},
    )
