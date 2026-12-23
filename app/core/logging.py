import json
import logging
from contextvars import ContextVar
from datetime import datetime, timezone

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class StructuredJsonFormatter(logging.Formatter):
    """Minimal JSON log formatter attaching request_id without leaking PII."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_var.get("-"),
            "message": record.getMessage(),
        }
        return json.dumps(payload, separators=(",", ":"))


def configure_structured_logging(level: str = "INFO") -> None:
    """Configure root app logging once with structured JSON output."""
    root = logging.getLogger("app")
    if any(getattr(h, "_ajh_structured", False) for h in root.handlers):
        return

    handler = logging.StreamHandler()
    handler.setFormatter(StructuredJsonFormatter())
    handler._ajh_structured = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.propagate = False
