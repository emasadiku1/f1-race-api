"""Structured (JSON) logging and the Prometheus metrics shared by the services."""

import json
import logging

from prometheus_client import Counter, Gauge, Histogram

# Extra fields that are copied into the JSON line when a log call passes them.
EXTRA_FIELDS = ("method", "path", "status", "latency_ms", "job_id")

# Request rate, errors and duration follow the RED method. Reference:
# https://grafana.com/blog/2018/08/02/the-red-method-how-to-instrument-your-services/
REQUESTS = Counter("http_requests_total", "HTTP requests", ["method", "path", "status"])
LATENCY = Histogram("http_request_duration_seconds", "HTTP request latency", ["method", "path"])
MODEL_LOADED = Gauge("model_loaded", "1 if the API has a model loaded, else 0")


class JsonFormatter(logging.Formatter):
    """One JSON object per line, so logs can be filtered by field."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        entry.update({k: getattr(record, k) for k in EXTRA_FIELDS if hasattr(record, k)})
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def setup_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    # Send uvicorn's own messages through the same formatter.
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers = []
        logging.getLogger(name).propagate = True
    # The API middleware already logs every request, with its latency.
    logging.getLogger("uvicorn.access").disabled = True
