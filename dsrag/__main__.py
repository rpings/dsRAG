"""Entry point for ``python -m dsrag``.

Reads ``DSRAG_HOST`` / ``DSRAG_PORT`` from the environment, falling back
to ``0.0.0.0:8000``.
"""

import os

import uvicorn

from dsrag.api import _JSONFormatter

# Every log line in the container — uvicorn lifecycle, access logs, and
# dsrag.api events — is one JSON object with a UTC ISO8601 ``ts`` field.
_JSON_HANDLER = {
    "class": "logging.StreamHandler",
    "formatter": "json",
}
_LOG_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "json": {"()": _JSONFormatter},
    },
    "handlers": {
        "default": {**_JSON_HANDLER, "stream": "ext://sys.stderr"},
        "access": {**_JSON_HANDLER, "stream": "ext://sys.stdout"},
    },
    "loggers": {
        "uvicorn": {
            "handlers": ["default"],
            "level": "INFO",
            "propagate": False,
        },
        "uvicorn.error": {"level": "INFO"},
        "uvicorn.access": {
            "handlers": ["access"],
            "level": "INFO",
            "propagate": False,
        },
    },
}


def main() -> None:
    host = os.environ.get("DSRAG_HOST", "0.0.0.0")
    port = int(os.environ.get("DSRAG_PORT", "8000"))
    uvicorn.run(
        "dsrag.api:app", host=host, port=port, log_config=_LOG_CONFIG
    )


if __name__ == "__main__":
    main()
