"""Entry point for ``python -m dsrag``.

Reads ``DSRAG_HOST`` / ``DSRAG_PORT`` from the environment, falling back
to ``0.0.0.0:8000``.
"""

import os

import uvicorn


def main() -> None:
    host = os.environ.get("DSRAG_HOST", "0.0.0.0")
    port = int(os.environ.get("DSRAG_PORT", "8000"))
    uvicorn.run("dsrag.api:app", host=host, port=port)


if __name__ == "__main__":
    main()
