"""Small helpers used by SGLang integration tests."""

from __future__ import annotations

from pathlib import Path

LOG_TAIL_BYTES = 16 * 1024
LOG_TAIL_LINES = 40


def server_log_tail(path: Path) -> str:
    """Return a bounded tail of a server log, or explain why it could not be read."""
    try:
        with path.open("rb") as log:
            log.seek(0, 2)
            size = log.tell()
            log.seek(max(0, size - LOG_TAIL_BYTES))
            contents = log.read(LOG_TAIL_BYTES).decode("utf-8", errors="replace")
    except OSError as error:
        return f"Could not read server log {path}: {error}"
    return "\n".join(contents.splitlines()[-LOG_TAIL_LINES:])
