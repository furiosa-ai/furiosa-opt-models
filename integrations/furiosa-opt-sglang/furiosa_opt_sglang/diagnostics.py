"""Opt-in request and transfer tracing for HiCache diagnostics."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

TRANSFER_TRACE_ENV = "FURIOSA_SGLANG_TRANSFER_TRACE"
TRANSFER_TRACE_REQUEST_FILE_ENV = "FURIOSA_SGLANG_TRANSFER_TRACE_REQUEST_FILE"


def transfer_trace_enabled() -> bool:
    """Return whether HiCache transfer diagnostics are enabled in this process."""
    return os.environ.get(TRANSFER_TRACE_ENV) == "1"


def trace_transfer(event: str, **fields: object) -> None:
    """Write one structured transfer event when HiCache tracing is enabled."""
    if not transfer_trace_enabled():
        return
    fields.setdefault("pid", os.getpid())
    logger.warning("HICACHE_TRANSFER %s", json.dumps({"event": event, **fields}, sort_keys=True))


def current_request_label() -> str | None:
    """Read the label for the request currently being diagnosed, if present."""
    path = os.environ.get(TRANSFER_TRACE_REQUEST_FILE_ENV)
    if path is None:
        return None
    try:
        return Path(path).read_text().strip() or None
    except OSError:
        return None
