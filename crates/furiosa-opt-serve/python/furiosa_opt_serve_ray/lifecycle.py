"""Forward furiosa-opt-serve response phase changes to AI-Dynamo's native tracker."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterable, AsyncIterator
from typing import Any

logger = logging.getLogger(__name__)


class _SSEOutputDetector:
    """Recognize the first generated Chat Completions delta in an SSE stream."""

    def __init__(self) -> None:
        self._pending = bytearray()
        self._reported = False

    def feed(self, chunk: bytes) -> bool:
        if self._reported:
            return False
        self._pending.extend(chunk)
        if len(self._pending) > 1_048_576:
            self._pending.clear()
            return False
        found = False
        while b"\n" in self._pending:
            line, _, rest = self._pending.partition(b"\n")
            self._pending = bytearray(rest)
            line = line.rstrip(b"\r")
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == b"[DONE]":
                continue
            try:
                value = json.loads(payload)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(value, dict):
                continue
            for choice in value.get("choices", ()):
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    continue
                if any(
                    delta.get(name)
                    for name in ("content", "reasoning_content", "tool_calls", "function_call")
                ):
                    found = True
                    break
            if found:
                self._reported = True
                break
        return found


async def mark_prefill_completed_on_first_output(
    chunks: AsyncIterable[bytes],
    publisher: Any,
    selection_id: str,
) -> AsyncIterator[bytes]:
    """Mark prefill completion on the first generated SSE delta and pass bytes through.

    Call this around the byte stream from furiosa-opt-serve's private Ray route. The
    native AI-Dynamo publisher uses a nonblocking send. Reservation release remains
    tied to Ray Serve's public request-completion callback.
    """

    detector = _SSEOutputDetector()
    async for chunk in chunks:
        if detector.feed(chunk):
            try:
                publisher.mark_prefill_completed(selection_id)
            except Exception:
                # Preserve the generated response. A missed phase event leaves
                # a conservative reservation until Ray reports completion.
                logger.exception("failed to publish AI-Dynamo prefill completion")
        yield chunk
