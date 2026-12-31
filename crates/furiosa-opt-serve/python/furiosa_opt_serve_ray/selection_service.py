"""HTTP client for AI-Dynamo's standalone Selection Service."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen


class SelectionServiceClient:
    """Call the AI-Dynamo standalone Selection Service HTTP API."""

    def __init__(self, base_url: str, timeout_s: float = 2.0) -> None:
        if timeout_s <= 0:
            raise ValueError("selection service timeout must be positive")
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("selection service URL must be absolute HTTP(S)")
        if parsed.query or parsed.fragment:
            raise ValueError("selection service URL cannot include a query or fragment")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        headers = {"accept": "application/json"}
        data = None
        if payload is not None:
            headers["content-type"] = "application/json"
            data = json.dumps(payload, separators=(",", ":")).encode()
        request = Request(
            f"{self.base_url}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read()
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace").strip()
            message = f"AI-Dynamo Selection Service returned HTTP {error.code}"
            if detail:
                message += f": {detail}"
            raise RuntimeError(message) from error
        if not raw:
            return {}
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("AI-Dynamo Selection Service response must be an object")
        return value

    async def arequest(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self.request, method, path, payload)

    async def register_worker(self, worker: Mapping[str, Any]) -> dict[str, Any]:
        return await self.arequest("POST", "/workers", worker)

    async def remove_worker(self, worker_id: int) -> dict[str, Any]:
        return await self.arequest("DELETE", f"/workers/{worker_id}")

    async def select_and_reserve(
        self, request: Mapping[str, Any]
    ) -> dict[str, Any]:
        return await self.arequest("POST", "/select_and_reserve", request)

    async def mark_prefill_completed(self, selection_id: str) -> dict[str, Any]:
        path_id = quote(selection_id, safe="")
        return await self.arequest(
            "POST", f"/reservations/{path_id}/prefill_complete"
        )

    async def free_reservation(self, selection_id: str) -> dict[str, Any]:
        path_id = quote(selection_id, safe="")
        return await self.arequest("DELETE", f"/reservations/{path_id}")
