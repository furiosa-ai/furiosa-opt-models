"""Completion checks shared by integrations that pass pinned pages to Mooncake."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from threading import Lock
from typing import final

from ._host_region import HostRegionView, retain_until_exit

ENGINE_PAGE_FORMAT_VERSION = "furiosa-engine-page-v1"


class UnconfirmedMooncakeIO(RuntimeError):
    """A Mooncake result does not prove that pointer I/O has ended."""


@final
class MooncakeIOGuard:
    """Poison a Store and retain its page views when pointer I/O is uncertain."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._error: UnconfirmedMooncakeIO | None = None

    def ensure_safe(self) -> None:
        with self._lock:
            error = self._error
        if error is not None:
            raise UnconfirmedMooncakeIO(
                "Mooncake I/O completion is unconfirmed; the worker must exit"
            ) from error

    def run_pointer_io(
        self,
        owner: object,
        regions: Sequence[HostRegionView],
        operation: Callable[[], object],
        validate: Callable[[object], list[int]],
        operation_name: str,
    ) -> list[int]:
        # This lock check is the admission point; already admitted transfers run
        # concurrently, while calls admitted after poisoning are rejected. Holding
        # the lock across synchronous Store I/O would serialize all transfers.
        self.ensure_safe()
        try:
            return validate(operation())
        except BaseException as error:
            unsafe_error = UnconfirmedMooncakeIO(
                f"Mooncake {operation_name} completion could not be confirmed"
            )
            with self._lock:
                if self._error is None:
                    self._error = unsafe_error
            retain_until_exit(owner, regions)
            raise unsafe_error from error


def require_confirmed_get(results: object, capacities: Sequence[int]) -> list[int]:
    """Validate per-key results after synchronous BatchGet has drained transfers."""
    if not isinstance(results, list) or len(results) != len(capacities):
        raise UnconfirmedMooncakeIO("Mooncake returned an incomplete GET result")
    for result, capacity in zip(results, capacities, strict=True):
        if type(result) is not int or (result >= 0 and result > capacity):
            raise UnconfirmedMooncakeIO(
                f"Mooncake GET completion is unconfirmed: result={result}, capacity={capacity}"
            )
    return results


def require_confirmed_put(results: object, count: int) -> list[int]:
    """Validate per-key results after synchronous BatchUpsert has drained transfers."""
    if not isinstance(results, list) or len(results) != count:
        raise UnconfirmedMooncakeIO("Mooncake returned an incomplete PUT result")
    for result in results:
        if type(result) is not int:
            raise UnconfirmedMooncakeIO(f"Mooncake PUT completion is unconfirmed: result={result}")
    return results


def require_confirmed_exists(results: object, count: int) -> list[bool]:
    """Return existence flags and reject malformed Store responses."""
    if not isinstance(results, list) or len(results) != count:
        raise RuntimeError("Mooncake returned an incomplete existence result")
    exists = []
    for result in results:
        if type(result) is not int or result not in (0, 1):
            raise RuntimeError(f"Mooncake returned an invalid existence result: {result}")
        exists.append(result == 1)
    return exists
