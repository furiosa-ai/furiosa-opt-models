"""Compatibility alias re-exporting `certify` as `verify`."""

from __future__ import annotations

from .certify import (
    Certified,
    Violation,
    Violations,
    check_assignment,
    check_realization,
    check_scope,
)
from .certify import certify as verify

__all__ = [
    "Certified",
    "Violation",
    "Violations",
    "check_assignment",
    "check_realization",
    "check_scope",
    "verify",
]
