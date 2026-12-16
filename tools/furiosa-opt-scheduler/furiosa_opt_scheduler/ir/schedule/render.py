"""Compatibility alias re-exporting `unquote` as `render`."""

from __future__ import annotations

from .unquote import Printer
from .unquote import unquote as render

__all__ = ["Printer", "render"]
