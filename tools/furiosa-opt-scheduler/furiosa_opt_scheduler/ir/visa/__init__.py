"""Canonical `OpId`-keyed `--dump-visa` loader and hardware work representation."""

from __future__ import annotations

from .ir import OpWork, VisaIr, load_visa_ir, parse_visa_ir

__all__ = ["OpWork", "VisaIr", "load_visa_ir", "parse_visa_ir"]
