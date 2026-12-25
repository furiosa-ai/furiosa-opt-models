from collections.abc import Iterable
from typing import NewType

__all__ = ["OpId", "parse_op_id", "extract_op_tag"]
OpId = NewType("OpId", int)
OP_TAG_PREFIX = "op:"


def parse_op_id(origin: str) -> OpId | None:
    """Extracts `OpId` from a canonical `"op:{id}"` scope tag, or `None` if absent."""
    if origin.startswith(OP_TAG_PREFIX) and (suffix := origin[len(OP_TAG_PREFIX) :]).isdigit():
        return OpId(int(suffix))
    return None


def extract_op_tag(tokens: Iterable[str]) -> str | None:
    """Returns the first valid `"op:{id}"` scope tag from `tokens`, or `None`."""
    return next((tok for tok in tokens if parse_op_id(tok) is not None), None)
