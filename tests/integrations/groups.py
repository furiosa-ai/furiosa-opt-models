"""Keep the tests of one module-scoped fixture instance on one xdist worker."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path, PurePath
from typing import Final, cast, final

import pytest


@final
class GroupOrder:
    """Assign and preserve contiguous xdist `loadgroup` groups by module-fixture setup."""

    NAME: Final = "furiosa-group-order"

    @classmethod
    def canonical(cls, value: object) -> object:
        """Canonical JSON-serializable encoding of a module-fixture parameter value."""
        if value is None:
            return None
        if isinstance(value, bool):
            return ["bool", value]
        if isinstance(value, (int, float, str)):
            return [type(value).__qualname__, value]
        if isinstance(value, PurePath):
            return ["Path", value.as_posix()]
        if type(value).__name__ == "NotSetType":
            return ["NotSetType"]
        if isinstance(value, tuple):
            elements = cast("tuple[object, ...]", value)
            asdict = getattr(elements, "_asdict", None)
            if hasattr(elements, "_fields") and callable(asdict):
                fields = cast("Mapping[str, object]", asdict())
                return [
                    type(elements).__qualname__,
                    [[k, cls.canonical(v)] for k, v in fields.items()],
                ]
            return ["tuple", [cls.canonical(item) for item in elements]]
        if isinstance(value, list):
            elements = cast("list[object]", value)
            return ["list", [cls.canonical(item) for item in elements]]
        if isinstance(value, dict):
            entries = cast("dict[object, object]", value)
            pairs: list[list[object]] = []
            for k, v in entries.items():
                if not isinstance(k, str):
                    raise TypeError(
                        f"unsupported module fixture dict key type: {type(k).__qualname__}"
                    )
                pairs.append([k, cls.canonical(v)])
            pairs.sort(key=lambda pair: cast("str", pair[0]))
            return ["dict", pairs]
        raise TypeError(f"unsupported module fixture parameter type: {type(value).__qualname__}")

    @classmethod
    def group(cls, item: pytest.Item) -> str | None:
        """Group key for `item`'s module-scoped fixtures, or None when it uses none."""
        if not isinstance(item, pytest.Function):
            return None
        defs = item._fixtureinfo.name2fixturedefs  # pyright: ignore[reportPrivateUsage]
        scoped = sorted(
            name for name, chain in defs.items() if chain and chain[-1].scope == "module"
        )
        if not scoped:
            return None
        params: list[tuple[str, str]] = []
        if hasattr(item, "callspec"):
            values = item.callspec.params
            params = [
                (name, json.dumps(cls.canonical(values[name]), sort_keys=True, allow_nan=False))
                for name in scoped
                if name in values
            ]
        path = Path(os.path.relpath(item.path, item.config.rootpath)).as_posix()
        digest = hashlib.sha256(json.dumps([path, params]).encode()).hexdigest()[:16]
        return f"{item.path.stem}-{digest}"

    @staticmethod
    def effective(item: pytest.Item) -> str | None:
        """Effective xdist `loadgroup` key across positional, keyword, and stacked marks."""
        names = {
            str(mark.args[0] if mark.args else mark.kwargs.get("name", "default"))
            for mark in item.iter_markers("xdist_group")
        }
        return "_".join(sorted(names)) if names else None

    @classmethod
    def assign(cls, items: list[pytest.Item]) -> None:
        """Share each module-scoped fixture instance on one worker while parallelizing setups."""
        for item in items:
            if item.get_closest_marker("xdist_group") is not None:
                continue
            if (name := cls.group(item)) is not None:
                item.add_marker(pytest.mark.xdist_group(name))

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        """Keep items sharing a module-fixture group contiguous after fixture reordering."""
        positions: dict[str, int] = {}
        buckets: list[list[pytest.Item]] = []
        for item in items:
            key = self.effective(item)
            if key is None:
                buckets.append([item])
            elif key in positions:
                buckets[positions[key]].append(item)
            else:
                positions[key] = len(buckets)
                buckets.append([item])
        items[:] = [item for bucket in buckets for item in bucket]
