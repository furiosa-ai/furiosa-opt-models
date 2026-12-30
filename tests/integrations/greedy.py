"""Check greedy tokens against a CPU reference once, and keep its ratios on disk."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import ClassVar, TypedDict, cast

from tests.integrations import quantization, reference
from tests.integrations.inventory import Session
from tests.integrations.reference import CausalReference, Reference


class CachedStep(TypedDict):
    top: int
    threshold: float
    ratios: dict[str, float]


@dataclass(frozen=True)
class GreedyCache:
    """Atomic on-disk cache of CPU greedy reference top-token probability ratios."""

    VERSION: ClassVar[int] = 1
    THRESHOLD: ClassVar[float] = 0.5

    root: Path

    @classmethod
    def of(cls, session: Session) -> GreedyCache:
        """The cache a session's runs share, under its references directory."""
        return cls(session.references / "greedy-cache")

    @staticmethod
    @cache
    def code_hash() -> str:
        """Short SHA-256 digest of the reference's source, so that an edit of its math starts an
        empty cache."""
        source = inspect.getsource(reference) + inspect.getsource(quantization)
        return hashlib.sha256(source.encode()).hexdigest()[:16]

    @staticmethod
    def prefix_hash(prompt_ids: Sequence[int], generated_prefix: Sequence[int]) -> str:
        payload = ",".join(map(str, (*prompt_ids, *generated_prefix))).encode()
        return hashlib.sha256(payload).hexdigest()[:24]

    def entry_path(
        self,
        checkpoint: str,
        revision: str | None,
        config_overrides: Mapping[str, object] | None,
        prompt_ids: Sequence[int],
    ) -> Path:
        payload = json.dumps(
            {
                "version": self.VERSION,
                "checkpoint": checkpoint,
                "revision": revision,
                "overrides": config_overrides,
                "prompt": self.prefix_hash(prompt_ids, ()),
                "code": self.code_hash(),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return self.root / f"{hashlib.sha256(payload).hexdigest()[:32]}.json"

    def read(self, path: Path) -> dict[str, CachedStep]:
        try:
            raw = cast("dict[str, object]", json.loads(path.read_text()))
        except (OSError, ValueError, TypeError):
            return {}
        if raw.get("version") != self.VERSION or not isinstance(raw.get("steps"), dict):
            return {}
        raw_steps = cast("dict[object, object]", raw["steps"])
        steps: dict[str, CachedStep] = {}
        for key, value in raw_steps.items():
            if not isinstance(key, str) or not isinstance(value, dict):
                continue
            entry = cast("dict[str, object]", value)
            top, threshold, ratios = entry.get("top"), entry.get("threshold"), entry.get("ratios")
            if (
                isinstance(top, int)
                and isinstance(threshold, (int, float))
                and isinstance(ratios, dict)
            ):
                ratio_map = cast("dict[object, object]", ratios)
                if all(
                    isinstance(k, str) and isinstance(v, (int, float)) for k, v in ratio_map.items()
                ):
                    steps[key] = CachedStep(
                        top=top,
                        threshold=float(threshold),
                        ratios={
                            cast("str", k): float(cast("float", v)) for k, v in ratio_map.items()
                        },
                    )
        return steps

    def save(self, path: Path, new_steps: Mapping[str, CachedStep]) -> None:
        if not new_steps:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            merged = self.read(path) | dict(new_steps)
            payload = json.dumps(
                {"version": self.VERSION, "steps": merged},
                sort_keys=True,
                separators=(",", ":"),
            )
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=path.parent,
                    prefix=f".{path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    tmp_path = Path(handle.name)
                    _ = handle.write(payload)
                    handle.flush()
                os.replace(tmp_path, path)
                tmp_path = None
            finally:
                if tmp_path is not None:
                    with suppress(OSError):
                        tmp_path.unlink()
        except OSError:
            return

    def check(
        self,
        steps: Mapping[str, CachedStep],
        prefix_hashes: Sequence[str],
        generated_ids: Sequence[int],
        min_ratio: float,
    ) -> bool:
        for prefix_hash, token in zip(prefix_hashes, generated_ids, strict=True):
            entry = steps.get(prefix_hash)
            if entry is None:
                return False
            token_key = str(token)
            if token_key in entry["ratios"]:
                ratio = entry["ratios"][token_key]
                assert ratio >= min_ratio, (
                    f"token {token} probability ratio {ratio:.4f} < {min_ratio} "
                    + f"(expected {entry['top']})"
                )
            elif min_ratio >= entry["threshold"]:
                raise AssertionError(
                    f"token {token} probability ratio < {entry['threshold']:.2f} < {min_ratio} "
                    + f"(expected {entry['top']})"
                )
            else:
                return False
        return True

    def verify(
        self,
        checkpoint: str,
        prompt_ids: Sequence[int],
        generated_ids: Sequence[int],
        *,
        load_reference: Callable[[], CausalReference],
        revision: str | None = None,
        config_overrides: Mapping[str, object] | None = None,
        min_ratio: float = 0.95,
        use_cache: bool = False,
    ) -> None:
        """Verify greedy tokens against a CPU reference, reusing atomic on-disk ratio entries."""
        assert generated_ids, "expected at least one generated token"
        path = self.entry_path(checkpoint, revision, config_overrides, prompt_ids)
        prefix_hashes = [
            self.prefix_hash(prompt_ids, generated_ids[:i]) for i in range(len(generated_ids))
        ]
        if self.check(self.read(path), prefix_hashes, generated_ids, min_ratio):
            return

        steps = Reference.forced(load_reference(), prompt_ids, generated_ids, use_cache=use_cache)
        computed: dict[str, CachedStep] = {}
        try:
            for prefix_hash, token, scores in zip(prefix_hashes, generated_ids, steps, strict=True):
                top_val, top_id = scores.max(), int(scores.argmax())
                # `max` carries NaN, whose ratios compare to nothing: such a step has no top token
                # to store.
                assert math.isfinite(top_val), f"reference scores peak at {float(top_val)}"
                probs = (scores - top_val).exp()
                kept = (probs >= self.THRESHOLD).nonzero().flatten().tolist()
                computed[prefix_hash] = CachedStep(
                    top=top_id,
                    threshold=self.THRESHOLD,
                    ratios={str(int(idx)): float(probs[idx]) for idx in kept},
                )
                ratio = float(probs[token])
                assert ratio >= min_ratio, (
                    f"token {token} probability ratio {ratio:.4f} < {min_ratio} "
                    + f"(expected {top_id})"
                )
        finally:
            self.save(path, computed)
