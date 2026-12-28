"""What a draft model must share with its target, and the device it runs on."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

import furiosa_opt_models as engine


def draft_device(
    target: engine.Device, requested: engine.Placement | None, parallelism: int
) -> engine.Device:
    """Reuse the target by default; explicit matches reuse it and disjoint chips open another.

    Explicit placements must match `parallelism`; partial chip overlap is refused.
    """
    if requested is None:
        return target
    if len(requested.chips) != parallelism:
        raise ValueError(
            f"draft placement must provide {parallelism} chips; got {len(requested.chips)}"
        )
    if requested == target.placement:
        return target
    if set(requested.chips) & set(target.placement.chips):
        raise ValueError(
            f"draft placement {requested!r} overlaps target placement {target.placement!r}"
        )
    return engine.Device(requested)


def paged_blocks(caches: Sequence[engine.decoder.cache.Spec], role: str) -> tuple[int, ...]:
    """The block size of each paged cache, refusing any other kind of cache."""
    sizes = tuple(
        cache.block_size for cache in caches if isinstance(cache, engine.decoder.cache.Spec.Paged)
    )
    if not sizes or len(sizes) != len(caches):
        raise ValueError(f"{role} decoder requires paged attention caches")
    return sizes


def validate_draft_decoder(
    target: engine.decoder.Spec | engine.decoder.ClassifierSpec,
    draft: engine.decoder.Spec,
    context: int,
) -> None:
    """Require matching paged-cache blocks and a draft window of at least `context` positions."""
    target_blocks = paged_blocks(target.cache, "target")
    draft_blocks = paged_blocks(draft.cache, "draft")
    if draft_blocks != target_blocks:
        raise ValueError(
            "target and draft cache block sizes differ "
            f"(target {target_blocks}, draft {draft_blocks})"
        )
    if draft.window < context:
        raise ValueError(
            f"draft context window {draft.window} is shorter than required context {context}"
        )


def validate_draft_vocabulary(target: int, draft: int) -> None:
    """Refuse a draft whose token IDs cannot index the target's vocabulary."""
    if target != draft:
        raise ValueError(
            f"draft vocabulary size {draft} does not match target vocabulary size {target}"
        )


def resolve_mask_token(config: Mapping[str, object], vocabulary: int) -> int | None:
    """The mask token a parallel draft model's config names: `dflash_config.mask_token_id` if
    present, a set `mask_token_id`, else the first present of `dspark_noise_token_id`, `pard_token`
    and `ptd_token_id`; none if that names none, and refused unless in `vocabulary`."""
    dflash = config.get("dflash_config")
    if isinstance(dflash, Mapping) and "mask_token_id" in dflash:
        token = cast("Mapping[str, object]", dflash)["mask_token_id"]
    elif config.get("mask_token_id") is not None:
        token = config["mask_token_id"]
    else:
        names = ("dspark_noise_token_id", "pard_token", "ptd_token_id")
        token = next((config[name] for name in names if name in config), None)
    # A JSON boolean is an `int` too, and names no token.
    if token is None or (type(token) is int and 0 <= token < vocabulary):
        return token
    raise ValueError(f"mask token ID {token!r} must lie in the vocabulary of {vocabulary} tokens")
