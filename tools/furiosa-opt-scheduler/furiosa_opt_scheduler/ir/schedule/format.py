"""Typed Rust formatting for `Tensor`, `Scaled`, `ExecMethod`, and generic `Run` calls."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ..mapping import Broadcast
from ..mapping import render as render_mapping
from .layout import (
    DmTensor,
    DpeTensor,
    HbmTensor,
    SpmTensor,
    Tensor,
    TrfTensor,
    VrfTensor,
    rewrite_tile,
)
from .terms import OpKind
from .tile import resolve_tile_axis
from .tree import Branch, Each, Run, Step

__all__ = [
    "collect_synthesized", "collect_tiles", "format_typed_ctor", "format_typed_load",
    "format_typed_op", "render_tensor_type", "rescale_for_tile", "strip_pipeline_suffix",
    "synthesized_keys", "tensor_alias",
]  # fmt: skip

TYPED_METHOD_KINDS = frozenset({OpKind.TRANSFER, OpKind.CONTRACT})
PIPELINE_TAGS = frozenset({"next", "init", "last", "a", "b"})


def strip_pipeline_suffix(name: str) -> str:
    """Strips trailing pipeline stage tags (`_next`, `_init`, `_last`, `_a`, `_b`, `_<k>`)."""
    parts = name.split("_")
    while len(parts) > 1 and (parts[-1] in PIPELINE_TAGS or parts[-1].isdigit()):
        parts.pop()
    return "_".join(parts)


def synthesized_keys(steps: tuple[Step, ...]) -> frozenset[str]:
    """Collects destination tensor keys produced by scheduler-synthesized `Run` nodes."""
    keys: set[str] = set()
    for s in steps:
        if isinstance(s, Run):
            if s.synthesized_dst:
                raw = s.dst_tensor or s.output
                keys.update((raw, strip_pipeline_suffix(raw)))
        elif isinstance(s, Each):
            keys.update(synthesized_keys(s.body))
        else:
            keys.update(synthesized_keys((*s.then_body, *s.else_body)))
    return frozenset(keys)


def collect_tiles(steps: tuple[Step, ...]) -> tuple[int, ...]:
    """Collects distinct enclosing tile widths appearing in `steps` in source order."""
    found = tuple(
        t for s in steps for t in (
            ((s.tile,) if s.tile is not None else collect_tiles(s.body))
            if isinstance(s, Each)
            else (*collect_tiles(s.then_body), *collect_tiles(s.else_body))
            if isinstance(s, Branch) else ()
        )
    )  # fmt: skip
    return tuple(dict.fromkeys(found))


def rescale_for_tile(tensor: Tensor, tile: int | None, tile_axis: str | None = None) -> Tensor:
    """Rewrites `tile_axis` in `tensor` to `tile` via structured `Mapping.rescale`."""
    if tile is None or tile <= 0 or not tile_axis:
        return tensor
    old = tensor.axis_sizes().get(tile_axis, 0)
    return tensor.rescale(tile_axis, old, tile) if old > 0 and old != tile else tensor


def render_tensor_type(
    tensor: Tensor,
    scale: Tensor | None = None,
    tile: int | None = None,
    *,
    chip_alias: bool = False,
    tile_axis: str | None = None,
) -> str:
    """Renders a structured `Tensor` (and optional companion scales) to Rust type syntax."""

    def format_one(t: Tensor) -> str:
        cur = rescale_for_tile(t, tile, tile_axis)
        sc = cur.scalar.value
        is_one = isinstance(cur.chip, Broadcast) and cur.chip.size == 1
        ch = "Chip" if chip_alias and is_one else render_mapping(cur.chip)
        match cur:
            case HbmTensor():
                return f"HbmTensor<{sc}, {ch}, {render_mapping(cur.element)}>"
            case DmTensor():
                cl, sl = render_mapping(cur.cluster), render_mapping(cur.slice)
                return f"DmTensor<{sc}, {ch}, {cl}, {sl}, {render_mapping(cur.element)}>"
            case TrfTensor():
                cl, sl = render_mapping(cur.cluster), render_mapping(cur.slice)
                ln = render_mapping(cur.lane)
                return f"TrfTensor<{sc}, {ch}, {cl}, {sl}, {ln}, {render_mapping(cur.element)}>"
            case VrfTensor():
                cl, sl = render_mapping(cur.cluster), render_mapping(cur.slice)
                return f"VrfTensor<{sc}, {ch}, {cl}, {sl}, {render_mapping(cur.element)}>"
            case SpmTensor():
                cl, pe = render_mapping(cur.cluster), render_mapping(cur.pe)
                return f"SpmTensor<{sc}, {ch}, {cl}, {pe}, {render_mapping(cur.element)}>"
            case DpeTensor():
                cl, sl = render_mapping(cur.cluster), render_mapping(cur.slice)
                tm, ln = render_mapping(cur.time), render_mapping(cur.lane)
                pk = render_mapping(cur.packet)
                return f"DpeTensor<{sc}, {ch}, {cl}, {sl}, {tm}, {ln}, {pk}>"

    base = format_one(tensor)
    return f"Scaled<{base}, {format_one(scale)}, Fp8Block>" if scale is not None else base


def tensor_alias(name: str, tensor: Tensor, is_primary_hbm: bool = False) -> str:
    """Computes the canonical PascalCase `pub mod mapping` alias for `tensor`."""
    pascal = "".join(p.capitalize() for p in name.split("_") if p) or "State"
    match tensor:
        case HbmTensor():
            if is_primary_hbm:
                return "OutputHbm"
            suf = "Hbm"
        case DmTensor():
            suf = "Dm"
        case SpmTensor():
            suf = "Spm"
        case TrfTensor():
            suf = "Trf"
        case VrfTensor():
            suf = "Vrf"
        case DpeTensor():
            suf = "Dpe"
    return pascal if pascal.endswith(suf) else f"{pascal}{suf}"


def collect_synthesized(
    steps: tuple[Step, ...], tensors: PyMapping[str, Tensor], reserved: PyMapping[str, str]
) -> tuple[tuple[tuple[str, Tensor, Tensor | None, int | None], ...], dict[str, str]]:
    """Collects `(alias, tensor, scale, tile)` declarations for scheduler-synthesized `Run`s."""
    decls: list[tuple[str, Tensor, Tensor | None, int | None]] = []
    aliases: dict[str, str] = {}
    used = set(reserved.values())

    def walk(body: tuple[Step, ...], tile: int | None, tile_axis: str | None) -> None:
        for s in body:
            if isinstance(s, Run):
                if not s.synthesized_dst:
                    continue
                key = s.dst_tensor or s.output
                t = tensors.get(key) or tensors.get(strip_pipeline_suffix(key))
                if t is None or t.name in aliases:
                    continue
                if t.name in reserved:
                    aliases[t.name] = reserved[t.name]
                    continue
                al = tensor_alias(t.name, t)
                while al in used:
                    al = f"{al}Alt"
                used.add(al)
                aliases[t.name] = al
                sc_t = tensors.get(f"{t.name}_scales")
                rt = rescale_for_tile(t, tile, tile_axis)
                rs = rescale_for_tile(sc_t, tile, tile_axis) if sc_t is not None else None
                decls.append((al, rt, rs, tile))
            elif isinstance(s, Each):
                nt = s.tile if s.tile else tile
                na = resolve_tile_axis(s, tensors) if s.tile else tile_axis
                walk(s.body, nt, na)
            else:
                walk(s.then_body, tile, tile_axis)
                walk(s.else_body, tile, tile_axis)

    walk(steps, None, None)
    return tuple(decls), aliases


def format_typed_load(
    step: Run, tile: int | None, synth_aliases: PyMapping[str, str], tensors: PyMapping[str, Tensor]
) -> str:
    """Formats the destination type argument of a `scope.load` leaf invocation."""
    key = step.dst_tensor or step.output
    base = strip_pipeline_suffix(key)
    if step.synthesized_dst and (alias := synth_aliases.get(key) or synth_aliases.get(base)):
        return f"mapping::{alias}"
    if step.type_args:
        return rewrite_tile(step.type_args[0], tile) if tile else step.type_args[0]
    if step.synthesized_dst and (t := tensors.get(key) or tensors.get(base)) is not None:
        return render_tensor_type(t, tensors.get(f"{t.name}_scales"), tile)
    return "_"


def format_typed_ctor(
    step: Run, tile: int | None, synth_aliases: PyMapping[str, str], tensors: PyMapping[str, Tensor]
) -> str:
    """Formats `Op::<Dst, Method>::new()`, honoring scheduler-rewritten layout and `ExecMethod`."""
    if step.op_kind not in TYPED_METHOD_KINDS:
        return step.format_ctor(tile)
    key = step.dst_tensor or step.output
    base = strip_pipeline_suffix(key)
    alias = synth_aliases.get(key) or synth_aliases.get(base)
    has_meth = (
        step.exec_method is not None or step.tu is not None
        or step.dma is not None or step.switch is not None
    )  # fmt: skip
    use_dst = step.synthesized_dst and (
        alias is not None or (tensors.get(key) or tensors.get(base)) is not None
    )
    use_meth = has_meth and (
        step.synthesized_dst
        or (len(step.type_args) == 2 and step.method.format_rust() != step.type_args[1])
        or (step.call is not None and not step.type_args and step.exec_method is not None)
    )
    if not use_dst and not use_meth:
        return step.format_ctor(tile)
    if use_dst and alias is not None:
        dst_s = f"mapping::{alias}"
    elif use_dst and (t := tensors.get(key) or tensors.get(base)) is not None:
        dst_s = render_tensor_type(t, tensors.get(f"{t.name}_scales"), tile)
    elif step.type_args:
        dst_s = rewrite_tile(step.type_args[0], tile) if tile else step.type_args[0]
    elif (t := tensors.get(key) or tensors.get(base)) is not None:
        dst_s = render_tensor_type(t, tensors.get(f"{t.name}_scales"), tile)
    else:
        return step.format_ctor(tile)
    meth_s = (
        step.method.format_rust() if (has_meth or len(step.type_args) < 2) else step.type_args[1]
    )
    return f"{step.op_kind.value}::<{dst_s}, {meth_s}>::new()"


def format_typed_op(
    step: Run, tile: int | None, synth_aliases: PyMapping[str, str], tensors: PyMapping[str, Tensor]
) -> str:
    """Formats `Op<Dst, Method>` for `call=None` runs, honoring rewritten layout and method."""
    if step.op_kind not in TYPED_METHOD_KINDS:
        return step.format_op(tile)
    ctor = format_typed_ctor(step, tile, synth_aliases, tensors)
    if ctor.endswith("::new()") and "::<" in ctor:
        head, rest = ctor[:-7].split("::<", 1)
        return f"{head}<{rest}"
    return step.format_op(tile)
