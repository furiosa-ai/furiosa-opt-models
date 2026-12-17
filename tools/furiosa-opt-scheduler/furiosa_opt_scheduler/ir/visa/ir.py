"""Canonical `OpId`-keyed `VisaIr` and `OpWork` projected directly from `--dump-visa` JSON."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from ...result import Err, Ok, Result
from .. import work
from ..schedule.ir import OpId
from ..schema import ParseError
from .liveness import DmLive
from .schema import RawVisaDocument
from .walk import WalkState

__all__ = ["OpWork", "VisaIr", "load_visa_ir", "parse_visa_ir"]


@dataclass(frozen=True, slots=True)
class OpWork:
    """Lowered hardware work items and internal scratch memory for one `OpId`."""

    items: tuple[work.Item, ...] = ()
    scratch: work.Memory = field(default_factory=work.Memory)


@dataclass(frozen=True, slots=True)
class VisaIr:
    """Scoped `--dump-visa` hardware work keyed by `OpId` with static memory footprint."""

    function: str
    chips: int
    ops: PyMapping[OpId, OpWork]
    static: work.Memory = field(default_factory=work.Memory)

    def work_for(self, op_id: OpId, origin: OpId | None = None) -> OpWork | None:
        """Returns `OpWork` for `op_id`, falling back to cloned provenance `origin`."""
        if (ow := self.ops.get(op_id)) is not None:
            return ow
        return self.ops.get(origin) if origin is not None else None


def parse_visa_ir(raw: bytes | str, source: Path = Path("<memory>")) -> Result[VisaIr, ParseError]:
    """Parses `--dump-visa` JSON bytes/text and projects `"op:{id}"` scopes onto `OpId`."""
    try:
        doc = RawVisaDocument.model_validate_json(raw)
    except ValidationError as exc:
        return Err(ParseError(source, str(exc)))
    if not doc.functions:
        return Err(ParseError(source, "empty functions map in VISA dump"))
    fn_name, chips = next(iter(doc.functions)), 1
    if doc.launches:
        launch_fn, cfg = doc.launches[0]
        if launch_fn in doc.functions:
            fn_name = launch_fn
        if cfg.chip > 0:
            chips = cfg.chip
    state = WalkState(fn_name, chips, None)
    state.walk(doc.functions[fn_name].body)

    def is_op_origin(orig: str) -> bool:
        return orig.startswith("op:") and orig[3:].isdigit()

    dm_lives = state.live.finalize()
    trf_lives = tuple(lv.as_slice() for lv in state.trf_live.finalize())
    vrf_lives = tuple(lv.as_slice() for lv in state.vrf_live.finalize())
    sl_lives = tuple(lv.as_slice() for lv in dm_lives)

    peak_dm, out_dm = DmLive.origin_dm(dm_lives, fn_name)
    peak_sl, out_sl = DmLive.origin_dm(sl_lives, fn_name)
    peak_trf = DmLive.origin_dm(trf_lives, fn_name)[0]
    peak_vrf = DmLive.origin_dm(vrf_lives, fn_name)[0]

    items_by_orig: dict[str, list[work.Item]] = {}
    for item in state.items:
        if is_op_origin(item.origin):
            items_by_orig.setdefault(item.origin, []).append(item)

    op_origins = {
        orig
        for orig in (*items_by_orig, *peak_dm, *out_dm, *peak_sl, *out_sl, *peak_trf, *peak_vrf)
        if is_op_origin(orig)
    }
    ops: dict[OpId, OpWork] = {}
    for orig in sorted(op_origins, key=lambda s: int(s[3:])):
        oid = OpId(int(orig[3:]))
        scratch = work.Memory(
            dm=max(0, peak_dm.get(orig, 0) - out_dm.get(orig, 0)),
            slice_dm=max(0, peak_sl.get(orig, 0) - out_sl.get(orig, 0)),
            trf=peak_trf.get(orig, 0),
            vrf=peak_vrf.get(orig, 0),
        )
        ops[oid] = OpWork(items=tuple(items_by_orig.get(orig, ())), scratch=scratch)

    static_dm = DmLive.sweep_peak(tuple(lv for lv in dm_lives if not is_op_origin(lv.origin)))
    static_sl = DmLive.sweep_peak(tuple(lv for lv in sl_lives if not is_op_origin(lv.origin)))
    static_trf = DmLive.sweep_peak(tuple(lv for lv in trf_lives if not is_op_origin(lv.origin)))
    static_vrf = DmLive.sweep_peak(tuple(lv for lv in vrf_lives if not is_op_origin(lv.origin)))
    static = work.Memory(dm=static_dm, slice_dm=static_sl, trf=static_trf, vrf=static_vrf)
    return Ok(VisaIr(function=fn_name, chips=chips, ops=ops, static=static))


def load_visa_ir(path: Path) -> Result[VisaIr, ParseError]:
    """Loads `--dump-visa` JSON from `path` and projects `"op:{id}"` scopes onto `OpId`."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return Err(ParseError(path, str(exc)))
    return parse_visa_ir(raw, path)
