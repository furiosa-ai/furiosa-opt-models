"""A reliable-connection queue pair over libibverbs, for one-sided reads and writes between
registered memory regions.

libibverbs is loaded with ctypes: the package has no build step, and the same code runs on a GPU
node and an RNGD node. `ibv_post_send` and `ibv_poll_cq` are inline wrappers in `verbs.h` over two
function pointers of `struct ibv_context`, which `Link` calls directly.
"""

from __future__ import annotations

import ctypes as C
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Iterable

    from furiosa_opt_kvlink.layout import Copy

PORT: Final = 1
# Access a region grants: local write, remote write, remote read.
ACCESS: Final = 0x7
# Bytes one work request moves at most: a message of a reliable connection is below 2 GiB, and a
# device may bound it lower.
MESSAGE: Final = 256 << 20
# Work requests in flight on a queue pair.
DEPTH: Final = 64
MTU: Final = {256: 1, 512: 2, 1024: 3, 2048: 4, 4096: 5}

_WRITE: Final = 0
_READ: Final = 4
_SIGNALED: Final = 2
_RC: Final = 2
_P = C.c_void_p


class _Sge(C.Structure):
    _fields_ = [("addr", C.c_uint64), ("length", C.c_uint32), ("lkey", C.c_uint32)]


class _Rdma(C.Structure):
    _fields_ = [("remote_addr", C.c_uint64), ("rkey", C.c_uint32)]


class _Atomic(C.Structure):
    _fields_ = [
        ("compare_add", C.c_uint64),
        ("swap", C.c_uint64),
        ("remote_addr", C.c_uint64),
        ("rkey", C.c_uint32),
    ]


class _Wr(C.Union):
    _fields_ = [("rdma", _Rdma), ("atomic", _Atomic)]


class _SendWr(C.Structure):
    _fields_ = [
        ("wr_id", C.c_uint64),
        ("next", _P),
        ("sg_list", C.POINTER(_Sge)),
        ("num_sge", C.c_int),
        ("opcode", C.c_int),
        ("send_flags", C.c_uint),
        ("imm_data", C.c_uint32),
        ("wr", _Wr),
        ("xrc_remote_srqn", C.c_uint32),
        ("tail", C.c_uint64 * 6),
    ]


class _QpCap(C.Structure):
    _fields_ = [
        ("max_send_wr", C.c_uint32),
        ("max_recv_wr", C.c_uint32),
        ("max_send_sge", C.c_uint32),
        ("max_recv_sge", C.c_uint32),
        ("max_inline_data", C.c_uint32),
    ]


class _QpInitAttr(C.Structure):
    _fields_ = [
        ("qp_context", _P),
        ("send_cq", _P),
        ("recv_cq", _P),
        ("srq", _P),
        ("cap", _QpCap),
        ("qp_type", C.c_int),
        ("sq_sig_all", C.c_int),
    ]


class _GlobalRoute(C.Structure):
    _fields_ = [
        ("dgid", C.c_ubyte * 16),
        ("flow_label", C.c_uint32),
        ("sgid_index", C.c_uint8),
        ("hop_limit", C.c_uint8),
        ("traffic_class", C.c_uint8),
    ]


class _AhAttr(C.Structure):
    _fields_ = [
        ("grh", _GlobalRoute),
        ("dlid", C.c_uint16),
        ("sl", C.c_uint8),
        ("src_path_bits", C.c_uint8),
        ("static_rate", C.c_uint8),
        ("is_global", C.c_uint8),
        ("port_num", C.c_uint8),
    ]


class _QpAttr(C.Structure):
    _fields_ = [
        ("qp_state", C.c_int),
        ("cur_qp_state", C.c_int),
        ("path_mtu", C.c_int),
        ("path_mig_state", C.c_int),
        ("qkey", C.c_uint32),
        ("rq_psn", C.c_uint32),
        ("sq_psn", C.c_uint32),
        ("dest_qp_num", C.c_uint32),
        ("qp_access_flags", C.c_uint),
        ("cap", _QpCap),
        ("ah_attr", _AhAttr),
        ("alt_ah_attr", _AhAttr),
        ("pkey_index", C.c_uint16),
        ("alt_pkey_index", C.c_uint16),
        ("en_sqd_async_notify", C.c_uint8),
        ("sq_draining", C.c_uint8),
        ("max_rd_atomic", C.c_uint8),
        ("max_dest_rd_atomic", C.c_uint8),
        ("min_rnr_timer", C.c_uint8),
        ("port_num", C.c_uint8),
        ("timeout", C.c_uint8),
        ("retry_cnt", C.c_uint8),
        ("rnr_retry", C.c_uint8),
        ("alt_port_num", C.c_uint8),
        ("alt_timeout", C.c_uint8),
        ("rate_limit", C.c_uint32),
    ]


class _Mr(C.Structure):
    _fields_ = [
        ("context", _P),
        ("pd", _P),
        ("addr", _P),
        ("length", C.c_size_t),
        ("handle", C.c_uint32),
        ("lkey", C.c_uint32),
        ("rkey", C.c_uint32),
    ]


# The layouts of `verbs.h` on x86-64 and aarch64 Linux.
assert (C.sizeof(_SendWr), C.sizeof(_AhAttr), C.sizeof(_QpAttr)) == (128, 32, 140)

_library: C.CDLL | None = None


def _ibverbs() -> C.CDLL:
    """libibverbs, loaded once with the signatures this module calls."""
    global _library  # noqa: PLW0603
    if _library is None:
        library = C.CDLL("libibverbs.so.1", use_errno=True)
        library.ibv_get_device_list.restype = C.POINTER(_P)
        library.ibv_free_device_list.restype = None
        library.ibv_free_device_list.argtypes = [C.POINTER(_P)]
        library.ibv_get_device_name.restype = C.c_char_p
        library.ibv_get_device_name.argtypes = [_P]
        for name, result, arguments in (
            ("ibv_open_device", _P, [_P]),
            ("ibv_close_device", C.c_int, [_P]),
            ("ibv_alloc_pd", _P, [_P]),
            ("ibv_dealloc_pd", C.c_int, [_P]),
            ("ibv_create_cq", _P, [_P, C.c_int, _P, _P, C.c_int]),
            ("ibv_destroy_cq", C.c_int, [_P]),
            ("ibv_create_qp", _P, [_P, C.POINTER(_QpInitAttr)]),
            ("ibv_destroy_qp", C.c_int, [_P]),
            ("ibv_modify_qp", C.c_int, [_P, C.POINTER(_QpAttr), C.c_int]),
            ("ibv_reg_dmabuf_mr", _P, [_P, C.c_uint64, C.c_size_t, C.c_uint64, C.c_int, C.c_int]),
            ("ibv_dereg_mr", C.c_int, [_P]),
            ("ibv_query_gid", C.c_int, [_P, C.c_uint8, C.c_int, _P]),
        ):
            function = getattr(library, name)
            function.restype = result
            function.argtypes = arguments
        _library = library
    return _library


class TransferError(RuntimeError):
    """A read or write that did not complete: the bytes of its copies are unknown."""


def _fail(what: str) -> OSError:
    code = C.get_errno()
    return OSError(code, f"{what}: {os.strerror(code)}")


def first() -> str:
    """The first RDMA device of the system, by name. Raises `LookupError` when it has none."""
    try:
        return min(path.name for path in Path("/sys/class/infiniband").iterdir())
    except (OSError, ValueError):
        raise LookupError("the system has no RDMA device") from None


def roce_v2(device: str) -> int:
    """Index of `device`'s first IPv4 RoCE v2 GID. Raises `LookupError` when it has none."""
    port = Path("/sys/class/infiniband") / device / "ports" / str(PORT)
    for index in range(256):
        try:
            gid = (port / "gids" / str(index)).read_text().strip()
            kind = (port / "gid_attrs" / "types" / str(index)).read_text().strip()
        except OSError:
            continue
        if kind == "RoCE v2" and gid.startswith("0000:0000:0000:0000:0000:ffff:"):
            return index
    raise LookupError(f"{device} has no IPv4 RoCE v2 address")


@dataclass(frozen=True)
class Region:
    """Registered memory: `key` names it to this side's work requests, `remote` to the peer's."""

    key: int
    remote: int
    length: int


@dataclass(frozen=True)
class Address:
    """What a peer needs to connect to a link."""

    gid: str
    queue: int


class Link:
    """One queue pair on `device`, addressed by its GID at `gid`."""

    def __init__(self, device: str, gid: int) -> None:
        # What `close` releases, from before the first of them exists: a link that fails to open
        # keeps nothing.
        self._context = self._domain = self._completions = self._queue = 0
        # Key of each region -> its `struct ibv_mr`.
        self._regions: dict[int, int] = {}
        try:
            self._open(device, gid)
        except BaseException:
            self.close()
            raise

    def _open(self, device: str, gid: int) -> None:
        ibv = _ibverbs()
        count = C.c_int()
        devices = ibv.ibv_get_device_list(C.byref(count))
        if not devices:
            raise _fail("listing the RDMA devices")
        try:
            names = [ibv.ibv_get_device_name(devices[i]).decode() for i in range(count.value)]
            if device not in names:
                raise LookupError(f"{device} is not among the RDMA devices {names}")
            self._context = ibv.ibv_open_device(devices[names.index(device)]) or 0
            if not self._context:
                raise _fail(f"opening {device}")
        finally:
            # An open device outlives the list that named it.
            ibv.ibv_free_device_list(devices)
        self._domain = ibv.ibv_alloc_pd(self._context) or 0
        self._completions = ibv.ibv_create_cq(self._context, 2 * DEPTH, None, None, 0) or 0
        if not self._domain or not self._completions:
            raise _fail(f"allocating on {device}")
        operations = self._context + C.sizeof(_P)
        self._poll = C.CFUNCTYPE(C.c_int, _P, C.c_int, _P)(
            _P.from_address(operations + 11 * C.sizeof(_P)).value
        )
        self._post = C.CFUNCTYPE(C.c_int, _P, C.POINTER(_SendWr), C.POINTER(_P))(
            _P.from_address(operations + 25 * C.sizeof(_P)).value
        )
        raw = (C.c_ubyte * 16)()
        if ibv.ibv_query_gid(self._context, PORT, gid, raw) or not any(raw):
            raise LookupError(f"{device} has no address at GID index {gid}")
        self._gid = gid
        attributes = _QpInitAttr(send_cq=self._completions, recv_cq=self._completions, qp_type=_RC)
        attributes.cap = _QpCap(DEPTH, 1, 1, 1, 0)
        self._queue = ibv.ibv_create_qp(self._domain, C.byref(attributes)) or 0
        if not self._queue:
            raise _fail("creating a queue pair")
        # `qp_num` follows six pointers and the handle in `struct ibv_qp`.
        number = C.c_uint32.from_address(self._queue + 6 * C.sizeof(_P) + 4).value
        self.address = Address(bytes(raw).hex(), number)
        state = _QpAttr(qp_state=1, pkey_index=0, port_num=PORT, qp_access_flags=ACCESS)
        self._modify(state, 0x1 | 0x10 | 0x20 | 0x8, "initializing the queue pair")

    def _modify(self, attributes: _QpAttr, mask: int, what: str) -> None:
        code: int = _ibverbs().ibv_modify_qp(self._queue, C.byref(attributes), mask)
        if code:
            raise OSError(code, f"{what}: {os.strerror(code)}")

    def connect(self, peer: Address, mtu: int = 4096) -> None:
        """Connect to `peer`'s queue pair; both sides connect before either moves bytes."""
        ready = _QpAttr(
            qp_state=2,
            path_mtu=MTU[mtu],
            dest_qp_num=peer.queue,
            rq_psn=0,
            max_dest_rd_atomic=1,
            min_rnr_timer=12,
        )
        ready.ah_attr.is_global = 1
        ready.ah_attr.port_num = PORT
        ready.ah_attr.grh.dgid = (C.c_ubyte * 16)(*bytes.fromhex(peer.gid))
        ready.ah_attr.grh.sgid_index = self._gid
        ready.ah_attr.grh.hop_limit = 64
        self._modify(
            ready,
            0x1 | 0x80 | 0x100 | 0x100000 | 0x1000 | 0x20000 | 0x8000,
            "resolving the path to the peer",
        )
        sending = _QpAttr(
            qp_state=3, sq_psn=0, timeout=14, retry_cnt=7, rnr_retry=7, max_rd_atomic=1
        )
        self._modify(sending, 0x1 | 0x200 | 0x400 | 0x800 | 0x10000 | 0x2000, "connecting")

    def register(self, dmabuf: int, length: int) -> Region:
        """Register the first `length` bytes of the dma-buf `dmabuf`; a copy addresses the region
        by byte offset from its start."""
        region: int = _ibverbs().ibv_reg_dmabuf_mr(self._domain, 0, length, 0, dmabuf, ACCESS)
        if not region:
            raise _fail(f"registering {length} bytes of device memory")
        fields = _Mr.from_address(region)
        self._regions[fields.lkey] = region
        return Region(fields.lkey, fields.rkey, length)

    def deregister(self, region: Region) -> None:
        """Give up `region`, which no copy in flight names: the NIC no longer keeps its memory."""
        handle = self._regions.pop(region.key, None)
        if handle is None:
            raise ValueError("the link holds no such region")
        code: int = _ibverbs().ibv_dereg_mr(handle)
        if code:
            raise OSError(code, f"deregistering a region: {os.strerror(code)}")

    def write(self, local: Region, remote: int, copies: Iterable[Copy], timeout: float = 60) -> int:
        """Write each copy's bytes from `local` at its `source` to the peer's region `remote` at
        its `target`; return the bytes moved once every write completed.

        Raises `TransferError` when a write fails or none completes within `timeout` seconds.
        """
        return self._move(_WRITE, local, remote, copies, timeout)

    def read(self, local: Region, remote: int, copies: Iterable[Copy], timeout: float = 60) -> int:
        """Read each copy's bytes from the peer's region `remote` at its `target` into `local` at
        its `source`; return the bytes moved once every read completed."""
        return self._move(_READ, local, remote, copies, timeout)

    def _move(
        self, opcode: int, local: Region, remote: int, copies: Iterable[Copy], timeout: float
    ) -> int:
        requests: list[tuple[_Sge, _SendWr]] = []
        for copy in copies:
            if copy.source < 0 or copy.source + copy.length > local.length:
                raise ValueError("a copy lies outside the local region")
            for start in range(0, copy.length, MESSAGE):
                length = min(MESSAGE, copy.length - start)
                element = _Sge(copy.source + start, length, local.key)
                request = _SendWr(
                    wr_id=len(requests),
                    sg_list=C.pointer(element),
                    num_sge=1,
                    opcode=opcode,
                    send_flags=_SIGNALED,
                )
                request.wr.rdma.remote_addr = copy.target + start
                request.wr.rdma.rkey = remote
                requests.append((element, request))
        posted = pending = moved = 0
        completion = (C.c_ubyte * 64)()
        rejected = _P()
        last = time.monotonic()
        while posted < len(requests) or pending:
            while posted < len(requests) and pending < DEPTH:
                code: int = self._post(self._queue, C.byref(requests[posted][1]), C.byref(rejected))
                if code:
                    raise TransferError(f"posting a work request: {os.strerror(code)}")
                posted += 1
                pending += 1
            found: int = self._poll(self._completions, 1, completion)
            if found < 0:
                raise TransferError("polling for completions failed")
            if found:
                # `wr_id`, then `status` and `opcode`, then `vendor_err`.
                index = int.from_bytes(bytes(completion[0:8]), "little")
                status = int.from_bytes(bytes(completion[8:12]), "little")
                if status:
                    vendor = int.from_bytes(bytes(completion[16:20]), "little")
                    raise TransferError(
                        f"work request {index} ended with status {status} (vendor {vendor:#x})"
                    )
                moved += requests[index][0].length
                pending -= 1
                last = time.monotonic()
            elif time.monotonic() - last > timeout:
                raise TransferError(f"no completion within {timeout} seconds")
        return moved

    def close(self) -> None:
        """Release the queue pair and its regions; the link moves nothing afterwards."""
        ibv = _ibverbs()
        if self._queue:
            _ = ibv.ibv_destroy_qp(self._queue)
            self._queue = 0
        for region in self._regions.values():
            _ = ibv.ibv_dereg_mr(region)
        self._regions.clear()
        if self._completions:
            _ = ibv.ibv_destroy_cq(self._completions)
            self._completions = 0
        if self._domain:
            _ = ibv.ibv_dealloc_pd(self._domain)
            self._domain = 0
        if self._context:
            _ = ibv.ibv_close_device(self._context)
            self._context = 0
