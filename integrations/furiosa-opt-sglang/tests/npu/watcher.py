"""Watch whether the test server reallocates host pages while their backups are still in flight."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, cast

from furiosa_opt_sglang import offload
from furiosa_opt_sglang import transfer as transfer_module
from furiosa_opt_sglang.diagnostics import TRANSFER_TRACE_ENV, current_request_label
from furiosa_opt_sglang.transfer import _copy_trace_id

if TYPE_CHECKING:
    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.cache import Cache


def _trace(event: str, **fields: object) -> None:
    if os.environ.get(TRANSFER_TRACE_ENV) != "1":
        return
    print(
        "HICACHE_WATCHER "
        + json.dumps(
            {
                "event": event,
                "pid": os.getpid(),
                "monotonic_ns": time.monotonic_ns(),
                **fields,
            },
            sort_keys=True,
        ),
        flush=True,
    )


def _indices(value: object) -> list[int] | None:
    if value is None:
        return None
    tolist = getattr(value, "tolist", None)
    if tolist is None:
        return None
    return [int(index) for index in tolist()]


def _node_span(node: object) -> tuple[int, int, int]:
    key_length = len(node.key)
    path = []
    parent = node.parent
    while parent is not None and parent.parent is not None:
        path.append(len(parent.key))
        parent = parent.parent
    start = sum(reversed(path))
    return start, start + key_length, key_length


class WatchedCopier:
    """Record host-page backups so tests can observe page reuse."""

    def __init__(self, copier: engine.Copier, written: dict[int, engine.Copy]) -> None:
        self.copier = copier
        self.written = written
        self.state_lock = Lock()
        self.copy_in = copier.copy_in

    def shutdown(self) -> None:
        self.copier.shutdown()

    def copy_out(
        self,
        pages: list[tuple[int, list[tuple[int, int]]]],
        host: engine.HostBufferPool,
        *,
        coalesce: bool = False,
    ) -> engine.Copy:
        if not pages:
            return self.copier.copy_out(pages, host, coalesce=coalesce)
        copy = self.copier.copy_out(pages, host, coalesce=coalesce)
        copy_trace_id = _copy_trace_id(copy) if os.environ.get(TRANSFER_TRACE_ENV) == "1" else None
        page_indices = [buffer_index for buffer_index, _ in pages]
        with self.state_lock:
            for buffer_index in page_indices:
                self.written[buffer_index] = copy
        _trace(
            "copy.queued",
            copy_object_id=id(copy),
            copy_trace_id=copy_trace_id,
            page_indices=page_indices,
            routes=[
                {
                    "host_page": buffer_index,
                    "device_pages": [
                        {"logical_group": group, "device_page": device_page}
                        for group, device_page in routes
                    ],
                }
                for buffer_index, routes in pages
            ],
        )
        return copy


def register() -> None:
    log = Path(__file__).with_name("allocations.jsonl")
    written: dict[int, engine.Copy] = {}
    host = offload.Host
    init, wait_host_pages_locked = (
        host.__init__,
        host._wait_host_pages_locked,
    )

    def initialize(
        self: offload.Host,
        cache: Cache,
        ratio: float,
        size: int,
        page_size: int,
        *,
        coalescing: bool = False,
    ) -> None:
        init(self, cache, ratio, size, page_size, coalescing=coalescing)
        watcher = WatchedCopier(self.copier, written)
        self._watcher_copier = watcher
        self.copier = cast("engine.Copier", watcher)

    def wait(self: offload.Host, page_ids: tuple[int, ...]) -> None:
        watcher = self._watcher_copier
        with watcher.state_lock:
            earlier = [(page, written.get(page)) for page in page_ids]
            observed = [(page, copy) for page, copy in earlier if copy is not None]
            copies = [copy for _, copy in observed]
            pending = sum(not copy.done() for copy in copies)
        _trace(
            "page_reuse.wait.begin",
            copies=[
                {"buffer_index": page, "copy_trace_id": _copy_trace_id(copy)}
                for page, copy in observed
            ],
            page_indices=list(page_ids),
            pending=pending,
            reused=len(observed),
        )

        def record(phase: str) -> None:
            allocation = {
                "phase": phase,
                "reused": len(observed),
                "pending": pending,
                "running": sum(not copy.done() for copy in copies),
            }
            with log.open("a") as lines:
                print(json.dumps(allocation), file=lines, flush=True)

        record("waiting")
        try:
            wait_host_pages_locked(self, page_ids)
        except BaseException:
            record("failed")
            _trace(
                "page_reuse.wait.error",
                page_indices=list(page_ids),
                reused=len(observed),
            )
            raise
        record("finished")
        with watcher.state_lock:
            for page in page_ids:
                written.pop(page, None)
        _trace(
            "page_reuse.wait.end",
            page_indices=list(page_ids),
            reused=len(observed),
        )

    host.__init__ = initialize
    host._wait_host_pages_locked = wait

    if os.environ.get(TRANSFER_TRACE_ENV) != "1":
        return

    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

    load_to_device_per_layer = host.load_to_device_per_layer

    def trace_load_to_device_per_layer(
        self: offload.Host,
        device_pool,
        host_indices,
        device_indices,
        layer_id: int,
        io_backend: str,
        *,
        is_draft: bool = False,
    ) -> None:
        load_to_device_per_layer(
            self,
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            is_draft=is_draft,
        )
        batch = getattr(self, "_copy_batch", None)
        routes = getattr(batch, "load_routes", None)
        route = None if routes is None else routes.get((id(device_indices), id(host_indices)))
        if route is None or not route.page_key.device:
            return
        reservation = getattr(batch, "reservation", None)
        _trace(
            "page.route",
            operation=None if reservation is None else reservation.operation_id,
            request=current_request_label(),
            direction="host_to_device",
            layer_id=layer_id,
            host_pages=list(route.page_key.host),
            device_pages=list(route.page_key.device),
            routes=[
                {
                    "host_page": host_page,
                    "device_pages": [
                        {"logical_group": group, "device_page": device_page}
                        for group, device_page in device_routes
                    ],
                }
                for host_page, device_routes in route.transfers
            ],
        )

    host.load_to_device_per_layer = trace_load_to_device_per_layer

    complete_layers = transfer_module._TransferOperation._complete_layers

    def trace_complete_layers(operation) -> None:
        on_layer_done = operation.on_layer_done
        if on_layer_done is None:
            return complete_layers(operation)

        def trace_layer_ready(layer_id: int) -> None:
            copies = next(
                (
                    copies
                    for submitted_layer, copies in operation._layer_copies
                    if submitted_layer == layer_id
                ),
                [],
            )
            _trace(
                "layer.ready.begin",
                operation=operation.operation_id,
                request=operation.request_label,
                layer_id=layer_id,
                copies=[_copy_trace_id(copy) for copy in copies],
            )
            on_layer_done(layer_id)
            _trace(
                "layer.ready.end",
                operation=operation.operation_id,
                request=operation.request_label,
                layer_id=layer_id,
            )

        operation.on_layer_done = trace_layer_ready
        try:
            complete_layers(operation)
        finally:
            operation.on_layer_done = on_layer_done

    transfer_module._TransferOperation._complete_layers = trace_complete_layers

    build_backup_spec = UnifiedTreeCore.build_backup_spec
    commit_backup = UnifiedTreeCore.commit_backup
    build_load_back_spec = UnifiedTreeCore.build_load_back_spec
    commit_load_back = UnifiedTreeCore.commit_load_back

    def describe_nodes(tree_core, node_ids, host_indices, device_indices=None):
        segments = []
        cursor = 0
        for node_id in node_ids:
            node = tree_core.node_by_id(node_id)
            full = node.component_data[ComponentType.FULL]
            start, end, length = _node_span(node)
            segment_length = len(full.host_value) if full.host_value is not None else length
            segment = {
                "node_id": node_id,
                "token_start": start,
                "token_end": end,
                "token_length": length,
                "host_token_indices": _indices(
                    None if host_indices is None else host_indices[cursor : cursor + segment_length]
                ),
            }
            if device_indices is not None:
                segment["device_token_indices"] = _indices(
                    device_indices[cursor : cursor + segment_length]
                )
            segments.append(segment)
            cursor += segment_length
        return segments

    def build_backup(self, node_id):
        result = build_backup_spec(self, node_id)
        device_indices, _ = result
        node = self.node_by_id(node_id)
        start, end, length = _node_span(node)
        _trace(
            "tree_transfer.build",
            request=current_request_label(),
            phase="backup_host",
            anchor_node_id=node_id,
            device_token_indices=_indices(device_indices),
            segments=[
                {
                    "node_id": node_id,
                    "token_start": start,
                    "token_end": end,
                    "token_length": length,
                    "device_token_indices": _indices(device_indices),
                }
            ],
        )
        return result

    def commit_host_backup(self, node_id, host_indices, comp_xfers):
        node = self.node_by_id(node_id)
        full = node.component_data[ComponentType.FULL]
        start, end, length = _node_span(node)
        _trace(
            "tree_transfer.commit",
            request=current_request_label(),
            phase="backup_host",
            anchor_node_id=node_id,
            host_token_indices=_indices(host_indices),
            segments=[
                {
                    "node_id": node_id,
                    "token_start": start,
                    "token_end": end,
                    "token_length": length,
                    "device_token_indices": _indices(full.value),
                    "host_token_indices": _indices(host_indices),
                }
            ],
        )
        return commit_backup(self, node_id, host_indices, comp_xfers)

    def build_load_back(self, node_id, req=None):
        kv_transfer, comp_xfers = build_load_back_spec(self, node_id, req)
        node_ids = list(kv_transfer.nodes_to_load or ())
        _trace(
            "tree_transfer.build",
            request=current_request_label(),
            phase="load_back",
            anchor_node_id=node_id,
            host_token_indices=_indices(kv_transfer.host_indices),
            segments=describe_nodes(self, node_ids, kv_transfer.host_indices),
        )
        return kv_transfer, comp_xfers

    def commit_load(self, node_id, device_indices, kv_transfer, comp_xfers):
        node_ids = list(kv_transfer.nodes_to_load or ())
        _trace(
            "tree_transfer.commit",
            request=current_request_label(),
            phase="load_back",
            anchor_node_id=node_id,
            host_token_indices=_indices(kv_transfer.host_indices),
            device_token_indices=_indices(device_indices),
            segments=describe_nodes(self, node_ids, kv_transfer.host_indices, device_indices),
        )
        return commit_load_back(self, node_id, device_indices, kv_transfer, comp_xfers)

    UnifiedTreeCore.build_backup_spec = build_backup
    UnifiedTreeCore.commit_backup = commit_host_backup
    UnifiedTreeCore.build_load_back_spec = build_load_back
    UnifiedTreeCore.commit_load_back = commit_load

    # The normal SGLang cache uses RustUnifiedTreeCore, not UnifiedTreeCore.
    # Keep the same mapping trace on that default backend so a passing H2D
    # completion can be compared with the exact radix-node spans it restores.
    from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore

    rust_build_backup_spec = RustUnifiedTreeCore.build_backup_spec
    rust_commit_backup = RustUnifiedTreeCore.commit_backup
    rust_build_load_back_spec = RustUnifiedTreeCore.build_load_back_spec
    rust_commit_load_back = RustUnifiedTreeCore.commit_load_back

    def describe_rust_nodes(tree_core, node_ids, host_indices, device_indices=None):
        paths = tree_core.collect_path_info(node_ids)
        segments = []
        cursor = 0
        for node_id, path in zip(node_ids, paths, strict=True):
            info = path[-1]
            if info.node_id != node_id:
                raise RuntimeError("TreeCore path does not end at its requested node")
            length = info.path_end - info.path_start
            segment = {
                "node_id": node_id,
                "token_start": info.path_start,
                "token_end": info.path_end,
                "token_length": length,
                "host_token_indices": _indices(
                    None if host_indices is None else host_indices[cursor : cursor + length]
                ),
            }
            if device_indices is not None:
                segment["device_token_indices"] = _indices(device_indices[cursor : cursor + length])
            segments.append(segment)
            cursor += length
        if host_indices is not None and cursor != len(host_indices):
            raise RuntimeError(
                f"TreeCore node spans cover {cursor} slots, host transfer has {len(host_indices)}"
            )
        if device_indices is not None and cursor != len(device_indices):
            raise RuntimeError(
                f"TreeCore node spans cover {cursor} slots, "
                f"device transfer has {len(device_indices)}"
            )
        return segments

    def rust_build_backup(self, node_id):
        result = rust_build_backup_spec(self, node_id)
        device_indices, _ = result
        segments = describe_rust_nodes(self, [node_id], None, device_indices)
        _trace(
            "tree_transfer.build",
            request=current_request_label(),
            phase="backup_host",
            anchor_node_id=node_id,
            device_token_indices=_indices(device_indices),
            segments=segments,
        )
        return result

    def rust_commit_host_backup(self, node_id, host_indices, comp_xfers):
        device_indices = self.get_component_device_value(node_id, ComponentType.FULL)
        _trace(
            "tree_transfer.commit",
            request=current_request_label(),
            phase="backup_host",
            anchor_node_id=node_id,
            host_token_indices=_indices(host_indices),
            segments=describe_rust_nodes(self, [node_id], host_indices, device_indices),
        )
        return rust_commit_backup(self, node_id, host_indices, comp_xfers)

    def rust_build_load_back(self, node_id, req=None):
        result = rust_build_load_back_spec(self, node_id, req)
        kv_transfer, _ = result
        node_ids = list(kv_transfer.nodes_to_load or ())
        _trace(
            "tree_transfer.build",
            request=current_request_label(),
            phase="load_back",
            anchor_node_id=node_id,
            host_token_indices=_indices(kv_transfer.host_indices),
            segments=describe_rust_nodes(self, node_ids, kv_transfer.host_indices),
        )
        return result

    def rust_commit_load(self, node_id, device_indices, kv_transfer, comp_xfers):
        node_ids = list(kv_transfer.nodes_to_load or ())
        _trace(
            "tree_transfer.commit",
            request=current_request_label(),
            phase="load_back",
            anchor_node_id=node_id,
            host_token_indices=_indices(kv_transfer.host_indices),
            device_token_indices=_indices(device_indices),
            segments=describe_rust_nodes(self, node_ids, kv_transfer.host_indices, device_indices),
        )
        return rust_commit_load_back(self, node_id, device_indices, kv_transfer, comp_xfers)

    RustUnifiedTreeCore.build_backup_spec = rust_build_backup
    RustUnifiedTreeCore.commit_backup = rust_commit_host_backup
    RustUnifiedTreeCore.build_load_back_spec = rust_build_load_back
    RustUnifiedTreeCore.commit_load_back = rust_commit_load
