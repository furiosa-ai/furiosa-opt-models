"""Bridge engine copy completion into SGLang's native transfer events."""

from __future__ import annotations

from collections.abc import Callable
from queue import Queue
from threading import Event, Lock, Thread
from typing import Any

from sglang.srt.mem_cache.l2_transfer import (
    L2TransferEngine,
    TransferCompletion,
    device_module,
    make_timing_event_pair,
)
from sglang.srt.mem_cache.pool_host.base import shared_host_layout_domains

from furiosa_opt_engine.cache_transfer import settle as settle_transfers
from furiosa_opt_sglang.diagnostics import (
    current_request_label,
    trace_transfer,
    transfer_trace_enabled,
)


class _TransferResult:
    def __init__(self) -> None:
        self._lock = Lock()
        self._error: BaseException | None = None

    def fail(self, error: BaseException) -> None:
        with self._lock:
            if self._error is None:
                self._error = error

    def raise_if_failed(self) -> None:
        with self._lock:
            error = self._error
        if error is not None:
            raise RuntimeError("Furiosa cache DMA failed") from error


def _copy_trace_id(copy: Any) -> int:
    trace_id = getattr(copy, "_trace_id", None)
    return trace_id() if trace_id is not None else id(copy)


class _CompletionEvent:
    """SGLang event view with its native event available to device allocators."""

    def __init__(self, event: Any, operation: _TransferOperation, name: str = "completion") -> None:
        self.native_event = event
        self._operation = operation
        self._name = name

    def query(self) -> bool:
        self._operation.result.raise_if_failed()
        operation_done = self._operation.done()
        native_ready = self.native_event.query()
        ready = operation_done and native_ready
        trace_transfer(
            "event.query",
            operation=getattr(self._operation, "operation_id", None),
            request=getattr(self._operation, "request_label", None),
            event_name=self._name,
            operation_done=operation_done,
            native_ready=native_ready,
            ready=ready,
        )
        return ready

    def synchronize(self) -> None:
        failure = None
        try:
            self._operation.synchronize()
        except BaseException as error:
            failure = error
        try:
            self.native_event.synchronize()
        except BaseException as error:
            failure = _combine_errors(failure, error)
        if failure is not None:
            raise failure

    def elapsed_time(self, end_event: _CompletionEvent) -> float:
        self._operation.result.raise_if_failed()
        return self.native_event.elapsed_time(end_event.native_event)


class _TransferLane:
    """Keep one SGLang stream's submissions and completion events in call order."""

    def __init__(self, name: str) -> None:
        self._submissions: Queue[Any] = Queue()
        self._completions: Queue[Any] = Queue()
        self._shutdown_lock = Lock()
        self._shutdown = False
        self._submit_thread = Thread(
            target=self._submit_loop,
            name=f"furiosa-sglang-{name}-submit",
            daemon=True,
        )
        self._completion_thread = Thread(
            target=self._completion_loop,
            name=f"furiosa-sglang-{name}-complete",
            daemon=True,
        )
        self._submit_thread.start()
        try:
            self._completion_thread.start()
        except BaseException:
            self._submissions.put(None)
            self._submit_thread.join()
            raise

    def submit(self, operation: _TransferOperation) -> None:
        self._submissions.put(operation)

    def shutdown(self) -> None:
        with self._shutdown_lock:
            if self._shutdown:
                return
            self._shutdown = True
            self._submissions.put(None)
            self._submit_thread.join()
            self._completions.put(None)
            self._completion_thread.join()

    def _submit_loop(self) -> None:
        while (operation := self._submissions.get()) is not None:
            try:
                operation.submit()
            except BaseException as error:
                operation.fail(error)
            self._completions.put(operation)

    def _completion_loop(self) -> None:
        while (operation := self._completions.get()) is not None:
            try:
                operation.complete()
            except BaseException as error:
                operation.fail(error)
            finally:
                operation.mark_completed()


class _TransferOperation:
    def __init__(
        self,
        engine: L2TransferEngine,
        transfers: list[Any],
        stream: Any,
        ready_event: Any,
        start_event: Any,
        finish_event: Any,
        *,
        loading: bool,
        transfer_layer_id_max: int,
        on_layer_done: Callable[[int], None] | None,
        reservations: list[tuple[Any, Any]],
        on_finish: Callable[[_TransferOperation], None],
        operation_id: int,
        request_label: str | None,
    ) -> None:
        self.operation_id = operation_id
        self.request_label = request_label
        self.engine = engine
        self.transfers = transfers
        self.stream = stream
        self.ready_event = ready_event
        self.start_event = start_event
        self.finish_event = finish_event
        self.loading = loading
        self.transfer_layer_id_max = transfer_layer_id_max
        self.on_layer_done = on_layer_done
        self.reservations = reservations
        self._on_finish = on_finish
        self.result = _TransferResult()
        self._completed = Event()
        self._domains = []
        self._prepared = []
        self._copies = []
        self._layer_copies: list[tuple[int, list[Any]]] = []
        self._failure = None

    def synchronize(self) -> None:
        self._completed.wait()
        self.result.raise_if_failed()

    def done(self) -> bool:
        return self._completed.is_set()

    def fail(self, error: BaseException) -> None:
        self._failure = _combine_errors(self._failure, error)

    def mark_completed(self) -> None:
        trace_transfer(
            "operation.mark_completed.begin",
            operation=self.operation_id,
            request=self.request_label,
            direction="host_to_device" if self.loading else "device_to_host",
            failed=self._failure is not None,
        )
        if self._failure is not None:
            self.result.fail(self._failure)
        for _, reservation in self.reservations:
            reservation.finish(self._failure)
        self._completed.set()
        self._on_finish(self)
        trace_transfer(
            "operation.mark_completed.end",
            operation=self.operation_id,
            request=self.request_label,
        )

    def submit(self) -> None:
        trace_transfer(
            "operation.submit.begin",
            operation=self.operation_id,
            request=self.request_label,
            direction="host_to_device" if self.loading else "device_to_host",
            transfers=len(self.transfers),
        )
        opened_batches = []

        try:
            self._domains = shared_host_layout_domains(
                transfer.host_pool for transfer in self.transfers
            )
            domains = self._domains
            self._domains = []
            for domain in domains:
                domain.acquire_layout()
                self._domains.append(domain)
            self.ready_event.synchronize()

            reservations = {id(host): reservation for host, reservation in self.reservations}
            seen_hosts = set()
            for transfer in self.transfers:
                host = transfer.host_pool
                if id(host) in seen_hosts:
                    continue
                seen_hosts.add(id(host))
                begin_batch = getattr(host, "begin_async_copy_batch", None)
                if begin_batch is not None:
                    begin_batch(reservations.get(id(host)))
                    opened_batches.append(host)

            with device_module.stream(self.stream):
                self._prepared = self.engine._prepare_transfers(self.transfers)
                self.start_event.record()
                trace_transfer(
                    "operation.submit.prepared",
                    operation=self.operation_id,
                    request=self.request_label,
                    prepared=len(self._prepared),
                    direction="host_to_device" if self.loading else "device_to_host",
                )
                if self.loading:
                    self._load_layers(self._prepared)
                else:
                    self._store_pages(self._prepared)
        except BaseException as error:
            trace_transfer(
                "operation.submit.error",
                operation=self.operation_id,
                request=self.request_label,
                error=repr(error),
            )
            self.fail(error)
            try:
                self.stream.synchronize()
            except BaseException as drain_error:
                self.fail(drain_error)
        finally:
            for host in opened_batches:
                try:
                    self._copies.extend(host.finish_async_copy_batch())
                except BaseException as error:
                    trace_transfer(
                        "operation.submit.finish_batch.error",
                        operation=self.operation_id,
                        request=self.request_label,
                        error=repr(error),
                    )
                    self.fail(error)
        trace_transfer(
            "operation.submit.end",
            operation=self.operation_id,
            request=self.request_label,
            queued_copies=len(self._copies),
        )

    def complete(self) -> None:
        trace_transfer(
            "operation.settle.begin",
            operation=self.operation_id,
            request=self.request_label,
            copies=len(self._copies),
        )
        if transfer_trace_enabled():
            for index, copy in enumerate(self._copies):
                try:
                    done = copy.done(timeout=0.0)
                except BaseException as error:
                    trace_transfer(
                        "copy.wait.begin",
                        operation=self.operation_id,
                        request=self.request_label,
                        copy=_copy_trace_id(copy),
                        index=index,
                        error=repr(error),
                        times=copy.times(),
                    )
                    continue
                trace_transfer(
                    "copy.wait.begin",
                    operation=self.operation_id,
                    request=self.request_label,
                    copy=_copy_trace_id(copy),
                    index=index,
                    done=done,
                    times=copy.times(),
                )
                while True:
                    if done:
                        break
                    try:
                        done = copy.done(timeout=5.0)
                    except BaseException as error:
                        trace_transfer(
                            "copy.wait.error",
                            operation=self.operation_id,
                            request=self.request_label,
                            copy=_copy_trace_id(copy),
                            index=index,
                            error=repr(error),
                            times=copy.times(),
                        )
                        break
                    trace_transfer(
                        "copy.wait.ready" if done else "copy.wait.pending",
                        operation=self.operation_id,
                        request=self.request_label,
                        copy=_copy_trace_id(copy),
                        index=index,
                        times=copy.times(),
                    )
        copy_error = settle_transfers(self._copies)
        trace_transfer(
            "operation.settle.end",
            operation=self.operation_id,
            request=self.request_label,
            failed=copy_error is not None,
            copies=[{"id": _copy_trace_id(copy), "done": copy.done()} for copy in self._copies],
        )
        if copy_error is None and not self.loading and transfer_trace_enabled():
            for transfer in self.transfers:
                trace_payloads = getattr(transfer.host_pool, "trace_completed_device_to_host", None)
                if trace_payloads is None:
                    continue
                try:
                    trace_payloads(
                        transfer.host_indices,
                        transfer.device_indices,
                        operation_id=self.operation_id,
                        request_label=self.request_label,
                    )
                except Exception as error:
                    trace_transfer(
                        "page.payload.trace_error",
                        direction="device_to_host",
                        operation=self.operation_id,
                        request=self.request_label,
                        error=repr(error),
                    )
        if copy_error is not None:
            self.fail(copy_error)
        if self.loading:
            try:
                with device_module.stream(self.stream):
                    self._complete_layers()
            except BaseException as error:
                self.fail(error)
            if self._failure is None and transfer_trace_enabled():
                for transfer in self._prepared:
                    trace_payloads = getattr(
                        transfer.host_pool, "trace_completed_host_to_device", None
                    )
                    if trace_payloads is None:
                        continue
                    try:
                        trace_payloads(
                            transfer.host_indices,
                            transfer.device_indices,
                            operation_id=self.operation_id,
                            request_label=self.request_label,
                        )
                    except Exception as error:
                        trace_transfer(
                            "page.payload.trace_error",
                            direction="host_to_device",
                            operation=self.operation_id,
                            request=self.request_label,
                            error=repr(error),
                        )

        try:
            with device_module.stream(self.stream):
                self.engine._record_stream(self.transfers + self._prepared, self.stream)
        except BaseException as error:
            self.fail(error)

        try:
            with device_module.stream(self.stream):
                self.finish_event.record()
        except BaseException as error:
            self.fail(error)
        finally:
            for domain in reversed(self._domains):
                try:
                    domain.release_layout(
                        self.finish_event,
                        (
                            id(self.engine),
                            "host_to_device" if self.loading else "device_to_host",
                        ),
                    )
                except BaseException as error:
                    self.fail(error)

    def _load_layers(self, transfers: list[Any]) -> None:
        primary = transfers[0] if transfers else None
        for layer_id in range(self.transfer_layer_id_max):
            copies: list[Any] = []
            submitted_layers: list[tuple[Any, int]] = []
            for transfer in transfers:
                local_layer_id = (
                    transfer.layer_mapper(layer_id)
                    if transfer.layer_mapper is not None
                    else layer_id
                )
                if local_layer_id is None or (
                    transfer is not primary
                    and transfer.layer_mapper is None
                    and layer_id >= transfer.host_pool.layer_num
                ):
                    continue
                transfer.host_pool.load_to_device_per_layer_physical(
                    transfer.device_pool,
                    transfer.host_indices,
                    transfer.device_indices,
                    local_layer_id,
                    self.engine.io_backend,
                    is_draft=transfer.is_draft,
                )
                submitted_layers.append((transfer.host_pool, local_layer_id))
            for host_pool, local_layer_id in submitted_layers:
                finish_layer_batch = getattr(host_pool, "finish_layer_copy_batch", None)
                if finish_layer_batch is not None:
                    copies.extend(finish_layer_batch(local_layer_id))
            self._layer_copies.append((layer_id, copies))

    def _complete_layers(self) -> None:
        """Wait for queued layers in order, publishing readiness after each layer lands."""
        publish_ready = self._failure is None
        for layer_id, copies in self._layer_copies:
            copy_error = settle_transfers(copies)
            if copy_error is not None:
                self.fail(copy_error)
                publish_ready = False
            if not publish_ready or self.on_layer_done is None:
                continue
            try:
                self.on_layer_done(layer_id)
            except BaseException as error:
                self.fail(error)
                publish_ready = False

    def _store_pages(self, transfers: list[Any]) -> None:
        for transfer in transfers:
            transfer.host_pool.backup_from_device_all_layer_physical(
                transfer.device_pool,
                transfer.host_indices,
                transfer.device_indices,
                self.engine.io_backend,
            )


class AsyncL2TransferEngine:
    """Run Furiosa DMA asynchronously and record SGLang events after completion."""

    def __init__(self, engine: L2TransferEngine) -> None:
        self._engine = engine
        self.io_backend = engine.io_backend
        self.device_to_host_stream = engine.device_to_host_stream
        self.host_to_device_stream = engine.host_to_device_stream
        self._lock = Lock()
        self._next_operation_id = 0
        self._operations: set[_TransferOperation] = set()
        self._device_to_host_lane = _TransferLane("device-to-host")
        try:
            self._host_to_device_lane = _TransferLane("host-to-device")
        except BaseException:
            self._device_to_host_lane.shutdown()
            raise
        self._closed = False

    def submit_device_to_host(self, transfers: list[Any]) -> TransferCompletion:
        return self._submit(
            transfers,
            lane=self._device_to_host_lane,
            stream=self.device_to_host_stream,
            start_event=None,
            loading=False,
        )

    def submit_host_to_device(
        self,
        transfers: list[Any],
        *,
        transfer_layer_id_max: int,
        start_event=None,
        on_layer_done: Callable[[int], None] | None = None,
    ) -> TransferCompletion:
        if transfers and transfer_layer_id_max <= 0:
            raise ValueError("a host-to-device transfer needs at least one layer")
        return self._submit(
            transfers,
            lane=self._host_to_device_lane,
            stream=self.host_to_device_stream,
            start_event=start_event,
            loading=True,
            transfer_layer_id_max=transfer_layer_id_max,
            on_layer_done=on_layer_done,
        )

    def _submit(
        self,
        transfers: list[Any],
        *,
        lane: _TransferLane,
        stream: Any,
        start_event: Any,
        loading: bool,
        transfer_layer_id_max: int = 0,
        on_layer_done: Callable[[int], None] | None = None,
    ) -> TransferCompletion:
        with self._lock:
            if self._closed:
                raise RuntimeError("SGLang Furiosa transfer engine is shut down")
            operation_id = self._next_operation_id
            self._next_operation_id += 1
            request_label = current_request_label()
            start_event = self._engine._start_event(start_event)
            start, finish, timing_enabled = make_timing_event_pair()
            ready = device_module.Event()
            with device_module.stream(stream):
                # Preserve SGLang's producer and load-fence ordering before Furiosa DMA.
                start_event.wait(stream)
                # Snapshot only after the producer event: device index tensors may still be
                # populated on that stream. Finish the small metadata copies before returning,
                # because SGLang may immediately recycle the original index buffers.
                transfers = [
                    transfer._replace(
                        host_indices=(
                            None if transfer.host_indices is None else transfer.host_indices.clone()
                        ),
                        device_indices=(
                            None
                            if transfer.device_indices is None
                            else transfer.device_indices.clone()
                        ),
                    )
                    for transfer in transfers
                ]
                ready.record()
            ready.synchronize()
            operation = None
            reservations = []
            try:
                # Publish page ownership before either lane can process this operation.
                by_host: dict[int, tuple[Any, list[Any]]] = {}
                for transfer in transfers:
                    host = transfer.host_pool
                    reserve = getattr(host, "reserve_async_copy_batch", None)
                    if reserve is None:
                        continue
                    entry = by_host.setdefault(id(host), (host, []))
                    entry[1].append(transfer.host_indices)
                for host, host_indices in by_host.values():
                    reservations.append(
                        (
                            host,
                            host.reserve_async_copy_batch(
                                host_indices,
                                writes_host=not loading,
                                operation_id=operation_id,
                                request_label=request_label,
                            ),
                        )
                    )
                operation = _TransferOperation(
                    self._engine,
                    transfers,
                    stream,
                    ready,
                    start,
                    finish,
                    loading=loading,
                    transfer_layer_id_max=transfer_layer_id_max,
                    on_layer_done=on_layer_done,
                    reservations=reservations,
                    on_finish=self._forget,
                    operation_id=operation_id,
                    request_label=request_label,
                )
                self._operations.add(operation)
                if loading:
                    for transfer in transfers:
                        register_load = getattr(
                            transfer.device_pool, "register_hicache_load_operation", None
                        )
                        if register_load is not None:
                            register_load(operation)
                trace_transfer(
                    "operation.queued",
                    operation=operation_id,
                    request=request_label,
                    direction="host_to_device" if loading else "device_to_host",
                    transfers=len(transfers),
                    reservations=len(reservations),
                )
                lane.submit(operation)
            except BaseException as error:
                if operation is not None:
                    self._operations.discard(operation)
                for _, reservation in reservations:
                    reservation.finish(error)
                raise
        return TransferCompletion(
            _CompletionEvent(start, operation, "start"),
            _CompletionEvent(finish, operation, "finish"),
            timing_enabled,
        )

    def _forget(self, operation: _TransferOperation) -> None:
        with self._lock:
            self._operations.discard(operation)

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            operations = tuple(self._operations)
        self._device_to_host_lane.shutdown()
        self._host_to_device_lane.shutdown()
        first_error = None
        for operation in operations:
            try:
                operation.synchronize()
            except BaseException as error:
                first_error = _combine_errors(first_error, error)
        if first_error is not None:
            raise first_error


def _combine_errors(first: BaseException | None, second: BaseException) -> BaseException:
    if first is None:
        return second
    return BaseExceptionGroup("multiple cache transfer failures", [first, second])
