"""vLLM's asynchronous scheduler, its per-request loops narrowed to the work a served step takes.

- A step whose output carries only sampled tokens and the KV connector's (`Scheduler.plain`) runs
  `update_from_output` without vLLM's branches for drafts, logprobs, pooling, sampling masks, an
  encoder-only model, aux output, performance metrics and failed loads; any other
  step runs vLLM's own body. A request's output token updates its state through one method
  (`Scheduler._update_request_with_output`) and one stop check (`stop`).
- A scheduled step advances its requests in one pass (`Scheduler._update_after_schedule`), and
  its running requests' cached data take one pass without the pipeline-parallel branch.
- Debt: the bodies follow vLLM 0.31.0's `Scheduler.update_from_output`,
  `AsyncScheduler._update_request_with_output`, `Scheduler._update_request_with_output`,
  `check_stop`, `AsyncScheduler._update_after_schedule`, `Scheduler._update_after_schedule` and
  `Scheduler._make_cached_request_data` (vllm/v1/core/sched/scheduler.py, async_scheduler.py
  and utils.py), and `StructuredOutputManager.accept_tokens` accepting every token of a request
  without a grammar. Upstream, vLLM would split the per-request part of `update_from_output`
  into a method a scheduler overrides, check a step's features once instead of once a request,
  and advance a step's requests in the asynchronous scheduler's one loop.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from typing_extensions import override
from vllm.distributed.kv_events import KVEventBatch
from vllm.logger import logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler as VllmAsyncScheduler
from vllm.v1.core.sched.output import CachedRequestData
from vllm.v1.core.sched.utils import check_sequence_repetition, remove_all
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.distributed.ec_transfer.ec_connector.metrics import ECConnectorStats
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request


def stop(request: Request, limit: int) -> bool:
    """vLLM's `check_stop` of `request`'s last output token, `limit` its model's length."""
    assert not request.pooling_params
    params = request.sampling_params
    assert params is not None
    tokens = request._output_token_ids  # pyright: ignore[reportPrivateUsage]
    last = tokens[-1]
    if last == params.eos_token_id:
        request.status = RequestStatus.FINISHED_STOPPED
        return True
    if last in (params.stop_token_ids or ()):
        request.status = RequestStatus.FINISHED_STOPPED
        request.stop_reason = last
        return True
    if len(request._all_token_ids) >= limit or len(tokens) >= request.max_tokens:  # pyright: ignore[reportPrivateUsage]
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        return True
    if len(tokens) < params.min_tokens:
        return False
    detection = params.repetition_detection
    if detection is not None and check_sequence_repetition(request.output_token_ids, detection):
        request.status = RequestStatus.FINISHED_REPETITION
        request.stop_reason = "repetition_detected"
        return True
    return False


class Scheduler(VllmAsyncScheduler):
    """vLLM's asynchronous scheduler, a plain step's update narrowed."""

    def plain(self, output: SchedulerOutput, result: ModelRunnerOutput) -> bool:
        """Whether the step's `result` carries nothing past sampled tokens and the KV connector's
        finished transfers, and the scheduler takes no step's performance metrics."""
        connected = result.kv_connector_output
        metrics = self.perf_metrics
        return not (
            output.scheduled_spec_decode_tokens
            or result.logprobs
            or result.pooler_output
            or result.prompt_logprobs_dict
            or result.prompt_token_id_logprobs_dict
            or self.return_sampling_mask
            or self.is_mm_encoder_only
            or self.aux_output_connector is not None
            or (metrics and metrics.is_enabled())
            or (connected and (connected.failed_recving or connected.invalid_block_ids))
        )

    @override
    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        if not self.plain(scheduler_output, model_runner_output):
            return super().update_from_output(scheduler_output, model_runner_output)
        # Every device write of this and earlier steps ended: deferred frees return their blocks.
        if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
            self.processed_step_seq += 1
            self._drain_deferred_frees()
        sampled = model_runner_output.sampled_token_ids
        indices = {req_id: i for i, req_id in enumerate(model_runner_output.req_ids)}
        nans = model_runner_output.num_nans_in_logits
        requests_get = self.requests.get
        accept = self.structured_output_manager.accept_tokens
        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        stopped_running: set[Request] = set()
        stopped_preempted: set[Request] = set()
        running_status = RequestStatus.RUNNING
        finished_stopped = RequestStatus.FINISHED_STOPPED
        finished_len = RequestStatus.FINISHED_LENGTH_CAPPED
        max_model_len = self.max_model_len
        hash_block_size = self.hash_block_size
        has_nans = bool(nans)
        eco_cls = EngineCoreOutput
        kv_mgr = self.kv_cache_manager
        advance_cached = getattr(kv_mgr, "advance_cached", kv_mgr.cache_blocks)
        kv_rounding = getattr(kv_mgr, "rounding", None)
        fast_kv = (
            kv_rounding is not None and hasattr(kv_mgr, "cached") and hasattr(kv_mgr, "rounded")
        )
        kv_frontiers_get = (
            kv_mgr.frontiers.get if hasattr(kv_mgr, "frontiers") else None  # type: ignore[attr-defined]
        )
        if fast_kv:
            kv_cached = kv_mgr.cached  # type: ignore[attr-defined]
            kv_rounded = kv_mgr.rounded  # type: ignore[attr-defined]
            kv_cached_get = kv_cached.get
            kv_rounded_get = kv_rounded.get
            kv_rows = kv_mgr.rows  # type: ignore[attr-defined]
            kv_non_unit = getattr(kv_mgr, "non_unit", None)
            kv_taken = kv_mgr.taken  # type: ignore[attr-defined]
            kv_stale = kv_mgr.stale  # type: ignore[attr-defined]
        kv_advanced = False
        last_client = -1
        out_append = None
        for req_id, scheduled in scheduler_output.num_scheduled_tokens.items():
            request = requests_get(req_id)
            if request is None:
                continue
            frontier = -1
            if kv_frontiers_get is not None and (frontiers := kv_frontiers_get(req_id)):
                frontier = frontiers.popleft()
                if fast_kv:
                    cached_val = kv_cached_get(req_id, -1)
                    if frontier > cached_val:
                        rnd = frontier - (frontier % kv_rounding)
                        if rnd <= kv_rounded_get(req_id, -1) and not (
                            cached_val < request.num_prompt_tokens <= frontier
                        ):
                            if kv_rows is not None and (
                                kv_non_unit is None
                                or req_id in kv_non_unit
                                or req_id not in kv_taken
                            ):
                                kv_stale.add(req_id)
                            kv_cached[req_id] = frontier
                            kv_advanced = True
                        else:
                            kv_mgr.cache_blocks(request, frontier)
                elif frontier > kv_mgr.cached.get(req_id, -1):  # type: ignore[attr-defined]
                    advance_cached(request, frontier)
            request.num_in_flight_tokens -= scheduled
            stale = request.num_stale_output_tokens > 0
            if stale:
                request.num_stale_output_tokens -= scheduled
                assert request.num_stale_output_tokens >= 0
            status = request.status
            if (status is not running_status and request.is_finished()) or (
                stale and request.drop_stale_output
            ):
                continue
            tokens = sampled[indices[req_id]] if sampled else []
            if request.mm_features:
                self._free_encoder_inputs(request)
            stopped = False
            kv_transfer_params = ec_transfer_params = prefill_stats = None
            if tokens:
                if len(tokens) == 1 and not stale and request.structured_output_request is None:
                    tok = tokens[0]
                    out_toks, all_toks = request._output_token_ids, request._all_token_ids  # pyright: ignore[reportPrivateUsage]
                    out_toks.append(tok)
                    all_toks.append(tok)
                    n_all = len(all_toks)
                    if (
                        request._block_hasher is not None  # pyright: ignore[reportPrivateUsage]
                        and (len(request.block_hashes) + 1) * hash_block_size <= n_all
                    ):
                        request.update_block_hashes()
                    params = request.sampling_params
                    assert params is not None
                    if tok == params.eos_token_id:
                        request.status, stopped = finished_stopped, True
                    elif params.stop_token_ids and tok in params.stop_token_ids:
                        request.status, request.stop_reason, stopped = (
                            finished_stopped,
                            tok,
                            True,
                        )
                    elif n_all >= max_model_len or len(out_toks) >= request.max_tokens:
                        request.status, stopped = finished_len, True
                    elif (
                        params.repetition_detection is not None
                        and len(out_toks) >= params.min_tokens
                        and check_sequence_repetition(
                            request.output_token_ids, params.repetition_detection
                        )
                    ):
                        request.status, request.stop_reason, stopped = (
                            RequestStatus.FINISHED_REPETITION,
                            "repetition_detected",
                            True,
                        )
                    placeholders = request.num_output_placeholders - 1
                    request.num_output_placeholders = placeholders
                    if status is running_status:
                        num_comp = request.num_computed_tokens
                        target = num_comp - placeholders
                        if target > frontier:
                            if fast_kv:
                                cached_val = kv_cached_get(req_id, -1)
                                if target > cached_val:
                                    rounded = target - (target % kv_rounding)
                                    if rounded <= kv_rounded_get(req_id, -1) and not (
                                        cached_val < request.num_prompt_tokens <= target
                                    ):
                                        if kv_rows is not None and (
                                            kv_non_unit is None
                                            or req_id in kv_non_unit
                                            or req_id not in kv_taken
                                        ):
                                            kv_stale.add(req_id)
                                        kv_cached[req_id] = target
                                        kv_advanced = True
                                    else:
                                        kv_mgr.cache_blocks(request, target)
                            else:
                                advance_cached(request, target)
                else:
                    tokens, stopped = self._update_request_with_output(
                        request, tokens, is_stale=stale
                    )
                    if request.structured_output_request is not None and not accept(
                        request, tokens
                    ):
                        logger.error(
                            "Unexpected: grammar rejected tokens %s for request %s. "
                            "Terminating request.",
                            tokens,
                            req_id,
                        )
                        request.status = RequestStatus.FINISHED_ERROR
                        request.resumable = False
                        stopped = True
            emits = bool(tokens or stopped)
            if emits and request.prefill_stats is not None:
                prefill_stats = request.take_prefill_stats()
                if prefill_stats is not None:
                    prefill_stats.finalize(kv_mgr.estimate_cached_tokens(request))
            finish_reason = None
            if stopped:
                finish_reason = request.get_finished_reason()
                if self._handle_stopped_request(request):
                    kv_transfer_params, ec_transfer_params = self._free_request(request)
                    if (
                        prefill_stats is not None
                        and kv_transfer_params is not None
                        and kv_transfer_params.get("do_remote_prefill")
                    ):
                        kv_transfer_params["remote_prefill_cached_tokens"] = (
                            prefill_stats.num_cached_tokens
                        )
                if status is running_status:
                    stopped_running.add(request)
                else:
                    stopped_preempted.add(request)
            if has_nans and req_id in nans:  # type: ignore[operator]
                request.num_nans_in_logits = nans[req_id]  # type: ignore[index]
            if emits:
                cidx = request.client_index
                if cidx != last_client:
                    last_client = cidx
                    out_append = outputs[cidx].append
                if (
                    finish_reason is None
                    and request.stop_reason is None
                    and not request.events
                    and prefill_stats is None
                    and kv_transfer_params is None
                    and ec_transfer_params is None
                    and request.trace_headers is None
                    and request.num_nans_in_logits == 0
                ):
                    out_append(eco_cls(req_id, tokens))  # type: ignore[misc]
                else:
                    out_append(  # type: ignore[misc]
                        eco_cls(
                            request_id=req_id,
                            new_token_ids=tokens,
                            finish_reason=finish_reason,
                            stop_reason=request.stop_reason,
                            events=request.take_events() if request.events else None,
                            prefill_stats=prefill_stats,
                            spec_decode_metrics=(
                                request.spec_decode_metrics if finish_reason is not None else None
                            ),
                            kv_transfer_params=kv_transfer_params,
                            ec_transfer_params=ec_transfer_params,
                            trace_headers=request.trace_headers,
                            num_nans_in_logits=request.num_nans_in_logits,
                        )
                    )
        if kv_advanced:
            kv_mgr.searched = None  # type: ignore[attr-defined]
        return self.outputs(model_runner_output, outputs, stopped_running, stopped_preempted)

    def outputs(
        self,
        model_runner_output: ModelRunnerOutput,
        outputs: dict[int, list[EngineCoreOutput]],
        stopped_running: set[Request],
        stopped_preempted: set[Request],
    ) -> dict[int, EngineCoreOutputs]:
        """vLLM's step end past its per-request loop: the stopped requests leave their queues,
        the connectors take the step's output, and each client takes its outputs and stats."""
        kv_connector_output = model_runner_output.kv_connector_output
        ec_connector_output = model_runner_output.ec_connector_output
        if stopped_running:
            self.running = remove_all(self.running, stopped_running)
        if stopped_preempted:
            self.waiting.remove_requests(stopped_preempted)
            self.kv_holding_waiting.remove_requests(stopped_preempted)
            self.deferred_waiting.difference_update(stopped_preempted)
        error_req_ids = set(self.grammar_compile_error_reqs)
        self.grammar_compile_error_reqs.clear()
        error_req_ids.update(self.encoder_cache_mismatch_reqs)
        self.encoder_cache_mismatch_reqs.clear()
        if self.ec_connector is not None:
            error_req_ids.update(self.ec_connector.take_unavailable_requests())
        if error_req_ids:
            for request in self.finish_requests(error_req_ids, RequestStatus.FINISHED_ERROR):
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=request.request_id,
                        new_token_ids=[],
                        finish_reason=request.get_finished_reason(),
                        events=request.take_events(),
                        trace_headers=request.trace_headers,
                    )
                )
        if kv_connector_output:
            self._update_from_kv_xfer_finished(kv_connector_output)
        if self.ec_connector is not None and ec_connector_output:
            self.ec_connector.update_connector_output(ec_connector_output)
        kv_connector_stats: KVConnectorStats | None = (
            kv_connector_output.kv_connector_stats if kv_connector_output else None
        )
        if self.connector:
            scheduler_kv_connector_stats = self.connector.get_kv_connector_stats()
            if (
                scheduler_kv_connector_stats is not None
                and not scheduler_kv_connector_stats.is_empty()
            ):
                kv_connector_stats = (
                    kv_connector_stats.aggregate(scheduler_kv_connector_stats)
                    if kv_connector_stats is not None
                    else scheduler_kv_connector_stats
                )
        ec_connector_stats: ECConnectorStats | None = (
            ec_connector_output.ec_connector_stats if ec_connector_output else None
        )
        if self.ec_connector:
            scheduler_ec_connector_stats = self.ec_connector.get_ec_connector_stats()
            if (
                scheduler_ec_connector_stats is not None
                and not scheduler_ec_connector_stats.is_empty()
            ):
                ec_connector_stats = (
                    ec_connector_stats.aggregate(scheduler_ec_connector_stats)
                    if ec_connector_stats is not None
                    else scheduler_ec_connector_stats
                )
        events = self.kv_cache_manager.take_events()
        if self.connector is not None:
            connector_events = self.connector.take_events()
            if connector_events:
                if events is None:
                    events = list(connector_events)
                else:
                    events.extend(connector_events)
        if events:
            self.kv_event_publisher.publish(KVEventBatch(ts=time.time(), events=events))  # pyright: ignore[reportArgumentType]
        engine_core_outputs = {
            client_index: EngineCoreOutputs(outputs=outs) for client_index, outs in outputs.items()
        }
        finished_req_ids = self.finished_req_ids_dict
        if finished_req_ids:
            for client_index, finished_set in finished_req_ids.items():
                if (eco := engine_core_outputs.get(client_index)) is not None:
                    eco.finished_requests = finished_set
                else:
                    engine_core_outputs[client_index] = EngineCoreOutputs(
                        finished_requests=finished_set
                    )
            finished_req_ids.clear()
        if (
            stats := self.make_stats(
                None,
                kv_connector_stats,
                model_runner_output.cudagraph_stats,
                None,
                ec_connector_stats=ec_connector_stats,
            )
        ) is not None:
            if (eco := next(iter(engine_core_outputs.values()), None)) is None:
                engine_core_outputs[0] = eco = EngineCoreOutputs()
            eco.scheduler_stats = stats
        return engine_core_outputs

    @override
    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        status = request.status
        stopped = False
        for count, token in enumerate(new_token_ids, 1):
            request.append_output_token_ids(token)
            stopped = stop(request, self.max_model_len)
            if stopped:
                del new_token_ids[count:]
                break
        # Placeholders were zeroed at preemption; a stale delivery leaves them.
        if not is_stale:
            request.num_output_placeholders -= len(new_token_ids)
            assert request.num_output_placeholders >= 0
        if status == RequestStatus.RUNNING:
            self.kv_cache_manager.cache_blocks(
                request, request.num_computed_tokens - request.num_output_placeholders
            )
        return new_token_ids, stopped

    @override
    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        # Each request's computed tokens advance after the step is scheduled, and each request
        # past its prompt takes the placeholders of the tokens the step samples and drafts.
        requests = self.requests
        prefills = self._inflight_prefills
        has_prefills = bool(prefills)
        fenced = self.defer_block_free
        sched_seq = self.sched_step_seq
        drafts = scheduler_output.scheduled_spec_decode_tokens
        has_drafts = bool(drafts)
        sampled = self.num_sampled_tokens_per_step
        use_v2 = getattr(self, "use_v2_model_runner", True)
        next_step = self.current_step + self.decode_stagger if use_v2 else 0
        self._spec_token_placeholders = placeholders = [
            -1
        ] * scheduler_output.num_spec_tokens_to_schedule
        structured = pending = False
        if not has_prefills and not has_drafts and not use_v2:
            for req_id, scheduled in scheduler_output.num_scheduled_tokens.items():
                request = requests[req_id]
                computed = request.num_computed_tokens + scheduled
                request.num_computed_tokens = computed
                request.num_in_flight_tokens += scheduled
                if fenced:
                    request.last_sched_seq = sched_seq
                is_chunk = computed < (
                    len(request._all_token_ids) + request.num_output_placeholders  # pyright: ignore[reportPrivateUsage]
                )
                request.is_prefill_chunk = is_chunk
                if is_chunk:
                    continue
                if request.structured_output_request is not None:
                    structured = True
                    if request.num_output_placeholders > 0:
                        pending = True
                request.num_output_placeholders += sampled
                request.spec_token_ids = placeholders
        else:
            for req_id, scheduled in scheduler_output.num_scheduled_tokens.items():
                request = requests[req_id]
                computed = request.num_computed_tokens + scheduled
                request.num_computed_tokens = computed
                request.num_in_flight_tokens += scheduled
                if fenced:
                    request.last_sched_seq = sched_seq
                is_chunk = computed < (
                    len(request._all_token_ids) + request.num_output_placeholders  # pyright: ignore[reportPrivateUsage]
                )
                request.is_prefill_chunk = is_chunk
                if is_chunk:
                    continue
                if request.structured_output_request is not None:
                    structured = True
                    if request.num_output_placeholders > 0:
                        pending = True
                if has_prefills:
                    prefills.discard(request)
                request.num_output_placeholders += sampled + (
                    len(drafts.get(req_id, ())) if has_drafts else 0
                )
                request.spec_token_ids = placeholders
                if use_v2:
                    request.next_decode_eligible_step = next_step
        scheduler_output.has_structured_output_requests |= structured
        scheduler_output.pending_structured_output_tokens |= pending
        self.finished_req_ids = set()
        self.reset_preempted_req_ids = set()

    @override
    def _make_cached_request_data(
        self,
        running_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        spec_decode_tokens: dict[str, list[int]],
        req_to_new_blocks: dict[str, KVCacheBlocks],
        iteration_details: Any = None,
    ) -> CachedRequestData:
        if (self.use_pp and not self.scheduler_config.async_scheduling) or (
            iteration_details is not None
        ):
            return super()._make_cached_request_data(
                running_reqs,
                num_scheduled_tokens,
                spec_decode_tokens,
                req_to_new_blocks,
                iteration_details,
            )
        req_ids: list[str] = []
        new_block_ids: list[tuple[list[int], ...] | None] = []
        num_computed_tokens: list[int] = []
        num_output_tokens: list[int] = []
        empty_blocks = self.kv_cache_manager.empty_kv_cache_blocks
        req_ids_add = req_ids.append
        new_blocks_add = new_block_ids.append
        comp_add = num_computed_tokens.append
        out_add = num_output_tokens.append
        for req in running_reqs:
            req_id = req.request_id
            req_ids_add(req_id)
            blks = req_to_new_blocks[req_id]
            if blks is empty_blocks:
                new_blocks_add(None)
            else:
                groups = blks.blocks
                has_any = False
                for g in groups:
                    if g:
                        has_any = True
                        break
                if has_any:
                    new_blocks_add(tuple([[b.block_id for b in g] if g else [] for g in groups]))
                else:
                    new_blocks_add(None)
            comp_add(req.num_computed_tokens)
            out_add(len(req._output_token_ids) + req.num_output_placeholders)  # pyright: ignore[reportPrivateUsage]
        return CachedRequestData(
            req_ids=req_ids,
            new_token_ids=[],
            new_block_ids=new_block_ids,
            num_computed_tokens=num_computed_tokens,
            num_output_tokens=num_output_tokens,
        )
