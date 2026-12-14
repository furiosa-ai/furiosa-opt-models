"""Run scheduled text rows through the decoder's calls and the shared sequence planner."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from itertools import chain, groupby
from typing import TYPE_CHECKING, Any, Final, assert_never

import numpy as np
import torch

import furiosa_opt_engine as engine
from furiosa_opt_vllm import embedding, generation, paging
from furiosa_opt_vllm.decoder import RELEASED, Decoder
from furiosa_opt_vllm.generation import Drawing, Sampled, Scored, paged, partition
from furiosa_opt_vllm.mirror import Mirrors
from furiosa_opt_vllm.runner import Argmax, Draws, Logits, Runner

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ModelRunnerOutput

    from furiosa_opt_vllm.generation.paged import Source
    from furiosa_opt_vllm.states import CachedRequestState

# vLLM's draft at a scheduled position it has no draft for, which rejection refuses.
PLACEHOLDER: Final = -1


def token_ids(input: list[int] | NDArray[np.float32]) -> list[int]:
    match input:
        case list():
            return input
        case np.ndarray():
            raise ValueError("this entry requires token IDs, not embedding rows")
        case _:
            assert_never(input)


def prompt_prefix(ids: list[str], slots: int | None) -> int:
    """Length of the prefix whose multi-row runs fit the decoder's prompt slots."""
    if slots is None or len(ids) < 2 * (slots + 1):
        return len(ids)
    start = 0
    for _, run in groupby(ids):
        count = sum(1 for _ in run)
        if count > 1:
            if slots == 0:
                return start
            slots -= 1
        start += count
    return start


def alone(rows: engine.HbmTensor | tuple[engine.HbmTensor, engine.HbmTensor]) -> engine.HbmTensor:
    """The rows an unscored decoder's call returns."""
    match rows:
        case (_, _):
            raise RuntimeError("an unscored decoder's call returned scores beside its rows")
        case _:
            return rows


def beside(
    rows: engine.HbmTensor | tuple[engine.HbmTensor, engine.HbmTensor],
) -> tuple[engine.HbmTensor, engine.HbmTensor]:
    """The tokens a scored decoder's call returns and the scores beside them."""
    match rows:
        case (tokens, scores):
            return tokens, scores
        case _:
            raise RuntimeError("a scored decoder's call returned no scores beside its tokens")


def postponed(
    runner: Runner,
    meta: Sequence[tuple[str, CachedRequestState, int, int, int, bool]],
    fed: dict[int, Source],
) -> set[int]:
    """The rows of `meta` that sit it out, each named in its draw's `postponed`: the one row
    of a run, restoring no state, whose token waits for its whole row's draw, under a scheduler
    that gives the token back; none when no other row would run."""
    model = runner.model
    if not runner.postpones or (
        isinstance(model, Decoder) and paged.prepares(model) and runner.adapters is None
    ):
        return set()
    stated = runner.paging.snapshots is not None
    waiting = {
        frow: (source, req_id)
        for req_id, _, start, count, frow, _ in meta
        if count == 1
        and isinstance(source := fed.get(frow), Drawing)
        and not (stated and runner.restores.get(req_id) == start)
        and req_id not in source.ready()
    }
    if len(waiting) == len(meta):
        return set()
    for source, sequence in waiting.values():
        source.postponed.add(sequence)
    return set(waiting)


def runs(
    runner: Runner, pending: dict[str, int], bounds: tuple[int, int]
) -> tuple[bool, list[tuple[str, int, torch.Tensor | None]]]:
    """The rows of a call of the `pending` requests' next rows that all embed or none does, the
    first rows' kind, and whether they embed: at most `capacity` rows, `chunk` of a request."""
    capacity, chunk = bounds
    queries = (
        (
            req_id,
            position,
            request.prompt_embeds[position]
            if request.prompt_embeds is not None
            and position < request.num_prompt_tokens
            and (
                request.prompt_token_ids is None
                or (
                    request.prompt_is_token_ids is not None
                    and not request.prompt_is_token_ids[position]
                )
            )
            else None,
        )
        for req_id, remaining in pending.items()
        for request in [runner.requests[req_id]]
        for position in range(request.num_computed_tokens, request.num_computed_tokens + remaining)
    )
    embedded, group = next(groupby(queries, key=lambda row: row[2] is not None))
    taken = Counter[str]()
    rows = []
    for row in group:
        taken[row[0]] += 1
        if taken[row[0]] <= chunk:
            rows.append(row)
        if len(rows) == capacity:
            break
    return embedded, rows


@dataclass(slots=True)
class _Built:
    columns: paged.Columns
    meta: list[tuple[str, CachedRequestState, int, int, int, bool]]
    tokens_in: list[int]
    fed_rows: dict[int, Source]
    all_fed: bool
    drawn_cols: dict[int, tuple[Drawing, str]]
    mirror_chunks: list[tuple[str, int]]
    popped_pending: list[str]
    popped_restores: list[str]
    sampling_cands: list[tuple[int, str, CachedRequestState, Any, int, list[int]]]
    has_drawing: bool
    final: bool
    prompting: bool
    every: bool


class _Step:
    __slots__ = (
        "runner",
        "model",
        "language",
        "pending",
        "slots",
        "drafts",
        "capacity",
        "chunk",
        "device",
        "chained",
        "pooled",
        "has_prompt_scores",
        "has_embeds",
        "balance_ok",
        "prefill_limit",
        "prefill_limit_rows",
        "queued",
        "sampled",
        "hosted",
        "settling",
        "ahead",
        "logits",
        "features",
        "latest",
    )

    def __init__(
        self,
        runner: Runner,
        model: Decoder,
        language: engine.Decoder | None,
        scheduler: SchedulerOutput,
        scheduled: dict[str, int],
        has_prompt_scores: bool,
    ) -> None:
        self.runner, self.model, self.language = runner, model, language
        reqs = runner.requests
        self.slots = runner.adapters.activate(reqs[r] for r in scheduled) if runner.adapters else {}
        parts = model.model is not None and model.model.shared == 1
        self.drafts = (
            {
                (r, reqs[r].num_tokens + o): d
                for r, prop in scheduler.scheduled_spec_decode_tokens.items()
                for o, d in enumerate(prop)
            }
            if scheduler.scheduled_spec_decode_tokens
            else {}
        )
        self.chunk = runner.state.chunk
        self.capacity = max(runner.state.rows, self.chunk)
        self.device, self.chained = generation.draws(runner), generation.chained(runner)
        self.pooled, self.has_prompt_scores = runner.pooler is not None, has_prompt_scores
        self.has_embeds = bool(runner.prompt_embeds_reqs)
        cache = runner.cache
        if (
            cache is not None
            and (runner.mirrors is None or runner.mirrors.cache is not cache)
            and model.model is not None
        ):
            runner.mirrors = Mirrors.of(cache, model.model, model.device)
        self.balance_ok = (
            bool(runner.balance_launches)
            and language is not None
            and hasattr(language, "launch_ends")
            and cache is not None
            and cache.spec.copies == engine.decoder.Copies.ONE
            and not self.drafts
        )
        self.prefill_limit = getattr(language, "prefill_limit", None)
        self.prefill_limit_rows = int(getattr(language, "prefill_limit_rows", 0))

        # Owner-major decode-first order keeps head indices monotonic across split draw windows
        # so the device copies contiguous runs in one launch instead of fragmented single words.
        def owner_order() -> dict[str, int] | None:
            if (
                not self.device
                or language is None
                or language.chips <= 1
                or cache is None
                or cache.spec.copies != engine.decoder.Copies.ONE
                or self.balance_ok
                or self.drafts
                or self.has_embeds
                or self.pooled
                or has_prompt_scores
                or len(scheduled) <= 1
            ):
                return None
            total = sum(scheduled.values())
            if total > self.capacity or (
                self.prefill_limit is not None and total > self.prefill_limit_rows
            ):
                return None
            chips = language.chips
            stride = cache.blocks // chips
            if stride <= 0:
                return None
            span = runner.paging.span
            max_rows = max(1, language.rows // chips)
            leases = runner.leases
            decode: list[list[str]] = [[] for _ in range(chips)]
            prompt: list[list[tuple[str, int]]] = [[] for _ in range(chips)]
            leased: list[tuple[str, int]] = []
            dec_add = [b.append for b in decode]
            pre_add = [b.append for b in prompt]
            has_prompt = False
            exact_div = stride // span if span != 1 and stride % span == 0 else stride
            use_mul = span != 1 and stride % span != 0
            if not leases and not use_mul:
                owner_cache = getattr(runner, "_owner_chips", None)
                if owner_cache is None or getattr(runner, "_owner_chips_div", None) != exact_div:
                    owner_cache = {}
                    runner._owner_chips = owner_cache  # type: ignore[attr-defined]
                    runner._owner_chips_div = exact_div  # type: ignore[attr-defined]
                elif len(owner_cache) > max(4096, len(reqs) * 2):
                    owner_cache = {k: v for k, v in owner_cache.items() if k in reqs}
                    runner._owner_chips = owner_cache  # type: ignore[attr-defined]
                cache_get = owner_cache.get
                reqs_get = reqs.__getitem__
                for req_id, count in scheduled.items():
                    req = reqs_get(req_id)
                    cached = cache_get(req_id)
                    if cached is not None and cached[0] is req:
                        chip = cached[1]
                    else:
                        block_ids = req.block_ids
                        t0 = block_ids[0] if block_ids else ()
                        first = t0[-1] if t0 else 0
                        if not first:
                            first = next(
                                (b for table in block_ids for b in reversed(table) if b), 0
                            )
                            if not first:
                                return None
                        chip = first // exact_div
                        if chip >= chips:
                            return None
                        owner_cache[req_id] = (req, chip)
                    if count == 1:
                        dec_add[chip](req_id)
                    else:
                        has_prompt = True
                        pre_add[chip]((req_id, count))
            else:
                for req_id, count in scheduled.items():
                    if leases and req_id in leases:
                        leased.append((req_id, count))
                        continue
                    block_ids = reqs[req_id].block_ids
                    t0 = block_ids[0] if block_ids else ()
                    first = t0[-1] if t0 else 0
                    if not first:
                        first = next((b for table in block_ids for b in reversed(table) if b), 0)
                        if not first:
                            return None
                    chip = (first * span) // stride if use_mul else first // exact_div
                    if chip >= chips:
                        return None
                    if count == 1:
                        dec_add[chip](req_id)
                    else:
                        has_prompt = True
                        pre_add[chip]((req_id, count))
            if not has_prompt:
                if max(len(b) for b in decode) > max_rows:
                    return None
                ordered = dict.fromkeys(chain.from_iterable(decode), 1)
            else:
                for chip in range(chips):
                    if len(decode[chip]) + sum(c for _, c in prompt[chip]) > max_rows:
                        return None
                ordered = {}
                for chip in range(chips):
                    if decode[chip]:
                        ordered.update(dict.fromkeys(decode[chip], 1))
                    if prompt[chip]:
                        if len(prompt[chip]) > 1:
                            prompt[chip].sort(key=lambda item: -item[1])
                        for req_id, count in prompt[chip]:
                            ordered[req_id] = count
            for req_id, count in leased:
                ordered[req_id] = count
            return ordered

        grouped = owner_order()
        self.pending = (
            grouped
            if grouped is not None
            else dict(scheduled)
            if parts or not any(c > 1 for c in scheduled.values())
            else dict(sorted(((r, c) for r, c in scheduled.items() if c > 1), key=lambda x: -x[1]))
            | {r: c for r, c in scheduled.items() if c <= 1}
        )
        self.queued: deque[list[tuple[str, CachedRequestState, int, int]]] = deque()
        self.sampled: dict[str, list[int]] = {}
        self.hosted: dict[str, list[int]] = {}
        self.settling: dict[str, tuple[engine.HbmTensor, int]] = {}
        self.ahead: dict[str, tuple[engine.HbmTensor, int]] = {}
        self.logits: dict[str, torch.Tensor] = {}
        self.features: dict[str, list[torch.Tensor]] = (
            {r: [] for r in scheduled} if self.pooled else {}
        )
        self.latest: engine.HbmTensor | None = None

    def _trim_prefill(
        self, staged: list[tuple[str, CachedRequestState, int, int]], embedded: bool
    ) -> list[tuple[str, CachedRequestState, int, int]]:
        assert self.prefill_limit is not None
        return partition.hash_prefix(
            staged,
            self.prefill_limit,
            min_rows=self.prefill_limit_rows,
            embedded=embedded,
        )

    def stage(
        self,
    ) -> tuple[list[tuple[str, CachedRequestState, int, int]] | None, list[torch.Tensor] | None]:
        runner, reqs = self.runner, self.runner.requests
        if self.queued:
            return self.queued.popleft(), None
        if self.has_embeds and any(reqs[r].prompt_embeds is not None for r in self.pending):
            embedded, rows = runs(runner, self.pending, (self.capacity, self.chunk))
            staged = [
                (rid, reqs[rid], items[0][1], len(items))
                for rid, grp in groupby(rows, key=lambda r: r[0])
                for items in (list(grp),)
            ]
            embeds = [r[2] for r in rows if r[2] is not None] if embedded else None
            if self.prefill_limit is not None and len(rows) > self.prefill_limit_rows:
                staged = self._trim_prefill(staged, embedded)
                if embeds is not None:
                    embeds = embeds[: sum(c for _, _, _, c in staged)]
            return staged, embeds
        need_balance = self.balance_ok and runner.cache is not None and self.language is not None
        need_prefill_limit = (
            self.prefill_limit is not None
            and sum(min(rem, self.chunk) for rem in self.pending.values()) > self.prefill_limit_rows
        )
        if not need_balance and not need_prefill_limit:
            return None, None
        staged_bal, total = [], 0
        for rid, rem in self.pending.items():
            req = reqs[rid]
            if req.prompt_embeds is not None:
                self.has_embeds = True
                return self.stage()
            take = min(rem, self.chunk, self.capacity - total)
            staged_bal.append((rid, req, req.num_computed_tokens, take))
            total += take
            if total == self.capacity:
                break
        if self.prefill_limit is not None:
            return (
                self._trim_prefill(staged_bal, False)
                if total > self.prefill_limit_rows
                else staged_bal
            ), None
        if (
            runner.cache is not None
            and self.language is not None
            and not any(name in runner.leases for name, _, _, _ in staged_bal)
        ):
            stride, chunks_bal = runner.cache.blocks // self.language.chips, []
            for name, req, pos, count in staged_bal:
                blocks = req.block_ids if runner.paging.span == 1 else paging.rows(runner, name)
                chip = next((b // stride for table in blocks for b in table if b), None)
                if chip is None or pos + count > self.language.window:
                    break
                chunks_bal.append((chip, pos, count))
            else:
                self.queued.extend(
                    [staged_bal[i] for i in part]
                    for part in partition.groups(
                        chunks_bal,
                        self.language.launch_ends,
                        chips=self.language.chips,
                        block_size=runner.vllm_config.cache_config.block_size,
                        max_rows_per_chip=max(1, self.language.rows // self.language.chips),
                        max_prompt_pieces=getattr(
                            self.language, "max_prompt_pieces", partition.DEFAULT_PROMPT_PIECES
                        ),
                        keep_batches=runner.balance_launches == "chip_batches",
                    )
                )
                if self.queued:
                    staged_bal = self.queued.popleft()
        return staged_bal, None

    def build(
        self,
        staged: list[tuple[str, CachedRequestState, int, int]] | None,
        embedded: bool,
        skip: set[int] | None = None,
    ) -> _Built | None:
        runner, language, capacity, chunk = self.runner, self.language, self.capacity, self.chunk
        reqs, selecting = runner.requests, runner.selecting
        info_get, info_fn = runner.sampling_info.get, generation.sampling_info
        vocab = runner.vllm_config.model_config.get_vocab_size()
        stated, restores = runner.paging.snapshots is not None, runner.restores
        seq_numbers, seq_pending = runner.sequences.numbers, runner.sequences.pending
        keep_all, keep_last, keep_none = (
            engine.decoder.Keep.ALL,
            engine.decoder.Keep.LAST,
            engine.decoder.Keep.NONE,
        )
        mirrors, slots, drafts = runner.mirrors, self.slots, self.drafts
        alone_limit = mirrors.alone if mirrors is not None else 0

        columns = paged.Columns(decided=self.chained)
        seq_add, cached_add = columns.sequences.append, columns.cached.append
        rows_add, keep_add = columns.rows.append, columns.keep.append
        col_fed, col_started, col_appended = columns.fed, columns.started, columns.appended
        meta: list[tuple[str, CachedRequestState, int, int, int, bool]] = []
        meta_add = meta.append
        tokens_in, mirror_chunks, popped_pending, popped_restores = [], [], [], []
        plain_tokens: dict[int, int] = {}
        fed_rows, drawn_cols, sampling_cands = {}, {}, []
        sampling_add = sampling_cands.append
        has_slots, has_restores, use_staged = bool(slots), bool(restores), staged is not None
        plain_decode = not (has_slots or stated or has_restores or drafts or embedded or skip)
        all_plain = plain_decode and not use_staged and not self.pooled
        fed_count = row_idx = at = 0
        has_drawing = final = prompting = False
        every, use_device_draw = self.pooled, self.device and not self.pooled
        has_prompt_scores, chained = self.has_prompt_scores, self.chained

        def leave_plain() -> None:
            nonlocal all_plain, tokens_in, rows_add, keep_add
            tokens_in = [0] * at
            for idx, tok in plain_tokens.items():
                tokens_in[idx] = tok
            columns.rows = [1] * at
            columns.keep = [keep_all] * at
            rows_add, keep_add = columns.rows.append, columns.keep.append
            all_plain = False

        for item in staged if staged is not None else self.pending.items():
            if use_staged:
                req_id, req, start, count = item  # type: ignore[misc]
            else:
                req_id, count = item  # type: ignore[misc]
                req = reqs[req_id]
                if req.prompt_embeds is not None:
                    self.has_embeds = True
                    return None
                if count > 1:
                    count = min(count, chunk, capacity - row_idx)
                start = req.num_computed_tokens
            if skip and row_idx in skip:
                if all_plain:
                    leave_plain()
                meta_add((req_id, req, start, count, row_idx, False))
                row_idx += count
                if row_idx == capacity:
                    break
                continue
            if req.in_progress_prompt_logprobs_cpu is not None or (
                has_prompt_scores and generation.scores_prompt(runner, req)
            ):
                if language is not None:
                    raise NotImplementedError(
                        "sampling and scoring read scores the engine's calls do not return"
                    )
                if not prompting:
                    prompting, every, use_device_draw = True, True, False
                    sampling_cands.clear()
            prompt_ids = req.prompt_token_ids
            n_prompt = (
                len(prompt_ids)
                if prompt_ids is not None
                else (req.prompt_embeds.shape[0] if req.prompt_embeds is not None else 0)
            )
            n_toks = n_prompt + len(req.output_token_ids)
            if (
                plain_decode
                and count == 1
                and start >= n_toks
                and type(tail_src := selecting[req_id]) is tuple
            ):
                meta_add((req_id, req, start, 1, row_idx, True))
                fed_count += 1
                seq_add(seq_numbers[req_id])
                cached_add(start)
                if not all_plain:
                    tokens_in.append(0)
                    rows_add(1)
                    keep_add(keep_all)
                col_fed[at] = tail_src
                if req_id in seq_pending:
                    added = seq_pending[req_id]
                    popped_pending.append(req_id)
                    (col_started if added is None else col_appended)[at] = (
                        paging.rows(runner, req_id)
                        if added is None
                        else paging.appended(runner, added)
                    )
                complete, sample_at, at = True, at, at + 1
            elif (
                all_plain
                and count == 1
                and start + 1 == n_toks
                and (start >= n_prompt or req.prompt_token_ids is not None)
            ):
                meta_add((req_id, req, start, 1, row_idx, True))
                tid = (
                    req.prompt_token_ids[start]  # type: ignore[index]
                    if start < n_prompt
                    else req.output_token_ids[start - n_prompt]
                )
                if tid != PLACEHOLDER and tid != 0:
                    plain_tokens[at] = tid
                seq_add(seq_numbers[req_id])
                cached_add(start)
                if req_id in seq_pending:
                    added = seq_pending[req_id]
                    popped_pending.append(req_id)
                    (col_started if added is None else col_appended)[at] = (
                        paging.rows(runner, req_id)
                        if added is None
                        else paging.appended(runner, added)
                    )
                complete, sample_at, at = True, at, at + 1
            else:
                if all_plain:
                    leave_plain()
                end = start + count
                complete = end >= n_toks
                keep = (
                    keep_all
                    if (every or start + 1 >= n_toks)
                    else (keep_last if complete else keep_none)
                )
                meta_add((req_id, req, start, count, row_idx, complete))
                tail_src = None
                if not embedded:
                    if count > 1 and end <= n_prompt and req.prompt_token_ids is not None:
                        seg = req.prompt_token_ids[start:end]
                        tokens_in.extend(
                            (0 if t == PLACEHOLDER else t for t in seg)
                            if PLACEHOLDER in seg
                            else seg
                        )
                    else:
                        for offset in range(count):
                            pos = start + offset
                            if pos < n_toks or (drafts and (req_id, pos) in drafts):
                                tid = (
                                    (
                                        req.prompt_token_ids[pos]
                                        if pos < n_prompt
                                        else req.output_token_ids[pos - n_prompt]
                                    )
                                    if pos < n_toks
                                    else drafts[(req_id, pos)]
                                )
                                tokens_in.append(0 if tid == PLACEHOLDER else tid)
                            else:
                                src = selecting[req_id]
                                fed_count += 1
                                has_drawing = has_drawing or isinstance(src, Drawing)
                                fed_rows[len(tokens_in)] = src
                                if offset == count - 1:
                                    tail_src = src
                                tokens_in.append(0)
                number, blocks, starts_seq = seq_numbers[req_id], None, False
                if req_id in seq_pending:
                    added = seq_pending[req_id]
                    popped_pending.append(req_id)
                    starts_seq = added is None
                    blocks = (
                        paging.rows(runner, req_id)
                        if starts_seq
                        else paging.appended(runner, added)
                    )
                slot = slots.get(req_id) if has_slots else None
                resumes = False
                if has_restores and (rpos := restores.get(req_id)) is not None:
                    resumes = rpos == start
                    popped_restores.append(req_id)
                restore = paging.snapshot(runner, req_id, start) if stated and resumes else None
                save = paging.snapshot(runner, req_id, end) if stated else None
                head = count - 1 if tail_src is not None else count
                sample_at = at
                for is_tail, pos_c, rows_c, keep_c in (
                    *((False, start, head, keep if tail_src is None or every else keep_none),)
                    * bool(head),
                    *((True, start + head, 1, keep),) * (tail_src is not None),
                ):
                    seq_add(number)
                    cached_add(pos_c)
                    rows_add(rows_c)
                    keep_add(keep_c)
                    if blocks is not None:
                        (col_started if starts_seq else col_appended)[at] = blocks
                        blocks = None
                    if slot is not None:
                        columns.adapters[at] = slot
                    if (
                        not is_tail
                        and mirrors is not None
                        and rows_c > alone_limit
                        and (leased := paging.mirrors(runner, req_id))
                    ):
                        mirrors.cover(req_id, paging.rows(runner, req_id), leased, pos_c)
                        mirror_chunks.append((req_id, pos_c + rows_c))
                        columns.mirrors[at] = leased
                    if restore and (not is_tail or not head):
                        columns.restore[at] = restore
                    if save and (is_tail or tail_src is None):
                        columns.save[at] = save
                    if is_tail:
                        if has_drawing and isinstance(tail_src, Drawing):
                            drawn_cols[at] = (tail_src, req_id)
                        else:
                            col_fed[at] = tail_src  # type: ignore[assignment]
                    sample_at, at = at, at + 1
            if complete:
                final = True
                if use_device_draw and (params := req.sampling_params) is not None:
                    held = info_get(req_id)
                    if held is not None and held[0] is params:
                        _, is_greedy, is_served, top_k, stops = held
                    else:
                        is_greedy, is_served, top_k, stops = info_fn(runner, req_id, params, vocab)
                    if chained and not is_served:
                        use_device_draw = False
                        sampling_cands.clear()
                    elif not is_greedy:
                        sampling_add((sample_at, req_id, req, params, top_k, stops))
            row_idx += count
            if row_idx == capacity:
                break

        if all_plain:
            tokens_in = [0] * at
            for idx, tok in plain_tokens.items():
                tokens_in[idx] = tok
            columns.rows = [1] * at
            columns.keep = [keep_all] * at
        if prompting:
            columns.keep[:] = [keep_all] * len(columns.keep)
        if has_drawing and fed_count > len(fed_rows) and not skip:
            for rid, rq, st, cnt, frow, _ in meta:
                if cnt == 1 and st >= rq.num_tokens and frow not in fed_rows and rid in selecting:
                    fed_rows[frow] = selecting[rid]
        return _Built(
            columns,
            meta,
            tokens_in,
            fed_rows,
            fed_count >= len(tokens_in),
            drawn_cols,
            mirror_chunks,
            popped_pending,
            popped_restores,
            sampling_cands,
            has_drawing,
            final,
            prompting,
            every,
        )

    def dispatch(
        self, built: _Built, embed_tensors: list[torch.Tensor] | None
    ) -> tuple[Scored | Sampled | None, engine.HbmTensor | None, engine.HbmTensor | None, bool]:
        runner, model = self.runner, self.model
        for issued in runner.issued:
            draw_step = issued.tokens.drawing
            if draw_step is not None and (
                not built.has_drawing or all(s is not draw_step for s in built.fed_rows.values())
            ):
                _ = draw_step.ready()
        if model.model is None:
            raise RuntimeError(RELEASED)
        ids_upload = token_ids(
            torch.stack(embed_tensors).detach().float().cpu().numpy()
            if embed_tensors is not None
            else built.tokens_in
        )
        for req_id in built.popped_pending:
            del runner.sequences.pending[req_id]
        for req_id in built.popped_restores:
            del runner.restores[req_id]
        if built.sampling_cands:
            generation.fill_sampling(runner, built.sampling_cands, built.columns.sampling)
        operand = None if built.all_fed else paged.upload(model, ids_upload, built.fed_rows)
        out_raw = paged.submit(
            runner,
            model.model.forward,
            built.columns,
            operand,
            built.drawn_cols,
            built.mirror_chunks,
        )
        read: Scored | Sampled | None = None
        scored = hidden = None
        match model.model.output:
            case engine.decoder.Output.HIDDEN:
                hidden = alone(out_raw)
            case engine.decoder.Output.TOKENS:
                read = Sampled(alone(out_raw))
            case engine.decoder.Output.SCORED:
                tokens_out, scored = beside(out_raw)
                read, self.latest = Sampled(tokens_out), scored
            case engine.decoder.Output.SCORES if runner.classifier is None:
                read = Scored(torch.as_tensor(alone(out_raw).to_host().numpy()))
            case engine.decoder.Output.SCORES:
                raise NotImplementedError("a sequence classifier's calls are not served")
        pooling = runner.vllm_config.model_config.pooler_config
        if (
            hidden is not None
            and self.pooled
            and not (
                runner.classifier is not None
                and not built.final
                and pooling is not None
                and pooling.get_seq_pooling_type() == "LAST"
                and all(
                    r.pooling_params is not None and r.pooling_params.task == "classify"
                    for _, r, _, _, _, _ in built.meta
                )
            )
        ):
            read = Scored(torch.as_tensor(hidden.to_host().numpy()))
        return read, scored, hidden, bool(built.columns.sampling)

    def record(
        self,
        built: _Built,
        sat: set[int],
        read: Scored | Sampled | None,
        scored: engine.HbmTensor | None,
        hidden: engine.HbmTensor | None,
        has_device_sampling: bool,
    ) -> None:
        pending, sampled, settling = self.pending, self.sampled, self.settling
        if (
            not (built.prompting or self.pooled or sat or self.drafts)
            and isinstance(read, Sampled)
            and (scored is None or has_device_sampling)
        ):
            tokens = read.tokens
            meta = built.meta
            if built.all_fed and not sampled and len(meta) == len(pending):
                pending.clear()
                if scored is not None:
                    for kept_idx, (req_id, req, start, count, _, _) in enumerate(meta):
                        req.num_computed_tokens = start + count
                        sampled[req_id] = [(tokens, kept_idx)]
                        settling[req_id] = (scored, kept_idx)
                else:
                    for kept_idx, (req_id, req, start, count, _, _) in enumerate(meta):
                        req.num_computed_tokens = start + count
                        sampled[req_id] = [(tokens, kept_idx)]
                return
            kept_idx = 0
            for req_id, req, start, count, _, complete in meta:
                rem = pending[req_id] - count
                if rem:
                    pending[req_id] = rem
                else:
                    del pending[req_id]
                req.num_computed_tokens = start + count
                if complete:
                    if req_id in sampled:
                        sampled[req_id].append((tokens, kept_idx))
                    else:
                        sampled[req_id] = [(tokens, kept_idx)]
                    if scored is not None:
                        settling[req_id] = (scored, kept_idx)
                    kept_idx += 1
            return
        selected, kept_idx = {}, 0
        for _, req, start, count, frow, _ in built.meta:
            n_toks = req.num_tokens
            for offset in range(count):
                r = frow + offset
                if (built.every or start + offset + 1 >= n_toks) and r not in sat:
                    selected[r], kept_idx = kept_idx, kept_idx + 1
        for req_id, req, start, count, frow, _ in built.meta:
            for offset in range(count):
                row, position = frow + offset, start + offset
                pending[req_id] -= 1
                if pending[req_id] == 0:
                    del pending[req_id]
                if row in sat:
                    continue
                if (
                    built.prompting
                    and generation.scores_prompt(self.runner, req)
                    and position + 1 < req.num_prompt_tokens
                ):
                    if not isinstance(read, Scored):
                        raise RuntimeError("a prompt row was read without its scores")
                    generation.record(self.runner, req, position, read.scores[row : row + 1])
                if self.pooled:
                    if isinstance(read, Scored):
                        self.features[req_id].append(read.scores[row])
                    elif hidden is not None:
                        self.features[req_id].append(torch.zeros(hidden.shape[1]))
                    else:
                        raise RuntimeError("a pooled row was read without its hidden rows")
                req.num_computed_tokens += 1
                if req.num_computed_tokens >= req.num_tokens:
                    idx = selected[row]
                    if isinstance(read, Sampled):
                        if (
                            scored is not None
                            and not has_device_sampling
                            and not generation.greedy(req.sampling_params)
                        ):
                            self.hosted[req_id] = (scored, idx)
                        else:
                            sampled.setdefault(req_id, []).append((read.tokens, idx))
                            if scored is not None and has_device_sampling:
                                settling[req_id] = (scored, idx)
                    elif isinstance(read, Scored):
                        self.logits.setdefault(req_id, []).append(read.scores[idx])
                    else:
                        raise RuntimeError("a completed row was read without its scores")


def forward(runner: Runner, model: Decoder, scheduler: SchedulerOutput) -> ModelRunnerOutput | None:
    language = (
        model.model
        if isinstance(model.model, engine.Decoder)
        and model.model.output in (engine.decoder.Output.TOKENS, engine.decoder.Output.SCORED)
        else None
    )
    scheduled = scheduler.num_scheduled_tokens
    drawn = language is not None and language.output == engine.decoder.Output.SCORED
    has_prompt_scores = bool(runner.prompt_scores or runner.prompt_logprobs_reqs)
    greedy = None if drawn else generation.device_argmax(runner, language, scheduled)
    if language is not None and (
        (greedy is None and not drawn)
        or (
            has_prompt_scores
            and any(generation.scores_prompt(runner, runner.requests[r]) for r in scheduled)
        )
    ):
        raise NotImplementedError(
            "sampling and scoring read scores the engine's calls do not return"
        )
    step = _Step(runner, model, language, scheduler, scheduled, has_prompt_scores)
    while step.pending:
        staged, embed_tensors = step.stage()
        built = step.build(staged, embed_tensors is not None)
        if built is None:
            continue
        waiting = (
            postponed(runner, built.meta, built.fed_rows)
            if built.has_drawing and embed_tensors is None
            else set()
        )
        if waiting:
            built = step.build(staged, False, skip=waiting)
            assert built is not None
        if step.hosted and (
            older := {r: row for r, row in step.hosted.items() if row[0] is not step.latest}
        ):
            decided, whole = generation.draw_beside(runner, older)
            step.ahead |= decided | whole.drawn()
            step.hosted = {r: row for r, row in step.hosted.items() if r not in older}
        read, scored, hidden, has_device_sampling = step.dispatch(built, embed_tensors)
        step.record(built, waiting, read, scored, hidden, has_device_sampling)
    if step.pooled:
        return embedding.pool(runner, runner.pooler, scheduled, step.features)
    outputs: Argmax | Draws | Logits = (
        Draws(step.sampled, step.hosted, step.ahead)
        if step.hosted or step.ahead
        else (
            Argmax(step.sampled, step.settling)
            if greedy is not None or drawn
            else Logits(step.logits)
        )
    )
    runner.pending = (scheduler, outputs)
    return None
