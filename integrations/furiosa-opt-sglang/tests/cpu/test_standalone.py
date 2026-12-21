"""SGLang decoding requests as the engine's draft session reads them, and the worker's calls that
forget drafted prefixes. The engine's tests read the mask token."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

# Plugin entry points load after SGLang startup; mirror that order for standalone test runs.
import sglang  # noqa: F401
import torch
from integrations.conftest import INVENTORY
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

from furiosa_opt_engine.speculative import DraftRequest, DraftSession
from furiosa_opt_sglang.decoder import Decoder
from furiosa_opt_sglang.speculative import Decoding, Speculative
from furiosa_opt_sglang.speculative import Worker as SpeculativeWorker
from furiosa_opt_sglang.speculative.standalone import Draft, pinned


@pytest.mark.parametrize("room", [0, -1])
def test_decoding_requires_room_for_the_last_token(room: int) -> None:
    """A decode request must have room for its last known token before draft positions."""
    request = cast(
        "Req",
        cast(object, SimpleNamespace(rid="request", origin_input_ids=[1], output_ids=[])),
    )

    with pytest.raises(ValueError, match="decode room must include"):
        _ = Decoding.parse(request, cached=0, room=room, blocks=(0,))


def test_translates_decodings_to_shared_draft_requests() -> None:
    """Adapt request IDs, token prefixes, block tables and lifecycle into the engine session."""

    class Session:
        retained: tuple[str, ...] = ()
        requests: tuple[DraftRequest[str], ...] = ()
        retired: set[str]
        resets: int

        def __init__(self) -> None:
            self.retired = set()
            self.resets = 0

        def retain(self, sequences: tuple[str, ...]) -> None:
            self.retained = sequences

        def propose(
            self, model: object, weights: object, requests: tuple[DraftRequest[str], ...]
        ) -> tuple[tuple[int, ...], ...]:
            assert model is loaded
            assert weights is held
            self.requests = requests
            return ((31, 32), (41,))

        def retire(self, sequence: str) -> None:
            self.retired.add(sequence)

        def reset(self) -> None:
            self.resets += 1

    session = Session()
    loaded, held = object(), object()
    draft = Draft.__new__(Draft)
    draft._decoder = cast(Decoder, SimpleNamespace(model=loaded, weights=held))
    draft._session = cast(DraftSession[str], session)
    requests = (
        Decoding("first", (10, 11, 12), 2, (3, 4)),
        Decoding("second", (20,), 1, (7,)),
    )

    assert draft.propose(requests) == ((31, 32), (41,))
    assert session.retained == ("first", "second")
    assert session.requests == (
        DraftRequest("first", (10, 11, 12), 2, ((3, 4),), 2),
        DraftRequest("second", (20,), 0, ((7,),), 1),
    )

    draft.forget({"first"})
    draft.reset()
    assert session.retired == {"first"}
    assert session.resets == 1


def test_speculative_worker_invalidates_draft_state_on_extend_and_reset() -> None:
    """SGLang extend and cache reset invalidate the proposer before request or row reuse."""

    class Proposer:
        forgotten: list[set[str]]
        resets: int

        def __init__(self) -> None:
            self.forgotten = []
            self.resets = 0

        def forget(self, requests: set[str]) -> None:
            self.forgotten.append(requests)

        def reset(self) -> None:
            self.resets += 1

    proposer = Proposer()
    worker = SpeculativeWorker.__new__(SpeculativeWorker)
    worker.speculative = cast(
        Speculative, cast(object, SimpleNamespace(width=1, proposer=proposer))
    )
    result = SimpleNamespace(next_token_ids=torch.tensor([5, 7], dtype=torch.int64))

    class TargetWorker:
        def forward_batch_generation(self, _batch: object) -> SimpleNamespace:
            return result

    object.__setattr__(worker, "_target_worker", TargetWorker())
    batch = cast(
        ScheduleBatch,
        cast(
            object,
            SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                reqs=[SimpleNamespace(rid="reused"), SimpleNamespace(rid="other")],
                seq_lens=torch.tensor([4, 6]),
            ),
        ),
    )

    _ = worker.forward_batch_generation(batch)
    worker.clear_cache_pool()

    assert proposer.forgotten == [{"reused", "other"}]
    assert proposer.resets == 1


def test_reads_the_draft_config_at_its_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    """SGLang resolves the speculative algorithm from a remote draft's config at the pinned
    revision, not at the default branch."""
    from sglang.srt.arg_groups import speculative_hook
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import hf_transformers_utils

    draft = "amd/PARD-Qwen3-0.6B"
    reads: list[tuple[str, str | None]] = []

    def get_config(model: str, revision: str | None = None, **_kwargs: object) -> SimpleNamespace:
        reads.append((model, revision))
        return SimpleNamespace(architectures=["Qwen3ForCausalLM"])

    monkeypatch.setattr(hf_transformers_utils, "get_config", get_config)
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--revision",
            INVENTORY.revisions["Qwen/Qwen3-1.7B"],
            "--speculative-algorithm",
            "STANDALONE",
            "--speculative-draft-model-path",
            draft,
            "--speculative-draft-model-revision",
            INVENTORY.revisions[draft],
        ]
    )
    pinned(speculative_hook.handle_speculative_decoding, arguments)
    assert [read for read in reads if read[0] == draft] == [(draft, INVENTORY.revisions[draft])]
