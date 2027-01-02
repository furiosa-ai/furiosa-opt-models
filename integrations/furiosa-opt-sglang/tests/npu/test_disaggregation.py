"""A remote prefill produces the same greedy continuation as a local prefill."""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPResponse
from threading import Event
from uuid import uuid4

import pytest
from integrations.conftest import INVENTORY
from test_server import Chips
from test_server import plugin as plugin

pytestmark = pytest.mark.feature("Disaggregated prefill (NIXL, Mooncake TCP)")

MODEL = INVENTORY.row("Qwen/Qwen3-0.6B")
PROMPT = " ".join(f"Item {index} names one detail in this long prompt." for index in range(32))
PROMPT_WITH_CACHED_PREFIX = PROMPT + " Add one sentence that extends the cached prefix."
SAMPLING = {"temperature": 0, "max_new_tokens": 16}


@pytest.mark.parametrize(("backend", "dp_size"), [("nixl", 1), ("mooncake", 1), ("mooncake", 2)])
def test_remote_prefill_matches_local_decode(
    backend: str, dp_size: int, tmp_path_factory: pytest.TempPathFactory
) -> None:
    from sglang.srt.utils.network import get_free_port

    common = [
        *MODEL.get("serve", []),
        "--context-length",
        "512",
        "--enable-memory-saver",
    ]
    env = {
        "SGLANG_DISAGG_STAGING_BUFFER": "1",
        "SGLANG_DISAGG_STAGING_POOL_SIZE_MB": "32",
    }
    if backend == "mooncake":
        env["MC_FORCE_TCP"] = "1"
    bootstrap = get_free_port()

    def row(flags: list[str]) -> dict[str, object]:
        return MODEL | {"flags": flags, "env": env}

    bodies = [
        {"text": prompt, "sampling_params": SAMPLING}
        for prompt in (PROMPT, PROMPT_WITH_CACHED_PREFIX)
    ]
    with Chips().serve(tmp_path_factory, row(common)) as local:
        expected = []
        for body in bodies:
            with local("/generate", body) as response:
                expected.append(json.load(response)["output_ids"])

    prefill_flags = [
        *common,
        "--chunked-prefill-size",
        "128",
        "--disaggregation-mode",
        "prefill",
        "--disaggregation-transfer-backend",
        backend,
        "--disaggregation-bootstrap-port",
        str(bootstrap),
    ]
    decode_flags = [
        *common,
        "--disaggregation-mode",
        "decode",
        "--disaggregation-transfer-backend",
        backend,
        *(["--dp-size", str(dp_size)] if dp_size > 1 else []),
    ]

    def room() -> dict[str, object]:
        return {
            "bootstrap_host": "127.0.0.1",
            "bootstrap_port": bootstrap,
            "bootstrap_room": uuid4().int & ((1 << 62) - 1),
        }

    def transfer(
        prefill: Callable[..., HTTPResponse],
        decode: Callable[..., HTTPResponse],
        body: dict[str, object],
    ) -> tuple[dict[str, object], dict[str, object]]:
        request = body | room()
        with ThreadPoolExecutor(2) as clients:
            sent = clients.submit(prefill, "/generate", request)
            received = clients.submit(decode, "/generate", request)
            with sent.result() as response:
                sent_result = json.load(response)
            with received.result() as response:
                return sent_result, json.load(response)

    with (
        Chips().serve(tmp_path_factory, row(prefill_flags)) as prefill,
        Chips().serve(tmp_path_factory, row(decode_flags)) as decode,
    ):
        _, actual = transfer(prefill, decode, bodies[0])
        assert actual["output_ids"] == expected[0]
        sent, continued = transfer(prefill, decode, bodies[1])
        remote_cached_tokens = sent["meta_info"]["cached_tokens"]
        assert remote_cached_tokens > 0, sent["meta_info"]
        # The decode scheduler commits prefill cache metadata only after its receiver reports
        # KVPoll.Success, so this also proves the remote cache handoff completed on decode.
        assert continued["meta_info"]["cached_tokens"] >= remote_cached_tokens, continued[
            "meta_info"
        ]
        assert continued["output_ids"] == expected[1]

        # SGLang frees and reallocates engine cache pages while remote staging regions stay
        # registered. The adapters must drop and rebuild their local DMA bridge around that swap.
        for server in (prefill, decode):
            with server("/release_memory_occupation", {"tags": ["kv_cache"]}) as response:
                assert response.status == 200
            with server("/resume_memory_occupation", {"tags": ["kv_cache"]}) as response:
                assert response.status == 200
        _, actual = transfer(prefill, decode, bodies[0])

    assert actual["output_ids"] == expected[0]


def test_retracted_decode_resumes_from_remote_prefill(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A decode request can retract, fetch its remote cache again and finish unchanged."""
    from sglang.srt.utils.network import get_free_port

    common = [*MODEL.get("serve", []), "--context-length", "512", "--enable-metrics"]
    env = {
        "MC_FORCE_TCP": "1",
        "SGLANG_DISAGG_STAGING_BUFFER": "1",
        "SGLANG_DISAGG_STAGING_POOL_SIZE_MB": "32",
    }
    bootstrap = get_free_port()
    prefill_flags = [
        *common,
        "--disaggregation-mode",
        "prefill",
        "--disaggregation-transfer-backend",
        "mooncake",
        "--disaggregation-bootstrap-port",
        str(bootstrap),
    ]
    decode_flags = [
        *common,
        "--disaggregation-mode",
        "decode",
        "--disaggregation-transfer-backend",
        "mooncake",
    ]

    def row(flags: list[str]) -> dict[str, object]:
        return MODEL | {"flags": flags, "env": env}

    body = {
        "text": PROMPT,
        "sampling_params": {"temperature": 0, "max_new_tokens": 96},
    }
    room = {
        "bootstrap_host": "127.0.0.1",
        "bootstrap_port": bootstrap,
        "bootstrap_room": uuid4().int & ((1 << 62) - 1),
    }

    with Chips().serve(tmp_path_factory, row(common)) as local:
        with local("/generate", body, timeout=300) as response:
            expected = json.load(response)["output_ids"]

    with (
        Chips().serve(tmp_path_factory, row(prefill_flags)) as prefill,
        Chips().serve(tmp_path_factory, row(decode_flags)) as decode,
        ThreadPoolExecutor(2) as clients,
    ):
        started = Event()

        def stream() -> dict[str, object]:
            with decode("/generate", body | room | {"stream": True}, timeout=300) as response:
                final: dict[str, object] | None = None
                for line in response:
                    if line.startswith(b"data: {"):
                        item = json.loads(line.removeprefix(b"data: "))
                        if isinstance(item, dict):
                            final = item
                            output_ids = final.get("output_ids")
                            if isinstance(output_ids, list) and len(output_ids) >= 8:
                                started.set()
                if final is None:
                    raise AssertionError("SGLang returned no streamed generation result")
                return final

        def retracted_requests() -> float:
            with decode("/metrics") as response:
                lines = response.read().decode().splitlines()
            name = "sglang:num_retracted_requests_total"
            return sum(
                float(line.rsplit(" ", 1)[1])
                for line in lines
                if line.startswith((f"{name} ", f"{name}{{"))
            )

        sent = clients.submit(prefill, "/generate", body | room, timeout=300)
        received = clients.submit(stream)
        assert started.wait(120), "decode did not reach the retract point"
        retracted_before = retracted_requests()
        with decode("/pause_generation", {"mode": "retract"}) as response:
            assert response.status == 200
        assert retracted_requests() > retracted_before, "SGLang did not retract an active request"
        with decode("/continue_generation", {}) as response:
            assert response.status == 200
        with sent.result() as response:
            _ = json.load(response)
        answer = received.result()

    assert answer.get("output_ids") == expected


def test_mooncake_role_switch_releases_and_rebinds_staging(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Mooncake's supported P/D role switch rebuilds staging before the next transfer."""
    from sglang.srt.utils.network import get_free_port

    common = [*MODEL.get("serve", []), "--context-length", "512", "--enable-pd-role-switch"]
    env = {
        "MC_FORCE_TCP": "1",
        "SGLANG_DISAGG_STAGING_BUFFER": "1",
        "SGLANG_DISAGG_STAGING_POOL_SIZE_MB": "32",
    }
    bootstrap = get_free_port()

    def row(role: str) -> dict[str, object]:
        flags = [
            *common,
            "--disaggregation-mode",
            role,
            "--disaggregation-transfer-backend",
            "mooncake",
            "--disaggregation-bootstrap-port",
            str(bootstrap),
        ]
        if role == "prefill":
            flags += ["--chunked-prefill-size", "128"]
        return MODEL | {"flags": flags, "env": env}

    body = {"text": PROMPT, "sampling_params": SAMPLING}
    local_row = MODEL | {
        "flags": [*MODEL.get("serve", []), "--context-length", "512"],
        "env": env,
    }
    with Chips().serve(tmp_path_factory, local_row) as local:
        with local("/generate", body) as response:
            expected = json.load(response)["output_ids"]

    def request() -> dict[str, object]:
        return body | {
            "bootstrap_host": "127.0.0.1",
            "bootstrap_port": bootstrap,
            "bootstrap_room": uuid4().int & ((1 << 62) - 1),
        }

    with (
        Chips().serve(tmp_path_factory, row("prefill")) as prefill,
        Chips().serve(tmp_path_factory, row("decode")) as decode,
    ):
        first = request()
        with ThreadPoolExecutor(2) as clients:
            sent = clients.submit(prefill, "/generate", first)
            received = clients.submit(decode, "/generate", first)
            with sent.result() as response:
                _ = json.load(response)
            with received.result() as response:
                actual = json.load(response)["output_ids"]
        assert actual == expected

        with decode("/pd_role_switch", {"new_role": "prefill"}) as response:
            assert response.status == 200
        with prefill(
            "/pd_role_switch", {"new_role": "decode", "decode_cuda_graph_memory_gb": 0}
        ) as response:
            assert response.status == 200

        second = request()
        with ThreadPoolExecutor(2) as clients:
            sent = clients.submit(decode, "/generate", second)
            received = clients.submit(prefill, "/generate", second)
            with sent.result() as response:
                _ = json.load(response)
            with received.result() as response:
                actual = json.load(response)["output_ids"]

    assert actual == expected


def test_remote_prefill_can_reload_from_the_decode_host_tier(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Remote KV pages remain usable after the decode HiCache evicts and reloads them."""
    from sglang.srt.utils.network import get_free_port

    backend = "mooncake"
    common = [*MODEL.get("serve", []), "--context-length", "512"]
    env = {
        "MC_FORCE_TCP": "1",
        "SGLANG_DISAGG_STAGING_BUFFER": "1",
        "SGLANG_DISAGG_STAGING_POOL_SIZE_MB": "32",
    }
    bootstrap = get_free_port()
    prefill_flags = [
        *common,
        "--chunked-prefill-size",
        "128",
        "--disaggregation-mode",
        "prefill",
        "--disaggregation-transfer-backend",
        backend,
        "--disaggregation-bootstrap-port",
        str(bootstrap),
    ]
    decode_flags = [
        *common,
        "--max-total-tokens",
        "192",
        "--num-reserved-decode-tokens",
        "16",
        "--enable-hierarchical-cache",
        "--hicache-ratio",
        "2",
        "--disaggregation-decode-enable-radix-cache",
        "--disaggregation-mode",
        "decode",
        "--disaggregation-transfer-backend",
        backend,
    ]

    def row(flags: list[str]) -> dict[str, object]:
        return MODEL | {"flags": flags, "env": env}

    def transfer(
        prefill: Callable[..., HTTPResponse],
        decode: Callable[..., HTTPResponse],
        text: str,
    ) -> dict[str, object]:
        request = {
            "text": text,
            "sampling_params": SAMPLING,
            "bootstrap_host": "127.0.0.1",
            "bootstrap_port": bootstrap,
            "bootstrap_room": uuid4().int & ((1 << 62) - 1),
        }
        with ThreadPoolExecutor(2) as clients:
            sent = clients.submit(prefill, "/generate", request)
            received = clients.submit(decode, "/generate", request)
            with sent.result() as response:
                _ = json.load(response)
            with received.result() as response:
                return json.load(response)

    first = " ".join(f"maple has detail {index}." for index in range(24))
    fillers = [
        " ".join(f"{topic} has detail {index}." for index in range(24))
        for topic in ("cedar", "cobalt", "granite")
    ]
    with Chips().serve(tmp_path_factory, row(common)) as local:
        with local("/generate", {"text": first, "sampling_params": SAMPLING}) as response:
            expected = json.load(response)["output_ids"]

    with (
        Chips().serve(tmp_path_factory, row(prefill_flags)) as prefill,
        Chips().serve(tmp_path_factory, row(decode_flags)) as decode,
    ):
        _ = transfer(prefill, decode, first)
        for text in fillers:
            _ = transfer(prefill, decode, text)
        with prefill("/flush_cache?timeout=10", {}) as response:
            assert response.status == 200
        restored = transfer(prefill, decode, first)

    details = restored["meta_info"].get("cached_tokens_details")
    assert details is not None and details["host"] > 0, restored["meta_info"]
    assert restored["output_ids"] == expected


def test_remote_prefill_reloads_its_source_prefix_from_hicache(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A prefill cache reloads its evicted prefix from HiCache before the remote send."""
    from sglang.srt.utils.network import get_free_port

    backend = "mooncake"
    common = [*MODEL.get("serve", []), "--context-length", "512"]
    env = {
        "MC_FORCE_TCP": "1",
        "SGLANG_DISAGG_STAGING_BUFFER": "1",
        "SGLANG_DISAGG_STAGING_POOL_SIZE_MB": "32",
    }
    bootstrap = get_free_port()
    first = " ".join(f"ink has detail {index}." for index in range(24))
    others = [
        " ".join(f"{topic} has detail {index}." for index in range(24))
        for topic in ("salt", "wool", "paper")
    ]
    sampling = {"temperature": 0, "max_new_tokens": 16}

    def row(flags: list[str]) -> dict[str, object]:
        return MODEL | {"flags": flags, "env": env}

    prefill_flags = [
        *common,
        "--max-total-tokens",
        "192",
        "--num-reserved-decode-tokens",
        "16",
        "--enable-hierarchical-cache",
        "--hicache-ratio",
        "2",
        "--chunked-prefill-size",
        "128",
        "--disaggregation-mode",
        "prefill",
        "--disaggregation-transfer-backend",
        backend,
        "--disaggregation-bootstrap-port",
        str(bootstrap),
    ]
    decode_flags = [
        *common,
        "--disaggregation-mode",
        "decode",
        "--disaggregation-transfer-backend",
        backend,
    ]

    def transfer(prefill, decode, text: str) -> tuple[dict[str, object], dict[str, object]]:
        request = {
            "text": text,
            "sampling_params": sampling,
            "bootstrap_host": "127.0.0.1",
            "bootstrap_port": bootstrap,
            "bootstrap_room": uuid4().int & ((1 << 62) - 1),
        }
        with ThreadPoolExecutor(2) as clients:
            sent = clients.submit(prefill, "/generate", request)
            received = clients.submit(decode, "/generate", request)
            with sent.result() as response:
                sent_result = json.load(response)
            with received.result() as response:
                return sent_result, json.load(response)

    with Chips().serve(tmp_path_factory, row(common)) as local:
        with local("/generate", {"text": first, "sampling_params": sampling}) as response:
            expected = json.load(response)["output_ids"]

    with (
        Chips().serve(tmp_path_factory, row(prefill_flags)) as prefill,
        Chips().serve(tmp_path_factory, row(decode_flags)) as decode,
    ):
        _ = transfer(prefill, decode, first)
        for text in others:
            _ = transfer(prefill, decode, text)
        with prefill("/flush_cache?timeout=10", {}) as response:
            assert response.status == 200
        sent, actual = transfer(prefill, decode, first)

    details = sent["meta_info"].get("cached_tokens_details")
    assert details is not None and details["host"] > 0, sent["meta_info"]
    assert actual["output_ids"] == expected


def test_remote_prefill_uses_decode_radix_cache_for_generated_prefix(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A decode server reuses its locally generated prefix beyond pages sent by prefill."""
    from sglang.srt.utils.network import get_free_port
    from transformers import AutoTokenizer

    backend = "mooncake"
    common = [*MODEL.get("serve", []), "--context-length", "512"]
    env = {
        "MC_FORCE_TCP": "1",
        "SGLANG_DISAGG_STAGING_BUFFER": "1",
        "SGLANG_DISAGG_STAGING_POOL_SIZE_MB": "32",
    }
    bootstrap = get_free_port()
    tokenizer = AutoTokenizer.from_pretrained(MODEL["id"], revision=MODEL["revision"])
    first = tokenizer.encode(PROMPT, add_special_tokens=False)

    def row(flags: list[str]) -> dict[str, object]:
        return MODEL | {"flags": flags, "env": env}

    prefill_flags = [
        *common,
        "--chunked-prefill-size",
        "128",
        "--disaggregation-mode",
        "prefill",
        "--disaggregation-transfer-backend",
        backend,
        "--disaggregation-bootstrap-port",
        str(bootstrap),
    ]
    decode_flags = [
        *common,
        "--disaggregation-decode-enable-radix-cache",
        "--disaggregation-mode",
        "decode",
        "--disaggregation-transfer-backend",
        backend,
    ]

    def transfer(prefill, decode, ids: list[int], max_new_tokens: int):
        request = {
            "input_ids": ids,
            "sampling_params": {"temperature": 0, "max_new_tokens": max_new_tokens},
            "bootstrap_host": "127.0.0.1",
            "bootstrap_port": bootstrap,
            "bootstrap_room": uuid4().int & ((1 << 62) - 1),
        }
        with ThreadPoolExecutor(2) as clients:
            sent = clients.submit(prefill, "/generate", request)
            received = clients.submit(decode, "/generate", request)
            with sent.result() as response:
                sent_result = json.load(response)
            with received.result() as response:
                return sent_result, json.load(response)

    with Chips().serve(tmp_path_factory, row(common)) as local:
        with local(
            "/generate",
            {"input_ids": first, "sampling_params": {"temperature": 0, "max_new_tokens": 48}},
        ) as response:
            answer_ids = json.load(response)["output_ids"]
        later = first + answer_ids + tokenizer.encode(" Name one more.", add_special_tokens=False)
        with local("/generate", {"input_ids": later, "sampling_params": SAMPLING}) as response:
            expected = json.load(response)["output_ids"]

    with (
        Chips().serve(tmp_path_factory, row(prefill_flags)) as prefill,
        Chips().serve(tmp_path_factory, row(decode_flags)) as decode,
    ):
        _ = transfer(prefill, decode, first, 48)
        sent, continued = transfer(prefill, decode, later, 16)

    assert continued["meta_info"]["cached_tokens"] > sent["meta_info"]["cached_tokens"]
    assert continued["output_ids"] == expected


@pytest.mark.feature("Speculative decoding (ngram, suffix, draft model)")
@pytest.mark.parametrize("backend", ["nixl", "mooncake"])
def test_standalone_draft_decodes_remote_prefill(
    backend: str, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """A local standalone draft can decode a cache received through either transport."""
    from sglang.srt.utils.network import get_free_port

    common = [*MODEL.get("serve", []), "--context-length", "512"]
    env = {
        "SGLANG_DISAGG_STAGING_BUFFER": "1",
        "SGLANG_DISAGG_STAGING_POOL_SIZE_MB": "32",
    }
    if backend == "mooncake":
        env["MC_FORCE_TCP"] = "1"
    bootstrap = get_free_port()
    speculative = [
        "--speculative-algorithm",
        "STANDALONE",
        "--speculative-draft-model-path",
        MODEL["id"],
    ]

    def row(flags: list[str]) -> dict[str, object]:
        return MODEL | {"flags": flags, "env": env}

    local_body = {
        "text": PROMPT,
        "sampling_params": {"temperature": 0, "max_new_tokens": 64},
    }
    with Chips().serve(tmp_path_factory, row(common)) as local:
        with local("/generate", local_body, timeout=300) as response:
            expected = json.load(response)["output_ids"]

    prefill_flags = [
        *common,
        *speculative,
        "--disaggregation-mode",
        "prefill",
        "--disaggregation-transfer-backend",
        backend,
        "--disaggregation-bootstrap-port",
        str(bootstrap),
    ]
    decode_flags = [
        *common,
        *speculative,
        "--disaggregation-mode",
        "decode",
        "--disaggregation-transfer-backend",
        backend,
    ]
    request = local_body | {
        "bootstrap_host": "127.0.0.1",
        "bootstrap_port": bootstrap,
        "bootstrap_room": uuid4().int & ((1 << 62) - 1),
    }
    with (
        Chips().serve(tmp_path_factory, row(prefill_flags)) as prefill,
        Chips().serve(tmp_path_factory, row(decode_flags)) as decode,
        ThreadPoolExecutor(2) as clients,
    ):
        sent = clients.submit(prefill, "/generate", request, 300)
        received = clients.submit(decode, "/generate", request, 300)
        with sent.result() as response:
            _ = json.load(response)
        with received.result() as response:
            actual = json.load(response)["output_ids"]

    assert actual == expected
