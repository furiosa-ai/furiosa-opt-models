"""vLLM's NIXL connector continues a prompt prefilled on another RNGD server."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPResponse
from uuid import uuid4

import pytest
from integrations.conftest import INVENTORY
from integrations.vllm_test_support import post, serve
from typing_extensions import TypedDict
from vllm.entrypoints.openai.completion.protocol import CompletionRequest, CompletionResponse
from vllm.utils.network_utils import get_open_port

pytestmark = pytest.mark.feature("Disaggregated prefill (NIXL, Mooncake TCP)")

MODEL = "Qwen/Qwen3-0.6B"
PROMPT = " ".join(f"Item {index} names one detail in this long prompt." for index in range(32))
PROMPT_AFTER_WAKE = PROMPT + " Add one final sentence after both servers wake."
ANSWER_TOKENS = 16
FILLER = f"Run {uuid4()}. " + " ".join(
    f"Line {index} names one detail about a plant." for index in range(30)
)


class Routed(TypedDict):
    request_id: str
    kv_transfer_params: dict[str, object]


def complete(
    url: str,
    tokens: int,
    routed: Routed | None = None,
    *,
    prompt: str = PROMPT,
    headers: Mapping[str, str] | None = None,
) -> CompletionResponse:
    request: dict[str, object] = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": tokens,
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
    }
    if routed is not None:
        request |= routed
    return post(
        url + "/v1/completions",
        CompletionRequest.model_validate(request),
        CompletionResponse,
        headers=headers,
    )


def output_ids(response: CompletionResponse) -> list[int]:
    result = response.choices[0].token_ids
    assert result is not None
    return result


def metric(url: str, name: str) -> float:
    response: HTTPResponse = urllib.request.urlopen(f"{url}/metrics", timeout=30)
    with response:
        lines = response.read().decode().splitlines()
    return sum(
        float(line.rsplit(" ", 1)[1])
        for line in lines
        if line.startswith((f"{name} ", f"{name}{{"))
    )


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("backend", "connector", "data_parallel_size"),
    [
        ("nixl", "NixlConnector", 1),
        ("nixl-push", "NixlPushConnector", 1),
        ("mooncake", "MooncakeConnector", 1),
        ("nixl-dp2", "NixlConnector", 2),
    ],
)
def test_remote_prefill_matches_local_decode(
    backend: str, connector: str, data_parallel_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = INVENTORY.revisions[MODEL]
    common = [
        MODEL,
        "--revision",
        model,
        "--max-model-len",
        "512",
        "--enable-sleep-mode",
    ]
    if data_parallel_size > 1:
        common += ["--data-parallel-size", str(data_parallel_size)]
    headers = {"X-data-parallel-rank": "0"} if data_parallel_size > 1 else None
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "1")
    with serve(common) as local:
        expected = {
            prompt: output_ids(complete(local, ANSWER_TOKENS, prompt=prompt))
            for prompt in (PROMPT, PROMPT_AFTER_WAKE)
        }

    bootstrap = get_open_port()

    def connected(role: str):
        if backend.startswith("nixl"):
            monkeypatch.setenv("VLLM_NIXL_SIDE_CHANNEL_HOST", "127.0.0.1")
            monkeypatch.setenv("VLLM_NIXL_SIDE_CHANNEL_PORT", str(get_open_port()))
            transfer = {
                "kv_connector": connector,
                "kv_role": role,
                "kv_buffer_device": "cpu",
                "kv_connector_extra_config": {"staging_buffer_size_mb": 64},
            }
        else:
            monkeypatch.setenv("MC_FORCE_TCP", "1")
            monkeypatch.setenv("VLLM_MOONCAKE_BOOTSTRAP_PORT", str(bootstrap))
            transfer = {
                "kv_connector": "MooncakeConnector",
                "kv_role": role,
                "engine_id": "prefill" if role == "kv_producer" else "decode",
                "kv_connector_extra_config": {
                    "mooncake_protocol": "tcp",
                    "staging_buffer_size_mb": 64,
                },
            }
        return serve([*common, "--kv-transfer-config", json.dumps(transfer)])

    with connected("kv_producer") as prefill, connected("kv_consumer") as decode:

        def transfer(prompt: str) -> None:
            transfer_id = f"furiosa-opt-{backend}-{uuid4()}"
            prefill_request: Routed = {
                "request_id": transfer_id,
                "kv_transfer_params": {
                    "do_remote_decode": True,
                    "do_remote_prefill": False,
                    "transfer_id": transfer_id,
                },
            }
            decode_params: dict[str, object]
            if not backend.startswith("nixl"):
                decode_params = {
                    "do_remote_prefill": True,
                    "remote_engine_id": "prefill",
                    "remote_bootstrap_addr": f"http://127.0.0.1:{bootstrap}",
                    "transfer_id": transfer_id,
                }
            else:
                decode_params = {}

            with ThreadPoolExecutor(2) as clients:
                sent = clients.submit(
                    complete,
                    prefill,
                    1,
                    prefill_request,
                    prompt=prompt,
                    headers=headers,
                )
                if backend.startswith("nixl"):
                    prefill_response = sent.result()
                    assert prefill_response.kv_transfer_params is not None
                    decode_params = dict(prefill_response.kv_transfer_params)
                received = clients.submit(
                    complete,
                    decode,
                    ANSWER_TOKENS,
                    {"request_id": transfer_id, "kv_transfer_params": decode_params},
                    prompt=prompt,
                    headers=headers,
                )
                _ = sent.result()
                actual = output_ids(received.result())
            assert actual == expected[prompt]

        transfer(PROMPT)

        def sleep_and_wake(url: str) -> None:
            for path in ("/sleep?level=1", "/wake_up"):
                response = urllib.request.urlopen(
                    urllib.request.Request(url + path, method="POST"), timeout=300
                )
                with response:
                    assert response.status == 200

        sleep_and_wake(prefill)
        sleep_and_wake(decode)
        transfer(PROMPT_AFTER_WAKE)


@pytest.mark.feature("KV cache offloading")
@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize("offloading_first", [False, True], ids=["remote-first", "offloader-first"])
def test_offloader_reloads_a_remote_prefill_page(
    offloading_first: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offloading and NIXL retain an imported page across sleep/wake in either child order."""
    model = INVENTORY.revisions[MODEL]
    common = [
        MODEL,
        "--revision",
        model,
        "--max-model-len",
        "512",
        "--num-gpu-blocks-override",
        "34",
    ]
    nixl = {
        "kv_connector": "NixlConnector",
        "kv_buffer_device": "cpu",
        "kv_connector_extra_config": {"staging_buffer_size_mb": 64},
    }
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "1")

    with serve(common) as local:
        expected = output_ids(complete(local, ANSWER_TOKENS))

    def connected(role: str, *, offload: bool = False, offloading_first: bool = False):
        monkeypatch.setenv("VLLM_NIXL_SIDE_CHANNEL_HOST", "127.0.0.1")
        monkeypatch.setenv("VLLM_NIXL_SIDE_CHANNEL_PORT", str(get_open_port()))
        arguments = [*common]
        config = nixl | {"kv_role": role}
        if offload and offloading_first:
            from furiosa_opt_vllm.decoder.offloading import CONNECTOR, CONNECTOR_MODULE

            config = {
                "kv_connector": "MultiConnector",
                "kv_role": role,
                "kv_connector_extra_config": {
                    "connectors": [
                        {
                            "kv_connector": CONNECTOR,
                            "kv_connector_module_path": CONNECTOR_MODULE,
                            "kv_role": "kv_both",
                            "kv_connector_extra_config": {"cpu_bytes_to_use": 1 << 30},
                        },
                        config
                        | {"kv_connector_module_path": "furiosa_opt_vllm.disaggregation.nixl"},
                    ]
                },
            }
        elif offload:
            arguments += ["--kv-offloading-size", "1", "--kv-offloading-backend", "native"]
        if offload:
            arguments += ["--enable-sleep-mode"]
        arguments += ["--kv-transfer-config", json.dumps(config)]
        return serve(arguments)

    with (
        connected("kv_producer") as prefill,
        connected("kv_consumer", offload=True, offloading_first=offloading_first) as decode,
    ):
        request_id = f"furiosa-opt-offload-{uuid4()}"
        prefill_request: Routed = {
            "request_id": request_id,
            "kv_transfer_params": {"do_remote_decode": True, "do_remote_prefill": False},
        }
        sent = complete(prefill, 1, prefill_request)
        assert sent.kv_transfer_params is not None
        routed: Routed = {
            "request_id": request_id,
            "kv_transfer_params": dict(sent.kv_transfer_params),
        }
        assert output_ids(complete(decode, ANSWER_TOKENS, routed)) == expected

        for path in ("/sleep?level=1", "/wake_up"):
            response: HTTPResponse = urllib.request.urlopen(
                urllib.request.Request(decode + path, method="POST"), timeout=300
            )
            with response:
                assert response.status == 200

        filler = CompletionRequest.model_validate(
            {"model": MODEL, "prompt": FILLER, "max_tokens": 1, "temperature": 0}
        )
        _ = post(f"{decode}/v1/completions", filler, CompletionResponse)
        loaded_before_reload = metric(decode, "vllm:kv_offload_load_bytes_total")
        reloaded = output_ids(complete(decode, ANSWER_TOKENS))
        stored = metric(decode, "vllm:kv_offload_store_bytes_total")
        loaded = metric(decode, "vllm:kv_offload_load_bytes_total")

    assert reloaded == expected
    assert stored > 0
    assert loaded > loaded_before_reload, "re-request did not reload the remote-prefilled KV pages"
