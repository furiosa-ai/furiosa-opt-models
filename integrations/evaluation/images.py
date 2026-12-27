"""Drive an OpenAI-compatible image endpoint at fixed concurrencies.

vLLM-Omni and SGLang Diffusion both serve `/v1/images/generations`, so one client measures both.
It writes the rows `serving` reads, laid out as vLLM's sweep lays out its own:

    python -m integrations.evaluation.images --model <checkpoint> --size 1024x1024 --steps 28 \\
        --widths 1 --output sweep/<checkpoint>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Final

from integrations.evaluation.serving import summarize

PROMPT: Final = "A red fox resting in a snowy birch forest at dawn, photograph"


def generate(url: str, body: dict[str, object], timeout: float) -> None:
    """Request one image.

    Raises:
        ValueError: The answer holds no image.
        urllib.error.URLError: The server refuses the request or does not answer.
    """
    request = urllib.request.Request(
        f"{url}/v1/images/generations",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        images = json.load(response).get("data") or []
    if not any(image.get("b64_json") or image.get("url") for image in images):
        raise ValueError("the server returned no image")


def drive(request: Callable[[int], None], width: int, count: int) -> dict[str, Any]:
    """Issue `count` requests, `width` at a time; a failed one raises, as its latency means
    nothing."""

    def timed(index: int) -> tuple[float, float]:
        start = time.perf_counter()
        request(index)
        return start, time.perf_counter() - start

    with ThreadPoolExecutor(width) as pool:
        spans = list(pool.map(timed, range(count)))
    starts, latency = [s for s, _ in spans], [t for _, t in spans]
    duration = max(s + t for s, t in spans) - min(starts)
    return {
        "max_concurrency": width,
        "num_prompts": count,
        "completed": count,
        "duration": duration,
        "request_throughput": count / duration,
        "start_times": starts,
        "latencies": latency,
        **summarize(latency),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m integrations.evaluation.images")
    _ = parser.add_argument("--url", default="http://127.0.0.1:8000")
    _ = parser.add_argument("--model", required=True)
    _ = parser.add_argument("--size", default="1024x1024")
    _ = parser.add_argument("--steps", type=int, required=True)
    _ = parser.add_argument("--widths", type=int, nargs="+", default=[1])
    _ = parser.add_argument("--requests", type=int, default=4, help="least requests a width")
    _ = parser.add_argument("--timeout", type=float, default=600.0)
    _ = parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    def request(index: int) -> None:
        body: dict[str, object] = {
            "model": args.model,
            "prompt": PROMPT,
            "size": args.size,
            "num_inference_steps": args.steps,
            "seed": index,
            "n": 1,
            "response_format": "b64_json",
        }
        generate(args.url, body, args.timeout)

    for width in args.widths:
        _ = drive(request, width, width)  # Warm-up.
        row = drive(request, width, max(args.requests, 2 * width))
        directory = args.output / f"{args.size}-{args.steps}" / f"width={width}"
        directory.mkdir(parents=True, exist_ok=True)
        _ = (directory / "summary.json").write_text(json.dumps([row], indent=1))
        print(f"{width} concurrent: {row['median_e2el_ms']:.0f} ms an image")
    return 0


if __name__ == "__main__":
    sys.exit(main())
