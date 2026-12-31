import asyncio

from furiosa_opt_serve_ray.lifecycle import mark_prefill_completed_on_first_output


class _Publisher:
    def __init__(self):
        self.completed = []

    async def mark_prefill_completed(self, selection_id):
        self.completed.append(selection_id)


def test_prefill_completion_tracks_first_generated_token_across_sse_chunks():
    async def source():
        yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        yield b'data: {"choices":[{"delta":{"content":"Hel'
        yield b'lo"}}]}\n\n'
        yield b'data: {"choices":[{"delta":{"content":"!"}}]}\n\n'
        yield b"data: [DONE]\n\n"

    async def collect():
        publisher = _Publisher()
        chunks = [
            chunk
            async for chunk in mark_prefill_completed_on_first_output(
                source(), publisher, "request-1"
            )
        ]
        assert chunks == [
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"Hel',
            b'lo"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"!"}}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        assert publisher.completed == ["request-1"]

    asyncio.run(collect())
