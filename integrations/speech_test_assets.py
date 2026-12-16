"""Pinned local inputs shared by serving integration tests for speech checkpoints."""

from __future__ import annotations

import hashlib
from pathlib import Path

from integrations.conftest import INVENTORY


def qwen3_asr_clip() -> tuple[bytes, str]:
    """Resolve and verify the LibriSpeech clip and transcript pinned for Qwen3-ASR tests."""
    checkpoint = "bezzam/audio_samples"
    entry = INVENTORY.test_checkpoint(checkpoint)
    files = entry.get("download", [])
    if len(files) != 1:
        raise RuntimeError(f"{checkpoint} must pin one ASR test WAV, got {files}")
    path = Path(INVENTORY.test_snapshot(checkpoint)) / files[0]
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    expected = entry.get("sha256")
    if expected is None or actual != expected:
        raise RuntimeError(f"{path} SHA-256 is {actual}, expected {expected}")
    transcript = entry.get("expected_text")
    if not transcript:
        raise RuntimeError(f"{checkpoint} does not pin its expected ASR transcript")
    return payload, transcript


def assert_transcript(actual: str, expected: str) -> None:
    """Require the complete pinned transcript while ignoring punctuation and casing."""

    def normalize(text: str) -> str:
        return "".join(character for character in text.casefold() if character.isalnum())

    want = normalize(expected)
    got = normalize(actual)
    if not want or want not in got:
        raise AssertionError(f"transcript {actual!r} does not contain pinned text {expected!r}")
