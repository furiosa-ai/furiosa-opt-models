"""Check a generated media file against the streams its inventory entry states."""

from __future__ import annotations

from pathlib import Path

from tests.integrations.inventory import Media


def check(path: Path, expected: Media) -> None:
    """Read container metadata, without decoding frames or introducing a numerical oracle."""
    import av

    assert path.is_file() and path.stat().st_size > 0
    with av.open(str(path)) as media:
        assert len(media.streams.video) == 1 and len(media.streams.audio) == 1
        video, audio = media.streams.video[0], media.streams.audio[0]
        shape = expected["height"], expected["width"], expected["frames"]
        assert (video.height, video.width, video.frames) == shape
        assert video.average_rate == expected["fps"]
        assert audio.sample_rate == expected["sample_rate"]
        assert audio.channels == expected["channels"]
        assert audio.duration is not None and audio.time_base is not None
        assert audio.duration * audio.time_base * audio.sample_rate == expected["samples"]
