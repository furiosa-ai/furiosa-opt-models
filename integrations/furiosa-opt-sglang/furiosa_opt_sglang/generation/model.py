"""Bind a loaded text model to the framework's generation and pooling routes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from sglang.srt.layers.pooler import Pooler
    from sglang.srt.managers.schedule_batch import MultimodalDataItem

    from furiosa_opt_sglang.cache import Cache
    from furiosa_opt_sglang.decoder import Decoder
    from furiosa_opt_sglang.encoder import EncoderModel


@dataclass(frozen=True, slots=True, eq=False)
class Model:
    """A decoder, the framework's pooler of its rows and the cache storage the runner lends it."""

    core: Decoder
    pooler: Pooler
    cache: Cache | None = None
    encoder: EncoderModel | None = field(default=None, init=False, repr=False)

    def encode_media(self, item: object, modality: str) -> object:
        """Encode local media once; EPD's already supplied rows bypass this path."""
        from furiosa_opt_sglang.encoder import EncoderModel

        encoder = self.encoder
        if encoder is None:
            encoder = EncoderModel.for_decoder(self.core)
            object.__setattr__(self, "encoder", encoder)
        items = [cast("MultimodalDataItem", item)]
        match modality:
            case "image":
                return encoder.get_image_feature(items)
            case "video":
                return encoder.get_video_feature(items)
            case "audio":
                return encoder.get_audio_feature(items)
            case _:
                raise NotImplementedError(f"Gemma 4 consumes no {modality} encoder rows")
