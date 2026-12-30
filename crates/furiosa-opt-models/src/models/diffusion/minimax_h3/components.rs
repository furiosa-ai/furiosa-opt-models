//! The placed components of one pipeline; each request's state is owned by its caller.

use super::packing::Packing;
use super::parameters::{self, HostParameters};
use super::request::{self, Prompt, Request};
use super::{audio, condition, denoiser, text, video};
use crate::Error;
use crate::checkpoint::tree::{download, overwrite, replace, upload};
use crate::tensor::{Dtype, Tensor, device};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    audio as model_audio, denoiser::Denoiser, embeddings::Condition, video as model_video,
};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;

/// Loaded denoiser and decoder weights beside the partly streamed encoder.
pub(super) struct Components {
    pub(super) denoiser: Denoiser<Dram>,
    pub(super) video: video::Decoder,
    pub(super) audio: audio::Decoder,
    encoder: text::Encoder,
    /// The denoiser's rotary base.
    rope_theta: f32,
}

impl Components {
    /// Uploads host weights to `device`, primes entries, and gives the text encoder's resident
    /// layers the memory that calls leave.
    pub(super) fn place(
        host: HostParameters,
        rope_theta: f32,
        device: &mut Device,
    ) -> Result<Self, Error> {
        request::longest()?;
        let HostParameters {
            denoiser: host_denoiser,
            video: host_video,
            audio: host_audio,
            text,
        } = host;
        let denoiser = upload::<Denoiser>(&host_denoiser, device)?;
        drop(host_denoiser);
        let video = upload::<model_video::Decoder>(&host_video, device)?;
        drop(host_video);
        let audio = upload::<model_audio::Decoder>(&host_audio, device)?;
        drop(host_audio);
        condition::prime(device)?;
        denoiser::prime(device)?;
        let video = video::Decoder::new(video, device)?;
        let audio = audio::Decoder::new(audio, device)?;
        // One component runs at a time, beside the metadata of one request.
        let stage = condition::workspace_bytes(device, &denoiser)
            .max(denoiser::workspace_bytes(device))
            .max(video::Decoder::workspace_bytes(device))
            .max(audio::Decoder::workspace_bytes(device));
        let encoder = text::Encoder::place(text, device, Request::bytes(device), stage)?;
        Ok(Self {
            denoiser,
            video,
            audio,
            encoder,
            rope_theta,
        })
    }

    /// Encodes formatted prompt tokens into a `[tokens, Condition::SIZE]` BF16 device tensor.
    pub(super) async fn encode(
        &self,
        device: &mut Device,
        tokens: &[i32],
    ) -> Result<Tensor<device::Dram>, Error> {
        let buffer = self.encoder.encode(device, tokens).await?;
        Tensor::<device::Dram>::new(
            device,
            buffer,
            vec![tokens.len(), Condition::SIZE],
            Dtype::Bf16,
        )
    }

    /// Packs `condition`, the encoded rows of one checked packing, for the denoiser's steps.
    pub(super) fn pack(
        &self,
        packing: Packing,
        positions: &[[f64; 3]],
        condition: Tensor,
    ) -> Result<Prompt, Error> {
        Prompt::new(packing, positions, self.rope_theta, condition)
    }

    /// Builds a new placed component set from `delta`, aliasing every unchanged leaf zero-copy.
    pub(super) fn replace(
        &self,
        delta: &parameters::Delta,
        device: &mut Device,
    ) -> Result<Self, Error> {
        Ok(Self {
            denoiser: replace::<Denoiser>(&self.denoiser, &delta.denoiser, device)?,
            video: self.video.replace(&delta.video, device)?,
            audio: self.audio.replace(&delta.audio, device)?,
            encoder: self.encoder.replace(&delta.text, device)?,
            rope_theta: self.rope_theta,
        })
    }

    /// Writes `delta` into the loaded weights in place.
    pub(super) fn overwrite(
        &mut self,
        delta: &parameters::Delta,
        device: &mut Device,
    ) -> Result<(), Error> {
        overwrite::<Denoiser>(&mut self.denoiser, &delta.denoiser, device)?;
        self.video.overwrite(&delta.video, device)?;
        self.audio.overwrite(&delta.audio, device)?;
        self.encoder.overwrite(&delta.text, device)
    }

    /// Downloads every component's weights into the host form they were placed from.
    pub(super) fn to_host(&self, device: &mut Device) -> Result<HostParameters, Error> {
        Ok(HostParameters {
            denoiser: download::<Denoiser>(&self.denoiser, device)?,
            video: self.video.to_host(device)?,
            audio: self.audio.to_host(device)?,
            text: self.encoder.to_host(device)?,
        })
    }
}
