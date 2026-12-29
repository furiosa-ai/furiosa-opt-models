//! The placed components of one pipeline; each request's state is owned by its caller.

use super::request::{HostRequest, Request};
use super::{
    AudioRows, HostWeights, Inputs, JointRows, KeySpans, TextRows, VideoRows, audio, condition,
    denoiser, request, text, video, weights,
};
use crate::Error;
use crate::checkpoint::View;
use crate::checkpoint::transfer::{download, overwrite, replace, upload};
use crate::tensor::{Dtype, Tensor, device};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    audio as model_audio,
    denoiser::Denoiser,
    embeddings::Condition,
    packing::{Capacity, Packing},
    request::Envelope,
    video as model_video,
};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

/// Loaded denoiser and decoder weights beside the partly streamed encoder.
pub(super) struct Components {
    pub(super) denoiser: Denoiser<Dram>,
    pub(super) video: video::Decoder,
    pub(super) audio: audio::Decoder,
    encoder: text::Encoder,
    inputs: Inputs,
}

impl Components {
    /// Uploads host weights to `device`, primes entries, and gives the text encoder's resident
    /// layers the memory that calls leave.
    pub(super) fn place(host: HostWeights, device: &mut Device) -> Result<Self, Error> {
        Envelope::<JointRows, KeySpans>::new(Capacity::default())?
            .check_maximum::<TextRows, AudioRows, VideoRows>()?;
        let HostWeights {
            inputs,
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
        // One component runs at a time, beside the request kept for the next step.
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
            inputs,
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

    /// Conditions one checked packing on device-resident BF16 prompt rows without uploading them
    /// again.
    pub(super) async fn prepare(
        &self,
        device: &mut Device,
        packing: Packing,
        positions: &[[f64; 3]],
        condition: &Tensor<device::Dram>,
    ) -> Result<Arc<Request>, Error> {
        let envelope = Envelope::new(Capacity::default())?;
        let theta = self.inputs.rope_theta;
        let host = HostRequest::new(&envelope, packing, positions, theta)?;
        let inputs = request::upload(host, device).await?;
        let text = condition::refine(&self.denoiser, device, packing, condition).await?;
        Ok(Arc::new(Request {
            packing,
            inputs,
            text,
        }))
    }

    /// Parses a partial weight update against this pipeline's component prefixes before any write.
    pub(super) fn parse_delta(&self, updates: View<'_>) -> Result<weights::Delta, Error> {
        weights::Delta::from_inputs(updates, &self.inputs)
    }

    /// Builds a new placed component set from `delta`, aliasing every unchanged leaf zero-copy.
    pub(super) fn replace(
        &self,
        device: &mut Device,
        delta: &weights::Delta,
    ) -> Result<Self, Error> {
        Ok(Self {
            denoiser: replace::<Denoiser>(&self.denoiser, &delta.denoiser, device)?,
            video: self.video.replace(&delta.video, device)?,
            audio: self.audio.replace(&delta.audio, device)?,
            encoder: self.encoder.replace(&delta.text, device)?,
            inputs: self.inputs.clone(),
        })
    }

    /// Writes `delta` into the loaded weights in place.
    pub(super) fn overwrite(
        &mut self,
        device: &mut Device,
        delta: &weights::Delta,
    ) -> Result<(), Error> {
        overwrite::<Denoiser>(&mut self.denoiser, &delta.denoiser, device)?;
        self.video.overwrite(&delta.video, device)?;
        self.audio.overwrite(&delta.audio, device)?;
        self.encoder.overwrite(&delta.text, device)
    }

    /// Downloads every component's weights into the host form they were placed from.
    pub(super) fn to_host(&self, device: &mut Device) -> Result<HostWeights, Error> {
        Ok(HostWeights {
            inputs: self.inputs.clone(),
            denoiser: download::<Denoiser>(&self.denoiser, device)?,
            video: self.video.to_host(device)?,
            audio: self.audio.to_host(device)?,
            text: self.encoder.to_host(device)?,
        })
    }
}
