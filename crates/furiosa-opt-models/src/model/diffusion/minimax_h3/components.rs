//! The placed components of one pipeline; each request's state is owned by its caller.

use super::{
    audio, condition, condition::Conditioner, denoiser, memory, request, text, video, weights,
};
use crate::Error;
use crate::checkpoint::config::kinds::minimax_h3::Inputs;
use crate::checkpoint::{View, download, overwrite, replace};
use crate::tensor::{Dtype, Tensor, device};
use crate::work::block_on;
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::{Chips, Condition, Width};
use furiosa_opt_kernels::models::diffusion::minimax_h3::packing::{Capacity, Packing};
use furiosa_opt_kernels::models::diffusion::minimax_h3::request::Envelope;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    audio as model_audio, denoiser as model_denoiser, video as model_video,
};
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

/// HBM denoiser and decoder weights beside the partly streamed encoder.
pub(super) struct Components<const N: usize, R, K, T: AxisName, A, V> {
    inputs: Inputs,
    envelope: Envelope<R, K>,
    encoder: text::Encoder,
    denoiser_weights: model_denoiser::Denoiser<Hbm>,
    conditioner: Conditioner<N, T>,
    denoiser: denoiser::Denoiser<R, K, T, A, V>,
    video: video::Decoder,
    audio: audio::Decoder,
}

impl<
    const N: usize,
    R: AxisName + Send + Sync,
    K: AxisName + Send + Sync,
    T: AxisName + Send + Sync,
    A: AxisName + Send + Sync,
    V: AxisName + Send + Sync,
> Components<N, R, K, T, A, V>
{
    /// Uploads prepared weights to `device`, primes entries, measures call workspaces, and sizes
    /// the text encoder prefix.
    pub(super) fn from_prepared<X: weights::Placeable>(
        prepared: weights::Prepared<X>,
        device: &mut Device,
        limits: text::Limits,
    ) -> Result<Self, Error> {
        if prepared.text.capacity() != N {
            return Err(Error::InvalidInput(
                "prepared encoder capacity differs from the compiled pipeline".into(),
            ));
        }
        let capacity = Capacity::new(N)?;
        let envelope = Envelope::<R, K>::new(capacity)?;
        let maximum = envelope.check_maximum::<T, A, V>()?;
        let weights::Prepared {
            inputs,
            denoiser: host_denoiser,
            video: host_video,
            audio: host_audio,
            text,
        } = prepared;
        let denoiser_weights = X::place::<model_denoiser::Denoiser>(&host_denoiser, device)?;
        drop(host_denoiser);
        let video_weights = X::place::<model_video::Decoder>(&host_video, device)?;
        drop(host_video);
        let audio_weights = X::place::<model_audio::Decoder>(&host_audio, device)?;
        drop(host_audio);
        let conditioner = Conditioner::new(device)?;
        let denoiser = denoiser::Denoiser::new(device)?;
        let video = video::Decoder::new(video_weights, device)?;
        let audio = audio::Decoder::new(audio_weights, device)?;
        let reserved = {
            let prepared = request::Prepared::<R, K, T, A, V>::new(
                &envelope,
                maximum,
                &vec![[0.0; 3]; maximum.key_count()],
                inputs.transformer().rope_theta(),
            )?;
            let request = block_on(request::Request::upload(prepared, device))?;
            let rows = block_on(
                HostTensor::<bf16, m![{ Chips }, T, Width]>::zero()
                    .to_hbm(&mut device.pdma)
                    .into_future(),
            )
            .map_err(Error::device("pipeline"))?;
            Arc::new(denoiser::State::new(
                request,
                condition::Text {
                    packing: maximum,
                    rows,
                },
            )?)
        };
        let memory = memory::Budget {
            condition: conditioner.workspace_bytes(device)?,
            denoising: denoiser.workspace_bytes(device, &reserved)?,
            video: video.workspace_bytes(device)?,
            audio: audio.workspace_bytes(device)?,
        };
        let limits = text::Limits {
            beside: limits.beside.max(memory.call()),
            ..limits
        };
        let encoder = text::Encoder::from_prepared(text, device, limits)?;
        drop(reserved);
        Ok(Self {
            inputs,
            envelope,
            encoder,
            denoiser_weights,
            conditioner,
            denoiser,
            video,
            audio,
        })
    }

    pub(super) fn denoiser(&self) -> &denoiser::Denoiser<R, K, T, A, V> {
        &self.denoiser
    }

    pub(super) fn denoiser_weights(&self) -> &model_denoiser::Denoiser<Hbm> {
        &self.denoiser_weights
    }

    pub(super) fn video(&self) -> &video::Decoder {
        &self.video
    }

    pub(super) fn audio(&self) -> &audio::Decoder {
        &self.audio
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
    ) -> Result<Arc<denoiser::State<R, K, T, A, V>>, Error> {
        let prepared = request::Prepared::<R, K, T, A, V>::new(
            &self.envelope,
            packing,
            positions,
            self.inputs.transformer().rope_theta(),
        )?;
        let bytes = Condition::SIZE * size_of::<bf16>();
        let rows = (0..packing.text_tokens())
            .map(|row| {
                condition
                    .buffer()
                    .alias(row * bytes..(row + 1) * bytes)
                    .map_err(Error::device("pipeline"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let request = block_on(request::Request::upload(prepared, device))?;
        let text = self
            .conditioner
            .prepare(&self.denoiser_weights, device, packing, rows)
            .await?;
        Ok(Arc::new(denoiser::State::new(request, text)?))
    }

    /// Parses a partial weight update against this pipeline's component prefixes before touching HBM.
    pub(super) fn parse_delta(&self, updates: View<'_>) -> Result<weights::Delta, Error> {
        weights::Delta::from_inputs(updates, &self.inputs)
    }

    /// Builds a new placed component set from `delta`, aliasing every unchanged HBM leaf zero-copy.
    pub(super) fn replace(
        &self,
        device: &mut Device,
        delta: &weights::Delta,
    ) -> Result<Self, Error> {
        let envelope = Envelope::<R, K>::new(Capacity::new(N)?)?;
        let denoiser_weights =
            replace::<model_denoiser::Denoiser>(&self.denoiser_weights, &delta.denoiser, device)?;
        let video = self.video.replace(&delta.video, device)?;
        let audio = self.audio.replace(&delta.audio, device)?;
        let encoder = self.encoder.replace(&delta.text, device)?;
        Ok(Self {
            inputs: self.inputs.clone(),
            envelope,
            encoder,
            denoiser_weights,
            conditioner: self.conditioner,
            denoiser: self.denoiser,
            video,
            audio,
        })
    }

    /// Writes `delta` into existing HBM allocations in place.
    pub(super) fn overwrite(
        &mut self,
        device: &mut Device,
        delta: &weights::Delta,
    ) -> Result<(), Error> {
        overwrite::<model_denoiser::Denoiser>(&mut self.denoiser_weights, &delta.denoiser, device)?;
        self.video.overwrite(&delta.video, device)?;
        self.audio.overwrite(&delta.audio, device)?;
        self.encoder.overwrite(&delta.text, device)
    }

    /// Downloads every component's weights into the host form they were placed from.
    pub(super) fn to_host(&self, device: &mut Device) -> Result<weights::Prepared, Error> {
        Ok(weights::Prepared {
            inputs: self.inputs.clone(),
            denoiser: download::<model_denoiser::Denoiser>(&self.denoiser_weights, device)?,
            video: self.video.to_host(device)?,
            audio: self.audio.to_host(device)?,
            text: self.encoder.to_host(device)?,
        })
    }
}
