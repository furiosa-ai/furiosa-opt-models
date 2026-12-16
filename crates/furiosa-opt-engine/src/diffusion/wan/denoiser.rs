//! Request-local conditioning and four-chip transformer submission.

use crate::{forward_four, residency::Completion};
use furiosa_opt_models::models::diffusion::wan::{
    LAYERS, Transformer,
    attention::{Prompt, PromptPack, Rows, Video},
    block::Condition,
    sampling::Latent,
    stages::{HeadRows, Timestep},
    text::{TokenIds, UMT5EncoderModel},
};
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_std::{prelude::*, runtime::launch};
use std::io;

/// One set of prompt K/V for the entire schedule.
pub(super) struct Branch(Vec<Prompt>);

impl Branch {
    pub(super) async fn prepare(
        device: &mut Device,
        text: &UMT5EncoderModel,
        weights: &Transformer,
        pack: &PromptPack,
        ids: TokenIds<'_>,
    ) -> io::Result<Self> {
        let encoded = super::text::encode(device, text, ids).await?;
        let rows = device
            .launch(
                forward_four,
                (&weights.stages.conditioning, (), &mut (), &encoded),
            )
            .await
            .map_err(io::Error::other)?;
        let mut cache = Vec::with_capacity(LAYERS);
        for block in &weights.blocks {
            let kv = device
                .launch(forward_four, (block, (), &mut (), (&rows, pack)))
                .await
                .map_err(io::Error::other)?;
            cache.push(kv);
        }
        Ok(Self(cache))
    }
}

/// Both CFG branches share the video geometry and two rotating hidden buffers.
/// Only the compact first prediction survives the second branch.
pub(super) struct Denoiser<R: AxisName> {
    video: Video<R>,
    positive: Branch,
    negative: Branch,
    hidden: [HbmBuffer; 2],
}

impl<R: AxisName> Denoiser<R> {
    pub(super) fn new(
        device: &Device,
        video: Video<R>,
        positive: Branch,
        negative: Branch,
    ) -> io::Result<Self> {
        let reserve = || {
            Rows::<R>::alloc(device)
                .map(HbmTensor::into_buffer)
                .map_err(io::Error::other)
        };
        Ok(Self {
            video,
            positive,
            negative,
            hidden: [reserve()?, reserve()?],
        })
    }

    pub(super) async fn predict(
        &mut self,
        device: &mut Device,
        weights: &Transformer,
        timestep: &Timestep,
        latent: &Latent<R>,
    ) -> io::Result<(HeadRows<R>, HeadRows<R>)> {
        let patches = device
            .launch(forward_four, (&weights.stages.patch, (), &mut (), latent))
            .await
            .map_err(io::Error::other)?;
        let positive = self
            .branch(device, weights, timestep, &self.positive, &patches)
            .await?;
        let negative = self
            .branch(device, weights, timestep, &self.negative, &patches)
            .await?;
        Ok((positive, negative))
    }

    async fn branch(
        &self,
        device: &mut Device,
        weights: &Transformer,
        timestep: &Timestep,
        prompt: &Branch,
        patches: &Rows<R>,
    ) -> io::Result<HeadRows<R>> {
        let mut flight = Flight(Vec::with_capacity(LAYERS));
        for (index, block) in weights.blocks.iter().enumerate() {
            // Device launches run in order. Each block reads the previous slot
            // and replaces the result two launches back, after its last reader.
            let previous: Rows<R>;
            let input = if index == 0 {
                patches
            } else {
                previous = alias(&self.hidden[(index - 1) % 2], ..)?;
                &previous
            };
            let mut output: Rows<R> = alias(&self.hidden[index % 2], ..)?;
            let condition = Condition {
                video: &self.video,
                prompt: &prompt.0[index],
                timestep,
            };
            let submitted = launch(
                forward_four,
                (&mut *device, block, condition, &mut (), input),
            )
            .output(&mut output)
            .submit()
            .accepted()
            .map_err(io::Error::other)?;
            flight.0.push(Completion::new(submitted));
        }
        for work in &flight.0 {
            work.ended().await.map_err(io::Error::other)?;
        }
        let output: Rows<R> = alias(&self.hidden[(LAYERS - 1) % 2], ..)?;
        device
            .launch(
                forward_four,
                (&weights.stages.head, (), &mut (), (timestep, &output)),
            )
            .await
            .map_err(io::Error::other)
    }
}

/// Retire every accepted launch on cancellation or error before slot reuse.
struct Flight(Vec<Completion>);

impl Drop for Flight {
    fn drop(&mut self) {
        for work in &self.0 {
            let _ = work.wait();
        }
    }
}
