//! Request-local conditioning and four-chip transformer submission.

use super::experts::{Active, Expert, Loading};
use crate::{forward_four, residency::Completion};
use furiosa_opt_models::models::diffusion::wan::{
    denoiser::{
        LAYERS,
        attention::{Prompt, PromptPack, Rows, Video},
        block::Condition,
        stages::{HeadRows, PromptInput, Timestep},
    },
    sampling::Latent,
};
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_std::{prelude::*, runtime::launch};
use std::{io, sync::Arc};

/// The UMT5 outputs remain valid across experts. Their projections do not.
pub(super) struct Prompts {
    pub positive: PromptInput,
    pub negative: PromptInput,
    pub pack: PromptPack,
}

struct Phase {
    weights: Active,
    positive: Vec<Prompt>,
    negative: Vec<Prompt>,
}

impl Phase {
    async fn prepare(device: &mut Device, weights: Loading, prompts: &Prompts) -> io::Result<Self> {
        let weights = weights.ready().await?;
        let positive = Self::project(device, &weights, &prompts.pack, &prompts.positive).await?;
        let negative = Self::project(device, &weights, &prompts.pack, &prompts.negative).await?;
        Ok(Self {
            weights,
            positive,
            negative,
        })
    }

    async fn project(
        device: &mut Device,
        weights: &Active,
        pack: &PromptPack,
        encoded: &PromptInput,
    ) -> io::Result<Vec<Prompt>> {
        let (stages, blocks) = weights.parts();
        let rows = device
            .launch(forward_four, (&stages.conditioning, (), &mut (), encoded))
            .await
            .map_err(io::Error::other)?;
        let mut cache = Vec::with_capacity(LAYERS);
        for block in blocks {
            let kv = device
                .launch(forward_four, (block, (), &mut (), (&rows, pack)))
                .await
                .map_err(io::Error::other)?;
            cache.push(kv);
        }
        Ok(cache)
    }
}

/// Both CFG branches share the video geometry and two rotating hidden buffers.
/// Only the compact first prediction survives the second branch.
pub(super) struct Denoiser<R: AxisName> {
    video: Video<R>,
    phase: Option<Phase>,
    next: Option<(Arc<Expert>, Prompts)>,
    hidden: [HbmBuffer; 2],
}

impl<R: AxisName> Denoiser<R> {
    pub(super) async fn new(
        device: &mut Device,
        video: Video<R>,
        prompts: Prompts,
        first: Loading,
        low: Option<Arc<Expert>>,
    ) -> io::Result<Self> {
        let phase = Phase::prepare(device, first, &prompts).await?;
        let reserve = || {
            Rows::<R>::alloc(device)
                .map(HbmTensor::into_buffer)
                .map_err(io::Error::other)
        };
        Ok(Self {
            video,
            phase: Some(phase),
            next: low.map(|expert| (expert, prompts)),
            hidden: [reserve()?, reserve()?],
        })
    }

    pub(super) async fn predict(
        &mut self,
        device: &mut Device,
        low_noise: bool,
        timestep: &Timestep,
        latent: &Latent<R>,
    ) -> io::Result<(HeadRows<R>, HeadRows<R>)> {
        if low_noise && let Some((expert, prompts)) = &self.next {
            // Both branches of the preceding step have retired. Free their weights
            // and K/V before placement. Retain the inputs until a retry can succeed.
            self.phase = None;
            let loading = expert.prefetch(device)?;
            self.phase = Some(Phase::prepare(device, loading, prompts).await?);
            self.next = None;
        }
        let phase = self
            .phase
            .as_ref()
            .ok_or_else(|| io::Error::other("Wan denoising step has no prepared expert"))?;
        let (stages, _) = phase.weights.parts();
        let patches = device
            .launch(forward_four, (&stages.patch, (), &mut (), latent))
            .await
            .map_err(io::Error::other)?;
        let positive = self
            .branch(device, &phase.weights, timestep, &phase.positive, &patches)
            .await?;
        let negative = self
            .branch(device, &phase.weights, timestep, &phase.negative, &patches)
            .await?;
        Ok((positive, negative))
    }

    async fn branch(
        &self,
        device: &mut Device,
        weights: &Active,
        timestep: &Timestep,
        prompt: &[Prompt],
        patches: &Rows<R>,
    ) -> io::Result<HeadRows<R>> {
        let (stages, blocks) = weights.parts();
        let mut flight = Flight(Vec::with_capacity(LAYERS));
        for (index, block) in blocks.iter().enumerate() {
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
                prompt: &prompt[index],
                timestep,
            };
            let submitted = launch(
                forward_four,
                (&mut *device, block, condition, &mut (), input),
            )
            .output(&mut output)
            .submit()
            .accepted();
            let submitted = match submitted {
                Ok(submitted) => submitted,
                Err(error) => {
                    // Earlier blocks may have failed before this enqueue failed. Preserve
                    // their completion error while Flight still waits for every accepted block.
                    for work in &flight.0 {
                        work.ended().await.map_err(io::Error::other)?;
                    }
                    return Err(io::Error::other(error));
                }
            };
            flight.0.push(Completion::new(submitted));
        }
        for work in &flight.0 {
            work.ended().await.map_err(io::Error::other)?;
        }
        let output: Rows<R> = alias(&self.hidden[(LAYERS - 1) % 2], ..)?;
        device
            .launch(
                forward_four,
                (&stages.head, (), &mut (), (timestep, &output)),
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
