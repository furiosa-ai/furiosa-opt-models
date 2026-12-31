//! Denoising stages, launched together for a full step or one at a time.

use super::{
    AudioRows, JointRows, VideoRows, occupied,
    request::{Inputs, Request, Text},
};
use crate::Error;
use crate::checkpoint::transfer::borrow;
use crate::models::forward;
use crate::tensor::alias;
use furiosa_opt_kernels::models::diffusion::minimax_h3::denoiser::{self as model, DEPTH};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{Launched, Submitted};
use tracing::instrument::Instrumented;

pub(super) use model::{EmbeddedTime, Times};
pub(super) type Video = model::Video<VideoRows>;
pub(super) type Audio = model::Audio<AudioRows>;
pub(super) type Hidden = model::Hidden<JointRows>;

type Work = Submitted<Instrumented<Launched<()>>>;

/// Uploaded timesteps and noisy media rows of one denoising step.
pub(super) struct Sample {
    pub(super) times: Times,
    pub(super) video: Video,
    pub(super) audio: Audio,
}

/// Primes the embedding, block and head entries on `device`.
pub(super) fn prime(device: &Device) -> Result<(), Error> {
    Loadable::<(
        &mut Device,
        &model::Embeddings<&Dram>,
        ((&Times, (&Video, &Audio), &Text), &Inputs),
    )>::load(forward, device)?;
    Loadable::<(
        &mut Device,
        &model::Block<&Dram>,
        ((Hidden, &EmbeddedTime), &Inputs),
    )>::load(forward, device)?;
    Loadable::<(
        &mut Device,
        &model::Heads<&Dram>,
        ((&Hidden, &EmbeddedTime), &Inputs),
    )>::load(forward, device)?;
    Ok(())
}

/// Bytes a chip gives up for one step beside its request.
pub(super) fn workspace_bytes(device: &Device) -> usize {
    let media = [Video::size(), Audio::size()];
    let hidden = [Hidden::size(); 2];
    let times = [Times::size(), EmbeddedTime::size()];
    // The noisy media and the velocities are alike.
    occupied(device, [media, media, hidden, times].into_iter().flatten())
}

/// Queues the embeddings, every block in order and the heads through two hidden-row slots, so the
/// device never waits for the host between them.
pub(super) async fn step(
    weights: &model::Denoiser<Dram>,
    device: &mut Device,
    request: &Request,
    text: &Text,
    sample: &Sample,
) -> Result<(Video, Audio), Error> {
    let mut embedded = (Hidden::alloc(device)?, EmbeddedTime::alloc(device)?);
    let slot = Hidden::alloc(device)?.into_buffer();
    let mut velocities = (Video::alloc(device)?, Audio::alloc(device)?);
    let mut works = Vec::with_capacity(DEPTH + 2);
    works.push(launch_embeddings(
        weights,
        device,
        request.inputs(),
        (text, sample),
        &mut embedded,
    )?);
    let (hidden, time) = embedded;
    let slots = [hidden.into_buffer(), slot];
    for index in 0..DEPTH {
        let input = alias(&slots[index % 2], ..)?;
        let mut output = alias(&slots[(index + 1) % 2], ..)?;
        works.push(launch_block(
            weights,
            device,
            index,
            request,
            (input, &time),
            &mut output,
        )?);
    }
    let hidden = alias(&slots[DEPTH % 2], ..)?;
    works.push(launch_heads(
        weights,
        device,
        request,
        (&hidden, &time),
        &mut velocities,
    )?);
    for work in works {
        work.await?;
    }
    Ok(velocities)
}

/// Runs only the embedding stage, returning the joint hidden rows and embedded timesteps.
pub(super) async fn embed(
    weights: &model::Denoiser<Dram>,
    device: &mut Device,
    request: &Request,
    text: &Text,
    sample: &Sample,
) -> Result<(Hidden, EmbeddedTime), Error> {
    let mut output = (Hidden::alloc(device)?, EmbeddedTime::alloc(device)?);
    launch_embeddings(
        weights,
        device,
        request.inputs(),
        (text, sample),
        &mut output,
    )?
    .await?;
    Ok(output)
}

/// Runs one transformer block over `input` and returns the next hidden rows.
pub(super) async fn block(
    weights: &model::Denoiser<Dram>,
    device: &mut Device,
    index: usize,
    request: &Request,
    time: &EmbeddedTime,
    input: Hidden,
) -> Result<Hidden, Error> {
    if index >= DEPTH {
        return Err(Error::InvalidInput(format!(
            "block index {index} out of range 0..{DEPTH}"
        )));
    }
    input.ready().await?;
    let mut output = Hidden::alloc(device)?;
    launch_block(weights, device, index, request, (input, time), &mut output)?.await?;
    Ok(output)
}

/// Runs the output heads over the final `input` hidden rows.
pub(super) async fn head(
    weights: &model::Denoiser<Dram>,
    device: &mut Device,
    request: &Request,
    time: &EmbeddedTime,
    input: &Hidden,
) -> Result<(Video, Audio), Error> {
    input.ready().await?;
    let mut output = (Video::alloc(device)?, Audio::alloc(device)?);
    launch_heads(weights, device, request, (input, time), &mut output)?.await?;
    Ok(output)
}

fn launch_embeddings(
    weights: &model::Denoiser<Dram>,
    device: &mut Device,
    inputs: &Inputs,
    (text, sample): (&Text, &Sample),
    output: &mut (Hidden, EmbeddedTime),
) -> Result<Work, Error> {
    let model = borrow::<model::Embeddings>(&weights.embeddings);
    let media = (&sample.video, &sample.audio);
    let args = ((&sample.times, media, text), inputs);
    Ok(launch(forward, (device, &model, args))
        .output(output)
        .submit()
        .accepted()?)
}

fn launch_block(
    weights: &model::Denoiser<Dram>,
    device: &mut Device,
    index: usize,
    request: &Request,
    input: (Hidden, &EmbeddedTime),
    output: &mut Hidden,
) -> Result<Work, Error> {
    let model = borrow::<model::Block>(&weights.blocks[index]);
    let args = (input, request.inputs());
    Ok(launch(forward, (device, &model, args))
        .output(output)
        .submit()
        .accepted()?)
}

fn launch_heads(
    weights: &model::Denoiser<Dram>,
    device: &mut Device,
    request: &Request,
    input: (&Hidden, &EmbeddedTime),
    output: &mut (Video, Audio),
) -> Result<Work, Error> {
    let model = borrow::<model::Heads>(&weights.heads);
    let args = (input, request.inputs());
    Ok(launch(forward, (device, &model, args))
        .output(output)
        .submit()
        .accepted()?)
}
