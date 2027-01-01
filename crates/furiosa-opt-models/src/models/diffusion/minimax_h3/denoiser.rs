//! Denoising stages, launched together for a full step or one at a time.

use super::{
    AudioRows, JointRows, VideoRows, occupied,
    request::{Inputs, Request, Text},
};
use crate::Error;
use crate::checkpoint::transfer::borrow;
use crate::models::diffusion::minimax_h3::{EulerStep, ModalityUpdate};
use crate::models::forward;
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::{
    Chips, Latent as AudioLatent, Patch,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    denoiser::{self as model, DEPTH},
    euler as h3_euler, teacache as h3_teacache,
};
use furiosa_opt_kernels::ops::pointwise::{add::Add, subtract::Subtract, sum::Total};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{Launched, Submitted};
use std::marker::PhantomData;
use tracing::instrument::Instrumented;

pub(super) use model::{EmbeddedTime, Times};
pub(super) type Video = model::Video<VideoRows>;
pub(super) type Audio = model::Audio<AudioRows>;
pub(super) type Hidden = model::Hidden<JointRows>;

pub(super) type Work = Submitted<Instrumented<Launched<()>>>;

#[device(chip = 4)]
fn update_video(
    device: &mut Device,
    operation: &h3_euler::Update<m![VideoRows, Patch]>,
    (sample, velocity, coefficients): (
        HbmTensor<f32, Chips, m![VideoRows, Patch]>,
        HbmTensor<f32, Chips, m![VideoRows, Patch]>,
        h3_euler::Coefficients<Chips>,
    ),
) -> HbmTensor<f32, Chips, m![VideoRows, Patch]> {
    operation.forward(device, (sample, velocity, coefficients))
}

#[device(chip = 4)]
fn update_audio(
    device: &mut Device,
    operation: &h3_euler::Update<m![AudioRows, AudioLatent]>,
    (sample, velocity, coefficients): (
        HbmTensor<f32, Chips, m![AudioRows, AudioLatent]>,
        HbmTensor<f32, Chips, m![AudioRows, AudioLatent]>,
        h3_euler::Coefficients<Chips>,
    ),
) -> HbmTensor<f32, Chips, m![AudioRows, AudioLatent]> {
    operation.forward(device, (sample, velocity, coefficients))
}

#[device(chip = 4)]
fn run_teacache_statistics(
    device: &mut Device,
    operation: &h3_teacache::Statistics,
    (current, previous): (&Hidden, &Hidden),
) -> (Total<Chips>, Total<Chips>) {
    operation.forward(device, (current, previous))
}

#[device(chip = 4)]
fn run_teacache_residual(
    device: &mut Device,
    operation: &Subtract,
    (current, previous): (&Hidden, &Hidden),
) -> Hidden {
    operation.forward(device, (current, previous))
}

#[device(chip = 4)]
fn run_teacache_reuse(
    device: &mut Device,
    operation: &Add,
    (probe, residual): (&Hidden, &Hidden),
) -> Hidden {
    operation.forward(device, (probe, residual))
}

/// Uploaded timesteps and noisy media rows of one denoising step.
pub(super) struct Sample {
    pub(super) times: Times,
    pub(super) video: Video,
    pub(super) audio: Audio,
}

/// Two hidden-state ping-pong buffers reused by every denoising step in one request.
pub(super) struct Workspace {
    embedded: (Hidden, EmbeddedTime),
    hidden: Hidden,
}

impl Workspace {
    pub(super) fn new(device: &mut Device) -> Result<Self, Error> {
        Ok(Self {
            embedded: (Hidden::alloc(device)?, EmbeddedTime::alloc(device)?),
            hidden: Hidden::alloc(device)?,
        })
    }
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
    Loadable::<(&mut Device, &h3_teacache::Statistics, (&Hidden, &Hidden))>::load(
        run_teacache_statistics,
        device,
    )?;
    Loadable::<(&mut Device, &Subtract, (&Hidden, &Hidden))>::load(run_teacache_residual, device)?;
    Loadable::<(&mut Device, &Add, (&Hidden, &Hidden))>::load(run_teacache_reuse, device)?;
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
    workspace: &mut Workspace,
) -> Result<(Video, Audio), Error> {
    let mut velocities = (Video::alloc(device)?, Audio::alloc(device)?);
    let mut works = Vec::with_capacity(DEPTH + 2);
    let result = launch_embeddings(
        weights,
        device,
        request.inputs(),
        (text, sample),
        &mut workspace.embedded,
    );
    match result {
        Ok(work) => works.push(work),
        Err(error) => {
            return Err(settle_after(works, error).await);
        }
    }
    for index in 0..DEPTH {
        // SAFETY: the input and output are the two distinct ping-pong buffers. The accepted
        // launches are ordered on the device submission queue and all are drained before the
        // workspace lock is released.
        let result = if index.is_multiple_of(2) {
            let input = unsafe { workspace.embedded.0.view().alias() };
            launch_block(
                weights,
                device,
                index,
                request,
                (input, &workspace.embedded.1),
                &mut workspace.hidden,
            )
        } else {
            let input = unsafe { workspace.hidden.view().alias() };
            launch_block(
                weights,
                device,
                index,
                request,
                (input, &workspace.embedded.1),
                &mut workspace.embedded.0,
            )
        };
        match result {
            Ok(work) => works.push(work),
            Err(error) => {
                return Err(settle_after(works, error).await);
            }
        }
    }
    // SAFETY: the final block wrote this ping-pong slot before the head reads it on device.
    let hidden = if DEPTH.is_multiple_of(2) {
        &workspace.embedded.0
    } else {
        &workspace.hidden
    };
    let result = launch_heads(
        weights,
        device,
        request,
        (hidden, &workspace.embedded.1),
        &mut velocities,
    );
    match result {
        Ok(work) => works.push(work),
        Err(error) => {
            return Err(settle_after(works, error).await);
        }
    }
    settle(works).await?;
    Ok(velocities)
}

pub(super) async fn settle_after(works: Vec<Work>, primary: Error) -> Error {
    match settle(works).await {
        Ok(()) => primary,
        Err(drain) => Error::Internal(format!(
            "H3 denoiser operation failed ({primary}); accepted work also failed while settling ({drain})"
        )),
    }
}

pub(super) async fn settle(works: Vec<Work>) -> Result<(), Error> {
    let mut failures = Vec::new();
    for work in works {
        if let Err(error) = work.await {
            failures.push(Error::from(error));
        }
    }
    if !failures.is_empty() {
        return Err(Error::Internal(format!(
            "accepted H3 denoiser work failed while settling: {}",
            failures
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ")
        )));
    }
    Ok(())
}

/// Apply H3's exact FP32 Euler operation order to the sharded sample and velocity buffers.
pub(super) async fn euler(
    device: &mut Device,
    (sample_video, sample_audio): (Video, Audio),
    (velocity_video, velocity_audio): (Video, Audio),
    update: EulerStep,
) -> Result<(Video, Audio), Error> {
    let video_coefficients = coefficients(device, update.video).await?;
    let audio_coefficients = coefficients(device, update.audio).await?;
    let mut output = (Video::alloc(device)?, Audio::alloc(device)?);
    let video_work = launch(
        update_video,
        (
            device,
            &h3_euler::Update(PhantomData),
            (sample_video, velocity_video, video_coefficients),
        ),
    )
    .output(&mut output.0)
    .submit()
    .accepted();
    let video_work = match video_work {
        Ok(work) => work,
        Err(error) => return Err(Error::from(error)),
    };
    let audio_work = launch(
        update_audio,
        (
            device,
            &h3_euler::Update(PhantomData),
            (sample_audio, velocity_audio, audio_coefficients),
        ),
    )
    .output(&mut output.1)
    .submit()
    .accepted();
    let audio_work = match audio_work {
        Ok(work) => work,
        Err(error) => return Err(settle_after(vec![video_work], Error::from(error)).await),
    };
    settle(vec![video_work, audio_work]).await?;
    Ok(output)
}

async fn coefficients(
    device: &mut Device,
    update: ModalityUpdate,
) -> Result<h3_euler::Coefficients<Chips>, Error> {
    let sigma = 1.0_f32 - update.time;
    let ratio = update.sigma_next / update.sigma_current;
    let one_minus_ratio = 1.0_f32 - ratio;
    Ok(h3_euler::Coefficients::new(
        coefficient(device, sigma).await?,
        coefficient(device, ratio).await?,
        coefficient(device, one_minus_ratio).await?,
    ))
}

async fn coefficient(
    device: &mut Device,
    value: f32,
) -> Result<HbmTensor<f32, Chips, m![1 # 8]>, Error> {
    let host = HostTensor::<f32, m![{ Chips }, 1 # 8]>::from_vec(vec![value; Chips::SIZE * 8]);
    Ok(host.to_hbm(&mut device.pdma).await?)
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

/// Measure the two TeaCache L1 inputs without reading an activation tensor to the host.
pub(super) async fn teacache_statistics(
    device: &mut Device,
    current: &Hidden,
    previous: &Hidden,
) -> Result<(Total<Chips>, Total<Chips>), Error> {
    let operation = h3_teacache::Statistics;
    let mut output = (Total::alloc(device)?, Total::alloc(device)?);
    launch(
        run_teacache_statistics,
        (device, &operation, (current, previous)),
    )
    .output(&mut output)
    .submit()
    .accepted()?
    .await?;
    Ok(output)
}

/// Compute the full-path residual on HBM, retaining BF16 subtraction semantics.
pub(super) async fn teacache_residual(
    device: &mut Device,
    current: &Hidden,
    previous: &Hidden,
) -> Result<Hidden, Error> {
    let operation = Subtract;
    let mut output = Hidden::alloc(device)?;
    launch(
        run_teacache_residual,
        (device, &operation, (current, previous)),
    )
    .output(&mut output)
    .submit()
    .accepted()?
    .await?;
    Ok(output)
}

/// Add a cached residual to a new probe on HBM, retaining BF16 addition semantics.
pub(super) async fn teacache_reuse(
    device: &mut Device,
    probe: &Hidden,
    residual: &Hidden,
) -> Result<Hidden, Error> {
    let operation = Add;
    let mut output = Hidden::alloc(device)?;
    launch(run_teacache_reuse, (device, &operation, (probe, residual)))
        .output(&mut output)
        .submit()
        .accepted()?
        .await?;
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
