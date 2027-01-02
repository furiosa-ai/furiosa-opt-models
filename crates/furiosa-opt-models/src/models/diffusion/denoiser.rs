//! Denoising stages, launched together for a full step or one at a time.

use super::{
    occupied,
    packing::{AudioRows, JointRows, VideoRows},
    request::{Request, Rows, Text},
};
use crate::Error;
use crate::checkpoint::transfer::borrow;
use crate::models::forward;
use crate::tensor::alias;
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::block::{
    self, BlockWeights, EmbeddedTime as EmbeddedTimeHbm, Enter, HIDDEN_BYTES, Leave,
    Packed as PackedHbm, TimeTable,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::{
    self, Chips, DEPTH, EmbeddedTime,
};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, Launched, Submitted};
use tracing::instrument::Instrumented;

pub(super) use block::Hidden;
pub(super) use transformer::Times;

/// Uploaded timesteps and noisy media rows of one denoising step.
pub(super) struct Sample {
    pub(super) times: Times,
    pub(super) video: Video,
    pub(super) audio: Audio,
}

/// Queues every stage in order through two slots of joint rows, so the device never waits for the
/// host between them.
pub(super) async fn step(
    parameters: &transformer::Denoiser<Dram>,
    device: &mut Device,
    request: &Request,
    text: &Text,
    sample: &Sample,
) -> Result<(Video, Audio), Error> {
    let slots = [
        Packed::alloc(device)?.into_buffer(),
        Packed::alloc(device)?.into_buffer(),
    ];
    let time = Time::alloc(device)?.into_buffer();
    let mut velocities = (Video::alloc(device)?, Audio::alloc(device)?);
    let mut works = Vec::with_capacity(DEPTH + 4);
    works.push(launch_embeddings(
        parameters,
        device,
        request.rows(),
        (text, sample),
        (&slots[0], &time),
    )?);
    works.push(launch_enter(
        device,
        request,
        (&slots[0], &time),
        grouped(&slots[1])?,
    )?);
    for (index, parameters) in parameters.blocks.iter().enumerate() {
        works.push(launch_block(
            parameters,
            device,
            request,
            (&grouped(&slots[(index + 1) % 2])?, &time),
            &mut grouped(&slots[index % 2])?,
        )?);
    }
    let last = grouped(&slots[(DEPTH + 1) % 2])?;
    let packed = &slots[DEPTH % 2];
    works.push(launch_leave(device, request, &last, packed)?);
    works.push(launch_heads(
        parameters,
        device,
        request.rows(),
        (packed, &time),
        &mut velocities,
    )?);
    for work in works {
        work.await?;
    }
    Ok(velocities)
}

/// Runs only the embedding stage, returning the rows the first block reads and the timesteps.
pub(super) async fn embed(
    parameters: &transformer::Denoiser<Dram>,
    device: &mut Device,
    request: &Request,
    text: &Text,
    sample: &Sample,
) -> Result<(Hidden, Time), Error> {
    let packed = Packed::alloc(device)?.into_buffer();
    let hidden = Hidden::alloc(device)?.into_buffer();
    let time = Time::alloc(device)?.into_buffer();
    let embeddings = launch_embeddings(
        parameters,
        device,
        request.rows(),
        (text, sample),
        (&packed, &time),
    )?;
    let enter = launch_enter(device, request, (&packed, &time), grouped(&hidden)?)?;
    embeddings.await?;
    enter.await?;
    Ok((alias(&hidden, ..)?, alias(&time, ..)?))
}

/// Runs one transformer block over `input` and returns the next hidden rows.
pub(super) async fn block(
    parameters: &transformer::Denoiser<Dram>,
    device: &mut Device,
    index: usize,
    request: &Request,
    time: Time,
    input: &Hidden,
) -> Result<Hidden, Error> {
    let Some(parameters) = parameters.blocks.get(index) else {
        return Err(Error::InvalidInput(format!(
            "block index {index} out of range 0..{DEPTH}"
        )));
    };
    input.ready().await?;
    let mut output = Hidden::alloc(device)?;
    launch_block(
        parameters,
        device,
        request,
        (input, &time.into_buffer()),
        &mut output,
    )?
    .await?;
    Ok(output)
}

/// Runs the output heads over the final `input` hidden rows.
pub(super) async fn head(
    parameters: &transformer::Denoiser<Dram>,
    device: &mut Device,
    request: &Request,
    time: Time,
    input: &Hidden,
) -> Result<(Video, Audio), Error> {
    input.ready().await?;
    let packed = Packed::alloc(device)?.into_buffer();
    let mut output = (Video::alloc(device)?, Audio::alloc(device)?);
    let leave = launch_leave(device, request, input, &packed)?;
    let heads = launch_heads(
        parameters,
        device,
        request.rows(),
        (&packed, &time.into_buffer()),
        &mut output,
    )?;
    leave.await?;
    heads.await?;
    Ok(output)
}

/// Primes the entries of every stage on `device`.
pub(super) fn prime(device: &Device) -> Result<(), Error> {
    Loadable::<(
        &mut Device,
        &transformer::Embeddings<&Dram>,
        ((&Times, (&Video, &Audio), &Text), &Rows),
    )>::load(forward, device)?;
    Loadable::<(
        &mut Device,
        &Enter,
        (&block::Request, &PackedHbm, &EmbeddedTimeHbm),
    )>::load(forward, device)?;
    Loadable::<(
        &mut Device,
        &BlockWeights,
        (&block::Request, &Hidden, &TimeTable),
    )>::load(forward, device)?;
    Loadable::<(&mut Device, &Leave, (&block::Request, &Hidden))>::load(forward, device)?;
    Loadable::<(
        &mut Device,
        &transformer::VelocityHeads<&Dram>,
        ((&Packed, &EmbeddedTime), &Rows),
    )>::load(forward, device)?;
    Ok(())
}

/// Bytes a chip gives up for one step beside its request.
pub(super) fn workspace_bytes(device: &Device) -> usize {
    let media = [Video::size(), Audio::size()];
    // The noisy media and the velocities are alike.
    let slots = [Packed::size(); 2];
    occupied(
        device,
        [media, media, slots]
            .into_iter()
            .flatten()
            .chain([Time::size()]),
    )
}

fn launch_embeddings(
    parameters: &transformer::Denoiser<Dram>,
    device: &mut Device,
    rows: &Rows,
    (text, sample): (&Text, &Sample),
    (packed, time): (&HbmBuffer, &HbmBuffer),
) -> Result<Work, Error> {
    let model = borrow::<transformer::Embeddings>(&parameters.embeddings);
    let media = (&sample.video, &sample.audio);
    let args = ((&sample.times, media, text), rows);
    let mut output: (Packed, EmbeddedTime) = (alias(packed, ..)?, embedded(time)?);
    Ok(launch(forward, (device, &model, args))
        .output(&mut output)
        .submit()
        .accepted()?)
}

/// Regroups packed rows for the blocks and activates the step's timesteps for them.
fn launch_enter(
    device: &mut Device,
    request: &Request,
    (packed, time): (&HbmBuffer, &HbmBuffer),
    hidden: Hidden,
) -> Result<Work, Error> {
    let input: PackedHbm = alias(packed, ..)?;
    let embedded: EmbeddedTimeHbm = alias(time, ..EMBEDDED_BYTES)?;
    let mut output = (hidden, active(time)?);
    let args = (request.joint(), &input, &embedded);
    Ok(launch(forward, (device, &Enter, args))
        .output(&mut output)
        .submit()
        .accepted()?)
}

fn launch_block(
    parameters: &BlockWeights,
    device: &mut Device,
    request: &Request,
    (input, time): (&Hidden, &HbmBuffer),
    output: &mut Hidden,
) -> Result<Work, Error> {
    let args = (request.joint(), input, &active(time)?);
    Ok(launch(forward, (device, parameters, args))
        .output(output)
        .submit()
        .accepted()?)
}

/// Returns the last block's rows to the packed layout the heads read.
fn launch_leave(
    device: &mut Device,
    request: &Request,
    input: &Hidden,
    packed: &HbmBuffer,
) -> Result<Work, Error> {
    let mut output: PackedHbm = alias(packed, ..)?;
    Ok(launch(forward, (device, &Leave, (request.joint(), input)))
        .output(&mut output)
        .submit()
        .accepted()?)
}

fn launch_heads(
    parameters: &transformer::Denoiser<Dram>,
    device: &mut Device,
    rows: &Rows,
    (packed, time): (&HbmBuffer, &HbmBuffer),
    output: &mut (Video, Audio),
) -> Result<Work, Error> {
    let model = borrow::<transformer::VelocityHeads>(&parameters.heads);
    let (input, time): (Packed, EmbeddedTime) = (alias(packed, ..)?, embedded(time)?);
    let args = ((&input, &time), rows);
    Ok(launch(forward, (device, &model, args))
        .output(output)
        .submit()
        .accepted()?)
}

fn embedded<E: M>(time: &HbmBuffer) -> Result<HbmTensor<f32, Chips, E>, Error> {
    Ok(alias(time, ..EMBEDDED_BYTES)?)
}

fn active(time: &HbmBuffer) -> Result<TimeTable, Error> {
    Ok(alias(time, EMBEDDED_BYTES..)?)
}

/// The blocks' rows in the front of a slot, which holds the packed rows' larger capacity.
fn grouped(slot: &HbmBuffer) -> Result<Hidden, Error> {
    Ok(alias(slot, ..HIDDEN_BYTES)?)
}

pub(super) type Video = transformer::Video<VideoRows>;
pub(super) type Audio = transformer::Audio<AudioRows>;
/// Joint rows a row at a time, as the embeddings write them and the heads read them.
type Packed = transformer::Hidden<JointRows>;

type Work = Submitted<Instrumented<Launched<()>>>;

/// FP32 words of a step's timesteps on a chip.
#[derive(Clone, Debug)]
pub(super) struct TimeWords;

impl AxisName for TimeWords {
    const NAME: Ident = Ident::new("TimeWords");
    const SIZE: usize = (EMBEDDED_BYTES + ACTIVE_BYTES) / size_of::<f32>();
}

/// Bytes of a chip's embedded timesteps, which its activated ones follow.
const EMBEDDED_BYTES: usize = EmbeddedTime::size() / Chips::SIZE;
const ACTIVE_BYTES: usize = TimeTable::size() / Chips::SIZE;

/// A step's timesteps as one tensor: embedded for the heads, then activated for the blocks.
pub(super) type Time = HbmTensor<f32, Chips, m![TimeWords]>;
