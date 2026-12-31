//! The text encoder streams some layers, so placement needs the whole pipeline's memory budget.

use super::components::Components;
use super::request::{Prompt, Request};
use super::{
    AudioRows, HostParameters, Inputs, JointRows, VideoRows, audio, denoiser, layout, video,
};
use crate::checkpoint::Checkpoint;
use crate::models::SHARED;
use crate::models::diffusion::{Input, Latent, Output, Step};
use crate::registry::erased::HostTensors;
use crate::tensor::{alias, dtype};
use crate::{Dtype, Error, Memory, Tensor, device, host};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    denoiser::DEPTH,
    embeddings::{Chips, Condition, Latent as AudioLatent, Patch, Width},
    packing::{AUDIO_TOKENS, Capacity, DEFAULT_MAX_TEXT, Modality, PARTS, Packing, VIDEO_TOKENS},
};
use furiosa_opt_kernels::tensor::live::Rows;
use furiosa_opt_std::prelude::*;
use std::sync::Arc;
use tokio::sync::Mutex;

pub(crate) enum Model {
    Storage(Checkpoint),
    Host(HostParameters),
    Dram(Placed),
}

pub(crate) struct Placed {
    components: Components,
    state: Mutex<State>,
    ownership: Arc<()>,
    poisoned: bool,
}

impl Model {
    /// The size, as the hub spells it.
    pub(crate) const SIZE: &'static str = "FL2VA";

    pub(crate) const CHIPS: usize = Chips::SIZE;

    pub(crate) const DEPTH: usize = DEPTH;

    pub(crate) fn loaded(&self) -> Result<&Placed, Error> {
        match self {
            Self::Dram(placed) if placed.poisoned => {
                Err(Error::Device(furiosa_opt_std::Error::Poisoned))
            }
            Self::Dram(placed) => Ok(placed),
            Self::Storage(_) | Self::Host(_) => unreachable!("the pipeline is on a device"),
        }
    }

    fn read(checkpoint: &Checkpoint) -> Result<HostParameters, Error> {
        let source = checkpoint.view();
        HostParameters::from_inputs(source, Inputs::read(source)?)
    }

    pub(crate) fn to_host(&self, device: Option<&mut Device>) -> Result<Self, Error> {
        let host = match (self, device) {
            (Self::Storage(checkpoint), None) => Self::read(checkpoint)?,
            (Self::Dram(_), Some(device)) => self.loaded()?.components.to_host(device)?,
            _ => unreachable!("only a download needs a device"),
        };
        Ok(Self::Host(host))
    }

    pub(crate) fn to_device(&self, device: &mut Device) -> Result<Self, Error> {
        let placement = device.placement();
        if placement.chips.len() != Self::CHIPS || placement.pes != (0..8) {
            return Err(Error::Unsupported {
                name: "placement".into(),
                reason: "H3 requires four chips with all eight PEs per chip".into(),
            });
        }
        let host = match self {
            Self::Storage(checkpoint) => Self::read(checkpoint)?,
            Self::Host(host) => host.clone(),
            Self::Dram(_) => unreachable!("the pipeline is already on a device"),
        };
        Ok(Self::Dram(Placed {
            components: Components::place(host, device)?,
            state: Mutex::new(State::new()?),
            ownership: Arc::default(),
            poisoned: false,
        }))
    }

    pub(crate) fn replace(
        &self,
        device: Option<&mut Device>,
        updates: HostTensors<'_>,
    ) -> Result<Self, Error> {
        match (self, device) {
            (Self::Host(host), None) => updates.read(|source| host.replace(source)).map(Self::Host),
            (Self::Dram(_), Some(device)) => {
                let placed = self.loaded()?;
                let delta = updates.read(|source| placed.components.parse_delta(source))?;
                Ok(Self::Dram(Placed {
                    components: placed.components.replace(device, &delta)?,
                    state: Mutex::new(State::new()?),
                    ownership: Arc::clone(&placed.ownership),
                    poisoned: false,
                }))
            }
            _ => unreachable!("only a device update needs a device"),
        }
    }

    pub(crate) fn overwrite(
        &mut self,
        device: &mut Device,
        updates: HostTensors<'_>,
    ) -> Result<(), Error> {
        let placed = self.loaded()?;
        if Arc::strong_count(&placed.ownership) > 1 {
            return Err(Error::InvalidInput(SHARED.into()));
        }
        let delta = updates.read(|source| placed.components.parse_delta(source))?;
        let Self::Dram(placed) = self else {
            unreachable!("the pipeline is on a device")
        };
        // A failed write or unwind can leave only some components updated.
        placed.poisoned = true;
        placed.components.overwrite(device, &delta)?;
        placed.poisoned = false;
        Ok(())
    }
}

impl Placed {
    /// Checks `input` and packs its rows over the chips, on the host alone.
    pub(crate) fn pack(&self, input: &Input) -> Result<Prompt, Error> {
        let Input {
            condition,
            position,
        } = input;
        check_replicated(condition, "condition")?;
        let tokens = rows(condition, "condition", Dtype::Bf16, Condition::SIZE)?;
        let packing = Capacity::default().pack(tokens)?;
        if rows(position, "position", Dtype::F64, 3)? != packing.key_count() {
            return Err(invalid(format!(
                "position must be F64 [{}, 3], not {} {:?}",
                packing.key_count(),
                position.dtype(),
                position.shape()
            )));
        }
        let positions: Vec<[f64; 3]> = bytemuck::pod_collect_to_vec(position.bytes()?);
        layout::check_positions(packing, &positions)?;
        self.components.pack(packing, &positions, condition.clone())
    }

    /// Runs one complete denoising step over device tensors.
    pub(crate) async fn denoise(
        &self,
        device: &mut Device,
        step: &Step,
        request: &Request,
    ) -> Result<Output, Error> {
        let weights = &self.components.denoiser;
        // The refinement and the step each fit beside the request, so neither runs in the other.
        let text = request.text(weights, device).await?;
        let mut state = self.state.lock().await;
        let sample = state.upload(device, step, request.packing()).await?;
        let velocities = denoiser::step(weights, device, request, text, &sample).await?;
        state.finish(device, request.packing(), velocities).await
    }

    /// Runs the embedding stage over device tensors, returning joint hidden rows and the step's
    /// embedded timesteps.
    pub(crate) async fn embed(
        &self,
        device: &mut Device,
        step: &Step,
        request: &Request,
    ) -> Result<(Tensor, Tensor), Error> {
        let weights = &self.components.denoiser;
        let text = request.text(weights, device).await?;
        let mut state = self.state.lock().await;
        let sample = state.upload(device, step, request.packing()).await?;
        let (hidden, time) = denoiser::embed(weights, device, request, text, &sample).await?;
        Ok((
            Tensor::from_hbm(hidden, HIDDEN.to_vec())?,
            Tensor::from_hbm(time, embedded_time().to_vec())?,
        ))
    }

    /// Runs one transformer block over sharded hidden rows and the step's embedded timesteps.
    pub(crate) async fn block(
        &self,
        device: &mut Device,
        index: usize,
        hidden: &Tensor,
        time: &Tensor,
        request: &Request,
    ) -> Result<Tensor, Error> {
        let weights = &self.components.denoiser;
        let input: denoiser::Hidden = placed(hidden, "hidden", &HIDDEN)?;
        let time: denoiser::EmbeddedTime = placed(time, "time", &embedded_time())?;
        let output = denoiser::block(weights, device, index, request, &time, input).await?;
        Tensor::from_hbm(output, HIDDEN.to_vec())
    }

    /// Runs the final velocity heads over sharded hidden rows and the step's embedded timesteps.
    pub(crate) async fn head(
        &self,
        device: &mut Device,
        hidden: &Tensor,
        time: &Tensor,
        request: &Request,
    ) -> Result<Output, Error> {
        let weights = &self.components.denoiser;
        let input: denoiser::Hidden = placed(hidden, "hidden", &HIDDEN)?;
        let time: denoiser::EmbeddedTime = placed(time, "time", &embedded_time())?;
        let mut state = self.state.lock().await;
        let velocities = denoiser::head(weights, device, request, &time, &input).await?;
        state.finish(device, request.packing(), velocities).await
    }

    /// Encodes 1D I32 device token IDs `[tokens]` into `[tokens, Condition::SIZE]` BF16 on device.
    pub(crate) async fn encode(
        &self,
        device: &mut Device,
        tokens: &Tensor,
    ) -> Result<Tensor, Error> {
        let components = &self.components;
        if !tokens.is_replicated() {
            return Err(invalid("tokens must be replicated across chips"));
        }
        let count = match (tokens.dtype(), tokens.shape()) {
            (Dtype::I32, &[count]) => count,
            (dtype, shape) => {
                return Err(invalid(format!(
                    "tokens must be I32 [tokens], not {dtype} {shape:?}"
                )));
            }
        };
        if !(1..=DEFAULT_MAX_TEXT).contains(&count) {
            return Err(invalid(format!(
                "token count {count} must be in 1..={DEFAULT_MAX_TEXT}"
            )));
        }
        let host = tokens.to_host(device).await?;
        let ids: Vec<i32> = bytemuck::pod_collect_to_vec(host.bytes()?);
        components.encode(device, &ids).await
    }

    /// Decodes FP32 `[1, 24, 37, 48, 84]` device latents into `[1, 3, 124, 768, 1344]` FP32 split
    /// over the chips.
    pub(crate) async fn decode_video(
        &self,
        device: &mut Device,
        latents: &Tensor,
    ) -> Result<Tensor, Error> {
        let components = &self.components;
        check_replicated(latents, "latents")?;
        let host = latents.to_host(device).await?;
        let latents = video::tiling::Latents::new(&host)?;
        let frames = components.video.decode(device, &latents).await?;
        let host = host_tensor(frames, &video::tiling::OUTPUT_SHAPE)?;
        // A whole copy a chip does not fit beside the encoder, so split the channel frames.
        let mut output =
            Tensor::<device::Dram>::sharded(device, host.shape().to_vec(), 3, Dtype::F32)?;
        host.to_device(device).output(&mut output).await?;
        Ok(output)
    }

    /// Decodes FP32 `[2, 32, 207]` device latents into `[2, 1, 165600]` FP32 waveform on device.
    pub(crate) async fn decode_audio(
        &self,
        device: &mut Device,
        latents: &Tensor,
    ) -> Result<Tensor, Error> {
        let components = &self.components;
        check_replicated(latents, "latents")?;
        let host = latents.to_host(device).await?;
        let latents = audio::Latents::new(&host)?;
        let samples = components.audio.decode(device, latents).await?;
        let host = host_tensor(f32::to_buf(&samples), &audio::OUTPUT_SHAPE)?;
        Ok(host.to_device(device).await?)
    }
}

/// Pinned host memory that one step's media pass through on their way between the packed rows of
/// the chips and the framework's.
struct State {
    video: Staging,
    audio: Staging,
}

impl State {
    fn new() -> Result<Self, Error> {
        Ok(Self {
            video: Staging::new::<VideoRows, Patch>()?,
            audio: Staging::new::<AudioRows, AudioLatent>()?,
        })
    }

    /// Uploads the noisy media and timesteps of `step`, laid out as `packing` says.
    async fn upload(
        &mut self,
        device: &mut Device,
        step: &Step,
        packing: Packing,
    ) -> Result<denoiser::Sample, Error> {
        let Media {
            times,
            video,
            audio,
        } = Media::read(device, step).await?;
        self.video
            .split::<VideoRows>(packing, &video, Modality::Video, Patch::SIZE)?;
        self.audio
            .split::<AudioRows>(packing, &audio, Modality::Audio, AudioLatent::SIZE)?;
        Ok(denoiser::Sample {
            times: upload_times(device, times).await?,
            video: self.video.upload::<VideoRows, Patch>(device).await?,
            audio: self.audio.upload::<AudioRows, AudioLatent>(device).await?,
        })
    }

    async fn finish(
        &mut self,
        device: &mut Device,
        packing: Packing,
        (video, audio): (denoiser::Video, denoiser::Audio),
    ) -> Result<Output, Error> {
        let video = self.video.download(device, &video).await?;
        let audio = self.audio.download(device, &audio).await?;
        let video = layout::gather::<VideoRows>(packing, video, Modality::Video, Patch::SIZE)?;
        let audio =
            layout::gather::<AudioRows>(packing, audio, Modality::Audio, AudioLatent::SIZE)?;
        let video = host_tensor(f32::to_buf(&video), &[VIDEO_TOKENS, Patch::SIZE])?;
        let audio = host_tensor(f32::to_buf(&audio), &[AUDIO_TOKENS, AudioLatent::SIZE])?;
        Ok(Output::AudioVideo {
            video: video.to_device(device).await?,
            audio: audio.to_device(device).await?,
        })
    }
}

/// The checked values of one step.
struct Media {
    times: [f32; 2],
    video: Vec<f32>,
    audio: Vec<f32>,
}

impl Media {
    /// Reads `step` to the host once every operand's shape is checked.
    async fn read(device: &mut Device, step: &Step) -> Result<Self, Error> {
        let Step { time, latent } = step;
        check_replicated(time, "time")?;
        if time.dtype() != Dtype::F32 || time.shape() != [2] {
            return Err(invalid(format!(
                "time must be F32 [2], not {} {:?}",
                time.dtype(),
                time.shape()
            )));
        }
        let Latent::AudioVideo { video, audio } = latent else {
            return Err(Error::Unsupported {
                name: "latent".into(),
                reason: "H3 denoiser requires AudioVideo latents".into(),
            });
        };
        for (tensor, name, count, width) in [
            (video, "video", VIDEO_TOKENS, Patch::SIZE),
            (audio, "audio", AUDIO_TOKENS, AudioLatent::SIZE),
        ] {
            check_replicated(tensor, name)?;
            if rows(tensor, name, Dtype::F32, width)? != count {
                return Err(invalid(format!(
                    "{name} must be F32 [{count}, {width}], not {} {:?}",
                    tensor.dtype(),
                    tensor.shape()
                )));
            }
        }
        let times = time.to_host(device).await?;
        let times: Vec<f32> = bytemuck::pod_collect_to_vec(times.bytes()?);
        let times: [f32; 2] =
            (times.try_into()).expect("validated [2] F32 time tensor holds two values");
        if times.iter().any(|time| !time.is_finite()) {
            return Err(invalid("video and audio timesteps must be finite FP32"));
        }
        let video = video.to_host(device).await?;
        let audio = audio.to_host(device).await?;
        Ok(Self {
            times,
            video: bytemuck::pod_collect_to_vec(video.bytes()?),
            audio: bytemuck::pod_collect_to_vec(audio.bytes()?),
        })
    }
}

fn check_replicated(tensor: &Tensor, name: &str) -> Result<(), Error> {
    if !tensor.is_replicated() {
        return Err(invalid(format!("{name} must be replicated across chips")));
    }
    Ok(())
}

fn rows<X: Memory>(
    tensor: &Tensor<X>,
    name: &str,
    dtype: Dtype,
    width: usize,
) -> Result<usize, Error> {
    match tensor.shape() {
        &[rows, held] if held == width && tensor.dtype() == dtype => Ok(rows),
        shape => Err(invalid(format!(
            "{name} must be {dtype} [rows, {width}], not {} {shape:?}",
            tensor.dtype()
        ))),
    }
}

/// The shape of a stage's joint hidden rows, one part a chip.
const HIDDEN: [usize; 3] = [Chips::SIZE, JointRows::SIZE, Width::SIZE];

/// The shape of a step's embedded timesteps, one copy a chip.
fn embedded_time() -> [usize; 2] {
    let values = denoiser::EmbeddedTime::size() / size_of::<f32>();
    [Chips::SIZE, values / Chips::SIZE]
}

/// The placed output of an earlier stage, refused unless it is of `shape` and lies as that stage
/// left it.
fn placed<D: Scalar, C: M, E: M>(
    tensor: &Tensor,
    name: &str,
    shape: &[usize],
) -> Result<HbmTensor<D, C, E>, Error> {
    let want = dtype::<D>()?;
    if tensor.dtype() != want || tensor.shape() != shape {
        return Err(invalid(format!(
            "{name} must be {want} {shape:?}, not {} {:?}",
            tensor.dtype(),
            tensor.shape()
        )));
    }
    let want = (C::to_value(), E::to_value());
    let (chip, element) = tensor.mapping();
    if *chip != want.0 || *element != want.1 {
        return Err(invalid(format!(
            "{name} mapping ({chip}, {element}) does not match ({}, {})",
            want.0, want.1
        )));
    }
    alias(tensor.buffer(), ..).map_err(Error::from)
}

/// One modality's fixed, page-locked four-part input and output storage.
struct Staging {
    rows: HostBuffer,
    velocities: HostBuffer,
}

impl Staging {
    fn new<R: AxisName, W: AxisName>() -> Result<Self, Error> {
        let bytes = PARTS * R::SIZE * W::SIZE * size_of::<f32>();
        Ok(Self {
            rows: HostBuffer::zero(bytes)?,
            velocities: HostBuffer::zero(bytes)?,
        })
    }

    fn split<R: AxisName>(
        &mut self,
        packing: Packing,
        source: &[f32],
        modality: Modality,
        width: usize,
    ) -> Result<(), Error> {
        let target = bytemuck::try_cast_slice_mut::<u8, f32>(&mut self.rows)
            .map_err(|error| Error::Internal(format!("pinned FP32 staging: {error:?}")))?;
        layout::split_into::<R>(packing, source, modality, width, target)
    }

    async fn upload<R: AxisName, W: AxisName>(
        &self,
        device: &mut Device,
    ) -> Result<HbmTensor<f32, Chips, m![R, W]>, Error> {
        let rows = self.rows.to_hbm(&mut device.pdma).await?;
        Ok(HbmTensor::try_from(rows)?)
    }

    async fn download<R: AxisName, W: AxisName>(
        &mut self,
        device: &mut Device,
        tensor: &HbmTensor<f32, Chips, m![R, W]>,
    ) -> Result<&[f32], Error> {
        let read = HbmBufferSlice::from(tensor)
            .to_host(&mut device.pdma)
            .output(&mut self.velocities)
            .await;
        if let Err(error) = read {
            // A failed read leaves this memory unreadable, so the next step takes new memory.
            self.velocities = HostBuffer::zero(self.velocities.len())?;
            return Err(error.into());
        }
        bytemuck::try_cast_slice::<u8, f32>(&self.velocities)
            .map_err(|error| Error::Internal(format!("pinned FP32 velocities: {error:?}")))
    }
}

async fn upload_times(device: &mut Device, times: [f32; 2]) -> Result<denoiser::Times, Error> {
    let mut values = vec![0.0_f32; 64 * 8];
    values[0] = times[0];
    values[8] = times[1];
    let host = HostTensor::<f32, m![{ Symbol<Rows<64>> }, 1 # 8]>::from_vec(values);
    Ok(host.to_hbm(&mut device.pdma).await?)
}

fn host_tensor(bytes: Vec<u8>, shape: &[usize]) -> Result<Tensor<host::Dram>, Error> {
    Tensor::<host::Dram>::new(HostBuffer::from_vec(bytes), shape.to_vec(), Dtype::F32)
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidInput(message.into())
}
