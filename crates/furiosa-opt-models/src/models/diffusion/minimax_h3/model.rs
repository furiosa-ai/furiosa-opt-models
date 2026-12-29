//! Framework component calls sharing one H3 pipeline and pinned media staging.
//!
//! Tokenization, schedules, solver steps, TeaCache, and media packaging belong to the framework.
//! What a request's denoising steps share is a [`Prompt`] on the host and a [`Request`] on the
//! chips, which the framework keeps. Component views retain an `Arc<Model>` and execute strictly
//! `Tensor<device::Dram>` inputs and outputs.

use super::components::Components;
use super::request::Request;
use super::{
    AudioRows, HostParameters, JointRows, VideoRows, audio, denoiser, layout, parameters, video,
};
use crate::checkpoint::Quantization;
use crate::models::diffusion::{Input, Latent, Output, Step};
use crate::models::{Tree, Update};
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
use tokio::sync::Mutex;

/// One prompt's checked operands, whose refinement needs the device.
pub(crate) struct Prompt {
    packing: Packing,
    positions: Vec<[f64; 3]>,
    condition: Tensor,
}

impl Prompt {
    /// Checks `input` and packs its rows over the chips, on the host alone.
    pub(crate) fn new(input: &Input) -> Result<Self, Error> {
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
        Ok(Self {
            packing,
            positions,
            condition: condition.clone(),
        })
    }
}

/// Framework component facade retaining the complete four-chip core.
pub(crate) struct Model {
    components: Components,
    state: Mutex<State>,
}

impl Model {
    /// The size, as the hub spells it.
    pub(crate) const SIZE: &'static str = "FL2VA";

    pub(crate) const CHIPS: usize = Chips::SIZE;

    pub(crate) const DEPTH: usize = DEPTH;

    /// Refuses a device placement before any host weight or device allocation is prepared.
    pub(crate) fn check_placement(placement: &Placement) -> Result<(), Error> {
        if placement.chips.len() != Self::CHIPS || placement.pes != (0..8) {
            return Err(Error::Unsupported {
                name: "placement".into(),
                reason: "H3 requires four chips with all eight PEs per chip".into(),
            });
        }
        Ok(())
    }

    /// Places `prompt` on the chips: its metadata, and its condition's rows refined and
    /// distributed.
    pub(crate) async fn condition(
        &self,
        device: &mut Device,
        prompt: &Prompt,
    ) -> Result<Request, Error> {
        let Prompt {
            packing,
            positions,
            condition,
        } = prompt;
        let components = &self.components;
        (components.prepare(device, *packing, positions, condition)).await
    }

    /// Runs one complete denoising step over device tensors.
    pub(crate) async fn denoise(
        &self,
        device: &mut Device,
        step: &Step,
        request: &Request,
    ) -> Result<Output, Error> {
        let components = &self.components;
        let mut state = self.state.lock().await;
        let sample = state.upload(device, step, request.packing).await?;
        let velocities = denoiser::step(&components.denoiser, device, request, &sample).await?;
        state.finish(device, request.packing, velocities).await
    }

    /// Runs the embedding stage over device tensors, returning joint hidden rows and the step's
    /// embedded timesteps.
    pub(crate) async fn embed(
        &self,
        device: &mut Device,
        step: &Step,
        request: &Request,
    ) -> Result<(Tensor, Tensor), Error> {
        let components = &self.components;
        let mut state = self.state.lock().await;
        let sample = state.upload(device, step, request.packing).await?;
        let (hidden, time) =
            denoiser::embed(&components.denoiser, device, request, &sample).await?;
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
        state.finish(device, request.packing, velocities).await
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

impl From<Components> for Model {
    fn from(components: Components) -> Self {
        Self {
            components,
            state: Mutex::new(State::new()),
        }
    }
}

/// The caller has checked the device with [`Model::check_placement`].
impl Tree for Model {
    type Stored = HostParameters;
    type Staged = HostParameters;

    fn stage(stored: HostParameters) -> Result<HostParameters, Error> {
        Ok(stored)
    }

    /// Uploads every component, releasing its host memory once uploaded, and primes its entries.
    fn load(stored: HostParameters, device: &mut Device) -> Result<Self, Error> {
        Components::place(stored, device).map(Self::from)
    }

    fn upload(staged: &HostParameters, device: &mut Device) -> Result<Self, Error> {
        Self::load(staged.clone(), device)
    }

    fn download(&self, device: &mut Device) -> Result<HostParameters, Error> {
        self.components.to_host(device)
    }
}

/// A pipeline's documents name the prefix of each component, so an update has none of its own.
impl Update for Model {
    type Delta = parameters::Delta;

    fn restage(
        staged: &HostParameters,
        updates: HostTensors<'_>,
        _: &str,
        _: Option<Quantization>,
    ) -> Result<HostParameters, Error> {
        updates.read(|source| staged.replace(source))
    }

    fn delta(
        &self,
        updates: HostTensors<'_>,
        _: &str,
        _: Option<Quantization>,
    ) -> Result<parameters::Delta, Error> {
        updates.read(|source| self.components.parse_delta(source))
    }

    fn replace(&self, delta: &parameters::Delta, device: &mut Device) -> Result<Self, Error> {
        self.components.replace(device, delta).map(Self::from)
    }

    fn overwrite(&mut self, delta: &parameters::Delta, device: &mut Device) -> Result<(), Error> {
        self.components.overwrite(device, delta)
    }
}

/// Pinned host memory that one step's media pass through on their way between the packed rows of
/// the chips and the framework's.
struct State {
    video: Staging,
    audio: Staging,
}

impl State {
    fn new() -> Self {
        Self {
            video: Staging::new::<VideoRows, Patch>(),
            audio: Staging::new::<AudioRows, AudioLatent>(),
        }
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
    fn new<R: AxisName, W: AxisName>() -> Self {
        let bytes = PARTS * R::SIZE * W::SIZE * size_of::<f32>();
        Self {
            rows: HostBuffer::zero(bytes),
            velocities: HostBuffer::zero(bytes),
        }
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
            self.velocities = HostBuffer::zero(self.velocities.len());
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
