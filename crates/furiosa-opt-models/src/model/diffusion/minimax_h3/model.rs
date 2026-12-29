//! Framework component calls sharing one H3 pipeline, prompt memo and pinned media staging.
//!
//! Tokenization, schedules, solver steps, TeaCache, and media packaging belong to the framework.
//! Component views retain an `Arc<Model>` and execute strictly `Tensor<device::Dram>` inputs and
//! outputs.

use super::{audio, components, denoiser, layout, text, video, weights};
use crate::checkpoint::View;
use crate::model::HbmWeights;
use crate::model::diffusion::{Input, Latent, Output};
use crate::tensor::{PreparedExt, alias};
use crate::work::block_on;
use crate::{Dtype, Error, Tensor, device, host};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    denoiser::DEPTH,
    embeddings::{Chips, Condition, Latent as AudioLatent, Patch, Width},
    packing::{
        AUDIO_TOKENS, Capacity, DEFAULT_GATHER_ROWS, DEFAULT_MAX_TEXT, Modality, Packing,
        VIDEO_TOKENS,
    },
    video as video_kernel,
};
use furiosa_opt_kernels::tensor::axis::Rows;
use furiosa_opt_std::prelude::*;
use std::{fmt, sync::Arc};
use tokio::sync::Mutex;

impl weights::Prepared {
    /// Prime component entries and measure their allocations before sizing the encoder.
    /// The caller has checked `device` with [`Model::check_placement`].
    pub(crate) fn place(self, device: &mut Device) -> Result<Arc<Model>, Error> {
        let state = State {
            memo: None,
            video: Staging::new::<VideoRows, Patch>()?,
            audio: Staging::new::<AudioRows, AudioLatent>()?,
        };
        let core = Core::from_prepared(
            self,
            device,
            text::Limits {
                bytes: usize::MAX,
                beside: 0,
            },
        )?;
        Ok(Arc::new(Model {
            core: HbmWeights::new(core),
            state: Mutex::new(state),
        }))
    }
}

/// Per-step conditioning and embedded timesteps shared across `Embedder`, `Layer`, and `Head`.
pub(crate) struct StepContext {
    state: Arc<Request>,
    time: Arc<denoiser::TimeBuffer>,
}

impl fmt::Debug for StepContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StepContext")
            .field("packing", &self.state.request.packing)
            .field("time", &self.time)
            .finish()
    }
}

/// Framework component facade retaining the complete four-chip core.
pub(crate) struct Model {
    core: HbmWeights<Core>,
    state: Mutex<State>,
}

impl Model {
    /// The size, as the hub spells it.
    pub(crate) const SIZE: &'static str = "FL2VA";

    pub(crate) const CHIPS: usize = Chips::SIZE;

    pub(crate) const DEPTH: usize = DEPTH;

    /// The prefix this pipeline reads the tensors of any checkpoint of its architecture under.
    pub(crate) fn match_checkpoint(_: View<'_>) -> Result<&'static str, Error> {
        Ok("")
    }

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

    /// Downloads the weights of every component into host memory.
    pub(crate) fn to_host(&self, device: &mut Device) -> Result<weights::Prepared, Error> {
        self.core.check()?.to_host(device)
    }

    /// Builds a new placed model from `updates`, aliasing every unchanged HBM leaf zero-copy.
    pub(crate) fn replace(
        &self,
        device: &mut Device,
        updates: View<'_>,
    ) -> Result<Arc<Self>, Error> {
        let state = State {
            memo: None,
            video: Staging::new::<VideoRows, Patch>()?,
            audio: Staging::new::<AudioRows, AudioLatent>()?,
        };
        let core = self.core.replace(|core| {
            let delta = core.parse_delta(updates)?;
            core.replace(device, &delta)
        })?;
        Ok(Arc::new(Self {
            core,
            state: Mutex::new(state),
        }))
    }

    /// Overwrites this placed model's weights in place, refusing shared or torn weights.
    pub(crate) fn overwrite(
        &mut self,
        device: &mut Device,
        updates: View<'_>,
    ) -> Result<(), Error> {
        self.core.check_exclusive()?;
        let delta = self.core.check()?.parse_delta(updates)?;
        self.core.overwrite(|core| core.overwrite(device, &delta))?;
        self.state.get_mut().memo = None;
        Ok(())
    }

    /// Runs one complete denoising step over device tensors.
    pub(crate) async fn denoise(
        &self,
        device: &mut Device,
        input: &Input,
    ) -> Result<Output, Error> {
        let core = self.core.check()?;
        let mut state = self.state.lock().await;
        let (request, sample) = Self::prepare_step(core, &mut state, device, input).await?;
        let packing = request.request.packing;
        let rows = core
            .denoiser()
            .forward(core.denoiser_weights(), device, request, sample)
            .await?;
        Self::finish_velocities(device, &mut state, packing, rows).await
    }

    /// Runs the embedding stage over device tensors, returning joint hidden rows and step context.
    pub(crate) async fn embed(
        &self,
        device: &mut Device,
        input: &Input,
    ) -> Result<(Tensor, Arc<StepContext>), Error> {
        let core = self.core.check()?;
        let mut state = self.state.lock().await;
        let (request, sample) = Self::prepare_step(core, &mut state, device, input).await?;
        let (hidden, time) = core
            .denoiser()
            .embed(
                core.denoiser_weights(),
                device,
                Arc::clone(&request),
                sample,
            )
            .await?;
        let tensor = Tensor::from_hbm(hidden, vec![Chips::SIZE, JointRows::SIZE, Width::SIZE])?;
        Ok((
            tensor,
            Arc::new(StepContext {
                state: request,
                time,
            }),
        ))
    }

    /// Runs one transformer block over sharded hidden rows and step context.
    pub(crate) async fn block(
        &self,
        device: &mut Device,
        index: usize,
        hidden: &Tensor,
        context: &StepContext,
    ) -> Result<Tensor, Error> {
        let core = self.core.check()?;
        let input = checked_hidden(hidden)?;
        let output = core
            .denoiser()
            .block(
                core.denoiser_weights(),
                device,
                index,
                Arc::clone(&context.state),
                Arc::clone(&context.time),
                input,
            )
            .await?;
        Tensor::from_hbm(output, vec![Chips::SIZE, JointRows::SIZE, Width::SIZE])
    }

    /// Runs the final velocity heads over sharded hidden rows and step context.
    pub(crate) async fn head(
        &self,
        device: &mut Device,
        hidden: &Tensor,
        context: &StepContext,
    ) -> Result<Output, Error> {
        let core = self.core.check()?;
        let input = checked_hidden(hidden)?;
        let mut state = self.state.lock().await;
        let packing = context.state.request.packing;
        let rows = core
            .denoiser()
            .head(
                core.denoiser_weights(),
                device,
                Arc::clone(&context.state),
                Arc::clone(&context.time),
                input,
            )
            .await?;
        Self::finish_velocities(device, &mut state, packing, rows).await
    }

    /// Encodes 1D I32 device token IDs `[tokens]` into `[tokens, Condition::SIZE]` BF16 on device.
    pub(crate) async fn encode(
        &self,
        device: &mut Device,
        tokens: &Tensor,
    ) -> Result<Tensor, Error> {
        let core = self.core.check()?;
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
        let host = tokens
            .to_host(device)
            .await
            .map_err(Error::device("text encoder"))?;
        let ids: Vec<i32> = bytemuck::pod_collect_to_vec(host.bytes()?);
        core.encode(device, &ids).await
    }

    /// Decodes FP32 `[1, 24, 37, 48, 84]` device latents into `[1, 3, 124, 768, 1344]` FP32 split
    /// over the chips.
    pub(crate) async fn decode_video(
        &self,
        device: &mut Device,
        latents: &Tensor,
    ) -> Result<Tensor, Error> {
        let core = self.core.check()?;
        if !latents.is_replicated()
            || latents.dtype() != Dtype::F32
            || latents.shape() != video_kernel::tiling::LATENT_SHAPE
        {
            return Err(invalid(
                "video decoding requires float32 [1,24,37,48,84] latents",
            ));
        }
        let host = latents
            .to_host(device)
            .await
            .map_err(Error::device("video decoder"))?;
        let input = video::Input::new(&host)?;
        let shape = input.output_shape();
        let frames = core.video().decode(device, input).await?;
        let host = host_tensor(frames, &shape, Dtype::F32)?;
        // A whole copy a chip does not fit beside the encoder, so split the channel frames.
        let mut output = Tensor::<device::Dram>::sharded(device, shape.to_vec(), 3, Dtype::F32)?;
        host.to_device(device)
            .output(&mut output)
            .await
            .map_err(Error::device("video decoder"))?;
        Ok(output)
    }

    /// Decodes FP32 `[2, 32, 207]` device latents into `[2, 1, 165600]` FP32 waveform on device.
    pub(crate) async fn decode_audio(
        &self,
        device: &mut Device,
        latents: &Tensor,
    ) -> Result<Tensor, Error> {
        let core = self.core.check()?;
        if !latents.is_replicated()
            || latents.dtype() != Dtype::F32
            || latents.shape() != audio::INPUT_SHAPE
        {
            return Err(invalid(
                "audio decode requires contiguous float32 [2,32,207]",
            ));
        }
        let host = latents
            .to_host(device)
            .await
            .map_err(Error::device("audio decoder"))?;
        let latents = audio::Latents::new(&host)?;
        let samples = core.audio().decode(device, latents).await?;
        let host = host_tensor(f32::to_buf(&samples), &audio::OUTPUT_SHAPE, Dtype::F32)?;
        host.to_device(device)
            .await
            .map_err(Error::device("audio decoder"))
    }

    async fn prepare_step(
        core: &Core,
        state: &mut State,
        device: &mut Device,
        input: &Input,
    ) -> Result<(Arc<Request>, denoiser::Sample<AudioRows, VideoRows>), Error> {
        let step = Checked::new(device, input).await?;
        let State { memo, video, audio } = state;
        let current = match memo.take().filter(|memo| memo.key == step.key) {
            Some(current) => current,
            None => Memo {
                request: core
                    .prepare(device, step.packing, &step.positions, &input.condition)
                    .await?,
                key: step.key,
            },
        };
        let memo = memo.insert(current);
        video.split::<VideoRows>(step.packing, &step.video, Modality::Video, Patch::SIZE)?;
        audio.split::<AudioRows>(
            step.packing,
            &step.audio,
            Modality::Audio,
            AudioLatent::SIZE,
        )?;
        let sample = denoiser::Sample {
            times: upload_times(device, step.times)?,
            video: video.upload::<VideoRows, Patch>(device)?,
            audio: audio.upload::<AudioRows, AudioLatent>(device)?,
        };
        Ok((Arc::clone(&memo.request), sample))
    }

    async fn finish_velocities(
        device: &mut Device,
        state: &mut State,
        packing: Packing,
        rows: Vec<HbmBuffer>,
    ) -> Result<Output, Error> {
        let [video_rows, audio_rows]: [HbmBuffer; 2] = rows.try_into().map_err(|_| {
            Error::Internal("H3 heads returned an invalid media output count".into())
        })?;
        state.video.download(
            device,
            denoiser::Video::<VideoRows>::try_from(video_rows)
                .map_err(Error::device("pipeline"))?,
        )?;
        state.audio.download(
            device,
            denoiser::Audio::<AudioRows>::try_from(audio_rows)
                .map_err(Error::device("pipeline"))?,
        )?;
        let video = layout::gather::<VideoRows>(
            packing,
            state.video.values()?,
            Modality::Video,
            Patch::SIZE,
        )?;
        let audio = layout::gather::<AudioRows>(
            packing,
            state.audio.values()?,
            Modality::Audio,
            AudioLatent::SIZE,
        )?;
        let video = upload_replicated(
            device,
            f32::to_buf(&video),
            &[VIDEO_TOKENS, Patch::SIZE],
            Dtype::F32,
            "pipeline",
        )?;
        let audio = upload_replicated(
            device,
            f32::to_buf(&audio),
            &[AUDIO_TOKENS, AudioLatent::SIZE],
            Dtype::F32,
            "pipeline",
        )?;
        Ok(Output::AudioVideo { video, audio })
    }
}

struct State {
    memo: Option<Memo>,
    video: Staging,
    audio: Staging,
}

struct Memo {
    key: Key,
    request: Arc<Request>,
}

/// Prompt equality compares BF16 bits, including NaNs. Finite positions use FP64 value equality.
#[derive(PartialEq)]
struct Key {
    prompt: Vec<u16>,
    positions: Vec<[f64; 3]>,
}

type JointRows = Rows<{ DEFAULT_GATHER_ROWS }>;
type KeySpans = Rows<20>;
type TextRows = Rows<512>;
type AudioRows = Rows<128>;
type VideoRows = Rows<9344>;
type Core = components::Components<
    { DEFAULT_MAX_TEXT },
    JointRows,
    KeySpans,
    TextRows,
    AudioRows,
    VideoRows,
>;
type Request = denoiser::State<JointRows, KeySpans, TextRows, AudioRows, VideoRows>;

struct Checked {
    packing: Packing,
    times: [f32; 2],
    positions: Vec<[f64; 3]>,
    video: Vec<f32>,
    audio: Vec<f32>,
    key: Key,
}

impl Checked {
    fn validate_shapes(input: &Input) -> Result<(Packing, &Tensor, &Tensor, &Tensor), Error> {
        check_replicated(&input.time, "time")?;
        if input.time.dtype() != Dtype::F32 || input.time.shape() != [2] {
            return Err(invalid(format!(
                "time must be F32 [2], not {} {:?}",
                input.time.dtype(),
                input.time.shape()
            )));
        }
        check_replicated(&input.condition, "condition")?;
        let tokens = rows(&input.condition, "condition", Dtype::Bf16, Condition::SIZE)?;
        let packing = Capacity::default().pack(tokens)?;
        let Latent::AudioVideo {
            video,
            audio,
            position,
        } = &input.latent
        else {
            return Err(Error::Unsupported {
                name: "latent".into(),
                reason: "H3 denoiser requires AudioVideo latents".into(),
            });
        };
        check_replicated(video, "video")?;
        check_replicated(audio, "audio")?;
        check_replicated(position, "position")?;
        if rows(video, "video", Dtype::F32, Patch::SIZE)? != VIDEO_TOKENS {
            return Err(invalid(format!(
                "video must be F32 [{VIDEO_TOKENS}, {}], not {} {:?}",
                Patch::SIZE,
                video.dtype(),
                video.shape()
            )));
        }
        if rows(audio, "audio", Dtype::F32, AudioLatent::SIZE)? != AUDIO_TOKENS {
            return Err(invalid(format!(
                "audio must be F32 [{AUDIO_TOKENS}, {}], not {} {:?}",
                AudioLatent::SIZE,
                audio.dtype(),
                audio.shape()
            )));
        }
        if rows(position, "position", Dtype::F64, 3)? != packing.key_count() {
            return Err(invalid(format!(
                "position must be F64 [{}, 3], not {} {:?}",
                packing.key_count(),
                position.dtype(),
                position.shape()
            )));
        }
        Ok((packing, video, audio, position))
    }

    async fn new(device: &mut Device, input: &Input) -> Result<Self, Error> {
        let (packing, video, audio, position) = Self::validate_shapes(input)?;
        let time_host = input
            .time
            .to_host(device)
            .await
            .map_err(Error::device("pipeline"))?;
        let times: Vec<f32> = bytemuck::pod_collect_to_vec(time_host.bytes()?);
        let times: [f32; 2] = times
            .try_into()
            .expect("validated [2] F32 time tensor holds two values");
        if times.iter().any(|time| !time.is_finite()) {
            return Err(invalid("video and audio timesteps must be finite FP32"));
        }
        let cond_host = input
            .condition
            .to_host(device)
            .await
            .map_err(Error::device("pipeline"))?;
        let pos_host = position
            .to_host(device)
            .await
            .map_err(Error::device("pipeline"))?;
        let raw_positions: Vec<[f64; 3]> = bytemuck::pod_collect_to_vec(pos_host.bytes()?);
        let positions = layout::positions(packing, &raw_positions)?;
        let video_host = video
            .to_host(device)
            .await
            .map_err(Error::device("pipeline"))?;
        let audio_host = audio
            .to_host(device)
            .await
            .map_err(Error::device("pipeline"))?;
        let key = Key {
            prompt: bytemuck::pod_collect_to_vec(cond_host.bytes()?),
            positions: raw_positions,
        };
        Ok(Self {
            packing,
            times,
            positions,
            video: bytemuck::pod_collect_to_vec(video_host.bytes()?),
            audio: bytemuck::pod_collect_to_vec(audio_host.bytes()?),
            key,
        })
    }
}

fn check_replicated(tensor: &Tensor, name: &str) -> Result<(), Error> {
    if !tensor.is_replicated() {
        return Err(invalid(format!("{name} must be replicated across chips")));
    }
    Ok(())
}

fn rows(tensor: &Tensor, name: &str, dtype: Dtype, width: usize) -> Result<usize, Error> {
    match tensor.shape() {
        &[rows, held] if held == width && tensor.dtype() == dtype => Ok(rows),
        shape => Err(invalid(format!(
            "{name} must be {dtype} [rows, {width}], not {} {shape:?}",
            tensor.dtype()
        ))),
    }
}

fn checked_hidden(hidden: &Tensor) -> Result<denoiser::Hidden<JointRows>, Error> {
    let expected = [Chips::SIZE, JointRows::SIZE, Width::SIZE];
    if hidden.dtype() != Dtype::Bf16 || hidden.shape() != expected {
        return Err(invalid(format!(
            "hidden must be BF16 {expected:?}, not {} {:?}",
            hidden.dtype(),
            hidden.shape()
        )));
    }
    let want = (<Chips>::to_value(), <m![JointRows, Width]>::to_value());
    let (chip, element) = hidden.mapping();
    if *chip != want.0 || *element != want.1 {
        return Err(invalid(format!(
            "hidden mapping ({chip}, {element}) does not match ({}, {})",
            want.0, want.1
        )));
    }
    alias(hidden.buffer(), ..).map_err(Error::from)
}

/// Uploads `bytes` to every chip of `device` without repeating the host buffer across chips.
fn upload_replicated(
    device: &mut Device,
    bytes: Vec<u8>,
    shape: &[usize],
    dtype: Dtype,
    path: &'static str,
) -> Result<Tensor<device::Dram>, Error> {
    let host = HostBuffer::from_vec(bytes);
    let mut target = HbmBuffer::alloc(device, host.len()).map_err(Error::device(path))?;
    for chip in 0..usize::from(device.topology().chips) {
        let source = host.slice(..).map_err(Error::device(path))?;
        let slice = target.slice_mut(chip, ..).map_err(Error::device(path))?;
        block_on(device.pdma.to_hbm([(source, slice)]).into_future())
            .map_err(Error::device(path))?;
    }
    Tensor::<device::Dram>::new(device, target, shape.to_vec(), dtype)
}

/// One modality's fixed, page-locked four-part input and output storage.
struct Staging {
    rows: HostBuffer,
    velocities: Option<HostBuffer>,
}

impl Staging {
    fn new<R: AxisName, W: AxisName>() -> Result<Self, Error> {
        Ok(Self {
            rows: pinned::<R, W>()?,
            velocities: Some(pinned::<R, W>()?),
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

    fn upload<R: AxisName, W: AxisName>(
        &self,
        device: &mut Device,
    ) -> Result<HbmTensor<f32, Chips, m![R, W]>, Error> {
        let mut target = HbmTensor::<f32, Chips, m![R, W]>::alloc(device)
            .map_err(Error::device("pipeline"))?
            .into_buffer();
        block_on(
            self.rows
                .to_hbm(&mut device.pdma)
                .output(&mut target)
                .into_future(),
        )
        .map_err(Error::device("pipeline"))?;
        HbmTensor::try_from(target).map_err(Error::device("pipeline"))
    }

    fn download<R: AxisName, W: AxisName>(
        &mut self,
        device: &mut Device,
        tensor: HbmTensor<f32, Chips, m![R, W]>,
    ) -> Result<(), Error> {
        let mut host = match self.velocities.take() {
            Some(host) => host,
            None => pinned::<R, W>()?,
        };
        let source = tensor.into_buffer();
        block_on(
            source
                .to_host(&mut device.pdma)
                .output(&mut host)
                .into_future(),
        )
        .map_err(Error::device("pipeline"))?;
        self.velocities = Some(host);
        Ok(())
    }

    fn values(&self) -> Result<&[f32], Error> {
        let host = self
            .velocities
            .as_ref()
            .expect("successful completed download");
        bytemuck::try_cast_slice::<u8, f32>(host)
            .map_err(|error| Error::Internal(format!("pinned FP32 velocities: {error:?}")))
    }
}

fn pinned<R: AxisName, W: AxisName>() -> Result<HostBuffer, Error> {
    HostTensor::<f32, m![{ Chips }, R, W]>::zero()
        .pinned()
        .map(HostTensor::into_buffer)
        .map_err(Error::device("pipeline"))
}

fn upload_times(device: &mut Device, times: [f32; 2]) -> Result<denoiser::Times, Error> {
    let mut values = vec![0.0_f32; 64 * 8];
    values[0] = times[0];
    values[8] = times[1];
    let host = HostTensor::<f32, m![{ Symbol<Rows<64>> }, 1 # 8]>::from_vec(values);
    let mut target = denoiser::Times::alloc(device).map_err(Error::device("pipeline"))?;
    block_on(
        host.to_hbm(&mut device.pdma)
            .output(&mut target)
            .into_future(),
    )
    .map_err(Error::device("pipeline"))?;
    Ok(target)
}

fn host_tensor(bytes: Vec<u8>, shape: &[usize], dtype: Dtype) -> Result<Tensor<host::Dram>, Error> {
    Tensor::<host::Dram>::new(HostBuffer::from_vec(bytes), shape.to_vec(), dtype)
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidInput(message.into())
}
