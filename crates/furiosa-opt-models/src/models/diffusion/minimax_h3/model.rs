//! The text encoder streams some layers, so placement needs the whole pipeline's memory budget.

use super::components::Components;
use super::request::{Prompt, Request};
use super::{
    AudioRows, HostParameters, Inputs, JointRows, VideoRows, audio, denoiser, layout, video,
};
use crate::checkpoint::Checkpoint;
use crate::models::SHARED;
use crate::models::diffusion::minimax_h3::EulerStep;
use crate::models::diffusion::{Input, Latent, Output, Step};
use crate::registry::erased::HostTensors;
use crate::tensor::{alias, dtype};
use crate::{Dtype, Error, Memory, Tensor, device, host};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    denoiser::DEPTH,
    embeddings::{Chips, Condition, Latent as AudioLatent, Patch, Width},
    packing::{AUDIO_TOKENS, Capacity, DEFAULT_MAX_TEXT, Modality, PARTS, Packing, VIDEO_TOKENS},
};
use furiosa_opt_kernels::ops::pointwise::sum::Total;
use furiosa_opt_kernels::ops::{collective::AllGather, index::gather::Gather};
use furiosa_opt_kernels::tensor::{
    live::Rows,
    parallel::{Parallel, Part},
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HostBuffer;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::Mutex;

axes![
    VideoInputRows = 37297,
    AudioInputRows = 415,
    VideoGatherRows = 37376,
    VideoGatherValues = 3588096,
    AudioGatherRows = 512,
    AudioGatherValues = 16384,
    VideoOutputTokens = 37296,
    AudioOutputTokens = 414
];

pub(crate) enum Model {
    Storage(Checkpoint),
    Host(HostParameters),
    Dram(Placed),
}

pub(crate) struct Placed {
    components: Components,
    state: Mutex<State>,
    // Model-owned scratch is shared across sessions and generations; the guard is held until every
    // submitted denoiser work item has settled.
    workspace: Arc<Mutex<denoiser::Workspace>>,
    ownership: Arc<()>,
    poisoned: Arc<AtomicBool>,
}

/// One request's chip-side H3 latents and prompt across denoising steps.
pub(crate) struct Session {
    model: Arc<Model>,
    request: Arc<Request>,
    sample: Option<denoiser::Sample>,
    state: State,
    decode_offsets: DecodeOffsets,
}

/// Request-specific inverse maps from chip-packed denoiser rows into canonical VAE token rows.
struct DecodeOffsets {
    video: HbmTensor<i32, Chips, m![VideoOutputTokens]>,
    audio: HbmTensor<i32, Chips, m![AudioOutputTokens]>,
}

impl DecodeOffsets {
    async fn new(device: &mut Device, packing: Packing) -> Result<Self, Error> {
        Ok(Self {
            video: upload_gather_offsets::<VideoRows, VideoOutputTokens>(
                device,
                packing,
                Modality::Video,
                Patch::SIZE,
            )
            .await?,
            audio: upload_gather_offsets::<AudioRows, AudioOutputTokens>(
                device,
                packing,
                Modality::Audio,
                AudioLatent::SIZE,
            )
            .await?,
        })
    }
}

impl Session {
    pub(crate) async fn start(
        model: Arc<Model>,
        request: Arc<Request>,
        device: &mut Device,
        video: &Tensor<host::Dram>,
        audio: &Tensor<host::Dram>,
    ) -> Result<Self, Error> {
        let mut state = State::new();
        let sample = state.upload_host(device, &request, video, audio).await?;
        let decode_offsets = DecodeOffsets::new(device, request.packing()).await?;
        Ok(Self {
            model,
            request,
            sample: Some(sample),
            state,
            decode_offsets,
        })
    }

    pub(crate) async fn step(
        &mut self,
        device: &mut Device,
        update: EulerStep,
    ) -> Result<(), Error> {
        update.validate()?;
        let time = [update.video.time, update.audio.time];
        let model = Arc::clone(&self.model);
        let placed = model.loaded()?;
        let request = Arc::clone(&self.request);
        let times = upload_times(device, time).await?;
        let text = request.text(&placed.components.denoiser, device).await?;
        let mut workspace = placed.workspace.lock().await;
        placed.check_healthy()?;
        let mut poison = PoisonOnDrop::new(placed.poisoned.as_ref());
        let mut sample = self
            .sample
            .take()
            .ok_or_else(|| invalid("H3 session is closed"))?;
        sample.times = times;
        let velocity = denoiser::step(
            &placed.components.denoiser,
            device,
            &request,
            text,
            &sample,
            &mut workspace,
        )
        .await?;
        let (video, audio) =
            denoiser::euler(device, (sample.video, sample.audio), velocity, update).await?;
        sample.video = video;
        sample.audio = audio;
        self.sample = Some(sample);
        poison.disarm();
        Ok(())
    }

    pub(crate) async fn to_host(
        &mut self,
        device: &mut Device,
    ) -> Result<(Tensor<host::Dram>, Tensor<host::Dram>), Error> {
        let model = &self.model;
        let request = &self.request;
        let sample = self
            .sample
            .as_ref()
            .ok_or_else(|| invalid("H3 session is closed"))?;
        let _ = model.loaded()?;
        self.state
            .gather(device, request.packing(), &sample.video, &sample.audio)
            .await
    }

    /// Finish the request through both H3 VAEs without materializing denoiser latents on the host.
    pub(crate) async fn decode(
        &mut self,
        device: &mut Device,
    ) -> Result<(Tensor<device::Dram>, Tensor<device::Dram>), Error> {
        let model = Arc::clone(&self.model);
        let sample = self
            .sample
            .as_ref()
            .ok_or_else(|| invalid("H3 session is closed"))?;
        let offsets = &self.decode_offsets;
        let result: Result<_, Error> = async {
            let components = &model.loaded()?.components;
            let video_latents = gather_video(device, &sample.video, &offsets.video)?;
            let audio_latents = gather_audio(device, &sample.audio, &offsets.audio)?;
            let video_latents = components.video.decoder_latent(device, &video_latents)?;
            let audio_latents = components.audio.decoder_latent(device, &audio_latents)?;
            let video = components
                .video
                .decode_packed(device, &video_latents)
                .await?;
            let audio = components
                .audio
                .decode_packed(device, &audio_latents)
                .await?;
            Ok((
                Tensor::from_hbm(video, video::tiling::OUTPUT_SHAPE.to_vec())?,
                Tensor::from_hbm(audio, audio::OUTPUT_SHAPE.to_vec())?,
            ))
        }
        .await;
        match result {
            Ok(output) => Ok(output),
            Err(primary) => Err(super::settle_device_after(device, primary).await),
        }
    }
}

impl Model {
    /// The size, as the hub spells it.
    pub(crate) const SIZE: &'static str = "FL2VA";

    pub(crate) const CHIPS: usize = Chips::SIZE;

    pub(crate) const DEPTH: usize = DEPTH;

    pub(crate) fn loaded(&self) -> Result<&Placed, Error> {
        match self {
            Self::Dram(placed) => {
                placed.check_healthy()?;
                Ok(placed)
            }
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
        let components = Components::place(host, device)?;
        let workspace = Arc::new(Mutex::new(denoiser::Workspace::new(device)?));
        Ok(Self::Dram(Placed {
            components,
            state: Mutex::new(State::new()),
            workspace,
            ownership: Arc::default(),
            poisoned: Arc::new(AtomicBool::new(false)),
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
                    state: Mutex::new(State::new()),
                    workspace: Arc::clone(&placed.workspace),
                    ownership: Arc::clone(&placed.ownership),
                    poisoned: Arc::clone(&placed.poisoned),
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
        placed.poisoned.store(true, Ordering::Release);
        placed.components.overwrite(device, &delta)?;
        placed.poisoned.store(false, Ordering::Release);
        Ok(())
    }
}

impl Placed {
    fn check_healthy(&self) -> Result<(), Error> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(Error::Device(furiosa_opt_std::Error::Poisoned));
        }
        Ok(())
    }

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
        self.check_healthy()?;
        let weights = &self.components.denoiser;
        // The refinement and the step each fit beside the request, so neither runs in the other.
        let text = request.text(weights, device).await?;
        let mut state = self.state.lock().await;
        let sample = state.upload(device, step, request).await?;
        let mut workspace = self.workspace.lock().await;
        self.check_healthy()?;
        let mut poison = PoisonOnDrop::new(self.poisoned.as_ref());
        let velocities =
            denoiser::step(weights, device, request, text, &sample, &mut workspace).await?;
        let output = state.finish(device, request.packing(), velocities).await?;
        poison.disarm();
        Ok(output)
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
        let sample = state.upload(device, step, request).await?;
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

    /// Return the two TeaCache L1 means, transferring only the per-chip scalar partials.
    pub(crate) async fn teacache_statistics(
        &self,
        device: &mut Device,
        current: &Tensor,
        previous: &Tensor,
    ) -> Result<(f32, f32), Error> {
        self.check_healthy()?;
        let current: denoiser::Hidden = placed(current, "current hidden", &HIDDEN)?;
        let previous: denoiser::Hidden = placed(previous, "previous hidden", &HIDDEN)?;
        let (distance, previous_magnitude) =
            denoiser::teacache_statistics(device, &current, &previous).await?;
        let distance = sum_partials(device, &distance).await?;
        let previous_magnitude = sum_partials(device, &previous_magnitude).await?;
        let count = HIDDEN.into_iter().product::<usize>() as f32;
        Ok((
            bf16::from_f32(distance / count).to_f32(),
            bf16::from_f32(previous_magnitude / count).to_f32(),
        ))
    }

    /// Compute a full-transformer BF16 residual between HBM activations.
    pub(crate) async fn teacache_residual(
        &self,
        device: &mut Device,
        current: &Tensor,
        previous: &Tensor,
    ) -> Result<Tensor, Error> {
        self.check_healthy()?;
        let current: denoiser::Hidden = placed(current, "current hidden", &HIDDEN)?;
        let previous: denoiser::Hidden = placed(previous, "previous hidden", &HIDDEN)?;
        let residual = denoiser::teacache_residual(device, &current, &previous).await?;
        Tensor::from_hbm(residual, HIDDEN.to_vec())
    }

    /// Reapply a cached BF16 residual to an HBM probe activation.
    pub(crate) async fn teacache_reuse(
        &self,
        device: &mut Device,
        probe: &Tensor,
        residual: &Tensor,
    ) -> Result<Tensor, Error> {
        self.check_healthy()?;
        let probe: denoiser::Hidden = placed(probe, "probe hidden", &HIDDEN)?;
        let residual: denoiser::Hidden = placed(residual, "cached residual", &HIDDEN)?;
        let reused = denoiser::teacache_reuse(device, &probe, &residual).await?;
        Tensor::from_hbm(reused, HIDDEN.to_vec())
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
        components.encode(device, tokens).await
    }

    /// Decodes FP32 `[1, 24, 37, 48, 84]` device latents into `[1, 3, 124, 768, 1344]` FP32 on HBM.
    pub(crate) async fn decode_video(
        &self,
        device: &mut Device,
        latents: &Tensor,
    ) -> Result<Tensor, Error> {
        check_replicated(latents, "latents")?;
        let frames = self.components.video.decode(device, latents).await?;
        Tensor::<device::Dram>::from_hbm(frames, video::tiling::OUTPUT_SHAPE.to_vec())
    }

    /// Decodes FP32 `[2, 32, 207]` device latents into `[2, 1, 165600]` FP32 waveform on device.
    pub(crate) async fn decode_audio(
        &self,
        device: &mut Device,
        latents: &Tensor,
    ) -> Result<Tensor, Error> {
        check_replicated(latents, "latents")?;
        let samples = self.components.audio.decode(device, latents).await?;
        Tensor::<device::Dram>::from_hbm(samples, audio::OUTPUT_SHAPE.to_vec())
    }
}

/// Prevents reuse of shared HBM after a cancelled future drops accepted device work.
struct PoisonOnDrop<'a> {
    poisoned: &'a AtomicBool,
    armed: bool,
}

impl<'a> PoisonOnDrop<'a> {
    fn new(poisoned: &'a AtomicBool) -> Self {
        Self {
            poisoned,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PoisonOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.poisoned.store(true, Ordering::Release);
        }
    }
}

/// Pinned host buffers for one step's FP32 velocities from the chip-sharded denoiser.
struct State {
    video: Option<VelocityStaging>,
    audio: Option<VelocityStaging>,
}

impl State {
    fn new() -> Self {
        Self {
            video: None,
            audio: None,
        }
    }

    fn ensure_staging(&mut self) -> Result<(), Error> {
        if self.video.is_none() {
            self.video = Some(VelocityStaging::new::<VideoRows, Patch>()?);
        }
        if self.audio.is_none() {
            self.audio = Some(VelocityStaging::new::<AudioRows, AudioLatent>()?);
        }
        Ok(())
    }

    /// Packs request media on-device into the denoiser's chip layout.
    async fn upload(
        &mut self,
        device: &mut Device,
        step: &Step,
        request: &Request,
    ) -> Result<denoiser::Sample, Error> {
        let times = StepTimes::read(device, step).await?.values;
        let Latent::AudioVideo { video, audio } = &step.latent else {
            return Err(Error::Unsupported {
                name: "latent".into(),
                reason: "H3 denoiser requires AudioVideo latents".into(),
            });
        };
        Ok(denoiser::Sample {
            times: upload_times(device, times).await?,
            video: pack_media::<VideoInputRows, VideoRows, Patch>(
                device,
                video,
                VIDEO_TOKENS,
                request.video_offsets(),
                "video",
            )
            .await?,
            audio: pack_media::<AudioInputRows, AudioRows, AudioLatent>(
                device,
                audio,
                AUDIO_TOKENS,
                request.audio_offsets(),
                "audio",
            )
            .await?,
        })
    }

    /// Upload initial host latents directly into their chip-sharded denoiser layout.
    async fn upload_host(
        &mut self,
        device: &mut Device,
        request: &Request,
        video: &Tensor<host::Dram>,
        audio: &Tensor<host::Dram>,
    ) -> Result<denoiser::Sample, Error> {
        validate_media(video, "video", VIDEO_TOKENS, Patch::SIZE)?;
        validate_media(audio, "audio", AUDIO_TOKENS, AudioLatent::SIZE)?;
        let video = video.to_device(device).await?;
        let audio = audio.to_device(device).await?;
        Ok(denoiser::Sample {
            times: upload_times(device, [1.0, 1.0]).await?,
            video: pack_media::<VideoInputRows, VideoRows, Patch>(
                device,
                &video,
                VIDEO_TOKENS,
                request.video_offsets(),
                "video",
            )
            .await?,
            audio: pack_media::<AudioInputRows, AudioRows, AudioLatent>(
                device,
                &audio,
                AUDIO_TOKENS,
                request.audio_offsets(),
                "audio",
            )
            .await?,
        })
    }

    async fn finish(
        &mut self,
        device: &mut Device,
        packing: Packing,
        (video, audio): (denoiser::Video, denoiser::Audio),
    ) -> Result<Output, Error> {
        self.ensure_staging()?;
        let video_staging = self.video.as_mut().expect("video staging was initialized");
        let audio_staging = self.audio.as_mut().expect("audio staging was initialized");
        let video = video_staging.download(device, &video).await?;
        let audio = audio_staging.download(device, &audio).await?;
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

    /// Gather the final sharded latent once, after all denoising steps are complete.
    async fn gather(
        &mut self,
        device: &mut Device,
        packing: Packing,
        video: &denoiser::Video,
        audio: &denoiser::Audio,
    ) -> Result<(Tensor<host::Dram>, Tensor<host::Dram>), Error> {
        self.ensure_staging()?;
        let video_staging = self.video.as_mut().expect("video staging was initialized");
        let audio_staging = self.audio.as_mut().expect("audio staging was initialized");
        let video = video_staging.download(device, video).await?;
        let audio = audio_staging.download(device, audio).await?;
        let video = layout::gather::<VideoRows>(packing, video, Modality::Video, Patch::SIZE)?;
        let audio =
            layout::gather::<AudioRows>(packing, audio, Modality::Audio, AudioLatent::SIZE)?;
        let video = Tensor::<host::Dram>::new(
            HostBuffer::from_vec(f32::to_buf(&video)),
            vec![VIDEO_TOKENS, Patch::SIZE],
            Dtype::F32,
        )?;
        let audio = Tensor::<host::Dram>::new(
            HostBuffer::from_vec(f32::to_buf(&audio)),
            vec![AUDIO_TOKENS, AudioLatent::SIZE],
            Dtype::F32,
        )?;
        Ok((video, audio))
    }
}

fn validate_media(
    tensor: &Tensor<host::Dram>,
    name: &str,
    count: usize,
    width: usize,
) -> Result<(), Error> {
    if tensor.dtype() != Dtype::F32 || tensor.shape() != [count, width] {
        return Err(invalid(format!(
            "{name} must be F32 [{count}, {width}], not {} {:?}",
            tensor.dtype(),
            tensor.shape()
        )));
    }
    let values: &[f32] = bytemuck::try_cast_slice(tensor.bytes()?)
        .map_err(|error| Error::Internal(format!("H3 {name} input bytes: {error:?}")))?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(invalid(format!(
            "{name} must contain only finite FP32 values"
        )));
    }
    Ok(())
}

/// Copy a replicated input tensor into an HBM envelope with a zero sentinel row, then gather it
/// into the request's chip-local row layout. Both copies stay within HBM.
async fn pack_media<SourceRows: AxisName, TargetRows: AxisName, Width: AxisName>(
    device: &mut Device,
    input: &Tensor<device::Dram>,
    count: usize,
    offsets: &HbmTensor<i32, Chips, m![TargetRows]>,
    name: &str,
) -> Result<HbmTensor<f32, Chips, m![TargetRows, Width]>, Error> {
    if !input.is_replicated()
        || input.dtype() != Dtype::F32
        || input.shape() != [count, Width::SIZE]
        || SourceRows::SIZE != count + 1
    {
        return Err(invalid(format!(
            "{name} must be replicated F32 [{count}, {}]",
            Width::SIZE
        )));
    }
    let source: HbmTensor<f32, Chips, m![SourceRows, Width]> =
        super::zeros::<f32, m![SourceRows, Width]>(device).await?;
    let mut storage = source.into_buffer();
    let bytes = count * Width::SIZE * size_of::<f32>();
    device
        .pdma
        .copy([(
            input.buffer().slice(.., ..)?,
            storage.slice_mut(.., ..bytes)?,
        )])
        .await?;
    let source: HbmTensor<f32, Chips, m![SourceRows, Width]> = HbmTensor::try_from(storage)?;
    Ok(Gather.forward(device, (&source, offsets)))
}

/// Timesteps validated from one denoising step's input.
struct StepTimes {
    values: [f32; 2],
}

impl StepTimes {
    /// Validates all step inputs and reads only the two timestep scalars to the host.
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
        Ok(Self { values: times })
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

async fn sum_partials(device: &mut Device, partials: &Total<Chips>) -> Result<f32, Error> {
    let host = partials.to_host::<m![4, 1 # 8]>(&mut device.pdma).await?;
    let values = host.into_vec();
    Ok(values.iter().step_by(8).copied().sum())
}

/// Pinned host storage for FP32 velocity rows downloaded from the chips.
struct VelocityStaging {
    velocities: HostBuffer,
}

impl VelocityStaging {
    fn new<R: AxisName, W: AxisName>() -> Result<Self, Error> {
        let bytes = PARTS * R::SIZE * W::SIZE * size_of::<f32>();
        Ok(Self {
            velocities: HostBuffer::zero(bytes)?,
        })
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

async fn upload_gather_offsets<R: AxisName, O: AxisName>(
    device: &mut Device,
    packing: Packing,
    modality: Modality,
    width: usize,
) -> Result<HbmTensor<i32, Chips, m![O]>, Error> {
    let (count, span_start) = layout::media_geometry::<R>(packing, modality)?;
    let mut offsets = Vec::with_capacity(count);
    for index in 0..count {
        let row = layout::part_row::<R>(packing, modality, index, span_start);
        let offset = row
            .checked_mul(width)
            .and_then(|value| value.checked_mul(size_of::<f32>()))
            .and_then(|value| i32::try_from(value).ok())
            .ok_or_else(|| invalid("H3 inverse media offsets exceed I32"))?;
        offsets.push(offset);
    }
    let values = offsets.repeat(Chips::SIZE);
    Ok(HostTensor::<i32, m![{ Chips }, O]>::from_vec(values)
        .to_hbm(&mut device.pdma)
        .await?)
}

/// All-gather the per-chip FP32 video rows, restore canonical token order on HBM, and replicate the
/// result because the four-chip video decoder consumes the same latent through chip-local gathers.
fn gather_video(
    device: &mut Device,
    video: &denoiser::Video,
    offsets: &HbmTensor<i32, Chips, m![VideoOutputTokens]>,
) -> Result<Tensor<device::Dram>, Error> {
    let parts: HbmTensor<f32, Chips, m![{ Symbol<Part<VideoGatherValues, PARTS>> }]> =
        unsafe { video.view().alias() };
    let gathered = AllGather::<Parallel<PARTS>>::default().forward(device, parts);
    let gathered: HbmTensor<f32, Chips, m![VideoGatherRows, Patch]> = unsafe { gathered.reshape() };
    let values: HbmTensor<f32, Chips, m![VideoOutputTokens, Patch]> =
        Gather.forward(device, (&gathered, offsets));
    Tensor::<device::Dram>::new(
        device,
        values.into_buffer(),
        vec![VIDEO_TOKENS, Patch::SIZE],
        Dtype::F32,
    )
}

/// All-gather chip-packed audio rows and restore stereo/time order for the audio decoder on HBM.
fn gather_audio(
    device: &mut Device,
    audio: &denoiser::Audio,
    offsets: &HbmTensor<i32, Chips, m![AudioOutputTokens]>,
) -> Result<Tensor<device::Dram>, Error> {
    let parts: HbmTensor<f32, Chips, m![{ Symbol<Part<AudioGatherValues, PARTS>> }]> =
        unsafe { audio.view().alias() };
    let gathered = AllGather::<Parallel<PARTS>>::default().forward(device, parts);
    let gathered: HbmTensor<f32, Chips, m![AudioGatherRows, AudioLatent]> =
        unsafe { gathered.reshape() };
    let values: HbmTensor<f32, Chips, m![AudioOutputTokens, AudioLatent]> =
        Gather.forward(device, (&gathered, offsets));
    Tensor::<device::Dram>::new(
        device,
        values.into_buffer(),
        vec![AUDIO_TOKENS, AudioLatent::SIZE],
        Dtype::F32,
    )
}

fn host_tensor(bytes: Vec<u8>, shape: &[usize]) -> Result<Tensor<host::Dram>, Error> {
    Tensor::<host::Dram>::new(HostBuffer::from_vec(bytes), shape.to_vec(), Dtype::F32)
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidInput(message.into())
}
