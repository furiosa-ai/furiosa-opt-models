//! Framework component calls sharing one H3 pipeline, prompt memo and pinned media staging.
//!
//! Tokenization, schedules, solver steps and media packaging belong to the framework. This
//! adapter delegates encoding, denoising and decoding to the core. Component views must retain
//! an `Arc<Pipeline>` and use this same owner.

use super::{
    audio, cache, denoiser, flight::Flight, layout::Layout, pipeline, text, video, weights,
};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::model::diffusion::{SharedDevice, block_on};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    embeddings::{Chips, Condition, Latent, Patch, Width},
    packing::{Capacity, DEFAULT_GATHER_ROWS, DEFAULT_MAX_TEXT, Modality},
};
use furiosa_opt_kernels::tensor::axis::Rows;
use furiosa_opt_std::prelude::*;
use std::{
    fmt, io,
    sync::{Arc, PoisonError},
    thread::{self, ThreadId},
};
use tokio::sync::{Mutex, OwnedMutexGuard};

impl weights::Prepared {
    /// Prime component entries and measure their allocations before sizing the encoder.
    /// All components share the supplied four-chip `device` context.
    pub(crate) async fn place(self, device: SharedDevice) -> Result<Arc<Pipeline>, Error> {
        if device.placement().chips.len() != Chips::SIZE || device.placement().pes != (0..8) {
            return Err(invalid(
                "H3 requires four chips with all eight PEs per chip",
            ));
        }
        // Allocate staging before device placement so a page-lock refusal leaves no placed
        // core behind. It remains the same storage for every component call's lifetime.
        let state = State {
            memo: None,
            video: Staging::new::<VideoRows, Patch>()?,
            audio: Staging::new::<AudioRows, Latent>()?,
        };
        let core = Core::from_prepared(
            self,
            device,
            text::Limits {
                bytes: usize::MAX,
                beside: 0,
            },
        )?;
        Ok(Arc::new(Pipeline {
            core,
            state: Arc::new(Mutex::new(state)),
            decision: Decision::default(),
        }))
    }
}

/// Serialized framework component facade retaining the complete four-chip core.
pub(crate) struct Pipeline {
    core: Arc<Core>,
    // Serialize component calls; the SharedDevice lock is never held across core await points.
    state: Arc<Mutex<State>>,
    decision: Decision,
}

// SharedDevice locks only submissions and synchronous DMA boundaries; completion waits release it.
impl Pipeline {
    /// The size, as the hub spells it.
    pub(crate) const SIZE: &'static str = "FL2VA";

    pub(crate) const CHIPS: usize = Chips::SIZE;

    /// Checks that this pipeline serves `source` and returns the prefix its tensors are read under.
    pub(crate) fn match_checkpoint(source: &Checkpoint) -> Result<&'static str, Error> {
        if source.config()["_class_name"].as_str() != Some("MiniMaxH3Pipeline") {
            return Err(Error::InvalidData {
                name: "config.json:_class_name".into(),
                reason: "expected MiniMaxH3Pipeline".into(),
            });
        }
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

    /// The same shared context used by all components; a view must also retain this facade.
    pub(crate) fn device(&self) -> &SharedDevice {
        self.core.device()
    }

    /// Other threads queue normally; the synchronous policy must not wait on its own call.
    async fn state(&self) -> Result<OwnedMutexGuard<State>, Error> {
        self.decision.check()?;
        Ok(Arc::clone(&self.state).lock_owned().await)
    }

    /// Check, pack and upload framework operands explicitly, under the same state and core
    /// admission leases that remain owned by the consuming device call and its result.
    pub(crate) async fn prepare(self: &Arc<Self>, input: Input) -> Result<PreparedStep, Error> {
        let mut state = self.state().await?;
        let Checked {
            layout,
            input,
            positions,
            key,
        } = Checked::new(input)?;
        if state.memo.as_ref().is_none_or(|memo| memo.key != key) {
            // Release the prior retained region BEFORE preparing its replacement. Preparation
            // can fail or be cancelled with the memo empty; it never contains a partial entry.
            state.memo = None;
            let request = self
                .core
                .prepare_encoded(layout.plan(), &positions, &input.prompt)
                .await?;
            state.memo = Some(Memo {
                key,
                request: request.retain(),
                cache: None,
            });
        }
        let request = state
            .memo
            .as_ref()
            .expect("completed memo above")
            .request
            .resume()
            .await;
        state
            .video
            .split::<VideoRows>(&layout, &input.video, Modality::Video, Patch::SIZE)?;
        state
            .audio
            .split::<AudioRows>(&layout, &input.audio, Modality::Audio, Latent::SIZE)?;
        let times = upload_times(self.device(), input.times)?;
        let video = state.video.upload::<VideoRows, Patch>(self.device())?;
        let audio = state.audio.upload::<AudioRows, Latent>(self.device())?;
        Ok(PreparedStep {
            call: StepLease {
                request,
                state,
                owner: Arc::clone(self),
                layout,
                video_mask: input.video_mask,
                audio_mask: input.audio_mask,
            },
            times,
            video,
            audio,
        })
    }

    /// Check and upload formatted token IDs, retaining exclusive call admission.
    pub(crate) async fn prepare_text(
        self: &Arc<Self>,
        tokens: &[i32],
    ) -> Result<PreparedText, Error> {
        let mut state = self.state().await?;
        if let Some(memo) = &mut state.memo {
            memo.cache = None;
        }
        let (prepared, lease) = self.core.prepare_text(tokens).await?;
        Ok(PreparedText {
            prepared,
            call: Call::new(self, state, lease),
        })
    }

    /// Shape and frame-count refusals precede admission and the first group's upload.
    pub(crate) async fn prepare_video(
        self: &Arc<Self>,
        shape: &[usize],
        values: Vec<f32>,
        frame_num: Option<usize>,
        process_image: bool,
    ) -> Result<PreparedVideo, Error> {
        let state = self.state().await?;
        let input = video::Input::new(shape, values, frame_num, process_image)?;
        let shape = input.output_shape();
        let (prepared, lease) = self.core.prepare_video(input).await?;
        Ok(PreparedVideo {
            prepared,
            call: Call::new(self, state, lease),
            shape,
        })
    }

    /// Check and upload waveform latents before any decoder launch.
    pub(crate) async fn prepare_audio(
        self: &Arc<Self>,
        shape: &[usize],
        values: &[f32],
    ) -> Result<PreparedAudio, Error> {
        let state = self.state().await?;
        let input = audio::Latents::new(shape, values)?;
        let (prepared, lease) = self.core.prepare_audio(input).await?;
        Ok(PreparedAudio {
            prepared,
            call: Call::new(self, state, lease),
        })
    }

    /// Release retained cache rows at a new generation boundary, keeping prepared prompt data.
    pub(crate) async fn reset_cache(&self) -> Result<(), Error> {
        let mut state = self.state().await?;
        if let Some(memo) = &mut state.memo {
            memo.cache = None;
        }
        Ok(())
    }
}

/// The policy runs synchronously while `Pipeline::state` is held. Keep its thread separately
/// so checking reentry never waits for that state. A caller on another thread still queues on
/// the ordinary async mutex. Clear the owner on success, error or unwind.
#[derive(Default)]
struct Decision {
    owner: std::sync::Mutex<Option<ThreadId>>,
}

impl Decision {
    fn check(&self) -> Result<(), Error> {
        if *self.owner.lock().unwrap_or_else(PoisonError::into_inner)
            == Some(thread::current().id())
        {
            return Err(io::Error::other(
                "H3 component calls cannot reenter the same pipeline from its TeaCache decision callback",
            )
            .into());
        }
        Ok(())
    }

    fn call<T>(&self, decide: impl FnOnce() -> T) -> T {
        struct Clear<'a>(&'a std::sync::Mutex<Option<ThreadId>>);
        impl Drop for Clear<'_> {
            fn drop(&mut self) {
                *self.0.lock().unwrap_or_else(PoisonError::into_inner) = None;
            }
        }
        *self.owner.lock().unwrap_or_else(PoisonError::into_inner) = Some(thread::current().id());
        let _clear = Clear(&self.owner);
        decide()
    }
}

struct State {
    memo: Option<Memo>,
    video: Staging,
    audio: Staging,
}

struct Memo {
    key: Key,
    request: Retained,
    cache: Option<Arc<cache::Retained<JointRows>>>,
}

/// Prompt equality compares BF16 bits, including NaNs. Finite positions use FP64 value
/// equality, including +0 == -0; padding positions participate in the key.
/// The validated prompt length determines canonical modality rows, so need no second copy.
#[derive(PartialEq)]
struct Key {
    prompt: Vec<u16>,
    positions: Vec<[f64; 3]>,
}

/// Owned host operands from the caller. Media timesteps and update masks already express the
/// requested operation. Preparation checks their geometry against the compiled pipeline
/// before uploading them.
#[derive(Clone, Debug, PartialEq)]
pub struct Input {
    pub text_rows: Vec<usize>,
    pub audio_rows: Vec<usize>,
    pub video_rows: Vec<usize>,
    pub selected_video: Vec<usize>,
    pub bounds: Vec<usize>,
    pub sequence: usize,
    pub prompt: Vec<bf16>,
    pub prompt_shape: [usize; 2],
    pub positions: Vec<[f64; 3]>,
    /// Video, then audio. These are the caller's effective FP32 media times.
    pub times: [f32; 2],
    /// Contiguous FP32 [sequence, Patch::SIZE], with the leading singleton batch removed.
    pub video: Vec<f32>,
    pub video_shape: [usize; 2],
    /// Contiguous FP32 [sequence, Latent::SIZE], with the leading singleton batch removed.
    pub audio: Vec<f32>,
    pub audio_shape: [usize; 2],
    pub video_mask: Vec<bool>,
    pub audio_mask: Vec<bool>,
}

/// Uploaded device operands and the exclusive call owner; consuming forward uploads no media.
pub struct PreparedStep {
    call: StepLease,
    times: denoiser::Times,
    video: denoiser::Video<VideoRows>,
    audio: denoiser::Audio<AudioRows>,
}

// Retire core admission before unlocking staging, on every success/error/cancellation path.
struct StepLease {
    request: Request,
    state: OwnedMutexGuard<State>,
    owner: Arc<Pipeline>,
    layout: Layout,
    video_mask: Vec<bool>,
    audio_mask: Vec<bool>,
}

impl PreparedStep {
    pub async fn forward(self) -> Result<Output, Error> {
        self.forward_with::<fn(Option<(f32, f32)>) -> Result<bool, Error>>(None)
            .await
    }

    pub async fn forward_cached<F>(self, decide: F) -> Result<Output, Error>
    where
        F: FnMut(Option<(f32, f32)>) -> Result<bool, Error> + Send,
    {
        self.forward_with(Some(decide)).await
    }

    async fn forward_with<F>(self, mut decide: Option<F>) -> Result<Output, Error>
    where
        F: FnMut(Option<(f32, f32)>) -> Result<bool, Error> + Send,
    {
        let Self {
            mut call,
            times,
            video,
            audio,
        } = self;
        // Preparation can be discarded without invalidating the prior cache. Once numerical
        // cache work begins, only successful explicit conversion may publish its replacement.
        let previous = call
            .state
            .memo
            .as_mut()
            .expect("completed memo")
            .cache
            .take();
        let (pending, next_cache) = if let Some(decide) = &mut decide {
            let elements = call.layout.sequence() * Width::SIZE;
            let (flight, retained) = call
                .request
                .forward_cached(times, video, audio, previous, |statistics| {
                    call.owner
                        .decision
                        .call(|| decide(statistics.map(|s| s.means(elements))))
                })
                .await?;
            (Pending::Cached(Box::new(flight)), Some(retained))
        } else {
            drop(previous);
            (
                Pending::Uncached(Box::new(call.request.forward(times, video, audio).await?)),
                None,
            )
        };
        Ok(Output {
            pending,
            call,
            next_cache,
        })
    }
}

enum Pending {
    Uncached(Box<Flight<denoiser::Workspace<JointRows, KeySpans, TextRows, AudioRows, VideoRows>>>),
    Cached(Box<Flight<cache::Workspace<JointRows, KeySpans, TextRows, AudioRows, VideoRows>>>),
}

/// Accepted device velocities. Readiness never publishes TeaCache or releases the call lease.
pub struct Output {
    pending: Pending,
    call: StepLease,
    next_cache: Option<Arc<cache::Retained<JointRows>>>,
}

impl Output {
    pub async fn wait(&self) -> Result<(), Error> {
        match &self.pending {
            Pending::Uncached(flight) => flight.wait().await,
            Pending::Cached(flight) => flight.wait().await,
        }
    }

    /// Download video then audio and apply the original checked gather before committing cache.
    pub async fn to_host(self) -> Result<HostOutput, Error> {
        let Self {
            pending,
            mut call,
            next_cache,
        } = self;
        let rows = match pending {
            Pending::Uncached(flight) => (*flight).finish().await?,
            Pending::Cached(flight) => (*flight).finish().await?,
        };
        let [video, audio]: [HbmBuffer; 2] = rows
            .try_into()
            .map_err(|_| io::Error::other("H3 heads returned an invalid media output count"))?;
        let video =
            denoiser::Video::<VideoRows>::try_from(video).map_err(Error::device("pipeline"))?;
        let audio =
            denoiser::Audio::<AudioRows>::try_from(audio).map_err(Error::device("pipeline"))?;
        call.state.video.download(call.owner.device(), video)?;
        call.state.audio.download(call.owner.device(), audio)?;
        let video = call.layout.gather::<VideoRows>(
            call.state.video.values()?,
            Modality::Video,
            Patch::SIZE,
            &call.video_mask,
        )?;
        let audio = call.layout.gather::<AudioRows>(
            call.state.audio.values()?,
            Modality::Audio,
            Latent::SIZE,
            &call.audio_mask,
        )?;
        let output = HostOutput {
            video,
            video_shape: [call.layout.selected_video().len(), Patch::SIZE],
            audio,
            audio_shape: [call.layout.rows(Modality::Audio).len(), Latent::SIZE],
        };
        drop(call.request);
        call.state.memo.as_mut().expect("completed memo").cache = next_cache;
        Ok(output)
    }
}

/// Completed FP32 velocities in exactly the framework's selected order and shapes.
#[derive(Clone, Debug, PartialEq)]
pub struct HostOutput {
    pub video: Vec<f32>,
    pub video_shape: [usize; 2],
    pub audio: Vec<f32>,
    pub audio_shape: [usize; 2],
}

// Field order releases core admission before another call can acquire the staging/state owner.
struct Call {
    _lease: OwnedMutexGuard<()>,
    _state: OwnedMutexGuard<State>,
    owner: Arc<Pipeline>,
}

impl Call {
    fn new(
        owner: &Arc<Pipeline>,
        state: OwnedMutexGuard<State>,
        lease: OwnedMutexGuard<()>,
    ) -> Self {
        Self {
            _lease: lease,
            _state: state,
            owner: Arc::clone(owner),
        }
    }
}

/// Uploaded text operands and the call lease consumed by encoding.
pub struct PreparedText {
    prepared: text::Prepared,
    call: Call,
}

impl PreparedText {
    pub async fn forward(self) -> Result<Encoded, Error> {
        let Self { prepared, call } = self;
        let rows = call.owner.core.encode(prepared).await?;
        Ok(Encoded { rows, call })
    }
}

/// Separate device rows retaining final readers, streamed-layer cleanup and call admission.
/// Conversion or drop retires those owners before another component can reuse the pipeline.
pub struct Encoded {
    rows: text::Output,
    call: Call,
}

impl Encoded {
    pub async fn wait(&self) -> Result<(), Error> {
        self.rows.wait().await
    }

    /// Values in each encoder row.
    pub fn width(&self) -> usize {
        Condition::SIZE
    }

    pub async fn to_host(self) -> Result<Vec<bf16>, Error> {
        let Self { rows, call } = self;
        call.owner.core.download_encoded(rows.finish().await?)
    }
}

/// Uploaded audio latents and the call lease consumed by decoding.
pub struct PreparedAudio {
    prepared: audio::Prepared,
    call: Call,
}

impl PreparedAudio {
    pub async fn forward(self) -> Result<AudioOutput, Error> {
        let Self { prepared, call } = self;
        let waveform = call.owner.core.decode_audio(prepared).await?;
        Ok(AudioOutput { waveform, call })
    }
}

pub struct AudioOutput {
    waveform: audio::Output,
    call: Call,
}

impl AudioOutput {
    pub async fn wait(&self) -> Result<(), Error> {
        self.waveform.wait().await
    }

    pub async fn to_host(self) -> Result<Decoded<3>, Error> {
        let Self { waveform, call } = self;
        Ok(Decoded {
            values: waveform.to_host(call.owner.device()).await?,
            shape: audio::OUTPUT_SHAPE,
        })
    }
}

/// The checked video input, first uploaded group and exclusive decoding lease.
pub struct PreparedVideo {
    prepared: video::Prepared,
    call: Call,
    shape: [usize; 5],
}

impl PreparedVideo {
    pub async fn forward(self) -> Result<VideoDecoding, Error> {
        let Self {
            prepared,
            call,
            shape,
        } = self;
        let stream = call.owner.core.decode_video(prepared).await?;
        Ok(VideoDecoding {
            stream,
            call,
            shape,
        })
    }
}

/// Ongoing two-slot decode; final frames exist only after its ordered CPU stitching completes.
pub struct VideoDecoding {
    stream: video::Decoding,
    call: Call,
    shape: [usize; 5],
}

impl VideoDecoding {
    /// Wait for the current group only; this does not advance the decoding stream.
    pub async fn wait(&self) -> Result<(), Error> {
        self.stream.wait().await
    }

    pub async fn to_host(self) -> Result<Decoded<5>, Error> {
        let Self {
            stream,
            call,
            shape,
        } = self;
        Ok(Decoded {
            values: call.owner.core.finish_video(stream).await?,
            shape,
        })
    }
}

/// Completed decoder values with the component's explicit output shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Decoded<const N: usize> {
    pub values: Vec<f32>,
    pub shape: [usize; N],
}

/// Prints a handle's name alone, as its device rows hold no value to show on the host.
macro_rules! opaque {
    ($($handle:ident),+ $(,)?) => {$(
        impl fmt::Debug for $handle {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.debug_struct(stringify!($handle)).finish_non_exhaustive()
            }
        }
    )+};
}

opaque!(
    PreparedStep,
    Output,
    PreparedText,
    Encoded,
    PreparedAudio,
    AudioOutput,
    PreparedVideo,
    VideoDecoding,
);

// One compiled profile; runtime valid counts and geometry still belong to the generic core.
// The core's checked constructor verifies these allocations against the maximum packing plan.
type JointRows = Rows<{ DEFAULT_GATHER_ROWS }>;
type KeySpans = Rows<20>;
type TextRows = Rows<512>;
type AudioRows = Rows<128>;
type VideoRows = Rows<9344>;
type Core =
    pipeline::Pipeline<{ DEFAULT_MAX_TEXT }, JointRows, KeySpans, TextRows, AudioRows, VideoRows>;
type Request =
    pipeline::Request<{ DEFAULT_MAX_TEXT }, JointRows, KeySpans, TextRows, AudioRows, VideoRows>;
type Retained =
    pipeline::Retained<{ DEFAULT_MAX_TEXT }, JointRows, KeySpans, TextRows, AudioRows, VideoRows>;

/// All host contracts are checked before preparation can upload even the prompt. The core
/// checks FP32 rotary phases with the checkpoint's theta before its first transfer as well.
struct Checked {
    layout: Layout,
    input: Input,
    positions: Vec<[f64; 3]>,
    key: Key,
}

impl Checked {
    fn new(mut input: Input) -> Result<Self, Error> {
        let layout = Layout::parse(
            Capacity::default(),
            (
                std::mem::take(&mut input.text_rows),
                std::mem::take(&mut input.audio_rows),
                std::mem::take(&mut input.video_rows),
                std::mem::take(&mut input.selected_video),
            ),
            &input.bounds,
            input.sequence,
        )?;
        let text = layout.plan().text_tokens();
        if input.prompt_shape != [text, Condition::SIZE]
            || input.prompt.len() != text * Condition::SIZE
        {
            return Err(invalid(
                "prompt must contain one BF16 [5120] row per valid text token",
            ));
        }
        if input.times.iter().any(|time| !time.is_finite()) {
            return Err(invalid("video and audio timesteps must be finite FP32"));
        }
        let positions = layout.positions(&input.positions)?;
        for (name, shape, values, width) in [
            ("video", input.video_shape, &input.video, Patch::SIZE),
            ("audio", input.audio_shape, &input.audio, Latent::SIZE),
        ] {
            if shape != [layout.sequence(), width]
                || layout.sequence().checked_mul(width) != Some(values.len())
            {
                return Err(invalid(format!(
                    "{name} must be contiguous FP32 [{}, {width}]",
                    layout.sequence(),
                )));
            }
        }
        if input.video_mask.len() != layout.selected_video().len()
            || input.audio_mask.len() != layout.rows(Modality::Audio).len()
        {
            return Err(invalid(
                "effective update masks must cover exactly the selected media rows",
            ));
        }
        let key = Key {
            prompt: input.prompt.iter().map(|value| value.to_bits()).collect(),
            positions: std::mem::take(&mut input.positions),
        };
        Ok(Self {
            layout,
            input,
            positions,
            key,
        })
    }
}

/// One modality's fixed, page-locked four-part input and output storage. No full media image is
/// allocated or copied through a temporary pageable buffer on each step.
struct Staging {
    rows: HostBuffer,
    // Failed reads discard their potentially poisoned target; a later call pins a replacement.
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
        layout: &Layout,
        source: &[f32],
        modality: Modality,
        width: usize,
    ) -> Result<(), Error> {
        let target = bytemuck::try_cast_slice_mut::<u8, f32>(&mut self.rows)
            .map_err(|error| io::Error::other(format!("pinned FP32 staging: {error:?}")))?;
        layout.split_into::<R>(source, modality, width, target)
    }

    fn upload<R: AxisName, W: AxisName>(
        &self,
        device: &SharedDevice,
    ) -> Result<HbmTensor<f32, Chips, m![R, W]>, Error> {
        device.with_device(|device| {
            // Allocate the device target before copying from the reusable pinned host rows.
            // DMA completes synchronously with both source and target owners still alive.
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
        })
    }

    fn download<R: AxisName, W: AxisName>(
        &mut self,
        device: &SharedDevice,
        tensor: HbmTensor<f32, Chips, m![R, W]>,
    ) -> Result<(), Error> {
        let mut host = match self.velocities.take() {
            Some(host) => host,
            None => pinned::<R, W>()?,
        };
        let source = tensor.into_buffer();
        device.with_device(|device| {
            block_on(
                source
                    .to_host(&mut device.pdma)
                    .output(&mut host)
                    .into_future(),
            )
            .map_err(Error::device("pipeline"))?;
            Ok(())
        })?;
        self.velocities = Some(host);
        Ok(())
    }

    fn values(&self) -> Result<&[f32], Error> {
        let host = self
            .velocities
            .as_ref()
            .expect("successful completed download");
        bytemuck::try_cast_slice::<u8, f32>(host)
            .map_err(|error| io::Error::other(format!("pinned FP32 velocities: {error:?}")).into())
    }
}

fn pinned<R: AxisName, W: AxisName>() -> Result<HostBuffer, Error> {
    HostTensor::<f32, m![{ Chips }, R, W]>::zero()
        .pinned()
        .map(HostTensor::into_buffer)
        .map_err(Error::device("pipeline"))
}

fn upload_times(device: &SharedDevice, times: [f32; 2]) -> Result<denoiser::Times, Error> {
    // In the [64,8] time table, video and audio occupy column zero of rows 0 and 1.
    // All other cells are zero.
    let mut values = vec![0.0_f32; 64 * 8];
    values[0] = times[0];
    values[8] = times[1];
    let host = HostTensor::<f32, m![{ Symbol<Rows<64>> }, 1 # 8]>::from_vec(values);
    device.with_device(|device| {
        let mut target = denoiser::Times::alloc(device).map_err(Error::device("pipeline"))?;
        block_on(
            host.to_hbm(&mut device.pdma)
                .output(&mut target)
                .into_future(),
        )
        .map_err(Error::device("pipeline"))?;
        Ok(target)
    })
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidInput(message.into())
}
