//! Framework component calls sharing one H3 pipeline, prompt memo and pinned media staging.
//!
//! Tokenization, shifted sigma schedules and solver steps belong to the serving framework. This
//! adapter owns checkpoint-specific packed request geometry and delegates encoding, denoising
//! and decoding to the core. Component views retain an `Arc<Pipeline>` and use this same owner.

use super::{
    audio, cache, denoiser, flight::Flight, layout::Layout, pipeline, text, video, weights,
};
use crate::residency::{SharedDevice, block_on};
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_models::models::Class;
use furiosa_opt_models::models::diffusion::minimax_h3::{
    Inputs, Shifts,
    embeddings::{Chips, Condition, Latent, Patch, Width},
    packing::{
        AUDIO_TOKENS, Capacity, DEFAULT_GATHER_ROWS, DEFAULT_MAX_TEXT, Modality, VIDEO_TOKENS,
    },
};
use furiosa_opt_models::tensor::axis::Rows;
use furiosa_opt_std::prelude::*;
use std::{
    io,
    sync::{Arc, PoisonError},
    thread::{self, ThreadId},
};
use tokio::sync::{Mutex, OwnedMutexGuard};

/// Strictly loaded host weights, before placement on the framework's existing device.
impl Prepared {
    /// Load with already checked component documents, including an in-memory checkpoint.
    pub fn from_inputs(source: &Checkpoint, inputs: Inputs) -> Result<Self, LoadError> {
        let shifts = inputs.config().shifts().clone();
        weights::Prepared::load_with_inputs(source, DEFAULT_MAX_TEXT, inputs)
            .map(|weights| Self { weights, shifts })
    }

    /// Prime component entries and measure their allocations before sizing the encoder.
    /// All components share the supplied four-chip `device` context.
    pub async fn place(self, device: SharedDevice) -> io::Result<Arc<Pipeline>> {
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
            self.weights,
            device,
            text::Limits {
                bytes: usize::MAX,
                beside: 0,
            },
        )
        .await?;
        Ok(Arc::new(Pipeline {
            core,
            shifts: self.shifts,
            state: Arc::new(Mutex::new(state)),
            decision: Decision::default(),
        }))
    }
}

/// Strictly loaded host weights and checkpoint-owned solver shifts.
pub struct Prepared {
    weights: weights::Prepared,
    shifts: Shifts,
}

/// Serialized framework component facade retaining the complete four-chip core.
pub struct Pipeline {
    core: Arc<Core>,
    shifts: Shifts,
    // Serialize component calls. The DeviceContext lock is never held across core await points.
    state: Arc<Mutex<State>>,
    decision: Decision,
}

// The binding drives a complete call outside the DeviceContext mutex. SharedDevice locks only
// submissions and ordinary completed DMA boundaries; completion waits release that lock.
impl Pipeline {
    pub const CHIPS: usize = Chips::SIZE;
    pub const MAX_TEXT_TOKENS: usize = DEFAULT_MAX_TEXT;

    pub const CLASS: Class = Class {
        family: "minimax_h3",
        name: "Pipeline",
    };

    /// The same shared context used by all components; a view must also retain this facade.
    pub fn device(&self) -> &SharedDevice {
        self.core.device()
    }

    /// Checkpoint-owned video and audio sigma shift scales for the selected H3 profile.
    pub fn shifts(&self) -> &Shifts {
        &self.shifts
    }

    /// Other threads queue normally; the synchronous policy must not wait on its own call.
    async fn state(&self) -> io::Result<OwnedMutexGuard<State>> {
        self.decision.check()?;
        Ok(Arc::clone(&self.state).lock_owned().await)
    }

    /// Check, pack and upload framework operands explicitly, under the same state and core
    /// admission leases that remain owned by the consuming device call and its result.
    pub async fn prepare(self: &Arc<Self>, input: Input) -> io::Result<PreparedStep> {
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
        let timesteps = upload_timesteps(self.device(), input.timesteps)?;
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
            timesteps,
            video,
            audio,
        })
    }

    /// Pack one fixed-profile FL2VA step and upload its prompt, media rows and timesteps.
    /// The caller owns sigma progression; this method owns model-specific packed row geometry.
    pub async fn prepare_text_to_video_audio(
        self: &Arc<Self>,
        prompt: Arc<[bf16]>,
        video_rows: Arc<[f32]>,
        audio_rows: Arc<[f32]>,
        timesteps: [f32; 2],
    ) -> io::Result<PreparedStep> {
        let input = tokio::task::spawn_blocking(move || {
            Input::text_to_video_audio(
                prompt.to_vec(),
                video_rows.to_vec(),
                audio_rows.to_vec(),
                timesteps,
            )
        })
        .await
        .map_err(io::Error::other)??;
        self.prepare(input).await
    }

    /// Check and upload formatted token IDs, retaining exclusive call admission.
    pub async fn prepare_text(self: &Arc<Self>, tokens: &[i32]) -> io::Result<PreparedText> {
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
    pub async fn prepare_video(
        self: &Arc<Self>,
        shape: &[usize],
        values: Vec<f32>,
        frame_num: Option<usize>,
        process_image: bool,
    ) -> io::Result<PreparedVideo> {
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
    pub async fn prepare_audio(
        self: &Arc<Self>,
        shape: &[usize],
        values: &[f32],
    ) -> io::Result<PreparedAudio> {
        let state = self.state().await?;
        let input = audio::Latents::new(shape, values)?;
        let (prepared, lease) = self.core.prepare_audio(input).await?;
        Ok(PreparedAudio {
            prepared,
            call: Call::new(self, state, lease),
        })
    }

    /// Unpack one completed FL2VA latent pair and decode both modalities on this H3 owner.
    pub async fn decode_text_to_video_audio(
        self: &Arc<Self>,
        video_rows: &[f32],
        audio_rows: &[f32],
    ) -> io::Result<(Decoded<5>, Decoded<3>)> {
        let video = Input::unpack_t2va_video_rows(video_rows)?;
        let audio = Input::unpack_t2va_audio_rows(audio_rows)?;
        let video = self
            .prepare_video(&Input::T2VA_VIDEO_LATENT_SHAPE, video, None, false)
            .await?
            .forward()
            .await?
            .to_host()
            .await?;
        let audio = self
            .prepare_audio(&Input::T2VA_AUDIO_LATENT_SHAPE, &audio)
            .await?
            .forward()
            .await?
            .to_host()
            .await?;
        Ok((video, audio))
    }

    /// Release retained cache rows at a new generation boundary, keeping prepared prompt data.
    pub async fn reset_cache(&self) -> io::Result<()> {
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
    fn check(&self) -> io::Result<()> {
        if *self.owner.lock().unwrap_or_else(PoisonError::into_inner)
            == Some(thread::current().id())
        {
            return Err(io::Error::other(
                "H3 component calls cannot reenter the same pipeline from its TeaCache decision callback",
            ));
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
    /// Normalized video and audio model timesteps.
    pub timesteps: [f32; 2],
    /// Contiguous FP32 [sequence, Patch::SIZE], with the leading singleton batch removed.
    pub video: Vec<f32>,
    pub video_shape: [usize; 2],
    /// Contiguous FP32 [sequence, Latent::SIZE], with the leading singleton batch removed.
    pub audio: Vec<f32>,
    pub audio_shape: [usize; 2],
    pub video_mask: Vec<bool>,
    pub audio_mask: Vec<bool>,
}

impl Input {
    /// Fixed channel-first latent shape used to initialize FL2VA video noise and decode output.
    pub const T2VA_VIDEO_LATENT_SHAPE: [usize; 5] = [1, 24, 37, 48, 84];
    /// Fixed channel-first latent shape used to initialize FL2VA audio noise and decode output.
    pub const T2VA_AUDIO_LATENT_SHAPE: [usize; 3] = [2, 32, AUDIO_TOKENS / 2];
    /// Fixed packed `[rows, width]` geometry accepted by FL2VA denoising calls.
    pub const T2VA_VIDEO_ROWS: [usize; 2] = [VIDEO_TOKENS, Patch::SIZE];
    /// Fixed packed `[rows, width]` geometry accepted by FL2VA denoising calls.
    pub const T2VA_AUDIO_ROWS: [usize; 2] = [AUDIO_TOKENS, Latent::SIZE];

    /// Convert channel-first `[1, 24, 37, 48, 84]` video latents into FL2VA patch rows.
    pub fn pack_t2va_video_latent(latent: &[f32]) -> io::Result<Vec<f32>> {
        const CHANNELS: usize = 24;
        const LATENT_T: usize = 37;
        const LATENT_H: usize = 48;
        const LATENT_W: usize = 84;
        const PATCH_H: usize = 2;
        const PATCH_W: usize = 2;
        let expected = Self::T2VA_VIDEO_ROWS[0] * Self::T2VA_VIDEO_ROWS[1];
        if latent.len() != expected {
            return Err(invalid(format!(
                "H3 channel-first video latent must contain {expected} FP32 values"
            )));
        }
        let mut packed = filled(expected, 0.0, "patchified video latent")?;
        let patch_h = LATENT_H / PATCH_H;
        let patch_w = LATENT_W / PATCH_W;
        for time in 0..LATENT_T {
            for height in 0..patch_h {
                for width in 0..patch_w {
                    let row = (time * patch_h + height) * patch_w + width;
                    for channel in 0..CHANNELS {
                        for inner_h in 0..PATCH_H {
                            for inner_w in 0..PATCH_W {
                                let source = (((channel * LATENT_T + time) * LATENT_H
                                    + height * PATCH_H
                                    + inner_h)
                                    * LATENT_W)
                                    + width * PATCH_W
                                    + inner_w;
                                let feature = (channel * PATCH_H + inner_h) * PATCH_W + inner_w;
                                packed[row * Self::T2VA_VIDEO_ROWS[1] + feature] = latent[source];
                            }
                        }
                    }
                }
            }
        }
        Ok(packed)
    }

    /// Convert FL2VA video patch rows to channel-first `[1, 24, 37, 48, 84]` latent values.
    pub fn unpack_t2va_video_rows(rows: &[f32]) -> io::Result<Vec<f32>> {
        const CHANNELS: usize = 24;
        const LATENT_T: usize = 37;
        const LATENT_H: usize = 48;
        const LATENT_W: usize = 84;
        const PATCH_H: usize = 2;
        const PATCH_W: usize = 2;
        let expected = Input::T2VA_VIDEO_ROWS[0] * Input::T2VA_VIDEO_ROWS[1];
        if rows.len() != expected {
            return Err(invalid(format!(
                "H3 packed video rows must contain {expected} FP32 values"
            )));
        }
        let mut latent = filled(expected, 0.0, "unpatchified video latent")?;
        let patch_h = LATENT_H / PATCH_H;
        let patch_w = LATENT_W / PATCH_W;
        for time in 0..LATENT_T {
            for height in 0..patch_h {
                for width in 0..patch_w {
                    let row = (time * patch_h + height) * patch_w + width;
                    for channel in 0..CHANNELS {
                        for inner_h in 0..PATCH_H {
                            for inner_w in 0..PATCH_W {
                                let feature = row * Input::T2VA_VIDEO_ROWS[1]
                                    + (channel * PATCH_H + inner_h) * PATCH_W
                                    + inner_w;
                                let destination = (((channel * LATENT_T + time) * LATENT_H
                                    + height * PATCH_H
                                    + inner_h)
                                    * LATENT_W)
                                    + width * PATCH_W
                                    + inner_w;
                                latent[destination] = rows[feature];
                            }
                        }
                    }
                }
            }
        }
        Ok(latent)
    }

    /// Convert packed `[414, 32]` audio rows to channel-first `[2, 32, 207]` latent values.
    pub fn unpack_t2va_audio_rows(rows: &[f32]) -> io::Result<Vec<f32>> {
        const CHANNELS: usize = 2;
        const LATENT_WIDTH: usize = 32;
        const AUDIO_T: usize = AUDIO_TOKENS / CHANNELS;
        let expected = Self::T2VA_AUDIO_ROWS[0] * Self::T2VA_AUDIO_ROWS[1];
        if rows.len() != expected {
            return Err(invalid(format!(
                "H3 packed audio rows must contain {expected} FP32 values"
            )));
        }
        let mut latent = filled(expected, 0.0, "unpacked audio latent")?;
        for channel in 0..CHANNELS {
            for time in 0..AUDIO_T {
                let row = channel * AUDIO_T + time;
                for feature in 0..LATENT_WIDTH {
                    latent[(channel * LATENT_WIDTH + feature) * AUDIO_T + time] =
                        rows[row * LATENT_WIDTH + feature];
                }
            }
        }
        Ok(latent)
    }

    /// Build the fixed-profile text-to-video/audio request from patchified video and packed
    /// audio rows. This matches vLLM-Omni's FL2VA `[text, audio, video, padding]` layout.
    pub fn text_to_video_audio(
        prompt: Vec<bf16>,
        video_rows: Vec<f32>,
        audio_rows: Vec<f32>,
        timesteps: [f32; 2],
    ) -> io::Result<Self> {
        const ALIGNMENT: usize = 64;
        const LATENT_T: usize = 37;
        const LATENT_H: usize = 48;
        const LATENT_W: usize = 84;
        const PATCH_H: usize = 2;
        const PATCH_W: usize = 2;
        const AUDIO_T: usize = AUDIO_TOKENS / 2;

        let geometry_video_tokens = LATENT_T
            .checked_mul(LATENT_H / PATCH_H)
            .and_then(|rows| rows.checked_mul(LATENT_W / PATCH_W))
            .ok_or_else(|| invalid("H3 video token geometry overflows usize"))?;
        if geometry_video_tokens != VIDEO_TOKENS {
            return Err(io::Error::other(
                "H3 FL2VA row geometry differs from the compiled model profile",
            ));
        }

        let text_tokens = prompt.len() / Condition::SIZE;
        if prompt.len() != text_tokens * Condition::SIZE || text_tokens == 0 {
            return Err(invalid(
                "H3 prompt must contain non-empty [tokens, 5120] BF16 rows",
            ));
        }
        let plan = Capacity::default().plan(text_tokens)?;
        let expected_video = Self::T2VA_VIDEO_ROWS[0]
            .checked_mul(Self::T2VA_VIDEO_ROWS[1])
            .ok_or_else(|| invalid("H3 video row size overflows usize"))?;
        let expected_audio = Self::T2VA_AUDIO_ROWS[0]
            .checked_mul(Self::T2VA_AUDIO_ROWS[1])
            .ok_or_else(|| invalid("H3 audio row size overflows usize"))?;
        if video_rows.len() != expected_video || video_rows.iter().any(|value| !value.is_finite()) {
            return Err(invalid(format!(
                "H3 video rows must contain {expected_video} finite FP32 values"
            )));
        }
        if audio_rows.len() != expected_audio || audio_rows.iter().any(|value| !value.is_finite()) {
            return Err(invalid(format!(
                "H3 audio rows must contain {expected_audio} finite FP32 values"
            )));
        }
        if timesteps
            .iter()
            .any(|time| !time.is_finite() || !(0.0..=1.0).contains(time))
        {
            return Err(invalid(
                "H3 video and audio timesteps must be finite values in [0, 1]",
            ));
        }

        let used = plan.key_count();
        let sequence = used.div_ceil(ALIGNMENT) * ALIGNMENT;
        if sequence > Capacity::default().key_rows() {
            return Err(invalid(
                "H3 packed sequence exceeds the compiled row capacity",
            ));
        }
        let audio_start = text_tokens;
        let video_start = audio_start + AUDIO_TOKENS;
        let video_end = video_start + VIDEO_TOKENS;

        let mut video = zeroed(sequence, Patch::SIZE, "video")?;
        video[video_start * Patch::SIZE..video_end * Patch::SIZE].copy_from_slice(&video_rows);
        let mut audio = zeroed(sequence, Latent::SIZE, "audio")?;
        audio[audio_start * Latent::SIZE..video_start * Latent::SIZE].copy_from_slice(&audio_rows);

        let text_rows = index_range(0, text_tokens, "text rows")?;
        let audio_row_indices = index_range(audio_start, video_start, "audio rows")?;
        let video_row_indices = index_range(video_start, video_end, "video rows")?;
        let selected_video = index_range(video_start, video_end, "selected video rows")?;
        let video_mask = filled(video_row_indices.len(), true, "video update mask")?;
        let audio_mask = filled(audio_row_indices.len(), true, "audio update mask")?;
        let positions = t2va_positions(
            text_tokens,
            sequence,
            LATENT_T,
            LATENT_H,
            LATENT_W,
            PATCH_H,
            PATCH_W,
            AUDIO_T,
        )?;

        Ok(Self {
            text_rows,
            audio_rows: audio_row_indices,
            video_rows: video_row_indices,
            selected_video,
            bounds: vec![0, used, sequence],
            sequence,
            prompt,
            prompt_shape: [text_tokens, Condition::SIZE],
            positions,
            timesteps,
            video,
            video_shape: [sequence, Patch::SIZE],
            audio,
            audio_shape: [sequence, Latent::SIZE],
            video_mask,
            audio_mask,
        })
    }
}

fn t2va_positions(
    text_tokens: usize,
    sequence: usize,
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    patch_h: usize,
    patch_w: usize,
    audio_t: usize,
) -> io::Result<Vec<[f64; 3]>> {
    const INTERP: f64 = 32.0;
    const FRAME_RESCALE: f64 = 5.0 / 3.0;
    const FRAME_PER_TOKEN: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];

    let mut positions = Vec::new();
    positions
        .try_reserve_exact(sequence)
        .map_err(|error| io::Error::other(format!("H3 position allocation failed: {error}")))?;
    positions.resize(sequence, [0.0; 3]);
    for (index, position) in positions[..text_tokens].iter_mut().enumerate() {
        position[0] = index as f64;
    }

    let sqrt_area = ((latent_h * latent_w) as f64).sqrt();
    let axis = |dimension: usize, patch: usize| -> Vec<f64> {
        let count = dimension / patch;
        let ratio = dimension as f64 / sqrt_area;
        let left = (1.0 - ratio) * 0.5;
        let step = ratio / count as f64;
        (0..count)
            .map(|index| (left + index as f64 * step) * INTERP)
            .collect()
    };
    let h_grid = axis(latent_h, patch_h);
    let w_grid = axis(latent_w, patch_w);
    let audio_start = text_tokens;
    for channel in 0..2 {
        for time in 0..audio_t {
            let row = audio_start + channel * audio_t + time;
            positions[row][0] = text_tokens as f64 + time as f64;
            positions[row][2] = if channel == 0 {
                w_grid[0]
            } else {
                *w_grid.last().expect("positive fixed H3 width")
            };
        }
    }

    let video_start = audio_start + AUDIO_TOKENS;
    let mut temporal = text_tokens as f64;
    let mut row = video_start;
    for frame in 0..latent_t {
        for &height in &h_grid {
            for &width in &w_grid {
                positions[row] = [temporal, height, width];
                row += 1;
            }
        }
        temporal += FRAME_RESCALE * FRAME_PER_TOKEN[frame % FRAME_PER_TOKEN.len()];
    }
    Ok(positions)
}

fn zeroed(rows: usize, width: usize, name: &str) -> io::Result<Vec<f32>> {
    let count = rows
        .checked_mul(width)
        .ok_or_else(|| invalid(format!("H3 {name} allocation size overflows usize")))?;
    filled(count, 0.0, name)
}

fn filled<T: Clone>(count: usize, value: T, name: &str) -> io::Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|error| io::Error::other(format!("H3 {name} allocation failed: {error}")))?;
    values.resize(count, value);
    Ok(values)
}

fn index_range(start: usize, end: usize, name: &str) -> io::Result<Vec<usize>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(end - start)
        .map_err(|error| io::Error::other(format!("H3 {name} allocation failed: {error}")))?;
    values.extend(start..end);
    Ok(values)
}

/// Uploaded device operands and the exclusive call owner; consuming forward uploads no media.
pub struct PreparedStep {
    call: StepLease,
    timesteps: denoiser::Times,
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
    pub async fn forward(self) -> io::Result<Output> {
        self.forward_with::<fn(Option<(f32, f32)>) -> io::Result<bool>>(None)
            .await
    }

    pub async fn forward_cached<F>(self, decide: F) -> io::Result<Output>
    where
        F: FnMut(Option<(f32, f32)>) -> io::Result<bool> + Send,
    {
        self.forward_with(Some(decide)).await
    }

    async fn forward_with<F>(self, mut decide: Option<F>) -> io::Result<Output>
    where
        F: FnMut(Option<(f32, f32)>) -> io::Result<bool> + Send,
    {
        let Self {
            mut call,
            timesteps,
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
                .forward_cached(timesteps, video, audio, previous, |statistics| {
                    call.owner
                        .decision
                        .call(|| decide(statistics.map(|s| s.means(elements))))
                })
                .await?;
            (Pending::Cached(Box::new(flight)), Some(retained))
        } else {
            drop(previous);
            (
                Pending::Uncached(Box::new(
                    call.request.forward(timesteps, video, audio).await?,
                )),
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
    pub async fn wait(&self) -> io::Result<()> {
        match &self.pending {
            Pending::Uncached(flight) => flight.wait().await,
            Pending::Cached(flight) => flight.wait().await,
        }
    }

    /// Download video then audio and apply the original checked gather before committing cache.
    pub async fn to_host(self) -> io::Result<HostOutput> {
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
        let video = denoiser::Video::<VideoRows>::try_from(video).map_err(io::Error::other)?;
        let audio = denoiser::Audio::<AudioRows>::try_from(audio).map_err(io::Error::other)?;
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
    pub async fn forward(self) -> io::Result<Encoded> {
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
    pub async fn wait(&self) -> io::Result<()> {
        self.rows.wait().await
    }

    pub async fn to_host(self) -> io::Result<Vec<bf16>> {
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
    pub async fn forward(self) -> io::Result<AudioOutput> {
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
    pub async fn wait(&self) -> io::Result<()> {
        self.waveform.wait().await
    }

    pub async fn to_host(self) -> io::Result<Decoded<3>> {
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
    pub async fn forward(self) -> io::Result<VideoDecoding> {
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
    pub async fn wait(&self) -> io::Result<()> {
        self.stream.wait().await
    }

    pub async fn to_host(self) -> io::Result<Decoded<5>> {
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
pub struct Decoded<const N: usize> {
    pub values: Vec<f32>,
    pub shape: [usize; N],
}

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
    fn new(mut input: Input) -> io::Result<Self> {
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
        if input
            .timesteps
            .iter()
            .any(|time| !time.is_finite() || !(0.0..=1.0).contains(time))
        {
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
    fn new<R: AxisName, W: AxisName>() -> io::Result<Self> {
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
    ) -> io::Result<()> {
        let target = bytemuck::try_cast_slice_mut::<u8, f32>(&mut self.rows)
            .map_err(|error| io::Error::other(format!("pinned FP32 staging: {error:?}")))?;
        layout.split_into::<R>(source, modality, width, target)
    }

    fn upload<R: AxisName, W: AxisName>(
        &self,
        device: &SharedDevice,
    ) -> io::Result<HbmTensor<f32, Chips, m![R, W]>> {
        device.with_device(|device| {
            // Allocate the device target before copying from the reusable pinned host rows.
            // DMA completes synchronously with both source and target owners still alive.
            let mut target = HbmTensor::<f32, Chips, m![R, W]>::alloc(device)
                .map_err(io::Error::other)?
                .into_buffer();
            block_on(
                self.rows
                    .to_hbm(&mut device.pdma)
                    .output(&mut target)
                    .into_future(),
            )
            .map_err(io::Error::other)?;
            HbmTensor::try_from(target).map_err(io::Error::other)
        })
    }

    fn download<R: AxisName, W: AxisName>(
        &mut self,
        device: &SharedDevice,
        tensor: HbmTensor<f32, Chips, m![R, W]>,
    ) -> io::Result<()> {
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
            .map_err(io::Error::other)
        })?;
        self.velocities = Some(host);
        Ok(())
    }

    fn values(&self) -> io::Result<&[f32]> {
        let host = self
            .velocities
            .as_ref()
            .expect("successful completed download");
        bytemuck::try_cast_slice::<u8, f32>(host)
            .map_err(|error| io::Error::other(format!("pinned FP32 velocities: {error:?}")))
    }
}

fn pinned<R: AxisName, W: AxisName>() -> io::Result<HostBuffer> {
    HostTensor::<f32, m![{ Chips }, R, W]>::zero()
        .pinned()
        .map(HostTensor::into_buffer)
        .map_err(io::Error::other)
}

fn upload_timesteps(device: &SharedDevice, timesteps: [f32; 2]) -> io::Result<denoiser::Times> {
    // In the [64,8] time table, video and audio occupy column zero of rows 0 and 1.
    // All other cells are zero.
    let mut values = vec![0.0_f32; 64 * 8];
    values[0] = timesteps[0];
    values[8] = timesteps[1];
    let host = HostTensor::<f32, m![{ Symbol<Rows<64>> }, 1 # 8]>::from_vec(values);
    device.with_device(|device| {
        let mut target = denoiser::Times::alloc(device).map_err(io::Error::other)?;
        block_on(
            host.to_hbm(&mut device.pdma)
                .output(&mut target)
                .into_future(),
        )
        .map_err(io::Error::other)?;
        Ok(target)
    })
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}
