//! Framework component calls sharing one H3 pipeline, prompt memo and pinned media staging.
//!
//! Tokenization, schedules, solver steps and media packaging belong to the framework. This
//! adapter delegates encoding, denoising and decoding to the core. Component views must retain
//! an `Arc<Model>` and use this same owner.

use super::{audio, cache, components, denoiser, layout::Layout, text, video, weights};
use crate::checkpoint::View;
use crate::model::diffusion::block_on;
use crate::{Dtype, Error, Tensor, host};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    embeddings::{Chips, Condition, Latent, Patch, Width},
    packing::{Capacity, DEFAULT_GATHER_ROWS, DEFAULT_MAX_TEXT, Modality},
};
use furiosa_opt_kernels::tensor::axis::Rows;
use furiosa_opt_std::prelude::*;
use std::{
    sync::{Arc, PoisonError},
    thread::{self, ThreadId},
};
use tokio::sync::{Mutex, MutexGuard};

impl<X: weights::Placeable> weights::Prepared<X> {
    /// Prime component entries and measure their allocations before sizing the encoder.
    /// The caller has checked `device` with [`Model::check_placement`].
    pub(crate) fn place(self, device: &mut Device) -> Result<Arc<Model>, Error> {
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
        Ok(Arc::new(Model {
            core,
            state: Mutex::new(state),
            decision: Decision::default(),
        }))
    }
}

/// Framework component facade retaining the complete four-chip core.
pub(crate) struct Model {
    core: Core,
    // A cache reset borrows no device, so this lock orders it against the running step.
    state: Mutex<State>,
    decision: Decision,
}

impl Model {
    /// The size, as the hub spells it.
    pub(crate) const SIZE: &'static str = "FL2VA";

    pub(crate) const CHIPS: usize = Chips::SIZE;

    /// Checks that this pipeline serves `source` and returns the prefix its tensors are read under.
    pub(crate) fn match_checkpoint(source: View<'_>) -> Result<&'static str, Error> {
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

    /// Downloads the weights of every component into host memory.
    pub(crate) fn to_host(&self, device: &mut Device) -> Result<weights::Prepared, Error> {
        self.core.to_host(device)
    }

    /// Runs one denoising step. With `decide`, the step retains its rows for the next one and
    /// `decide` chooses whether to compute every block.
    pub(crate) async fn denoise<F>(
        &self,
        device: &mut Device,
        input: Input,
        decide: Option<F>,
    ) -> Result<Output, Error>
    where
        F: FnMut(Option<(f32, f32)>) -> Result<bool, Error> + Send,
    {
        let mut state = self.state().await?;
        let State { memo, video, audio } = &mut *state;
        let Checked {
            layout,
            input,
            positions,
            key,
        } = Checked::new(input)?;
        // Release the prior retained region BEFORE preparing its replacement. Preparation
        // can fail or be cancelled with the memo empty; it never contains a partial entry.
        let current = match memo.take().filter(|memo| memo.key == key) {
            Some(current) => current,
            None => Memo {
                key,
                request: self
                    .core
                    .prepare(device, layout.plan(), &positions, &input.prompt)
                    .await?,
                cache: None,
            },
        };
        let memo = memo.insert(current);
        video.split::<VideoRows>(&layout, &input.video, Modality::Video, Patch::SIZE)?;
        audio.split::<AudioRows>(&layout, &input.audio, Modality::Audio, Latent::SIZE)?;
        let sample = denoiser::Sample {
            times: upload_times(device, input.times)?,
            video: video.upload::<VideoRows, Patch>(device)?,
            audio: audio.upload::<AudioRows, Latent>(device)?,
        };
        let request = Arc::clone(&memo.request);
        // Once numerical cache work begins, only a completed step publishes its replacement.
        let previous = memo.cache.take();
        let (rows, cache) = match decide {
            Some(mut decide) => {
                let elements = layout.sequence() * Width::SIZE;
                let (rows, cache) = self
                    .core
                    .denoiser()
                    .forward_cached(device, request, previous, sample, |statistics| {
                        self.decision
                            .call(|| decide(statistics.map(|s| s.means(elements))))
                    })
                    .await?;
                (rows, Some(cache))
            }
            None => {
                drop(previous);
                let rows = self
                    .core
                    .denoiser()
                    .forward(device, request, sample)
                    .await?;
                (rows, None)
            }
        };
        let [video_rows, audio_rows]: [HbmBuffer; 2] = rows.try_into().map_err(|_| {
            Error::Internal("H3 heads returned an invalid media output count".into())
        })?;
        video.download(
            device,
            denoiser::Video::<VideoRows>::try_from(video_rows)
                .map_err(Error::device("pipeline"))?,
        )?;
        audio.download(
            device,
            denoiser::Audio::<AudioRows>::try_from(audio_rows)
                .map_err(Error::device("pipeline"))?,
        )?;
        let video = layout.gather::<VideoRows>(
            video.values()?,
            Modality::Video,
            Patch::SIZE,
            &input.video_mask,
        )?;
        let audio = layout.gather::<AudioRows>(
            audio.values()?,
            Modality::Audio,
            Latent::SIZE,
            &input.audio_mask,
        )?;
        let output = Output {
            video: host_tensor(
                f32::to_buf(&video),
                &[layout.selected_video().len(), Patch::SIZE],
                Dtype::F32,
            )?,
            audio: host_tensor(
                f32::to_buf(&audio),
                &[layout.rows(Modality::Audio).len(), Latent::SIZE],
                Dtype::F32,
            )?,
        };
        memo.cache = cache;
        Ok(output)
    }

    /// Encodes formatted token IDs, first releasing the retained cache rows.
    pub(crate) async fn encode(
        &self,
        device: &mut Device,
        tokens: &[i32],
    ) -> Result<Tensor<host::Dram>, Error> {
        self.reset_cache().await?;
        let rows = self.core.encode(device, tokens).await?;
        host_tensor(rows, &[tokens.len(), Condition::SIZE], Dtype::Bf16)
    }

    /// Shape and frame-count refusals precede the first group's upload.
    pub(crate) async fn decode_video(
        &self,
        device: &mut Device,
        latents: &Tensor<host::Dram>,
        frame_num: Option<usize>,
        process_image: bool,
    ) -> Result<Tensor<host::Dram>, Error> {
        let input = video::Input::new(latents, frame_num, process_image)?;
        let shape = input.output_shape();
        let frames = self.core.video().decode(device, input).await?;
        host_tensor(frames, &shape, Dtype::F32)
    }

    /// Checks waveform latents before any upload or decoder launch.
    pub(crate) async fn decode_audio(
        &self,
        device: &mut Device,
        latents: &Tensor<host::Dram>,
    ) -> Result<Tensor<host::Dram>, Error> {
        let latents = audio::Latents::new(latents)?;
        let samples = self.core.audio().decode(device, latents).await?;
        host_tensor(f32::to_buf(&samples), &audio::OUTPUT_SHAPE, Dtype::F32)
    }

    /// Release retained cache rows at a new generation boundary, keeping prepared prompt data.
    pub(crate) async fn reset_cache(&self) -> Result<(), Error> {
        let mut state = self.state().await?;
        if let Some(memo) = &mut state.memo {
            memo.cache = None;
        }
        Ok(())
    }

    /// Other threads queue normally; the synchronous policy must not wait on its own call.
    async fn state(&self) -> Result<MutexGuard<'_, State>, Error> {
        self.decision.check()?;
        Ok(self.state.lock().await)
    }
}

/// The policy runs synchronously while `Model::state` is held. Keep its thread separately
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
            return Err(Error::Internal(
                "H3 component calls cannot reenter the same pipeline from its TeaCache decision callback".into(),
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
    request: Arc<Request>,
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

/// Completed FP32 velocities `[rows, width]` in exactly the framework's selected order.
#[derive(Clone, Debug)]
pub struct Output {
    pub video: Tensor<host::Dram>,
    pub audio: Tensor<host::Dram>,
}

// One compiled profile; runtime valid counts and geometry still belong to the generic core.
// The core's checked constructor verifies these allocations against the maximum packing plan.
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
            .map_err(|error| Error::Internal(format!("pinned FP32 staging: {error:?}")))?;
        layout.split_into::<R>(source, modality, width, target)
    }

    fn upload<R: AxisName, W: AxisName>(
        &self,
        device: &mut Device,
    ) -> Result<HbmTensor<f32, Chips, m![R, W]>, Error> {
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
    // In the [64,8] time table, video and audio occupy column zero of rows 0 and 1.
    // All other cells are zero.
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

/// The host tensor that takes little-endian `bytes` without a copy.
fn host_tensor(bytes: Vec<u8>, shape: &[usize], dtype: Dtype) -> Result<Tensor<host::Dram>, Error> {
    let buffer = crate::HostBuffer::new(HostBuffer::from_vec(bytes));
    Tensor::<host::Dram>::new(buffer, shape.to_vec(), dtype)
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidInput(message.into())
}

#[cfg(test)]
mod tests {
    use super::Decision;
    use std::thread;

    /// A decision callback cannot reenter its own pipeline; other threads and later calls can.
    #[test]
    fn refuses_reentry_during_decision() {
        let decision = Decision::default();
        decision.call(|| {
            assert!(decision.check().is_err());
            thread::scope(|scope| {
                scope.spawn(|| assert!(decision.check().is_ok()));
            });
        });
        assert!(decision.check().is_ok());
    }
}
