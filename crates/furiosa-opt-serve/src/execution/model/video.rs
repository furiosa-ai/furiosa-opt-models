use crate::{ServeError, execution::CheckpointSnapshot};
use furiosa_opt_engine::decoder;
use furiosa_opt_engine::diffusion::minimax_h3;
use furiosa_opt_engine::Submission;
use crate::engine_adapter::LoadOptions;
use furiosa_opt_std::prelude::{Device, HbmBuffer, Placement};
use furiosa_opt_std::prelude::{HostBufferSlice, bf16};
use std::collections::HashSet;
use std::future::Future;
use std::io;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

type PipelineFuture<'a, T> = Pin<Box<dyn Future<Output = io::Result<T>> + 'a>>;

trait VideoPipelineBackend: Send + Sync {
    fn shifts(&self) -> minimax_h3::Shifts;
    fn encode_text<'a>(&'a self, tokens: &'a [i32]) -> PipelineFuture<'a, Vec<bf16>>;
    fn denoise_step<'a>(
        &'a self,
        prompt: Arc<[bf16]>,
        video: Arc<[f32]>,
        audio: Arc<[f32]>,
        timesteps: [f32; 2],
    ) -> PipelineFuture<'a, minimax_h3::HostOutput>;
    fn decode_latents<'a>(
        &'a self,
        video: &'a [f32],
        audio: &'a [f32],
    ) -> PipelineFuture<'a, (minimax_h3::Decoded<5>, minimax_h3::Decoded<3>)>;
}

struct H3PipelineBackend {
    pipeline: Arc<minimax_h3::Pipeline>,
    shifts: minimax_h3::Shifts,
}

impl VideoPipelineBackend for H3PipelineBackend {
    fn shifts(&self) -> minimax_h3::Shifts {
        self.shifts.clone()
    }

    fn encode_text<'a>(&'a self, tokens: &'a [i32]) -> PipelineFuture<'a, Vec<bf16>> {
        Box::pin(async move {
            self.pipeline
                .prepare_text(tokens)
                .await?
                .forward()
                .await?
                .to_host()
                .await
        })
    }

    fn denoise_step<'a>(
        &'a self,
        prompt: Arc<[bf16]>,
        video: Arc<[f32]>,
        audio: Arc<[f32]>,
        timesteps: [f32; 2],
    ) -> PipelineFuture<'a, minimax_h3::HostOutput> {
        Box::pin(async move {
            let input = tokio::task::spawn_blocking(move || {
                crate::video::layout::H3LatentLayout::text_to_video_audio(
                    prompt.to_vec(),
                    video.to_vec(),
                    audio.to_vec(),
                    timesteps,
                )
            })
            .await
            .map_err(io::Error::other)??;
            self.pipeline
                .prepare(input)
                .await?
                .forward()
                .await?
                .to_host()
                .await
        })
    }

    fn decode_latents<'a>(
        &'a self,
        video: &'a [f32],
        audio: &'a [f32],
    ) -> PipelineFuture<'a, (minimax_h3::Decoded<5>, minimax_h3::Decoded<3>)> {
        Box::pin(async move {
            use crate::video::layout::H3LatentLayout;

            let video = H3LatentLayout::unpack_t2va_video_rows(video)?;
            let audio = H3LatentLayout::unpack_t2va_audio_rows(audio)?;
            let video = self
                .pipeline
                .prepare_video(&H3LatentLayout::T2VA_VIDEO_LATENT_SHAPE, video, None, false)
                .await?
                .forward()
                .await?
                .to_host()
                .await?;
            let audio = self
                .pipeline
                .prepare_audio(&H3LatentLayout::T2VA_AUDIO_LATENT_SHAPE, &audio)
                .await?
                .forward()
                .await?
                .to_host()
                .await?;
            Ok((video, audio))
        })
    }
}

/// Type-erased one-host FL2VA pipeline with completed text, denoise, and decode operations.
#[derive(Clone)]
pub struct VideoPipelineInstance {
    backend: Arc<dyn VideoPipelineBackend>,
}

impl VideoPipelineInstance {
    /// Checkpoint-owned video and audio sigma shifts.
    pub fn shifts(&self) -> minimax_h3::Shifts {
        self.backend.shifts()
    }

    /// Encode raw model token IDs and return host BF16 prompt rows.
    pub async fn encode_text(&self, tokens: &[i32]) -> io::Result<Vec<bf16>> {
        self.backend.encode_text(tokens).await
    }

    /// Run one fixed-profile denoiser call and return both completed FP32 velocity rows.
    pub async fn denoise_step(
        &self,
        prompt: Arc<[bf16]>,
        video: Arc<[f32]>,
        audio: Arc<[f32]>,
        timesteps: [f32; 2],
    ) -> io::Result<minimax_h3::HostOutput> {
        self.backend
            .denoise_step(prompt, video, audio, timesteps)
            .await
    }

    /// Decode completed packed video and audio latent rows to host tensors.
    pub async fn decode_latents(
        &self,
        video: &[f32],
        audio: &[f32],
    ) -> io::Result<(minimax_h3::Decoded<5>, minimax_h3::Decoded<3>)> {
        self.backend.decode_latents(video, audio).await
    }
}

/// A checked checkpoint and four-chip placement for the registered FL2VA pipeline.
pub struct VideoPipelineLoadPlan {
    snapshot: CheckpointSnapshot,
    chips: Vec<u8>,
}

impl VideoPipelineLoadPlan {
    /// Resolve only registered MiniMax H3 pipeline checkpoints before opening a device or weights.
    pub fn resolve(
        snapshot: &CheckpointSnapshot,
        placement: Placement,
    ) -> Result<Self, ServeError> {
        <minimax_h3::Pipeline as furiosa_opt_engine::registry::Pipeline>::check_placement(
            &placement,
        )?;
        let unique = placement.chips.iter().copied().collect::<HashSet<_>>();
        if unique.len() != placement.chips.len() {
            return Err(ServeError::Config(
                "H3 placement contains duplicate chips".into(),
            ));
        }
        let checkpoint = snapshot.open()?;
        let config = LoadOptions::new().parse(&checkpoint)?;
        if !config.is_pipeline()
            || config.architecture() != minimax_h3::Pipeline::CLASS.name
            || config.chips() != minimax_h3::Pipeline::CHIPS
        {
            return Err(ServeError::Unsupported(format!(
                "checkpoint selects {} {}, not the registered MiniMax H3 video pipeline",
                config.architecture(),
                config.size()
            )));
        }
        Ok(Self {
            snapshot: snapshot.clone(),
            chips: placement.chips,
        })
    }

    /// Load host weights off the async worker, open the checked placement, then place the tree.
    pub async fn load(self) -> Result<VideoPipelineInstance, ServeError> {
        let snapshot = self.snapshot;
        let placement = Placement {
            chips: self.chips,
            pes: 0..8,
        };
        let (prepared, placement, shifts) = tokio::task::spawn_blocking(move || {
            let checkpoint = snapshot.open()?;
            use furiosa_opt_models::models::{Family, diffusion::minimax_h3::Config};
            let shifts = Config::parse(checkpoint.config())?.shifts().clone();
            let prepared = LoadOptions::new()
                .prepare_pipeline::<minimax_h3::Pipeline>(&checkpoint, &placement)?;
            Ok::<_, ServeError>((prepared, placement, shifts))
        })
        .await
        .map_err(|error| ServeError::Internal(format!("H3 host-weight load task: {error}")))??;
        let device = tokio::task::spawn_blocking(move || Device::new(placement))
            .await
            .map_err(|error| ServeError::Internal(format!("H3 device-open task: {error}")))?
            .map_err(|error| ServeError::Device(format!("open H3 device: {error}")))?;
        let shared =
            furiosa_opt_engine::residency::SharedDevice::bind(Arc::new(Mutex::new(device)));
        let pipeline = prepared.place(shared).await.map_err(ServeError::Io)?;
        Ok(VideoPipelineInstance {
            backend: Arc::new(H3PipelineBackend { pipeline, shifts }),
        })
    }
}

/// Move one completed BF16 hidden-state tensor between one-chip PP stage devices.
///
/// The bounded host-staged path is fallback when runtime exposes no supported peer transfer.
/// Passing the tracked submission makes this wait for producer completion before reading its
/// output. A caller must poison its model group if this accepted stage or either DMA fails.
pub async fn transfer_hidden_activation(
    source_device: &mut Device,
    destination_device: &mut Device,
    submission: Submission<decoder::HbmTensor>,
    max_bytes: NonZeroUsize,
) -> io::Result<decoder::HbmTensor> {
    let Submission { output, completion } = submission;
    completion.ended().await.map_err(io::Error::other)?;

    let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
    if source_device.topology().chips != 1 || destination_device.topology().chips != 1 {
        return Err(invalid(
            "host-staged pipeline activation transfer requires one-chip stage devices",
        ));
    }
    if output.dtype != furiosa_opt_models::tensor::memory::dtype::<bf16>()? {
        return Err(invalid("pipeline activation output must use BF16"));
    }
    if output.shape.len() != 2 || output.shape.contains(&0) {
        return Err(invalid(
            "pipeline activation output must have non-empty [rows, hidden] shape",
        ));
    }
    let bytes = output
        .shape
        .iter()
        .try_fold(size_of::<bf16>(), |bytes, dimension| {
            bytes.checked_mul(*dimension)
        })
        .ok_or_else(|| invalid("pipeline activation size overflows"))?;
    if bytes > max_bytes.get() {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!(
                "pipeline activation needs {bytes} bytes; transfer limit is {}",
                max_bytes.get()
            ),
        ));
    }
    if output.buffer.size() != bytes {
        return Err(invalid(
            "pipeline activation shape does not match its HBM buffer",
        ));
    }

    let mut host = vec![0; bytes];
    output
        .buffer
        .slice(0, ..)
        .map_err(io::Error::other)?
        .to_host(&mut source_device.pdma)
        .output(&mut host[..])
        .await
        .map_err(io::Error::other)?;

    let mut buffer = HbmBuffer::alloc(destination_device, bytes).map_err(io::Error::other)?;
    let destination = buffer.slice_mut(.., ..).map_err(io::Error::other)?;
    destination_device
        .pdma
        .to_hbm([(HostBufferSlice::from(&host[..]), destination)])
        .await
        .map_err(io::Error::other)?;
    Ok(decoder::HbmTensor {
        buffer,
        shape: output.shape,
        dtype: output.dtype,
    })
}
