pub(crate) mod layout;

use crate::{ServeError, execution::CheckpointSnapshot};
use furiosa_opt_engine::diffusion::minimax_h3;
use furiosa_opt_std::prelude::Placement;
use furiosa_opt_std::prelude::bf16;
use std::collections::HashSet;
use std::future::Future;
use std::io;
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
                crate::execution::model::h3::layout::H3LatentLayout::text_to_video_audio(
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
            use crate::execution::model::h3::layout::H3LatentLayout;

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
        minimax_h3::Pipeline::check(&checkpoint)?;
        Ok(Self {
            snapshot: snapshot.clone(),
            chips: placement.chips,
        })
    }

    /// Load host weights off the async worker, open the checked placement, then place the tree.
    pub(crate) async fn load(
        self,
        devices: crate::devices::Devices,
    ) -> Result<VideoPipelineInstance, ServeError> {
        let snapshot = self.snapshot;
        let placement = Placement {
            chips: self.chips,
            pes: 0..8,
        };
        let (prepared, placement, shifts) = tokio::task::spawn_blocking(move || {
            let checkpoint = snapshot.open()?;
            use furiosa_opt_models::models::{Family, diffusion::minimax_h3::Config};
            let shifts = Config::parse(checkpoint.config())?.shifts().clone();
            let prepared = minimax_h3::Prepared::load(&checkpoint, &placement)?;
            Ok::<_, ServeError>((prepared, placement, shifts))
        })
        .await
        .map_err(|error| ServeError::Internal(format!("H3 host-weight load task: {error}")))??;
        let device = tokio::task::spawn_blocking(move || devices.open(placement))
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
