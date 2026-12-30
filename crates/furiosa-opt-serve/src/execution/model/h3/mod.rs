mod layout;
mod teacache;
pub(crate) use layout::H3LatentLayout;
pub(crate) use teacache::TeaCacheState;

use crate::{ServeError, execution::CheckpointSnapshot};
use furiosa_opt_models::{Diffusion, Dtype, Tensor, diffusion, host};
use furiosa_opt_std::prelude::{Device, Placement};
use std::{collections::HashSet, io, sync::Arc};
use tokio::sync::Mutex;

struct LoadedPipeline {
    model: Diffusion,
    device: Device,
}

/// One loaded pipeline and its group-owned device, shared by the video worker.
#[derive(Clone)]
pub struct VideoPipelineInstance {
    loaded: Arc<Mutex<LoadedPipeline>>,
    shifts: [f32; 2],
}

impl VideoPipelineInstance {
    pub fn shifts(&self) -> [f32; 2] {
        self.shifts
    }
    pub async fn encode_text(&self, tokens: &[i32]) -> io::Result<diffusion::Metadata> {
        let mut loaded = self.loaded.lock().await;
        let LoadedPipeline { model, device } = &mut *loaded;
        let bytes = tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        let tokens = upload(device, bytes, vec![tokens.len()], Dtype::I32).await?;
        let output = model
            .text()
            .forward(device, &tokens)
            .await
            .map_err(io::Error::other)?;
        let positions = H3LatentLayout::positions_for_tokens(tokens.shape()[0])?;
        let bytes = positions
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let position =
            Tensor::<host::Dram>::from_bytes(&bytes, vec![positions.len(), 3], Dtype::F64)
                .map_err(io::Error::other)?;
        model
            .metadata(&diffusion::Input {
                condition: output,
                position,
            })
            .map_err(io::Error::other)?
            .to_device(device)
            .await
            .map_err(io::Error::other)
    }
    pub async fn denoise_step(
        &self,
        metadata: &diffusion::Metadata,
        video: Arc<[f32]>,
        audio: Arc<[f32]>,
        timesteps: [f32; 2],
    ) -> io::Result<(Vec<f32>, Vec<f32>)> {
        self.denoise_cached(
            metadata,
            video,
            audio,
            timesteps,
            None,
            &mut TeaCacheState::default(),
        )
        .await
    }
    pub(crate) async fn denoise_cached(
        &self,
        metadata: &diffusion::Metadata,
        video: Arc<[f32]>,
        audio: Arc<[f32]>,
        timesteps: [f32; 2],
        cache: Option<&crate::profiles::TeaCacheConfig>,
        state: &mut TeaCacheState,
    ) -> io::Result<(Vec<f32>, Vec<f32>)> {
        let mut loaded = self.loaded.lock().await;
        let LoadedPipeline { model, device } = &mut *loaded;
        let video = upload(
            device,
            floats(&video),
            H3LatentLayout::T2VA_VIDEO_ROWS.to_vec(),
            Dtype::F32,
        )
        .await?;
        let audio = upload(
            device,
            floats(&audio),
            H3LatentLayout::T2VA_AUDIO_ROWS.to_vec(),
            Dtype::F32,
        )
        .await?;
        let time = upload(device, floats(&timesteps), vec![2], Dtype::F32).await?;
        let expert = model
            .experts()
            .remove("default")
            .ok_or_else(|| io::Error::other("pipeline has no default denoiser"))?;
        let step = diffusion::Step {
            time,
            latent: diffusion::Latent::AudioVideo { video, audio },
        };
        let output = if let Some(config) = cache {
            let (mut hidden, time) = expert
                .embed()
                .forward(device, &step, metadata)
                .await
                .map_err(io::Error::other)?;
            let (first, rest) = expert
                .blocks()
                .split_first()
                .ok_or_else(|| io::Error::other("H3 expert has no blocks"))?;
            hidden = first
                .forward(device, &hidden, &time, metadata)
                .await
                .map_err(io::Error::other)?;
            let probe = super::read_f32_values(&hidden, device, 0).await?;
            let full = state.full(&probe, config);
            if full {
                state.previous = None;
                state.residual = None;
                for layer in rest {
                    hidden = layer
                        .forward(device, &hidden, &time, metadata)
                        .await
                        .map_err(io::Error::other)?;
                }
                let final_rows = super::read_f32_values(&hidden, device, 0).await?;
                state.residual = Some(
                    final_rows
                        .iter()
                        .zip(&probe)
                        .map(|(&final_row, &probe)| {
                            let residual = final_row - probe;
                            if hidden.dtype() == Dtype::Bf16 {
                                furiosa_opt_std::prelude::bf16::from_f32(residual).to_f32()
                            } else {
                                residual
                            }
                        })
                        .collect(),
                );
            } else {
                let residual = state
                    .residual
                    .as_ref()
                    .expect("cache decision requires residual");
                let reused = probe
                    .iter()
                    .zip(residual)
                    .map(|(&probe, &residual)| probe + residual)
                    .collect::<Vec<_>>();
                let bytes = match hidden.dtype() {
                    Dtype::Bf16 => reused
                        .iter()
                        .flat_map(|&value| {
                            furiosa_opt_std::prelude::bf16::from_f32(value)
                                .to_bits()
                                .to_le_bytes()
                        })
                        .collect(),
                    Dtype::F32 => floats(&reused),
                    dtype => {
                        return Err(io::Error::other(format!(
                            "TeaCache does not support hidden dtype {dtype:?}"
                        )));
                    }
                };
                let host = Tensor::<host::Storage>::from_bytes(
                    bytes,
                    hidden.shape().to_vec(),
                    hidden.dtype(),
                )
                .map_err(io::Error::other)?;
                host.to_device(device)
                    .output(&mut hidden)
                    .await
                    .map_err(io::Error::other)?;
            }
            let output = expert
                .head()
                .forward(device, &hidden, &time, metadata)
                .await
                .map_err(io::Error::other)?;
            state.previous = Some(probe);
            output
        } else {
            expert
                .forward(device, &step, metadata)
                .await
                .map_err(io::Error::other)?
        };
        let diffusion::Output::AudioVideo { video, audio } = output else {
            return Err(io::Error::other("H3 did not return audio/video velocities"));
        };
        Ok((
            super::read_f32_values(&video, device, 0).await?,
            super::read_f32_values(&audio, device, 0).await?,
        ))
    }

    pub async fn decode_latents(
        &self,
        video: &[f32],
        audio: &[f32],
    ) -> io::Result<(Tensor<host::Dram>, Tensor<host::Dram>)> {
        let video = H3LatentLayout::unpack_t2va_video_rows(video)?;
        let audio = H3LatentLayout::unpack_t2va_audio_rows(audio)?;
        let mut loaded = self.loaded.lock().await;
        let LoadedPipeline { model, device } = &mut *loaded;
        let video = upload(
            device,
            floats(&video),
            H3LatentLayout::T2VA_VIDEO_LATENT_SHAPE.to_vec(),
            Dtype::F32,
        )
        .await?;
        let video = model
            .video()
            .forward(device, &video)
            .await
            .map_err(io::Error::other)?
            .to_host(device)
            .await
            .map_err(io::Error::other)?;
        let audio = upload(
            device,
            floats(&audio),
            H3LatentLayout::T2VA_AUDIO_LATENT_SHAPE.to_vec(),
            Dtype::F32,
        )
        .await?;
        let vae = model
            .audio()
            .ok_or_else(|| io::Error::other("H3 has no audio decoder"))?;
        let audio = vae
            .forward(device, &audio)
            .await
            .map_err(io::Error::other)?
            .to_host(device)
            .await
            .map_err(io::Error::other)?;
        Ok((video, audio))
    }
}

pub struct VideoPipelineLoadPlan {
    snapshot: CheckpointSnapshot,
    placement: Placement,
}
impl VideoPipelineLoadPlan {
    pub fn resolve(
        snapshot: &CheckpointSnapshot,
        placement: Placement,
    ) -> Result<Self, ServeError> {
        let checkpoint = snapshot.open()?;
        let pipeline = Diffusion::<host::Storage>::new(&checkpoint, diffusion::Options::default())?;
        if placement.chips.len() != pipeline.spec().chips
            || placement
                .chips
                .iter()
                .copied()
                .collect::<HashSet<_>>()
                .len()
                != placement.chips.len()
        {
            return Err(ServeError::Config(
                "pipeline placement has wrong width or duplicate chips".into(),
            ));
        }
        Ok(Self {
            snapshot: snapshot.clone(),
            placement,
        })
    }
    pub(crate) async fn load(
        self,
        devices: crate::devices::Devices,
    ) -> Result<VideoPipelineInstance, ServeError> {
        let (model, device, shifts) = tokio::task::spawn_blocking(move || {
            let checkpoint = self.snapshot.open()?;
            let shifts =
                &checkpoint.configs["model_index.json"]["_minimax_h3"]["sigma_shift_scales"];
            let shifts = [shifts["video"].as_f64(), shifts["audio"].as_f64()].map(|value| {
                value
                    .map(|value| value as f32)
                    .filter(|value| value.is_finite() && *value > 0.0)
                    .ok_or_else(|| {
                        ServeError::Unsupported(
                            "H3 sigma shifts must be positive and finite".into(),
                        )
                    })
            });
            let [video, audio] = shifts;
            let shifts = [video?, audio?];
            let staged =
                Diffusion::<host::Storage>::new(&checkpoint, diffusion::Options::default())?
                    .to_host()?;
            let mut device = devices
                .open(self.placement)
                .map_err(|error| ServeError::Device(format!("open H3 device: {error}")))?;
            let model = staged.to_device(&mut device)?;
            Ok::<_, ServeError>((model, device, shifts))
        })
        .await
        .map_err(|error| ServeError::Internal(format!("H3 model load task: {error}")))??;
        Ok(VideoPipelineInstance {
            loaded: Arc::new(Mutex::new(LoadedPipeline { model, device })),
            shifts,
        })
    }
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
async fn upload(
    device: &mut Device,
    bytes: Vec<u8>,
    shape: Vec<usize>,
    dtype: Dtype,
) -> io::Result<Tensor> {
    Tensor::<host::Storage>::from_bytes(bytes, shape, dtype)
        .map_err(io::Error::other)?
        .to_device(device)
        .await
        .map_err(io::Error::other)
}
