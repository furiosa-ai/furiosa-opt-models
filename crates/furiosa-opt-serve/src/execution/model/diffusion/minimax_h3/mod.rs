//! Native MiniMax H3 roots, fixed FL2VA packing, and component execution hooks.
//!
//! The serving engine's schedule and artifact conversion live in `media::minimax_h3`.

mod layout;
mod teacache;
pub(crate) use layout::H3LatentLayout;
pub(crate) use teacache::TeaCacheState;

use crate::{
    ServeError, checkpoint::CheckpointSnapshot, cpu::CpuWorkLimiter,
    execution::model::read_f32_values, request::RequestContext,
};
use furiosa_opt_models::{Diffusion, Dtype, Tensor, diffusion, host};
use furiosa_opt_std::prelude::{Device, Placement};
use std::{collections::HashSet, io};
use tokio_util::sync::CancellationToken;

/// One loaded pipeline and its group-owned device.
pub struct H3PipelineInstance {
    model: Diffusion,
    device: Device,
    shifts: [f32; 2],
}

impl H3PipelineInstance {
    pub fn shifts(&self) -> [f32; 2] {
        self.shifts
    }
    pub async fn encode_text(&mut self, tokens: &[i32]) -> io::Result<diffusion::Metadata> {
        let model = &mut self.model;
        let device = &mut self.device;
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
        let token_count = tokens.shape()[0];
        let positions = H3LatentLayout::positions_for_tokens(token_count)?;
        let position_count = positions.len();
        let bytes = positions
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let position =
            Tensor::<host::Dram>::from_bytes(&bytes, vec![position_count, 3], Dtype::F64)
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

    pub(crate) async fn denoise_step(
        &mut self,
        metadata: &diffusion::Metadata,
        video_bytes: Vec<u8>,
        audio_bytes: Vec<u8>,
        timesteps: [f32; 2],
        cache: Option<&crate::profiles::TeaCacheConfig>,
        state: &mut TeaCacheState,
        cpu_workers: &CpuWorkLimiter,
        context: &RequestContext,
        cancel: &CancellationToken,
    ) -> io::Result<(Vec<f32>, Vec<f32>)> {
        let model = &mut self.model;
        let device = &mut self.device;
        let video = upload(
            device,
            video_bytes,
            H3LatentLayout::T2VA_VIDEO_ROWS.to_vec(),
            Dtype::F32,
        )
        .await?;
        let audio = upload(
            device,
            audio_bytes,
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
            let probe = read_f32_values(&hidden, device, cpu_workers.clone()).await?;
            let (full, probe) = state
                .evaluate(probe, config, cpu_workers, context, cancel)
                .await?;
            let probe = if full {
                state.previous = None;
                state.residual = None;
                for layer in rest {
                    hidden = layer
                        .forward(device, &hidden, &time, metadata)
                        .await
                        .map_err(io::Error::other)?;
                }
                let final_rows = read_f32_values(&hidden, device, cpu_workers.clone()).await?;
                let dtype = hidden.dtype();
                let residual_cancel = cancel.clone();
                let deadline = context.deadline();
                let (residual, probe) = cpu_workers
                    .spawn_blocking(cancel, deadline, "H3 TeaCache residual task", move || {
                        let mut residual = Vec::with_capacity(final_rows.len());
                        for (index, (&final_row, &probe)) in
                            final_rows.iter().zip(&probe).enumerate()
                        {
                            if index % 16_384 == 0 {
                                crate::lifecycle::check_lifecycle(&residual_cancel, deadline)?;
                            }
                            let value = final_row - probe;
                            residual.push(if dtype == Dtype::Bf16 {
                                furiosa_opt_std::prelude::bf16::from_f32(value).to_f32()
                            } else {
                                value
                            });
                        }
                        Ok((residual, probe))
                    })
                    .await
                    .map_err(io::Error::other)?;
                state.residual = Some(residual);
                probe
            } else {
                let residual = state
                    .residual
                    .take()
                    .expect("cache decision requires residual");
                let dtype = hidden.dtype();
                let reuse_cancel = cancel.clone();
                let deadline = context.deadline();
                let (probe, residual, bytes) = cpu_workers
                    .spawn_blocking(cancel, deadline, "H3 TeaCache reuse task", move || {
                        if !matches!(dtype, Dtype::Bf16 | Dtype::F32) {
                            return Err(ServeError::Unsupported(format!(
                                "TeaCache does not support hidden dtype {dtype:?}"
                            )));
                        }
                        let bytes_per_value = if dtype == Dtype::Bf16 { 2 } else { 4 };
                        let mut bytes = Vec::with_capacity(probe.len() * bytes_per_value);
                        for (index, (&probe, &residual)) in probe.iter().zip(&residual).enumerate()
                        {
                            if index % 16_384 == 0 {
                                crate::lifecycle::check_lifecycle(&reuse_cancel, deadline)?;
                            }
                            let value = probe + residual;
                            match dtype {
                                Dtype::Bf16 => bytes.extend_from_slice(
                                    &furiosa_opt_std::prelude::bf16::from_f32(value)
                                        .to_bits()
                                        .to_le_bytes(),
                                ),
                                Dtype::F32 => bytes.extend_from_slice(&value.to_le_bytes()),
                                _ => unreachable!(),
                            }
                        }
                        Ok((probe, residual, bytes))
                    })
                    .await
                    .map_err(io::Error::other)?;
                state.residual = Some(residual);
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
                probe
            };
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
            read_f32_values(&video, device, cpu_workers.clone()).await?,
            read_f32_values(&audio, device, cpu_workers.clone()).await?,
        ))
    }

    pub async fn decode_latents(
        &mut self,
        video: Vec<f32>,
        audio: Vec<f32>,
        cpu_workers: &CpuWorkLimiter,
        context: &RequestContext,
        cancel: &CancellationToken,
    ) -> io::Result<(Tensor<host::Dram>, Tensor<host::Dram>)> {
        let (video_bytes, audio_bytes) = cpu_workers
            .spawn_blocking(
                cancel,
                context.deadline(),
                "H3 latent layout conversion task",
                move || {
                    let video = H3LatentLayout::unpack_t2va_video_rows(&video)
                        .map_err(|error| ServeError::Device(error.to_string()))?;
                    let audio = H3LatentLayout::unpack_t2va_audio_rows(&audio)
                        .map_err(|error| ServeError::Device(error.to_string()))?;
                    Ok((floats(&video), floats(&audio)))
                },
            )
            .await
            .map_err(io::Error::other)?;
        let model = &mut self.model;
        let device = &mut self.device;
        let video = upload(
            device,
            video_bytes,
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
            audio_bytes,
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

pub struct H3PipelineLoadPlan {
    snapshot: CheckpointSnapshot,
    placement: Placement,
}
impl H3PipelineLoadPlan {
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
    ) -> Result<H3PipelineInstance, ServeError> {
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
        Ok(H3PipelineInstance {
            model,
            device,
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
