//! Native MiniMax H3 pipeline loading, execution, and fixed FL2VA latent packing.

mod executor;
mod layout;
mod schedule;
mod teacache;
pub(crate) use executor::H3VideoExecutor;
pub(crate) use layout::H3LatentLayout;
pub(crate) use teacache::TeaCacheState;

use crate::{
    EngineError,
    checkpoint::CheckpointSnapshot,
    execution::model::read_f32_values,
    request::{RequestContext, SigmaShifts},
};
use furiosa_opt_models::{Diffusion, Dtype, Tensor, diffusion, host};
use furiosa_opt_std::prelude::{Device, Placement};
use std::collections::HashSet;
use tokio_util::sync::CancellationToken;

/// One loaded pipeline and its group-owned device.
pub struct H3PipelineInstance {
    model: Diffusion,
    device: Device,
    shifts: SigmaShifts,
}

impl H3PipelineInstance {
    pub fn shifts(&self) -> SigmaShifts {
        self.shifts
    }

    pub(crate) async fn synchronize(&self) -> Result<(), EngineError> {
        self.device.synchronize().await.map_err(|error| {
            EngineError::Device(format!("H3 device synchronization failed: {error}"))
        })
    }

    pub async fn encode_text(
        &mut self,
        tokens: &[i32],
    ) -> Result<diffusion::Metadata, EngineError> {
        let model = &mut self.model;
        let device = &mut self.device;
        let bytes = tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        let tokens = upload(device, bytes, vec![tokens.len()], Dtype::I32).await?;
        let output = model.text().forward(device, &tokens).await?;
        let token_count = tokens.shape()[0];
        let positions = H3LatentLayout::positions_for_tokens(token_count)
            .map_err(|error| EngineError::Capacity(error.to_string()))?;
        let position_count = positions.len();
        let bytes = positions
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let position =
            Tensor::<host::Dram>::from_bytes(&bytes, vec![position_count, 3], Dtype::F64)?;
        let metadata = model
            .metadata(&diffusion::Input {
                condition: output,
                position,
            })
            .map_err(EngineError::from)?;
        metadata.to_device(device).await.map_err(EngineError::from)
    }

    pub(crate) async fn denoise_step(
        &mut self,
        metadata: &diffusion::Metadata,
        video_bytes: Vec<u8>,
        audio_bytes: Vec<u8>,
        timesteps: [f32; 2],
        cache: Option<&crate::profiles::TeaCacheConfig>,
        state: &mut TeaCacheState,
        context: &RequestContext,
        cancel: &CancellationToken,
    ) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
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
            .ok_or_else(|| EngineError::Internal("pipeline has no default denoiser".into()))?;
        let step = diffusion::Step {
            time,
            latent: diffusion::Latent::AudioVideo { video, audio },
        };
        let output = if let Some(config) = cache {
            let (mut hidden, time) = expert.embed().forward(device, &step, metadata).await?;
            let (first, rest) = expert
                .blocks()
                .split_first()
                .ok_or_else(|| EngineError::Internal("H3 expert has no blocks".into()))?;
            hidden = first.forward(device, &hidden, &time, metadata).await?;
            let probe = read_f32_values(&hidden, device)
                .await
                .map_err(|error| EngineError::Device(error.to_string()))?;
            let (full, probe) = state.evaluate(probe, config, context, cancel).await?;
            let probe = if full {
                state.previous = None;
                state.residual = None;
                for layer in rest {
                    hidden = layer.forward(device, &hidden, &time, metadata).await?;
                }
                let final_rows = read_f32_values(&hidden, device)
                    .await
                    .map_err(|error| EngineError::Device(error.to_string()))?;
                let dtype = hidden.dtype();
                let residual_cancel = cancel.clone();
                let deadline = context.deadline();
                let (residual, probe) = crate::lifecycle::spawn_blocking(
                    cancel,
                    deadline,
                    "H3 TeaCache residual task",
                    move || {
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
                    },
                )
                .await?;
                state.residual = Some(residual);
                probe
            } else {
                let residual = state.residual.take().ok_or_else(|| {
                    EngineError::Internal("TeaCache selected reuse without a saved residual".into())
                })?;
                let dtype = hidden.dtype();
                let reuse_cancel = cancel.clone();
                let deadline = context.deadline();
                let (probe, residual, bytes) = crate::lifecycle::spawn_blocking(
                    cancel,
                    deadline,
                    "H3 TeaCache reuse task",
                    move || {
                        TeaCacheState::reconstruct(probe, residual, dtype, || {
                            crate::lifecycle::check_lifecycle(&reuse_cancel, deadline)
                        })
                    },
                )
                .await?;
                state.residual = Some(residual);
                let host = Tensor::<host::Storage>::from_bytes(
                    bytes,
                    hidden.shape().to_vec(),
                    hidden.dtype(),
                )?;
                host.to_device(device).output(&mut hidden).await?;
                probe
            };
            let output = expert
                .head()
                .forward(device, &hidden, &time, metadata)
                .await?;
            state.previous = Some(probe);
            output
        } else {
            expert.forward(device, &step, metadata).await?
        };
        let diffusion::Output::AudioVideo { video, audio } = output else {
            return Err(EngineError::Device(
                "H3 did not return audio/video velocities".into(),
            ));
        };
        Ok((
            read_f32_values(&video, device)
                .await
                .map_err(|error| EngineError::Device(error.to_string()))?,
            read_f32_values(&audio, device)
                .await
                .map_err(|error| EngineError::Device(error.to_string()))?,
        ))
    }

    pub async fn decode_latents(
        &mut self,
        video: Vec<f32>,
        audio: Vec<f32>,
        context: &RequestContext,
        cancel: &CancellationToken,
    ) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
        let decode_cancel = cancel.clone();
        let deadline = context.deadline();
        let (video_bytes, audio_bytes) = crate::lifecycle::spawn_blocking(
            cancel,
            deadline,
            "H3 latent layout conversion task",
            move || {
                let video = H3LatentLayout::unpack_t2va_video_rows_with_check(&video, || {
                    crate::lifecycle::check_lifecycle(&decode_cancel, deadline)
                })?;
                let video_bytes = floats_with_check(&video, || {
                    crate::lifecycle::check_lifecycle(&decode_cancel, deadline)
                })?;
                crate::lifecycle::check_lifecycle(&decode_cancel, deadline)?;
                let audio = H3LatentLayout::unpack_t2va_audio_rows_with_check(&audio, || {
                    crate::lifecycle::check_lifecycle(&decode_cancel, deadline)
                })?;
                let audio_bytes = floats_with_check(&audio, || {
                    crate::lifecycle::check_lifecycle(&decode_cancel, deadline)
                })?;
                Ok((video_bytes, audio_bytes))
            },
        )
        .await?;
        let model = &mut self.model;
        let device = &mut self.device;
        let video = upload(
            device,
            video_bytes,
            H3LatentLayout::T2VA_VIDEO_LATENT_SHAPE.to_vec(),
            Dtype::F32,
        )
        .await?;
        let video = model.video().forward(device, &video).await?;
        let video = read_f32_values(&video, device)
            .await
            .map_err(|error| EngineError::Device(error.to_string()))?;
        crate::lifecycle::check_lifecycle(cancel, context.deadline())?;
        let audio = upload(
            device,
            audio_bytes,
            H3LatentLayout::T2VA_AUDIO_LATENT_SHAPE.to_vec(),
            Dtype::F32,
        )
        .await?;
        let vae = model
            .audio()
            .ok_or_else(|| EngineError::Internal("H3 has no audio decoder".into()))?;
        let audio = vae.forward(device, &audio).await?;
        let audio = read_f32_values(&audio, device)
            .await
            .map_err(|error| EngineError::Device(error.to_string()))?;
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
    ) -> Result<Self, EngineError> {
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
            return Err(EngineError::Config(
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
    ) -> Result<(H3PipelineInstance, crate::devices::Devices), EngineError> {
        let (model, device, shifts, devices) = tokio::task::spawn_blocking(move || {
            let mut devices = devices;
            let checkpoint = self.snapshot.open()?;
            let shifts =
                &checkpoint.configs["model_index.json"]["_minimax_h3"]["sigma_shift_scales"];
            let shifts = SigmaShifts {
                video: shifts["video"]
                    .as_f64()
                    .map(|value| value as f32)
                    .filter(|value| value.is_finite() && *value > 0.0)
                    .ok_or_else(|| {
                        EngineError::Unsupported(
                            "H3 video sigma shift must be positive and finite".into(),
                        )
                    })?,
                audio: shifts["audio"]
                    .as_f64()
                    .map(|value| value as f32)
                    .filter(|value| value.is_finite() && *value > 0.0)
                    .ok_or_else(|| {
                        EngineError::Unsupported(
                            "H3 audio sigma shift must be positive and finite".into(),
                        )
                    })?,
            };
            let staged =
                Diffusion::<host::Storage>::new(&checkpoint, diffusion::Options::default())?
                    .to_host()?;
            let mut device = devices
                .open(self.placement)
                .map_err(|error| EngineError::Device(format!("open H3 device: {error}")))?;
            let model = staged.to_device(&mut device)?;
            Ok::<_, EngineError>((model, device, shifts, devices))
        })
        .await
        .map_err(|error| EngineError::Internal(format!("H3 model load task: {error}")))??;
        Ok((
            H3PipelineInstance {
                model,
                device,
                shifts,
            },
            devices,
        ))
    }
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn floats_with_check(
    values: &[f32],
    mut check: impl FnMut() -> Result<(), EngineError>,
) -> Result<Vec<u8>, EngineError> {
    let byte_count = values
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| EngineError::Capacity("H3 latent byte length overflows".into()))?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(byte_count).map_err(|error| {
        EngineError::Capacity(format!("H3 latent byte allocation failed: {error}"))
    })?;
    for chunk in values.chunks(16_384) {
        check()?;
        for value in chunk {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    check()?;
    Ok(bytes)
}
async fn upload(
    device: &mut Device,
    bytes: Vec<u8>,
    shape: Vec<usize>,
    dtype: Dtype,
) -> Result<Tensor, EngineError> {
    let tensor = Tensor::<host::Storage>::from_bytes(bytes, shape, dtype)?;
    tensor.to_device(device).await.map_err(EngineError::from)
}
