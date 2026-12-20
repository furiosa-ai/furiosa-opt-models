//! H3 text preparation, joint modality packing, model evaluation and media decoding.

use super::super::{State, audio, state, video};
use super::{GenerationOutput, Prediction, TextInput, invalid};
use furiosa_opt_models::models::diffusion::minimax_h3::{
    config::Statistics,
    embeddings::{Condition, Latent, Patch},
    packing::{AUDIO_TOKENS, VIDEO_TOKENS},
    video::tiling::{LATENT_SHAPE, OUTPUT_SHAPE},
};
use furiosa_opt_std::prelude::{AxisName, bf16};
use std::{io, sync::Arc};

pub(super) struct Computation {
    owner: Arc<State>,
    state: Option<state::StateLease>,
    prompt: Vec<bf16>,
    tokens: usize,
    positions: Vec<[f64; 3]>,
}

impl Computation {
    pub(super) fn reset_cache(&mut self) {
        // Preparation and every completed prediction retain this lease; failed work retires the session.
        self.state
            .as_mut()
            .expect("active H3 computation retains its admitted workspace")
            .reset_cache();
    }

    pub(super) async fn prepare(owner: Arc<State>, text: TextInput) -> io::Result<Self> {
        let count = text.count()?;
        if count == 0 || count > State::MAX_TEXT_TOKENS {
            return Err(invalid(&format!(
                "H3 text must contain 1..={} tokens",
                State::MAX_TEXT_TOKENS
            )));
        }
        let mut state = owner.state().await?;
        state.reset_generation();
        let prompt = match text {
            TextInput::Tokens(tokens) => {
                let (prepared, lease) = owner.core.prepare_text(&tokens).await?;
                let encoded = owner.core.encode(prepared).await?;
                let prompt = owner.core.download_encoded(encoded.finish().await?)?;
                drop(lease);
                prompt
            }
            TextInput::Encoded { hidden_states, .. } => hidden_states,
        };
        Ok(Self {
            owner,
            state: Some(state::StateLease::generation(state)),
            prompt,
            tokens: count,
            positions: positions(count),
        })
    }

    pub(super) async fn predict(
        &mut self,
        video_rows: &[f32],
        audio_rows: &[f32],
        times: [f32; 2],
        cached: bool,
        decide: impl FnMut(Option<(f32, f32)>) -> io::Result<bool> + Send,
    ) -> io::Result<Prediction> {
        validate_rows(video_rows, audio_rows)?;
        let audio_start = self.tokens;
        let video_start = audio_start + AUDIO_TOKENS;
        let sequence = video_start + VIDEO_TOKENS;
        let mut video = vec![0.0; sequence * Patch::SIZE];
        video[video_start * Patch::SIZE..].copy_from_slice(video_rows);
        let mut audio = vec![0.0; sequence * Latent::SIZE];
        audio[audio_start * Latent::SIZE..video_start * Latent::SIZE].copy_from_slice(audio_rows);
        let input = state::Input {
            text_rows: (0..audio_start).collect(),
            audio_rows: (audio_start..video_start).collect(),
            video_rows: (video_start..sequence).collect(),
            selected_video: (video_start..sequence).collect(),
            bounds: vec![0, sequence, sequence],
            sequence,
            prompt: self.prompt.clone(),
            prompt_shape: [self.tokens, Condition::SIZE],
            positions: self.positions.clone(),
            times,
            video,
            video_shape: [sequence, Patch::SIZE],
            audio,
            audio_shape: [sequence, Latent::SIZE],
            video_mask: vec![true; VIDEO_TOKENS],
            audio_mask: vec![true; AUDIO_TOKENS],
        };
        let state = self
            .state
            .take()
            .ok_or_else(|| invalid("H3 request no longer owns its state"))?;
        let prepared = self.owner.prepare_owned(input, state).await?;
        let output = if cached {
            prepared.forward_cached(decide).await?
        } else {
            prepared.forward().await?
        };
        let (velocities, state) = output.to_host_with_state().await?;
        self.state = Some(state);
        Ok(Prediction {
            video_velocity: velocities.video,
            audio_velocity: velocities.audio,
        })
    }

    pub(super) async fn decode(
        &mut self,
        video_rows: &[f32],
        audio_rows: &[f32],
    ) -> io::Result<GenerationOutput> {
        validate_rows(video_rows, audio_rows)?;
        let inputs = self.owner.core.inputs();
        let video = denormalize_video(video_rows, inputs.video().statistics());
        let audio = denormalize_audio(audio_rows, inputs.audio().statistics());
        let (prepared, lease) = self
            .owner
            .core
            .prepare_audio(audio::Latents::new(&[2, 32, 207], &audio)?)
            .await?;
        let waveform = self
            .owner
            .core
            .decode_audio(prepared)
            .await?
            .to_host(self.owner.device())
            .await?;
        drop(lease);
        let (prepared, lease) = self
            .owner
            .core
            .prepare_video(video::Input::new(
                &LATENT_SHAPE,
                video,
                Some(OUTPUT_SHAPE[2]),
                false,
            )?)
            .await?;
        let stream = self.owner.core.decode_video(prepared).await?;
        let mut pixels = self.owner.core.finish_video(stream).await?;
        drop(lease);
        normalize_pixels(&mut pixels);
        self.reset_cache();
        Ok(GenerationOutput {
            video: pixels,
            video_shape: OUTPUT_SHAPE,
            audio: waveform,
            audio_shape: [1, 2, audio::OUTPUT_SHAPE[2]],
            audio_sample_rate: State::AUDIO_SAMPLE_RATE,
            fps: State::FPS,
            trajectory: vec![],
            trajectory_timesteps: vec![],
        })
    }
}

fn validate_rows(video: &[f32], audio: &[f32]) -> io::Result<()> {
    if video.len() != VIDEO_TOKENS * Patch::SIZE || audio.len() != AUDIO_TOKENS * Latent::SIZE {
        return Err(invalid("H3 step requires complete video/audio latent rows"));
    }
    Ok(())
}

pub(super) fn patchify(values: &[f32]) -> Vec<f32> {
    let [_, channels, depth, height, width] = LATENT_SHAPE;
    let mut rows = Vec::with_capacity(values.len());
    for t in 0..depth {
        for y in (0..height).step_by(2) {
            for x in (0..width).step_by(2) {
                for c in 0..channels {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            rows.push(values[((c * depth + t) * height + y + dy) * width + x + dx]);
                        }
                    }
                }
            }
        }
    }
    rows
}

pub(super) fn unpatchify(rows: &[f32]) -> Vec<f32> {
    unpack(rows, |value, _| value)
}

fn denormalize_video(rows: &[f32], statistics: &Statistics<24>) -> Vec<f32> {
    unpack(rows, |value, c| {
        let scaled = value * statistics.std()[c] as f32;
        scaled + statistics.mean()[c] as f32
    })
}

fn unpack(rows: &[f32], map: impl Fn(f32, usize) -> f32) -> Vec<f32> {
    let [_, channels, depth, height, width] = LATENT_SHAPE;
    let mut values = vec![0.0; rows.len()];
    let mut at = 0;
    for t in 0..depth {
        for y in (0..height).step_by(2) {
            for x in (0..width).step_by(2) {
                for c in 0..channels {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            values[((c * depth + t) * height + y + dy) * width + x + dx] =
                                map(rows[at], c);
                            at += 1;
                        }
                    }
                }
            }
        }
    }
    values
}

fn denormalize_audio(rows: &[f32], statistics: &Statistics<32>) -> Vec<f32> {
    let mut values = vec![0.0; rows.len()];
    for channel in 0..2 {
        for t in 0..207 {
            for c in 0..32 {
                let scaled = rows[(channel * 207 + t) * 32 + c] * statistics.std()[c] as f32;
                values[(channel * 32 + c) * 207 + t] = scaled + statistics.mean()[c] as f32;
            }
        }
    }
    values
}

fn normalize_pixels(values: &mut [f32]) {
    let plane = OUTPUT_SHAPE[2..].iter().product::<usize>();
    for (channel, values) in values.chunks_exact_mut(plane).enumerate() {
        for value in values {
            *value = normalize_pixel(*value, channel);
        }
    }
}

fn normalize_pixel(value: f32, channel: usize) -> f32 {
    let mean = [0.485_f64, 0.456, 0.406][channel];
    let std = [0.229_f64, 0.224, 0.225][channel];
    let reverse_mean = (-mean / std) as f32;
    let reverse_std = (1.0 / std) as f32;
    let shifted = value - reverse_mean;
    (shifted / reverse_std).clamp(0.0, 1.0)
}

fn positions(text: usize) -> Vec<[f64; 3]> {
    let [_, _, depth, height, width] = LATENT_SHAPE;
    let area = ((height * width) as f64).sqrt();
    let axis = |dimension: usize, at: usize| {
        let ratio = dimension as f64 / area;
        let left = (1.0 - ratio) / 2.0;
        let right = left + ratio;
        let interval = (right - left) / (dimension / 2) as f64;
        (left + interval * at as f64) * 32.0
    };
    let mut positions = Vec::with_capacity(text + AUDIO_TOKENS + VIDEO_TOKENS);
    positions.extend((0..text).map(|at| [at as f64, 0.0, 0.0]));
    for channel in 0..2 {
        let edge = if channel == 0 { 0 } else { width / 2 - 1 };
        positions.extend((0..207).map(|at| [text as f64 + at as f64, 0.0, axis(width, edge)]));
    }
    let mut elapsed = 0.0;
    for t in 0..depth {
        for y in 0..height / 2 {
            for x in 0..width / 2 {
                positions.push([text as f64 + elapsed, axis(height, y), axis(width, x)]);
            }
        }
        elapsed += (5.0_f64 / 3.0) * [1.0, 4.0, 4.0, 4.0, 4.0][t % 5];
    }
    positions
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pixel_reversal_matches_independent_imagenet_normalize_values() {
        let reference = [
            (0.0_f32, [0x3ef851ec, 0x3ee978d5, 0x3ecfdf3b]),
            (0.125_f32, [0x3f037cee, 0x3ef7ced9, 0x3ede45a1]),
            (-1.0_f32, [0x3e83126f, 0x3e6d916a, 0x3e395810]),
            (1.0_f32, [0x3f36c8b4, 0x3f2e147b, 0x3f218936]),
            (0.1_f32, [0x3f0205bc, 0x3ef4f0d8, 0x3edb645a]),
            (0.01_f32, [0x3ef97e13, 0x3eea9e6f, 0x3ed10624]),
        ];
        for (value, channels) in reference {
            for (channel, bits) in channels.into_iter().enumerate() {
                assert_eq!(normalize_pixel(value, channel).to_bits(), bits);
            }
        }
        assert_eq!(normalize_pixel(-100.0, 0), 0.0);
        assert_eq!(normalize_pixel(100.0, 2), 1.0);
    }

    #[test]
    fn patch_order_round_trips_every_channel_and_spatial_corner() {
        let values: Vec<f32> = (0..LATENT_SHAPE.into_iter().product::<usize>())
            .map(|v| v as f32)
            .collect();
        let packed = patchify(&values);
        assert_eq!(unpatchify(&packed), values);
        assert_eq!(packed[0], values[0]);
        assert_eq!(packed[1], values[1]);
        assert_eq!(packed[2], values[LATENT_SHAPE[4]]);
        assert_eq!(
            packed[4],
            values[LATENT_SHAPE[2..].iter().product::<usize>()]
        );
    }
}
