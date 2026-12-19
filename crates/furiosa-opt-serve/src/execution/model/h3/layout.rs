//! Fixed FL2VA request packing owned by `furiosa-opt-serve`.

use std::io;

use furiosa_opt_engine::diffusion::minimax_h3::Input;
use furiosa_opt_models::models::diffusion::minimax_h3::{
    embeddings::{Condition, Latent, Patch},
    packing::{AUDIO_TOKENS, Capacity, VIDEO_TOKENS},
};
use furiosa_opt_std::prelude::{AxisName, bf16};

pub(crate) struct H3LatentLayout;

impl H3LatentLayout {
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
        let expected = Self::T2VA_VIDEO_ROWS[0] * Self::T2VA_VIDEO_ROWS[1];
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
                                let feature = row * Self::T2VA_VIDEO_ROWS[1]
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
    ) -> io::Result<Input> {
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

        Ok(Input {
            text_rows,
            audio_rows: audio_row_indices,
            video_rows: video_row_indices,
            selected_video,
            bounds: vec![0, used, sequence],
            sequence,
            prompt,
            prompt_shape: [text_tokens, Condition::SIZE],
            positions,
            times: timesteps,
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

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}
