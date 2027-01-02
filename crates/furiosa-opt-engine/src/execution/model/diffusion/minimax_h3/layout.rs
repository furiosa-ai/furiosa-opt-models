//! Fixed FL2VA latent packing for the native H3 pipeline.

use std::io;

const VIDEO_CHANNELS: usize = 24;
const VIDEO_LATENT_T: usize = 37;
const VIDEO_LATENT_H: usize = 48;
const VIDEO_LATENT_W: usize = 84;
const VIDEO_PATCH_H: usize = 2;
const VIDEO_PATCH_W: usize = 2;
const AUDIO_CHANNELS: usize = 2;
const AUDIO_FEATURES: usize = 32;
const AUDIO_T: usize = 207;
const VIDEO_TOKENS: usize =
    VIDEO_LATENT_T * (VIDEO_LATENT_H / VIDEO_PATCH_H) * (VIDEO_LATENT_W / VIDEO_PATCH_W);
const VIDEO_WIDTH: usize = VIDEO_CHANNELS * VIDEO_PATCH_H * VIDEO_PATCH_W;
const AUDIO_TOKENS: usize = AUDIO_CHANNELS * AUDIO_T;
const AUDIO_WIDTH: usize = AUDIO_FEATURES;

pub(crate) struct H3LatentLayout;

impl H3LatentLayout {
    /// Fixed channel-first latent shape used to initialize FL2VA video noise and decode output.
    pub const T2VA_VIDEO_LATENT_SHAPE: [usize; 5] = [
        1,
        VIDEO_CHANNELS,
        VIDEO_LATENT_T,
        VIDEO_LATENT_H,
        VIDEO_LATENT_W,
    ];
    /// Fixed channel-first latent shape used to initialize FL2VA audio noise and decode output.
    pub const T2VA_AUDIO_LATENT_SHAPE: [usize; 3] = [AUDIO_CHANNELS, AUDIO_FEATURES, AUDIO_T];
    /// Fixed packed `[rows, width]` geometry accepted by FL2VA denoising calls.
    pub const T2VA_VIDEO_ROWS: [usize; 2] = [VIDEO_TOKENS, VIDEO_WIDTH];
    /// Fixed packed `[rows, width]` geometry accepted by FL2VA denoising calls.
    pub const T2VA_AUDIO_ROWS: [usize; 2] = [AUDIO_TOKENS, AUDIO_WIDTH];

    /// Convert channel-first `[1, 24, 37, 48, 84]` video latents into FL2VA patch rows.
    pub fn pack_t2va_video_latent(latent: &[f32]) -> io::Result<Vec<f32>> {
        Self::pack_t2va_video_latent_with_check(latent, || Ok(())).map_err(|error| match error {
            crate::EngineError::Io(error) => error,
            error => io::Error::other(error.to_string()),
        })
    }

    pub fn pack_t2va_video_latent_with_check(
        latent: &[f32],
        mut check: impl FnMut() -> Result<(), crate::EngineError>,
    ) -> Result<Vec<f32>, crate::EngineError> {
        let expected = Self::T2VA_VIDEO_ROWS[0] * Self::T2VA_VIDEO_ROWS[1];
        if latent.len() != expected {
            return Err(invalid(format!(
                "H3 channel-first video latent must contain {expected} FP32 values"
            ))
            .into());
        }
        let mut packed = filled(expected, 0.0, "patchified video latent")?;
        let patch_h = VIDEO_LATENT_H / VIDEO_PATCH_H;
        let patch_w = VIDEO_LATENT_W / VIDEO_PATCH_W;
        for time in 0..VIDEO_LATENT_T {
            for height in 0..patch_h {
                for width in 0..patch_w {
                    let row = (time * patch_h + height) * patch_w + width;
                    if row % 128 == 0 {
                        check()?;
                    }
                    for channel in 0..VIDEO_CHANNELS {
                        for inner_h in 0..VIDEO_PATCH_H {
                            for inner_w in 0..VIDEO_PATCH_W {
                                let source = (((channel * VIDEO_LATENT_T + time) * VIDEO_LATENT_H
                                    + height * VIDEO_PATCH_H
                                    + inner_h)
                                    * VIDEO_LATENT_W)
                                    + width * VIDEO_PATCH_W
                                    + inner_w;
                                let feature =
                                    (channel * VIDEO_PATCH_H + inner_h) * VIDEO_PATCH_W + inner_w;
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
        Self::unpack_t2va_video_rows_with_check(rows, || Ok(())).map_err(|error| match error {
            crate::EngineError::Io(error) => error,
            error => io::Error::other(error.to_string()),
        })
    }

    pub fn unpack_t2va_video_rows_with_check(
        rows: &[f32],
        mut check: impl FnMut() -> Result<(), crate::EngineError>,
    ) -> Result<Vec<f32>, crate::EngineError> {
        let expected = Self::T2VA_VIDEO_ROWS[0] * Self::T2VA_VIDEO_ROWS[1];
        if rows.len() != expected {
            return Err(invalid(format!(
                "H3 packed video rows must contain {expected} FP32 values"
            ))
            .into());
        }
        let mut latent = filled(expected, 0.0, "unpatchified video latent")?;
        let patch_h = VIDEO_LATENT_H / VIDEO_PATCH_H;
        let patch_w = VIDEO_LATENT_W / VIDEO_PATCH_W;
        for time in 0..VIDEO_LATENT_T {
            for height in 0..patch_h {
                for width in 0..patch_w {
                    let row = (time * patch_h + height) * patch_w + width;
                    check()?;
                    for channel in 0..VIDEO_CHANNELS {
                        for inner_h in 0..VIDEO_PATCH_H {
                            for inner_w in 0..VIDEO_PATCH_W {
                                let feature = row * Self::T2VA_VIDEO_ROWS[1]
                                    + (channel * VIDEO_PATCH_H + inner_h) * VIDEO_PATCH_W
                                    + inner_w;
                                let destination = (((channel * VIDEO_LATENT_T + time)
                                    * VIDEO_LATENT_H
                                    + height * VIDEO_PATCH_H
                                    + inner_h)
                                    * VIDEO_LATENT_W)
                                    + width * VIDEO_PATCH_W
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
        Self::unpack_t2va_audio_rows_with_check(rows, || Ok(())).map_err(|error| match error {
            crate::EngineError::Io(error) => error,
            error => io::Error::other(error.to_string()),
        })
    }

    pub fn unpack_t2va_audio_rows_with_check(
        rows: &[f32],
        mut check: impl FnMut() -> Result<(), crate::EngineError>,
    ) -> Result<Vec<f32>, crate::EngineError> {
        let expected = Self::T2VA_AUDIO_ROWS[0] * Self::T2VA_AUDIO_ROWS[1];
        if rows.len() != expected {
            return Err(invalid(format!(
                "H3 packed audio rows must contain {expected} FP32 values"
            ))
            .into());
        }
        let mut latent = filled(expected, 0.0, "unpacked audio latent")?;
        for channel in 0..AUDIO_CHANNELS {
            for time in 0..AUDIO_T {
                check()?;
                let row = channel * AUDIO_T + time;
                for feature in 0..AUDIO_FEATURES {
                    latent[(channel * AUDIO_FEATURES + feature) * AUDIO_T + time] =
                        rows[row * AUDIO_FEATURES + feature];
                }
            }
        }
        Ok(latent)
    }

    /// Pack channel-first `[2, 32, 207]` audio noise into FL2VA `[414, 32]` rows.
    pub fn pack_t2va_audio_latent(latent: &[f32]) -> io::Result<Vec<f32>> {
        let expected = Self::T2VA_AUDIO_ROWS[0] * Self::T2VA_AUDIO_ROWS[1];
        if latent.len() != expected {
            return Err(invalid(format!(
                "H3 channel-first audio latent must contain {expected} FP32 values"
            )));
        }
        let mut rows = filled(expected, 0.0, "packed audio latent")?;
        for channel in 0..AUDIO_CHANNELS {
            for time in 0..AUDIO_T {
                for feature in 0..AUDIO_FEATURES {
                    let source = (channel * AUDIO_FEATURES + feature) * AUDIO_T + time;
                    let destination = (channel * AUDIO_T + time) * AUDIO_FEATURES + feature;
                    rows[destination] = latent[source];
                }
            }
        }
        Ok(rows)
    }

    pub fn positions_for_tokens(text_tokens: usize) -> io::Result<Vec<[f64; 3]>> {
        let sequence = text_tokens
            .checked_add(AUDIO_TOKENS)
            .and_then(|length| length.checked_add(VIDEO_TOKENS))
            .ok_or_else(|| io::Error::other("H3 position sequence length overflows"))?;
        t2va_positions(
            text_tokens,
            sequence,
            VIDEO_LATENT_T,
            VIDEO_LATENT_H,
            VIDEO_LATENT_W,
            VIDEO_PATCH_H,
            VIDEO_PATCH_W,
            AUDIO_T,
        )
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

    if latent_t == 0
        || latent_h == 0
        || latent_w == 0
        || patch_h == 0
        || patch_w == 0
        || audio_t == 0
        || latent_h < patch_h
        || latent_w < patch_w
    {
        return Err(io::Error::other("H3 positional geometry must be positive"));
    }
    let video_rows = latent_t
        .checked_mul(latent_h / patch_h)
        .and_then(|rows| rows.checked_mul(latent_w / patch_w))
        .ok_or_else(|| io::Error::other("H3 positional video row count overflows"))?;
    let expected_sequence = text_tokens
        .checked_add(
            audio_t
                .checked_mul(2)
                .ok_or_else(|| io::Error::other("H3 positional audio row count overflows"))?,
        )
        .and_then(|rows| rows.checked_add(video_rows))
        .ok_or_else(|| io::Error::other("H3 position sequence length overflows"))?;
    if sequence != expected_sequence {
        return Err(io::Error::other(format!(
            "H3 position sequence has {sequence} rows; expected {expected_sequence}"
        )));
    }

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
    let Some(first_width) = w_grid.first().copied() else {
        return Err(io::Error::other("H3 positional width grid is empty"));
    };
    let Some(last_width) = w_grid.last().copied() else {
        return Err(io::Error::other("H3 positional width grid is empty"));
    };
    let audio_start = text_tokens;
    for channel in 0..2 {
        for time in 0..audio_t {
            let row = audio_start + channel * audio_t + time;
            positions[row][0] = text_tokens as f64 + time as f64;
            positions[row][2] = if channel == 0 {
                first_width
            } else {
                last_width
            };
        }
    }

    let video_start = audio_start + 2 * audio_t;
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

fn filled<T: Clone>(count: usize, value: T, name: &str) -> io::Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|error| io::Error::other(format!("H3 {name} allocation failed: {error}")))?;
    values.resize(count, value);
    Ok(values)
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coordinate_coded_video_rows_round_trip_patch_order() {
        let latent = (0..H3LatentLayout::T2VA_VIDEO_ROWS[0] * H3LatentLayout::T2VA_VIDEO_ROWS[1])
            .map(|index| index as f32)
            .collect::<Vec<_>>();
        let rows = H3LatentLayout::pack_t2va_video_latent(&latent).unwrap();
        let restored = H3LatentLayout::unpack_t2va_video_rows(&rows).unwrap();
        assert_eq!(restored, latent);
    }

    /// Check packed coordinates against the channel-first source definition, independently of
    /// the unpacker. The model packs temporal/spatial rows first and each row's features as
    /// channel followed by the 2x2 patch offsets.
    #[test]
    fn fl2va_video_pack_matches_coordinate_mapping() {
        const CHANNELS: usize = 24;
        const TIME: usize = 37;
        const HEIGHT: usize = 48;
        const WIDTH: usize = 84;
        let coordinate = |channel, time, height, width| {
            (channel * 100_000 + time * 1_000 + height * 100 + width) as f32
        };
        let mut latent = vec![0.0; CHANNELS * TIME * HEIGHT * WIDTH];
        for channel in 0..CHANNELS {
            for time in 0..TIME {
                for height in 0..HEIGHT {
                    for width in 0..WIDTH {
                        let index = ((channel * TIME + time) * HEIGHT + height) * WIDTH + width;
                        latent[index] = coordinate(channel, time, height, width);
                    }
                }
            }
        }
        let rows = H3LatentLayout::pack_t2va_video_latent(&latent).unwrap();
        let restored = H3LatentLayout::unpack_t2va_video_rows(&rows).unwrap();
        for &(channel, time, height, width) in
            &[(0, 0, 0, 0), (0, 1, 2, 3), (7, 9, 17, 41), (23, 36, 47, 83)]
        {
            let row = (time * (HEIGHT / 2) + height / 2) * (WIDTH / 2) + width / 2;
            let feature = channel * 4 + (height % 2) * 2 + width % 2;
            assert_eq!(
                rows[row * VIDEO_WIDTH + feature],
                coordinate(channel, time, height, width),
                "c={channel}, t={time}, h={height}, w={width}"
            );
            let source = ((channel * TIME + time) * HEIGHT + height) * WIDTH + width;
            assert_eq!(restored[source], coordinate(channel, time, height, width));
        }
    }

    /// Check audio row/channel order against the channel-first `[2, 32, 207]` contract.
    #[test]
    fn fl2va_audio_unpack_matches_channel_first_mapping() {
        const CHANNELS: usize = 2;
        const FEATURES: usize = 32;
        const TIME: usize = 207;
        let coordinate = |channel, time, feature| (channel * 100_000 + time * 100 + feature) as f32;
        let mut rows = vec![0.0; CHANNELS * TIME * FEATURES];
        for channel in 0..CHANNELS {
            for time in 0..TIME {
                for feature in 0..FEATURES {
                    rows[(channel * TIME + time) * FEATURES + feature] =
                        coordinate(channel, time, feature);
                }
            }
        }
        let latent = H3LatentLayout::unpack_t2va_audio_rows(&rows).unwrap();
        for &(channel, time, feature) in &[
            (0, 0, 0),
            (0, 206, 31),
            (1, 0, 0),
            (1, 103, 17),
            (1, 206, 31),
        ] {
            let destination = (channel * FEATURES + feature) * TIME + time;
            assert_eq!(
                latent[destination],
                coordinate(channel, time, feature),
                "channel={channel}, time={time}, feature={feature}"
            );
        }
    }

    #[test]
    fn fl2va_audio_noise_pack_preserves_channel_time_feature_order() {
        const CHANNELS: usize = 2;
        const FEATURES: usize = 32;
        const TIME: usize = 207;
        let coordinate =
            |channel, feature, time| (channel * 1_000_000 + feature * 1_000 + time) as f32;
        let mut channel_first = vec![0.0; CHANNELS * FEATURES * TIME];
        for channel in 0..CHANNELS {
            for feature in 0..FEATURES {
                for time in 0..TIME {
                    channel_first[(channel * FEATURES + feature) * TIME + time] =
                        coordinate(channel, feature, time);
                }
            }
        }

        let packed = H3LatentLayout::pack_t2va_audio_latent(&channel_first).unwrap();
        let expected = (0..CHANNELS)
            .flat_map(|channel| {
                (0..TIME).flat_map(move |time| {
                    (0..FEATURES).map(move |feature| coordinate(channel, feature, time))
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(packed, expected);
        assert_eq!(
            H3LatentLayout::unpack_t2va_audio_rows(&packed).unwrap(),
            channel_first
        );
    }

    #[test]
    fn coordinate_coded_t2va_positions_preserve_text_audio_and_video_order() {
        let text_tokens = 3;
        let latent_t = 2;
        let latent_h = 4;
        let latent_w = 4;
        let patch = 2;
        let audio_t = 2;
        let video_rows = latent_t * (latent_h / patch) * (latent_w / patch);
        let positions = t2va_positions(
            text_tokens,
            text_tokens + audio_t * 2 + video_rows,
            latent_t,
            latent_h,
            latent_w,
            patch,
            patch,
            audio_t,
        )
        .unwrap();

        assert_eq!(
            &positions[..text_tokens],
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        );
        assert_eq!(positions[3], [3.0, 0.0, 0.0]);
        assert_eq!(positions[4], [4.0, 0.0, 0.0]);
        assert_eq!(positions[5], [3.0, 0.0, 16.0]);
        assert_eq!(positions[6], [4.0, 0.0, 16.0]);
        assert_eq!(positions[7], [3.0, 0.0, 0.0]);
        assert_eq!(positions[8], [3.0, 0.0, 16.0]);
        assert_eq!(positions[9], [3.0, 16.0, 0.0]);
        assert_eq!(positions[10], [3.0, 16.0, 16.0]);
        assert_eq!(positions[11], [3.0 + 5.0 / 3.0, 0.0, 0.0]);
    }

    /// Pin positions for the actual FL2VA geometry against vLLM-Omni's fixed-profile formula.
    #[test]
    fn fl2va_positions_match_reference_geometry() {
        let text_tokens = 3;
        let positions = H3LatentLayout::positions_for_tokens(text_tokens).unwrap();
        let video_start = text_tokens + AUDIO_TOKENS;
        let frame_rows = (48 / 2) * (84 / 2);
        assert_eq!(positions.len(), text_tokens + AUDIO_TOKENS + VIDEO_TOKENS);
        assert_eq!(positions[0], [0.0, 0.0, 0.0]);
        assert_eq!(positions[2], [2.0, 0.0, 0.0]);
        assert_eq!(positions[text_tokens], [3.0, 0.0, -5.166010488516722]);
        assert_eq!(
            positions[text_tokens + AUDIO_TOKENS / 2],
            [3.0, 0.0, 36.158105227158785]
        );
        assert_eq!(
            positions[video_start],
            [3.0, 3.9051368637047297, -5.166010488516722]
        );
        assert_eq!(
            positions[video_start + 1],
            [3.0, 3.9051368637047297, -4.158105227158783]
        );
        assert_eq!(
            positions[video_start + 42],
            [3.0, 4.913042125062669, -5.166010488516722]
        );
        assert_eq!(
            positions[video_start + frame_rows],
            [3.0 + 5.0 / 3.0, 3.9051368637047297, -5.166010488516722]
        );
        assert!(
            (positions[video_start + 5 * frame_rows][0] - (3.0 + (1.0 + 4.0 * 4.0) * (5.0 / 3.0)))
                .abs()
                < 1e-12
        );
    }
}
