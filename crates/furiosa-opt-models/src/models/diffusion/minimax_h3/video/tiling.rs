//! Fixed-profile tile geometry and latent packing for H3's video decoder.

use super::{Chips, PixelChannels as Patch, TileRows as Rows, video};
use crate::Error;
use crate::tensor::{Dtype, Tensor, host};
use furiosa_opt_std::prelude::*;
use video::{Parts, TOKENS};

/// The fixed request's owned latent values in channel, time, row, column order.
pub(crate) struct Latents {
    values: Vec<f32>,
}

impl Latents {
    /// Parses contiguous FP32 `[1,24,37,48,84]` latents.
    pub(crate) fn new(latents: &Tensor<host::Dram>) -> Result<Self, Error> {
        if latents.dtype() != Dtype::F32 || latents.shape() != LATENT_SHAPE {
            return Err(Error::InvalidInput(
                "video decoding requires float32 [1,24,37,48,84] latents".into(),
            ));
        }
        Ok(Self {
            values: bytemuck::pod_collect_to_vec(latents.bytes()?),
        })
    }

    /// Pack four spatial tiles of a clip, retaining the decoder's chip and row strides.
    /// Each live row is `[z_hi | z_lo | z_hi | 0]`; unused lanes and all rows after
    /// token 1,791 are finite positive zero, including register and class-token input rows.
    /// Values are packed directly, without latent mean or standard-deviation transforms.
    pub(super) fn pack(&self, group: GroupIndex) -> Packed {
        let mut values = vec![bf16::from_f32(0.0); Chips::SIZE * Rows::SIZE * Parts::SIZE];
        for chip in 0..Chips::SIZE {
            let tile = group.spatial() * Chips::SIZE + chip;
            let top = LATENT_TOPS[tile / LATENT_LEFTS.len()];
            let left = LATENT_LEFTS[tile % LATENT_LEFTS.len()];
            for token in 0..TOKENS {
                for channel in 0..CHANNELS {
                    let index =
                        ((channel * LATENT_TIME + group.clip() * CLIP_STRIDE + token / 256)
                            * LATENT_HEIGHT
                            + top
                            + token / 16 % 16)
                            * LATENT_WIDTH
                            + left
                            + token % 16;
                    let value = self.values[index];
                    let high = bf16::from_f32(value);
                    let low = bf16::from_f32(value - high.to_f32());
                    for (part, value) in [high, low, high].into_iter().enumerate() {
                        let at =
                            (chip * Rows::SIZE + token) * Parts::SIZE + part * CHANNELS + channel;
                        values[at] = value;
                    }
                }
            }
        }
        HostTensor::from_vec(values)
    }
}

/// One of 49 calls: seven spatial groups for each of seven clips, in that order.
/// Construction checks `0..GROUPS`; the private representation cannot name another profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GroupIndex(usize);

impl GroupIndex {
    /// The call index in `0..49`.
    pub(super) const fn index(self) -> usize {
        self.0
    }

    /// The temporal clip in `0..7`, starting at latent frame `5 * clip`.
    pub(super) const fn clip(self) -> usize {
        self.0 / SPATIAL_GROUPS
    }

    /// The spatial group in `0..7`, four consecutive row-major tiles per group.
    pub(super) const fn spatial(self) -> usize {
        self.0 % SPATIAL_GROUPS
    }
}

impl TryFrom<usize> for GroupIndex {
    type Error = Error;

    fn try_from(index: usize) -> Result<Self, Error> {
        if index >= GROUPS {
            return Err(Error::InvalidInput(format!(
                "video group index must be in 0..{GROUPS}, got {index}"
            )));
        }
        Ok(Self(index))
    }
}

/// Packed input retains the ordinary decoder's four-chip, 2,048-row, 128-part mapping.
type Packed = HostTensor<bf16, m![{ Chips }, { m![Rows, Parts] }]>;

pub(crate) const LATENT_SHAPE: [usize; 5] = [1, CHANNELS, LATENT_TIME, LATENT_HEIGHT, LATENT_WIDTH];
pub(crate) const OUTPUT_SHAPE: [usize; 5] = [
    1,
    3,
    CLIPS * CLIP_FRAMES + FADE_FRAMES.end - FADE_FRAMES.start,
    HEIGHT,
    WIDTH,
];
pub(super) const GROUPS: usize = CLIPS * SPATIAL_GROUPS;
/// Contiguous decoded FP32 values, including each chip's padding rows.
pub(super) const DECODED_VALUES: usize = Chips::SIZE * Rows::SIZE * Patch::SIZE;
pub(super) const TILE_SHAPE: [usize; 4] = [
    3,
    TOKENS / (TILE_LATENTS * TILE_LATENTS) * TEMPORAL_RATIO,
    TILE_SIZE,
    TILE_SIZE,
];
pub(crate) const CLIP_FRAMES: usize = 17;
pub(crate) const TILE_SIZE: usize = 256;
pub(crate) const MIN_OVERLAP: usize = 64;
pub(crate) const SPATIAL_RATIO: usize = 16;
pub(crate) const TEMPORAL_RATIO: usize = 4;

pub(super) const CLIPS: usize = (LATENT_TIME - TILE_SHAPE[1] / TEMPORAL_RATIO) / CLIP_STRIDE + 1;
pub(super) const KEPT_FRAMES: std::ops::Range<usize> = PRE_PADDING..CLIP_STRIDE * TEMPORAL_RATIO;
pub(super) const FADE_FRAMES: std::ops::Range<usize> =
    CLIP_STRIDE * TEMPORAL_RATIO + PRE_PADDING..TILE_SHAPE[1];

const CHANNELS: usize = 24;
const LATENT_TIME: usize = 37;
const LATENT_HEIGHT: usize = 48;
const LATENT_WIDTH: usize = 84;
const HEIGHT: usize = LATENT_HEIGHT * SPATIAL_RATIO;
const WIDTH: usize = LATENT_WIDTH * SPATIAL_RATIO;
const CLIP_STRIDE: usize = CLIP_FRAMES.div_ceil(TEMPORAL_RATIO);
const PRE_PADDING: usize = CLIP_STRIDE * TEMPORAL_RATIO - CLIP_FRAMES;
const TILE_LATENTS: usize = TILE_SIZE / SPATIAL_RATIO;
const MAX_STRIDE: usize = (TILE_SIZE - MIN_OVERLAP) / SPATIAL_RATIO;
const LATENT_TOPS: [usize; tile_count(LATENT_HEIGHT)] = tile_origins(LATENT_HEIGHT);
const LATENT_LEFTS: [usize; tile_count(LATENT_WIDTH)] = tile_origins(LATENT_WIDTH);
pub(super) const SPATIAL_GROUPS: usize = TILES / Chips::SIZE;
pub(super) const TILES: usize = LATENT_TOPS.len() * LATENT_LEFTS.len();
pub(super) const PIXEL_TOPS: [usize; LATENT_TOPS.len()] = pixel_origins(LATENT_TOPS);
pub(super) const PIXEL_LEFTS: [usize; LATENT_LEFTS.len()] = pixel_origins(LATENT_LEFTS);

const fn tile_count(extent: usize) -> usize {
    (extent - TILE_LATENTS).div_ceil(MAX_STRIDE) + 1
}

// Spread the extra overlap in whole latent pixels, with the earliest tiles taking the remainder.
const fn tile_origins<const N: usize>(extent: usize) -> [usize; N] {
    let mut origins = [0; N];
    let gaps = N - 1;
    let distance = extent - TILE_LATENTS;
    let stride = distance / gaps;
    let shorter = gaps - distance % gaps;
    let mut i = 1;
    while i < N {
        let step = stride + (i > shorter) as usize;
        origins[i] = origins[i - 1] + step;
        i += 1;
    }
    origins
}

const fn pixel_origins<const N: usize>(mut origins: [usize; N]) -> [usize; N] {
    let mut i = 0;
    while i < N {
        origins[i] *= SPATIAL_RATIO;
        i += 1;
    }
    origins
}

const _: () = {
    assert!(Chips::SIZE == 4 && Rows::SIZE == 2048 && Parts::SIZE == 128);
    assert!(TOKENS == 1792 && Patch::SIZE == 3072);
    assert!(TILES.is_multiple_of(Chips::SIZE));
};

#[cfg(test)]
mod tests {
    use super::*;

    fn latents(values: &[f32], shape: [usize; 5]) -> Result<Latents, Error> {
        let bytes = f32::to_buf(values);
        let latents = Tensor::<host::Dram>::from_bytes(&bytes, shape.to_vec(), Dtype::F32)?;
        Latents::new(&latents)
    }

    /// Another shape of as many values, and another dtype of the same shape, are refused.
    #[test]
    fn refuses_other_latent_layouts() -> Result<(), Error> {
        let values = vec![0.0; 24 * 37 * 48 * 84];
        assert!(latents(&values, [1, 24, 37, 48, 84]).is_ok());
        let transposed = latents(&values, [1, 24, 37, 84, 48]);
        let narrow = Tensor::<host::Dram>::empty(LATENT_SHAPE.to_vec(), Dtype::Bf16)?;
        for refused in [transposed, Latents::new(&narrow)] {
            assert!(matches!(refused, Err(Error::InvalidInput(_))));
        }
        Ok(())
    }

    /// Pins latent channel order, low parts, four-chip tile order and finite input padding.
    #[test]
    fn preserves_video_latents() {
        assert!(GroupIndex::try_from(GROUPS).is_err());
        // Chip, channel, local [time, y, x], and exact binary high/residual values.
        // Each marker lies outside the other three tiles, so all other lanes stay zero.
        let markers = [
            (0, 0, [0, 0, 0], 1.0, 1.0 / 512.0),
            (1, 1, [1, 15, 10], -2.0, -1.0 / 256.0),
            (2, 7, [5, 7, 5], 4.0, 1.0 / 128.0),
            (3, 23, [6, 14, 15], -8.0, 1.0 / 128.0),
        ];
        // Seven clips start five latent frames apart. The 4x7 spatial grid groups
        // four consecutive tiles; these are first, middle, and final call coordinates.
        for (group, first_frame, origins) in [
            (0, 0, [[0, 0], [0, 11], [0, 22], [0, 33]]),
            (24, 15, [[10, 56], [10, 68], [21, 0], [21, 11]]),
            (48, 30, [[32, 33], [32, 44], [32, 56], [32, 68]]),
        ] {
            let mut latent = vec![0.0; 24 * 37 * 48 * 84];
            let mut expected = vec![bf16::from_f32(0.0); 4 * 2048 * 128];
            for (chip, channel, [time, y, x], high, residual) in markers {
                let [top, left] = origins[chip];
                let source = ((channel * 37 + first_frame + time) * 48 + top + y) * 84 + left + x;
                latent[source] = high + residual;
                // A clip is seven 16x16 latent planes; channels occupy 24-lane blocks.
                let token = time * 16 * 16 + y * 16 + x;
                let destination = (chip * 2048 + token) * 128 + channel;
                expected[destination] = bf16::from_f32(high);
                expected[destination + 24] = bf16::from_f32(residual);
                expected[destination + 48] = bf16::from_f32(high);
            }
            let rows = latents(&latent, LATENT_SHAPE)
                .unwrap()
                .pack(GroupIndex::try_from(group).unwrap())
                .into_vec();
            assert_eq!(rows.len(), expected.len());
            for (index, (got, want)) in rows.iter().zip(&expected).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "group {group}, offset {index}"
                );
            }
        }
    }
}
