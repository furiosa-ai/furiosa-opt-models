//! Fixed-profile tile geometry and latent packing for H3's video decoder.

use super::Chips as ModelChips;
use super::{PixelChannels as PixelPatch, video};
use crate::Error as ModelError;
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Patch as LatentPatch;
use furiosa_opt_std::prelude::*;
use video::{Parts, Rows, TOKENS};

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
    type Error = ModelError;

    fn try_from(index: usize) -> Result<Self, ModelError> {
        if index >= GROUPS {
            return Err(ModelError::InvalidInput(format!(
                "video group index must be in 0..{GROUPS}, got {index}"
            )));
        }
        Ok(Self(index))
    }
}

pub(crate) const LATENT_SHAPE: [usize; 5] = [1, CHANNELS, LATENT_TIME, LATENT_HEIGHT, LATENT_WIDTH];
pub(crate) const OUTPUT_SHAPE: [usize; 5] = [
    1,
    3,
    CLIPS * CLIP_FRAMES + FADE_FRAMES.end - FADE_FRAMES.start,
    HEIGHT,
    WIDTH,
];
pub(super) const GROUPS: usize = CLIPS * SPATIAL_GROUPS;
pub(super) const TILE_SHAPE: [usize; 4] = [
    3,
    TOKENS / (TILE_LATENTS * TILE_LATENTS) * TEMPORAL_RATIO,
    TILE_SIZE,
    TILE_SIZE,
];
pub(super) const LIVE_SCALARS: usize = video::TOKENS * CHANNELS;
pub(super) const TILE_VALUES: usize = 5_505_024;
pub(super) const HEIGHT: usize = LATENT_HEIGHT * SPATIAL_RATIO;
pub(super) const WIDTH: usize = LATENT_WIDTH * SPATIAL_RATIO;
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
const CLIP_STRIDE: usize = CLIP_FRAMES.div_ceil(TEMPORAL_RATIO);
const PRE_PADDING: usize = CLIP_STRIDE * TEMPORAL_RATIO - CLIP_FRAMES;
const TILE_LATENTS: usize = TILE_SIZE / SPATIAL_RATIO;
const MAX_STRIDE: usize = (TILE_SIZE - MIN_OVERLAP) / SPATIAL_RATIO;
const LATENT_TOPS: [usize; tile_count(LATENT_HEIGHT)] = tile_origins(LATENT_HEIGHT);
const LATENT_LEFTS: [usize; tile_count(LATENT_WIDTH)] = tile_origins(LATENT_WIDTH);
pub(super) const SPATIAL_GROUPS: usize = TILES / ModelChips::SIZE;
pub(super) const TILES: usize = LATENT_TOPS.len() * LATENT_LEFTS.len();
pub(super) const PIXEL_TOPS: [usize; LATENT_TOPS.len()] = pixel_origins(LATENT_TOPS);
pub(super) const PIXEL_LEFTS: [usize; LATENT_LEFTS.len()] = pixel_origins(LATENT_LEFTS);

/// A tile's owned output rectangle and its source-neighbor overlap extents.
#[derive(Clone, Copy, Debug)]
pub(super) struct Geometry {
    pub(super) top: usize,
    pub(super) left: usize,
    pub(super) keep_y: usize,
    pub(super) keep_x: usize,
    pub(super) above: Option<Neighbor>,
    pub(super) left_neighbor: Option<Neighbor>,
}

/// The preceding tile and the number of rows or columns that overlap it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Neighbor {
    pub(super) tile: usize,
    pub(super) overlap: usize,
}

/// Geometry for one row-major tile in the decoded spatial grid.
pub(super) fn geometry(tile: usize) -> Geometry {
    let row = tile / LATENT_LEFTS.len();
    let column = tile % LATENT_LEFTS.len();
    let top = PIXEL_TOPS[row];
    let left = PIXEL_LEFTS[column];
    let keep_y = PIXEL_TOPS.get(row + 1).map_or(TILE_SIZE, |next| next - top);
    let keep_x = PIXEL_LEFTS
        .get(column + 1)
        .map_or(TILE_SIZE, |next| next - left);
    let above = (row > 0).then(|| {
        let previous = tile - LATENT_LEFTS.len();
        Neighbor {
            tile: previous,
            overlap: TILE_SIZE - (top - PIXEL_TOPS[row - 1]),
        }
    });
    let left_neighbor = (column > 0).then(|| {
        let previous = tile - 1;
        Neighbor {
            tile: previous,
            overlap: TILE_SIZE - (left - PIXEL_LEFTS[column - 1]),
        }
    });
    Geometry {
        top,
        left,
        keep_y,
        keep_x,
        above,
        left_neighbor,
    }
}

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
    assert!(ModelChips::SIZE == 4 && Rows::SIZE == 2048 && Parts::SIZE == 128);
    assert!(TOKENS == 1792 && PixelPatch::SIZE == 3072 && LatentPatch::SIZE == 96);
    assert!(TILES.is_multiple_of(ModelChips::SIZE));
};

/// Byte offsets for four chips' `[token, channel]` rows, one table per temporal/spatial group.
/// The table is uploaded once with the decoder and reused for every request.
pub(super) fn pack_offsets(group: GroupIndex) -> Vec<i32> {
    let mut offsets = Vec::with_capacity(ModelChips::SIZE * LIVE_SCALARS);
    for chip in 0..ModelChips::SIZE {
        let tile = group.spatial() * ModelChips::SIZE + chip;
        let top = LATENT_TOPS[tile / LATENT_LEFTS.len()];
        let left = LATENT_LEFTS[tile % LATENT_LEFTS.len()];
        for token in 0..video::TOKENS {
            for channel in 0..CHANNELS {
                let source = ((channel * LATENT_TIME + group.clip() * CLIP_STRIDE + token / 256)
                    * LATENT_HEIGHT
                    + top
                    + token / 16 % 16)
                    * LATENT_WIDTH
                    + left
                    + token % 16;
                offsets.push(i32::try_from(source * size_of::<f32>()).expect("H3 offsets fit I32"));
            }
        }
    }
    offsets
}

/// Byte offsets for the same tile in canonical `[VIDEO_TOKENS, Patch]` latent order.
pub(super) fn packed_offsets(group: GroupIndex) -> Vec<i32> {
    pack_offsets(group)
        .into_iter()
        .map(|offset| {
            let source = usize::try_from(offset / size_of::<f32>() as i32)
                .expect("H3 offsets are nonnegative");
            let x = source % LATENT_WIDTH;
            let y = source / LATENT_WIDTH % LATENT_HEIGHT;
            let frame = source / (LATENT_WIDTH * LATENT_HEIGHT) % LATENT_TIME;
            let channel = source / (LATENT_WIDTH * LATENT_HEIGHT * LATENT_TIME);
            let token = (frame * (LATENT_HEIGHT / 2) + y / 2) * (LATENT_WIDTH / 2) + x / 2;
            let patch = (channel * 2 + y % 2) * 2 + x % 2;
            i32::try_from((token * LatentPatch::SIZE + patch) * size_of::<f32>())
                .expect("H3 packed offsets fit I32")
        })
        .collect()
}

/// Byte offsets that unpatchify the decoder's `[rows, patch]` result into `[C,T,H,W]` tiles.
pub(super) fn unpack_offsets() -> Vec<i32> {
    (0..TILE_VALUES)
        .map(|at| {
            let x = at % TILE_SIZE;
            let y = at / TILE_SIZE % TILE_SIZE;
            let frame = at / (TILE_SIZE * TILE_SIZE) % TILE_SHAPE[1];
            let channel = at / (TILE_SIZE * TILE_SIZE * TILE_SHAPE[1]);
            let token = (frame / TEMPORAL_RATIO * SPATIAL_RATIO + y / SPATIAL_RATIO)
                * SPATIAL_RATIO
                + x / SPATIAL_RATIO;
            let patch = ((channel * TEMPORAL_RATIO + frame % TEMPORAL_RATIO) * SPATIAL_RATIO
                + y % SPATIAL_RATIO)
                * SPATIAL_RATIO
                + x % SPATIAL_RATIO;
            i32::try_from((token * LatentPatch::SIZE + patch) * size_of::<f32>())
                .expect("H3 offsets fit I32")
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{Dtype, Tensor, host};

    /// The fixed request's owned latent values in channel, time, row, column order.
    struct Latents {
        values: Vec<f32>,
    }

    impl Latents {
        fn new(latents: &Tensor<host::Dram>) -> Result<Self, ModelError> {
            if latents.dtype() != Dtype::F32 || latents.shape() != LATENT_SHAPE {
                return Err(ModelError::InvalidInput(
                    "video decoding requires float32 [1,24,37,48,84] latents".into(),
                ));
            }
            Ok(Self {
                values: bytemuck::pod_collect_to_vec(latents.bytes()?),
            })
        }

        fn pack(&self, group: GroupIndex) -> Vec<bf16> {
            let mut values = vec![bf16::from_f32(0.0); ModelChips::SIZE * Rows::SIZE * Parts::SIZE];
            for chip in 0..ModelChips::SIZE {
                let tile = group.spatial() * ModelChips::SIZE + chip;
                let top = LATENT_TOPS[tile / LATENT_LEFTS.len()];
                let left = LATENT_LEFTS[tile % LATENT_LEFTS.len()];
                for token in 0..video::TOKENS {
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
                            let at = (chip * Rows::SIZE + token) * Parts::SIZE
                                + part * CHANNELS
                                + channel;
                            values[at] = value;
                        }
                    }
                }
            }
            values
        }
    }

    fn latents(values: &[f32], shape: [usize; 5]) -> Result<Latents, ModelError> {
        let bytes = f32::to_buf(values);
        let latents = Tensor::<host::Dram>::from_bytes(&bytes, shape.to_vec(), Dtype::F32)?;
        Latents::new(&latents)
    }

    /// Another shape of as many values, and another dtype of the same shape, are refused.
    #[test]
    fn refuses_other_latent_layouts() -> Result<(), ModelError> {
        let values = vec![0.0; 24 * 37 * 48 * 84];
        assert!(latents(&values, [1, 24, 37, 48, 84]).is_ok());
        let transposed = latents(&values, [1, 24, 37, 84, 48]);
        let narrow = Tensor::<host::Dram>::empty(LATENT_SHAPE.to_vec(), Dtype::Bf16)?;
        for refused in [transposed, Latents::new(&narrow)] {
            assert!(matches!(refused, Err(ModelError::InvalidInput(_))));
        }
        Ok(())
    }

    /// The decoder reads latents in this channel, tile and chip order, zeros between.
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
                .pack(GroupIndex::try_from(group).unwrap());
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

    /// Production gather tables follow the independent channel/time/y/x coordinate mapping.
    #[test]
    fn production_gather_offsets_match_video_coordinates() {
        // These are the checkpoint profile's latent tile origins, written independently of
        // `tile_origins` and `geometry` so the oracle can catch changes to either calculation.
        const TOPS: [usize; 4] = [0, 10, 21, 32];
        const LEFTS: [usize; 7] = [0, 11, 22, 33, 44, 56, 68];

        for (group_index, clip, spatial) in
            [(0, 0, 0), (6, 0, 6), (24, 3, 3), (42, 6, 0), (48, 6, 6)]
        {
            let group = GroupIndex::try_from(group_index).unwrap();
            let gathered = pack_offsets(group);
            let packed = packed_offsets(group);
            assert_eq!(gathered.len(), ModelChips::SIZE * video::TOKENS * CHANNELS);
            assert_eq!(packed.len(), gathered.len());

            for chip in 0..ModelChips::SIZE {
                let tile = spatial * ModelChips::SIZE + chip;
                let tile_row = tile / LEFTS.len();
                let tile_column = tile % LEFTS.len();
                let top = TOPS[tile_row];
                let left = LEFTS[tile_column];
                for token in 0..video::TOKENS {
                    let frame = clip * CLIP_STRIDE + token / 256;
                    let y = top + token / 16 % 16;
                    let x = left + token % 16;
                    for channel in 0..CHANNELS {
                        let at = (chip * video::TOKENS + token) * CHANNELS + channel;
                        let source = ((channel * LATENT_TIME + frame) * LATENT_HEIGHT + y)
                            * LATENT_WIDTH
                            + x;
                        assert_eq!(
                            gathered[at],
                            i32::try_from(source * size_of::<f32>()).unwrap(),
                            "group {group_index}, chip {chip}, token {token}, channel {channel}"
                        );

                        // The decoder's canonical input is token-major, with each 2x2 patch
                        // ordered as channel, row, column.
                        let packed_token =
                            (frame * (LATENT_HEIGHT / 2) + y / 2) * (LATENT_WIDTH / 2) + x / 2;
                        let patch = (channel * 2 + y % 2) * 2 + x % 2;
                        let packed_source = packed_token * LatentPatch::SIZE + patch;
                        assert_eq!(
                            packed[at],
                            i32::try_from(packed_source * size_of::<f32>()).unwrap(),
                            "packed group {group_index}, chip {chip}, token {token}, channel {channel}"
                        );
                    }
                }
            }
        }
    }

    /// Production unpatch offsets map every output coordinate to its VAE token and patch lane.
    #[test]
    fn production_unpatch_offsets_match_video_coordinates() {
        let offsets = unpack_offsets();
        assert_eq!(offsets.len(), TILE_VALUES);
        for channel in 0..TILE_SHAPE[0] {
            for frame in 0..TILE_SHAPE[1] {
                for y in 0..TILE_SIZE {
                    for x in 0..TILE_SIZE {
                        let output =
                            ((channel * TILE_SHAPE[1] + frame) * TILE_SIZE + y) * TILE_SIZE + x;
                        let token = ((frame / TEMPORAL_RATIO * SPATIAL_RATIO + y / SPATIAL_RATIO)
                            * SPATIAL_RATIO)
                            + x / SPATIAL_RATIO;
                        let patch = (((channel * TEMPORAL_RATIO + frame % TEMPORAL_RATIO)
                            * SPATIAL_RATIO
                            + y % SPATIAL_RATIO)
                            * SPATIAL_RATIO)
                            + x % SPATIAL_RATIO;
                        let source = token * LatentPatch::SIZE + patch;
                        assert_eq!(
                            offsets[output],
                            i32::try_from(source * size_of::<f32>()).unwrap(),
                            "channel {channel}, frame {frame}, y {y}, x {x}"
                        );
                    }
                }
            }
        }
    }
}
