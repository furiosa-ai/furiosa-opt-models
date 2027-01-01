//! CPU stitching of downloaded decoder tiles into channel-first video frames.

use super::tiling::{
    CLIPS, DECODED_VALUES, FADE_FRAMES, GROUPS, GroupIndex, KEPT_FRAMES, OUTPUT_SHAPE, PIXEL_LEFTS,
    PIXEL_TOPS, SPATIAL_GROUPS, TILE_SHAPE,
};
use super::{Chips, PixelChannels as Patch, TileRows as Rows, video_vae};
use crate::Error;
use furiosa_opt_std::prelude::{AxisName, HostBuffer, M};
use std::ops::Range;
use video_vae::TOKENS;

/// Bounded host state for one request; construction allocates all retained pixel buffers.
/// Tiles and fading frames use fallible reservations. Accepted groups do not allocate another video,
/// clip image, tile or fading buffer, and the original tile pixels are never blended in place.
pub(super) struct Stitch {
    tiling: Tiling,
    /// The tiles of the clip being accepted, each in channel, frame, row, column order.
    tiles: Vec<Vec<f32>>,
    accepted: usize,
    /// The video's FP32 values in the host memory a transfer reads.
    values: HostBuffer,
    /// The frames of the last clip that fade into the next one.
    fading: Vec<f32>,
}

impl Stitch {
    pub(super) fn new(tiling: Tiling) -> Result<Self, Error> {
        let [height, width] = tiling.extent();
        let [channels, ..] = tiling.tile;
        let pixels = channels * height * width;
        let tiles = (0..tiling.tops.len() * tiling.lefts.len())
            .map(|_| zeroed(tiling.tile.iter().product()))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            tiles,
            accepted: 0,
            values: HostBuffer::zero(tiling.frames * pixels * size_of::<f32>())?,
            fading: zeroed(tiling.fade.len() * pixels)?,
            tiling,
        })
    }

    /// Accept contiguous FP32 `[4,2048,3072]` decoder rows, chip first, including padded rows.
    /// The source stride is 2,048 rows per chip; only the first 1,792 rows are unpacked.
    /// Both sequence and exact input length are checked before any retained buffer is mutated.
    /// The caller may reuse or release its group buffer once this method returns.
    pub(super) fn accept(&mut self, group: GroupIndex, decoded: &[f32]) -> Result<(), Error> {
        if group.index() != self.accepted {
            return Err(Error::InvalidInput(format!(
                "video stitch expects group {}, got {}",
                self.accepted,
                group.index()
            )));
        }
        if decoded.len() != DECODED_VALUES {
            return Err(Error::InvalidInput(format!(
                "decoded video group requires [4,2048,3072] ({DECODED_VALUES} FP32 values), got {} values",
                decoded.len()
            )));
        }
        let first = group.spatial() * Chips::SIZE;
        std::thread::scope(|scope| {
            for (tile, source) in self.tiles[first..first + Chips::SIZE]
                .iter_mut()
                .zip(decoded.chunks_exact(Rows::SIZE * Patch::SIZE))
            {
                scope.spawn(move || Self::unpack(tile, source));
            }
        });
        if group.spatial() + 1 == SPATIAL_GROUPS {
            self.push(group.clip());
        }
        self.accepted += 1;
        Ok(())
    }

    /// Require all 49 groups, then move the bytes of FP32 `[1,3,frames,768,1344]` values out.
    /// Their order is channel, frame, row, column; there is no full-output copy.
    pub(super) fn finish(self) -> Result<HostBuffer, Error> {
        if self.accepted != GROUPS {
            return Err(Error::InvalidInput(format!(
                "video stitch requires {GROUPS} groups, accepted {}",
                self.accepted
            )));
        }
        Ok(self.values)
    }

    /// A token is 3 channels × 4 frames × 16 rows × 16 columns, in runs of 16 columns.
    /// Input padding rows are deliberately absent from the unpacked tile.
    fn unpack(tile: &mut [f32], source: &[f32]) {
        for (token, row) in source.chunks_exact(Patch::SIZE).take(TOKENS).enumerate() {
            for (run, pixels) in row.chunks_exact(16).enumerate() {
                let channel = run / 64;
                let frame = token / 256 * 4 + run / 16 % 4;
                let y = token / 16 % 16 * 16 + run % 16;
                let start = ((channel * 28 + frame) * 256 + y) * 256 + token % 16 * 16;
                tile[start..start + 16].copy_from_slice(pixels);
            }
        }
    }

    /// Writes the frames that `clip`, whose tiles are complete, keeps, faded from the clip before.
    fn push(&mut self, clip: usize) {
        let (tiling, grid) = (&self.tiling, &self.tiles);
        let [_, time, ..] = tiling.tile;
        let plane = tiling.extent().iter().product();
        let (clips, frames) = (tiling.clips, tiling.frames);
        let (kept, fade) = (&tiling.kept, &tiling.fade);
        let skipped = clips * kept.len() + fade.len() - frames;
        let first = clip * kept.len();
        let last = clip + 1 == clips;
        let before = &self.fading;
        // Host memory that is not page-locked is aligned to a byte alone, so no FP32 slice views it.
        let values = self.values.as_chunks_mut::<{ size_of::<f32>() }>().0;
        std::thread::scope(|scope| {
            for (index, output) in values.chunks_exact_mut(plane).enumerate() {
                let (channel, frame) = (index / frames, index % frames + skipped);
                let Some(offset) = frame.checked_sub(first) else {
                    continue;
                };
                let source = match offset.checked_sub(kept.len()) {
                    None => kept.start + offset,
                    Some(after) if last && after < fade.len() => fade.start + after,
                    Some(_) => continue,
                };
                let faded = (offset < fade.len() && clip != 0).then(|| {
                    let weight = offset as f32 / fade.len() as f32;
                    (
                        &before[(channel * fade.len() + offset) * plane..][..plane],
                        weight,
                    )
                });
                scope.spawn(move || {
                    tiling.blend(grid, channel * time + source, |at, pixel| {
                        let pixel = faded.map_or(pixel, |(before, weight)| {
                            before[at] * (1.0 - weight) + pixel * weight
                        });
                        output[at] = pixel.to_ne_bytes();
                    });
                });
            }
        });
        // All previous fade readers finished above. Overwrite the single fading image only now.
        if !last {
            std::thread::scope(|scope| {
                for (index, values) in self.fading.chunks_exact_mut(plane).enumerate() {
                    let (channel, offset) = (index / fade.len(), index % fade.len());
                    scope.spawn(move || {
                        tiling.blend(grid, channel * time + fade.start + offset, |at, pixel| {
                            values[at] = pixel;
                        });
                    });
                }
            });
        }
    }
}

/// Spatial tile origins and the frame ranges retained or faded between temporal clips.
pub(super) struct Tiling {
    tops: &'static [usize],
    lefts: &'static [usize],
    /// Channels, frames, rows and columns of a tile.
    tile: [usize; 4],
    clips: usize,
    /// Frames of the video, the last of those the clips keep.
    frames: usize,
    kept: Range<usize>,
    fade: Range<usize>,
}

impl Tiling {
    /// That of the one video the decoder is compiled for.
    pub(super) const VIDEO: Self = Self {
        tops: &PIXEL_TOPS,
        lefts: &PIXEL_LEFTS,
        tile: TILE_SHAPE,
        clips: CLIPS,
        frames: OUTPUT_SHAPE[2],
        kept: KEPT_FRAMES,
        fade: FADE_FRAMES,
    };

    /// Rows and columns of the video.
    fn extent(&self) -> [usize; 2] {
        [self.tops, self.lefts].map(|origins| origins[origins.len() - 1] + self.tile[2])
    }

    /// Blend above, then before, always from original neighbors rather than updated tiles.
    fn blend(&self, grid: &[Vec<f32>], plane: usize, mut write: impl FnMut(usize, f32)) {
        let (tops, lefts) = (self.tops, self.lefts);
        let (side, [_, width]) = (self.tile[2], self.extent());
        let tile = |index: usize| &grid[index][plane * side * side..][..side * side];
        for (i, &top) in tops.iter().enumerate() {
            for (j, &left) in lefts.iter().enumerate() {
                let index = i * lefts.len() + j;
                let above =
                    (i > 0).then(|| (tile(index - lefts.len()), side - (top - tops[i - 1])));
                let before = (j > 0).then(|| (tile(index - 1), side - (left - lefts[j - 1])));
                let kept_y = tops.get(i + 1).map_or(side, |next| next - top);
                let kept_x = lefts.get(j + 1).map_or(side, |next| next - left);
                for y in 0..kept_y {
                    for x in 0..kept_x {
                        let mut pixel = tile(index)[y * side + x];
                        if let Some((above, extent)) = above.filter(|&(_, e)| y < e) {
                            let weight = y as f32 / extent as f32;
                            pixel = above[(side - extent + y) * side + x] * (1.0 - weight)
                                + pixel * weight;
                        }
                        if let Some((before, extent)) = before.filter(|&(_, e)| x < e) {
                            let weight = x as f32 / extent as f32;
                            pixel = before[y * side + side - extent + x] * (1.0 - weight)
                                + pixel * weight;
                        }
                        write((top + y) * width + left + x, pixel);
                    }
                }
            }
        }
    }
}

fn zeroed<T: bytemuck::Zeroable>(length: usize) -> Result<Vec<T>, Error> {
    bytemuck::allocation::try_zeroed_vec(length)
        .map_err(|()| Error::OutOfMemory(format!("the host cannot hold {length} video elements")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The decoder's patches unpack to the pixels its reference order names.
    #[test]
    fn preserves_pixel_order() {
        let mut source: Vec<f32> = (0..1792 * 3072).map(|index| index as f32).collect();
        source.resize(2048 * 3072, f32::NAN);
        let mut tile = vec![0.0; TILE_SHAPE.iter().product()];
        Stitch::unpack(&mut tile, &source);
        assert_eq!(tile.len(), 3 * 28 * 256 * 256);
        for (index, &value) in tile.iter().enumerate() {
            let x = index % 256;
            let y = index / 256 % 256;
            let frame = index / (256 * 256) % 28;
            let channel = index / (28 * 256 * 256);
            // Invert the documented 3-channel, 4-frame, 16x16 patch mapping
            // from semantic output coordinates, independently of unpack's run traversal.
            let token = (frame / 4 * 16 + y / 16) * 16 + x / 16;
            let patch = ((channel * 4 + frame % 4) * 16 + y % 16) * 16 + x % 16;
            assert_eq!(
                value,
                (token * 3072 + patch) as f32,
                "channel {channel}, frame {frame}, y {y}, x {x}"
            );
        }
    }

    /// Tiles blend linearly with the original pixels above, then with those before.
    #[test]
    fn stitches_from_original_neighbors() {
        // A pixel is `tile * 100 + 4 * y + x`, and an overlap of two weighs the later tile 0, then 1/2.
        let mut video = Stitch::new(Tiling {
            tops: &[0, 2],
            lefts: &[0, 2],
            tile: [1, 1, 4, 4],
            clips: 1,
            frames: 1,
            kept: 0..1,
            fade: 1..1,
        })
        .unwrap();
        video.tiles = (0..4)
            .map(|tile| (0..16).map(|pixel| (tile * 100 + pixel) as f32).collect())
            .collect();
        video.push(0);
        assert_eq!(
            bytemuck::pod_collect_to_vec::<u8, f32>(&video.values),
            [
                // Output row 0.
                0.,
                1.,
                2.,
                (3. + 101.) / 2.,
                102.,
                103.,
                // Output row 1.
                4.,
                5.,
                6.,
                (7. + 105.) / 2.,
                106.,
                107.,
                // Output row 2: the vertical weight is zero.
                8.,
                9.,
                202.,
                (203. + 109.) / 2.,
                110.,
                111.,
                // Output row 3: vertical and horizontal half blends meet.
                (12. + 204.) / 2.,
                (13. + 205.) / 2.,
                206.,
                (207. + (113. + 305.) / 2.) / 2.,
                (114. + 306.) / 2.,
                (115. + 307.) / 2.,
                // Output row 4.
                208.,
                209.,
                210.,
                (211. + 309.) / 2.,
                310.,
                311.,
                // Output row 5.
                212.,
                213.,
                214.,
                (215. + 313.) / 2.,
                314.,
                315.,
            ]
        );
    }

    /// Clips fade into the next one, and the last frames are kept.
    #[test]
    fn fades_clips_and_keeps_the_last_frames() {
        let expected = [1., 2., 3., 12., 30., 40.];
        for frames in [1, 5, 6] {
            let mut video = Stitch::new(Tiling {
                tops: &[0],
                lefts: &[0],
                tile: [1, 4, 1, 1],
                clips: 2,
                frames,
                kept: 0..2,
                fade: 2..4,
            })
            .unwrap();
            for (clip, values) in [[1., 2., 3., 4.], [10., 20., 30., 40.]].iter().enumerate() {
                video.tiles[0].copy_from_slice(values);
                video.push(clip);
            }
            assert_eq!(
                bytemuck::pod_collect_to_vec::<u8, f32>(&video.values),
                expected[expected.len() - frames..]
            );
        }
    }
}
