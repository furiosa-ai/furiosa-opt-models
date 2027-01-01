//! HBM stitching of decoded H3 tiles, with a CPU oracle kept only in unit tests.

use super::tiling::{self, CLIPS, FADE_FRAMES, GROUPS, GroupIndex, KEPT_FRAMES};
#[cfg(test)]
use super::tiling::{
    OUTPUT_SHAPE, PIXEL_LEFTS, PIXEL_TOPS, SPATIAL_GROUPS, TILE_SHAPE, TILE_VALUES, TILES,
};
use super::{Chips, TileValues};
#[cfg(test)]
use super::{PixelChannels as Patch, video};
use crate::Error;
use crate::checkpoint::transfer::load_device;
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::stitch::WeightedAdd;
use furiosa_opt_kernels::ops::collective::AllGather;
use furiosa_opt_kernels::ops::index::gather::Gather;
use furiosa_opt_kernels::tensor::parallel::{Parallel, Part};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use std::mem::size_of;
#[cfg(test)]
use std::ops::Range;
use std::sync::Arc;

axes![
    TileSize = 256,
    TileWidth = 256,
    TileRows = 21504,
    GroupValues = 22020096,
    OutputWidth = 1344,
    OutputRows = 285696,
    FadeFrames = 5,
    FadeRows = 11520,
    FadeTileRows = 3840,
    One = 1
];

#[device(chip = 4)]
fn blend_above(
    device: &mut Device,
    current: &TileMatrix,
    above_source: &TileMatrix,
    above_offsets: &HbmTensor<i32, Chips, m![TileRows]>,
    weights: &BlendWeights<HbmTensor<f32, Chips, m![TileSize, TileWidth]>>,
    row_offsets: &HbmTensor<i32, Chips, m![TileRows]>,
) -> TileMatrix {
    let above = Gather.forward(device, (above_source, above_offsets));
    let previous = Gather.forward(device, (&weights.previous, row_offsets));
    let current_weights = Gather.forward(device, (&weights.current, row_offsets));
    WeightedAdd::<m![TileRows, TileWidth]>::default()
        .forward(device, (&above, &previous, current, &current_weights))
}

#[device(chip = 4)]
fn blend_left(
    device: &mut Device,
    current: &TileMatrix,
    left_aligned: &TileMatrix,
    weights: &BlendWeights<HbmTensor<f32, Chips, m![1, TileWidth]>>,
    row_offsets: &HbmTensor<i32, Chips, m![TileRows]>,
) -> TileMatrix {
    let previous = Gather.forward(device, (&weights.previous, row_offsets));
    let current_weights = Gather.forward(device, (&weights.current, row_offsets));
    WeightedAdd::<m![TileRows, TileWidth]>::default()
        .forward(device, (left_aligned, &previous, current, &current_weights))
}

type Tile = HbmTensor<f32, Chips, m![TileValues]>;
type TileMatrix = HbmTensor<f32, Chips, m![TileRows, TileWidth]>;
pub(super) type Output = HbmTensor<f32, Chips, m![OutputRows, OutputWidth]>;
type Fade = HbmTensor<f32, Chips, m![FadeRows, OutputWidth]>;

#[derive(DeviceSend)]
struct BlendWeights<T> {
    previous: T,
    current: T,
}

/// Per-request HBM storage and geometry-backed plans for one full H3 video decode.
pub(super) struct Stitcher {
    plan: Arc<Plan>,
    tiles: Vec<Tile>,
    aligned: TileMatrix,
    aligned_overlap: Option<usize>,
    output: Output,
    fade: Fade,
    temporal_current: HbmTensor<f32, Chips, m![FadeTileRows, TileWidth]>,
    temporal_previous: HbmTensor<f32, Chips, m![FadeTileRows, TileWidth]>,
    accepted: usize,
}

/// Immutable HBM offsets and blend coefficients shared by video decode requests.
pub(super) struct Plan {
    tiles: Vec<TilePlan>,
    zero_tile: TileMatrix,
    y_offsets: HbmTensor<i32, Chips, m![TileRows]>,
    x_offsets: HbmTensor<i32, Chips, m![TileRows]>,
    fade_current_weights: HbmTensor<f32, Chips, m![FadeTileRows, TileWidth]>,
    fade_previous_weights: HbmTensor<f32, Chips, m![FadeTileRows, TileWidth]>,
    above_80: BlendWeights<HbmTensor<f32, Chips, m![TileSize, TileWidth]>>,
    above_96: BlendWeights<HbmTensor<f32, Chips, m![TileSize, TileWidth]>>,
    left_64: BlendWeights<HbmTensor<f32, Chips, m![1, TileWidth]>>,
    left_80: BlendWeights<HbmTensor<f32, Chips, m![1, TileWidth]>>,
}

struct TilePlan {
    geometry: tiling::Geometry,
    above_offsets: Option<HbmTensor<i32, Chips, m![TileRows]>>,
}

impl Plan {
    /// Upload the small, geometry-only row tables once for the loaded decoder.
    pub(super) fn new(device: &mut Device) -> Result<Self, Error> {
        Loadable::<(
            &mut Device,
            &TileMatrix,
            &TileMatrix,
            &HbmTensor<i32, Chips, m![TileRows]>,
            &BlendWeights<HbmTensor<f32, Chips, m![TileSize, TileWidth]>>,
            &HbmTensor<i32, Chips, m![TileRows]>,
        )>::load(blend_above, device)?;
        Loadable::<(
            &mut Device,
            &TileMatrix,
            &TileMatrix,
            &BlendWeights<HbmTensor<f32, Chips, m![1, TileWidth]>>,
            &HbmTensor<i32, Chips, m![TileRows]>,
        )>::load(blend_left, device)?;
        let y_offsets = upload::<TileRows>(
            device,
            (0..TileRows::SIZE)
                .map(|row| {
                    i32::try_from((row % TileSize::SIZE * TileWidth::SIZE) * 4)
                        .map_err(|_| Error::InvalidInput("H3 video offset exceeds I32".into()))
                })
                .collect::<Result<Vec<_>, _>>()?,
        )?;
        let x_offsets = upload::<TileRows>(device, vec![0; TileRows::SIZE])?;
        let (fade_current_weights, fade_previous_weights) = temporal_weights(device)?;
        let above_80 = vertical_weights(device, 80)?;
        let above_96 = vertical_weights(device, 96)?;
        let left_64 = horizontal_weights(device, 64)?;
        let left_80 = horizontal_weights(device, 80)?;
        let zero_tile = load_device(
            &super::super::replicate(HostTensor::<f32, m![TileRows, TileWidth]>::zero()),
            device,
        )?;

        let tiles = (0..tiling::TILES)
            .map(|index| Self::tile(device, tiling::geometry(index)))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            tiles,
            zero_tile,
            y_offsets,
            x_offsets,
            fade_current_weights,
            fade_previous_weights,
            above_80,
            above_96,
            left_64,
            left_80,
        })
    }

    fn tile(device: &mut Device, geometry: tiling::Geometry) -> Result<TilePlan, Error> {
        let above_offsets = above_offsets(geometry)?
            .map(|values| upload::<TileRows>(device, values))
            .transpose()?;
        Ok(TilePlan {
            geometry,
            above_offsets,
        })
    }

    fn above_weights(
        &self,
        overlap: usize,
    ) -> &BlendWeights<HbmTensor<f32, Chips, m![TileSize, TileWidth]>> {
        let weights = match overlap {
            80 => &self.above_80,
            96 => &self.above_96,
            _ => unreachable!("the H3 profile has fixed vertical overlaps"),
        };
        weights
    }

    fn left_weights(
        &self,
        overlap: usize,
    ) -> &BlendWeights<HbmTensor<f32, Chips, m![1, TileWidth]>> {
        let weights = match overlap {
            64 => &self.left_64,
            80 => &self.left_80,
            _ => unreachable!("the H3 profile has fixed horizontal overlaps"),
        };
        weights
    }
}

/// Source row offsets for the vertical overlap; non-overlap rows are never read by `Gather`.
fn above_offsets(geometry: tiling::Geometry) -> Result<Option<Vec<i32>>, Error> {
    geometry
        .above
        .map(|neighbor| {
            let overlap = neighbor.overlap;
            (0..TileRows::SIZE)
                .map(|row| {
                    let y = row % TileSize::SIZE;
                    let source_y = if y < overlap {
                        TileSize::SIZE - overlap + y
                    } else {
                        0
                    };
                    i32::try_from(
                        ((row / TileSize::SIZE * TileSize::SIZE + source_y) * TileWidth::SIZE) * 4,
                    )
                    .map_err(|_| Error::InvalidInput("H3 video offset exceeds I32".into()))
                })
                .collect::<Result<Vec<_>, Error>>()
        })
        .transpose()
}

impl Stitcher {
    /// Aggregate all per-chip allocations for the caller's per-chip workspace accounting.
    pub(super) fn workspace_bytes() -> usize {
        let ring = 2 * tiling::PIXEL_LEFTS.len() * TileValues::SIZE * size_of::<f32>();
        let output = OutputRows::SIZE * OutputWidth::SIZE * size_of::<f32>();
        let fade = FadeRows::SIZE * OutputWidth::SIZE * size_of::<f32>();
        let gathered = GroupValues::SIZE * size_of::<f32>();
        let spatial = 10 * TileRows::SIZE * TileWidth::SIZE * size_of::<f32>();
        let temporal = 3 * FadeTileRows::SIZE * TileWidth::SIZE * size_of::<f32>();
        Chips::SIZE * (ring + output + fade + gathered + spatial + temporal)
    }

    /// Allocate a two-row tile ring, an HBM output and the prior clip's fade frames.
    pub(super) async fn new(device: &mut Device, plan: Arc<Plan>) -> Result<Self, Error> {
        let tiles = (0..2 * tiling::PIXEL_LEFTS.len())
            .map(|_| Tile::alloc(device))
            .collect::<Result<Vec<_>, _>>()?;
        let mut aligned = TileMatrix::alloc(device)?;
        let output = Output::alloc(device)?;
        let fade = Fade::alloc(device)?;
        let temporal_current =
            super::super::zeros::<f32, m![FadeTileRows, TileWidth]>(device).await?;
        let temporal_previous =
            super::super::zeros::<f32, m![FadeTileRows, TileWidth]>(device).await?;
        copy_rect::<
            { TileRows::SIZE },
            { TileWidth::SIZE },
            TileRows,
            TileWidth,
            TileRows,
            TileWidth,
        >(device, &plan.zero_tile, 0, 0, &mut aligned, 0, 0);
        Ok(Self {
            plan,
            tiles,
            aligned,
            aligned_overlap: None,
            output,
            fade,
            temporal_current,
            temporal_previous,
            accepted: 0,
        })
    }

    /// Gather the four chip-local decoded tiles, then stitch each tile's owned rectangle on HBM.
    pub(super) async fn accept(
        &mut self,
        device: &mut Device,
        group: GroupIndex,
        pixels: &HbmTensor<f32, Chips, m![TileValues]>,
    ) -> Result<(), Error> {
        if group.index() != self.accepted {
            return Err(Error::InvalidInput(format!(
                "video stitch expects group {}, got {}",
                self.accepted,
                group.index()
            )));
        }
        let part: HbmTensor<f32, Chips, m![{ Symbol<Part<GroupValues, 4>> }]> =
            unsafe { pixels.view().alias() };
        let gathered: HbmTensor<f32, Chips, m![GroupValues]> =
            AllGather::<Parallel<4>>::default().forward(device, part);
        for chip in 0..Chips::SIZE {
            let tile_index = group.spatial() * Chips::SIZE + chip;
            let slot = tile_index % self.tiles.len();
            let tile = gathered
                .view()
                .tile::<m![GroupValues], { TileValues::SIZE }, m![
                    GroupValues = { TileValues::SIZE } # GroupValues
                ]>(chip);
            let tile: HbmTensorView<'_, f32, Chips, m![TileValues]> = unsafe { tile.reshape() };
            tile.to_hbm_view(&mut device.tdma, self.tiles[slot].view_mut());
            self.stitch_tile(device, group.clip(), tile_index, slot)
                .await?;
        }
        self.accepted += 1;
        Ok(())
    }

    /// Require all groups and return the final channel-first video on HBM.
    pub(super) fn finish(self) -> Result<Output, Error> {
        if self.accepted != GROUPS {
            return Err(Error::InvalidInput(format!(
                "video stitch requires {GROUPS} groups, accepted {}",
                self.accepted
            )));
        }
        Ok(self.output)
    }

    async fn stitch_tile(
        &mut self,
        device: &mut Device,
        clip: usize,
        tile_index: usize,
        slot: usize,
    ) -> Result<(), Error> {
        let plan = &self.plan.tiles[tile_index];
        let geometry = plan.geometry;
        let current = matrix(&self.tiles[slot])?;
        let spatial = if let Some(offsets) = &plan.above_offsets {
            let above_tile = geometry.above.expect("above offsets have a neighbor").tile;
            let above_source = matrix(&self.tiles[above_tile % self.tiles.len()])?;
            let weights = self.plan.above_weights(
                geometry
                    .above
                    .expect("above offsets have a neighbor")
                    .overlap,
            );
            launch(
                blend_above,
                (
                    &mut *device,
                    &current,
                    &above_source,
                    offsets,
                    weights,
                    &self.plan.y_offsets,
                ),
            )
            .await?
        } else {
            current
        };
        let spatial = if geometry.left_neighbor.is_some() {
            let left_tile = geometry
                .left_neighbor
                .expect("left offsets have a neighbor")
                .tile;
            let overlap = geometry
                .left_neighbor
                .expect("left weights have a neighbor")
                .overlap;
            if self.aligned_overlap == Some(80) && overlap == 64 {
                copy_rect::<{ TileRows::SIZE }, 16, TileRows, TileWidth, TileRows, TileWidth>(
                    device,
                    &self.plan.zero_tile,
                    0,
                    64,
                    &mut self.aligned,
                    0,
                    64,
                );
            }
            let left_source = matrix(&self.tiles[left_tile % self.tiles.len()])?;
            align_left(device, &left_source, &mut self.aligned, overlap)?;
            self.aligned_overlap = Some(overlap);
            let weights = self.plan.left_weights(
                geometry
                    .left_neighbor
                    .expect("left offsets have a neighbor")
                    .overlap,
            );
            launch(
                blend_left,
                (
                    &mut *device,
                    &spatial,
                    &self.aligned,
                    weights,
                    &self.plan.x_offsets,
                ),
            )
            .await?
        } else {
            spatial
        };

        if clip > 0 {
            self.write_temporal_prefix(device, clip, geometry, &spatial)?;
        }
        self.write_kept(device, clip, geometry, &spatial)?;
        if clip + 1 == CLIPS {
            self.write_last_fade(device, clip, geometry, &spatial)?;
        } else {
            self.write_next_fade(device, geometry, &spatial)?;
        }
        Ok(())
    }

    fn write_kept(
        &mut self,
        device: &mut Device,
        clip: usize,
        geometry: tiling::Geometry,
        spatial: &TileMatrix,
    ) -> Result<(), Error> {
        let keep = KEPT_FRAMES.len();
        let first = if clip == 0 { 0 } else { FadeFrames::SIZE };
        for channel in 0..3 {
            for offset in first..keep {
                let source = (channel * tiling::TILE_SHAPE[1] + KEPT_FRAMES.start + offset)
                    * tiling::TILE_SIZE;
                let target = (channel * tiling::OUTPUT_SHAPE[2] + clip * keep + offset)
                    * tiling::HEIGHT
                    + geometry.top;
                copy_rectangle(
                    device,
                    spatial,
                    source,
                    0,
                    &mut self.output,
                    target,
                    geometry.left,
                    geometry.keep_y,
                    geometry.keep_x,
                );
            }
        }
        Ok(())
    }

    fn write_temporal_prefix(
        &mut self,
        device: &mut Device,
        clip: usize,
        geometry: tiling::Geometry,
        spatial: &TileMatrix,
    ) -> Result<(), Error> {
        for channel in 0..3 {
            for offset in 0..FadeFrames::SIZE {
                let source_row = (channel * tiling::TILE_SHAPE[1] + KEPT_FRAMES.start + offset)
                    * tiling::TILE_SIZE;
                let target_row = (channel * FadeFrames::SIZE + offset) * tiling::TILE_SIZE;
                copy_rectangle(
                    device,
                    spatial,
                    source_row,
                    0,
                    &mut self.temporal_current,
                    target_row,
                    0,
                    geometry.keep_y,
                    geometry.keep_x,
                );
                let source_row =
                    (channel * FadeFrames::SIZE + offset) * tiling::HEIGHT + geometry.top;
                copy_rectangle(
                    device,
                    &self.fade,
                    source_row,
                    geometry.left,
                    &mut self.temporal_previous,
                    target_row,
                    0,
                    geometry.keep_y,
                    geometry.keep_x,
                );
            }
        }
        let blended = WeightedAdd::<m![FadeTileRows, TileWidth]>::default().forward(
            device,
            (
                &self.temporal_previous,
                &self.plan.fade_previous_weights,
                &self.temporal_current,
                &self.plan.fade_current_weights,
            ),
        );
        for channel in 0..3 {
            for offset in 0..FadeFrames::SIZE {
                let source = (channel * FadeFrames::SIZE + offset) * tiling::TILE_SIZE;
                let target =
                    (channel * tiling::OUTPUT_SHAPE[2] + clip * KEPT_FRAMES.len() + offset)
                        * tiling::HEIGHT
                        + geometry.top;
                copy_rectangle(
                    device,
                    &blended,
                    source,
                    0,
                    &mut self.output,
                    target,
                    geometry.left,
                    geometry.keep_y,
                    geometry.keep_x,
                );
            }
        }
        Ok(())
    }

    fn write_next_fade(
        &mut self,
        device: &mut Device,
        geometry: tiling::Geometry,
        spatial: &TileMatrix,
    ) -> Result<(), Error> {
        self.write_fade(device, geometry, spatial, false)
    }

    fn write_last_fade(
        &mut self,
        device: &mut Device,
        _clip: usize,
        geometry: tiling::Geometry,
        spatial: &TileMatrix,
    ) -> Result<(), Error> {
        self.write_fade(device, geometry, spatial, true)
    }

    fn write_fade(
        &mut self,
        device: &mut Device,
        geometry: tiling::Geometry,
        spatial: &TileMatrix,
        last: bool,
    ) -> Result<(), Error> {
        let source_start = FADE_FRAMES.start;
        for channel in 0..3 {
            for frame in 0..FadeFrames::SIZE {
                let source =
                    (channel * tiling::TILE_SHAPE[1] + source_start + frame) * tiling::TILE_SIZE;
                let target_base =
                    (channel * FadeFrames::SIZE + frame) * tiling::HEIGHT + geometry.top;
                if last {
                    let output =
                        (channel * tiling::OUTPUT_SHAPE[2] + CLIPS * KEPT_FRAMES.len() + frame)
                            * tiling::HEIGHT
                            + geometry.top;
                    copy_rectangle(
                        device,
                        spatial,
                        source,
                        0,
                        &mut self.output,
                        output,
                        geometry.left,
                        geometry.keep_y,
                        geometry.keep_x,
                    );
                } else {
                    copy_rectangle(
                        device,
                        spatial,
                        source,
                        0,
                        &mut self.fade,
                        target_base,
                        geometry.left,
                        geometry.keep_y,
                        geometry.keep_x,
                    );
                }
            }
        }
        Ok(())
    }
}

/// Compile-time view aliases keep every transfer a row-contiguous HBM copy.
fn matrix(tile: &Tile) -> Result<TileMatrix, Error> {
    Ok(unsafe { tile.view().alias() })
}

fn upload<R: AxisName>(
    device: &mut Device,
    values: Vec<i32>,
) -> Result<HbmTensor<i32, Chips, m![R]>, Error> {
    if values.len() != R::SIZE {
        return Err(Error::Internal(
            "H3 stitch metadata has the wrong row count".into(),
        ));
    }
    let host = HostTensor::<i32, m![R]>::from_vec(values);
    load_device(&super::replicate(host), device)
}

fn temporal_weights(
    device: &mut Device,
) -> Result<
    (
        HbmTensor<f32, Chips, m![FadeTileRows, TileWidth]>,
        HbmTensor<f32, Chips, m![FadeTileRows, TileWidth]>,
    ),
    Error,
> {
    let mut current_values = Vec::with_capacity(FadeTileRows::SIZE * TileWidth::SIZE);
    let mut previous_values = Vec::with_capacity(FadeTileRows::SIZE * TileWidth::SIZE);
    for _ in 0..3 {
        for frame in 0..FadeFrames::SIZE {
            let progress = frame as f32 / FadeFrames::SIZE as f32;
            let rows = TileSize::SIZE * TileWidth::SIZE;
            current_values.extend(std::iter::repeat_n(progress, rows));
            previous_values.extend(std::iter::repeat_n(1.0 - progress, rows));
        }
    }
    let current = load_device(
        &super::replicate(HostTensor::<f32, m![FadeTileRows, TileWidth]>::from_vec(
            current_values,
        )),
        device,
    )?;
    let previous = load_device(
        &super::replicate(HostTensor::<f32, m![FadeTileRows, TileWidth]>::from_vec(
            previous_values,
        )),
        device,
    )?;
    Ok((current, previous))
}

fn vertical_weights(
    device: &mut Device,
    overlap: usize,
) -> Result<BlendWeights<HbmTensor<f32, Chips, m![TileSize, TileWidth]>>, Error> {
    let current = (0..TileSize::SIZE)
        .map(|row| {
            if row < overlap {
                row as f32 / overlap as f32
            } else {
                1.0
            }
        })
        .collect::<Vec<_>>();
    let previous = current.iter().map(|&weight| 1.0 - weight).collect();
    Ok(BlendWeights {
        previous: weight_table(device, previous)?,
        current: weight_table(device, current)?,
    })
}

fn horizontal_weights(
    device: &mut Device,
    overlap: usize,
) -> Result<BlendWeights<HbmTensor<f32, Chips, m![1, TileWidth]>>, Error> {
    let current = (0..TileWidth::SIZE)
        .map(|column| {
            if column < overlap {
                column as f32 / overlap as f32
            } else {
                1.0
            }
        })
        .collect::<Vec<_>>();
    let previous = current.iter().map(|&weight| 1.0 - weight).collect();
    Ok(BlendWeights {
        previous: weight_vector(device, previous)?,
        current: weight_vector(device, current)?,
    })
}

fn weight_table(
    device: &mut Device,
    rows: Vec<f32>,
) -> Result<HbmTensor<f32, Chips, m![TileSize, TileWidth]>, Error> {
    if rows.len() != TileSize::SIZE {
        return Err(Error::Internal(
            "H3 spatial weights have the wrong row count".into(),
        ));
    }
    let values: Vec<f32> = rows
        .into_iter()
        .flat_map(|value| std::iter::repeat_n(value, TileWidth::SIZE))
        .collect();
    load_device(
        &super::replicate(HostTensor::<f32, m![TileSize, TileWidth]>::from_vec(values)),
        device,
    )
}

fn weight_vector(
    device: &mut Device,
    values: Vec<f32>,
) -> Result<HbmTensor<f32, Chips, m![1, TileWidth]>, Error> {
    if values.len() != TileWidth::SIZE {
        return Err(Error::Internal(
            "H3 horizontal weights have the wrong width".into(),
        ));
    }
    load_device(
        &super::replicate(HostTensor::<f32, m![1, TileWidth]>::from_vec(values)),
        device,
    )
}

fn align_left(
    device: &mut Device,
    source: &TileMatrix,
    target: &mut TileMatrix,
    overlap: usize,
) -> Result<(), Error> {
    match overlap {
        64 => align_left_rows::<64>(device, source, target),
        80 => align_left_rows::<80>(device, source, target),
        _ => Err(Error::Internal(format!(
            "unexpected H3 horizontal overlap {overlap}"
        ))),
    }
}

fn align_left_rows<const N: usize>(
    device: &mut Device,
    source: &TileMatrix,
    target: &mut TileMatrix,
) -> Result<(), Error> {
    copy_rect::<{ TileRows::SIZE }, N, TileRows, TileWidth, TileRows, TileWidth>(
        device,
        source,
        0,
        TileWidth::SIZE - N,
        target,
        0,
        0,
    );
    Ok(())
}

fn copy_rectangle<SR: AxisName, SW: AxisName, DR: AxisName, DW: AxisName>(
    device: &mut Device,
    source: &HbmTensor<f32, Chips, m![SR, SW]>,
    source_row: usize,
    source_column: usize,
    target: &mut HbmTensor<f32, Chips, m![DR, DW]>,
    target_row: usize,
    target_column: usize,
    height: usize,
    width: usize,
) {
    macro_rules! copy {
        ($rows:expr, $columns:expr) => {
            copy_rect::<{ $rows }, { $columns }, SR, SW, DR, DW>(
                device,
                source,
                source_row,
                source_column,
                target,
                target_row,
                target_column,
            )
        };
    }
    match rectangle_kind(height, width).expect("the H3 tile geometry has a fixed rectangle shape") {
        Rectangle::R160C176 => copy!(160, 176),
        Rectangle::R160C192 => copy!(160, 192),
        Rectangle::R160C256 => copy!(160, 256),
        Rectangle::R176C176 => copy!(176, 176),
        Rectangle::R176C192 => copy!(176, 192),
        Rectangle::R176C256 => copy!(176, 256),
        Rectangle::R256C176 => copy!(256, 176),
        Rectangle::R256C192 => copy!(256, 192),
        Rectangle::R256C256 => copy!(256, 256),
        Rectangle::RRowsC64 => copy!(TileRows::SIZE, 64),
        Rectangle::RRowsC80 => copy!(TileRows::SIZE, 80),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rectangle {
    R160C176,
    R160C192,
    R160C256,
    R176C176,
    R176C192,
    R176C256,
    R256C176,
    R256C192,
    R256C256,
    RRowsC64,
    RRowsC80,
}

fn rectangle_kind(height: usize, width: usize) -> Option<Rectangle> {
    match (height, width) {
        (160, 176) => Some(Rectangle::R160C176),
        (160, 192) => Some(Rectangle::R160C192),
        (160, 256) => Some(Rectangle::R160C256),
        (176, 176) => Some(Rectangle::R176C176),
        (176, 192) => Some(Rectangle::R176C192),
        (176, 256) => Some(Rectangle::R176C256),
        (256, 176) => Some(Rectangle::R256C176),
        (256, 192) => Some(Rectangle::R256C192),
        (256, 256) => Some(Rectangle::R256C256),
        (rows, 64) if rows == TileRows::SIZE => Some(Rectangle::RRowsC64),
        (rows, 80) if rows == TileRows::SIZE => Some(Rectangle::RRowsC80),
        _ => None,
    }
}

fn copy_rect<
    const R: usize,
    const C: usize,
    SR: AxisName,
    SW: AxisName,
    DR: AxisName,
    DW: AxisName,
>(
    device: &mut Device,
    source: &HbmTensor<f32, Chips, m![SR, SW]>,
    source_row: usize,
    source_column: usize,
    target: &mut HbmTensor<f32, Chips, m![DR, DW]>,
    target_row: usize,
    target_column: usize,
) {
    let source = source
        .view()
        .tile::<m![SR], { R }, m![SR = { R } # SR, SW]>(source_row)
        .tile::<m![SW], { C }, m![SR = { R } # SR, SW = { C } # SW]>(source_column);
    source.to_hbm_view(
        &mut device.tdma,
        target
            .view_mut()
            .tile::<m![DR], { R }, m![DR = { R } # DR, DW]>(target_row)
            .tile::<m![DW], { C }, m![DR = { R } # DR, DW = { C } # DW]>(target_column),
    );
}

/// Bounded host state for one request; construction allocates all retained pixel buffers.
/// Large buffers use fallible reservations. Accepted groups do not allocate another video,
/// clip image, tile or fading buffer, and the original tile pixels are never blended in place.
#[cfg(test)]
pub(super) struct Stitch {
    video: Video,
    tiles: Vec<Pixels>,
    accepted: usize,
}

#[cfg(test)]
impl Stitch {
    pub(super) fn new() -> Result<Self, Error> {
        let mut tiles = Vec::new();
        tiles
            .try_reserve_exact(TILES)
            .map_err(|error| Error::OutOfMemory(error.to_string()))?;
        for _ in 0..TILES {
            tiles.push(Pixels::tile()?);
        }
        let video = Video::new(
            Tiling {
                tops: &PIXEL_TOPS,
                lefts: &PIXEL_LEFTS,
                kept: KEPT_FRAMES,
                fade: FADE_FRAMES,
            },
            CLIPS,
            OUTPUT_SHAPE[2],
            TILE_SHAPE,
        )?;
        Ok(Self {
            video,
            tiles,
            accepted: 0,
        })
    }

    /// Accept four HBM-unpatchified FP32 tiles, chip first, as `[4,3,28,256,256]`.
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
        if decoded.len() != Chips::SIZE * TILE_VALUES {
            return Err(Error::InvalidInput(format!(
                "video tile group requires [4,3,28,256,256] ({} FP32 values), got {} values",
                Chips::SIZE * TILE_VALUES,
                decoded.len()
            )));
        }
        let first = group.spatial() * Chips::SIZE;
        for (tile, source) in self.tiles[first..first + Chips::SIZE]
            .iter_mut()
            .zip(decoded.chunks_exact(TILE_VALUES))
        {
            tile.values.copy_from_slice(source);
        }
        if group.spatial() + 1 == SPATIAL_GROUPS {
            self.video.push(&self.tiles);
        }
        self.accepted += 1;
        Ok(())
    }

    /// Require all 49 groups, then move the bytes of FP32 `[1,3,frames,768,1344]` values out.
    /// Their order is channel, frame, row, column; there is no full-output copy.
    pub(super) fn finish(self) -> Result<Vec<u8>, Error> {
        if self.accepted != GROUPS {
            return Err(Error::InvalidInput(format!(
                "video stitch requires {GROUPS} groups, accepted {}",
                self.accepted
            )));
        }
        Ok(self.video.values)
    }
}

/// One reusable decoded tile, stored in channel, frame, row, column order.
#[cfg(test)]
struct Pixels {
    values: Vec<f32>,
    shape: [usize; 4],
}

#[cfg(test)]
impl Pixels {
    fn tile() -> Result<Self, Error> {
        Ok(Self {
            values: zeroed(TILE_SHAPE.iter().product())?,
            shape: TILE_SHAPE,
        })
    }

    /// A token is 3 channels × 4 frames × 16 rows × 16 columns, in runs of 16 columns.
    /// Input padding rows are deliberately absent from the unpacked tile.
    fn unpack(&mut self, source: &[f32]) {
        for (token, row) in source
            .chunks_exact(Patch::SIZE)
            .take(video::TOKENS)
            .enumerate()
        {
            for (run, pixels) in row.chunks_exact(16).enumerate() {
                let channel = run / 64;
                let frame = token / 256 * 4 + run / 16 % 4;
                let y = token / 16 % 16 * 16 + run % 16;
                let start = ((channel * 28 + frame) * 256 + y) * 256 + token % 16 * 16;
                self.values[start..start + 16].copy_from_slice(pixels);
            }
        }
    }
}

/// Spatial tile origins and the frame ranges retained or faded between temporal clips.
#[cfg(test)]
struct Tiling {
    tops: &'static [usize],
    lefts: &'static [usize],
    kept: Range<usize>,
    fade: Range<usize>,
}

#[cfg(test)]
impl Tiling {
    /// Blend above, then left, always from original neighbors rather than updated tiles.
    fn stitch(&self, grid: &[Pixels], plane: usize, mut write: impl FnMut(usize, f32)) {
        let (tops, lefts) = (self.tops, self.lefts);
        let side = grid[0].shape[2];
        let width = lefts[lefts.len() - 1] + side;
        let tile = |index: usize| &grid[index].values[plane * side * side..][..side * side];
        for (i, &top) in tops.iter().enumerate() {
            for (j, &left) in lefts.iter().enumerate() {
                let index = i * lefts.len() + j;
                let above =
                    (i > 0).then(|| (tile(index - lefts.len()), side - (top - tops[i - 1])));
                let left_neighbor =
                    (j > 0).then(|| (tile(index - 1), side - (left - lefts[j - 1])));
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
                        if let Some((neighbor, extent)) = left_neighbor.filter(|&(_, e)| x < e) {
                            let weight = x as f32 / extent as f32;
                            pixel = neighbor[y * side + side - extent + x] * (1.0 - weight)
                                + pixel * weight;
                        }
                        write((top + y) * width + left + x, pixel);
                    }
                }
            }
        }
    }
}

/// Channel-major video output and causal temporal fading, with reusable storage.
#[cfg(test)]
struct Video {
    tiling: Tiling,
    clips: usize,
    pushed: usize,
    frames: usize,
    /// FP32 values as bytes, so the finished video moves into a host buffer without a copy.
    values: Vec<u8>,
    fading: Vec<f32>,
    shape: [usize; 4],
}

#[cfg(test)]
impl Video {
    fn new(tiling: Tiling, clips: usize, frames: usize, tile: [usize; 4]) -> Result<Self, Error> {
        let [channels, _, side, _] = tile;
        let height = tiling.tops[tiling.tops.len() - 1] + side;
        let width = tiling.lefts[tiling.lefts.len() - 1] + side;
        let plane = height * width;
        let values = zeroed(channels * frames * plane * size_of::<f32>())?;
        let fading = zeroed(channels * tiling.fade.len() * plane)?;
        Ok(Self {
            tiling,
            clips,
            pushed: 0,
            frames,
            values,
            fading,
            shape: [channels, frames, height, width],
        })
    }

    fn push(&mut self, grid: &[Pixels]) {
        let [_, time, _, _] = grid[0].shape;
        let plane = self.shape[2] * self.shape[3];
        let tiling = &self.tiling;
        let (kept, fade) = (&tiling.kept, &tiling.fade);
        let skipped = self.clips * kept.len() + fade.len() - self.frames;
        let first = self.pushed * kept.len();
        let last = self.pushed + 1 == self.clips;
        let before = &self.fading;
        // The system allocator aligns every block to at least an FP32 value.
        let values = bytemuck::cast_slice_mut::<u8, f32>(&mut self.values);
        std::thread::scope(|scope| {
            for (index, output) in values.chunks_exact_mut(plane).enumerate() {
                let (channel, frame) = (index / self.frames, index % self.frames + skipped);
                let Some(offset) = frame.checked_sub(first) else {
                    continue;
                };
                let source = match offset.checked_sub(kept.len()) {
                    None => kept.start + offset,
                    Some(after) if last && after < fade.len() => fade.start + after,
                    Some(_) => continue,
                };
                let faded = (offset < fade.len() && self.pushed != 0).then(|| {
                    let weight = offset as f32 / fade.len() as f32;
                    (
                        &before[(channel * fade.len() + offset) * plane..][..plane],
                        weight,
                    )
                });
                scope.spawn(move || {
                    tiling.stitch(grid, channel * time + source, |at, pixel| {
                        let pixel = faded.map_or(pixel, |(before, weight)| {
                            before[at] * (1.0 - weight) + pixel * weight
                        });
                        output[at] = pixel;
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
                        tiling.stitch(grid, channel * time + fade.start + offset, |at, pixel| {
                            values[at] = pixel;
                        });
                    });
                }
            });
        }
        self.pushed += 1;
    }
}

#[cfg(test)]
fn zeroed<T: bytemuck::Zeroable>(length: usize) -> Result<Vec<T>, Error> {
    bytemuck::allocation::try_zeroed_vec(length)
        .map_err(|()| Error::OutOfMemory(format!("the host cannot hold {length} video elements")))
}

#[cfg(test)]
mod tests {
    use super::*;

    axes![OracleRows = 176, OracleColumns = 192];

    async fn pixel(
        output: &Output,
        device: &mut Device,
        frame: usize,
        geometry: tiling::Geometry,
        y: usize,
        x: usize,
    ) -> Vec<f32> {
        let row = (frame * tiling::HEIGHT + geometry.top + y) * OutputWidth::SIZE;
        let column = geometry.left + x;
        let point = output
            .view()
            .tile::<m![OutputRows], 1, m![OutputRows = 1 # OutputRows]>(row)
            .tile::<m![OutputWidth], 1, m![OutputWidth = 1 # OutputWidth]>(column);
        let point: HbmTensor<f32, Chips, m![1, 1]> = unsafe { point.alias() };
        point
            .to_host::<m![{ Chips }, 1, 1]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec()
    }

    async fn tile_rectangle(
        output: &Output,
        device: &mut Device,
        channel: usize,
        frame: usize,
        geometry: tiling::Geometry,
    ) -> Vec<f32> {
        assert_eq!([geometry.keep_y, geometry.keep_x], [176, 192]);
        let row = (channel * tiling::OUTPUT_SHAPE[2] + frame) * tiling::HEIGHT + geometry.top;
        let rectangle = output
            .view()
            .tile::<m![OutputRows], 176, m![OutputRows = 176 # OutputRows]>(row)
            .tile::<m![OutputWidth], 192, m![OutputWidth = 192 # OutputWidth]>(geometry.left);
        let rectangle: HbmTensor<f32, Chips, m![OracleRows, OracleColumns]> =
            unsafe { rectangle.alias() };
        rectangle
            .to_host::<m![{ Chips }, OracleRows, OracleColumns]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec()
    }

    /// Production HBM blending follows the scalar above-then-left overlap equation.
    #[tokio::test(flavor = "current_thread")]
    async fn production_hbm_stitch_matches_scalar_spatial_and_temporal_oracle() {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let plan = Arc::new(Plan::new(&mut device).unwrap());
        let mut stitcher = Stitcher::new(&mut device, plan).await.unwrap();
        for (tile, value) in [(1, 1.0), (7, 5.0), (8, 3.0)] {
            let host = super::super::replicate(HostTensor::<f32, m![TileValues]>::from_vec(
                vec![value; TileValues::SIZE],
            ));
            let slot = tile % stitcher.tiles.len();
            stitcher.tiles[slot] = load_device(&host, &mut device).unwrap();
        }

        let tile = 8;
        let slot = tile % stitcher.tiles.len();
        stitcher
            .stitch_tile(&mut device, 0, tile, slot)
            .await
            .unwrap();
        let geometry = tiling::geometry(tile);
        for (y, x, expected) in [
            (0, 0, 5.0),
            (0, 100, 1.0),
            (100, 0, 5.0),
            (100, 100, 3.0),
            (48, 40, 3.5),
        ] {
            let actual = pixel(&stitcher.output, &mut device, 0, geometry, y, x).await;
            assert!(actual.iter().all(|&value| value == expected));
        }

        for tile in [1, 7, 8] {
            let host = super::super::replicate(HostTensor::<f32, m![TileValues]>::from_vec(
                vec![10.0; TileValues::SIZE],
            ));
            let slot = tile % stitcher.tiles.len();
            stitcher.tiles[slot] = load_device(&host, &mut device).unwrap();
        }
        stitcher.stitch_tile(&mut device, 1, 8, 8).await.unwrap();
        for tile in [1, 7, 8] {
            let host = super::super::replicate(HostTensor::<f32, m![TileValues]>::from_vec(
                vec![20.0; TileValues::SIZE],
            ));
            let slot = tile % stitcher.tiles.len();
            stitcher.tiles[slot] = load_device(&host, &mut device).unwrap();
        }
        let middle_clip = CLIPS / 2 - 1;
        stitcher
            .stitch_tile(&mut device, middle_clip, 8, 8)
            .await
            .unwrap();
        let previous = 10.0_f32;
        for (offset, expected) in [
            (0, previous),
            (4, previous * (1.0 - 4.0 / 5.0) + 20.0 * (4.0 / 5.0)),
        ] {
            let actual = pixel(
                &stitcher.output,
                &mut device,
                middle_clip * KEPT_FRAMES.len() + offset,
                geometry,
                48,
                40,
            )
            .await;
            assert!(actual.iter().all(|&value| value == expected));
        }

        for clip in middle_clip + 1..CLIPS - 1 {
            stitcher.stitch_tile(&mut device, clip, 8, 8).await.unwrap();
        }
        for tile in [1, 7, 8] {
            let host = super::super::replicate(HostTensor::<f32, m![TileValues]>::from_vec(
                vec![30.0; TileValues::SIZE],
            ));
            let slot = tile % stitcher.tiles.len();
            stitcher.tiles[slot] = load_device(&host, &mut device).unwrap();
        }
        stitcher
            .stitch_tile(&mut device, CLIPS - 1, 8, 8)
            .await
            .unwrap();
        let tail = CLIPS * KEPT_FRAMES.len() + 4;
        for (frame, expected) in [
            (
                (CLIPS - 1) * KEPT_FRAMES.len() + 4,
                20.0_f32 * (1.0 - 4.0 / 5.0) + 30.0 * (4.0 / 5.0),
            ),
            (tail, 30.0),
        ] {
            let actual = pixel(&stitcher.output, &mut device, frame, geometry, 48, 40).await;
            assert!(actual.iter().all(|&value| value == expected));
        }
    }

    /// Bounded HBM copies preserve all temporal fade pixels and the FP32 blend order.
    #[tokio::test(flavor = "current_thread")]
    async fn production_temporal_prefix_matches_coordinate_oracle() {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let plan = Arc::new(Plan::new(&mut device).unwrap());
        let mut stitcher = Stitcher::new(&mut device, plan).await.unwrap();
        let geometry = tiling::geometry(19);
        let coordinate = |channel: usize, frame: usize, y: usize, x: usize| {
            (channel * 1_000_000 + frame * 10_000 + y * TileWidth::SIZE + x) as f32
        };
        let tile_values: Vec<f32> = (0..TileValues::SIZE)
            .map(|index| {
                let x = index % TileWidth::SIZE;
                let y = index / TileWidth::SIZE % TileSize::SIZE;
                let frame = index / (TileWidth::SIZE * TileSize::SIZE) % tiling::TILE_SHAPE[1];
                let channel = index / (TileWidth::SIZE * TileSize::SIZE * tiling::TILE_SHAPE[1]);
                coordinate(channel, frame, y, x)
            })
            .collect();
        let tile =
            super::super::replicate(HostTensor::<f32, m![TileValues]>::from_vec(tile_values));
        let slot = 19 % stitcher.tiles.len();
        stitcher.tiles[slot] = load_device(&tile, &mut device).unwrap();

        stitcher.fade = super::super::super::zeros::<f32, m![FadeRows, OutputWidth]>(&mut device)
            .await
            .unwrap();
        let previous_values: Vec<f32> = (0..3)
            .flat_map(|channel| {
                (0..FadeFrames::SIZE).flat_map(move |frame| {
                    (0..TileSize::SIZE).flat_map(move |y| {
                        (0..TileWidth::SIZE).map(move |x| {
                            (channel * 1_000_000
                                + frame * 30_000
                                + (geometry.top + y) * OutputWidth::SIZE
                                + geometry.left
                                + x) as f32
                        })
                    })
                })
            })
            .collect();
        let previous = super::super::replicate(
            HostTensor::<f32, m![FadeTileRows, TileWidth]>::from_vec(previous_values),
        );
        let previous: HbmTensor<f32, Chips, m![FadeTileRows, TileWidth]> =
            previous.to_hbm(&mut device.pdma).await.unwrap();
        for channel in 0..3 {
            for frame in 0..FadeFrames::SIZE {
                let source_row = (channel * FadeFrames::SIZE + frame) * TileSize::SIZE;
                let target_row =
                    (channel * FadeFrames::SIZE + frame) * tiling::HEIGHT + geometry.top;
                copy_rectangle(
                    &mut device,
                    &previous,
                    source_row,
                    0,
                    &mut stitcher.fade,
                    target_row,
                    geometry.left,
                    geometry.keep_y,
                    geometry.keep_x,
                );
            }
        }

        let spatial = matrix(&stitcher.tiles[slot]).unwrap();
        stitcher
            .write_temporal_prefix(&mut device, 1, geometry, &spatial)
            .unwrap();
        for channel in 0..3 {
            for frame in 0..FadeFrames::SIZE {
                let output_frame = KEPT_FRAMES.len() + frame;
                let actual = tile_rectangle(
                    &stitcher.output,
                    &mut device,
                    channel,
                    output_frame,
                    geometry,
                )
                .await;
                let current_weight = frame as f32 / FadeFrames::SIZE as f32;
                let previous_weight = 1.0 - current_weight;
                for y in 0..geometry.keep_y {
                    for x in 0..geometry.keep_x {
                        let previous = (channel * 1_000_000
                            + frame * 30_000
                            + (geometry.top + y) * OutputWidth::SIZE
                            + geometry.left
                            + x) as f32;
                        let current = coordinate(channel, KEPT_FRAMES.start + frame, y, x);
                        let expected = previous * previous_weight + current * current_weight;
                        for chip in 0..Chips::SIZE {
                            let at = (chip * OracleRows::SIZE + y) * OracleColumns::SIZE + x;
                            assert_eq!(
                                actual[at].to_bits(),
                                expected.to_bits(),
                                "chip {chip}, channel {channel}, frame {frame}, pixel ({y}, {x})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// `accept` gathers four chip partitions in row-major tile order before blending tile 19.
    #[tokio::test(flavor = "current_thread")]
    async fn production_accept_stitches_coordinate_coded_tile_19() {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let plan = Arc::new(Plan::new(&mut device).unwrap());
        let mut stitcher = Stitcher::new(&mut device, plan).await.unwrap();
        let zero = super::super::replicate(HostTensor::<f32, m![TileValues]>::zero());
        let zero = load_device(&zero, &mut device).unwrap();
        for tile in 9..=15 {
            let slot = tile % stitcher.tiles.len();
            stitcher.tiles[slot] = unsafe { zero.view().alias() };
        }

        // Distinct, exactly representable mixed-radix coordinates expose tile, frame, y, and x.
        let coordinate = |tile: usize, frame: usize, y: usize, x: usize| {
            (tile * 400_000 + frame * 10_000 + y * TileWidth::SIZE + x) as f32
        };
        let previous = HostTensor::<f32, m![TileValues]>::from_vec(
            (0..TileValues::SIZE)
                .map(|at| {
                    let x = at % tiling::TILE_SIZE;
                    let y = at / tiling::TILE_SIZE % tiling::TILE_SIZE;
                    let frame =
                        at / (tiling::TILE_SIZE * tiling::TILE_SIZE) % tiling::TILE_SHAPE[1];
                    let channel =
                        at / (tiling::TILE_SIZE * tiling::TILE_SIZE * tiling::TILE_SHAPE[1]);
                    if channel == 0 {
                        coordinate(12, frame, y, x)
                    } else {
                        0.0
                    }
                })
                .collect::<Vec<_>>(),
        );
        stitcher.tiles[12] = load_device(&super::super::replicate(previous), &mut device).unwrap();
        stitcher.accepted = 4;

        type ChipPart = Symbol<Part<GroupValues, 4>>;
        let mut group = Vec::with_capacity(GroupValues::SIZE);
        for tile in 16..20 {
            for at in 0..TileValues::SIZE {
                let x = at % tiling::TILE_SIZE;
                let y = at / tiling::TILE_SIZE % tiling::TILE_SIZE;
                let frame = at / (tiling::TILE_SIZE * tiling::TILE_SIZE) % tiling::TILE_SHAPE[1];
                let channel = at / (tiling::TILE_SIZE * tiling::TILE_SIZE * tiling::TILE_SHAPE[1]);
                group.push(if channel == 0 {
                    coordinate(tile, frame, y, x)
                } else {
                    0.0
                });
            }
        }
        let pixels = HostTensor::<f32, m![{ Chips }, { ChipPart }]>::from_vec(group)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        stitcher
            .accept(&mut device, GroupIndex::try_from(4).unwrap(), &pixels)
            .await
            .unwrap();

        // Tile 19 has top=336, left=896, overlaps 80 rows above and 64 columns on the left.
        let geometry = tiling::geometry(19);
        let actual = tile_rectangle(&stitcher.output, &mut device, 0, 0, geometry).await;
        for y in 0..geometry.keep_y {
            for x in 0..geometry.keep_x {
                let current = coordinate(19, KEPT_FRAMES.start, y, x);
                let vertical = if y < 80 {
                    let above = coordinate(12, KEPT_FRAMES.start, 176 + y, x);
                    let weight = y as f32 / 80.0;
                    above * (1.0 - weight) + current * weight
                } else {
                    current
                };
                let expected = if x < 64 {
                    let left = coordinate(18, KEPT_FRAMES.start, y, 192 + x);
                    let weight = x as f32 / 64.0;
                    left * (1.0 - weight) + vertical * weight
                } else {
                    vertical
                };
                for chip in 0..Chips::SIZE {
                    let at = (chip * OracleRows::SIZE + y) * OracleColumns::SIZE + x;
                    assert_eq!(
                        actual[at].to_bits(),
                        expected.to_bits(),
                        "chip {chip}, pixel ({y}, {x})"
                    );
                }
            }
        }
    }

    /// Reused left-alignment scratch clears only the stale columns when overlap shrinks 80→64.
    #[tokio::test(flavor = "current_thread")]
    async fn reused_left_alignment_clears_shrinking_overlap_gap() {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let plan = Arc::new(Plan::new(&mut device).unwrap());
        let mut stitcher = Stitcher::new(&mut device, plan).await.unwrap();
        for tile in 0..=5 {
            let host = super::super::replicate(HostTensor::<f32, m![TileValues]>::from_vec(
                vec![(tile + 1) as f32; TileValues::SIZE],
            ));
            let slot = tile % stitcher.tiles.len();
            stitcher.tiles[slot] = load_device(&host, &mut device).unwrap();
            stitcher
                .stitch_tile(&mut device, 0, tile, slot)
                .await
                .unwrap();
        }

        let prefix = stitcher
            .aligned
            .view()
            .tile::<m![TileRows], 1, m![TileRows = 1 # TileRows]>(0)
            .tile::<m![TileWidth], 64, m![TileWidth = 64 # TileWidth]>(0);
        let prefix: HbmTensor<f32, Chips, m![1, 64]> = unsafe { prefix.alias() };
        assert!(
            prefix
                .to_host::<m![{ Chips }, 1, 64]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec()
                .iter()
                .all(|&value| value == 5.0)
        );

        let gap = stitcher
            .aligned
            .view()
            .tile::<m![TileRows], 1, m![TileRows = 1 # TileRows]>(0)
            .tile::<m![TileWidth], 16, m![TileWidth = 16 # TileWidth]>(64);
        let gap: HbmTensor<f32, Chips, m![1, 16]> = unsafe { gap.alias() };
        assert!(
            gap.to_host::<m![{ Chips }, 1, 16]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec()
                .iter()
                .all(|&value| value == 0.0)
        );

        let tail = stitcher
            .aligned
            .view()
            .tile::<m![TileRows], 1, m![TileRows = 1 # TileRows]>(0)
            .tile::<m![TileWidth], 176, m![TileWidth = 176 # TileWidth]>(80);
        let tail: HbmTensor<f32, Chips, m![1, 176]> = unsafe { tail.alias() };
        assert!(
            tail.to_host::<m![{ Chips }, 1, 176]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec()
                .iter()
                .all(|&value| value == 0.0)
        );
    }

    /// The HBM tables used by production gathers preserve the fixed tile geometry and source rows.
    #[test]
    fn production_stitch_offsets_match_coordinate_oracle() {
        // Pixel origins, independently listed from the profile's checkpoint latent grid.
        const TOPS: [usize; 4] = [0, 160, 336, 512];
        const LEFTS: [usize; 7] = [0, 176, 352, 528, 704, 896, 1088];

        for tile in 0..TILES {
            let row = tile / LEFTS.len();
            let column = tile % LEFTS.len();
            let geometry = tiling::geometry(tile);
            assert!(
                rectangle_kind(geometry.keep_y, geometry.keep_x).is_some(),
                "tile {tile} has unsupported kept rectangle {}x{}",
                geometry.keep_y,
                geometry.keep_x
            );
            assert_eq!(geometry.top, TOPS[row], "tile {tile} top");
            assert_eq!(geometry.left, LEFTS[column], "tile {tile} left");
            assert_eq!(
                geometry.keep_y,
                TOPS.get(row + 1)
                    .map_or(TileSize::SIZE, |next| next - TOPS[row]),
                "tile {tile} kept height"
            );
            assert_eq!(
                geometry.keep_x,
                LEFTS
                    .get(column + 1)
                    .map_or(TileWidth::SIZE, |next| next - LEFTS[column]),
                "tile {tile} kept width"
            );

            let above = above_offsets(geometry).unwrap();
            assert_eq!(above.is_some(), row > 0, "tile {tile} above neighbor");
            if row > 0 {
                let overlap = TileSize::SIZE - (TOPS[row] - TOPS[row - 1]);
                let values = above.unwrap();
                assert_eq!(values.len(), TileRows::SIZE);
                for (flat_row, &offset) in values.iter().enumerate() {
                    let y = flat_row % TileSize::SIZE;
                    let source_y = if y < overlap {
                        TileSize::SIZE - overlap + y
                    } else {
                        0
                    };
                    let expected = ((flat_row / TileSize::SIZE * TileSize::SIZE + source_y)
                        * TileWidth::SIZE)
                        * size_of::<f32>();
                    assert_eq!(
                        offset,
                        i32::try_from(expected).unwrap(),
                        "tile {tile}, row {flat_row}"
                    );
                }
            }

            assert_eq!(
                geometry.left_neighbor.is_some(),
                column > 0,
                "tile {tile} left neighbor"
            );
            if column > 0 {
                let neighbor = geometry.left_neighbor.unwrap();
                assert_eq!(neighbor.tile, tile - 1, "tile {tile} left tile");
                assert_eq!(
                    neighbor.overlap,
                    TileWidth::SIZE - (LEFTS[column] - LEFTS[column - 1]),
                    "tile {tile} horizontal overlap"
                );
            }
        }
    }

    /// The decoder's patches unpack to the pixels its reference order names.
    #[test]
    fn preserves_pixel_order() {
        let mut source: Vec<f32> = (0..1792 * 3072).map(|index| index as f32).collect();
        source.resize(2048 * 3072, f32::NAN);
        let mut pixels = Pixels::tile().unwrap();
        pixels.unpack(&source);
        assert_eq!(pixels.values.len(), 3 * 28 * 256 * 256);
        for (index, &value) in pixels.values.iter().enumerate() {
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

    /// Tiles blend linearly with the original pixels above, then with those to the left.
    #[test]
    fn stitches_from_original_neighbors() {
        // A pixel is `tile * 100 + 4 * y + x`, and an overlap of two weighs the later tile 0, then 1/2.
        let grid = (0..4)
            .map(|tile| Pixels {
                values: (0..16).map(|pixel| (tile * 100 + pixel) as f32).collect(),
                shape: [1, 1, 4, 4],
            })
            .collect::<Vec<_>>();
        let tiling = Tiling {
            tops: &[0, 2],
            lefts: &[0, 2],
            kept: 0..1,
            fade: 1..1,
        };
        let mut video = Video::new(tiling, 1, 1, [1, 1, 4, 4]).unwrap();
        video.push(&grid);
        assert_eq!(
            *bytemuck::cast_slice::<u8, f32>(&video.values),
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

    /// First, middle and final clips preserve the causal fade and kept-frame order.
    #[test]
    fn fades_first_middle_and_final_clips() {
        let clip = |values: [f32; 4]| {
            [Pixels {
                values: values.to_vec(),
                shape: [1, 4, 1, 1],
            }]
        };
        let tiling = || Tiling {
            tops: &[0],
            lefts: &[0],
            kept: 0..2,
            fade: 2..4,
        };
        let expected = [1., 2., 3., 12., 30., 120., 300., 400.];
        for frames in [1, 7, 8] {
            let mut video = Video::new(tiling(), 3, frames, [1, 4, 1, 1]).unwrap();
            video.push(&clip([1., 2., 3., 4.]));
            video.push(&clip([10., 20., 30., 40.]));
            video.push(&clip([100., 200., 300., 400.]));
            assert_eq!(
                *bytemuck::cast_slice::<u8, f32>(&video.values),
                expected[expected.len() - frames..]
            );
        }
    }
}
