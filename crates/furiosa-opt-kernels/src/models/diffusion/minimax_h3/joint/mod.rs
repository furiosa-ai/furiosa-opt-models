//! Four-chip joint block with exact online-softmax attention, over the
//! [`primitives`](crate::ops::primitives).
//!
//! - Hidden rows lie in HBM as groups of 16 rows by parts of 168 features, so a slice's run of a
//!   tile is 21 whole 256-byte bursts. `local_rows` is a multiple of 256.
//! - The clusters split a tile's rows and share every weight. A register of 64 rows meets each
//!   weight, and the slices of 32 input parts sum their partials.
//! - Queries, keys and values are compact over the live rows of all chips; hidden and attended
//!   rows keep each chip's capacity.
//! - A chip's rows are text, audio, then video, each a whole number of 16-row groups, and every
//!   group takes the modulation of its modality. A padding row is cleared before the projection of
//!   its heads, so its key scores zero and its value adds nothing.

use crate::ops::primitives::Contramap;
use crate::ops::primitives::fold::dot::rows::{ProjectRows, RowRegister};
use crate::ops::primitives::method::Tdma;
use crate::tensor::memory::{self, Memory};
use crate::{Module, Optimized};
use adaln::{activate_time, modulation, norm_input};
use attn::{attend, project_attended, project_heads};
use furiosa_opt_std::prelude::*;
use mapping::*;
pub use mapping::{
    Chip, EmbeddedTime as EmbeddedTimeHbm, Hidden as HiddenHbm, Packed as PackedHbm, PackedCap,
    TimeFeatures, TimeStep, TimeTable as TimeHbm, Width,
};
use mlp::feed_forward;

mod adaln;
mod attn;
pub mod host;
pub mod mapping;
mod mlp;

const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };
const EPSILON: f32 = 1e-5;

/// Bytes of a chip's hidden rows.
pub const HIDDEN_BYTES: usize = LocalCap::SIZE * Width::SIZE * size_of::<bf16>();

/// What one request fixes for all its blocks and steps.
#[derive(DeviceSend)]
pub struct Request {
    pub cos: Rotation,
    pub sin: Rotation,
    pub visible: Visible,
    pub keep: Keep,
    /// Time features of no timestep, with the column that carries the bias.
    pub time: TimeTable,
    /// Row groups of text that lead every chip's rows; the audio's follow.
    pub text_groups: RowCount,
    pub local_rows: RowCount,
    pub joined_rows: RowCount,
}

/// Weights of one four-chip joint block in the layouts its projections read, held in memory `X`.
#[derive(DeviceSend)]
pub struct BlockWeights<X: Memory = memory::Hbm> {
    pub adaln: X::Tensor<bf16, Chip, AdalnLayout>,
    pub norm1: X::Tensor<bf16, Chip, NormLayout>,
    pub qkv_proj: X::Tensor<bf16, Chip, QkvLayout>,
    pub qk_norm: X::Tensor<bf16, Chip, HeadNormLayout>,
    pub out_proj: X::Tensor<bf16, Chip, OutLayout>,
    pub norm2: X::Tensor<bf16, Chip, NormLayout>,
    pub gate_proj: [X::Tensor<bf16, Chip, UpLayout>; 2],
    pub up_proj: [X::Tensor<bf16, Chip, UpLayout>; 2],
    pub down_proj: [X::Tensor<bf16, Chip, DownLayout>; 2],
}

/// What brings a step's packed rows and time to the blocks: the rows regrouped, and the activated
/// time features of its two timesteps.
#[derive(Clone, Copy, Debug, DeviceSend)]
pub struct Enter;

/// What returns the last block's rows to the layout of the stages around the blocks.
#[derive(Clone, Copy, Debug, DeviceSend)]
pub struct Leave;

/// The normed and modulated rows that the block of these weights attends, in the layout of the
/// stages around the blocks: a step cache compares the first block's between two steps.
#[derive(Clone, Copy, Debug, DeviceSend)]
pub struct Probe<Weights>(pub Weights);

impl Module<(&Request, &Hidden, &TimeTable)> for Optimized<&BlockWeights> {
    type Output = Hidden;

    const TOPOLOGY: Topology = TOPOLOGY;

    fn forward(
        &self,
        device: &mut Device,
        (request, input, time): (&Request, &Hidden, &TimeTable),
    ) -> Hidden {
        let weights = self.0;
        let live_joined_rows = request.joined_rows.extent::<m![JoinedCap]>();
        let row_tiles = request
            .local_rows
            .extent::<m![LocalCap]>()
            .div_ceil(RowTile::SIZE);
        let text_groups = request.text_groups.extent::<m![LocalGroups]>();
        let mods = device.scope("modulation", |d| modulation(d, weights, time, text_groups));
        // The projection weights land under the norms, which leave the data memory almost empty.
        let qkv = Contramap::<QkvPanelCopies, Tdma>::new().forward(device, &weights.qkv_proj);
        let (normed, windows) = device.scope("norm_input", |d| {
            let operands = (&weights.norm1, &request.keep, &mods);
            norm_input(d, operands, input, row_tiles)
        });
        let (query, key, value) = device.scope("project_heads", |d| {
            let live = (row_tiles, live_joined_rows);
            project_heads(
                d,
                (qkv, &weights.qk_norm),
                (&normed, windows),
                (&request.cos, &request.sin),
                live,
            )
        });
        let attended = device.scope("attend", |d| {
            attend(
                d,
                (&query, &key, &value),
                &request.visible,
                live_joined_rows,
            )
        });
        let (residual, normed) = device.scope("project_attended", |d| {
            project_attended(d, weights, &attended, input, &mods, row_tiles)
        });
        device.scope("feed_forward", |d| {
            feed_forward(d, weights, &normed, residual, &mods, row_tiles)
        })
    }
}

impl Module<(&Request, &Packed, &EmbeddedTime)> for Optimized<Enter> {
    type Output = (Hidden, TimeTable);

    const TOPOLOGY: Topology = TOPOLOGY;

    fn forward(
        &self,
        device: &mut Device,
        (request, input, time): (&Request, &Packed, &EmbeddedTime),
    ) -> (Hidden, TimeTable) {
        let row_tiles = request
            .local_rows
            .extent::<m![LocalCap]>()
            .div_ceil(RowTile::SIZE);
        let time = activate_time(device, &request.time, time);
        let mut hidden = Hidden::new();
        for tile in 0..row_tiles {
            // SAFETY: row tiles are contiguous.
            let rows: Rows = unsafe {
                input
                    .view()
                    .reshape::<Chip, m![PackedCap / 256, GroupTile, Row, Width]>()
            }
            .tile::<m![PackedCap / 256], 1, m![PackedCap / 256 = 1 # 41, GroupTile, Row, Width]>(
                tile,
            )
            .to_dm(&mut device.tdma);
            hidden = Contramap::<Hidden, Tdma>::new().forward(device, (hidden, tile, &rows));
        }
        (hidden, time)
    }
}

impl Module<(&Request, &Hidden)> for Optimized<Leave> {
    type Output = Packed;

    const TOPOLOGY: Topology = TOPOLOGY;

    fn forward(&self, device: &mut Device, (request, input): (&Request, &Hidden)) -> Packed {
        pack_rows(device, request, input)
    }
}

impl Module<(&Request, &Hidden, &TimeTable)> for Optimized<Probe<&BlockWeights>> {
    type Output = Packed;

    const TOPOLOGY: Topology = TOPOLOGY;

    fn forward(
        &self,
        device: &mut Device,
        (request, input, time): (&Request, &Hidden, &TimeTable),
    ) -> Packed {
        let Probe(weights) = self.0;
        let row_tiles = request
            .local_rows
            .extent::<m![LocalCap]>()
            .div_ceil(RowTile::SIZE);
        let text_groups = request.text_groups.extent::<m![LocalGroups]>();
        let mods = modulation(device, weights, time, text_groups);
        let operands = (&weights.norm1, &request.keep, &mods);
        let (normed, _) = norm_input(device, operands, input, row_tiles);
        pack_rows(device, request, &normed)
    }
}

fn pack_rows(device: &mut Device, request: &Request, input: &Hidden) -> Packed {
    let row_tiles = request
        .local_rows
        .extent::<m![LocalCap]>()
        .div_ceil(RowTile::SIZE);
    let mut packed = Packed::new();
    for tile in 0..row_tiles {
        let rows = Contramap::<Rows, Tdma>::new().forward(device, (input, tile));
        // SAFETY: row tiles are contiguous.
        let to = unsafe {
            packed
                .view_mut()
                .reshape::<Chip, m![PackedCap / 256, GroupTile, Row, Width]>()
        }
        .tile::<m![PackedCap / 256], 1, m![PackedCap / 256 = 1 #{!} 41, GroupTile, Row, Width]>(
            tile,
        );
        rows.view().to_hbm_view(&mut device.tdma, to);
    }
    packed
}

/// Projects a register of one half of every group's rows into that half of `into`.
fn project_half<S: M, In: AxisName, Chunk: Count>(
    device: &mut Device,
    register: &RowRegister<Chip, TileCluster, S, m![Row % 8], HalfGroups, In, Chunk>,
    weight: &Dm<TileCluster, S, Pair<m![Width % 672], Modulo<Symbol<In>, Chunk>>>,
    into: &mut Parts,
    half: usize,
) {
    let into = into
        .view_mut()
        .tile::<m![Row / 8], 1, m![Row / 8 = 1 #{!} 2, Row % 8, Width % 168]>(half);
    ProjectRows::<168>::new().forward(device, (register, weight, into));
}
