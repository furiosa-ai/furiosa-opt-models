//! The four-chip joint block: its weights, what a request fixes for every block, and the stages
//! that lead rows into the blocks and back out.
//!
//! - Hidden rows lie in HBM as groups of 16 rows by parts of 168 features, so a slice's run of a
//!   tile is 21 whole 256-byte bursts. `local_rows` is a multiple of 256.
//! - Queries, keys and values are compact over the live rows of all chips; hidden and attended
//!   rows keep each chip's capacity.
//! - A chip's rows are text, audio, then video, each a whole number of 16-row groups, and every
//!   group takes the modulation of its modality. A padding row is cleared before the projection of
//!   its heads, so its key scores zero and its value adds nothing.

use furiosa_opt_std::prelude::*;

use crate::tensor::memory::{self, Memory, Transfer};
use mapping::*;
pub use mapping::{
    Chip, EmbeddedTime as EmbeddedTimeHbm, Hidden as HiddenHbm, HiddenLayout, Packed as PackedHbm,
    PackedCap, TimeFeatures, TimeStep, TimeTable as TimeHbm, Width,
};

pub mod host;
pub mod mapping;

/// Bytes of a chip's hidden rows.
pub const HIDDEN_BYTES: usize = LocalCap::SIZE * Width::SIZE * size_of::<bf16>();

/// The hidden rows of every chip as an array in the order of [`HiddenLayout`].
pub const HIDDEN_SHAPE: [usize; 5] = [
    ChipAxis::SIZE,
    LocalGroups::SIZE,
    Width::SIZE / 168,
    Row::SIZE,
    168,
];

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

/// What brings a step's packed rows and time to the blocks: the rows regrouped, and the activated
/// time features of its two timesteps.
#[derive(Clone, Copy, Debug, DeviceSend)]
pub struct Enter;

/// What returns the last block's rows to the layout of the stages around the blocks.
#[derive(Clone, Copy, Debug, DeviceSend)]
pub struct Leave;

/// Weights of one four-chip joint block in the layouts its projections read, held in memory `X`.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct BlockWeights<X: Memory = memory::Dram> {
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
