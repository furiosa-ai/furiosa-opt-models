//! Qwen3 with BF16 weights over the shared BF16 schedule, a module a size: the catalog's tree and
//! storage, and how a size's projections divide over a cluster's 256 slices.
//!
//! - `HiddenHalf` and `InterHalf` are a cluster's outputs of the hidden and of the feed-forward's
//!   width; a group of slices puts out one `Part` of them, a weight tile holds one `Tile` of that.
//! - `HeadsIn`, `KeysIn`, `OutputIn`, `MlpIn` and `DownIn` are the inputs one slice multiplies: `Wide`
//!   rows of them fill at most one register bank.
//! - `RowsIn` are the features of a row one slice holds between two projections.
//! - A `Pad` spreads a projection of few slices over the cluster.

use furiosa_opt_std::prelude::*;

use super::EPSILON;
use crate::models::decoder::{
    attention::{Head, KvHeads},
    form::Affine,
    launch,
};
use crate::ops::{
    attention::full::head::{Scale, Stored},
    normalization::RmsNorm,
};
use crate::tensor::parallel::Chip;
use crate::{Module, Named};

/// A head norm's gain beside the rows it scales.
type HeadGain<S> = DmTensor<bf16, Chip, m![KvHeads / 4], S, m![Head]>;

#[inline]
fn gain<S: M, const NAME: &'static str>(
    device: &mut Device,
    norm: &Named<NAME, Stored<Head, EPSILON>>,
) -> HeadGain<S> {
    let gain: Scale<Head> = norm.0.weight.tensor.to_dm(&mut device.tdma);
    // SAFETY: every slice holds the same gain, whatever its coordinates are called.
    unsafe { gain.reshape() }
}

#[inline]
fn normalize_head<T, G>(device: &mut Device, rows: T, gain: &G) -> T
where
    RmsNorm<Head, EPSILON, Chip, ()>: for<'a> Module<(&'a T, &'a G), Output = T>,
{
    RmsNorm::<Head, EPSILON, Chip, ()>::new(()).forward(device, (&rows, gain))
}

/// Qwen3-0.6B.
#[path = "."]
pub mod b0_6 {
    #[path = "../dense/mod.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "device code is compiled for one size at a time"
    )]
    pub mod stack;
    #[path = "../dense/affine.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "device code is compiled for one size at a time"
    )]
    pub mod weights;

    use furiosa_opt_std::prelude::*;

    use super::{Affine, HeadGain, gain, launch, normalize_head};

    pub type Size = super::super::Size<"0.6B">;
    pub type ForCausalLM = launch::Scheduled<launch::Model<Size, Affine>>;

    axes![
        HiddenHalf = 512,
        OPart = 32,
        DownPart = 64,
        DownTile = 64,
        InterHalf = 1536,
        InterPart = 192,
        InterTile = 192,
        Wide = 32
    ];
    type RowsIn = m![128];
    type RowsPad = m![32];
    type HeadsIn = m![128];
    type KeysIn = m![128];
    type OutputIn = m![256];
    type MlpIn = m![128];
    type DownIn = m![96];
    type HeadsPad = m![4];
    type KeysPad = m![8];
    type OutputPad = m![2];
    type GatePad = m![4];
}

/// Qwen3-1.7B.
#[path = "."]
pub mod b1_7 {
    #[path = "../dense/mod.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "device code is compiled for one size at a time"
    )]
    pub mod stack;
    #[path = "../dense/affine.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "device code is compiled for one size at a time"
    )]
    pub mod weights;

    use furiosa_opt_std::prelude::*;

    use super::{Affine, HeadGain, gain, launch, normalize_head};

    pub type Size = super::super::Size<"1.7B">;
    pub type ForCausalLM = launch::Scheduled<launch::Model<Size, Affine>>;

    axes![
        HiddenHalf = 1024,
        OPart = 64,
        DownPart = 128,
        DownTile = 128,
        InterHalf = 3072,
        InterPart = 192,
        InterTile = 192,
        Wide = 32
    ];
    type RowsIn = m![128];
    type RowsPad = m![16];
    type HeadsIn = m![256];
    type KeysIn = m![128];
    type OutputIn = m![256];
    type MlpIn = m![256];
    type DownIn = m![192];
    type HeadsPad = m![4];
    type KeysPad = m![4];
    type OutputPad = m![2];
    type GatePad = m![2];
}

/// Qwen3-4B.
#[path = "."]
pub mod b4 {
    #[path = "../dense/mod.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "device code is compiled for one size at a time"
    )]
    pub mod stack;
    #[path = "../dense/affine.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "device code is compiled for one size at a time"
    )]
    pub mod weights;

    use furiosa_opt_std::prelude::*;

    use super::{Affine, HeadGain, gain, launch, normalize_head};

    pub type Size = super::super::Size<"4B">;
    pub type ForCausalLM = launch::Scheduled<launch::Model<Size, Affine>>;

    axes![
        HiddenHalf = 1280,
        OPart = 80,
        DownPart = 80,
        DownTile = 40,
        InterHalf = 4864,
        InterPart = 152,
        InterTile = 152,
        Wide = 16
    ];
    type RowsIn = m![160];
    type RowsPad = m![16];
    type HeadsIn = m![320];
    type KeysIn = m![160];
    type OutputIn = m![256];
    type MlpIn = m![320];
    type DownIn = m![608];
    type HeadsPad = m![2];
    type KeysPad = m![4];
    type OutputPad = m![1];
    type GatePad = m![1];
}

/// Qwen3-8B.
#[path = "."]
pub mod b8 {
    #[path = "../dense/mod.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "device code is compiled for one size at a time"
    )]
    pub mod stack;
    #[path = "../dense/affine.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "device code is compiled for one size at a time"
    )]
    pub mod weights;

    use furiosa_opt_std::prelude::*;

    use super::{Affine, HeadGain, gain, launch, normalize_head};

    pub type Size = super::super::Size<"8B">;
    pub type ForCausalLM = launch::Scheduled<launch::Model<Size, Affine>>;

    axes![
        HiddenHalf = 2048,
        OPart = 128,
        DownPart = 256,
        DownTile = 64,
        InterHalf = 6144,
        InterPart = 384,
        InterTile = 128,
        Wide = 32
    ];
    type RowsIn = m![128];
    type RowsPad = m![8];
    type HeadsIn = m![256];
    type KeysIn = m![128];
    type OutputIn = m![256];
    type MlpIn = m![256];
    type DownIn = m![384];
    type HeadsPad = m![1];
    type KeysPad = m![2];
    type OutputPad = m![1];
    type GatePad = m![1];
}
