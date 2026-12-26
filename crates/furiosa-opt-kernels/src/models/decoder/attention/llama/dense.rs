//! Llama 3 and Mistral with BF16 weights over the shared BF16 schedule, a module a size: the catalog's tree and
//! storage, and how a size's projections divide over a cluster's 256 slices.
//!
//! - `HiddenHalf` and `InterHalf` are a cluster's outputs of the hidden and of the feed-forward's
//!   width; a group of slices puts out one `Part` of them, a weight tile holds one `Tile` of that.
//! - `HeadsIn`, `KeysIn`, `OutputIn`, `MlpIn` and `DownIn` are the inputs one slice multiplies: `Wide`
//!   rows of them fill at most one register bank.
//! - `RowsIn` are the features of a row one slice holds between two projections.
//! - A `Pad` spreads a projection of few slices over the cluster.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::models::decoder::{form::Affine, launch};

/// Llama's heads have no norm.
type HeadGain<S> = PhantomData<S>;

#[inline]
fn gain<S: M>(_: &mut Device, (): &()) -> HeadGain<S> {
    PhantomData
}

#[inline]
fn normalize_head<T, G>(_: &mut Device, rows: T, _: &G) -> T {
    rows
}

/// Llama 3 8B.
#[path = "."]
pub mod llama3_8b {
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
        InterHalf = 7168,
        InterPart = 448,
        InterTile = 112,
        Wide = 32
    ];
    type RowsIn = m![128];
    type RowsPad = m![8];
    type HeadsIn = m![256];
    type KeysIn = m![128];
    type OutputIn = m![256];
    type MlpIn = m![256];
    type DownIn = m![448];
    type HeadsPad = m![1];
    type KeysPad = m![2];
    type OutputPad = m![1];
    type GatePad = m![1];
}

/// Mistral 7B: Llama 3 8B's widths over its own vocabulary.
#[path = "."]
pub mod mistral_7b {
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

    pub type Size = super::super::Size<"Mistral-7B">;
    pub type ForCausalLM = launch::Scheduled<launch::Model<Size, Affine>>;

    axes![
        HiddenHalf = 2048,
        OPart = 128,
        DownPart = 256,
        DownTile = 64,
        InterHalf = 7168,
        InterPart = 448,
        InterTile = 112,
        Wide = 32
    ];
    type RowsIn = m![128];
    type RowsPad = m![8];
    type HeadsIn = m![256];
    type KeysIn = m![128];
    type OutputIn = m![256];
    type MlpIn = m![256];
    type DownIn = m![448];
    type HeadsPad = m![1];
    type KeysPad = m![2];
    type OutputPad = m![1];
    type GatePad = m![1];
}
