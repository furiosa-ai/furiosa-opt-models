//! The layer schedule of BF16 contractions over generic ops, by a launch's rows.
//!
//! - A tile's rows cost a contraction and the copies its registers take what the whole tile does. A
//!   launch's code is one task's at most, which holds two straight layers beside the tiled one; more
//!   than 16 rows take the tiled one, whose loops also run once.
//! - A layer's gate, up and down weights together do not fit DM, so each comes in output tiles.
//! - `super::super` names what a model's weights are: BF16 as stored, or codes restored to it.

#![allow(
    clippy::duplicate_mod,
    reason = "device code is compiled for one size and one weight form at a time"
)]

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::{
    DownIn, DownPart, DownTile, GatePad, HeadGain, HeadsIn, HeadsPad, HiddenHalf, InterHalf,
    InterPart, InterTile, KeysIn, KeysPad, MlpIn, OPart, OutputIn, OutputPad, RowsIn, RowsPad,
    normalize_head,
    weights::{
        Apart, Constants, DownWS, GateS, Guest, HeadRows, KeyS, OutputS, QueryOut, QueryS,
        QuerySplit, Stack, apart, apart_from, constants, head_gains, key_register, layer,
        split_heads, stage_down, stage_gate_up, stage_heads, stage_output,
    },
};
use super::{
    Capacity, ClInter, ClO, ClQ, DEPTH, EPSILON, Groups, Hidden, HiddenHbm, Intermediate, Launch,
    Multiply, QWidth, Reach, RotHbm, SCALE,
};
use crate::Module;
use crate::models::decoder::catalog::{Head, KvHeads};
use crate::ops::functional::activation::SwiGlu;
use crate::ops::functional::activation::elementwise::Convert;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::attention;
use crate::ops::functional::attention::full::paged;
use crate::ops::functional::embedding::gather::Gather;
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::normalization::RmsNorm;
use crate::ops::functional::rotary::Rotary;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Sub, Target, Tdma};
use crate::tensor::{cache::Layer as Slot, parallel::Chip, scalar::F32};

mod rows;
mod tiled;
#[path = "."]
mod few {
    use super::super::super::weights::few as form;
    #[path = "single.rs"]
    pub(super) mod single;
}
#[path = "."]
mod many {
    use super::super::super::weights::many as form;
    #[path = "single.rs"]
    pub(super) mod single;
}

axes![Rows8 = 8, Rows16 = 16];

type Move<Dst> = Contramap<Dst, Tdma>;
type Fill<Dst> = Contramap<Dst, Direct<Sub>>;
type HiddenNorm = RmsNorm<Hidden, EPSILON, Chip, ()>;

/// A layer's projections, in the order a launch holds what restoring their weights reads.
#[derive(Clone, Copy)]
pub enum Kind {
    Query,
    Key,
    Value,
    Output,
    Gate,
    Up,
    Down,
}

type ResidualHbm = HbmTensor<f32, Chip, m![Capacity, Hidden]>;

type PagedAttn = attention::Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>;
type ClRep = m![2];
type QRowsHbm = HbmTensor<bf16, Chip, m![Reach, KvHeads, Groups, Head]>;
type KvRowsHbm = HbmTensor<bf16, Chip, m![Reach, KvHeads, Head]>;

/// Every layer of the stack over a launch's live rows: the last layer's rows.
#[derive(Clone, Copy, Debug, Default)]
pub struct Layers;

impl Module<(&Stack<DEPTH>, HiddenHbm, Launch<'_>)> for Layers {
    type Output = HiddenHbm;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        args: (&Stack<DEPTH>, HiddenHbm, Launch<'_>),
    ) -> HiddenHbm {
        let rows = args.2.rows;
        if rows <= Rows8::SIZE {
            few::single::Single::<Rows8>::new().forward(device, args)
        } else if rows <= Rows16::SIZE {
            many::single::Single::<Rows16>::new().forward(device, args)
        } else {
            tiled::Tiled.forward(device, args)
        }
    }
}
