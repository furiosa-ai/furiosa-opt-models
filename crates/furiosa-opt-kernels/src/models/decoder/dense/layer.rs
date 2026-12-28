//! The layer schedule of BF16 contractions over generic ops, by a launch's rows.
//!
//! - A tile's rows cost a contraction and the copies its registers take what the whole tile does. A
//!   launch's code is one task's at most, which holds two straight layers beside the tiled one; more
//!   than 16 rows take the tiled one, whose loops also run once.
//! - A layer's gate, up and down weights together do not fit DM, so each comes in output tiles.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    Capacity, ClInter, ClO, ClQ, DownWS, Few, GateS, Groups, Hidden, Intermediate, KeyS, Many,
    Mode, OutputS, QWidth, QueryS, Reach, Spec,
};
use crate::models::decoder::catalog::{Head, KvHeads};
use crate::models::decoder::serve::{HiddenHbm, Launch, RotHbm, SCALE};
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
use crate::{Module, Optimized};

pub(super) mod rows;
mod single;
mod tiled;

axes![Rows8 = 8, Rows16 = 16];

type Move<Dst> = Contramap<Dst, Tdma>;
type Fill<Dst> = Contramap<Dst, Direct<Sub>>;
type HiddenNorm<D, const EPSILON: usize> = RmsNorm<Hidden<D>, EPSILON, Chip, ()>;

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

type ResidualHbm<D> = HbmTensor<f32, Chip, m![{ Symbol<Capacity<D>> }, { Symbol<Hidden<D>> }]>;

type PagedAttn<D> = attention::Attention<PhantomData<(KvHeads, Groups<D>, Head)>, F32<SCALE>>;
type ClRep = m![2];
type QRowsHbm<D> =
    HbmTensor<bf16, Chip, m![{ Symbol<Reach<D>> }, KvHeads, { Symbol<Groups<D>> }, Head]>;
type KvRowsHbm<D> = HbmTensor<bf16, Chip, m![{ Symbol<Reach<D>> }, KvHeads, Head]>;

/// Every layer of a dense stack over a launch's live rows: the last layer's rows.
pub struct Layers<D, const DEPTH: usize, const EPSILON: usize>(PhantomData<fn() -> D>);

impl<D, const DEPTH: usize, const EPSILON: usize> Default for Layers<D, DEPTH, EPSILON> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<D: Spec, const DEPTH: usize, const EPSILON: usize>
    Module<(&D::Stack<DEPTH>, HiddenHbm<D::Size>, Launch<'_, D::Size>)>
    for Optimized<Layers<D, DEPTH, EPSILON>>
where
    Few: Mode<D>,
    Many: Mode<D>,
{
    type Output = HiddenHbm<D::Size>;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        args: (&D::Stack<DEPTH>, HiddenHbm<D::Size>, Launch<'_, D::Size>),
    ) -> HiddenHbm<D::Size> {
        let rows = args.2.rows;
        if rows <= Rows8::SIZE {
            single::Single::<D, Rows8, Few, DEPTH, EPSILON>::new().forward(device, args)
        } else if rows <= Rows16::SIZE {
            single::Single::<D, Rows16, Many, DEPTH, EPSILON>::new().forward(device, args)
        } else {
            tiled::Tiled::<D, DEPTH, EPSILON>::new().forward(device, args)
        }
    }
}
