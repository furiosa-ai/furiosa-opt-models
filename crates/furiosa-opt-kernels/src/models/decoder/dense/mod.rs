//! A decoder whose contractions multiply BF16 weights: the layer [`schedule`] and the launch that
//! runs it.
//!
//! - Each model's module includes this one by path, so device code is compiled for that model's
//!   sizes; `super` names its [`Size`], its layers and how their weights reach DM.
//! - Every function that only a device runs is `#[inline]`, or the crate would generate host code for it.

#![allow(
    clippy::duplicate_mod,
    reason = "device code is compiled for one size and one weight form at a time"
)]

#[path = "schedule.rs"]
pub mod schedule;
#[path = "../serve.rs"]
pub mod serve;

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

pub use super::{
    ForCausalLM, Size,
    weights::{Base, Stack},
};
use super::{HiddenHalf, InterHalf};
use crate::Module;
use crate::models::decoder::catalog::KvHeads;
use crate::ops::{
    functional::linear::dot::Contract,
    primitives::method::{Direct, Main},
};
use crate::tensor::parallel::Chip;

pub use serve::*;

pub type ClQ = m![KvHeads / 4];
pub type ClO = m![Hidden / HiddenHalf];
pub type ClInter = m![Intermediate / InterHalf];

/// Rows by a weight tile, with what restoring the tile reads and where the launch holds it.
pub struct Multiply<Dst>(PhantomData<fn() -> Dst>);

impl<Dst> Multiply<Dst> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'a, Dst, Rows, C: M, S: M, E: M, Constants>
    Module<(
        &'a Rows,
        &'a DmTensor<bf16, Chip, C, S, E>,
        &'a Constants,
        usize,
    )> for Multiply<Dst>
where
    Contract<Dst, Direct<Main>>:
        Module<(&'a Rows, &'a DmTensor<bf16, Chip, C, S, E>), Output = Dst>,
{
    type Output = Dst;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (rows, weight, _, _): (
            &'a Rows,
            &'a DmTensor<bf16, Chip, C, S, E>,
            &'a Constants,
            usize,
        ),
    ) -> Dst {
        Contract::<Dst, Direct<Main>>::new().forward(device, (rows, weight))
    }
}
