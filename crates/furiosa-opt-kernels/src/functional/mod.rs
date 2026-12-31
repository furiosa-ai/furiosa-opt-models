//! The functions of a model over the [`primitives`](super::primitives), one module a group of
//! `torch.nn.functional`: what each computes, its tiles, the registers it holds and what moves them.
//!
//! - A function takes the device, then a tuple of its operands, and by the types of those tells how
//!   it runs.
//! - [`On`] around the operands names the Tensor Unit, where that is not `Main`.
//! - [`As`] beside them names what the output is, where they leave it open.

#![deny(clippy::arbitrary_source_item_ordering)]

use core::marker::PhantomData;

use crate::tensor::prelude::Tu;

pub mod activation;
pub mod attention;
pub mod collective;
pub mod convolution;
pub mod elementwise;
pub mod embedding;
pub mod linear;
pub mod normalization;
pub mod quantization;
pub mod rotary;
pub mod routing;
pub mod shape;

/// The operands `A` of a function that runs on `UNIT`.
#[derive(Clone, Copy, Debug)]
pub struct On<const UNIT: Tu, A>(pub A);

/// The scalar or the layout `T` of a function's output, which its operands do not tell.
#[derive(Clone, Copy, Debug)]
pub struct As<T>(PhantomData<fn() -> T>);

impl<T> As<T> {
    pub const VALUE: Self = Self(PhantomData);
}
