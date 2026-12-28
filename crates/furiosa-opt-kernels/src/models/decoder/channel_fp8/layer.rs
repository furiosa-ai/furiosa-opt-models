//! The layer schedule over generic ops, by a launch's rows.
//!
//! - Up to 8, 32 and 64 rows run as one tile of that size, up to 128 as one whole tile, and more in
//!   tiles of 128: a form's register fills and contractions cost what its whole tile does, live or
//!   not.
//! - [`map`] is how each tensor of a layer lies over clusters, slices and a slice's memory.

use furiosa_opt_std::prelude::*;

use super::{Capacity, DEPTH, HiddenHbm, Launch, Stack};
use crate::Module;

mod full;
mod map;
mod single;
mod tiled;
mod whole;

axes![Rows8 = 8, Rows32 = 32, Rows64 = 64, Rows128 = 128];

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
            single::Single::<Rows8>::new().forward(device, args)
        } else if rows <= Rows32::SIZE {
            single::Single::<Rows32>::new().forward(device, args)
        } else if rows <= Rows64::SIZE {
            single::Single::<Rows64>::new().forward(device, args)
        } else if rows <= Rows128::SIZE {
            whole::Whole.forward(device, args)
        } else if rows <= Capacity::SIZE - Rows128::SIZE {
            tiled::Tiled.forward(device, args)
        } else {
            full::Full.forward(device, args)
        }
    }
}
