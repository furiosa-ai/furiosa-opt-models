//! The layer schedule over generic ops, by a launch's rows.
//!
//! - Up to 8, 32 and 64 rows run as one tile of that size, up to 128 as one whole tile, and more in
//!   tiles of 128: a form's register fills and contractions cost what its whole tile does, live or
//!   not.
//! - [`map`] is how each tensor of a layer lies over clusters, slices and a slice's memory.
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Capacity, Spec, Stack};
use crate::models::decoder::launch::{HiddenHbm, Launch};
use crate::{Module, Optimized};

mod full;
mod map;
mod single;
mod tiled;
mod whole;

axes![Rows8 = 8, Rows32 = 32, Rows64 = 64, Rows128 = 128];

/// Every layer of a channel-scaled FP8 stack over a launch's live rows.
pub struct Layers<C, const DEPTH: usize, const EPSILON: usize>(PhantomData<fn() -> C>);

impl<C, const DEPTH: usize, const EPSILON: usize> Default for Layers<C, DEPTH, EPSILON> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<C: Spec, const DEPTH: usize, const EPSILON: usize>
    Module<(
        &Stack<C, DEPTH, EPSILON>,
        HiddenHbm<C::Size>,
        Launch<'_, C::Size>,
    )> for Optimized<Layers<C, DEPTH, EPSILON>>
{
    type Output = HiddenHbm<C::Size>;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        args: (
            &Stack<C, DEPTH, EPSILON>,
            HiddenHbm<C::Size>,
            Launch<'_, C::Size>,
        ),
    ) -> HiddenHbm<C::Size> {
        let rows = args.2.rows;
        if rows <= Rows8::SIZE {
            single::Single::<C, Rows8, DEPTH, EPSILON>::new().forward(device, args)
        } else if rows <= Rows32::SIZE {
            single::Single::<C, Rows32, DEPTH, EPSILON>::new().forward(device, args)
        } else if rows <= Rows64::SIZE {
            single::Single::<C, Rows64, DEPTH, EPSILON>::new().forward(device, args)
        } else if rows <= Rows128::SIZE {
            whole::Whole::<C, DEPTH, EPSILON>::new().forward(device, args)
        } else if rows <= Capacity::SIZE - Rows128::SIZE {
            tiled::Tiled::<C, DEPTH, EPSILON>::new().forward(device, args)
        } else {
            full::Full::<C, DEPTH, EPSILON>::new().forward(device, args)
        }
    }
}
