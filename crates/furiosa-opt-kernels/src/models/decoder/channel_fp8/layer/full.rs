//! A launch whose eight tiles of 128 rows are all live.
//!
//! - The heads and the gated feed-forward take the rows in two waves that stay in their registers.
//! - The output and down projections, whose outputs cross both clusters, take them tile by tile.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::{ClO, Spec, Stack};
use super::{map::*, tiled::pair, whole::tile::*};
use crate::Module;
use crate::models::decoder::launch::{HiddenHbm, Launch};
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::primitives::method::Main;
use gated::{GatedWaves, Half, Middle};
use heads::{Ahead, Begin, Heads};
use wave::{Coded, Normed, Stage, Staged, WaveCodes};

mod gated;
mod heads;
mod wave;

/// A row's factor beside its cluster's own outputs.
type ByOut<S> = RowFactors<ClO, S, R>;

const LAST: usize = Tiles::SIZE - 1;
const BEFORE: usize = LAST - 1;

pub(super) struct Full<C, const DEPTH: usize, const EPSILON: usize>(PhantomData<fn() -> C>);

impl<C, const DEPTH: usize, const EPSILON: usize> Full<C, DEPTH, EPSILON> {
    pub(super) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<C: Spec, const DEPTH: usize, const EPSILON: usize>
    Module<(
        &Stack<C, DEPTH, EPSILON>,
        HiddenHbm<C::Size>,
        Launch<'_, C::Size>,
    )> for Full<C, DEPTH, EPSILON>
{
    type Output = HiddenHbm<C::Size>;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (stack, mut x_hbm, launch): (
            &Stack<C, DEPTH, EPSILON>,
            HiddenHbm<C::Size>,
            Launch<'_, C::Size>,
        ),
    ) -> HiddenHbm<C::Size> {
        let Launch {
            rows,
            rotation,
            mut cache,
            work,
        } = launch;
        // A register refilled while it is read alternates its halves only in a counted loop.
        let before = rows.div_ceil(R::SIZE) - 2;
        let mut ahead = Begin::<C, DEPTH, EPSILON>::new()
            .forward(device, (stack, 0, &x_hbm, Staged::unwritten()));
        for l in 0..DEPTH {
            let ((q_hbm, k_hbm, v_hbm), w_o) = Heads::<C, DEPTH, EPSILON>::new()
                .forward(device, (stack, l, &x_hbm, rotation, ahead));
            let gain = Move::<NormGain>::new()
                .forward(device, (&stack.post_attention_layernorm.weight.tensor, l));
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended =
                PagedAttn::default().forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));

            // # Output projection
            let mut middle = pair::MiddleHbm::new();
            let prepare = |device: &mut Device, t: usize| {
                let a = Move::<AttendedRows>::new().forward(device, (&attended, t));
                let a = AttendedCodes::new().forward(device, &a);
                let codes = Move::<pair::AttendedRoute>::new().forward(device, &a.codes);
                (codes, a.scales)
            };
            let (codes, scales) = prepare(device, 0);
            let (mut codes_next, mut scales_next) = prepare(device, 1);
            let mut rows = Spread::<pair::AttendedTrf>::new().forward(device, &codes);
            let mut scales = Spread::<pair::Everywhere>::new().forward(device, &scales);
            let gate_low = Half::<C, DEPTH>::new().forward(device, (&stack.mlp.gate_proj, l, 0));
            for t in 0..before {
                let by = Fill::<ByOut<pair::OutHiddenS>>::new().forward(device, &scales);
                let out = Fill::<pair::OOutFactors>::new().forward(device, &w_o);
                let residual = Move::<pair::OutHidden>::new().forward(device, (&x_hbm, t));
                let a = Move::<AttendedRows>::new().forward(device, (&attended, t + 2));
                let rows_next = Spread::<pair::AttendedTrf>::new().forward(device, &codes_next);
                let o = Project::<pair::OutHidden>::new().forward(device, (&rows, &by, &w_o, &out));
                scales = Spread::<pair::Everywhere>::new().forward(device, &scales_next);
                let a = AttendedCodes::new().forward(device, &a);
                codes_next = Move::<pair::AttendedRoute>::new().forward(device, &a.codes);
                let sum =
                    Residual::<pair::OutHidden, Main>::default().forward(device, (&residual, &o));
                middle = Move::<pair::MiddleHbm>::new().forward(device, (middle, t, &sum));
                (rows, scales_next) = (rows_next, a.scales);
            }
            let residual_before = Move::<pair::OutHidden>::new().forward(device, (&x_hbm, BEFORE));
            let residual_last = Move::<pair::OutHidden>::new().forward(device, (&x_hbm, LAST));
            // The feed-forward's first wave, beside the last two tiles.
            let m = Middle.forward(device, (&middle, 0));
            let m = Normed::<EPSILON>.forward(device, (&m, &gain));
            let wave_codes = Coded.forward(device, (WaveCodes::new(), 0, &m));
            // A new buffer: attention takes the pages of the one its heads read.
            let staged = Stage.forward(device, (Staged::unwritten(), &wave_codes, 0));
            let by = Fill::<ByOut<pair::OutHiddenS>>::new().forward(device, &scales);
            let out = Fill::<pair::OOutFactors>::new().forward(device, &w_o);
            let rows_last = Spread::<pair::AttendedTrf>::new().forward(device, &codes_next);
            let o = Project::<pair::OutHidden>::new().forward(device, (&rows, &by, &w_o, &out));
            let scales = Spread::<pair::Everywhere>::new().forward(device, &scales_next);
            let sum = Residual::<pair::OutHidden, Main>::default()
                .forward(device, (&residual_before, &o));
            middle = Move::<pair::MiddleHbm>::new().forward(device, (middle, BEFORE, &sum));
            let by = Fill::<ByOut<pair::OutHiddenS>>::new().forward(device, &scales);
            let o =
                Project::<pair::OutHidden>::new().forward(device, (&rows_last, &by, &w_o, &out));
            let sum =
                Residual::<pair::OutHidden, Main>::default().forward(device, (&residual_last, &o));
            let middle = Move::<pair::MiddleHbm>::new().forward(device, (middle, LAST, &sum));

            // # Gated feed-forward
            let (codes_hbm, scales_hbm, w_down, (codes, mut codes_next), mut scales, staged) =
                GatedWaves::<C, DEPTH, EPSILON>::new().forward(
                    device,
                    (
                        &stack.mlp,
                        l,
                        (&middle, &gain),
                        (wave_codes, staged, gate_low),
                    ),
                );

            // # Down projection
            let mut rows = Load::<DownTrf<C>>::new().forward(device, &codes);
            for t in 0..BEFORE {
                let by = Fill::<ByOut<OutHiddenS<R>>>::new().forward(device, &scales);
                let out = Fill::<OOutFactors<R>>::new().forward(device, &w_down);
                let residual = Move::<OutHidden<R>>::new().forward(device, (&middle, t));
                let scales_next = Move::<DownScales>::new().forward(device, (&scales_hbm, t + 1));
                let down =
                    Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
                rows = Load::<DownTrf<C>>::new().forward(device, &codes_next);
                let sum =
                    Residual::<OutHidden<R>, Main>::default().forward(device, (&residual, &down));
                x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, t, &sum));
                codes_next = Move::<DownRows<C>>::new().forward(device, (&codes_hbm, t + 2));
                scales = scales_next;
            }
            let by = Fill::<ByOut<OutHiddenS<R>>>::new().forward(device, &scales);
            let out = Fill::<OOutFactors<R>>::new().forward(device, &w_down);
            let residual_before = Move::<OutHidden<R>>::new().forward(device, (&middle, BEFORE));
            let scales = Move::<DownScales>::new().forward(device, (&scales_hbm, LAST));
            let residual_last = Move::<OutHidden<R>>::new().forward(device, (&middle, LAST));
            ahead = if l + 1 < DEPTH {
                Begin::<C, DEPTH, EPSILON>::new().forward(device, (stack, l + 1, &x_hbm, staged))
            } else {
                Ahead::unwritten(staged)
            };
            let down = Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
            let rows = Load::<DownTrf<C>>::new().forward(device, &codes_next);
            let sum = Residual::<OutHidden<R>, Main>::default()
                .forward(device, (&residual_before, &down));
            x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, BEFORE, &sum));
            let by = Fill::<ByOut<OutHiddenS<R>>>::new().forward(device, &scales);
            let down = Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
            let sum =
                Residual::<OutHidden<R>, Main>::default().forward(device, (&residual_last, &down));
            x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, LAST, &sum));
        }
        x_hbm
    }
}
