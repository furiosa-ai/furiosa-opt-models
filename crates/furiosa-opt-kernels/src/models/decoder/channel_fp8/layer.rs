//! The layer schedule over generic ops, by a launch's rows.
//!
//! - Up to 8, 32 and 64 rows run as one tile of that size, up to 128 as one whole tile, and more in
//!   tiles of 128: a form's register fills and contractions cost what its whole tile does, live or
//!   not.
//! - A tiled stage prepares its first two tiles, loops with the next tile's operand and the one
//!   after it in flight, then drains the last two.
//! - In a full launch the heads and the gated feed-forward take the rows in two waves that stay in
//!   their registers. The output and down projections, whose outputs cross both clusters, take them
//!   tile by tile.
//! - [`map`] is how each tensor of a layer lies over clusters, slices and a slice's memory.
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Capacity, ClDown, ClInter, ClO, Intermediate, MlpWeight, OWeight, Reach, Spec, Stack};
use crate::models::decoder::catalog::Head;
use crate::models::decoder::serve::{HiddenHbm, Launch, RotHbm};
use crate::ops::functional::activation::SwiGlu;
use crate::ops::functional::attention::full::paged;
use crate::ops::functional::embedding::gather::Gather;
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::linear::axis::{Max, Sum};
use crate::ops::functional::linear::dot::{Contract, Descale};
use crate::ops::functional::linear::scale::{Encode, Magnitude, Scale};
use crate::ops::functional::rotary::Rotary;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::contramap::ClusterSwap;
use crate::ops::primitives::method::{Direct, Main, Sub, Switch, Target};
use crate::tensor::{
    cache::Layer as Slot,
    memory::{Hbm, Layered},
    parallel::Chip,
    quant::scaled::Fp8Channel,
};
use crate::{Module, Optimized};
use map::*;

mod map;

axes![Rows8 = 8, Rows32 = 32, Rows64 = 64, Rows128 = 128];

/// Every layer of a channel-scaled FP8 stack over a launch's live rows.
pub struct Layers<C, const DEPTH: usize, const EPSILON: usize>(PhantomData<fn() -> C>);

impl<C, const DEPTH: usize, const EPSILON: usize> Default for Layers<C, DEPTH, EPSILON> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// The output projection's weights, which a layer's attention loads once its last history read is
/// in flight: the scores that follow need no transfer.
struct Guest<'w, const DEPTH: usize> {
    weight: &'w OWeight<Layered<DEPTH, Hbm>>,
    layer: usize,
}

impl<const DEPTH: usize> Module<&mut OWeightDm> for Guest<'_, DEPTH> {
    type Output = ();

    #[inline]
    fn forward(&self, device: &mut Device, place: &mut OWeightDm) {
        let codes = self.weight.codes.layer(self.layer);
        (codes.view()).to_dm_view(&mut device.tdma, place.codes.view_mut());
        let scales = self.weight.scales.layer(self.layer);
        (scales.view()).to_dm_view(&mut device.tdma, place.scales.view_mut());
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
        (stack, mut x_hbm, launch): (
            &Stack<C, DEPTH, EPSILON>,
            HiddenHbm<C::Size>,
            Launch<'_, C::Size>,
        ),
    ) -> HiddenHbm<C::Size> {
        let Launch {
            rows,
            rotation: (low, high),
            mut cache,
            work,
        } = launch;
        let qkv = &stack.self_attn.qkv.projection;
        let weights = C::projections(qkv);
        if rows <= Rows8::SIZE {
            // # One tile of 8 rows: every operand of the tile stays in DM from its producer to its
            // reader
            type R = Rows8;
            use map::narrow::*;
            let t = 0;
            let mut ahead = Move::<QWeightDm>::new().forward(device, (&weights.query.0, 0));
            for l in 0..DEPTH {
                let w_q = ahead;

                // # Query, key and value heads
                let q_hbm = QRowsHbm::new();
                let k_hbm = KvRowsHbm::new();
                let v_hbm = KvRowsHbm::new();

                let x = Move::<HiddenRows<R>>::new().forward(device, (&x_hbm, t));
                let residual = Move::<OutHidden<R>>::new().forward(device, (&x_hbm, t));
                let gain = Move::<NormGain<R>>::new()
                    .forward(device, (&stack.input_layernorm.weight.tensor, l));
                let (q_gain, k_gain): (QNorm<C, R>, KNorm<C, R>) = C::head_gains(device, qkv, l);
                let mlp_gain = Move::<NormGain<R>>::new()
                    .forward(device, (&stack.post_attention_layernorm.weight.tensor, l));
                // Not with the query's, behind the last layer's down projection: its rows would
                // wait for them.
                let w_k = Move::<KvWeightDm>::new().forward(device, (&weights.key.0, l));
                let w_v = Move::<KvWeightDm>::new().forward(device, (&weights.value.0, l));

                let x = HiddenNorm::<EPSILON>::new(()).forward(device, (&x, &gain));
                let x = HiddenCodes::<R>::new().forward(device, &x);
                // One row group spreads quicker by DMA, which moves a flit of it at a time.
                let codes = Move::<HiddenRoute<R>>::new().forward(device, &x.codes);
                let rows = Fill::<HiddenTrf<R>>::new().forward(device, &codes);
                let scales = Spread::<Everywhere<ClRep, R>>::new().forward(device, &x.scales);
                let by_q = Fill::<RowFactors<ClRep, QScaleS<R>, R>>::new().forward(device, &scales);
                let out_q = Fill::<QOutFactors<R>>::new().forward(device, &w_q);
                let by_kv =
                    Fill::<RowFactors<ClRep, KvScaleS<R>, R>>::new().forward(device, &scales);
                let out_k = Fill::<KvOutFactors<R>>::new().forward(device, &w_k);
                let out_v = Fill::<KvOutFactors<R>>::new().forward(device, &w_v);
                let q = Project::<QStore<R>>::new().forward(device, (&rows, &by_q, &w_q, &out_q));
                let k = Project::<KvStore<R>>::new().forward(device, (&rows, &by_kv, &w_k, &out_k));
                let v = Project::<KvStore<R>>::new().forward(device, (&rows, &by_kv, &w_v, &out_v));
                let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
                let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
                let q_hbm = Move::<QRowsHbm>::new().forward(device, (q_hbm, t, &q));
                let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
                let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
                let k_hbm = Move::<KvRowsHbm>::new().forward(device, (k_hbm, t, &k));
                let v_hbm = Move::<KvRowsHbm>::new().forward(device, (v_hbm, t, &v));

                // # Attention over the cache
                cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
                let history = paged::Retained {
                    pool: Slot {
                        blocks: &*cache.blocks,
                        entry: l * cache.stride,
                    },
                    key: &k_hbm,
                    value: &v_hbm,
                    read: &Gather,
                };
                let guest = Guest {
                    weight: &stack.self_attn.output.0,
                    layer: l,
                };
                let mut w_o = OWeightDm::unwritten();
                let mut attended = QRowsHbm::new();
                PagedAttn::default().forward(
                    device,
                    (&q_hbm, &history, work, (&guest, &mut w_o), &mut attended),
                );

                // # Output projection
                let a = Move::<AttendedRows<R>>::new().forward(device, (&attended, t));
                let w_gate =
                    Move::<InterWeightDm<C>>::new().forward(device, (&stack.mlp.gate_proj, l));
                let a = AttendedCodes::<R>::new().forward(device, &a);
                let rows = Spread::<AttendedTrf<R>>::new().forward(device, &a.codes);
                let scales = Spread::<Everywhere<ClO, R>>::new().forward(device, &a.scales);
                let by = Fill::<RowFactors<ClO, OutHiddenS<R>, R>>::new().forward(device, &scales);
                let out = Fill::<OOutFactors<R>>::new().forward(device, &w_o);
                let o = Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_o, &out));
                let residual =
                    Residual::<OutHidden<R>, Sub>::default().forward(device, (&residual, &o));

                // # Gated feed-forward
                let m = Move::<HiddenRows<R>>::new().forward(device, &residual);
                let w_up = Move::<InterWeightDm<C>>::new().forward(device, (&stack.mlp.up_proj, l));
                let w_down =
                    Move::<DownWeightIn<C>>::new().forward(device, (&stack.mlp.down_proj, l));
                let m = HiddenNorm::<EPSILON>::new(()).forward(device, (&m, &mlp_gain));
                let m = HiddenCodes::<R>::new().forward(device, &m);
                let rows = Spread::<HiddenTrf<R>>::new().forward(device, &m.codes);
                let scales = Spread::<Everywhere<ClRep, R>>::new().forward(device, &m.scales);
                let by = Fill::<RowFactors<ClRep, InterScalesS<C, R>, R>>::new()
                    .forward(device, &scales);
                let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_gate);
                let gate =
                    Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_gate, &out));
                let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_up);
                let up =
                    Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_up, &out));

                // The gated product of a tile, its rows scaled across both clusters.
                let (codes, scales) = {
                    let product = SwiGlu.forward(device, (&gate, &up));
                    let max = Magnitude::<Intermediate<C>, SliceMax<C, R>>::new()
                        .forward(device, &product);
                    let max = Spread::<TileMax<C, R>>::new().forward(device, &max);
                    let max = Max::<Intermediate<C>, ClusterMax<C, R>>::new().forward(device, &max);
                    let peer =
                        Contramap::<ClusterMax<C, R>, ClusterSwap>::new().forward(device, &max);
                    let max =
                        Max::<Intermediate<C>, TileScales<R>>::new().forward(device, (&max, &peer));
                    let scales = Scale::<Fp8Channel, TileScales<R>>::new().forward(device, &max);
                    let everywhere = Spread::<SliceScales<R>>::new().forward(device, &scales);
                    let factors = Fill::<RowFactors<ClInter<C>, InterOutS<C, R>, R>>::new()
                        .forward(device, &everywhere);
                    let codes = Encode::<Fp8Channel, InterCodes<C, R>>::new()
                        .forward(device, (&product, &factors));
                    (codes, everywhere)
                };

                // # Down projection
                let codes = Move::<InterRoute<C, R>>::new().forward(device, &codes);
                let rows = Fill::<InterTrf<C, R>>::new().forward(device, &codes);
                ahead = if l + 1 < DEPTH {
                    Move::<QWeightDm>::new().forward(device, (&weights.query.0, l + 1))
                } else {
                    QWeightDm::unwritten()
                };
                let by =
                    Fill::<RowFactors<ClInter<C>, DownOutS<R>, R>>::new().forward(device, &scales);
                let out = Fill::<DownOutFactors<C, R>>::new().forward(device, &w_down);
                let part =
                    Project::<DownPart<C, R>>::new().forward(device, (&rows, &by, &w_down, &out));
                let peer = Contramap::<DownPart<C, R>, ClusterSwap>::new().forward(device, &part);
                let down =
                    Sum::<Intermediate<C>, DownFull<R>>::new().forward(device, (&part, &peer));
                let down = Move::<OutHidden<R>>::new().forward(device, &down);
                let x =
                    Residual::<OutHidden<R>, Sub>::default().forward(device, (&residual, &down));
                x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, t, &x));
            }
            x_hbm
        } else if rows <= Rows32::SIZE {
            // # One tile of 32 rows
            type R = Rows32;
            use map::narrow::*;
            let t = 0;
            let mut ahead = Move::<QWeightDm>::new().forward(device, (&weights.query.0, 0));
            for l in 0..DEPTH {
                let w_q = ahead;

                // # Query, key and value heads
                let q_hbm = QRowsHbm::new();
                let k_hbm = KvRowsHbm::new();
                let v_hbm = KvRowsHbm::new();

                let x = Move::<HiddenRows<R>>::new().forward(device, (&x_hbm, t));
                let residual = Move::<OutHidden<R>>::new().forward(device, (&x_hbm, t));
                let gain = Move::<NormGain<R>>::new()
                    .forward(device, (&stack.input_layernorm.weight.tensor, l));
                let (q_gain, k_gain): (QNorm<C, R>, KNorm<C, R>) = C::head_gains(device, qkv, l);
                let mlp_gain = Move::<NormGain<R>>::new()
                    .forward(device, (&stack.post_attention_layernorm.weight.tensor, l));
                // Not with the query's, behind the last layer's down projection: its rows would
                // wait for them.
                let w_k = Move::<KvWeightDm>::new().forward(device, (&weights.key.0, l));
                let w_v = Move::<KvWeightDm>::new().forward(device, (&weights.value.0, l));

                let x = HiddenNorm::<EPSILON>::new(()).forward(device, (&x, &gain));
                let x = HiddenCodes::<R>::new().forward(device, &x);
                // More row groups than one spread quicker around the switch than by DMA.
                let rows = Spread::<HiddenTrf<R>>::new().forward(device, &x.codes);
                let scales = Spread::<Everywhere<ClRep, R>>::new().forward(device, &x.scales);
                let by_q = Fill::<RowFactors<ClRep, QScaleS<R>, R>>::new().forward(device, &scales);
                let out_q = Fill::<QOutFactors<R>>::new().forward(device, &w_q);
                let by_kv =
                    Fill::<RowFactors<ClRep, KvScaleS<R>, R>>::new().forward(device, &scales);
                let out_k = Fill::<KvOutFactors<R>>::new().forward(device, &w_k);
                let out_v = Fill::<KvOutFactors<R>>::new().forward(device, &w_v);
                let q = Project::<QStore<R>>::new().forward(device, (&rows, &by_q, &w_q, &out_q));
                let k = Project::<KvStore<R>>::new().forward(device, (&rows, &by_kv, &w_k, &out_k));
                let v = Project::<KvStore<R>>::new().forward(device, (&rows, &by_kv, &w_v, &out_v));
                let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
                let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
                let q_hbm = Move::<QRowsHbm>::new().forward(device, (q_hbm, t, &q));
                let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
                let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
                let k_hbm = Move::<KvRowsHbm>::new().forward(device, (k_hbm, t, &k));
                let v_hbm = Move::<KvRowsHbm>::new().forward(device, (v_hbm, t, &v));

                // # Attention over the cache
                cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
                let history = paged::Retained {
                    pool: Slot {
                        blocks: &*cache.blocks,
                        entry: l * cache.stride,
                    },
                    key: &k_hbm,
                    value: &v_hbm,
                    read: &Gather,
                };
                let guest = Guest {
                    weight: &stack.self_attn.output.0,
                    layer: l,
                };
                let mut w_o = OWeightDm::unwritten();
                let mut attended = QRowsHbm::new();
                PagedAttn::default().forward(
                    device,
                    (&q_hbm, &history, work, (&guest, &mut w_o), &mut attended),
                );

                // # Output projection
                let a = Move::<AttendedRows<R>>::new().forward(device, (&attended, t));
                let w_gate =
                    Move::<InterWeightDm<C>>::new().forward(device, (&stack.mlp.gate_proj, l));
                let a = AttendedCodes::<R>::new().forward(device, &a);
                let rows = Spread::<AttendedTrf<R>>::new().forward(device, &a.codes);
                let scales = Spread::<Everywhere<ClO, R>>::new().forward(device, &a.scales);
                let by = Fill::<RowFactors<ClO, OutHiddenS<R>, R>>::new().forward(device, &scales);
                let out = Fill::<OOutFactors<R>>::new().forward(device, &w_o);
                let o = Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_o, &out));
                let residual =
                    Residual::<OutHidden<R>, Sub>::default().forward(device, (&residual, &o));

                // # Gated feed-forward
                let m = Move::<HiddenRows<R>>::new().forward(device, &residual);
                let w_up = Move::<InterWeightDm<C>>::new().forward(device, (&stack.mlp.up_proj, l));
                let w_down =
                    Move::<DownWeightIn<C>>::new().forward(device, (&stack.mlp.down_proj, l));
                let m = HiddenNorm::<EPSILON>::new(()).forward(device, (&m, &mlp_gain));
                let m = HiddenCodes::<R>::new().forward(device, &m);
                let rows = Spread::<HiddenTrf<R>>::new().forward(device, &m.codes);
                let scales = Spread::<Everywhere<ClRep, R>>::new().forward(device, &m.scales);
                let by = Fill::<RowFactors<ClRep, InterScalesS<C, R>, R>>::new()
                    .forward(device, &scales);
                let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_gate);
                let gate =
                    Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_gate, &out));
                let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_up);
                let up =
                    Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_up, &out));

                // The gated product of a tile, its rows scaled across both clusters.
                let (codes, scales) = {
                    let product = SwiGlu.forward(device, (&gate, &up));
                    let max = Magnitude::<Intermediate<C>, SliceMax<C, R>>::new()
                        .forward(device, &product);
                    let max = Spread::<TileMax<C, R>>::new().forward(device, &max);
                    let max = Max::<Intermediate<C>, ClusterMax<C, R>>::new().forward(device, &max);
                    let peer =
                        Contramap::<ClusterMax<C, R>, ClusterSwap>::new().forward(device, &max);
                    let max =
                        Max::<Intermediate<C>, TileScales<R>>::new().forward(device, (&max, &peer));
                    let scales = Scale::<Fp8Channel, TileScales<R>>::new().forward(device, &max);
                    let everywhere = Spread::<SliceScales<R>>::new().forward(device, &scales);
                    let factors = Fill::<RowFactors<ClInter<C>, InterOutS<C, R>, R>>::new()
                        .forward(device, &everywhere);
                    let codes = Encode::<Fp8Channel, InterCodes<C, R>>::new()
                        .forward(device, (&product, &factors));
                    (codes, everywhere)
                };

                // # Down projection
                let codes = Move::<InterParts<C, R>>::new().forward(device, &codes);
                let rows = Spread::<InterTrf<C, R>>::new().forward(device, &codes);
                ahead = if l + 1 < DEPTH {
                    Move::<QWeightDm>::new().forward(device, (&weights.query.0, l + 1))
                } else {
                    QWeightDm::unwritten()
                };
                let by =
                    Fill::<RowFactors<ClInter<C>, DownOutS<R>, R>>::new().forward(device, &scales);
                let out = Fill::<DownOutFactors<C, R>>::new().forward(device, &w_down);
                let part =
                    Project::<DownPart<C, R>>::new().forward(device, (&rows, &by, &w_down, &out));
                let peer = Contramap::<DownPart<C, R>, ClusterSwap>::new().forward(device, &part);
                let down =
                    Sum::<Intermediate<C>, DownFull<R>>::new().forward(device, (&part, &peer));
                let down = Move::<OutHidden<R>>::new().forward(device, &down);
                let x =
                    Residual::<OutHidden<R>, Sub>::default().forward(device, (&residual, &down));
                x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, t, &x));
            }
            x_hbm
        } else if rows <= Rows64::SIZE {
            // # One tile of 64 rows
            type R = Rows64;
            use map::narrow::*;
            let t = 0;
            let mut ahead = Move::<QWeightDm>::new().forward(device, (&weights.query.0, 0));
            for l in 0..DEPTH {
                let w_q = ahead;

                // # Query, key and value heads
                let q_hbm = QRowsHbm::new();
                let k_hbm = KvRowsHbm::new();
                let v_hbm = KvRowsHbm::new();

                let x = Move::<HiddenRows<R>>::new().forward(device, (&x_hbm, t));
                let residual = Move::<OutHidden<R>>::new().forward(device, (&x_hbm, t));
                let gain = Move::<NormGain<R>>::new()
                    .forward(device, (&stack.input_layernorm.weight.tensor, l));
                let (q_gain, k_gain): (QNorm<C, R>, KNorm<C, R>) = C::head_gains(device, qkv, l);
                let mlp_gain = Move::<NormGain<R>>::new()
                    .forward(device, (&stack.post_attention_layernorm.weight.tensor, l));
                // Not with the query's, behind the last layer's down projection: its rows would
                // wait for them.
                let w_k = Move::<KvWeightDm>::new().forward(device, (&weights.key.0, l));
                let w_v = Move::<KvWeightDm>::new().forward(device, (&weights.value.0, l));

                let x = HiddenNorm::<EPSILON>::new(()).forward(device, (&x, &gain));
                let x = HiddenCodes::<R>::new().forward(device, &x);
                // More row groups than one spread quicker around the switch than by DMA.
                let rows = Spread::<HiddenTrf<R>>::new().forward(device, &x.codes);
                let scales = Spread::<Everywhere<ClRep, R>>::new().forward(device, &x.scales);
                let by_q = Fill::<RowFactors<ClRep, QScaleS<R>, R>>::new().forward(device, &scales);
                let out_q = Fill::<QOutFactors<R>>::new().forward(device, &w_q);
                let by_kv =
                    Fill::<RowFactors<ClRep, KvScaleS<R>, R>>::new().forward(device, &scales);
                let out_k = Fill::<KvOutFactors<R>>::new().forward(device, &w_k);
                let out_v = Fill::<KvOutFactors<R>>::new().forward(device, &w_v);
                let q = Project::<QStore<R>>::new().forward(device, (&rows, &by_q, &w_q, &out_q));
                let k = Project::<KvStore<R>>::new().forward(device, (&rows, &by_kv, &w_k, &out_k));
                let v = Project::<KvStore<R>>::new().forward(device, (&rows, &by_kv, &w_v, &out_v));
                let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
                let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
                let q_hbm = Move::<QRowsHbm>::new().forward(device, (q_hbm, t, &q));
                let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
                let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
                let k_hbm = Move::<KvRowsHbm>::new().forward(device, (k_hbm, t, &k));
                let v_hbm = Move::<KvRowsHbm>::new().forward(device, (v_hbm, t, &v));

                // # Attention over the cache
                cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
                let history = paged::Retained {
                    pool: Slot {
                        blocks: &*cache.blocks,
                        entry: l * cache.stride,
                    },
                    key: &k_hbm,
                    value: &v_hbm,
                    read: &Gather,
                };
                let guest = Guest {
                    weight: &stack.self_attn.output.0,
                    layer: l,
                };
                let mut w_o = OWeightDm::unwritten();
                let mut attended = QRowsHbm::new();
                PagedAttn::default().forward(
                    device,
                    (&q_hbm, &history, work, (&guest, &mut w_o), &mut attended),
                );

                // # Output projection
                let a = Move::<AttendedRows<R>>::new().forward(device, (&attended, t));
                let w_gate =
                    Move::<InterWeightDm<C>>::new().forward(device, (&stack.mlp.gate_proj, l));
                let a = AttendedCodes::<R>::new().forward(device, &a);
                let rows = Spread::<AttendedTrf<R>>::new().forward(device, &a.codes);
                let scales = Spread::<Everywhere<ClO, R>>::new().forward(device, &a.scales);
                let by = Fill::<RowFactors<ClO, OutHiddenS<R>, R>>::new().forward(device, &scales);
                let out = Fill::<OOutFactors<R>>::new().forward(device, &w_o);
                let o = Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_o, &out));
                let residual =
                    Residual::<OutHidden<R>, Sub>::default().forward(device, (&residual, &o));

                // # Gated feed-forward
                let m = Move::<HiddenRows<R>>::new().forward(device, &residual);
                let w_up = Move::<InterWeightDm<C>>::new().forward(device, (&stack.mlp.up_proj, l));
                let w_down =
                    Move::<DownWeightIn<C>>::new().forward(device, (&stack.mlp.down_proj, l));
                let m = HiddenNorm::<EPSILON>::new(()).forward(device, (&m, &mlp_gain));
                let m = HiddenCodes::<R>::new().forward(device, &m);
                let rows = Spread::<HiddenTrf<R>>::new().forward(device, &m.codes);
                let scales = Spread::<Everywhere<ClRep, R>>::new().forward(device, &m.scales);
                let by = Fill::<RowFactors<ClRep, InterScalesS<C, R>, R>>::new()
                    .forward(device, &scales);
                let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_gate);
                let gate =
                    Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_gate, &out));
                let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_up);
                let up =
                    Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_up, &out));

                // The gated product of a tile, its rows scaled across both clusters.
                let (codes, scales) = {
                    let product = SwiGlu.forward(device, (&gate, &up));
                    let max = Magnitude::<Intermediate<C>, SliceMax<C, R>>::new()
                        .forward(device, &product);
                    let max = Spread::<TileMax<C, R>>::new().forward(device, &max);
                    let max = Max::<Intermediate<C>, ClusterMax<C, R>>::new().forward(device, &max);
                    let peer =
                        Contramap::<ClusterMax<C, R>, ClusterSwap>::new().forward(device, &max);
                    let max =
                        Max::<Intermediate<C>, TileScales<R>>::new().forward(device, (&max, &peer));
                    let scales = Scale::<Fp8Channel, TileScales<R>>::new().forward(device, &max);
                    let everywhere = Spread::<SliceScales<R>>::new().forward(device, &scales);
                    let factors = Fill::<RowFactors<ClInter<C>, InterOutS<C, R>, R>>::new()
                        .forward(device, &everywhere);
                    let codes = Encode::<Fp8Channel, InterCodes<C, R>>::new()
                        .forward(device, (&product, &factors));
                    (codes, everywhere)
                };

                // # Down projection
                let codes = Move::<InterParts<C, R>>::new().forward(device, &codes);
                let rows = Spread::<InterTrf<C, R>>::new().forward(device, &codes);
                ahead = if l + 1 < DEPTH {
                    Move::<QWeightDm>::new().forward(device, (&weights.query.0, l + 1))
                } else {
                    QWeightDm::unwritten()
                };
                let by =
                    Fill::<RowFactors<ClInter<C>, DownOutS<R>, R>>::new().forward(device, &scales);
                let out = Fill::<DownOutFactors<C, R>>::new().forward(device, &w_down);
                let part =
                    Project::<DownPart<C, R>>::new().forward(device, (&rows, &by, &w_down, &out));
                let peer = Contramap::<DownPart<C, R>, ClusterSwap>::new().forward(device, &part);
                let down =
                    Sum::<Intermediate<C>, DownFull<R>>::new().forward(device, (&part, &peer));
                let down = Move::<OutHidden<R>>::new().forward(device, &down);
                let x =
                    Residual::<OutHidden<R>, Sub>::default().forward(device, (&residual, &down));
                x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, t, &x));
            }
            x_hbm
        } else if rows <= Rows128::SIZE {
            // # One whole tile
            use map::wide::*;

            let t = 0;
            let mut ahead = (
                Move::<QWeightDm>::new().forward(device, (&weights.query.0, 0)),
                Move::<KvWeightDm>::new().forward(device, (&weights.key.0, 0)),
                Move::<KvWeightDm>::new().forward(device, (&weights.value.0, 0)),
            );
            for l in 0..DEPTH {
                let (w_q, w_k, w_v) = ahead;

                // # Query, key and value heads
                let q_hbm = QRowsHbm::new();
                let k_hbm = KvRowsHbm::new();
                let v_hbm = KvRowsHbm::new();

                let x = Move::<HiddenRows>::new().forward(device, (&x_hbm, t));
                let residual = Move::<OutHidden<R>>::new().forward(device, (&x_hbm, t));
                let gain = Move::<NormGain>::new()
                    .forward(device, (&stack.input_layernorm.weight.tensor, l));
                let (q_gain, k_gain): (QNorm<C>, KNorm<C>) = C::head_gains(device, qkv, l);

                let x = HiddenNorm::<EPSILON>::new(()).forward(device, (&x, &gain));
                let x = HiddenCodes::new().forward(device, &x);
                let codes = Move::<HiddenRoute>::new().forward(device, &x.codes);
                let w_o = Move::<OWeightDm>::new().forward(device, (&stack.self_attn.output.0, l));
                let gain = Move::<NormGain>::new()
                    .forward(device, (&stack.post_attention_layernorm.weight.tensor, l));
                let rows = Spread::<HiddenTrf>::new().forward(device, &codes);
                let scales = Spread::<Everywhere>::new().forward(device, &x.scales);
                let by_q = Fill::<RowFactors<ClRep, QScaleS<R>, R>>::new().forward(device, &scales);
                let out_q = Fill::<QOutFactors<R>>::new().forward(device, &w_q);
                let by_kv =
                    Fill::<RowFactors<ClRep, KvScaleS<R>, R>>::new().forward(device, &scales);
                let out_k = Fill::<KvOutFactors<R>>::new().forward(device, &w_k);
                let out_v = Fill::<KvOutFactors<R>>::new().forward(device, &w_v);
                let q = Project::<QStore<R>>::new().forward(device, (&rows, &by_q, &w_q, &out_q));
                let k = Project::<KvStore<R>>::new().forward(device, (&rows, &by_kv, &w_k, &out_k));
                let v = Project::<KvStore<R>>::new().forward(device, (&rows, &by_kv, &w_v, &out_v));
                let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
                let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
                let q_hbm = Move::<QRowsHbm>::new().forward(device, (q_hbm, t, &q));
                let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
                let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
                let k_hbm = Move::<KvRowsHbm>::new().forward(device, (k_hbm, t, &k));
                let v_hbm = Move::<KvRowsHbm>::new().forward(device, (v_hbm, t, &v));

                // # Attention over the cache
                cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
                let attended = PagedAttn::default()
                    .forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));

                // # Output projection
                let a = Move::<AttendedRows>::new().forward(device, (&attended, t));
                let a = AttendedCodes::new().forward(device, &a);
                let codes = Move::<AttendedRoute>::new().forward(device, &a.codes);
                let w_gate =
                    Move::<InterWeightDm<C>>::new().forward(device, (&stack.mlp.gate_proj, l));
                let rows = Spread::<AttendedTrf>::new().forward(device, &codes);
                let scales = Spread::<Everywhere>::new().forward(device, &a.scales);
                let by = Fill::<RowFactors<ClO, OutHiddenS<R>, R>>::new().forward(device, &scales);
                let out = Fill::<OOutFactors<R>>::new().forward(device, &w_o);
                let o = Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_o, &out));
                let residual =
                    Residual::<OutHidden<R>, Sub>::default().forward(device, (&residual, &o));

                // # Gated feed-forward
                let m = Move::<HiddenRows>::new().forward(device, &residual);
                let m = HiddenNorm::<EPSILON>::new(()).forward(device, (&m, &gain));
                let m = HiddenCodes::new().forward(device, &m);
                let codes = Move::<HiddenRoute>::new().forward(device, &m.codes);
                let w_up = Move::<InterWeightDm<C>>::new().forward(device, (&stack.mlp.up_proj, l));
                let w_down =
                    Move::<DownWeightDm<C>>::new().forward(device, (&stack.mlp.down_proj, l));
                let rows = Spread::<HiddenTrf>::new().forward(device, &codes);
                let scales = Spread::<Everywhere>::new().forward(device, &m.scales);
                let by = Fill::<RowFactors<ClRep, InterScalesS<C, R>, R>>::new()
                    .forward(device, &scales);
                let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_gate);
                let gate =
                    Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_gate, &out));
                let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_up);
                let up =
                    Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_up, &out));

                // The gated product of a tile, its rows scaled across both clusters.
                let (codes, scales) = {
                    let product = SwiGlu.forward(device, (&gate, &up));
                    let max = Magnitude::<Intermediate<C>, SliceMax<C, R>>::new()
                        .forward(device, &product);
                    let max = Spread::<TileMax<C, R>>::new().forward(device, &max);
                    let max = Max::<Intermediate<C>, ClusterMax<C, R>>::new().forward(device, &max);
                    let peer =
                        Contramap::<ClusterMax<C, R>, ClusterSwap>::new().forward(device, &max);
                    let max =
                        Max::<Intermediate<C>, TileScales<R>>::new().forward(device, (&max, &peer));
                    let scales = Scale::<Fp8Channel, TileScales<R>>::new().forward(device, &max);
                    let everywhere = Spread::<SliceScales<R>>::new().forward(device, &scales);
                    let factors = Fill::<RowFactors<ClInter<C>, InterOutS<C, R>, R>>::new()
                        .forward(device, &everywhere);
                    let codes = Encode::<Fp8Channel, InterCodes<C, R>>::new()
                        .forward(device, (&product, &factors));
                    (codes, scales)
                };

                // # Down projection
                let scales = Spread::<StoredScales>::new().forward(device, &scales);
                let codes_hbm = Move::<InterCodesHbm<C>>::new()
                    .forward(device, (InterCodesHbm::<C>::new(), t, &codes));
                let scales_hbm =
                    Move::<RowScalesHbm>::new().forward(device, (RowScalesHbm::new(), t, &scales));
                let codes = Move::<DownRows<C>>::new().forward(device, (&codes_hbm, t));
                let scales = Move::<DownScales>::new().forward(device, (&scales_hbm, t));
                ahead = if l + 1 < DEPTH {
                    (
                        Move::<QWeightDm>::new().forward(device, (&weights.query.0, l + 1)),
                        Move::<KvWeightDm>::new().forward(device, (&weights.key.0, l + 1)),
                        Move::<KvWeightDm>::new().forward(device, (&weights.value.0, l + 1)),
                    )
                } else {
                    (
                        QWeightDm::unwritten(),
                        KvWeightDm::unwritten(),
                        KvWeightDm::unwritten(),
                    )
                };
                let rows = Fill::<DownTrf<C>>::new().forward(device, &codes);
                let by =
                    Fill::<RowFactors<ClDown, OutHiddenS<R>, R>>::new().forward(device, &scales);
                let out = Fill::<OOutFactors<R>>::new().forward(device, &w_down);
                let down =
                    Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
                let x =
                    Residual::<OutHidden<R>, Sub>::default().forward(device, (&residual, &down));
                x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, t, &x));
            }
            x_hbm
        } else if rows <= Capacity::SIZE - Rows128::SIZE {
            // # Tiles of 128 rows
            use map::{pair, wide::*};
            // The gated product of a tile, its rows scaled across both clusters.
            let gated = |device: &mut Device,
                         gate: &InterOut<C, R>,
                         up: &InterOut<C, R>|
             -> (InterCodes<C, R>, TileScales<R>) {
                let product = SwiGlu.forward(device, (gate, up));
                let max =
                    Magnitude::<Intermediate<C>, SliceMax<C, R>>::new().forward(device, &product);
                let max = Spread::<TileMax<C, R>>::new().forward(device, &max);
                let max = Max::<Intermediate<C>, ClusterMax<C, R>>::new().forward(device, &max);
                let peer = Contramap::<ClusterMax<C, R>, ClusterSwap>::new().forward(device, &max);
                let max =
                    Max::<Intermediate<C>, TileScales<R>>::new().forward(device, (&max, &peer));
                let scales = Scale::<Fp8Channel, TileScales<R>>::new().forward(device, &max);
                let everywhere = Spread::<SliceScales<R>>::new().forward(device, &scales);
                let factors = Fill::<RowFactors<ClInter<C>, InterOutS<C, R>, R>>::new()
                    .forward(device, &everywhere);
                let codes = Encode::<Fp8Channel, InterCodes<C, R>>::new()
                    .forward(device, (&product, &factors));
                (codes, scales)
            };

            let last = rows.div_ceil(R::SIZE) - 1;
            let before = last - 1;
            let mut ahead = (
                Move::<pair::QWeightDm>::new().forward(device, (&weights.query.0, 0)),
                Move::<pair::KvWeightDm>::new().forward(device, (&weights.key.0, 0)),
                Move::<pair::KvWeightDm>::new().forward(device, (&weights.value.0, 0)),
            );
            for l in 0..DEPTH {
                // # Query, key and value heads
                let (w_q, w_k, w_v) = ahead;
                let mut q_hbm = QRowsHbm::new();
                let mut k_hbm = KvRowsHbm::new();
                let mut v_hbm = KvRowsHbm::new();
                let mut middle = pair::MiddleHbm::new();
                let mut codes_hbm = InterCodesHbm::<C>::new();
                let mut scales_hbm = RowScalesHbm::new();

                let gain = Move::<NormGain>::new()
                    .forward(device, (&stack.input_layernorm.weight.tensor, l));
                let (q_gain, k_gain): (pair::QNorm<C>, pair::KNorm<C>) =
                    C::head_gains(device, qkv, l);
                let prepare = |device: &mut Device, t: usize| {
                    let x = Move::<HiddenRows>::new().forward(device, (&x_hbm, t));
                    let x = HiddenNorm::<EPSILON>::new(()).forward(device, (&x, &gain));
                    let x = HiddenCodes::new().forward(device, &x);
                    let codes = Move::<pair::HiddenRoute>::new().forward(device, &x.codes);
                    (codes, x.scales)
                };
                let (codes, scales) = prepare(device, 0);
                let (mut codes_next, mut scales_next) = prepare(device, 1);
                let mut rows = Spread::<pair::HiddenTrf>::new().forward(device, &codes);
                let mut scales = Spread::<pair::Everywhere>::new().forward(device, &scales);

                for t in 0..before {
                    let by_q = Fill::<ByHead<pair::QScaleS>>::new().forward(device, &scales);
                    let out_q = Fill::<pair::QOutFactors>::new().forward(device, &w_q);
                    let by_kv = Fill::<ByHead<pair::KvScaleS>>::new().forward(device, &scales);
                    let out_k = Fill::<pair::KvOutFactors>::new().forward(device, &w_k);
                    let out_v = Fill::<pair::KvOutFactors>::new().forward(device, &w_v);
                    let x = Move::<HiddenRows>::new().forward(device, (&x_hbm, t + 2));
                    let low = Move::<pair::Turn>::new().forward(device, (low, t));
                    let high = Move::<pair::Turn>::new().forward(device, (high, t));
                    let q = Project::<pair::QStore>::new()
                        .forward(device, (&rows, &by_q, &w_q, &out_q));
                    let rows_next = Spread::<pair::HiddenTrf>::new().forward(device, &codes_next);
                    let k = Project::<pair::KvStore>::new()
                        .forward(device, (&rows, &by_kv, &w_k, &out_k));
                    let v = Project::<pair::KvStore>::new()
                        .forward(device, (&rows, &by_kv, &w_v, &out_v));
                    v_hbm = Move::<KvRowsHbm>::new().forward(device, (v_hbm, t, &v));
                    scales = Spread::<pair::Everywhere>::new().forward(device, &scales_next);
                    let x = HiddenNorm::<EPSILON>::new(()).forward(device, (&x, &gain));
                    let x = HiddenCodes::new().forward(device, &x);
                    codes_next = Move::<pair::HiddenRoute>::new().forward(device, &x.codes);
                    let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
                    let q = Rotary::<Head, Head>::new().forward(device, (&q, &low, &high));
                    q_hbm = Move::<QRowsHbm>::new().forward(device, (q_hbm, t, &q));
                    let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
                    let k = Rotary::<Head, Head>::new().forward(device, (&k, &low, &high));
                    k_hbm = Move::<KvRowsHbm>::new().forward(device, (k_hbm, t, &k));
                    (rows, scales_next) = (rows_next, x.scales);
                }
                let by_q = Fill::<ByHead<pair::QScaleS>>::new().forward(device, &scales);
                let out_q = Fill::<pair::QOutFactors>::new().forward(device, &w_q);
                let by_kv = Fill::<ByHead<pair::KvScaleS>>::new().forward(device, &scales);
                let out_k = Fill::<pair::KvOutFactors>::new().forward(device, &w_k);
                let out_v = Fill::<pair::KvOutFactors>::new().forward(device, &w_v);
                let low_before = Move::<pair::Turn>::new().forward(device, (low, before));
                let high_before = Move::<pair::Turn>::new().forward(device, (high, before));
                let q =
                    Project::<pair::QStore>::new().forward(device, (&rows, &by_q, &w_q, &out_q));
                let rows_last = Spread::<pair::HiddenTrf>::new().forward(device, &codes_next);
                let k =
                    Project::<pair::KvStore>::new().forward(device, (&rows, &by_kv, &w_k, &out_k));
                let v =
                    Project::<pair::KvStore>::new().forward(device, (&rows, &by_kv, &w_v, &out_v));
                let scales = Spread::<pair::Everywhere>::new().forward(device, &scales_next);
                v_hbm = Move::<KvRowsHbm>::new().forward(device, (v_hbm, before, &v));
                let low_last = Move::<pair::Turn>::new().forward(device, (low, last));
                let high_last = Move::<pair::Turn>::new().forward(device, (high, last));
                let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
                let q =
                    Rotary::<Head, Head>::new().forward(device, (&q, &low_before, &high_before));
                q_hbm = Move::<QRowsHbm>::new().forward(device, (q_hbm, before, &q));
                let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
                let k =
                    Rotary::<Head, Head>::new().forward(device, (&k, &low_before, &high_before));
                k_hbm = Move::<KvRowsHbm>::new().forward(device, (k_hbm, before, &k));

                let w_o =
                    Move::<pair::OWeightDm>::new().forward(device, (&stack.self_attn.output.0, l));
                let gain = Move::<NormGain>::new()
                    .forward(device, (&stack.post_attention_layernorm.weight.tensor, l));
                let by_q = Fill::<ByHead<pair::QScaleS>>::new().forward(device, &scales);
                let by_kv = Fill::<ByHead<pair::KvScaleS>>::new().forward(device, &scales);
                let rows = rows_last;
                let q =
                    Project::<pair::QStore>::new().forward(device, (&rows, &by_q, &w_q, &out_q));
                let k =
                    Project::<pair::KvStore>::new().forward(device, (&rows, &by_kv, &w_k, &out_k));
                let v =
                    Project::<pair::KvStore>::new().forward(device, (&rows, &by_kv, &w_v, &out_v));
                let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
                let q = Rotary::<Head, Head>::new().forward(device, (&q, &low_last, &high_last));
                let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
                let k = Rotary::<Head, Head>::new().forward(device, (&k, &low_last, &high_last));
                let v_hbm = Move::<KvRowsHbm>::new().forward(device, (v_hbm, last, &v));
                let q_hbm = Move::<QRowsHbm>::new().forward(device, (q_hbm, last, &q));
                let k_hbm = Move::<KvRowsHbm>::new().forward(device, (k_hbm, last, &k));

                // # Attention over the cache
                cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
                let attended = PagedAttn::default()
                    .forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));

                // # Output projection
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

                for t in 0..before {
                    let by = Fill::<ByOut<pair::OutHiddenS>>::new().forward(device, &scales);
                    let out = Fill::<pair::OOutFactors>::new().forward(device, &w_o);
                    let residual = Move::<pair::OutHidden>::new().forward(device, (&x_hbm, t));
                    let a = Move::<AttendedRows>::new().forward(device, (&attended, t + 2));
                    let rows_next = Spread::<pair::AttendedTrf>::new().forward(device, &codes_next);
                    let o =
                        Project::<pair::OutHidden>::new().forward(device, (&rows, &by, &w_o, &out));
                    scales = Spread::<pair::Everywhere>::new().forward(device, &scales_next);
                    let a = AttendedCodes::new().forward(device, &a);
                    codes_next = Move::<pair::AttendedRoute>::new().forward(device, &a.codes);
                    let sum = Residual::<pair::OutHidden, Main>::default()
                        .forward(device, (&residual, &o));
                    middle = Move::<pair::MiddleHbm>::new().forward(device, (middle, t, &sum));
                    (rows, scales_next) = (rows_next, a.scales);
                }
                let m = Move::<HiddenRows>::new().forward(device, (&middle, 0));
                let m_next = Move::<HiddenRows>::new().forward(device, (&middle, 1));
                let residual_before =
                    Move::<pair::OutHidden>::new().forward(device, (&x_hbm, before));
                let residual_last = Move::<pair::OutHidden>::new().forward(device, (&x_hbm, last));
                let prepare = |device: &mut Device, m: &HiddenRows| {
                    let m = HiddenNorm::<EPSILON>::new(()).forward(device, (m, &gain));
                    let m = HiddenCodes::new().forward(device, &m);
                    let codes = Move::<HiddenRoute>::new().forward(device, &m.codes);
                    (codes, m.scales)
                };
                let (inter_codes, inter_scales) = prepare(device, &m);
                let (mut inter_codes_next, mut inter_scales_next) = prepare(device, &m_next);
                let by = Fill::<ByOut<pair::OutHiddenS>>::new().forward(device, &scales);
                let out = Fill::<pair::OOutFactors>::new().forward(device, &w_o);
                let w_gate =
                    Move::<InterWeightDm<C>>::new().forward(device, (&stack.mlp.gate_proj, l));
                let rows_last = Spread::<pair::AttendedTrf>::new().forward(device, &codes_next);
                let o = Project::<pair::OutHidden>::new().forward(device, (&rows, &by, &w_o, &out));
                let scales = Spread::<pair::Everywhere>::new().forward(device, &scales_next);
                let sum = Residual::<pair::OutHidden, Main>::default()
                    .forward(device, (&residual_before, &o));
                middle = Move::<pair::MiddleHbm>::new().forward(device, (middle, before, &sum));
                let by = Fill::<ByOut<pair::OutHiddenS>>::new().forward(device, &scales);
                let rows = rows_last;
                let o = Project::<pair::OutHidden>::new().forward(device, (&rows, &by, &w_o, &out));

                // # Gated feed-forward
                let mut rows = Spread::<HiddenTrf>::new().forward(device, &inter_codes);
                let mut scales = Spread::<Everywhere>::new().forward(device, &inter_scales);
                let sum = Residual::<pair::OutHidden, Main>::default()
                    .forward(device, (&residual_last, &o));
                let middle = Move::<pair::MiddleHbm>::new().forward(device, (middle, last, &sum));
                let w_up = Move::<InterWeightDm<C>>::new().forward(device, (&stack.mlp.up_proj, l));

                for t in 0..before {
                    let by = Fill::<ByHead<InterScalesS<C, R>>>::new().forward(device, &scales);
                    let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_gate);
                    let m = Move::<HiddenRows>::new().forward(device, (&middle, t + 2));
                    let gate = Project::<InterOut<C, R>>::new()
                        .forward(device, (&rows, &by, &w_gate, &out));
                    let rows_next = Spread::<HiddenTrf>::new().forward(device, &inter_codes_next);
                    let m = HiddenNorm::<EPSILON>::new(()).forward(device, (&m, &gain));
                    let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_up);
                    let up =
                        Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_up, &out));
                    scales = Spread::<Everywhere>::new().forward(device, &inter_scales_next);
                    let m = HiddenCodes::new().forward(device, &m);
                    inter_codes_next = Move::<HiddenRoute>::new().forward(device, &m.codes);
                    let (codes, by_tile) = gated(device, &gate, &up);
                    let stored = Spread::<StoredScales>::new().forward(device, &by_tile);
                    codes_hbm =
                        Move::<InterCodesHbm<C>>::new().forward(device, (codes_hbm, t, &codes));
                    scales_hbm =
                        Move::<RowScalesHbm>::new().forward(device, (scales_hbm, t, &stored));
                    (rows, inter_scales_next) = (rows_next, m.scales);
                }
                let w_down =
                    Move::<DownWeightDm<C>>::new().forward(device, (&stack.mlp.down_proj, l));
                let by = Fill::<ByHead<InterScalesS<C, R>>>::new().forward(device, &scales);
                let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_gate);
                let gate =
                    Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_gate, &out));
                let rows_last = Spread::<HiddenTrf>::new().forward(device, &inter_codes_next);
                let scales = Spread::<Everywhere>::new().forward(device, &inter_scales_next);
                let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_up);
                let up =
                    Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_up, &out));
                let (codes, by_tile) = gated(device, &gate, &up);
                let stored = Spread::<StoredScales>::new().forward(device, &by_tile);
                let codes_hbm =
                    Move::<InterCodesHbm<C>>::new().forward(device, (codes_hbm, before, &codes));
                let scales_hbm =
                    Move::<RowScalesHbm>::new().forward(device, (scales_hbm, before, &stored));
                let by = Fill::<ByHead<InterScalesS<C, R>>>::new().forward(device, &scales);
                let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_gate);
                let down_codes = Move::<DownRows<C>>::new().forward(device, (&codes_hbm, 0));
                let mut down_scales = Move::<DownScales>::new().forward(device, (&scales_hbm, 0));
                let rows = rows_last;
                let gate =
                    Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_gate, &out));
                let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_up);
                let up =
                    Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_up, &out));
                let mut down_codes_next =
                    Move::<DownRows<C>>::new().forward(device, (&codes_hbm, 1));
                let (codes, by_tile) = gated(device, &gate, &up);
                let stored = Spread::<StoredScales>::new().forward(device, &by_tile);
                let codes_hbm =
                    Move::<InterCodesHbm<C>>::new().forward(device, (codes_hbm, last, &codes));
                let scales_hbm =
                    Move::<RowScalesHbm>::new().forward(device, (scales_hbm, last, &stored));

                // # Down projection
                let mut rows = Load::<DownTrf<C>>::new().forward(device, &down_codes);
                for t in 0..before {
                    let by = Fill::<ByOut<OutHiddenS<R>>>::new().forward(device, &down_scales);
                    let out = Fill::<OOutFactors<R>>::new().forward(device, &w_down);
                    let residual = Move::<OutHidden<R>>::new().forward(device, (&middle, t));
                    let scales_next =
                        Move::<DownScales>::new().forward(device, (&scales_hbm, t + 1));
                    let down =
                        Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
                    rows = Load::<DownTrf<C>>::new().forward(device, &down_codes_next);
                    let sum = Residual::<OutHidden<R>, Main>::default()
                        .forward(device, (&residual, &down));
                    x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, t, &sum));
                    down_codes_next =
                        Move::<DownRows<C>>::new().forward(device, (&codes_hbm, t + 2));
                    down_scales = scales_next;
                }
                let by = Fill::<ByOut<OutHiddenS<R>>>::new().forward(device, &down_scales);
                let out = Fill::<OOutFactors<R>>::new().forward(device, &w_down);
                let residual_before =
                    Move::<OutHidden<R>>::new().forward(device, (&middle, before));
                let down_scales = Move::<DownScales>::new().forward(device, (&scales_hbm, last));
                let residual_last = Move::<OutHidden<R>>::new().forward(device, (&middle, last));
                ahead = if l + 1 < DEPTH {
                    (
                        Move::<pair::QWeightDm>::new().forward(device, (&weights.query.0, l + 1)),
                        Move::<pair::KvWeightDm>::new().forward(device, (&weights.key.0, l + 1)),
                        Move::<pair::KvWeightDm>::new().forward(device, (&weights.value.0, l + 1)),
                    )
                } else {
                    (
                        pair::QWeightDm::unwritten(),
                        pair::KvWeightDm::unwritten(),
                        pair::KvWeightDm::unwritten(),
                    )
                };
                let down =
                    Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
                let rows = Load::<DownTrf<C>>::new().forward(device, &down_codes_next);
                let sum = Residual::<OutHidden<R>, Main>::default()
                    .forward(device, (&residual_before, &down));
                x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, before, &sum));
                let by = Fill::<ByOut<OutHiddenS<R>>>::new().forward(device, &down_scales);
                let down =
                    Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
                let sum = Residual::<OutHidden<R>, Main>::default()
                    .forward(device, (&residual_last, &down));
                x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, last, &sum));
            }
            x_hbm
        } else {
            // # Eight live tiles
            use map::{pair, wave::*, wide::*};
            const LAST: usize = Tiles::SIZE - 1;
            const BEFORE: usize = LAST - 1;
            // Half `half` of a layer's query weights.
            let query_half = |device: &mut Device, layer: usize, half: usize| -> QWeightHalf {
                let codes = weights.query.0.codes.layer(layer);
                // SAFETY: a pair of query groups, its first one in front.
                let halves = unsafe { (codes.view()).reshape::<Chip, QWeightPairs>() };
                halves
                    .tile::<m![Pick], 1, QWeightPick>(half)
                    .to_dm(&mut device.tdma)
            };
            // A half of a layer's gate or up weight.
            let inter_half = |device: &mut Device,
                              weight: &MlpWeight<C, Layered<DEPTH, Hbm>>,
                              layer: usize,
                              half: usize|
             -> HalfWeight<C> {
                let codes = weight.codes.layer(layer);
                // SAFETY: a slice's outputs are its halves in order.
                let halves = unsafe { (codes.view()).reshape::<Chip, WeightHalves<C>>() };
                halves
                    .tile::<HalfOf<C>, 1, WeightHalf<C>>(half)
                    .to_dm(&mut device.tdma)
            };
            // Wave `wave` of the normed rows, as codes and scales in HBM.
            let coded = |device: &mut Device,
                         mut into: WaveCodes,
                         wave: usize,
                         x: &NormRows|
             -> WaveCodes {
                let x = NormCodes::new().forward(device, x);
                x.codes.view().to_hbm_view(
                    &mut device.tdma,
                    (into.codes.view_mut()).tile::<m![Wave], 1, OneWaveMut>(wave),
                );
                let stored = Spread::<StoredScale>::new().forward(device, &x.scales);
                stored.view().to_hbm_view(
                    &mut device.tdma,
                    (into.scales.view_mut()).tile::<m![Wave], 1, OneWaveScalesMut>(wave),
                );
                into
            };
            // Wave `wave` in place of the staged one, which its register holds by then.
            let stage =
                |device: &mut Device, mut into: Staged, from: &WaveCodes, wave: usize| -> Staged {
                    (from.codes.view())
                        .tile::<m![Wave], 1, OneWave>(wave)
                        .to_dm_view(&mut device.tdma, into.rows.view_mut());
                    (from.scales.view())
                        .tile::<m![Wave], 1, OneWaveScales>(wave)
                        .to_dm_view(&mut device.tdma, into.scales.view_mut());
                    into
                };

            // A register refilled while it is read alternates its halves only in a counted loop.
            let before = rows.div_ceil(R::SIZE) - 2;
            let mut ahead = {
                let staged = Staged::unwritten();
                // SAFETY: a launch's rows are its waves' tiles' in order.
                let waves = unsafe { x_hbm.view().reshape::<Chip, WaveRows>() };
                let x: NormRows = waves
                    .tile::<m![Wave], 1, OneWave>(0)
                    .to_dm(&mut device.tdma);
                let gain = Move::<NormGain>::new()
                    .forward(device, (&stack.input_layernorm.weight.tensor, 0));
                let query = query_half(device, 0, 0);
                let x = Target::<_, NormRows, Direct<Sub>>::new(HiddenNorm::<EPSILON>::new(()))
                    .forward(device, (&x, &gain));
                let codes = coded(device, WaveCodes::new(), 0, &x);
                let staged = stage(device, staged, &codes, 0);
                (codes, staged, query)
            };
            for l in 0..DEPTH {
                // # Query, key and value heads
                // `Main` multiplies one projection while `Sub` norms and turns the heads of the one
                // before: the queries first, whose passes are the longest. A slice of the
                // contraction holds 16 rows of half a key or value head, and the switch gathers 8
                // rows' whole heads.
                let ((q_hbm, k_hbm, v_hbm), w_o) = {
                    let (q_gain, k_gain): (C::HeadGain<QSlices>, C::HeadGain<Whole>) =
                        C::head_gains(device, qkv, l);
                    let gain = Move::<NormGain>::new()
                        .forward(device, (&stack.input_layernorm.weight.tensor, l));
                    let q_scales =
                        Move::<QScales>::new().forward(device, &weights.query.0.scales.layer(l));
                    let k_scales =
                        Move::<KvScales>::new().forward(device, &weights.key.0.scales.layer(l));
                    let v_scales =
                        Move::<KvScales>::new().forward(device, &weights.value.0.scales.layer(l));

                    let query = |device: &mut Device, (sums, by): (&QSums, &ByRow), half: usize| {
                        let out = Fill::<QByOut>::new().forward(device, (&q_scales, half));
                        let q = Descale::<QHalf>::new().forward(device, (sums, by, &out));
                        C::normalize_aside::<_, _, EPSILON>(device, q, &q_gain)
                    };
                    let halves = |device: &mut Device,
                                  (sums, by): (&KvSums, &ByRow),
                                  scales: &KvScales| {
                        let out = Fill::<KvByOut>::new().forward(device, scales);
                        let halves = Descale::<KvHalves>::new().forward(device, (sums, by, &out));
                        Spread::<KvWhole>::new().forward(device, &halves)
                    };
                    // A wave's rotations, for the queries' slices and for the keys'.
                    let turns = |device: &mut Device, wave: usize| {
                        let of = |device: &mut Device, table: &RotHbm<C::Size>| -> (QTurn, KTurn) {
                            // SAFETY: a launch's rows are its waves' tiles' in order.
                            let rows = unsafe { table.view().reshape::<Chip, TurnWaves>() }
                                .tile::<m![Wave], 1, TurnWave>(wave);
                            (
                                rows.clone().to_dm(&mut device.tdma),
                                rows.to_dm(&mut device.tdma),
                            )
                        };
                        let (low_q, low_k) = of(device, low);
                        let (high_q, high_k) = of(device, high);
                        ((low_q, high_q), (low_k, high_k))
                    };
                    let (mut q_hbm, mut k_hbm, mut v_hbm) =
                        (QRowsHbm::new(), KvRowsHbm::new(), KvRowsHbm::new());
                    let store_query = |device: &mut Device,
                                       mut q_hbm: QRowsHbm,
                                       q: &QHalf,
                                       wave: usize,
                                       half: usize| {
                        // SAFETY: a tile's rows are HBM's in order.
                        let rows = unsafe {
                            (q_hbm.view_mut())
                                .tile::<m![Reach], 512, QWaveMut>(wave * 512)
                                .reshape::<Chip, QHalfRows>()
                        };
                        q.view().to_hbm_view(
                            &mut device.tdma,
                            rows.tile::<m![Pick], 1, QHalfRow>(half),
                        );
                        q_hbm
                    };
                    let store =
                        |device: &mut Device, mut hbm: KvRowsHbm, heads: &KvWhole, wave: usize| {
                            // SAFETY: a tile's rows are HBM's in order.
                            let rows = unsafe {
                                (hbm.view_mut())
                                    .tile::<m![Reach], 512, KvWaveMut>(wave * 512)
                                    .reshape::<Chip, KvWaveRows>()
                            };
                            heads.view().to_hbm_view(&mut device.tdma, rows);
                            hbm
                        };

                    let (codes, staged, w_low) = ahead;
                    // SAFETY: a launch's rows are its waves' tiles' in order.
                    let waves = unsafe { x_hbm.view().reshape::<Chip, WaveRows>() };
                    let x: NormRows = waves
                        .tile::<m![Wave], 1, OneWave>(1)
                        .to_dm(&mut device.tdma);
                    let w_high = query_half(device, l, 1);
                    let w_k = Move::<KvWeightHalves>::new()
                        .forward(device, &weights.key.0.codes.layer(l));
                    let w_v = Move::<KvWeightHalves>::new()
                        .forward(device, &weights.value.0.codes.layer(l));
                    let ((low_q, high_q), (low_k, high_k)) = turns(device, 0);

                    // The first wave, beside the second one's norm.
                    let rows = Load::<RowsTrf>::new().forward(device, &staged.rows);
                    let by = Fill::<ByRow>::new().forward(device, &staged.scales);
                    let q_low =
                        Contract::<QSums, Switch<Main>>::new().forward(device, (&rows, &w_low));
                    let x = Target::<_, NormRows, Direct<Sub>>::new(HiddenNorm::<EPSILON>::new(()))
                        .forward(device, (&x, &gain));
                    let q_high =
                        Contract::<QSums, Switch<Main>>::new().forward(device, (&rows, &w_high));
                    let codes = coded(device, codes, 1, &x);
                    let staged = stage(device, staged, &codes, 1);
                    let low = query(device, (&q_low, &by), 0);
                    let k = Contract::<KvSums, Switch<Main>>::new().forward(device, (&rows, &w_k));
                    let low = Target::<Rotary<Head, Head>, QHalf, Direct<Sub>>::default()
                        .forward(device, (&low, &low_q, &high_q));
                    q_hbm = store_query(device, q_hbm, &low, 0, 0);
                    let v = Contract::<KvSums, Switch<Main>>::new().forward(device, (&rows, &w_v));
                    let high = query(device, (&q_high, &by), 1);

                    // The second one, beside the first one's heads.
                    let rows = Load::<RowsTrf>::new().forward(device, &staged.rows);
                    let by_next = Fill::<ByRow>::new().forward(device, &staged.scales);
                    let w_o = Move::<pair::OWeightDm>::new()
                        .forward(device, (&stack.self_attn.output.0, l));
                    let q_low =
                        Contract::<QSums, Switch<Main>>::new().forward(device, (&rows, &w_low));
                    let high = Target::<Rotary<Head, Head>, QHalf, Direct<Sub>>::default()
                        .forward(device, (&high, &low_q, &high_q));
                    q_hbm = store_query(device, q_hbm, &high, 0, 1);
                    let v = halves(device, (&v, &by), &v_scales);
                    v_hbm = store(device, v_hbm, &v, 0);
                    let q_high =
                        Contract::<QSums, Switch<Main>>::new().forward(device, (&rows, &w_high));
                    let k = halves(device, (&k, &by), &k_scales);
                    let k = C::normalize_aside::<_, _, EPSILON>(device, k, &k_gain);
                    let k = Target::<Rotary<Head, Head>, KvWhole, Direct<Sub>>::default()
                        .forward(device, (&k, &low_k, &high_k));
                    k_hbm = store(device, k_hbm, &k, 0);
                    let ((low_q, high_q), (low_k, high_k)) = turns(device, 1);
                    let low = query(device, (&q_low, &by_next), 0);
                    let k = Contract::<KvSums, Switch<Main>>::new().forward(device, (&rows, &w_k));
                    let low = Target::<Rotary<Head, Head>, QHalf, Direct<Sub>>::default()
                        .forward(device, (&low, &low_q, &high_q));
                    q_hbm = store_query(device, q_hbm, &low, 1, 0);
                    let v = Contract::<KvSums, Switch<Main>>::new().forward(device, (&rows, &w_v));
                    let high = query(device, (&q_high, &by_next), 1);
                    let high = Target::<Rotary<Head, Head>, QHalf, Direct<Sub>>::default()
                        .forward(device, (&high, &low_q, &high_q));
                    q_hbm = store_query(device, q_hbm, &high, 1, 1);
                    let k = halves(device, (&k, &by_next), &k_scales);
                    let k = C::normalize_aside::<_, _, EPSILON>(device, k, &k_gain);
                    let k = Target::<Rotary<Head, Head>, KvWhole, Direct<Sub>>::default()
                        .forward(device, (&k, &low_k, &high_k));
                    k_hbm = store(device, k_hbm, &k, 1);
                    // The values last: a vector pass on `Sub` leaves state that corrupts the tags
                    // `Main` logs next, and their switch clears it.
                    let v = halves(device, (&v, &by_next), &v_scales);
                    v_hbm = store(device, v_hbm, &v, 1);
                    ((q_hbm, k_hbm, v_hbm), w_o)
                };
                let gain = Move::<NormGain>::new()
                    .forward(device, (&stack.post_attention_layernorm.weight.tensor, l));

                // # Attention over the cache
                cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
                let attended = PagedAttn::default()
                    .forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));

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
                let gate_low = inter_half(device, &stack.mlp.gate_proj, l, 0);
                for t in 0..before {
                    let by = Fill::<ByOut<pair::OutHiddenS>>::new().forward(device, &scales);
                    let out = Fill::<pair::OOutFactors>::new().forward(device, &w_o);
                    let residual = Move::<pair::OutHidden>::new().forward(device, (&x_hbm, t));
                    let a = Move::<AttendedRows>::new().forward(device, (&attended, t + 2));
                    let rows_next = Spread::<pair::AttendedTrf>::new().forward(device, &codes_next);
                    let o =
                        Project::<pair::OutHidden>::new().forward(device, (&rows, &by, &w_o, &out));
                    scales = Spread::<pair::Everywhere>::new().forward(device, &scales_next);
                    let a = AttendedCodes::new().forward(device, &a);
                    codes_next = Move::<pair::AttendedRoute>::new().forward(device, &a.codes);
                    let sum = Residual::<pair::OutHidden, Main>::default()
                        .forward(device, (&residual, &o));
                    middle = Move::<pair::MiddleHbm>::new().forward(device, (middle, t, &sum));
                    (rows, scales_next) = (rows_next, a.scales);
                }
                let residual_before =
                    Move::<pair::OutHidden>::new().forward(device, (&x_hbm, BEFORE));
                let residual_last = Move::<pair::OutHidden>::new().forward(device, (&x_hbm, LAST));
                // The feed-forward's first wave, beside the last two tiles.
                // SAFETY: a launch's tiles are its waves' tiles in order.
                let waves = unsafe { middle.view().reshape::<Chip, MiddleWaves>() };
                let m: NormRows = waves
                    .tile::<m![Wave], 1, MiddleWave>(0)
                    .to_dm(&mut device.tdma);
                let m = Target::<_, NormRows, Direct<Sub>>::new(HiddenNorm::<EPSILON>::new(()))
                    .forward(device, (&m, &gain));
                let wave_codes = coded(device, WaveCodes::new(), 0, &m);
                // A new buffer: attention takes the pages of the one its heads read.
                let staged = stage(device, Staged::unwritten(), &wave_codes, 0);
                let by = Fill::<ByOut<pair::OutHiddenS>>::new().forward(device, &scales);
                let out = Fill::<pair::OOutFactors>::new().forward(device, &w_o);
                let rows_last = Spread::<pair::AttendedTrf>::new().forward(device, &codes_next);
                let o = Project::<pair::OutHidden>::new().forward(device, (&rows, &by, &w_o, &out));
                let scales = Spread::<pair::Everywhere>::new().forward(device, &scales_next);
                let sum = Residual::<pair::OutHidden, Main>::default()
                    .forward(device, (&residual_before, &o));
                middle = Move::<pair::MiddleHbm>::new().forward(device, (middle, BEFORE, &sum));
                let by = Fill::<ByOut<pair::OutHiddenS>>::new().forward(device, &scales);
                let o = Project::<pair::OutHidden>::new()
                    .forward(device, (&rows_last, &by, &w_o, &out));
                let sum = Residual::<pair::OutHidden, Main>::default()
                    .forward(device, (&residual_last, &o));
                let middle = Move::<pair::MiddleHbm>::new().forward(device, (middle, LAST, &sum));

                // # Gated feed-forward
                // The switch brings each group of slices its weights: the contraction leaves the
                // vector engine free, so `Sub` norms the next wave's rows and gates the last one's
                // while `Main` multiplies. Weights come in halves of a slice's outputs, each behind
                // the contraction before its own.
                let (codes_hbm, scales_hbm, w_down, (codes, mut codes_next), mut scales, staged) = {
                    // The first half of the gate's weight is freed with this stage.
                    let (codes, gate_low) = (wave_codes, gate_low);
                    let value = |device: &mut Device,
                                 values: InterValues<C>,
                                 half: usize,
                                 (sums, by): (&InterSums<C>, &ByRow),
                                 scales: &OutScales<C>| {
                        let out = Fill::<InterByOut<C>>::new().forward(device, (scales, half));
                        Descale::<InterValues<C>>::new()
                            .forward(device, (values, half, (sums, by, &out)))
                    };
                    let store = |device: &mut Device,
                                 (mut codes_hbm, mut scales_hbm): (PartsHbm<C>, RowScalesHbm),
                                 wave: usize,
                                 (gate, up): (InterValues<C>, InterValues<C>)|
                     -> (PartsHbm<C>, RowScalesHbm) {
                        // SAFETY: a slice's halves are its parts in order.
                        let (gate, up): (InParts<C, bf16>, InParts<C, bf16>) =
                            unsafe { (gate.reshape(), up.reshape()) };
                        let product = Target::<SwiGlu, InParts<C, bf16>, Direct<Sub>>::default()
                            .forward(device, (&gate, &up));
                        let max =
                            Magnitude::<_, OutMax<C>, Direct<Sub>>::new().forward(device, &product);
                        let max = Spread::<GroupMax<C>>::new().forward(device, &max);
                        let max = Max::<Intermediate<C>, InterMax<C>, Direct<Sub>>::new()
                            .forward(device, &max);
                        let peer =
                            Contramap::<InterMax<C>, ClusterSwap>::new().forward(device, &max);
                        let max = Max::<Intermediate<C>, WaveMax, Direct<Sub>>::new()
                            .forward(device, (&max, &peer));
                        let scales =
                            Scale::<Fp8Channel, WaveMax, Direct<Sub>>::new().forward(device, &max);
                        let everywhere = Spread::<ScalesDm>::new().forward(device, &scales);
                        let factors = Fill::<InterFactors<C>>::new().forward(device, &everywhere);
                        let codes = Encode::<Fp8Channel, InParts<C, f8e4m3>, Direct<Sub>>::new()
                            .forward(device, (&product, &factors));
                        let stored = Spread::<StoredMax>::new().forward(device, &scales);
                        // SAFETY: a launch's tiles are its waves' tiles in order.
                        let (codes_place, scales_place) = unsafe {
                            (
                                codes_hbm.view_mut().reshape::<Chip, PartWaves<C>>(),
                                scales_hbm.view_mut().reshape::<Chip, WaveScales>(),
                            )
                        };
                        codes.view().to_hbm_view(
                            &mut device.tdma,
                            codes_place.tile::<m![Wave], 1, PartWaveMut<C>>(wave),
                        );
                        stored.view().to_hbm_view(
                            &mut device.tdma,
                            scales_place.tile::<m![Wave], 1, OneWaveScalesMut>(wave),
                        );
                        (codes_hbm, scales_hbm)
                    };

                    let gate_scales = Move::<OutScales<C>>::new()
                        .forward(device, &stack.mlp.gate_proj.scales.layer(l));
                    let up_scales = Move::<OutScales<C>>::new()
                        .forward(device, &stack.mlp.up_proj.scales.layer(l));

                    // A contraction is issued before the passes over the last one's sums: each has
                    // a place.
                    let rows = Load::<RowsTrf>::new().forward(device, &staged.rows);
                    let by = Fill::<ByRow>::new().forward(device, &staged.scales);
                    let gate_high = inter_half(device, &stack.mlp.gate_proj, l, 1);
                    let sums = Contract::<InterSums<C>, Switch<Main>>::new()
                        .forward(device, (&rows, &gate_low));
                    // SAFETY: a launch's tiles are its waves' tiles in order.
                    let waves = unsafe { middle.view().reshape::<Chip, MiddleWaves>() };
                    let x: NormRows = waves
                        .tile::<m![Wave], 1, MiddleWave>(1)
                        .to_dm(&mut device.tdma);
                    let x = Target::<_, NormRows, Direct<Sub>>::new(HiddenNorm::<EPSILON>::new(()))
                        .forward(device, (&x, &gain));
                    let codes = coded(device, codes, 1, &x);
                    let staged = stage(device, staged, &codes, 1);
                    let next = Contract::<InterSums<C>, Switch<Main>>::new()
                        .forward(device, (&rows, &gate_high));
                    let gate = value(
                        device,
                        InterValues::<C>::new(),
                        0,
                        (&sums, &by),
                        &gate_scales,
                    );
                    let up_low = inter_half(device, &stack.mlp.up_proj, l, 0);
                    let sums = Contract::<InterSums<C>, Switch<Main>>::new()
                        .forward(device, (&rows, &up_low));
                    let gate = value(device, gate, 1, (&next, &by), &gate_scales);
                    let up_high = inter_half(device, &stack.mlp.up_proj, l, 1);
                    let next = Contract::<InterSums<C>, Switch<Main>>::new()
                        .forward(device, (&rows, &up_high));
                    let up = value(device, InterValues::<C>::new(), 0, (&sums, &by), &up_scales);

                    let rows = Load::<RowsTrf>::new().forward(device, &staged.rows);
                    let by_next = Fill::<ByRow>::new().forward(device, &staged.scales);
                    let sums = Contract::<InterSums<C>, Switch<Main>>::new()
                        .forward(device, (&rows, &gate_low));
                    let up = value(device, up, 1, (&next, &by), &up_scales);
                    let inter = (PartsHbm::<C>::new(), RowScalesHbm::new());
                    let inter = store(device, inter, 0, (gate, up));
                    let next = Contract::<InterSums<C>, Switch<Main>>::new()
                        .forward(device, (&rows, &gate_high));
                    let gate = value(
                        device,
                        InterValues::<C>::new(),
                        0,
                        (&sums, &by_next),
                        &gate_scales,
                    );
                    let w_down =
                        Move::<DownWeightDm<C>>::new().forward(device, (&stack.mlp.down_proj, l));
                    let down_scales = Move::<DownScales>::new().forward(device, (&inter.1, 0));
                    let down_rows = (
                        Move::<DownRows<C>>::new().forward(device, (&inter.0, 0)),
                        Move::<DownRows<C>>::new().forward(device, (&inter.0, 1)),
                    );
                    let sums = Contract::<InterSums<C>, Switch<Main>>::new()
                        .forward(device, (&rows, &up_low));
                    let gate = value(device, gate, 1, (&next, &by_next), &gate_scales);
                    let next = Contract::<InterSums<C>, Switch<Main>>::new()
                        .forward(device, (&rows, &up_high));
                    let up = value(
                        device,
                        InterValues::<C>::new(),
                        0,
                        (&sums, &by_next),
                        &up_scales,
                    );
                    let up = value(device, up, 1, (&next, &by_next), &up_scales);
                    let (codes_hbm, scales_hbm) = store(device, inter, 1, (gate, up));
                    (
                        codes_hbm,
                        scales_hbm,
                        w_down,
                        down_rows,
                        down_scales,
                        staged,
                    )
                };

                // # Down projection
                let mut rows = Load::<DownTrf<C>>::new().forward(device, &codes);
                for t in 0..BEFORE {
                    let by = Fill::<ByOut<OutHiddenS<R>>>::new().forward(device, &scales);
                    let out = Fill::<OOutFactors<R>>::new().forward(device, &w_down);
                    let residual = Move::<OutHidden<R>>::new().forward(device, (&middle, t));
                    let scales_next =
                        Move::<DownScales>::new().forward(device, (&scales_hbm, t + 1));
                    let down =
                        Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
                    rows = Load::<DownTrf<C>>::new().forward(device, &codes_next);
                    let sum = Residual::<OutHidden<R>, Main>::default()
                        .forward(device, (&residual, &down));
                    x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, t, &sum));
                    codes_next = Move::<DownRows<C>>::new().forward(device, (&codes_hbm, t + 2));
                    scales = scales_next;
                }
                let by = Fill::<ByOut<OutHiddenS<R>>>::new().forward(device, &scales);
                let out = Fill::<OOutFactors<R>>::new().forward(device, &w_down);
                let residual_before =
                    Move::<OutHidden<R>>::new().forward(device, (&middle, BEFORE));
                let scales = Move::<DownScales>::new().forward(device, (&scales_hbm, LAST));
                let residual_last = Move::<OutHidden<R>>::new().forward(device, (&middle, LAST));
                ahead = if l + 1 < DEPTH {
                    // SAFETY: a launch's rows are its waves' tiles' in order.
                    let waves = unsafe { x_hbm.view().reshape::<Chip, WaveRows>() };
                    let x: NormRows = waves
                        .tile::<m![Wave], 1, OneWave>(0)
                        .to_dm(&mut device.tdma);
                    let gain = Move::<NormGain>::new()
                        .forward(device, (&stack.input_layernorm.weight.tensor, l + 1));
                    let query = query_half(device, l + 1, 0);
                    let x = Target::<_, NormRows, Direct<Sub>>::new(HiddenNorm::<EPSILON>::new(()))
                        .forward(device, (&x, &gain));
                    let codes = coded(device, WaveCodes::new(), 0, &x);
                    let staged = stage(device, staged, &codes, 0);
                    (codes, staged, query)
                } else {
                    // What the last layer leaves is never read.
                    (WaveCodes::new(), staged, QWeightHalf::new())
                };
                let down =
                    Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
                let rows = Load::<DownTrf<C>>::new().forward(device, &codes_next);
                let sum = Residual::<OutHidden<R>, Main>::default()
                    .forward(device, (&residual_before, &down));
                x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, BEFORE, &sum));
                let by = Fill::<ByOut<OutHiddenS<R>>>::new().forward(device, &scales);
                let down =
                    Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
                let sum = Residual::<OutHidden<R>, Main>::default()
                    .forward(device, (&residual_last, &down));
                x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, LAST, &sum));
            }
            x_hbm
        }
    }
}
