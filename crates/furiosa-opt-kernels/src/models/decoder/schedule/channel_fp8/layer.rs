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

use super::{Capacity, ClDown, ClInter, ClO, Intermediate, MlpWeight, OWeight, Reach, Spec, Stack};
use crate::Module;
use crate::functional::activation::elementwise::add::add;
use crate::functional::activation::swiglu::swiglu;
use crate::functional::attention::full::paged;
use crate::functional::embedding::gather::Gather;
use crate::functional::embedding::scatter::Scatter;
use crate::functional::linear::fp8::descale::{descale, descale_part};
use crate::functional::linear::scale::{
    encode, magnitude, magnitude_of_parts, quantize, scale_amax,
};
use crate::functional::normalization::norm_parts;
use crate::functional::rotary::rotate;
use crate::models::decoder::Head;
use crate::models::decoder::schedule::serve::{HiddenHbm, Launch, RotHbm};
use crate::modules::rotary::Rotary;
use crate::primitives::contract::Operand;
use crate::primitives::contramap::ClusterSwap;
use crate::primitives::hardware::layout::reduces_only_axis;
use crate::primitives::hardware::ve::Packets;
use crate::primitives::reduce::Slices;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{
    Contract, Reduce, Transport, ZipWith, contract, contramap, reduce, zip_with,
};
use crate::tensor::Chip;
use crate::tensor::cache::Layer as Slot;
use crate::tensor::memory::{Depth, Dram};
use crate::tensor::quantization::Quantization;
use furiosa_opt_std::prelude::*;
use map::*;

mod map;

axes![Rows8 = 8, Rows32 = 32, Rows64 = 64, Rows128 = 128];

/// The output projection's weights, which a layer's attention loads once its last history read is
/// in flight: the scores that follow need no transfer.
struct Guest<'w, C: Spec, const DEPTH: usize> {
    weight: &'w OWeight<C, (Depth<DEPTH>, Dram)>,
    layer: usize,
}

impl<C: Spec, const DEPTH: usize> Module<&mut OWeightDm<C>> for Guest<'_, C, DEPTH> {
    type Output = ();

    #[inline]
    fn forward(&self, device: &mut Device, place: &mut OWeightDm<C>) {
        let codes = Depth::layer(&self.weight.codes, self.layer);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            ((codes.view()), place.codes.view_mut()),
        );
        let scales = Depth::layer(&self.weight.scales, self.layer);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            ((scales.view()), place.scales.view_mut()),
        );
    }
}

/// Runs every layer of a channel-scaled FP8 stack over a launch's live rows.
#[inline]
pub(crate) fn forward<C: Spec, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    stack: &Stack<C, DEPTH, EPSILON>,
    mut x_hbm: HiddenHbm<C::Size>,
    launch: Launch<'_, C::Size>,
) -> HiddenHbm<C::Size>
where
    C::DownRegister<Rows128>: Operand,
{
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
        let mut ahead =
            contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.query, 0));
        for l in 0..DEPTH {
            let w_q = ahead;

            // # Query, key and value heads
            let q_hbm = QRowsHbm::<C>::new();
            let k_hbm = KvRowsHbm::new();
            let v_hbm = KvRowsHbm::new();

            let x = contramap::<HiddenRows<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let residual =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let gain = contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, l),
            );
            let (q_gain, k_gain): (QNorm<C, R>, KNorm<C, R>) = C::head_gains(device, qkv, l);
            let mlp_gain = contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );
            // Not with the query's, behind the last layer's down projection: its rows would
            // wait for them.
            let w_k =
                contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.key, l));
            let w_v =
                contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.value, l));

            let x = norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            let x: HiddenCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &x);
            // One row group spreads quicker by DMA, which moves a flit of it at a time.
            let codes =
                contramap::<HiddenRoute<C, R>, { Transport::Tdma }, (), _>(device, &x.codes);
            let rows =
                contramap::<HiddenTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &codes);
            let scales = contramap::<Everywhere<ClRep, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &x.scales,
            );
            let by_q = contramap::<
                RowFactors<ClRep, QScaleS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_q =
                contramap::<QOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_q);
            let by_kv = contramap::<
                RowFactors<ClRep, KvScaleS<R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_k =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_k);
            let out_v =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_v);
            let q = contract(
                device,
                Contract::<QStore<C, R>>::new(),
                (&rows, &by_q, &w_q, &out_q),
            );
            let k = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_k, &out_k),
            );
            let v = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_v, &out_v),
            );
            let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
            let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
            let q_hbm =
                contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
            let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
            let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
            let k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
            let v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));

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
            let guest = Guest::<C, DEPTH> {
                weight: &stack.self_attn.output,
                layer: l,
            };
            let mut w_o = OWeightDm::<C>::unwritten();
            let mut attended = QRowsHbm::<C>::new();
            PagedAttn::<C>::default().forward(
                device,
                (&q_hbm, &history, work, (&guest, &mut w_o), &mut attended),
            );

            // # Output projection
            let a =
                contramap::<AttendedRows<C, R>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let w_gate = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.gate_proj, l),
            );
            let a: AttendedCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
            let rows = contramap::<AttendedTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &a.codes,
            );
            let scales = contramap::<Everywhere<ClO<C>, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &a.scales,
            );
            let by = contramap::<
                RowFactors<ClO<C>, OutHiddenS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out =
                contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_o);
            let o = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_o, &out),
            );
            let residual = add::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), o.view());

            // # Gated feed-forward
            let m = contramap::<HiddenRows<C, R>, { Transport::Tdma }, (), _>(device, &residual);
            let w_up = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.up_proj, l),
            );
            let w_down = contramap::<DownWeightIn<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.down_proj, l),
            );
            let m =
                norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &m, &mlp_gain);
            let m: HiddenCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &m);
            let rows = contramap::<HiddenTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &m.codes,
            );
            let scales = contramap::<Everywhere<ClRep, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &m.scales,
            );
            let by = contramap::<
                RowFactors<ClRep, InterScalesS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_gate,
            );
            let gate = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_gate, &out),
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_up,
            );
            let up = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_up, &out),
            );

            // The gated product of a tile, its rows scaled across both clusters.
            let (codes, scales) = {
                let product = swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up);
                let max: SliceMax<C, R> =
                    magnitude::<{ Tu::Main }, Intermediate<C>, _, _, _, _, _>(device, &product);
                let max =
                    contramap::<TileMax<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &max);
                let max = max_slices::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max);
                let peer = contramap::<ClusterMax<C, R>, { Transport::Tdma }, ClusterSwap, _>(
                    device, &max,
                );
                let max: TileScales<R> =
                    max_clusters::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max, &peer);
                let scales = scale_amax::<{ Tu::Main }, _, _, _, _>(device, &max);
                let everywhere = contramap::<SliceScales<R>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &scales,
                );
                let factors = contramap::<
                    RowFactors<ClInter<C>, InterOutS<C, R>, R>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, &everywhere);
                let codes = encode::<{ Tu::Main }, { Quantization::Fp8Channel }, _, _, _, _, _, _>(
                    device, &product, &factors,
                );
                (codes, everywhere)
            };

            // # Down projection
            let codes = contramap::<InterRoute<C, R>, { Transport::Tdma }, (), _>(device, &codes);
            let rows =
                contramap::<InterTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &codes);
            ahead = if l + 1 < DEPTH {
                contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&weights.query, l + 1),
                )
            } else {
                QWeightDm::<C>::unwritten()
            };
            let by = contramap::<
                RowFactors<ClInter<C>, DownOutS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<DownOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let part = contract(
                device,
                Contract::<DownPart<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let peer =
                contramap::<DownPart<C, R>, { Transport::Tdma }, ClusterSwap, _>(device, &part);
            let down = add::<{ Tu::Main }, _, _, _, _, _>(device, part.view(), peer.view());
            let down: DownFull<C, R> = joined::<Intermediate<C>, _, _, _, _, _>(down);
            let down = contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, &down);
            let x = add::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), down.view());
            x_hbm =
                contramap::<HiddenHbm<C::Size>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &x));
        }
        x_hbm
    } else if rows <= Rows32::SIZE {
        // # One tile of 32 rows
        type R = Rows32;
        use map::narrow::*;
        let t = 0;
        let mut ahead =
            contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.query, 0));
        for l in 0..DEPTH {
            let w_q = ahead;

            // # Query, key and value heads
            let q_hbm = QRowsHbm::<C>::new();
            let k_hbm = KvRowsHbm::new();
            let v_hbm = KvRowsHbm::new();

            let x = contramap::<HiddenRows<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let residual =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let gain = contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, l),
            );
            let (q_gain, k_gain): (QNorm<C, R>, KNorm<C, R>) = C::head_gains(device, qkv, l);
            let mlp_gain = contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );
            // Not with the query's, behind the last layer's down projection: its rows would
            // wait for them.
            let w_k =
                contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.key, l));
            let w_v =
                contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.value, l));

            let x = norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            let x: HiddenCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &x);
            // More row groups than one spread quicker around the switch than by DMA.
            let rows = contramap::<HiddenTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &x.codes,
            );
            let scales = contramap::<Everywhere<ClRep, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &x.scales,
            );
            let by_q = contramap::<
                RowFactors<ClRep, QScaleS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_q =
                contramap::<QOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_q);
            let by_kv = contramap::<
                RowFactors<ClRep, KvScaleS<R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_k =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_k);
            let out_v =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_v);
            let q = contract(
                device,
                Contract::<QStore<C, R>>::new(),
                (&rows, &by_q, &w_q, &out_q),
            );
            let k = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_k, &out_k),
            );
            let v = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_v, &out_v),
            );
            let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
            let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
            let q_hbm =
                contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
            let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
            let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
            let k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
            let v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));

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
            let guest = Guest::<C, DEPTH> {
                weight: &stack.self_attn.output,
                layer: l,
            };
            let mut w_o = OWeightDm::<C>::unwritten();
            let mut attended = QRowsHbm::<C>::new();
            PagedAttn::<C>::default().forward(
                device,
                (&q_hbm, &history, work, (&guest, &mut w_o), &mut attended),
            );

            // # Output projection
            let a =
                contramap::<AttendedRows<C, R>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let w_gate = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.gate_proj, l),
            );
            let a: AttendedCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
            let rows = contramap::<AttendedTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &a.codes,
            );
            let scales = contramap::<Everywhere<ClO<C>, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &a.scales,
            );
            let by = contramap::<
                RowFactors<ClO<C>, OutHiddenS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out =
                contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_o);
            let o = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_o, &out),
            );
            let residual = add::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), o.view());

            // # Gated feed-forward
            let m = contramap::<HiddenRows<C, R>, { Transport::Tdma }, (), _>(device, &residual);
            let w_up = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.up_proj, l),
            );
            let w_down = contramap::<DownWeightIn<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.down_proj, l),
            );
            let m =
                norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &m, &mlp_gain);
            let m: HiddenCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &m);
            let rows = contramap::<HiddenTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &m.codes,
            );
            let scales = contramap::<Everywhere<ClRep, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &m.scales,
            );
            let by = contramap::<
                RowFactors<ClRep, InterScalesS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_gate,
            );
            let gate = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_gate, &out),
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_up,
            );
            let up = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_up, &out),
            );

            // The gated product of a tile, its rows scaled across both clusters.
            let (codes, scales) = {
                let product = swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up);
                let max: SliceMax<C, R> =
                    magnitude::<{ Tu::Main }, Intermediate<C>, _, _, _, _, _>(device, &product);
                let max =
                    contramap::<TileMax<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &max);
                let max = max_slices::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max);
                let peer = contramap::<ClusterMax<C, R>, { Transport::Tdma }, ClusterSwap, _>(
                    device, &max,
                );
                let max: TileScales<R> =
                    max_clusters::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max, &peer);
                let scales = scale_amax::<{ Tu::Main }, _, _, _, _>(device, &max);
                let everywhere = contramap::<SliceScales<R>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &scales,
                );
                let factors = contramap::<
                    RowFactors<ClInter<C>, InterOutS<C, R>, R>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, &everywhere);
                let codes = encode::<{ Tu::Main }, { Quantization::Fp8Channel }, _, _, _, _, _, _>(
                    device, &product, &factors,
                );
                (codes, everywhere)
            };

            // # Down projection
            let codes = contramap::<InterParts<C, R>, { Transport::Tdma }, (), _>(device, &codes);
            let rows =
                contramap::<InterTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &codes);
            ahead = if l + 1 < DEPTH {
                contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&weights.query, l + 1),
                )
            } else {
                QWeightDm::<C>::unwritten()
            };
            let by = contramap::<
                RowFactors<ClInter<C>, DownOutS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<DownOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let part = contract(
                device,
                Contract::<DownPart<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let peer =
                contramap::<DownPart<C, R>, { Transport::Tdma }, ClusterSwap, _>(device, &part);
            let down = add::<{ Tu::Main }, _, _, _, _, _>(device, part.view(), peer.view());
            let down: DownFull<C, R> = joined::<Intermediate<C>, _, _, _, _, _>(down);
            let down = contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, &down);
            let x = add::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), down.view());
            x_hbm =
                contramap::<HiddenHbm<C::Size>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &x));
        }
        x_hbm
    } else if rows <= Rows64::SIZE {
        // # One tile of 64 rows
        type R = Rows64;
        use map::narrow::*;
        let t = 0;
        let mut ahead =
            contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.query, 0));
        for l in 0..DEPTH {
            let w_q = ahead;

            // # Query, key and value heads
            let q_hbm = QRowsHbm::<C>::new();
            let k_hbm = KvRowsHbm::new();
            let v_hbm = KvRowsHbm::new();

            let x = contramap::<HiddenRows<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let residual =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let gain = contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, l),
            );
            let (q_gain, k_gain): (QNorm<C, R>, KNorm<C, R>) = C::head_gains(device, qkv, l);
            let mlp_gain = contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );
            // Not with the query's, behind the last layer's down projection: its rows would
            // wait for them.
            let w_k =
                contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.key, l));
            let w_v =
                contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.value, l));

            let x = norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            let x: HiddenCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &x);
            // More row groups than one spread quicker around the switch than by DMA.
            let rows = contramap::<HiddenTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &x.codes,
            );
            let scales = contramap::<Everywhere<ClRep, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &x.scales,
            );
            let by_q = contramap::<
                RowFactors<ClRep, QScaleS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_q =
                contramap::<QOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_q);
            let by_kv = contramap::<
                RowFactors<ClRep, KvScaleS<R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_k =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_k);
            let out_v =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_v);
            let q = contract(
                device,
                Contract::<QStore<C, R>>::new(),
                (&rows, &by_q, &w_q, &out_q),
            );
            let k = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_k, &out_k),
            );
            let v = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_v, &out_v),
            );
            let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
            let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
            let q_hbm =
                contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
            let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
            let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
            let k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
            let v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));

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
            let guest = Guest::<C, DEPTH> {
                weight: &stack.self_attn.output,
                layer: l,
            };
            let mut w_o = OWeightDm::<C>::unwritten();
            let mut attended = QRowsHbm::<C>::new();
            PagedAttn::<C>::default().forward(
                device,
                (&q_hbm, &history, work, (&guest, &mut w_o), &mut attended),
            );

            // # Output projection
            let a =
                contramap::<AttendedRows<C, R>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let w_gate = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.gate_proj, l),
            );
            let a: AttendedCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
            let rows = contramap::<AttendedTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &a.codes,
            );
            let scales = contramap::<Everywhere<ClO<C>, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &a.scales,
            );
            let by = contramap::<
                RowFactors<ClO<C>, OutHiddenS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out =
                contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_o);
            let o = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_o, &out),
            );
            let residual = add::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), o.view());

            // # Gated feed-forward
            let m = contramap::<HiddenRows<C, R>, { Transport::Tdma }, (), _>(device, &residual);
            let w_up = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.up_proj, l),
            );
            let w_down = contramap::<DownWeightIn<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.down_proj, l),
            );
            let m =
                norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &m, &mlp_gain);
            let m: HiddenCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &m);
            let rows = contramap::<HiddenTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &m.codes,
            );
            let scales = contramap::<Everywhere<ClRep, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &m.scales,
            );
            let by = contramap::<
                RowFactors<ClRep, InterScalesS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_gate,
            );
            let gate = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_gate, &out),
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_up,
            );
            let up = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_up, &out),
            );

            // The gated product of a tile, its rows scaled across both clusters.
            let (codes, scales) = {
                let product = swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up);
                let max: SliceMax<C, R> =
                    magnitude::<{ Tu::Main }, Intermediate<C>, _, _, _, _, _>(device, &product);
                let max =
                    contramap::<TileMax<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &max);
                let max = max_slices::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max);
                let peer = contramap::<ClusterMax<C, R>, { Transport::Tdma }, ClusterSwap, _>(
                    device, &max,
                );
                let max: TileScales<R> =
                    max_clusters::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max, &peer);
                let scales = scale_amax::<{ Tu::Main }, _, _, _, _>(device, &max);
                let everywhere = contramap::<SliceScales<R>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &scales,
                );
                let factors = contramap::<
                    RowFactors<ClInter<C>, InterOutS<C, R>, R>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, &everywhere);
                let codes = encode::<{ Tu::Main }, { Quantization::Fp8Channel }, _, _, _, _, _, _>(
                    device, &product, &factors,
                );
                (codes, everywhere)
            };

            // # Down projection
            let codes = contramap::<InterParts<C, R>, { Transport::Tdma }, (), _>(device, &codes);
            let rows =
                contramap::<InterTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &codes);
            ahead = if l + 1 < DEPTH {
                contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&weights.query, l + 1),
                )
            } else {
                QWeightDm::<C>::unwritten()
            };
            let by = contramap::<
                RowFactors<ClInter<C>, DownOutS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<DownOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let part = contract(
                device,
                Contract::<DownPart<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let peer =
                contramap::<DownPart<C, R>, { Transport::Tdma }, ClusterSwap, _>(device, &part);
            let down = add::<{ Tu::Main }, _, _, _, _, _>(device, part.view(), peer.view());
            let down: DownFull<C, R> = joined::<Intermediate<C>, _, _, _, _, _>(down);
            let down = contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, &down);
            let x = add::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), down.view());
            x_hbm =
                contramap::<HiddenHbm<C::Size>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &x));
        }
        x_hbm
    } else if rows <= Rows128::SIZE {
        // # One whole tile
        use map::wide::*;

        let t = 0;
        let mut ahead = (
            contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.query, 0)),
            contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.key, 0)),
            contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.value, 0)),
        );
        for l in 0..DEPTH {
            let (w_q, w_k, w_v) = ahead;

            // # Query, key and value heads
            let q_hbm = QRowsHbm::<C>::new();
            let k_hbm = KvRowsHbm::new();
            let v_hbm = KvRowsHbm::new();

            let x = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let residual =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, l),
            );
            let (q_gain, k_gain): (QNorm<C>, KNorm<C>) = C::head_gains(device, qkv, l);

            let x = norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            let x: HiddenCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &x);
            let codes = contramap::<HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &x.codes);
            let w_o = contramap::<OWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.self_attn.output, l),
            );
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );
            let rows =
                contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(device, &codes);
            let scales =
                contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(device, &x.scales);
            let by_q = contramap::<
                RowFactors<ClRep, QScaleS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_q =
                contramap::<QOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_q);
            let by_kv = contramap::<
                RowFactors<ClRep, KvScaleS<R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_k =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_k);
            let out_v =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_v);
            let q = contract(
                device,
                Contract::<QStore<C, R>>::new(),
                (&rows, &by_q, &w_q, &out_q),
            );
            let k = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_k, &out_k),
            );
            let v = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_v, &out_v),
            );
            let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
            let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
            let q_hbm =
                contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
            let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
            let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
            let k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
            let v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended = PagedAttn::<C>::default()
                .forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));

            // # Output projection
            let a =
                contramap::<AttendedRows<C>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let a: AttendedCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
            let codes = contramap::<AttendedRoute<C>, { Transport::Tdma }, (), _>(device, &a.codes);
            let w_gate = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.gate_proj, l),
            );
            let rows =
                contramap::<AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(device, &codes);
            let scales =
                contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(device, &a.scales);
            let by = contramap::<
                RowFactors<ClO<C>, OutHiddenS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out =
                contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_o);
            let o = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_o, &out),
            );
            let residual = add::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), o.view());

            // # Gated feed-forward
            let m = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, &residual);
            let m = norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &m, &gain);
            let m: HiddenCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &m);
            let codes = contramap::<HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &m.codes);
            let w_up = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.up_proj, l),
            );
            let w_down = contramap::<DownWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.down_proj, l),
            );
            let rows =
                contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(device, &codes);
            let scales =
                contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(device, &m.scales);
            let by = contramap::<
                RowFactors<ClRep, InterScalesS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_gate,
            );
            let gate = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_gate, &out),
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_up,
            );
            let up = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_up, &out),
            );

            // The gated product of a tile, its rows scaled across both clusters.
            let (codes, scales) = {
                let product = swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up);
                let max: SliceMax<C, R> =
                    magnitude::<{ Tu::Main }, Intermediate<C>, _, _, _, _, _>(device, &product);
                let max =
                    contramap::<TileMax<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &max);
                let max = max_slices::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max);
                let peer = contramap::<ClusterMax<C, R>, { Transport::Tdma }, ClusterSwap, _>(
                    device, &max,
                );
                let max: TileScales<R> =
                    max_clusters::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max, &peer);
                let scales = scale_amax::<{ Tu::Main }, _, _, _, _>(device, &max);
                let everywhere = contramap::<SliceScales<R>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &scales,
                );
                let factors = contramap::<
                    RowFactors<ClInter<C>, InterOutS<C, R>, R>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, &everywhere);
                let codes = encode::<{ Tu::Main }, { Quantization::Fp8Channel }, _, _, _, _, _, _>(
                    device, &product, &factors,
                );
                (codes, scales)
            };

            // # Down projection
            let scales =
                contramap::<StoredScales, { Transport::Switch(Tu::Sub) }, (), _>(device, &scales);
            let codes_hbm = contramap::<InterCodesHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (InterCodesHbm::<C>::new(), t, &codes),
            );
            let scales_hbm = contramap::<RowScalesHbm, { Transport::Tdma }, (), _>(
                device,
                (RowScalesHbm::new(), t, &scales),
            );
            let codes =
                contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&codes_hbm, t));
            let scales =
                contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&scales_hbm, t));
            ahead = if l + 1 < DEPTH {
                (
                    contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(
                        device,
                        (&weights.query, l + 1),
                    ),
                    contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(
                        device,
                        (&weights.key, l + 1),
                    ),
                    contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(
                        device,
                        (&weights.value, l + 1),
                    ),
                )
            } else {
                (
                    QWeightDm::<C>::unwritten(),
                    KvWeightDm::<C>::unwritten(),
                    KvWeightDm::<C>::unwritten(),
                )
            };
            let rows =
                contramap::<DownTrf<C>, { Transport::Direct(Tu::Sub) }, (), _>(device, &codes);
            let by = contramap::<
                RowFactors<ClDown<C>, OutHiddenS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let x = add::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), down.view());
            x_hbm =
                contramap::<HiddenHbm<C::Size>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &x));
        }
        x_hbm
    } else if rows <= <Capacity>::SIZE - Rows128::SIZE {
        // # Tiles of 128 rows
        use map::pair;
        use map::wide::*;
        // The gated product of a tile, its rows scaled across both clusters.
        let gated = |device: &mut Device,
                     gate: &InterOut<C, R>,
                     up: &InterOut<C, R>|
         -> (InterCodes<C, R>, TileScales<R>) {
            let product = swiglu::<{ Tu::Main }, _, _, _, _, _>(device, gate, up);
            let max: SliceMax<C, R> =
                magnitude::<{ Tu::Main }, Intermediate<C>, _, _, _, _, _>(device, &product);
            let max =
                contramap::<TileMax<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &max);
            let max = max_slices::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max);
            let peer =
                contramap::<ClusterMax<C, R>, { Transport::Tdma }, ClusterSwap, _>(device, &max);
            let max: TileScales<R> =
                max_clusters::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max, &peer);
            let scales = scale_amax::<{ Tu::Main }, _, _, _, _>(device, &max);
            let everywhere =
                contramap::<SliceScales<R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &scales);
            let factors = contramap::<
                RowFactors<ClInter<C>, InterOutS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &everywhere);
            let codes = encode::<{ Tu::Main }, { Quantization::Fp8Channel }, _, _, _, _, _, _>(
                device, &product, &factors,
            );
            (codes, scales)
        };

        let last = rows.div_ceil(R::SIZE) - 1;
        let before = last - 1;
        let mut ahead = (
            contramap::<pair::QWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&weights.query, 0),
            ),
            contramap::<pair::KvWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.key, 0)),
            contramap::<pair::KvWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&weights.value, 0),
            ),
        );
        for l in 0..DEPTH {
            // # Query, key and value heads
            let (w_q, w_k, w_v) = ahead;
            let mut q_hbm = QRowsHbm::<C>::new();
            let mut k_hbm = KvRowsHbm::new();
            let mut v_hbm = KvRowsHbm::new();
            let mut middle = pair::MiddleHbm::<C>::new();
            let mut codes_hbm = InterCodesHbm::<C>::new();
            let mut scales_hbm = RowScalesHbm::new();

            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, l),
            );
            let (q_gain, k_gain): (pair::QNorm<C>, pair::KNorm<C>) = C::head_gains(device, qkv, l);
            let prepare = |device: &mut Device, t: usize| {
                let x = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
                let x =
                    norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
                let x: HiddenCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &x);
                let codes =
                    contramap::<pair::HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &x.codes);
                (codes, x.scales)
            };
            let (codes, scales) = prepare(device, 0);
            let (mut codes_next, mut scales_next) = prepare(device, 1);
            let mut rows = contramap::<pair::HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &codes,
            );
            let mut scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &scales,
            );

            for t in 0..before {
                let by_q =
                    contramap::<ByHead<pair::QScaleS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                let out_q = contramap::<pair::QOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_q,
                );
                let by_kv =
                    contramap::<ByHead<pair::KvScaleS>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                let out_k = contramap::<pair::KvOutFactors, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_k,
                );
                let out_v = contramap::<pair::KvOutFactors, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_v,
                );
                let x =
                    contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, t + 2));
                let low = contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (low, t));
                let high = contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (high, t));
                let q = contract(
                    device,
                    Contract::<pair::QStore<C>>::new(),
                    (&rows, &by_q, &w_q, &out_q),
                );
                let rows_next =
                    contramap::<pair::HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                        device,
                        &codes_next,
                    );
                let k = contract(
                    device,
                    Contract::<pair::KvStore>::new(),
                    (&rows, &by_kv, &w_k, &out_k),
                );
                let v = contract(
                    device,
                    Contract::<pair::KvStore>::new(),
                    (&rows, &by_kv, &w_v, &out_v),
                );
                v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));
                scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                    device,
                    &scales_next,
                );
                let x =
                    norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
                let x: HiddenCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &x);
                codes_next =
                    contramap::<pair::HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &x.codes);
                let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
                let q = rotate::<{ Tu::Main }, _, _, _, _, _, _, _>(device, &q, &low, &high);
                q_hbm =
                    contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
                let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
                let k = rotate::<{ Tu::Main }, _, _, _, _, _, _, _>(device, &k, &low, &high);
                k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
                (rows, scales_next) = (rows_next, x.scales);
            }
            let by_q = contramap::<ByHead<pair::QScaleS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out_q = contramap::<pair::QOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_q,
            );
            let by_kv = contramap::<ByHead<pair::KvScaleS>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out_k = contramap::<pair::KvOutFactors, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_k,
            );
            let out_v = contramap::<pair::KvOutFactors, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_v,
            );
            let low_before =
                contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (low, before));
            let high_before =
                contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (high, before));
            let q = contract(
                device,
                Contract::<pair::QStore<C>>::new(),
                (&rows, &by_q, &w_q, &out_q),
            );
            let rows_last = contramap::<pair::HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &codes_next,
            );
            let k = contract(
                device,
                Contract::<pair::KvStore>::new(),
                (&rows, &by_kv, &w_k, &out_k),
            );
            let v = contract(
                device,
                Contract::<pair::KvStore>::new(),
                (&rows, &by_kv, &w_v, &out_v),
            );
            let scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &scales_next,
            );
            v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, before, &v));
            let low_last = contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (low, last));
            let high_last =
                contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (high, last));
            let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
            let q =
                rotate::<{ Tu::Main }, _, _, _, _, _, _, _>(device, &q, &low_before, &high_before);
            q_hbm =
                contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, before, &q));
            let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
            let k =
                rotate::<{ Tu::Main }, _, _, _, _, _, _, _>(device, &k, &low_before, &high_before);
            k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, before, &k));

            let w_o = contramap::<pair::OWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.self_attn.output, l),
            );
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );
            let by_q = contramap::<ByHead<pair::QScaleS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let by_kv = contramap::<ByHead<pair::KvScaleS>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let rows = rows_last;
            let q = contract(
                device,
                Contract::<pair::QStore<C>>::new(),
                (&rows, &by_q, &w_q, &out_q),
            );
            let k = contract(
                device,
                Contract::<pair::KvStore>::new(),
                (&rows, &by_kv, &w_k, &out_k),
            );
            let v = contract(
                device,
                Contract::<pair::KvStore>::new(),
                (&rows, &by_kv, &w_v, &out_v),
            );
            let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
            let q = rotate::<{ Tu::Main }, _, _, _, _, _, _, _>(device, &q, &low_last, &high_last);
            let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
            let k = rotate::<{ Tu::Main }, _, _, _, _, _, _, _>(device, &k, &low_last, &high_last);
            let v_hbm =
                contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, last, &v));
            let q_hbm =
                contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, last, &q));
            let k_hbm =
                contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, last, &k));

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended = PagedAttn::<C>::default()
                .forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));

            // # Output projection
            let prepare = |device: &mut Device, t: usize| {
                let a = contramap::<AttendedRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&attended, t),
                );
                let a: AttendedCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
                let codes = contramap::<pair::AttendedRoute<C>, { Transport::Tdma }, (), _>(
                    device, &a.codes,
                );
                (codes, a.scales)
            };
            let (codes, scales) = prepare(device, 0);
            let (mut codes_next, mut scales_next) = prepare(device, 1);
            let mut rows = contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &codes,
            );
            let mut scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &scales,
            );

            for t in 0..before {
                let by = contramap::<
                    ByOut<C, pair::OutHiddenS<C>>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, &scales);
                let out = contramap::<pair::OOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_o,
                );
                let residual = contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&x_hbm, t),
                );
                let a = contramap::<AttendedRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&attended, t + 2),
                );
                let rows_next =
                    contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                        device,
                        &codes_next,
                    );
                let o = contract(
                    device,
                    Contract::<pair::OutHidden<C>>::new(),
                    (&rows, &by, &w_o, &out),
                );
                scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                    device,
                    &scales_next,
                );
                let a: AttendedCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
                codes_next = contramap::<pair::AttendedRoute<C>, { Transport::Tdma }, (), _>(
                    device, &a.codes,
                );
                let sum = add::<{ Tu::Main }, _, _, _, _, _>(device, residual.view(), o.view());
                middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (middle, t, &sum),
                );
                (rows, scales_next) = (rows_next, a.scales);
            }
            let m = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&middle, 0));
            let m_next =
                contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&middle, 1));
            let residual_before = contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(
                device,
                (&x_hbm, before),
            );
            let residual_last =
                contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, last));
            let prepare = |device: &mut Device, m: &HiddenRows<C>| {
                let m =
                    norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, m, &gain);
                let m: HiddenCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &m);
                let codes =
                    contramap::<HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &m.codes);
                (codes, m.scales)
            };
            let (inter_codes, inter_scales) = prepare(device, &m);
            let (mut inter_codes_next, mut inter_scales_next) = prepare(device, &m_next);
            let by =
                contramap::<ByOut<C, pair::OutHiddenS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &scales,
                );
            let out = contramap::<pair::OOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_o,
            );
            let w_gate = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.gate_proj, l),
            );
            let rows_last = contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &codes_next,
            );
            let o = contract(
                device,
                Contract::<pair::OutHidden<C>>::new(),
                (&rows, &by, &w_o, &out),
            );
            let scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &scales_next,
            );
            let sum = add::<{ Tu::Main }, _, _, _, _, _>(device, residual_before.view(), o.view());
            middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (middle, before, &sum),
            );
            let by =
                contramap::<ByOut<C, pair::OutHiddenS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &scales,
                );
            let rows = rows_last;
            let o = contract(
                device,
                Contract::<pair::OutHidden<C>>::new(),
                (&rows, &by, &w_o, &out),
            );

            // # Gated feed-forward
            let mut rows = contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &inter_codes,
            );
            let mut scales = contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &inter_scales,
            );
            let sum = add::<{ Tu::Main }, _, _, _, _, _>(device, residual_last.view(), o.view());
            let middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (middle, last, &sum),
            );
            let w_up = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.up_proj, l),
            );

            for t in 0..before {
                let by =
                    contramap::<ByHead<InterScalesS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_gate,
                );
                let m = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&middle, t + 2),
                );
                let gate = contract(
                    device,
                    Contract::<InterOut<C, R>>::new(),
                    (&rows, &by, &w_gate, &out),
                );
                let rows_next = contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device,
                    &inter_codes_next,
                );
                let m =
                    norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &m, &gain);
                let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_up,
                );
                let up = contract(
                    device,
                    Contract::<InterOut<C, R>>::new(),
                    (&rows, &by, &w_up, &out),
                );
                scales = contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                    device,
                    &inter_scales_next,
                );
                let m: HiddenCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &m);
                inter_codes_next =
                    contramap::<HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &m.codes);
                let (codes, by_tile) = gated(device, &gate, &up);
                let stored = contramap::<StoredScales, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &by_tile,
                );
                codes_hbm = contramap::<InterCodesHbm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (codes_hbm, t, &codes),
                );
                scales_hbm = contramap::<RowScalesHbm, { Transport::Tdma }, (), _>(
                    device,
                    (scales_hbm, t, &stored),
                );
                (rows, inter_scales_next) = (rows_next, m.scales);
            }
            let w_down = contramap::<DownWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.down_proj, l),
            );
            let by = contramap::<ByHead<InterScalesS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_gate,
            );
            let gate = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_gate, &out),
            );
            let rows_last = contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &inter_codes_next,
            );
            let scales = contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &inter_scales_next,
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_up,
            );
            let up = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_up, &out),
            );
            let (codes, by_tile) = gated(device, &gate, &up);
            let stored =
                contramap::<StoredScales, { Transport::Switch(Tu::Sub) }, (), _>(device, &by_tile);
            let codes_hbm = contramap::<InterCodesHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (codes_hbm, before, &codes),
            );
            let scales_hbm = contramap::<RowScalesHbm, { Transport::Tdma }, (), _>(
                device,
                (scales_hbm, before, &stored),
            );
            let by = contramap::<ByHead<InterScalesS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_gate,
            );
            let down_codes =
                contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&codes_hbm, 0));
            let mut down_scales =
                contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&scales_hbm, 0));
            let rows = rows_last;
            let gate = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_gate, &out),
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_up,
            );
            let up = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_up, &out),
            );
            let mut down_codes_next =
                contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&codes_hbm, 1));
            let (codes, by_tile) = gated(device, &gate, &up);
            let stored =
                contramap::<StoredScales, { Transport::Switch(Tu::Sub) }, (), _>(device, &by_tile);
            let codes_hbm = contramap::<InterCodesHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (codes_hbm, last, &codes),
            );
            let scales_hbm = contramap::<RowScalesHbm, { Transport::Tdma }, (), _>(
                device,
                (scales_hbm, last, &stored),
            );

            // # Down projection
            let mut rows = contramap::<DownTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(
                device,
                &down_codes,
            );
            for t in 0..before {
                let by =
                    contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device,
                        &down_scales,
                    );
                let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_down,
                );
                let residual =
                    contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, t));
                let scales_next = contramap::<DownScales<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&scales_hbm, t + 1),
                );
                let down = contract(
                    device,
                    Contract::<OutHidden<C, R>>::new(),
                    (&rows, &by, &w_down, &out),
                );
                rows = contramap::<DownTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    &down_codes_next,
                );
                let sum = add::<{ Tu::Main }, _, _, _, _, _>(device, residual.view(), down.view());
                x_hbm = contramap::<HiddenHbm<C::Size>, { Transport::Tdma }, (), _>(
                    device,
                    (x_hbm, t, &sum),
                );
                down_codes_next = contramap::<DownRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&codes_hbm, t + 2),
                );
                down_scales = scales_next;
            }
            let by = contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                &down_scales,
            );
            let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let residual_before =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, before));
            let down_scales =
                contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&scales_hbm, last));
            let residual_last =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, last));
            ahead = if l + 1 < DEPTH {
                (
                    contramap::<pair::QWeightDm<C>, { Transport::Tdma }, (), _>(
                        device,
                        (&weights.query, l + 1),
                    ),
                    contramap::<pair::KvWeightDm<C>, { Transport::Tdma }, (), _>(
                        device,
                        (&weights.key, l + 1),
                    ),
                    contramap::<pair::KvWeightDm<C>, { Transport::Tdma }, (), _>(
                        device,
                        (&weights.value, l + 1),
                    ),
                )
            } else {
                (
                    pair::QWeightDm::<C>::unwritten(),
                    pair::KvWeightDm::<C>::unwritten(),
                    pair::KvWeightDm::<C>::unwritten(),
                )
            };
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let rows = contramap::<DownTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(
                device,
                &down_codes_next,
            );
            let sum =
                add::<{ Tu::Main }, _, _, _, _, _>(device, residual_before.view(), down.view());
            x_hbm = contramap::<HiddenHbm<C::Size>, { Transport::Tdma }, (), _>(
                device,
                (x_hbm, before, &sum),
            );
            let by = contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                &down_scales,
            );
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let sum = add::<{ Tu::Main }, _, _, _, _, _>(device, residual_last.view(), down.view());
            x_hbm = contramap::<HiddenHbm<C::Size>, { Transport::Tdma }, (), _>(
                device,
                (x_hbm, last, &sum),
            );
        }
        x_hbm
    } else {
        // # Eight live tiles
        use map::pair;
        use map::wave::*;
        use map::wide::*;
        const {
            assert!(
                <Capacity>::SIZE == Wave::SIZE * Quarter::SIZE * R::SIZE,
                "a full launch is two waves of four tiles"
            )
        };
        const LAST: usize = Tiles::SIZE - 1;
        const BEFORE: usize = LAST - 1;
        // Half `half` of a layer's query weights.
        let query_half = |device: &mut Device, layer: usize, half: usize| -> QWeightHalf<C> {
            let codes = Depth::layer(&weights.query.codes, layer);
            // SAFETY: a pair of query groups, its first one in front.
            let halves = unsafe { (codes.view()).reshape::<Chip, QWeightPairs<C>>() };
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                halves.tile::<m![Pick], 1, QWeightPick<C>>(half),
            )
        };
        // A half of a layer's gate or up weight.
        let inter_half = |device: &mut Device,
                          weight: &MlpWeight<C, (Depth<DEPTH>, Dram)>,
                          layer: usize,
                          half: usize|
         -> HalfWeight<C> {
            let codes = Depth::layer(&weight.codes, layer);
            let halves = codes.view().relabel::<Chip, WeightHalves<C>>();
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                halves.tile::<HalfOf<C>, 1, WeightHalf<C>>(half),
            )
        };
        // Wave `wave` of the normed rows, as codes and scales in HBM.
        let coded = |device: &mut Device,
                     mut into: WaveCodes<C>,
                     wave: usize,
                     x: &NormRows<C>|
         -> WaveCodes<C> {
            let x: NormCodes<C> = quantize::<{ Tu::Sub }, _, _, _, _, _, _>(device, x);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    x.codes.view(),
                    (into.codes.view_mut()).tile::<m![Wave], 1, OneWaveMut<C>>(wave),
                ),
            );
            let stored =
                contramap::<StoredScale, { Transport::Switch(Tu::Sub) }, (), _>(device, &x.scales);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    stored.view(),
                    (into.scales.view_mut()).tile::<m![Wave], 1, OneWaveScalesMut>(wave),
                ),
            );
            into
        };
        // Wave `wave` in place of the staged one, which its register holds by then.
        let stage = |device: &mut Device,
                     mut into: Staged<C>,
                     from: &WaveCodes<C>,
                     wave: usize|
         -> Staged<C> {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    (from.codes.view()).tile::<m![Wave], 1, OneWave<C>>(wave),
                    into.rows.view_mut(),
                ),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    (from.scales.view()).tile::<m![Wave], 1, OneWaveScales>(wave),
                    into.scales.view_mut(),
                ),
            );
            into
        };

        // A register refilled while it is read alternates its halves only in a counted loop.
        let before = rows.div_ceil(R::SIZE) - 2;
        let mut ahead = {
            let staged = Staged::unwritten();
            // SAFETY: a launch's rows are its waves' tiles' in order.
            let waves = unsafe { x_hbm.view().reshape::<Chip, WaveRows<C>>() };
            let x = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                device,
                waves.tile::<m![Wave], 1, OneWave<C>>(0),
            );
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, 0),
            );
            let query = query_half(device, 0, 0);
            let x = norm_parts::<{ Tu::Sub }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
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
                let (q_gain, k_gain): (C::HeadGain<QSlices<C>>, C::HeadGain<Whole>) =
                    C::head_gains(device, qkv, l);
                let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&stack.input_layernorm.weight.tensor, l),
                );
                let q_scales = contramap::<QScales<C>, { Transport::Tdma }, (), _>(
                    device,
                    &Depth::layer(&weights.query.scales, l),
                );
                let k_scales = contramap::<KvScales, { Transport::Tdma }, (), _>(
                    device,
                    &Depth::layer(&weights.key.scales, l),
                );
                let v_scales = contramap::<KvScales, { Transport::Tdma }, (), _>(
                    device,
                    &Depth::layer(&weights.value.scales, l),
                );

                let query = |device: &mut Device, (sums, by): (&QSums<C>, &ByRow), half: usize| {
                    let out = half_of(device, &q_scales, half);
                    let q: QHalf<C> = descale(device, (sums, by, &out));
                    C::normalize_aside::<_, _, EPSILON>(device, q, &q_gain)
                };
                let halves = |device: &mut Device,
                              (sums, by): (&KvSums, &ByRow),
                              scales: &KvScales| {
                    let out =
                        contramap::<KvByOut, { Transport::Direct(Tu::Sub) }, (), _>(device, scales);
                    let halves: KvHalves = descale(device, (sums, by, &out));
                    contramap::<KvWhole, { Transport::Switch(Tu::Sub) }, (), _>(device, &halves)
                };
                // A wave's rotations, for the queries' slices and for the keys'.
                let turns = |device: &mut Device, wave: usize| {
                    let of = |device: &mut Device, table: &RotHbm| -> (QTurn, KTurn) {
                        // SAFETY: a launch's rows are its waves' tiles' in order.
                        let rows = unsafe { table.view().reshape::<Chip, TurnWaves>() }
                            .tile::<m![Wave], 1, TurnWave>(wave);
                        (
                            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                                device,
                                rows.clone(),
                            ),
                            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                                device, rows,
                            ),
                        )
                    };
                    let (low_q, low_k) = of(device, low);
                    let (high_q, high_k) = of(device, high);
                    ((low_q, high_q), (low_k, high_k))
                };
                let (mut q_hbm, mut k_hbm, mut v_hbm) =
                    (QRowsHbm::<C>::new(), KvRowsHbm::new(), KvRowsHbm::new());
                let store_query = |device: &mut Device,
                                   mut q_hbm: QRowsHbm<C>,
                                   q: &QHalf<C>,
                                   wave: usize,
                                   half: usize| {
                    // SAFETY: a tile's rows are HBM's in order.
                    let rows = unsafe {
                        (q_hbm.view_mut())
                            .tile::<m![{ Symbol<Reach> }], 512, QWaveMut<C>>(wave * 512)
                            .reshape::<Chip, QHalfRows<C>>()
                    };
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (q.view(), rows.tile::<m![Pick], 1, QHalfRow<C>>(half)),
                    );
                    q_hbm
                };
                let store =
                    |device: &mut Device, mut hbm: KvRowsHbm, heads: &KvWhole, wave: usize| {
                        // SAFETY: a tile's rows are HBM's in order.
                        let rows = unsafe {
                            (hbm.view_mut())
                                .tile::<m![{ Symbol<Reach> }], 512, KvWaveMut>(wave * 512)
                                .reshape::<Chip, KvWaveRows>()
                        };
                        contramap::<_, { Transport::Tdma }, (), _>(device, (heads.view(), rows));
                        hbm
                    };

                let (codes, staged, w_low) = ahead;
                // SAFETY: a launch's rows are its waves' tiles' in order.
                let waves = unsafe { x_hbm.view().reshape::<Chip, WaveRows<C>>() };
                let x = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    waves.tile::<m![Wave], 1, OneWave<C>>(1),
                );
                let w_high = query_half(device, l, 1);
                let w_k = contramap::<KvWeightHalves<C>, { Transport::Tdma }, (), _>(
                    device,
                    &Depth::layer(&weights.key.codes, l),
                );
                let w_v = contramap::<KvWeightHalves<C>, { Transport::Tdma }, (), _>(
                    device,
                    &Depth::layer(&weights.value.codes, l),
                );
                let ((low_q, high_q), (low_k, high_k)) = turns(device, 0);

                // The first wave, beside the second one's norm.
                let rows = contramap::<RowsTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    staged.rows.view(),
                );
                let by = contramap::<ByRow, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    &staged.scales,
                );
                let q_low = contract(
                    device,
                    Contract::<QSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_low),
                );
                let x =
                    norm_parts::<{ Tu::Sub }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
                let q_high = contract(
                    device,
                    Contract::<QSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_high),
                );
                let codes = coded(device, codes, 1, &x);
                let staged = stage(device, staged, &codes, 1);
                let low = query(device, (&q_low, &by), 0);
                let k = contract(
                    device,
                    Contract::<KvSums, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_k),
                );
                let low = rotate::<{ Tu::Sub }, _, _, _, _, _, _, _>(device, &low, &low_q, &high_q);
                q_hbm = store_query(device, q_hbm, &low, 0, 0);
                let v = contract(
                    device,
                    Contract::<KvSums, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_v),
                );
                let high = query(device, (&q_high, &by), 1);

                // The second one, beside the first one's heads.
                let rows = contramap::<RowsTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    staged.rows.view(),
                );
                let by_next = contramap::<ByRow, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    &staged.scales,
                );
                let w_o = contramap::<pair::OWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&stack.self_attn.output, l),
                );
                let q_low = contract(
                    device,
                    Contract::<QSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_low),
                );
                let high =
                    rotate::<{ Tu::Sub }, _, _, _, _, _, _, _>(device, &high, &low_q, &high_q);
                q_hbm = store_query(device, q_hbm, &high, 0, 1);
                let v = halves(device, (&v, &by), &v_scales);
                v_hbm = store(device, v_hbm, &v, 0);
                let q_high = contract(
                    device,
                    Contract::<QSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_high),
                );
                let k = halves(device, (&k, &by), &k_scales);
                let k = C::normalize_aside::<_, _, EPSILON>(device, k, &k_gain);
                let k = rotate::<{ Tu::Sub }, _, _, _, _, _, _, _>(device, &k, &low_k, &high_k);
                k_hbm = store(device, k_hbm, &k, 0);
                let ((low_q, high_q), (low_k, high_k)) = turns(device, 1);
                let low = query(device, (&q_low, &by_next), 0);
                let k = contract(
                    device,
                    Contract::<KvSums, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_k),
                );
                let low = rotate::<{ Tu::Sub }, _, _, _, _, _, _, _>(device, &low, &low_q, &high_q);
                q_hbm = store_query(device, q_hbm, &low, 1, 0);
                let v = contract(
                    device,
                    Contract::<KvSums, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_v),
                );
                let high = query(device, (&q_high, &by_next), 1);
                let high =
                    rotate::<{ Tu::Sub }, _, _, _, _, _, _, _>(device, &high, &low_q, &high_q);
                q_hbm = store_query(device, q_hbm, &high, 1, 1);
                let k = halves(device, (&k, &by_next), &k_scales);
                let k = C::normalize_aside::<_, _, EPSILON>(device, k, &k_gain);
                let k = rotate::<{ Tu::Sub }, _, _, _, _, _, _, _>(device, &k, &low_k, &high_k);
                k_hbm = store(device, k_hbm, &k, 1);
                // The values last: a vector pass on `Sub` leaves state that corrupts the tags
                // `Main` logs next, and their switch clears it.
                let v = halves(device, (&v, &by_next), &v_scales);
                v_hbm = store(device, v_hbm, &v, 1);
                ((q_hbm, k_hbm, v_hbm), w_o)
            };
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended = PagedAttn::<C>::default()
                .forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));

            // # Output projection
            let mut middle = pair::MiddleHbm::<C>::new();
            let prepare = |device: &mut Device, t: usize| {
                let a = contramap::<AttendedRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&attended, t),
                );
                let a: AttendedCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
                let codes = contramap::<pair::AttendedRoute<C>, { Transport::Tdma }, (), _>(
                    device, &a.codes,
                );
                (codes, a.scales)
            };
            let (codes, scales) = prepare(device, 0);
            let (mut codes_next, mut scales_next) = prepare(device, 1);
            let mut rows = contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &codes,
            );
            let mut scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let gate_low = inter_half(device, &stack.mlp.gate_proj, l, 0);
            for t in 0..before {
                let by = contramap::<
                    ByOut<C, pair::OutHiddenS<C>>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, &scales);
                let out = contramap::<pair::OOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_o,
                );
                let residual = contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&x_hbm, t),
                );
                let a = contramap::<AttendedRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&attended, t + 2),
                );
                let rows_next =
                    contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                        device,
                        &codes_next,
                    );
                let o = contract(
                    device,
                    Contract::<pair::OutHidden<C>>::new(),
                    (&rows, &by, &w_o, &out),
                );
                scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                    device,
                    &scales_next,
                );
                let a: AttendedCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
                codes_next = contramap::<pair::AttendedRoute<C>, { Transport::Tdma }, (), _>(
                    device, &a.codes,
                );
                let sum = add::<{ Tu::Main }, _, _, _, _, _>(device, residual.view(), o.view());
                middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (middle, t, &sum),
                );
                (rows, scales_next) = (rows_next, a.scales);
            }
            let residual_before = contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(
                device,
                (&x_hbm, BEFORE),
            );
            let residual_last =
                contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, LAST));
            // The feed-forward's first wave, beside the last two tiles.
            // SAFETY: a launch's tiles are its waves' tiles in order.
            let waves = unsafe { middle.view().reshape::<Chip, MiddleWaves<C>>() };
            let m = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                device,
                waves.tile::<m![Wave], 1, MiddleWave<C>>(0),
            );
            let m = norm_parts::<{ Tu::Sub }, EPSILON, _, _, _, _, _, _, _, _>(device, &m, &gain);
            let wave_codes = coded(device, WaveCodes::new(), 0, &m);
            // A new buffer: attention takes the pages of the one its heads read.
            let staged = stage(device, Staged::unwritten(), &wave_codes, 0);
            let by =
                contramap::<ByOut<C, pair::OutHiddenS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &scales,
                );
            let out = contramap::<pair::OOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_o,
            );
            let rows_last = contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &codes_next,
            );
            let o = contract(
                device,
                Contract::<pair::OutHidden<C>>::new(),
                (&rows, &by, &w_o, &out),
            );
            let scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &scales_next,
            );
            let sum = add::<{ Tu::Main }, _, _, _, _, _>(device, residual_before.view(), o.view());
            middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (middle, BEFORE, &sum),
            );
            let by =
                contramap::<ByOut<C, pair::OutHiddenS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &scales,
                );
            let o = contract(
                device,
                Contract::<pair::OutHidden<C>>::new(),
                (&rows_last, &by, &w_o, &out),
            );
            let sum = add::<{ Tu::Main }, _, _, _, _, _>(device, residual_last.view(), o.view());
            let middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (middle, LAST, &sum),
            );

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
                    let out = half_of(device, scales, half);
                    descale_part(device, values, half, (sums, by, &out))
                };
                let store = |device: &mut Device,
                             (mut codes_hbm, mut scales_hbm): (PartsHbm<C>, RowScalesHbm),
                             wave: usize,
                             (gate, up): (InterValues<C>, InterValues<C>)|
                 -> (PartsHbm<C>, RowScalesHbm) {
                    let (gate, up): (InParts<C, bf16>, InParts<C, bf16>) =
                        (gate.relabel(), up.relabel());
                    let product = swiglu::<{ Tu::Sub }, _, _, _, _, _>(device, &gate, &up);
                    let max: OutMax<C> = magnitude_of_parts(device, &product);
                    let max = contramap::<GroupMax<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                        device, &max,
                    );
                    let max = max_slices::<{ Tu::Sub }, Intermediate<C>, _, _, _, _>(device, &max);
                    let peer =
                        contramap::<InterMax<C>, { Transport::Tdma }, ClusterSwap, _>(device, &max);
                    let max: WaveMax = max_clusters::<{ Tu::Sub }, Intermediate<C>, _, _, _, _>(
                        device, &max, &peer,
                    );
                    let scales = scale_amax::<{ Tu::Sub }, _, _, _, _>(device, &max);
                    let everywhere = contramap::<ScalesDm, { Transport::Switch(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                    let factors = contramap::<InterFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device,
                        &everywhere,
                    );
                    let codes = encode::<{ Tu::Sub }, { Quantization::Fp8Channel }, _, _, _, _, _, _>(
                        device, &product, &factors,
                    );
                    let stored = contramap::<StoredMax, { Transport::Switch(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                    // SAFETY: a launch's tiles are its waves' tiles in order.
                    let (codes_place, scales_place) = (
                        unsafe { codes_hbm.view_mut().reshape::<Chip, PartWaves<C>>() },
                        unsafe { scales_hbm.view_mut().reshape::<Chip, WaveScales>() },
                    );
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            codes.view(),
                            codes_place.tile::<m![Wave], 1, PartWaveMut<C>>(wave),
                        ),
                    );
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            stored.view(),
                            scales_place.tile::<m![Wave], 1, OneWaveScalesMut>(wave),
                        ),
                    );
                    (codes_hbm, scales_hbm)
                };

                let gate_scales = contramap::<OutScales<C>, { Transport::Tdma }, (), _>(
                    device,
                    &Depth::layer(&stack.mlp.gate_proj.scales, l),
                );
                let up_scales = contramap::<OutScales<C>, { Transport::Tdma }, (), _>(
                    device,
                    &Depth::layer(&stack.mlp.up_proj.scales, l),
                );

                // A contraction is issued before the passes over the last one's sums: each has
                // a place.
                let rows = contramap::<RowsTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    staged.rows.view(),
                );
                let by = contramap::<ByRow, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    &staged.scales,
                );
                let gate_high = inter_half(device, &stack.mlp.gate_proj, l, 1);
                let sums = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &gate_low),
                );
                // SAFETY: a launch's tiles are its waves' tiles in order.
                let waves = unsafe { middle.view().reshape::<Chip, MiddleWaves<C>>() };
                let x = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    waves.tile::<m![Wave], 1, MiddleWave<C>>(1),
                );
                let x =
                    norm_parts::<{ Tu::Sub }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
                let codes = coded(device, codes, 1, &x);
                let staged = stage(device, staged, &codes, 1);
                let next = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &gate_high),
                );
                let gate = value(
                    device,
                    InterValues::<C>::new(),
                    0,
                    (&sums, &by),
                    &gate_scales,
                );
                let up_low = inter_half(device, &stack.mlp.up_proj, l, 0);
                let sums = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &up_low),
                );
                let gate = value(device, gate, 1, (&next, &by), &gate_scales);
                let up_high = inter_half(device, &stack.mlp.up_proj, l, 1);
                let next = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &up_high),
                );
                let up = value(device, InterValues::<C>::new(), 0, (&sums, &by), &up_scales);

                let rows = contramap::<RowsTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    staged.rows.view(),
                );
                let by_next = contramap::<ByRow, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    &staged.scales,
                );
                let sums = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &gate_low),
                );
                let up = value(device, up, 1, (&next, &by), &up_scales);
                let inter = (PartsHbm::<C>::new(), RowScalesHbm::new());
                let inter = store(device, inter, 0, (gate, up));
                let next = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &gate_high),
                );
                let gate = value(
                    device,
                    InterValues::<C>::new(),
                    0,
                    (&sums, &by_next),
                    &gate_scales,
                );
                let w_down = contramap::<DownWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&stack.mlp.down_proj, l),
                );
                let down_scales =
                    contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&inter.1, 0));
                let down_rows = (
                    contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&inter.0, 0)),
                    contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&inter.0, 1)),
                );
                let sums = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &up_low),
                );
                let gate = value(device, gate, 1, (&next, &by_next), &gate_scales);
                let next = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &up_high),
                );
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
            let mut rows =
                contramap::<DownTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(device, &codes);
            for t in 0..BEFORE {
                let by =
                    contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_down,
                );
                let residual =
                    contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, t));
                let scales_next = contramap::<DownScales<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&scales_hbm, t + 1),
                );
                let down = contract(
                    device,
                    Contract::<OutHidden<C, R>>::new(),
                    (&rows, &by, &w_down, &out),
                );
                rows = contramap::<DownTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    &codes_next,
                );
                let sum = add::<{ Tu::Main }, _, _, _, _, _>(device, residual.view(), down.view());
                x_hbm = contramap::<HiddenHbm<C::Size>, { Transport::Tdma }, (), _>(
                    device,
                    (x_hbm, t, &sum),
                );
                codes_next = contramap::<DownRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&codes_hbm, t + 2),
                );
                scales = scales_next;
            }
            let by = contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let residual_before =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, BEFORE));
            let scales =
                contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&scales_hbm, LAST));
            let residual_last =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, LAST));
            ahead = if l + 1 < DEPTH {
                // SAFETY: a launch's rows are its waves' tiles' in order.
                let waves = unsafe { x_hbm.view().reshape::<Chip, WaveRows<C>>() };
                let x = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    waves.tile::<m![Wave], 1, OneWave<C>>(0),
                );
                let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&stack.input_layernorm.weight.tensor, l + 1),
                );
                let query = query_half(device, l + 1, 0);
                let x =
                    norm_parts::<{ Tu::Sub }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
                let codes = coded(device, WaveCodes::new(), 0, &x);
                let staged = stage(device, staged, &codes, 0);
                (codes, staged, query)
            } else {
                // What the last layer leaves is never read.
                (WaveCodes::new(), staged, QWeightHalf::<C>::new())
            };
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let rows = contramap::<DownTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(
                device,
                &codes_next,
            );
            let sum =
                add::<{ Tu::Main }, _, _, _, _, _>(device, residual_before.view(), down.view());
            x_hbm = contramap::<HiddenHbm<C::Size>, { Transport::Tdma }, (), _>(
                device,
                (x_hbm, BEFORE, &sum),
            );
            let by = contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let sum = add::<{ Tu::Main }, _, _, _, _, _>(device, residual_last.view(), down.view());
            x_hbm = contramap::<HiddenHbm<C::Size>, { Transport::Tdma }, (), _>(
                device,
                (x_hbm, LAST, &sum),
            );
        }
        x_hbm
    }
}

/// Fills the registers of a wave's rows with half `half` of every slice's scales, `[Half, Rest]`.
fn half_of<Cluster: M, Slice: M, Half: M + 'static, Rest: M>(
    device: &mut Device,
    scales: &DmTensor<f32, Chip, Cluster, Slice, m![{ Half }, { Rest }]>,
    half: usize,
) -> VrfTensor<f32, Chip, ClRep, wave::RowS, m![1, { Rest }]> {
    const {
        assert!(
            Cluster::SIZE == ClRep::SIZE && Slice::SIZE == wave::RowS::SIZE && Half::SIZE == 2,
            "a slice of rows holds the two halves of its scales"
        );
    }
    // SAFETY: as many slices hold the scales as the rows, and each keeps its own.
    let halves = unsafe {
        scales
            .view()
            .reshape::<Chip, ClRep, wave::RowS, m![{ Half }, { Rest }]>()
    }
    .tile::<Half, 1, m![{ Half } = 1 # 2, { Rest }]>(half);
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(device, halves)
}

/// The largest of each row's maxima over the slices that hold parts of `Over`.
fn max_slices<const UNIT: Tu, Over: AxisName, C: M, SrcS: M + 'static, DstS: M + 'static, Rows: M>(
    device: &mut Device,
    maxima: &DmTensor<f32, Chip, C, SrcS, Rows>,
) -> DmTensor<f32, Chip, C, DstS, Rows>
where
    Device: AsMut<TuContext<UNIT>>,
{
    const {
        assert!(
            reduces_only_axis::<Over>(SrcS::CONST, DstS::CONST),
            "slices join over the reduced axis alone"
        );
    }
    reduce(
        device,
        Reduce::<
            { ReduceOp::Max },
            DmTensor<f32, Chip, C, DstS, Rows>,
            Slices<Packets<m![{ Rows } / 8], m![{ Rows } % 8]>>,
            UNIT,
        >::new(),
        maxima.view(),
    )
}

/// The larger of each row's two maxima, a cluster's own and its peer's.
fn max_clusters<
    const UNIT: Tu,
    Over: AxisName,
    SrcC: M + 'static,
    DstC: M + 'static,
    S: M,
    Rows: M,
>(
    device: &mut Device,
    own: &DmTensor<f32, Chip, SrcC, S, Rows>,
    peer: &DmTensor<f32, Chip, SrcC, S, Rows>,
) -> DmTensor<f32, Chip, DstC, S, Rows>
where
    Device: AsMut<TuContext<UNIT>>,
{
    let largest = zip_with(
        device,
        ZipWith::<DmTensor<f32, Chip, SrcC, S, Rows>, Interleave<m![{ Rows } / 8]>, UNIT>::eights(
            |pair, ()| pair.zip_max(),
        ),
        (own.view(), peer.view(), ()),
    );
    joined::<Over, _, _, _, _, _>(largest)
}

/// What each cluster reduced over `Over` with its peer, which is now the same in both.
fn joined<
    Over: AxisName,
    D: MaterializableScalar,
    SrcC: M + 'static,
    DstC: M + 'static,
    S: M,
    E: M,
>(
    reduced: DmTensor<D, Chip, SrcC, S, E>,
) -> DmTensor<D, Chip, DstC, S, E> {
    const {
        assert!(
            reduces_only_axis::<Over>(SrcC::CONST, DstC::CONST),
            "clusters join over the reduced axis alone"
        );
    }
    // SAFETY: both clusters hold the same values.
    unsafe { reduced.reshape() }
}
