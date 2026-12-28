//! A launch of more than 128 rows, in tiles of 128.
//!
//! - Each stage of a layer prepares its first two tiles, loops with the next tile's operand and the
//!   one after it in flight, then drains the last two.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::{ClO, Spec, Stack};
use super::map::*;
use super::whole::tile::*;
use crate::Module;
use crate::models::decoder::catalog::Head;
use crate::models::decoder::launch::{HiddenHbm, Launch};
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::rotary::Rotary;
use crate::ops::primitives::method::Main;

/// A row's factor beside every cluster's outputs, or beside the cluster's own.
type ByHead<S> = RowFactors<ClRep, S, R>;
type ByOut<S> = RowFactors<ClO, S, R>;

pub(super) mod pair;

pub(super) struct Tiled<C, const DEPTH: usize, const EPSILON: usize>(PhantomData<fn() -> C>);

impl<C, const DEPTH: usize, const EPSILON: usize> Tiled<C, DEPTH, EPSILON> {
    pub(super) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<C: Spec, const DEPTH: usize, const EPSILON: usize>
    Module<(
        &Stack<C, DEPTH, EPSILON>,
        HiddenHbm<C::Size>,
        Launch<'_, C::Size>,
    )> for Tiled<C, DEPTH, EPSILON>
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

            let gain =
                Move::<NormGain>::new().forward(device, (&stack.input_layernorm.weight.tensor, l));
            let (q_gain, k_gain): (pair::QNorm<C>, pair::KNorm<C>) = C::head_gains(device, qkv, l);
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
                let q =
                    Project::<pair::QStore>::new().forward(device, (&rows, &by_q, &w_q, &out_q));
                let rows_next = Spread::<pair::HiddenTrf>::new().forward(device, &codes_next);
                let k =
                    Project::<pair::KvStore>::new().forward(device, (&rows, &by_kv, &w_k, &out_k));
                let v =
                    Project::<pair::KvStore>::new().forward(device, (&rows, &by_kv, &w_v, &out_v));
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
            let q = Project::<pair::QStore>::new().forward(device, (&rows, &by_q, &w_q, &out_q));
            let rows_last = Spread::<pair::HiddenTrf>::new().forward(device, &codes_next);
            let k = Project::<pair::KvStore>::new().forward(device, (&rows, &by_kv, &w_k, &out_k));
            let v = Project::<pair::KvStore>::new().forward(device, (&rows, &by_kv, &w_v, &out_v));
            let scales = Spread::<pair::Everywhere>::new().forward(device, &scales_next);
            v_hbm = Move::<KvRowsHbm>::new().forward(device, (v_hbm, before, &v));
            let low_last = Move::<pair::Turn>::new().forward(device, (low, last));
            let high_last = Move::<pair::Turn>::new().forward(device, (high, last));
            let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
            let q = Rotary::<Head, Head>::new().forward(device, (&q, &low_before, &high_before));
            q_hbm = Move::<QRowsHbm>::new().forward(device, (q_hbm, before, &q));
            let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
            let k = Rotary::<Head, Head>::new().forward(device, (&k, &low_before, &high_before));
            k_hbm = Move::<KvRowsHbm>::new().forward(device, (k_hbm, before, &k));

            let w_o =
                Move::<pair::OWeightDm>::new().forward(device, (&stack.self_attn.output.0, l));
            let gain = Move::<NormGain>::new()
                .forward(device, (&stack.post_attention_layernorm.weight.tensor, l));
            let by_q = Fill::<ByHead<pair::QScaleS>>::new().forward(device, &scales);
            let by_kv = Fill::<ByHead<pair::KvScaleS>>::new().forward(device, &scales);
            let rows = rows_last;
            let q = Project::<pair::QStore>::new().forward(device, (&rows, &by_q, &w_q, &out_q));
            let k = Project::<pair::KvStore>::new().forward(device, (&rows, &by_kv, &w_k, &out_k));
            let v = Project::<pair::KvStore>::new().forward(device, (&rows, &by_kv, &w_v, &out_v));
            let q = C::normalize_head::<_, _, EPSILON>(device, q, &q_gain);
            let q = Rotary::<Head, Head>::new().forward(device, (&q, &low_last, &high_last));
            let k = C::normalize_head::<_, _, EPSILON>(device, k, &k_gain);
            let k = Rotary::<Head, Head>::new().forward(device, (&k, &low_last, &high_last));
            let v_hbm = Move::<KvRowsHbm>::new().forward(device, (v_hbm, last, &v));
            let q_hbm = Move::<QRowsHbm>::new().forward(device, (q_hbm, last, &q));
            let k_hbm = Move::<KvRowsHbm>::new().forward(device, (k_hbm, last, &k));

            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended =
                PagedAttn::default().forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));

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
                let o = Project::<pair::OutHidden>::new().forward(device, (&rows, &by, &w_o, &out));
                scales = Spread::<pair::Everywhere>::new().forward(device, &scales_next);
                let a = AttendedCodes::new().forward(device, &a);
                codes_next = Move::<pair::AttendedRoute>::new().forward(device, &a.codes);
                let sum =
                    Residual::<pair::OutHidden, Main>::default().forward(device, (&residual, &o));
                middle = Move::<pair::MiddleHbm>::new().forward(device, (middle, t, &sum));
                (rows, scales_next) = (rows_next, a.scales);
            }
            let m = Move::<HiddenRows>::new().forward(device, (&middle, 0));
            let m_next = Move::<HiddenRows>::new().forward(device, (&middle, 1));
            let residual_before = Move::<pair::OutHidden>::new().forward(device, (&x_hbm, before));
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
            let w_gate = Move::<InterWeightDm<C>>::new().forward(device, (&stack.mlp.gate_proj, l));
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
            let sum =
                Residual::<pair::OutHidden, Main>::default().forward(device, (&residual_last, &o));
            let middle = Move::<pair::MiddleHbm>::new().forward(device, (middle, last, &sum));
            let w_up = Move::<InterWeightDm<C>>::new().forward(device, (&stack.mlp.up_proj, l));

            for t in 0..before {
                let by = Fill::<ByHead<InterScalesS<C, R>>>::new().forward(device, &scales);
                let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_gate);
                let m = Move::<HiddenRows>::new().forward(device, (&middle, t + 2));
                let gate =
                    Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_gate, &out));
                let rows_next = Spread::<HiddenTrf>::new().forward(device, &inter_codes_next);
                let m = HiddenNorm::<EPSILON>::new(()).forward(device, (&m, &gain));
                let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_up);
                let up =
                    Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_up, &out));
                scales = Spread::<Everywhere>::new().forward(device, &inter_scales_next);
                let m = HiddenCodes::new().forward(device, &m);
                inter_codes_next = Move::<HiddenRoute>::new().forward(device, &m.codes);
                let (codes, by_tile, _) = Gated::<C, R>::new().forward(device, (&gate, &up));
                let stored = Spread::<StoredScales>::new().forward(device, &by_tile);
                codes_hbm = Move::<InterCodesHbm<C>>::new().forward(device, (codes_hbm, t, &codes));
                scales_hbm = Move::<RowScalesHbm>::new().forward(device, (scales_hbm, t, &stored));
                (rows, inter_scales_next) = (rows_next, m.scales);
            }
            let w_down = Move::<DownWeightDm<C>>::new().forward(device, (&stack.mlp.down_proj, l));
            let by = Fill::<ByHead<InterScalesS<C, R>>>::new().forward(device, &scales);
            let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_gate);
            let gate =
                Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_gate, &out));
            let rows_last = Spread::<HiddenTrf>::new().forward(device, &inter_codes_next);
            let scales = Spread::<Everywhere>::new().forward(device, &inter_scales_next);
            let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_up);
            let up = Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_up, &out));
            let (codes, by_tile, _) = Gated::<C, R>::new().forward(device, (&gate, &up));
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
            let up = Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_up, &out));
            let mut down_codes_next = Move::<DownRows<C>>::new().forward(device, (&codes_hbm, 1));
            let (codes, by_tile, _) = Gated::<C, R>::new().forward(device, (&gate, &up));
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
                let scales_next = Move::<DownScales>::new().forward(device, (&scales_hbm, t + 1));
                let down =
                    Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
                rows = Load::<DownTrf<C>>::new().forward(device, &down_codes_next);
                let sum =
                    Residual::<OutHidden<R>, Main>::default().forward(device, (&residual, &down));
                x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, t, &sum));
                down_codes_next = Move::<DownRows<C>>::new().forward(device, (&codes_hbm, t + 2));
                down_scales = scales_next;
            }
            let by = Fill::<ByOut<OutHiddenS<R>>>::new().forward(device, &down_scales);
            let out = Fill::<OOutFactors<R>>::new().forward(device, &w_down);
            let residual_before = Move::<OutHidden<R>>::new().forward(device, (&middle, before));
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
            let down = Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
            let rows = Load::<DownTrf<C>>::new().forward(device, &down_codes_next);
            let sum = Residual::<OutHidden<R>, Main>::default()
                .forward(device, (&residual_before, &down));
            x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, before, &sum));
            let by = Fill::<ByOut<OutHiddenS<R>>>::new().forward(device, &down_scales);
            let down = Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
            let sum =
                Residual::<OutHidden<R>, Main>::default().forward(device, (&residual_last, &down));
            x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, last, &sum));
        }
        x_hbm
    }
}
