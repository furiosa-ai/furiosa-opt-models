//! A launch of more than 128 rows, in tiles of 128.
//!
//! - Each stage of a layer prepares its first two tiles, loops with the next tile's operand and the
//!   one after it in flight, then drains the last two.

use furiosa_opt_std::prelude::*;

use super::super::super::{head_gains, normalize_head, projections};
use super::super::{ClO, DEPTH, HiddenHbm, Launch, Stack};
use super::{map::*, whole::tile::*};
use crate::Module;
use crate::models::decoder::attention::Head;
use crate::ops::{index::scatter::Scatter, method::Main, rotary::Rotary};

/// A row's factor beside every cluster's outputs, or beside the cluster's own.
type ByHead<S> = RowFactors<ClRep, S, R>;
type ByOut<S> = RowFactors<ClO, S, R>;
/// The attention stage's tensors: a slice multiplies 64 rows, for all of a head's groups.
mod pair {
    use furiosa_opt_std::prelude::*;

    use super::super::super::{super::HeadGain, ClO, ClQ, Groups, Hidden, KvHeads, QWidth};
    use super::super::{
        map::*,
        whole::tile::{R, Tiles},
    };
    use crate::models::decoder::attention::Head;
    use crate::tensor::parallel::Chip;

    axes![OutPairs = 4];

    /// A tile's half, over half the slices.
    type Half = m![R / 64];
    type Groups8 = m![R % 64 / 8];

    // # Weights, a copy for each half
    pub type QWeightDm = Weight<
        ClQ,
        m![2, KvHeads % 4, Hidden / 128],
        m![Groups, Head, Hidden % 128],
        m![2, KvHeads % 4, Groups, 8],
        m![Head],
    >;
    pub type KvWeightDm = Weight<
        ClQ,
        m![2, KvHeads % 4, Hidden / 128],
        m![Head, Hidden % 128],
        m![2, KvHeads % 4, 32],
        m![Head],
    >;
    pub type OWeightDm = Weight<
        ClO,
        m![2, Hidden % 2048 / 512, QWidth / 128],
        m![Hidden % 512, QWidth % 128],
        m![2, Hidden % 2048 / 128, 8],
        m![Hidden % 128],
    >;

    // # Slices of a projection's output
    pub type QStoreS = m![{ Half }, KvHeads % 4, Groups, { Groups8 }];
    pub type KvStoreS = m![{ Half }, KvHeads % 4, 1 # 4, { Groups8 }];
    pub type OutHiddenS = m![{ Half }, Hidden % 2048 / 128, { Groups8 }];
    pub type QScaleS = m![{ Half }, OutPairs, Groups, { Groups8 }];
    pub type KvScaleS = m![{ Half }, OutPairs, 1 # 4, { Groups8 }];

    // # Outputs, and the factors that scale them
    pub type QStore = Rows<bf16, ClQ, QStoreS, R, m![Head]>;
    pub type KvStore = Rows<bf16, ClQ, KvStoreS, R, m![Head]>;
    pub type OutHidden = Rows<bf16, ClO, OutHiddenS, R, m![Hidden % 128]>;
    pub type QOutFactors = OutFactors<ClRep, QScaleS, m![Head]>;
    pub type KvOutFactors = OutFactors<ClRep, KvScaleS, m![Head]>;
    pub type OOutFactors = OutFactors<ClO, OutHiddenS, m![Hidden % 128]>;
    pub type QNorm = HeadGain<QStoreS>;
    pub type KNorm = HeadGain<KvStoreS>;
    pub type Turn = Rows<bf16, ClRep, m![{ Half }, 16, { Groups8 }], R, m![Head]>;
    /// A tile's scales in every slice.
    pub type Everywhere = RowScales<ClRep, m![{ Half }, 16, { Groups8 }], R>;

    // # The registers of the rows a projection multiplies
    pub type HiddenRoute = Rows<
        f8e4m3,
        ClRep,
        m![{ Half }, R % 64 / 8 % 4, Hidden / 128],
        R,
        m![R % 64 / 32, Hidden % 128],
    >;
    pub type HiddenTrf = RowCodes<
        ClRep,
        m![{ Half }, OutPairs, Hidden / 128],
        R,
        m![R % 64 / 32, Hidden % 128 / 32, R % 64 / 8 % 4, Hidden % 32],
    >;
    pub type AttendedRoute = Rows<
        f8e4m3,
        ClO,
        m![{ Half }, R % 64 / 8 % 4, QWidth / 128],
        R,
        m![R % 64 / 32, QWidth % 128],
    >;
    pub type AttendedTrf = RowCodes<
        ClO,
        m![{ Half }, Hidden % 2048 / 512, QWidth / 128],
        R,
        m![R % 64 / 32, QWidth % 128 / 32, R % 64 / 8 % 4, QWidth % 32],
    >;

    /// The residual stream between attention and the feed-forward.
    pub type MiddleHbm = HbmTensor<bf16, Chip, m![Tiles, Hidden / 128, R / 8, R % 8, Hidden % 128]>;
}

pub struct Tiled;

impl Module<(&Stack<DEPTH>, HiddenHbm, Launch<'_>)> for Tiled {
    type Output = HiddenHbm;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (stack, mut x_hbm, launch): (&Stack<DEPTH>, HiddenHbm, Launch<'_>),
    ) -> HiddenHbm {
        let Launch {
            rows,
            rotation: (low, high),
            mut cache,
            work,
        } = launch;
        let qkv = &stack.self_attn.qkv.projection;
        let weights = projections(qkv);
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
            let mut codes_hbm = InterCodesHbm::new();
            let mut scales_hbm = RowScalesHbm::new();

            let gain =
                Move::<NormGain>::new().forward(device, (&stack.input_layernorm.weight.tensor, l));
            let (q_gain, k_gain): (pair::QNorm, pair::KNorm) = head_gains(device, qkv, l);
            let prepare = |device: &mut Device, t: usize| {
                let x = Move::<HiddenRows>::new().forward(device, (&x_hbm, t));
                let x = HiddenNorm::new(()).forward(device, (&x, &gain));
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
                let x = HiddenNorm::new(()).forward(device, (&x, &gain));
                let x = HiddenCodes::new().forward(device, &x);
                codes_next = Move::<pair::HiddenRoute>::new().forward(device, &x.codes);
                let q = normalize_head(device, q, &q_gain);
                let q = Rotary::<Head, Head>::new().forward(device, (&q, &low, &high));
                q_hbm = Move::<QRowsHbm>::new().forward(device, (q_hbm, t, &q));
                let k = normalize_head(device, k, &k_gain);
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
            let q = normalize_head(device, q, &q_gain);
            let q = Rotary::<Head, Head>::new().forward(device, (&q, &low_before, &high_before));
            q_hbm = Move::<QRowsHbm>::new().forward(device, (q_hbm, before, &q));
            let k = normalize_head(device, k, &k_gain);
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
            let q = normalize_head(device, q, &q_gain);
            let q = Rotary::<Head, Head>::new().forward(device, (&q, &low_last, &high_last));
            let k = normalize_head(device, k, &k_gain);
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
                let m = HiddenNorm::new(()).forward(device, (m, &gain));
                let m = HiddenCodes::new().forward(device, &m);
                let codes = Move::<HiddenRoute>::new().forward(device, &m.codes);
                (codes, m.scales)
            };
            let (inter_codes, inter_scales) = prepare(device, &m);
            let (mut inter_codes_next, mut inter_scales_next) = prepare(device, &m_next);
            let by = Fill::<ByOut<pair::OutHiddenS>>::new().forward(device, &scales);
            let out = Fill::<pair::OOutFactors>::new().forward(device, &w_o);
            let w_gate = Move::<InterWeightDm>::new().forward(device, (&stack.mlp.gate_proj, l));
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
            let w_up = Move::<InterWeightDm>::new().forward(device, (&stack.mlp.up_proj, l));

            for t in 0..before {
                let by = Fill::<ByHead<InterScalesS<R>>>::new().forward(device, &scales);
                let out = Fill::<InterOutFactors<R>>::new().forward(device, &w_gate);
                let m = Move::<HiddenRows>::new().forward(device, (&middle, t + 2));
                let gate =
                    Project::<InterOut<R>>::new().forward(device, (&rows, &by, &w_gate, &out));
                let rows_next = Spread::<HiddenTrf>::new().forward(device, &inter_codes_next);
                let m = HiddenNorm::new(()).forward(device, (&m, &gain));
                let out = Fill::<InterOutFactors<R>>::new().forward(device, &w_up);
                let up = Project::<InterOut<R>>::new().forward(device, (&rows, &by, &w_up, &out));
                scales = Spread::<Everywhere>::new().forward(device, &inter_scales_next);
                let m = HiddenCodes::new().forward(device, &m);
                inter_codes_next = Move::<HiddenRoute>::new().forward(device, &m.codes);
                let (codes, by_tile, _) = Gated::<R>::new().forward(device, (&gate, &up));
                let stored = Spread::<StoredScales>::new().forward(device, &by_tile);
                codes_hbm = Move::<InterCodesHbm>::new().forward(device, (codes_hbm, t, &codes));
                scales_hbm = Move::<RowScalesHbm>::new().forward(device, (scales_hbm, t, &stored));
                (rows, inter_scales_next) = (rows_next, m.scales);
            }
            let w_down = Move::<DownWeightDm>::new().forward(device, (&stack.mlp.down_proj, l));
            let by = Fill::<ByHead<InterScalesS<R>>>::new().forward(device, &scales);
            let out = Fill::<InterOutFactors<R>>::new().forward(device, &w_gate);
            let gate = Project::<InterOut<R>>::new().forward(device, (&rows, &by, &w_gate, &out));
            let rows_last = Spread::<HiddenTrf>::new().forward(device, &inter_codes_next);
            let scales = Spread::<Everywhere>::new().forward(device, &inter_scales_next);
            let out = Fill::<InterOutFactors<R>>::new().forward(device, &w_up);
            let up = Project::<InterOut<R>>::new().forward(device, (&rows, &by, &w_up, &out));
            let (codes, by_tile, _) = Gated::<R>::new().forward(device, (&gate, &up));
            let stored = Spread::<StoredScales>::new().forward(device, &by_tile);
            let codes_hbm =
                Move::<InterCodesHbm>::new().forward(device, (codes_hbm, before, &codes));
            let scales_hbm =
                Move::<RowScalesHbm>::new().forward(device, (scales_hbm, before, &stored));
            let by = Fill::<ByHead<InterScalesS<R>>>::new().forward(device, &scales);
            let out = Fill::<InterOutFactors<R>>::new().forward(device, &w_gate);
            let down_codes = Move::<DownRows>::new().forward(device, (&codes_hbm, 0));
            let mut down_scales = Move::<DownScales>::new().forward(device, (&scales_hbm, 0));
            let rows = rows_last;
            let gate = Project::<InterOut<R>>::new().forward(device, (&rows, &by, &w_gate, &out));
            let out = Fill::<InterOutFactors<R>>::new().forward(device, &w_up);
            let up = Project::<InterOut<R>>::new().forward(device, (&rows, &by, &w_up, &out));
            let mut down_codes_next = Move::<DownRows>::new().forward(device, (&codes_hbm, 1));
            let (codes, by_tile, _) = Gated::<R>::new().forward(device, (&gate, &up));
            let stored = Spread::<StoredScales>::new().forward(device, &by_tile);
            let codes_hbm = Move::<InterCodesHbm>::new().forward(device, (codes_hbm, last, &codes));
            let scales_hbm =
                Move::<RowScalesHbm>::new().forward(device, (scales_hbm, last, &stored));

            // # Down projection
            let mut rows = Fill::<DownTrf>::new().forward(device, &down_codes);
            for t in 0..before {
                let by = Fill::<ByOut<OutHiddenS<R>>>::new().forward(device, &down_scales);
                let out = Fill::<OOutFactors<R>>::new().forward(device, &w_down);
                let residual = Move::<OutHidden<R>>::new().forward(device, (&middle, t));
                let scales_next = Move::<DownScales>::new().forward(device, (&scales_hbm, t + 1));
                let down =
                    Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
                rows = Fill::<DownTrf>::new().forward(device, &down_codes_next);
                let sum =
                    Residual::<OutHidden<R>, Main>::default().forward(device, (&residual, &down));
                x_hbm = Move::<HiddenHbm>::new().forward(device, (x_hbm, t, &sum));
                down_codes_next = Move::<DownRows>::new().forward(device, (&codes_hbm, t + 2));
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
            let rows = Fill::<DownTrf>::new().forward(device, &down_codes_next);
            let sum = Residual::<OutHidden<R>, Main>::default()
                .forward(device, (&residual_before, &down));
            x_hbm = Move::<HiddenHbm>::new().forward(device, (x_hbm, before, &sum));
            let by = Fill::<ByOut<OutHiddenS<R>>>::new().forward(device, &down_scales);
            let down = Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_down, &out));
            let sum =
                Residual::<OutHidden<R>, Main>::default().forward(device, (&residual_last, &down));
            x_hbm = Move::<HiddenHbm>::new().forward(device, (x_hbm, last, &sum));
        }
        x_hbm
    }
}
