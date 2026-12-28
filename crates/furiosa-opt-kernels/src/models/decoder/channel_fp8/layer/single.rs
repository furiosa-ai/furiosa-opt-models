//! A launch of at most one tile of `R` rows, its layers in one straight line: every operand of the
//! tile stays in DM from its producer to its reader.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::{ClInter, ClO, Intermediate, OWeight, Spec, Stack};
use super::{Rows8, map::*};
use crate::Module;
use crate::models::decoder::catalog::Head;
use crate::models::decoder::launch::{HiddenHbm, Launch};
use crate::ops::functional::attention::full::paged;
use crate::ops::functional::embedding::gather::Gather;
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::linear::axis::Sum;
use crate::ops::functional::rotary::Rotary;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::contramap::ClusterSwap;
use crate::ops::primitives::method::Sub;
use crate::tensor::{
    cache::Layer as Slot,
    memory::{Hbm, Layered},
};
use tile::*;

/// What a tile of a slice's 128 features needs beside the shared [`map`](super::map).
mod tile {
    use furiosa_opt_std::prelude::*;

    use super::super::super::{
        ClInter, ClO, Hidden, Inter64th, InterHalf, Intermediate, OS, QWidth, Spec,
    };
    use super::super::map::*;
    use crate::tensor::parallel::Chip;

    pub(super) type NormGain<R> =
        DmTensor<bf16, Chip, ClRep, m![R / 8 # 8, Hidden / 128], m![Hidden % 128]>;
    pub(super) type QNorm<C, R> = <C as Spec>::HeadGain<QStoreS<R>>;
    pub(super) type KNorm<C, R> = <C as Spec>::HeadGain<KvStoreS<R>>;

    // # Rows a projection multiplies
    type HiddenS<R> = m![R / 8 # 8, Hidden / 128];
    type AttendedS<R> = m![R / 8 # 8, QWidth / 128];
    pub(super) type HiddenRows<R> = Rows<bf16, ClRep, HiddenS<R>, R, m![Hidden % 128]>;
    pub(super) type HiddenCodes<R> = Codes<
        Rows<f8e4m3, ClRep, HiddenS<R>, R, m![Hidden % 128]>,
        RowScales<ClRep, m![R / 8 # 8, 32], R>,
    >;
    pub(super) type AttendedRows<R> = Rows<bf16, ClO, AttendedS<R>, R, m![QWidth % 128]>;
    pub(super) type AttendedCodes<R> = Codes<
        Rows<f8e4m3, ClO, AttendedS<R>, R, m![QWidth % 128]>,
        RowScales<ClO, m![R / 8 # 8, 32], R>,
    >;
    /// A tile's scales in every slice of a cluster.
    pub(super) type Everywhere<C, R> = RowScales<C, m![32, R / 8 # 8], R>;

    // # Their registers
    type HiddenGroups = m![OutGroups, Hidden / 128];
    pub(super) type HiddenRoute<R> =
        Rows<f8e4m3, ClRep, HiddenGroups, R, m![Hidden % 128 / 32, R / 8, Hidden % 32]>;
    pub(super) type HiddenTrf<R> =
        RowCodes<ClRep, HiddenGroups, R, m![Hidden % 128 / 32, R / 8, Hidden % 32]>;
    pub(super) type AttendedTrf<R> =
        RowCodes<ClO, OS, R, m![QWidth % 128 / 32, R / 8, QWidth % 32]>;

    // # The down projection, split between the clusters by input
    type DownInS<C> = m![
        Hidden / 512,
        { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter64th<C>> })
    ];
    pub(super) type DownOutS<R> = m![Hidden / 256, R / 8 # 16];
    pub(super) type DownWeightIn<C> = Weight<
        ClInter<C>,
        DownInS<C>,
        m![Hidden % 512, { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })],
        m![Hidden / 256, 16],
        m![Hidden % 256],
    >;
    pub(super) type DownOutFactors<C, R> = OutFactors<ClInter<C>, DownOutS<R>, m![Hidden % 256]>;
    pub(super) type InterRoute<C, R> = Rows<
        f8e4m3,
        ClInter<C>,
        DownInS<C>,
        R,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> }) / 32,
            R / 8,
            { Symbol<Intermediate<C>> } % 32
        ],
    >;
    pub(super) type InterParts<C, R> = Rows<
        f8e4m3,
        ClInter<C>,
        m![
            R / 8 # 8,
            { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter64th<C>> })
        ],
        R,
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })],
    >;
    pub(super) type InterTrf<C, R> = RowCodes<
        ClInter<C>,
        DownInS<C>,
        R,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> }) / 32,
            R / 8,
            { Symbol<Intermediate<C>> } % 32
        ],
    >;
    pub(super) type DownPart<C, R> = Rows<bf16, ClInter<C>, DownOutS<R>, R, m![Hidden % 256]>;
    pub(super) type DownFull<R> = Rows<bf16, ClRep, DownOutS<R>, R, m![Hidden % 256]>;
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

pub(super) struct Single<C, R, const DEPTH: usize, const EPSILON: usize>(
    PhantomData<fn() -> (C, R)>,
);

impl<C, R, const DEPTH: usize, const EPSILON: usize> Single<C, R, DEPTH, EPSILON> {
    pub(super) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<C: Spec, R: AxisName, const DEPTH: usize, const EPSILON: usize>
    Module<(
        &Stack<C, DEPTH, EPSILON>,
        HiddenHbm<C::Size>,
        Launch<'_, C::Size>,
    )> for Single<C, R, DEPTH, EPSILON>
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
        // DMA moves a flit of each row group at a time: one group spreads quicker so, and more
        // spread quicker around the switch.
        let one_group = const { R::SIZE == Rows8::SIZE };
        let Launch {
            rotation: (low, high),
            mut cache,
            work,
            ..
        } = launch;
        let qkv = &stack.self_attn.qkv.projection;
        let weights = C::projections(qkv);
        let t = 0;
        let mut ahead = Move::<QWeightDm>::new().forward(device, (&weights.query.0, 0));
        for l in 0..DEPTH {
            let w_q = ahead;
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
            // Not with the query's, behind the last layer's down projection: its rows would wait
            // for them.
            let w_k = Move::<KvWeightDm>::new().forward(device, (&weights.key.0, l));
            let w_v = Move::<KvWeightDm>::new().forward(device, (&weights.value.0, l));

            let x = HiddenNorm::<EPSILON>::new(()).forward(device, (&x, &gain));
            let x = HiddenCodes::<R>::new().forward(device, &x);
            let rows = if one_group {
                let codes = Move::<HiddenRoute<R>>::new().forward(device, &x.codes);
                Fill::<HiddenTrf<R>>::new().forward(device, &codes)
            } else {
                Spread::<HiddenTrf<R>>::new().forward(device, &x.codes)
            };
            let scales = Spread::<Everywhere<ClRep, R>>::new().forward(device, &x.scales);
            let by_q = Fill::<RowFactors<ClRep, QScaleS<R>, R>>::new().forward(device, &scales);
            let out_q = Fill::<QOutFactors<R>>::new().forward(device, &w_q);
            let by_kv = Fill::<RowFactors<ClRep, KvScaleS<R>, R>>::new().forward(device, &scales);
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

            let a = Move::<AttendedRows<R>>::new().forward(device, (&attended, t));
            let w_gate = Move::<InterWeightDm<C>>::new().forward(device, (&stack.mlp.gate_proj, l));
            let a = AttendedCodes::<R>::new().forward(device, &a);
            let rows = Spread::<AttendedTrf<R>>::new().forward(device, &a.codes);
            let scales = Spread::<Everywhere<ClO, R>>::new().forward(device, &a.scales);
            let by = Fill::<RowFactors<ClO, OutHiddenS<R>, R>>::new().forward(device, &scales);
            let out = Fill::<OOutFactors<R>>::new().forward(device, &w_o);
            let o = Project::<OutHidden<R>>::new().forward(device, (&rows, &by, &w_o, &out));
            let residual =
                Residual::<OutHidden<R>, Sub>::default().forward(device, (&residual, &o));

            let m = Move::<HiddenRows<R>>::new().forward(device, &residual);
            let w_up = Move::<InterWeightDm<C>>::new().forward(device, (&stack.mlp.up_proj, l));
            let w_down = Move::<DownWeightIn<C>>::new().forward(device, (&stack.mlp.down_proj, l));
            let m = HiddenNorm::<EPSILON>::new(()).forward(device, (&m, &mlp_gain));
            let m = HiddenCodes::<R>::new().forward(device, &m);
            let rows = Spread::<HiddenTrf<R>>::new().forward(device, &m.codes);
            let scales = Spread::<Everywhere<ClRep, R>>::new().forward(device, &m.scales);
            let by =
                Fill::<RowFactors<ClRep, InterScalesS<C, R>, R>>::new().forward(device, &scales);
            let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_gate);
            let gate =
                Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_gate, &out));
            let out = Fill::<InterOutFactors<C, R>>::new().forward(device, &w_up);
            let up = Project::<InterOut<C, R>>::new().forward(device, (&rows, &by, &w_up, &out));

            let (codes, _, scales) = Gated::<C, R>::new().forward(device, (&gate, &up));
            let rows = if one_group {
                let codes = Move::<InterRoute<C, R>>::new().forward(device, &codes);
                Fill::<InterTrf<C, R>>::new().forward(device, &codes)
            } else {
                let codes = Move::<InterParts<C, R>>::new().forward(device, &codes);
                Spread::<InterTrf<C, R>>::new().forward(device, &codes)
            };
            ahead = if l + 1 < DEPTH {
                Move::<QWeightDm>::new().forward(device, (&weights.query.0, l + 1))
            } else {
                QWeightDm::unwritten()
            };
            let by = Fill::<RowFactors<ClInter<C>, DownOutS<R>, R>>::new().forward(device, &scales);
            let out = Fill::<DownOutFactors<C, R>>::new().forward(device, &w_down);
            let part =
                Project::<DownPart<C, R>>::new().forward(device, (&rows, &by, &w_down, &out));
            let peer = Contramap::<DownPart<C, R>, ClusterSwap>::new().forward(device, &part);
            let down = Sum::<Intermediate<C>, DownFull<R>>::new().forward(device, (&part, &peer));
            let down = Move::<OutHidden<R>>::new().forward(device, &down);
            let x = Residual::<OutHidden<R>, Sub>::default().forward(device, (&residual, &down));
            x_hbm = Move::<HiddenHbm<C::Size>>::new().forward(device, (x_hbm, t, &x));
        }
        x_hbm
    }
}
