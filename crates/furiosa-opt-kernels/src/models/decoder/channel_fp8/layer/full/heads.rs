//! The query, key and value heads of a full launch.
//!
//! - `Main` multiplies one projection while `Sub` norms and turns the heads of the one before: the
//!   queries first, whose passes are the longest.
//! - A slice of the contraction holds 16 rows of half a key or value head. The switch gathers 8
//!   rows' whole heads.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::super::{ClQ, Groups, Hidden, QWeight, Reach, Spec, Stack};
use super::super::{map::*, tiled::pair::OWeightDm, whole::tile::*};
use super::wave::*;
use crate::Module;
use crate::models::decoder::catalog::{Head, KvHeads};
use crate::models::decoder::launch::{HiddenHbm, RotHbm};
use crate::ops::{
    functional::{
        linear::dot::{Contract, Descale},
        rotary::Rotary,
    },
    primitives::method::{Direct, Main, Sub, Switch, Target},
};
use crate::tensor::{
    memory::{Hbm, Layered},
    parallel::Chip,
};

axes![Pick = 2];

// # Weights: half a query head group's, or halves of key or value heads
type QGroup = m![KvHeads % 4, Groups / 2];
type KvGroup = m![KvHeads % 4, Head / 64];
type QWeightHalf =
    DmTensor<f8e4m3, Chip, ClQ, m![{ QGroup }, Hidden / 128], m![Head, Hidden % 128]>;
type KvWeightDm =
    DmTensor<f8e4m3, Chip, ClQ, m![{ KvGroup }, Hidden / 128], m![Head % 64, Hidden % 128]>;
/// One scale an output in every slice of its group.
type QScales = DmTensor<f32, Chip, ClQ, m![{ QGroup }, 32], m![Groups % 2, Head]>;
type KvScales = DmTensor<f32, Chip, ClQ, m![{ KvGroup }, 32], m![Head % 64]>;

// # A wave's heads: as their contraction leaves them, and as a norm takes keys
type QSlices = m![{ QGroup }, { RowSlices }];
type KvSlices = m![{ KvGroup }, { RowSlices }];
type Whole = m![KvHeads % 4, R % 16 / 8, { RowSlices }];
type SumsOf<S, Out> = DmTensor<f32, Chip, ClQ, S, m![{ Out }, R % 16 / 8, R % 8]>;
type QSums = SumsOf<QSlices, m![Head]>;
type KvSums = SumsOf<KvSlices, m![Head % 64]>;
type QHalf = DmTensor<bf16, Chip, ClQ, QSlices, m![{ Row16 }, Head]>;
type KvHalves = DmTensor<bf16, Chip, ClQ, KvSlices, m![{ Row16 }, Head % 64]>;
type KvWhole = DmTensor<bf16, Chip, ClQ, Whole, m![R % 8, Head]>;
type Turn<S, L> = DmTensor<bf16, Chip, ClRep, S, m![{ L }, Head]>;
type QTurn = Turn<RowS, Row16>;
type KTurn = Turn<m![4, R % 16 / 8, { RowSlices }], m![R % 8]>;

/// The first wave of a layer's rows, and its first weights.
pub(super) struct Ahead {
    codes: WaveCodes,
    staged: Staged,
    query: QWeightHalf,
}

impl Ahead {
    /// What the last layer leaves, never read.
    pub(super) fn unwritten(staged: Staged) -> Self {
        Self {
            codes: WaveCodes::new(),
            staged,
            query: QWeightHalf::new(),
        }
    }
}

/// Half `usize` of a layer's query weights.
struct QueryHalf<const DEPTH: usize>;

impl<const DEPTH: usize> Module<(&QWeight<Layered<DEPTH, Hbm>>, usize, usize)>
    for QueryHalf<DEPTH>
{
    type Output = QWeightHalf;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (weight, layer, half): (&QWeight<Layered<DEPTH, Hbm>>, usize, usize),
    ) -> QWeightHalf {
        let codes = weight.codes.layer(layer);
        // SAFETY: a pair of query groups, its first one in front.
        let halves = unsafe {
            (codes.view()).reshape::<Chip, m![
                { ClQ },
                KvHeads % 4,
                Groups / 2,
                Hidden / 128,
                Pick,
                Head,
                Hidden % 128
            ]>()
        };
        halves
            .tile::<m![Pick], 1, m![
                { ClQ },
                KvHeads % 4,
                Groups / 2,
                Hidden / 128,
                Pick = 1 # Pick,
                Head,
                Hidden % 128
            ]>(half)
            .to_dm(&mut device.tdma)
    }
}

/// Wave `usize` of the rows between layers.
struct Between<C>(PhantomData<fn() -> C>);

impl<C> Between<C> {
    const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<C: Spec> Module<(&HiddenHbm<C::Size>, usize)> for Between<C> {
    type Output = NormRows;

    #[inline]
    fn forward(&self, device: &mut Device, (rows, wave): (&HiddenHbm<C::Size>, usize)) -> NormRows {
        // SAFETY: a launch's rows are its waves' tiles' in order.
        let waves = unsafe { rows.view().reshape::<Chip, m![Wave, Quarter, R, Hidden]>() };
        waves
            .tile::<m![Wave], 1, m![Wave = 1 # Wave, Quarter, R, Hidden]>(wave)
            .to_dm(&mut device.tdma)
    }
}

/// Begins a layer once its first wave of rows is in HBM.
pub(super) struct Begin<C, const DEPTH: usize, const EPSILON: usize>(PhantomData<fn() -> C>);

impl<C, const DEPTH: usize, const EPSILON: usize> Begin<C, DEPTH, EPSILON> {
    pub(super) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<C: Spec, const DEPTH: usize, const EPSILON: usize>
    Module<(
        &Stack<C, DEPTH, EPSILON>,
        usize,
        &HiddenHbm<C::Size>,
        Staged,
    )> for Begin<C, DEPTH, EPSILON>
{
    type Output = Ahead;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (stack, l, rows, staged): (
            &Stack<C, DEPTH, EPSILON>,
            usize,
            &HiddenHbm<C::Size>,
            Staged,
        ),
    ) -> Ahead {
        let x = Between::<C>::new().forward(device, (rows, 0));
        let gain =
            Move::<NormGain>::new().forward(device, (&stack.input_layernorm.weight.tensor, l));
        let query = &C::projections(&stack.self_attn.qkv.projection).query.0;
        let query = QueryHalf::<DEPTH>.forward(device, (query, l, 0));
        let x = Normed::<EPSILON>.forward(device, (&x, &gain));
        let codes = Coded.forward(device, (WaveCodes::new(), 0, &x));
        let staged = Stage.forward(device, (staged, &codes, 0));
        Ahead {
            codes,
            staged,
            query,
        }
    }
}

/// Every row's query, key and value heads, and the output projection's weight, loaded beside them.
pub(super) struct Heads<C, const DEPTH: usize, const EPSILON: usize>(PhantomData<fn() -> C>);

impl<C, const DEPTH: usize, const EPSILON: usize> Heads<C, DEPTH, EPSILON> {
    pub(super) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<C: Spec, const DEPTH: usize, const EPSILON: usize>
    Module<(
        &Stack<C, DEPTH, EPSILON>,
        usize,
        &HiddenHbm<C::Size>,
        (&RotHbm<C::Size>, &RotHbm<C::Size>),
        Ahead,
    )> for Heads<C, DEPTH, EPSILON>
{
    type Output = ((QRowsHbm, KvRowsHbm, KvRowsHbm), OWeightDm);

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (stack, l, rows_hbm, (low, high), ahead): (
            &Stack<C, DEPTH, EPSILON>,
            usize,
            &HiddenHbm<C::Size>,
            (&RotHbm<C::Size>, &RotHbm<C::Size>),
            Ahead,
        ),
    ) -> Self::Output {
        let qkv = &stack.self_attn.qkv.projection;
        let weights = C::projections(qkv);
        let (q_gain, k_gain): (C::HeadGain<QSlices>, C::HeadGain<Whole>) =
            C::head_gains(device, qkv, l);
        let gain =
            Move::<NormGain>::new().forward(device, (&stack.input_layernorm.weight.tensor, l));
        let q_scales = Move::<QScales>::new().forward(device, &weights.query.0.scales.layer(l));
        let k_scales = Move::<KvScales>::new().forward(device, &weights.key.0.scales.layer(l));
        let v_scales = Move::<KvScales>::new().forward(device, &weights.value.0.scales.layer(l));

        let query = |device: &mut Device, (sums, by): (&QSums, &ByRow), half: usize| {
            let out = Fill::<VrfTensor<f32, Chip, ClRep, RowS, m![1, Head]>>::new()
                .forward(device, (&q_scales, half));
            let q = Descale::<QHalf>::new().forward(device, (sums, by, &out));
            C::normalize_aside::<_, _, EPSILON>(device, q, &q_gain)
        };
        let turn_query = |device: &mut Device, q: &QHalf, (low, high): (&QTurn, &QTurn)| {
            Target::<Rotary<Head, Head>, QHalf, Direct<Sub>>::default()
                .forward(device, (q, low, high))
        };
        let halves = |device: &mut Device, (sums, by): (&KvSums, &ByRow), scales: &KvScales| {
            let out = Fill::<VrfTensor<f32, Chip, ClRep, RowS, m![Head % 64]>>::new()
                .forward(device, scales);
            let halves = Descale::<KvHalves>::new().forward(device, (sums, by, &out));
            Spread::<KvWhole>::new().forward(device, &halves)
        };
        let key = |device: &mut Device, sums: (&KvSums, &ByRow), (low, high): (&KTurn, &KTurn)| {
            let k = halves(device, sums, &k_scales);
            let k = C::normalize_aside::<_, _, EPSILON>(device, k, &k_gain);
            Target::<Rotary<Head, Head>, KvWhole, Direct<Sub>>::default()
                .forward(device, (&k, low, high))
        };
        // A wave's rotations, for the queries' slices and for the keys'.
        let turns = |device: &mut Device, wave: usize| {
            let of = |device: &mut Device, table: &RotHbm<C::Size>| -> (QTurn, KTurn) {
                // SAFETY: a launch's rows are its waves' tiles' in order.
                let rows = unsafe { table.view().reshape::<Chip, m![Wave, Quarter, R, Head]>() }
                    .tile::<m![Wave], 1, m![Wave = 1 # Wave, Quarter, R, Head]>(wave);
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
        let store_query =
            |device: &mut Device, mut q_hbm: QRowsHbm, q: &QHalf, wave: usize, half: usize| {
                // SAFETY: a tile's rows are HBM's in order.
                let rows = unsafe {
                    (q_hbm.view_mut())
                        .tile::<m![Reach], 512, m![Reach = 512 #{!} Reach, KvHeads, Groups, Head]>(
                            wave * 512,
                        )
                        .reshape::<Chip, m![
                            Quarter #{!} (Reach / R),
                            R,
                            KvHeads,
                            Groups / 2,
                            Pick,
                            Head
                        ]>()
                };
                q.view().to_hbm_view(
                    &mut device.tdma,
                    rows.tile::<m![Pick], 1, m![
                        Quarter #{!} (Reach / R),
                        R,
                        KvHeads,
                        Groups / 2,
                        Pick = 1 #{!} Pick,
                        Head
                    ]>(half),
                );
                q_hbm
            };
        let store = |device: &mut Device, mut hbm: KvRowsHbm, heads: &KvWhole, wave: usize| {
            // SAFETY: a tile's rows are HBM's in order.
            let rows = unsafe {
                (hbm.view_mut())
                    .tile::<m![Reach], 512, m![Reach = 512 #{!} Reach, KvHeads, Head]>(wave * 512)
                    .reshape::<Chip, m![Quarter #{!} (Reach / R), R, KvHeads, Head]>()
            };
            heads.view().to_hbm_view(&mut device.tdma, rows);
            hbm
        };
        let queries = |device: &mut Device, rows: &RowsTrf, weight: &QWeightHalf| {
            Contract::<QSums, Switch<Main>>::new().forward(device, (rows, weight))
        };
        let pairs = |device: &mut Device, rows: &RowsTrf, weight: &KvWeightDm| {
            Contract::<KvSums, Switch<Main>>::new().forward(device, (rows, weight))
        };

        let Ahead {
            codes,
            staged,
            query: w_low,
        } = ahead;
        let x = Between::<C>::new().forward(device, (rows_hbm, 1));
        let w_high = QueryHalf::<DEPTH>.forward(device, (&weights.query.0, l, 1));
        let w_k = Move::<KvWeightDm>::new().forward(device, &weights.key.0.codes.layer(l));
        let w_v = Move::<KvWeightDm>::new().forward(device, &weights.value.0.codes.layer(l));
        let ((low_q, high_q), (low_k, high_k)) = turns(device, 0);

        // The first wave, beside the second one's norm.
        let (rows, by) = Register.forward(device, &staged);
        let q_low = queries(device, &rows, &w_low);
        let x = Normed::<EPSILON>.forward(device, (&x, &gain));
        let q_high = queries(device, &rows, &w_high);
        let codes = Coded.forward(device, (codes, 1, &x));
        let staged = Stage.forward(device, (staged, &codes, 1));
        let low = query(device, (&q_low, &by), 0);
        let k = pairs(device, &rows, &w_k);
        let low = turn_query(device, &low, (&low_q, &high_q));
        q_hbm = store_query(device, q_hbm, &low, 0, 0);
        let v = pairs(device, &rows, &w_v);
        let high = query(device, (&q_high, &by), 1);

        // The second one, beside the first one's heads.
        let (rows, by_next) = Register.forward(device, &staged);
        let w_o = Move::<OWeightDm>::new().forward(device, (&stack.self_attn.output.0, l));
        let q_low = queries(device, &rows, &w_low);
        let high = turn_query(device, &high, (&low_q, &high_q));
        q_hbm = store_query(device, q_hbm, &high, 0, 1);
        let v = halves(device, (&v, &by), &v_scales);
        v_hbm = store(device, v_hbm, &v, 0);
        let q_high = queries(device, &rows, &w_high);
        let k = key(device, (&k, &by), (&low_k, &high_k));
        k_hbm = store(device, k_hbm, &k, 0);
        let ((low_q, high_q), (low_k, high_k)) = turns(device, 1);
        let low = query(device, (&q_low, &by_next), 0);
        let k = pairs(device, &rows, &w_k);
        let low = turn_query(device, &low, (&low_q, &high_q));
        q_hbm = store_query(device, q_hbm, &low, 1, 0);
        let v = pairs(device, &rows, &w_v);
        let high = query(device, (&q_high, &by_next), 1);
        let high = turn_query(device, &high, (&low_q, &high_q));
        q_hbm = store_query(device, q_hbm, &high, 1, 1);
        let k = key(device, (&k, &by_next), (&low_k, &high_k));
        k_hbm = store(device, k_hbm, &k, 1);
        // The values last: a vector pass on `Sub` leaves state that corrupts the tags `Main` logs next,
        // and their switch clears it.
        let v = halves(device, (&v, &by_next), &v_scales);
        v_hbm = store(device, v_hbm, &v, 1);
        ((q_hbm, k_hbm, v_hbm), w_o)
    }
}
