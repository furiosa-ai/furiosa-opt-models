//! FP8 block-scaled (`GROUP = 128`) 2-operand contraction: Weight-in-TRF (`Direct<Main>` and
//! `Switch<Main>`) and Act-in-TRF (`Direct<Main>`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::layout::{Layout, Stage, WeightDstOut, WeightDstRows};
use super::{Contract, ContractScalar, OUT_PASS_MAX};
use crate::Module;
use crate::ops::primitives::contramap::route::{AlignSlice, switch_config};
use crate::ops::primitives::method::{Direct, Main, Switch};
use crate::tensor::map::{AxisFactor, ConstMap, ConstMapping, SizeOf};
use crate::tensor::quant::scaled::{Fp8Block, ScaleFormat, Scaled};

mod act;

pub(super) const FP8_BYTES: usize = 1;
pub(super) const GROUP: usize = Fp8Block::GROUP;

pub(super) type ScaledDm<X, C, S, E, Sc> =
    Scaled<DmTensor<f8e4m3, X, C, S, E>, VrfTensor<f32, X, C, S, Sc>, Fp8Block>;
type ScaledSwDm<X, C, SrcS, S, E, Sc> =
    Scaled<DmTensor<f8e4m3, X, C, SrcS, E>, VrfTensor<f32, X, C, S, Sc>, Fp8Block>;
type ScaledTrf<X, C, S, L, T, K, Sc> =
    Scaled<TrfTensor<f8e4m3, X, C, S, L, Pair<T, K>>, VrfTensor<f32, X, C, S, Sc>, Fp8Block>;
pub(super) type ScaledActTrf<X, C, S, L, E, Sc> =
    Scaled<TrfTensor<f8e4m3, X, C, S, L, E>, VrfTensor<f32, X, C, S, Sc>, Fp8Block>;
type PartialsDm<X, C, S, Outer, K, Inner, L> =
    DmTensor<f32, X, C, S, m![{ Outer }, { K } / 128, { Inner }, { L }]>;

pub(super) struct ScaledView<'a, C, Sc> {
    pub(super) codes: C,
    pub(super) scales: &'a Sc,
}

pub(super) type DmView<'a, X, C, S, E, Sc> =
    ScaledView<'a, DmTensorView<'a, f8e4m3, X, C, S, E>, VrfTensor<f32, X, C, S, Sc>>;
type SwDmView<'a, X, C, SrcS, S, E, Sc> =
    ScaledView<'a, DmTensorView<'a, f8e4m3, X, C, SrcS, E>, VrfTensor<f32, X, C, S, Sc>>;

#[derive(Clone, Debug)]
pub(super) struct ScatterReduce<Slice, K, ScatterOut, ScatterRow>(
    PhantomData<(Slice, K, ScatterOut, ScatterRow)>,
);

impl<
    Slice: ConstMapping + 'static,
    K: AxisFactor + 'static,
    ScatterOut: M + 'static,
    ScatterRow: M + 'static,
> AxisName for ScatterReduce<Slice, K, ScatterOut, ScatterRow>
{
    const NAME: Ident = Ident::new("ScatterReduce");
    const SIZE: usize = {
        let k_slice = Slice::SIZE / Slice::MAP.leading_disjoint_size(ConstMap::symbol::<K::Axis>());
        let min = ScatterOut::SIZE * ScatterRow::SIZE;
        if k_slice >= min && k_slice.is_multiple_of(ScatterOut::SIZE) {
            k_slice
        } else {
            min
        }
    };
}

#[derive(Clone, Debug)]
pub(super) struct ScatterPad<Slice, K, ScatterOut, ScatterRow>(
    PhantomData<(Slice, K, ScatterOut, ScatterRow)>,
);

impl<
    Slice: ConstMapping + 'static,
    K: AxisFactor + 'static,
    ScatterOut: M + 'static,
    ScatterRow: M + 'static,
> AxisName for ScatterPad<Slice, K, ScatterOut, ScatterRow>
{
    const NAME: Ident = Ident::new("ScatterPad");
    const SIZE: usize = ScatterReduce::<Slice, K, ScatterOut, ScatterRow>::SIZE / ScatterOut::SIZE;
}

/// Weight-in-TRF (`Direct<Main>`): streams FP8 activations against FP8 weights resident in TRF.
impl<
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    ActElem,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
    DstElem,
>
    Module<(
        &ScaledDm<Chips, Cluster, Slice, ActElem, ActScale>,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
    )> for Contract<DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    ActElem: ConstMapping + 'static,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight): (
            &ScaledDm<Chips, Cluster, Slice, ActElem, ActScale>,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        ),
    ) -> Self::Output {
        weight_direct(
            device,
            ScaledView {
                codes: act.codes.view(),
                scales: &act.scales,
            },
            weight,
        )
    }
}

/// Weight-in-TRF (`Direct<Main>`) accepting separate DM activation + VRF scales without split/pair.
impl<
    DstD,
    Chips,
    ActCluster,
    Cluster,
    DstCluster,
    SrcSlice,
    Slice,
    DstSlice,
    ActElem,
    RawScale,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
    DstElem,
>
    Module<(
        &Scaled<
            DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, ActElem>,
            DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
            Fp8Block,
        >,
        &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
    )> for Contract<DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    ActCluster: M,
    Cluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<Slice>,
    <SrcSlice as AlignSlice<Slice>>::Aligned: ConstMapping,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    ActElem: ConstMapping + 'static,
    RawScale: M,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, act_scales, weight): (
            &Scaled<
                DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, ActElem>,
                DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
                Fp8Block,
            >,
            &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                ActCluster::SIZE == Cluster::SIZE
                    && DstCluster::SIZE == Cluster::SIZE
                    && SrcSlice::SIZE == Slice::SIZE
                    && <SrcSlice as AlignSlice<Slice>>::Aligned::MAP.eq(Slice::MAP),
                "Direct Contract requires matching cluster/slice counts and broadcast-aligned slice"
            );
        }
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let codes = unsafe { act.codes.view().reshape::<Chips, Cluster, Slice, ActElem>() };
        let out: DmTensor<DstD, Chips, Cluster, DstSlice, DstElem> = weight_direct(
            device,
            ScaledView {
                codes,
                scales: act_scales,
            },
            weight,
        );
        // SAFETY: equivalent physical cluster count; preserves per-cluster/slice layout.
        unsafe { out.reshape() }
    }
}

impl<
    DstD,
    Chips,
    ActCluster,
    Cluster,
    DstCluster,
    SrcSlice,
    Slice,
    DstSlice,
    ActElem,
    RawScale,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
    DstElem,
>
    Module<(
        &Scaled<
            DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, ActElem>,
            DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
            Fp8Block,
        >,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
    )> for Contract<DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    ActCluster: M,
    Cluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping,
    Slice: ConstMapping + 'static,
    DstSlice: ConstMapping,
    ActElem: ConstMapping + 'static,
    RawScale: M,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight, act_scales): (
            &Scaled<
                DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, ActElem>,
                DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
                Fp8Block,
            >,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
            &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                ActCluster::SIZE == Cluster::SIZE
                    && DstCluster::SIZE == Cluster::SIZE
                    && SrcSlice::SIZE == Slice::SIZE,
                "Direct Contract requires matching cluster and slice counts"
            );
        }
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let codes = unsafe { act.codes.view().reshape::<Chips, Cluster, Slice, ActElem>() };
        type WOut<T, L> = m![{ T }, { L }];
        type WRows<A, K> = m![{ A } / ({ Symbol<SizeOf<K>> })];
        type WScOut<T, L, D> = m![{ WOut<T, L> } / ({ Symbol<WeightDstOut<WOut<T, L>, D>> })];
        type WScRowOuter<A, K, T, L, D> =
            m![{ WRows<A, K> } / ({ Symbol<WeightDstRows<WOut<T, L>, D>> })];
        type WScRowInner<A, K, T, L, D> = m![
            { WRows<A, K> } % ({ Symbol<SizeOf<WScRowOuter<A, K, T, L, D>>> })
        ];
        type WKeep<S, A, K, T, L, D> = m![
            { S } / ({ Symbol<ScatterReduce<S, K, WScOut<T, L, D>, WScRowOuter<A, K, T, L, D>>> })
        ];
        type WPadInner<S, A, K, T, L, D> = m![
            { WScRowInner<A, K, T, L, D> } # ({ Symbol<ScatterPad<S, K, WScOut<T, L, D>, WScRowOuter<A, K, T, L, D>>> })
        ];
        type WPadOuter<S, A, K, T, L, D> = m![
            { WScRowOuter<A, K, T, L, D> } # ({ Symbol<ScatterPad<S, K, WScOut<T, L, D>, WScRowOuter<A, K, T, L, D>>> })
        ];
        type WScatterInner<S, A, K, T, L, D> = m![
            { WKeep<S, A, K, T, L, D> },
            { WScOut<T, L, D> },
            { WPadInner<S, A, K, T, L, D> }
        ];
        type WScatterOuter<S, A, K, T, L, D> = m![
            { WKeep<S, A, K, T, L, D> },
            { WScOut<T, L, D> },
            { WPadOuter<S, A, K, T, L, D> }
        ];
        type InnerDm<D, X, C, S, A, K, T, L, E> =
            DmTensor<D, X, C, WScatterInner<S, A, K, T, L, E>, E>;
        type OuterDm<D, X, C, S, A, K, T, L, E> =
            DmTensor<D, X, C, WScatterOuter<S, A, K, T, L, E>, E>;
        if const {
            DstSlice::MAP.axes_in(
                Slice::MAP,
                WOut::<TrfOut, Lane>::MAP,
                WRows::<ActElem, K>::MAP,
            )
        } {
            let out: DmTensor<DstD, Chips, Cluster, DstSlice, DstElem> = weight_direct(
                device,
                ScaledView {
                    codes,
                    scales: act_scales,
                },
                weight,
            );
            // SAFETY: equivalent physical cluster count; preserves per-cluster/slice layout.
            unsafe { out.reshape() }
        } else if const {
            DstElem::MAP
                .split_tail(WeightDstOut::<WOut<TrfOut, Lane>, DstElem>::SIZE)
                .0
                .eq(WRows::<ActElem, K>::MAP
                    .split_tail(WScRowOuter::<ActElem, K, TrfOut, Lane, DstElem>::SIZE)
                    .0)
        } {
            let out: InnerDm<DstD, Chips, Cluster, Slice, ActElem, K, TrfOut, Lane, DstElem> =
                weight_direct(
                    device,
                    ScaledView {
                        codes,
                        scales: act_scales,
                    },
                    weight,
                );
            // SAFETY: equivalent physical cluster and slice counts; relabels output group axes.
            unsafe { out.reshape() }
        } else {
            let out: OuterDm<DstD, Chips, Cluster, Slice, ActElem, K, TrfOut, Lane, DstElem> =
                weight_direct(
                    device,
                    ScaledView {
                        codes,
                        scales: act_scales,
                    },
                    weight,
                );
            // SAFETY: equivalent physical cluster and slice counts; relabels output group axes.
            unsafe { out.reshape() }
        }
    }
}

/// Weight-in-TRF (`Switch<Main>`): routes FP8 activations via compile-time derived `SwitchConfig`
/// against FP8 weights resident in TRF.
impl<
    DstD,
    Chips,
    Cluster,
    SrcSlice,
    Slice,
    DstSlice,
    LocalRows,
    MovedRows,
    DstOut,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
>
    Module<(
        &ScaledSwDm<Chips, Cluster, SrcSlice, Slice, Pair<LocalRows, K>, ActScale>,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
    )>
    for Contract<
        DmTensor<DstD, Chips, Cluster, DstSlice, Pair<LocalRows, Pair<MovedRows, DstOut>>>,
        Switch<Main>,
    >
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    SrcSlice: ConstMapping,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    LocalRows: ConstMapping + 'static,
    MovedRows: ConstMapping + 'static,
    DstOut: ConstMapping + 'static,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
{
    type Output =
        DmTensor<DstD, Chips, Cluster, DstSlice, Pair<LocalRows, Pair<MovedRows, DstOut>>>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight): (
            &ScaledSwDm<Chips, Cluster, SrcSlice, Slice, Pair<LocalRows, K>, ActScale>,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        ),
    ) -> Self::Output {
        Layout::check_scales::<ActScale, WeightScale>();
        let mut out = Self::Output::new();
        switch_weight::<
            DstD,
            Chips,
            Cluster,
            SrcSlice,
            SrcSlice,
            Slice,
            DstSlice,
            Pair<LocalRows, K>,
            LocalRows,
            MovedRows,
            Lane,
            TrfOut,
            K,
            ActScale,
            WeightScale,
            Pair<LocalRows, Pair<MovedRows, DstOut>>,
        >(
            device,
            ScaledView {
                codes: act.codes.view(),
                scales: &act.scales,
            },
            weight,
            out.view_mut(),
        );
        out
    }
}

/// Weight-in-TRF (`Switch<Main>`) accepting separate DM activation + VRF scales and flat rows.
impl<
    DstD,
    Chips,
    ActCluster,
    Cluster,
    DstCluster,
    SrcSlice,
    Slice,
    DstSlice,
    Rows,
    Split,
    DstOut,
    RawScale,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
>
    Module<(
        &Scaled<
            DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
            DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
            Fp8Block,
        >,
        &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
    )>
    for Contract<
        DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Symbol<Rows>, DstOut>>,
        Switch<Main>,
    >
where
    DstD: ContractScalar,
    Chips: M,
    ActCluster: M,
    Cluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<Slice>,
    Slice: ConstMapping + 'static,
    DstSlice: ConstMapping,
    Rows: AxisName + 'static,
    Split: Count + 'static,
    DstOut: ConstMapping + 'static,
    RawScale: M,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
{
    type Output = DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Symbol<Rows>, DstOut>>;

    fn forward(
        &self,
        device: &mut Device,
        (act, act_scales, weight): (
            &Scaled<
                DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
                DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
                Fp8Block,
            >,
            &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        ),
    ) -> Self::Output {
        type LocalRows<R, F> = Stride<Symbol<R>, F>;
        type MovedRows<R, F> = Modulo<Symbol<R>, F>;
        type OutSlice<T, L> = m![{ T }, { L }];
        type AllRows<R, F> = m![{ LocalRows<R, F> }, { MovedRows<R, F> }];
        type SwDstElem<R, F, O> = Pair<LocalRows<R, F>, Pair<MovedRows<R, F>, O>>;
        type SwRed<S, K, O, T, L> =
            ScatterReduce<S, K, m![{ OutSlice<T, L> } / ({ Symbol<SizeOf<O>> })], m![1]>;
        type SwKeep<S, K, O, T, L> = m![{ S } / ({ Symbol<SwRed<S, K, O, T, L>> })];
        type SwRelabel<S, K, D, O, T, L> =
            m![{ SwKeep<S, K, O, T, L> }, { D } % ({ Symbol<SwRed<S, K, O, T, L>> })];

        const {
            assert!(
                ActCluster::SIZE == Cluster::SIZE
                    && DstCluster::SIZE == Cluster::SIZE
                    && SrcSlice::SIZE == <SrcSlice as AlignSlice<Slice>>::Aligned::SIZE,
                "Switch Contract cluster and aligned slice counts must match"
            );
        }
        Layout::check_scales::<ActScale, WeightScale>();
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let codes = unsafe {
            act.codes.view().reshape::<
                Chips,
                Cluster,
                <SrcSlice as AlignSlice<Slice>>::Aligned,
                Pair<LocalRows<Rows, Split>, K>,
            >()
        };
        if const {
            DstSlice::MAP.axes_in(
                Slice::MAP,
                OutSlice::<TrfOut, Lane>::MAP,
                AllRows::<Rows, Split>::MAP,
            )
        } {
            let mut out =
                DmTensor::<DstD, Chips, Cluster, DstSlice, SwDstElem<Rows, Split, DstOut>>::new();
            switch_weight::<
                DstD,
                Chips,
                Cluster,
                SrcSlice,
                <SrcSlice as AlignSlice<Slice>>::Aligned,
                Slice,
                DstSlice,
                Pair<LocalRows<Rows, Split>, K>,
                LocalRows<Rows, Split>,
                MovedRows<Rows, Split>,
                Lane,
                TrfOut,
                K,
                ActScale,
                WeightScale,
                SwDstElem<Rows, Split, DstOut>,
            >(
                device,
                ScaledView {
                    codes,
                    scales: act_scales,
                },
                weight,
                out.view_mut(),
            );
            // SAFETY: `[Rows / Split, Rows % Split, DstOut]` matches `[Rows, DstOut]` layout.
            unsafe { out.reshape() }
        } else {
            let mut out = DmTensor::<
                DstD,
                Chips,
                Cluster,
                SwRelabel<Slice, K, DstSlice, DstOut, TrfOut, Lane>,
                SwDstElem<Rows, Split, DstOut>,
            >::new();
            switch_weight::<
                DstD,
                Chips,
                Cluster,
                SrcSlice,
                <SrcSlice as AlignSlice<Slice>>::Aligned,
                Slice,
                SwRelabel<Slice, K, DstSlice, DstOut, TrfOut, Lane>,
                Pair<LocalRows<Rows, Split>, K>,
                LocalRows<Rows, Split>,
                MovedRows<Rows, Split>,
                Lane,
                TrfOut,
                K,
                ActScale,
                WeightScale,
                SwDstElem<Rows, Split, DstOut>,
            >(
                device,
                ScaledView {
                    codes,
                    scales: act_scales,
                },
                weight,
                out.view_mut(),
            );
            // SAFETY: equivalent physical slice count and `[Rows / Split, Rows % Split, DstOut]` layout.
            unsafe { out.reshape() }
        }
    }
}

impl<
    DstD,
    Chips,
    ActCluster,
    Cluster,
    DstCluster,
    SrcSlice,
    Slice,
    DstSlice,
    Rows,
    Split,
    DstOut,
    RawScale,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
>
    Module<(
        &Scaled<
            DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
            DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
            Fp8Block,
        >,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
    )>
    for Contract<
        DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Symbol<Rows>, DstOut>>,
        Switch<Main>,
    >
where
    DstD: ContractScalar,
    Chips: M,
    ActCluster: M,
    Cluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<Slice>,
    Slice: ConstMapping + 'static,
    DstSlice: ConstMapping,
    Rows: AxisName,
    Split: Count + 'static,
    DstOut: ConstMapping + 'static,
    RawScale: M,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
{
    type Output = DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Symbol<Rows>, DstOut>>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight, act_scales): (
            &Scaled<
                DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
                DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
                Fp8Block,
            >,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
            &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
        ),
    ) -> Self::Output {
        Module::forward(self, device, (act, act_scales, weight))
    }
}

impl<
    DstD,
    Chips,
    ActCluster,
    Cluster,
    DstCluster,
    SrcSlice,
    Slice,
    DstSlice,
    Rows,
    Split,
    DstSplit,
    DstOut,
    RawScale,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
>
    Module<(
        &Scaled<
            DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
            DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
            Fp8Block,
        >,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
    )>
    for Contract<
        DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Modulo<Symbol<Rows>, DstSplit>, DstOut>>,
        Switch<Main>,
    >
where
    DstD: ContractScalar,
    Chips: M,
    ActCluster: M,
    Cluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<Slice>,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Rows: AxisName + 'static,
    Split: Count + 'static,
    DstSplit: Count + 'static,
    DstOut: ConstMapping + 'static,
    RawScale: M,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
{
    type Output =
        DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Modulo<Symbol<Rows>, DstSplit>, DstOut>>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight, act_scales): (
            &Scaled<
                DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
                DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
                Fp8Block,
            >,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
            &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
        ),
    ) -> Self::Output {
        type LocalRows<R, F> = Stride<Symbol<R>, F>;
        type MovedRows<R, F> = Modulo<Symbol<R>, F>;
        const {
            assert!(
                ActCluster::SIZE == Cluster::SIZE
                    && DstCluster::SIZE == Cluster::SIZE
                    && SrcSlice::SIZE == <SrcSlice as AlignSlice<Slice>>::Aligned::SIZE,
                "Switch Contract cluster and aligned slice counts must match"
            );
        }
        Layout::check_scales::<ActScale, WeightScale>();
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let codes = unsafe {
            act.codes.view().reshape::<
                Chips,
                Cluster,
                <SrcSlice as AlignSlice<Slice>>::Aligned,
                Pair<LocalRows<Rows, Split>, K>,
            >()
        };
        let mut out = DmTensor::<
            DstD,
            Chips,
            Cluster,
            DstSlice,
            Pair<Modulo<Symbol<Rows>, DstSplit>, DstOut>,
        >::new();
        switch_weight::<
            DstD,
            Chips,
            Cluster,
            SrcSlice,
            <SrcSlice as AlignSlice<Slice>>::Aligned,
            Slice,
            DstSlice,
            Pair<LocalRows<Rows, Split>, K>,
            LocalRows<Rows, Split>,
            MovedRows<Rows, Split>,
            Lane,
            TrfOut,
            K,
            ActScale,
            WeightScale,
            Pair<Modulo<Symbol<Rows>, DstSplit>, DstOut>,
        >(
            device,
            ScaledView {
                codes,
                scales: act_scales,
            },
            weight,
            out.view_mut(),
        );
        // SAFETY: equivalent physical cluster count; preserves per-cluster/slice layout.
        unsafe { out.reshape() }
    }
}

/// Weight-in-TRF (`Switch<Main>`) accepting separate DM activation + VRF scales and row-sharded output.
impl<
    DstD,
    Chips,
    ActCluster,
    Cluster,
    DstCluster,
    SrcSlice,
    Slice,
    DstSlice,
    Rows,
    Split,
    DstSplit,
    DstOut,
    RawScale,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
>
    Module<(
        &Scaled<
            DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
            DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
            Fp8Block,
        >,
        &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
    )>
    for Contract<
        DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Stride<Symbol<Rows>, DstSplit>, DstOut>>,
        Switch<Main>,
    >
where
    DstD: ContractScalar,
    Chips: M,
    ActCluster: M,
    Cluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<Slice>,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Rows: AxisName,
    Split: Count + 'static,
    DstSplit: Count + 'static,
    DstOut: ConstMapping + 'static,
    RawScale: M,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
{
    type Output =
        DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Stride<Symbol<Rows>, DstSplit>, DstOut>>;

    fn forward(
        &self,
        device: &mut Device,
        (act, act_scales, weight): (
            &Scaled<
                DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
                DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
                Fp8Block,
            >,
            &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        ),
    ) -> Self::Output {
        type LocalRows<R, F> = Stride<Symbol<R>, F>;
        type MovedRows<R, F> = Modulo<Symbol<R>, F>;
        const {
            assert!(
                ActCluster::SIZE == Cluster::SIZE
                    && DstCluster::SIZE == Cluster::SIZE
                    && SrcSlice::SIZE == <SrcSlice as AlignSlice<Slice>>::Aligned::SIZE,
                "Switch Contract cluster and aligned slice counts must match"
            );
        }
        Layout::check_scales::<ActScale, WeightScale>();
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let codes = unsafe {
            act.codes.view().reshape::<
                Chips,
                Cluster,
                <SrcSlice as AlignSlice<Slice>>::Aligned,
                Pair<LocalRows<Rows, Split>, K>,
            >()
        };
        let mut out = DmTensor::<
            DstD,
            Chips,
            Cluster,
            DstSlice,
            Pair<Stride<Symbol<Rows>, DstSplit>, DstOut>,
        >::new();
        switch_weight::<
            DstD,
            Chips,
            Cluster,
            SrcSlice,
            <SrcSlice as AlignSlice<Slice>>::Aligned,
            Slice,
            DstSlice,
            Pair<LocalRows<Rows, Split>, K>,
            LocalRows<Rows, Split>,
            MovedRows<Rows, Split>,
            Lane,
            TrfOut,
            K,
            ActScale,
            WeightScale,
            Pair<Stride<Symbol<Rows>, DstSplit>, DstOut>,
        >(
            device,
            ScaledView {
                codes,
                scales: act_scales,
            },
            weight,
            out.view_mut(),
        );
        // SAFETY: `DstCluster::SIZE == Cluster::SIZE` verified above.
        unsafe { out.reshape() }
    }
}

fn weight_direct<
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    ActElem,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
    DstElem,
>(
    device: &mut Device,
    act: DmView<'_, Chips, Cluster, Slice, ActElem, ActScale>,
    weight: &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
) -> DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    ActElem: ConstMapping + 'static,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
    DstElem: ConstMapping + 'static,
{
    type Rows<A, K> = m![{ A } / ({ Symbol<SizeOf<K>> })];
    type OutSlice<T, L> = m![{ T }, { L }];
    type DstOutCol<D, R> = m![{ D } / ({ Symbol<SizeOf<R>> })];

    const {
        assert!(
            ActElem::MAP.split_tail(K::SIZE).1.eq(K::MAP),
            "Fp8Block Weight-in-TRF ActElem must end with TRF K"
        );
    }
    Layout::check_geometry::<
        Cluster,
        Slice,
        DstSlice,
        Rows<ActElem, K>,
        K,
        OutSlice<TrfOut, Lane>,
        Lane,
        OutSlice<TrfOut, Lane>,
        FP8_BYTES,
        GROUP,
    >();
    Layout::check_scales::<ActScale, WeightScale>();
    Layout::check_weight::<Rows<ActElem, K>, OutSlice<TrfOut, Lane>, DstElem>();

    let weight = ScaledView {
        codes: &weight.codes,
        scales: &weight.scales,
    };
    let mut out = DmTensor::<DstD, Chips, Cluster, DstSlice, DstElem>::new();
    let packet = device
        .main
        .begin(act.codes)
        .fetch::<m![{ Rows<ActElem, K> }, { K } / 32], m![{ K } % 32]>()
        .collect::<m![{ Rows<ActElem, K> }, { K } / 32], m![{ K } % 32]>()
        .contract_outer::<
            m![{ Rows<ActElem, K> }, { K } / 128, { K } % 128 / 64, { TrfOut }],
            m![{ K } % 64],
            _,
            _,
            _,
        >(weight.codes)
        .contract_packet::<m![1]>();

    if const { Layout::weight_transpose::<DstD, Rows<ActElem, K>, OutSlice<TrfOut, Lane>, DstElem>() }
    {
        let tmp = if const { K::SIZE == GROUP } {
            let scaled = packet
                .contract_time::<m![{ Rows<ActElem, K> }, { TrfOut }]>()
                .contract_lane::<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Rows<ActElem, K> }, { TrfOut }, { Lane } / 4],
                    m![{ Lane } % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
                .vector_widen_concat::<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>();
            Stage::stage_weight::<
                DstD,
                _,
                _,
                _,
                DstSlice,
                Rows<ActElem, K>,
                TrfOut,
                Lane,
                DstOutCol<DstElem, Rows<ActElem, K>>,
            >(scaled)
        } else {
            let partials: PartialsDm<Chips, Cluster, Slice, Rows<ActElem, K>, K, TrfOut, Lane> =
                packet
                    .contract_time::<m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }]>()
                    .contract_lane::<m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }], Lane>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }, { Lane } / 4],
                        m![{ Lane } % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
                    .vector_widen_concat::<
                        m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }],
                        Lane,
                    >()
                    .vector_final()
                    .commit_trim::<Lane>()
                    .commit();
            let reduced = reduce_blocks::<_, _, _, Rows<ActElem, K>, TrfOut, K, Lane, _>(
                device,
                partials.view(),
            );
            Stage::stage_weight::<
                DstD,
                _,
                _,
                _,
                DstSlice,
                Rows<ActElem, K>,
                TrfOut,
                Lane,
                DstOutCol<DstElem, Rows<ActElem, K>>,
            >(reduced)
        };
        DstD::transpose_dm::<
            _,
            _,
            _,
            Rows<ActElem, K>,
            m![{ DstOutCol<DstElem, Rows<ActElem, K>> } / 8],
            Lane,
            _,
            _,
        >(device, tmp.view(), out.view_mut());
        return out;
    }

    if const { K::SIZE == GROUP } {
        let scaled = packet
            .contract_time::<m![{ Rows<ActElem, K> }, { TrfOut }]>()
            .contract_lane::<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Rows<ActElem, K> }, { TrfOut }, { Lane } / 4],
                m![{ Lane } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
            .vector_widen_concat::<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>();
        Stage::finish_weight(scaled, out.view_mut());
    } else if const { OutSlice::<TrfOut, Lane>::SIZE <= OUT_PASS_MAX } {
        let reduced = packet
            .contract_time::<m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }]>()
            .contract_lane::<m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }], Lane>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }, { Lane } / 4],
                m![{ Lane } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
            .vector_intra_slice_reduce::<
                K::Axis,
                m![{ Rows<ActElem, K> }, { TrfOut }, { Lane } / 4],
                m![{ Lane } % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>();
        Stage::finish_weight(reduced, out.view_mut());
    } else {
        let partials: PartialsDm<Chips, Cluster, Slice, Rows<ActElem, K>, K, TrfOut, Lane> = packet
            .contract_time::<m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }]>()
            .contract_lane::<m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }], Lane>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }, { Lane } / 4],
                m![{ Lane } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
            .vector_widen_concat::<m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }], Lane>()
            .vector_final()
            .commit_trim::<Lane>()
            .commit();
        let reduced =
            reduce_blocks::<_, _, _, Rows<ActElem, K>, TrfOut, K, Lane, _>(device, partials.view());
        Stage::finish_weight(reduced, out.view_mut());
    }
    out
}

fn switch_weight<
    DstD,
    Chips,
    Cluster,
    SrcSlice,
    AlignedSrc,
    Slice,
    DstSlice,
    ActElem,
    LocalRows,
    MovedRows,
    Lane,
    TrfOut,
    K,
    ActScale,
    WeightScale,
    DstElem,
>(
    device: &mut Device,
    act: SwDmView<'_, Chips, Cluster, AlignedSrc, Slice, ActElem, ActScale>,
    weight: &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
    dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    SrcSlice: ConstMapping,
    AlignedSrc: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    ActElem: ConstMapping,
    LocalRows: ConstMapping + 'static,
    MovedRows: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    ActScale: M,
    WeightScale: M,
    DstElem: ConstMapping + 'static,
{
    type AllRows<L, Mv> = m![{ L }, { Mv }];
    type OutSlice<T, L> = m![{ T }, { L }];
    type InTime<L, K> = m![{ L }, { K } / 64];
    type SwTime<L, Mv, K> = m![{ L }, { K } / 64, { Mv }];

    Layout::check_geometry::<
        Cluster,
        Slice,
        DstSlice,
        AllRows<LocalRows, MovedRows>,
        K,
        OutSlice<TrfOut, Lane>,
        Lane,
        OutSlice<TrfOut, Lane>,
        FP8_BYTES,
        GROUP,
    >();
    Layout::check_weight::<AllRows<LocalRows, MovedRows>, OutSlice<TrfOut, Lane>, DstElem>();

    let weight = ScaledView {
        codes: &weight.codes,
        scales: &weight.scales,
    };
    let config = const {
        switch_config::<SrcSlice, InTime<LocalRows, K>, Slice, SwTime<LocalRows, MovedRows, K>>()
    };
    let packet = device
        .main
        .begin(act.codes)
        .fetch::<InTime<LocalRows, K>, m![{ K } % 64]>()
        .switch::<Slice, SwTime<LocalRows, MovedRows, K>>(config)
        .collect::<m![{ LocalRows }, { K } / 64, { MovedRows }, { K } % 64 / 32], m![{ K } % 32]>()
        .contract_outer::<m![
            { LocalRows },
            { K } / 128,
            { K } % 128 / 64,
            { MovedRows },
            { TrfOut }
        ], m![{ K } % 64], _, _, _>(weight.codes)
        .contract_packet::<m![1]>();

    if const { K::SIZE == GROUP } {
        let scaled = packet
            .contract_time::<m![{ AllRows<LocalRows, MovedRows> }, { TrfOut }]>()
            .contract_lane::<m![{ AllRows<LocalRows, MovedRows> }, { TrfOut }], Lane>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ AllRows<LocalRows, MovedRows> }, { TrfOut }, { Lane } / 4],
                m![{ Lane } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
            .vector_widen_concat::<m![{ AllRows<LocalRows, MovedRows> }, { TrfOut }], Lane>();
        Stage::finish_weight(scaled, dst);
    } else {
        let partials: PartialsDm<
            Chips,
            Cluster,
            Slice,
            AllRows<LocalRows, MovedRows>,
            K,
            TrfOut,
            Lane,
        > = packet
            .contract_time::<m![{ LocalRows }, { K } / 128, { MovedRows }, { TrfOut }]>()
            .contract_lane::<m![{ LocalRows }, { K } / 128, { MovedRows }, { TrfOut }], Lane>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![
                { LocalRows },
                { K } / 128,
                { MovedRows },
                { TrfOut },
                { Lane } / 4
            ], m![{ Lane } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
            .vector_widen_concat::<m![{ LocalRows }, { K } / 128, { MovedRows }, { TrfOut }], Lane>(
            )
            .vector_final()
            .commit_trim::<Lane>()
            .commit();
        let reduced = reduce_blocks::<_, _, _, AllRows<LocalRows, MovedRows>, TrfOut, K, Lane, _>(
            device,
            partials.view(),
        );
        Stage::finish_weight(reduced, dst);
    }
}

fn reduce_blocks<'l, Chips, Cluster, Slice, Outer, Inner, K, Lane, PartElem>(
    device: &'l mut Device,
    partials: DmTensorView<'l, f32, Chips, Cluster, Slice, PartElem>,
) -> VectorTensor<
    'l,
    { Tu::Main },
    stage::Widen,
    f32,
    Chips,
    Cluster,
    Slice,
    m![{ Outer }, { Inner }],
    Lane,
    Fresh,
    { stage::VeOrder::IntraFirst },
>
where
    Chips: M,
    Cluster: M,
    Slice: M,
    Outer: M,
    Inner: M,
    K: AxisFactor,
    Lane: M,
    PartElem: M,
{
    device
        .main
        .begin(partials)
        .fetch::<m![{ Outer }, { Inner }, { K } / 128], Lane>()
        .collect::<m![{ Outer }, { Inner }, { K } / 128], Lane>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Outer }, { Inner }, { K } / 128, { Lane } / 4],
            m![{ Lane } % 4],
        >()
        .vector_intra_slice_reduce::<K::Axis, m![{ Outer }, { Inner }, { Lane } / 4], m![{ Lane } % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![{ Outer }, { Inner }], Lane>()
}
