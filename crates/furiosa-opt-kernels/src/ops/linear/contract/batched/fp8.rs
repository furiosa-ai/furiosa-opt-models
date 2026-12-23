//! Batched format-explicit FP8 (`Fp8Block` and `Fp8Channel`) `Contract` ports preserving group
//! digit `G`.

use furiosa_opt_std::prelude::*;

use super::{BlockGroup, Check, Dm, Trf, Vrf, commit_widen};
use crate::Module;
use crate::ops::linear::contract::fp8_channel::{self, ChannelScale};
use crate::ops::linear::contract::layout::{
    ActDstOut, ActDstRows, FetchPo, Layout, Packet, PacketKStep, PacketPk, PacketPo, Stage,
};
use crate::ops::linear::contract::{ActTrfElem, Contract, ContractScalar, WeightDmElem};
use crate::ops::method::{Direct, Main};
use crate::tensor::map::{AxisFactor, ConstMapping, SizeOf};
use crate::tensor::scaled::{Fp8Block, Fp8Channel};

type PairTrf<X, C, S, L, G, I, K> = Trf<f8e4m3, X, C, S, L, Pair<G, Pair<I, K>>>;

/// Dispatches 4-arg FP8 per-channel Act-in-TRF contractions across unbatched and `G`-batched
/// layouts without coherence overlap.
pub trait SplitActWt<WtE: ConstMapping + 'static>: ConstMapping + 'static {
    fn contract_channel<DstD, X, C, S, DstS, L, ActSc, WtSc, DstElem>(
        device: &mut Device,
        act: &Trf<f8e4m3, X, C, S, L, Self>,
        act_sc: &Vrf<f32, X, C, DstS, ActSc>,
        wt: &Dm<f8e4m3, X, C, S, WtE>,
        wt_sc: &Vrf<f32, X, C, DstS, WtSc>,
    ) -> Dm<DstD, X, C, DstS, DstElem>
    where
        DstD: ContractScalar,
        X: M,
        C: M,
        S: ConstMapping,
        DstS: ConstMapping,
        L: ConstMapping + 'static,
        ActSc: ConstMapping,
        WtSc: ConstMapping,
        DstElem: ConstMapping + 'static;
}

impl<R: ConstMapping + 'static, K: AxisFactor + 'static, WtE: WeightDmElem> SplitActWt<WtE>
    for Pair<R, K>
{
    fn contract_channel<DstD, X, C, S, DstS, L, ActSc, WtSc, DstElem>(
        device: &mut Device,
        act: &Trf<f8e4m3, X, C, S, L, Self>,
        act_sc: &Vrf<f32, X, C, DstS, ActSc>,
        wt: &Dm<f8e4m3, X, C, S, WtE>,
        wt_sc: &Vrf<f32, X, C, DstS, WtSc>,
    ) -> Dm<DstD, X, C, DstS, DstElem>
    where
        DstD: ContractScalar,
        X: M,
        C: M,
        S: ConstMapping,
        DstS: ConstMapping,
        L: ConstMapping + 'static,
        ActSc: ConstMapping,
        WtSc: ConstMapping,
        DstElem: ConstMapping + 'static,
    {
        fp8_channel::act_direct(device, act, act_sc, wt.view(), wt_sc)
    }
}

impl<
    G: ConstMapping + 'static,
    R: ConstMapping + 'static,
    K: AxisFactor + 'static,
    O: ConstMapping + 'static,
    KW: AxisFactor + 'static,
> SplitActWt<Pair<G, Pair<O, KW>>> for Pair<G, Pair<R, K>>
{
    fn contract_channel<DstD, X, C, S, DstS, L, ActSc, WtSc, DstElem>(
        device: &mut Device,
        act: &Trf<f8e4m3, X, C, S, L, Self>,
        act_sc: &Vrf<f32, X, C, DstS, ActSc>,
        wt: &Dm<f8e4m3, X, C, S, Pair<G, Pair<O, KW>>>,
        wt_sc: &Vrf<f32, X, C, DstS, WtSc>,
    ) -> Dm<DstD, X, C, DstS, DstElem>
    where
        DstD: ContractScalar,
        X: M,
        C: M,
        S: ConstMapping,
        DstS: ConstMapping,
        L: ConstMapping + 'static,
        ActSc: ConstMapping,
        WtSc: ConstMapping,
        DstElem: ConstMapping + 'static,
    {
        run_batched_channel(device, act, act_sc, wt, wt_sc)
    }
}

impl<
    K: AxisFactor + 'static,
    Pk: Count + 'static,
    R: ConstMapping + 'static,
    KLow: AxisFactor + 'static,
    OutOuter: ConstMapping + 'static,
    KW: AxisFactor + 'static,
    PkW: Count + 'static,
    OutInner: ConstMapping + 'static,
    KLowW: AxisFactor + 'static,
> SplitActWt<Pair<OutOuter, Pair<Stride<KW, PkW>, Pair<OutInner, KLowW>>>>
    for Pair<Stride<K, Pk>, Pair<R, KLow>>
{
    fn contract_channel<DstD, X, C, S, DstS, L, ActSc, WtSc, DstElem>(
        device: &mut Device,
        act: &Trf<f8e4m3, X, C, S, L, Self>,
        act_sc: &Vrf<f32, X, C, DstS, ActSc>,
        wt: &Dm<f8e4m3, X, C, S, Pair<OutOuter, Pair<Stride<KW, PkW>, Pair<OutInner, KLowW>>>>,
        wt_sc: &Vrf<f32, X, C, DstS, WtSc>,
    ) -> Dm<DstD, X, C, DstS, DstElem>
    where
        DstD: ContractScalar,
        X: M,
        C: M,
        S: ConstMapping,
        DstS: ConstMapping,
        L: ConstMapping + 'static,
        ActSc: ConstMapping,
        WtSc: ConstMapping,
        DstElem: ConstMapping + 'static,
    {
        fp8_channel::act_direct(device, act, act_sc, wt.view(), wt_sc)
    }
}

impl<
    OuterR: ConstMapping + 'static,
    K: AxisFactor + 'static,
    Pk: Count + 'static,
    InnerR: ConstMapping + 'static,
    KLow: AxisFactor + 'static,
    OutOuter: ConstMapping + 'static,
    KW: AxisFactor + 'static,
    PkW: Count + 'static,
    OutInner: ConstMapping + 'static,
    KLowW: AxisFactor + 'static,
> SplitActWt<Pair<OutOuter, Pair<Stride<KW, PkW>, Pair<OutInner, KLowW>>>>
    for Pair<OuterR, Pair<Stride<K, Pk>, Pair<InnerR, KLow>>>
{
    fn contract_channel<DstD, X, C, S, DstS, L, ActSc, WtSc, DstElem>(
        device: &mut Device,
        act: &Trf<f8e4m3, X, C, S, L, Self>,
        act_sc: &Vrf<f32, X, C, DstS, ActSc>,
        wt: &Dm<f8e4m3, X, C, S, Pair<OutOuter, Pair<Stride<KW, PkW>, Pair<OutInner, KLowW>>>>,
        wt_sc: &Vrf<f32, X, C, DstS, WtSc>,
    ) -> Dm<DstD, X, C, DstS, DstElem>
    where
        DstD: ContractScalar,
        X: M,
        C: M,
        S: ConstMapping,
        DstS: ConstMapping,
        L: ConstMapping + 'static,
        ActSc: ConstMapping,
        WtSc: ConstMapping,
        DstElem: ConstMapping + 'static,
    {
        fp8_channel::act_direct(device, act, act_sc, wt.view(), wt_sc)
    }
}

impl<
    G: ConstMapping + 'static,
    K: AxisFactor + 'static,
    Pk: Count + 'static,
    R: ConstMapping + 'static,
    KLow: AxisFactor + 'static,
    OutOuter: ConstMapping + 'static,
    KW: AxisFactor + 'static,
    PkW: Count + 'static,
    OutInner: ConstMapping + 'static,
    KLowW: AxisFactor + 'static,
> SplitActWt<Pair<G, Pair<OutOuter, Pair<Stride<KW, PkW>, Pair<OutInner, KLowW>>>>>
    for Pair<G, Pair<Stride<K, Pk>, Pair<R, KLow>>>
{
    fn contract_channel<DstD, X, C, S, DstS, L, ActSc, WtSc, DstElem>(
        device: &mut Device,
        act: &Trf<f8e4m3, X, C, S, L, Self>,
        act_sc: &Vrf<f32, X, C, DstS, ActSc>,
        wt: &Dm<
            f8e4m3,
            X,
            C,
            S,
            Pair<G, Pair<OutOuter, Pair<Stride<KW, PkW>, Pair<OutInner, KLowW>>>>,
        >,
        wt_sc: &Vrf<f32, X, C, DstS, WtSc>,
    ) -> Dm<DstD, X, C, DstS, DstElem>
    where
        DstD: ContractScalar,
        X: M,
        C: M,
        S: ConstMapping,
        DstS: ConstMapping,
        L: ConstMapping + 'static,
        ActSc: ConstMapping,
        WtSc: ConstMapping,
        DstElem: ConstMapping + 'static,
    {
        run_batched_channel(device, act, act_sc, wt, wt_sc)
    }
}

impl<
    'a,
    'b,
    'c,
    'd,
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    L: ConstMapping + 'static,
    G: ConstMapping + 'static,
    TrfElem: ActTrfElem,
    WtElem: WeightDmElem,
    ActSc: ConstMapping,
    WtSc: ConstMapping,
    DstElem: ConstMapping + 'static,
>
    Module<(
        &'a Trf<f8e4m3, X, C, S, L, Pair<G, TrfElem>>,
        &'b Vrf<f32, X, C, S, ActSc>,
        &'c Dm<f8e4m3, X, C, S, Pair<G, WtElem>>,
        &'d Vrf<f32, X, C, S, WtSc>,
    )> for Contract<Dm<DstD, X, C, DstS, DstElem>, Direct<Main, Fp8Block>>
{
    type Output = Dm<DstD, X, C, DstS, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, act_sc, wt, wt_sc): (
            &'a Trf<f8e4m3, X, C, S, L, Pair<G, TrfElem>>,
            &'b Vrf<f32, X, C, S, ActSc>,
            &'c Dm<f8e4m3, X, C, S, Pair<G, WtElem>>,
            &'d Vrf<f32, X, C, S, WtSc>,
        ),
    ) -> Self::Output {
        type O<W> = <W as WeightDmElem>::Out;
        type I<T> = <T as ActTrfElem>::TrfRows;
        type K<T> = <T as ActTrfElem>::K;
        type Po<W, T> = Symbol<PacketPo<W, T, 1>>;
        type KStep<W, T> = Symbol<PacketKStep<W, T, 1>>;

        Packet::<WtElem, TrfElem, 1>::check::<L>();
        Check::check_packet::<
            C,
            S,
            DstS,
            G,
            O<WtElem>,
            I<TrfElem>,
            L,
            K<TrfElem>,
            DstElem,
            Po<WtElem, TrfElem>,
            KStep<WtElem, TrfElem>,
            1,
            64,
        >();
        Check::check_scales::<
            Fp8Block,
            G,
            m![{ I<TrfElem> }, { L }],
            O<WtElem>,
            K<TrfElem>,
            ActSc,
            WtSc,
        >();
        finish_block_act(device, wt.view(), act, act_sc, wt_sc)
    }
}

impl<
    'a,
    'b,
    'c,
    'd,
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    L: ConstMapping + 'static,
    G: ConstMapping + 'static,
    Rows: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    ActSc: ConstMapping,
    WtSc: ConstMapping,
    DstElem: ConstMapping + 'static,
>
    Module<(
        &'a Dm<f8e4m3, X, C, S, Pair<G, Pair<Rows, K>>>,
        &'b Vrf<f32, X, C, S, ActSc>,
        &'c Trf<f8e4m3, X, C, S, L, Pair<G, Pair<TrfOut, K>>>,
        &'d Vrf<f32, X, C, S, WtSc>,
    )> for Contract<Dm<DstD, X, C, DstS, DstElem>, Direct<Main, Fp8Block>>
{
    type Output = Dm<DstD, X, C, DstS, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, act_sc, wt, wt_sc): (
            &'a Dm<f8e4m3, X, C, S, Pair<G, Pair<Rows, K>>>,
            &'b Vrf<f32, X, C, S, ActSc>,
            &'c Trf<f8e4m3, X, C, S, L, Pair<G, Pair<TrfOut, K>>>,
            &'d Vrf<f32, X, C, S, WtSc>,
        ),
    ) -> Self::Output {
        Check::check_layout::<C, S, DstS, G, Rows, TrfOut, L, K, DstElem, 1, 64>();
        Check::check_scales::<Fp8Block, G, Rows, m![{ TrfOut }, { L }], K, ActSc, WtSc>();
        finish_block(device, act.view(), wt, act_sc, wt_sc)
    }
}

impl<
    'a,
    'b,
    'c,
    'd,
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    L: ConstMapping + 'static,
    TrfE: SplitActWt<WtE>,
    WtE: ConstMapping + 'static,
    ActSc: ConstMapping,
    WtSc: ConstMapping,
    DstElem: ConstMapping + 'static,
>
    Module<(
        &'a Trf<f8e4m3, X, C, S, L, TrfE>,
        &'b Vrf<f32, X, C, DstS, ActSc>,
        &'c Dm<f8e4m3, X, C, S, WtE>,
        &'d Vrf<f32, X, C, DstS, WtSc>,
    )> for Contract<Dm<DstD, X, C, DstS, DstElem>, Direct<Main, Fp8Channel>>
{
    type Output = Dm<DstD, X, C, DstS, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, act_sc, wt, wt_sc): (
            &'a Trf<f8e4m3, X, C, S, L, TrfE>,
            &'b Vrf<f32, X, C, DstS, ActSc>,
            &'c Dm<f8e4m3, X, C, S, WtE>,
            &'d Vrf<f32, X, C, DstS, WtSc>,
        ),
    ) -> Self::Output {
        TrfE::contract_channel(device, act, act_sc, wt, wt_sc)
    }
}

impl<
    'a,
    'b,
    'c,
    'd,
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    L: ConstMapping + 'static,
    G: ConstMapping + 'static,
    Rows: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    ActSc: ConstMapping,
    WtSc: ConstMapping,
    DstElem: ConstMapping + 'static,
>
    Module<(
        &'a Dm<f8e4m3, X, C, S, Pair<G, Pair<Rows, K>>>,
        &'b Vrf<f32, X, C, DstS, ActSc>,
        &'c Trf<f8e4m3, X, C, S, L, Pair<G, Pair<TrfOut, K>>>,
        &'d Vrf<f32, X, C, DstS, WtSc>,
    )> for Contract<Dm<DstD, X, C, DstS, DstElem>, Direct<Main, Fp8Channel>>
{
    type Output = Dm<DstD, X, C, DstS, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, act_sc, wt, wt_sc): (
            &'a Dm<f8e4m3, X, C, S, Pair<G, Pair<Rows, K>>>,
            &'b Vrf<f32, X, C, DstS, ActSc>,
            &'c Trf<f8e4m3, X, C, S, L, Pair<G, Pair<TrfOut, K>>>,
            &'d Vrf<f32, X, C, DstS, WtSc>,
        ),
    ) -> Self::Output {
        Check::check_layout::<C, S, DstS, G, Rows, TrfOut, L, K, DstElem, 1, 64>();
        Check::check_scales::<Fp8Channel, G, Rows, m![{ TrfOut }, { L }], K, ActSc, WtSc>();
        finish_channel(device, act.view(), wt, act_sc, wt_sc)
    }
}

fn run_batched_channel<DstD, X, C, S, DstS, L, G, TrfElem, WtElem, ActSc, WtSc, DstElem>(
    device: &mut Device,
    act: &Trf<f8e4m3, X, C, S, L, Pair<G, TrfElem>>,
    act_sc: &Vrf<f32, X, C, DstS, ActSc>,
    wt: &Dm<f8e4m3, X, C, S, Pair<G, WtElem>>,
    wt_sc: &Vrf<f32, X, C, DstS, WtSc>,
) -> Dm<DstD, X, C, DstS, DstElem>
where
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    L: ConstMapping + 'static,
    G: ConstMapping + 'static,
    TrfElem: ActTrfElem,
    WtElem: WeightDmElem,
    ActSc: ConstMapping,
    WtSc: ConstMapping,
    DstElem: ConstMapping + 'static,
{
    type O<W> = <W as WeightDmElem>::Out;
    type I<T> = <T as ActTrfElem>::TrfRows;
    type K<T> = <T as ActTrfElem>::K;
    type Po<W, T> = Symbol<PacketPo<W, T, 1>>;
    type KStep<W, T> = Symbol<PacketKStep<W, T, 1>>;

    Packet::<WtElem, TrfElem, 1>::check::<L>();
    Check::check_packet::<
        C,
        S,
        DstS,
        G,
        O<WtElem>,
        I<TrfElem>,
        L,
        K<TrfElem>,
        DstElem,
        Po<WtElem, TrfElem>,
        KStep<WtElem, TrfElem>,
        1,
        64,
    >();
    Check::check_scales_dst::<
        Fp8Channel,
        DstS,
        G,
        m![{ I<TrfElem> }, { L }],
        O<WtElem>,
        K<TrfElem>,
        ActSc,
        WtSc,
        KStep<WtElem, TrfElem>,
    >();
    finish_channel_act(device, wt.view(), act, act_sc, wt_sc)
}

fn finish_block<DstD, X, C, S, DstS, G, O, I, L, DstElem, K, ActSc, WtSc>(
    device: &mut Device,
    dm: DmTensorView<'_, f8e4m3, X, C, S, Pair<G, Pair<O, K>>>,
    trf: &PairTrf<X, C, S, L, G, I, K>,
    act_sc: &Vrf<f32, X, C, S, ActSc>,
    wt_sc: &Vrf<f32, X, C, S, WtSc>,
) -> Dm<DstD, X, C, DstS, DstElem>
where
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    G: ConstMapping + 'static,
    O: ConstMapping + 'static,
    I: ConstMapping + 'static,
    L: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
    K: AxisFactor + 'static,
    ActSc: M,
    WtSc: M,
{
    if const { Check::is_natural::<G, O, I, L, DstElem>() } {
        run_block_unpacked(device, dm, trf, act_sc, wt_sc)
    } else {
        type Nat<G, O, I, L> = m![{ G }, { O }, { I }, { L }];
        let tmp: Dm<DstD, X, C, DstS, Nat<G, O, I, L>> =
            run_block_unpacked(device, dm, trf, act_sc, wt_sc);
        let mut out = DmTensor::new();
        DstD::transpose_dm::<_, _, _, O, m![{ G }, { I }], L, _, _>(
            device,
            tmp.view(),
            out.view_mut(),
        );
        out
    }
}

fn finish_channel<DstD, X, C, S, DstS, G, O, I, L, DstElem, K, ActSc, WtSc>(
    device: &mut Device,
    dm: DmTensorView<'_, f8e4m3, X, C, S, Pair<G, Pair<O, K>>>,
    trf: &PairTrf<X, C, S, L, G, I, K>,
    act_sc: &Vrf<f32, X, C, DstS, ActSc>,
    wt_sc: &Vrf<f32, X, C, DstS, WtSc>,
) -> Dm<DstD, X, C, DstS, DstElem>
where
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    G: ConstMapping + 'static,
    O: ConstMapping + 'static,
    I: ConstMapping + 'static,
    L: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
    K: AxisFactor + 'static,
    ActSc: M,
    WtSc: M,
{
    if const { Check::is_natural::<G, O, I, L, DstElem>() } {
        run_channel_unpacked(device, dm, trf, act_sc, wt_sc)
    } else {
        type Nat<G, O, I, L> = m![{ G }, { O }, { I }, { L }];
        let tmp: Dm<DstD, X, C, DstS, Nat<G, O, I, L>> =
            run_channel_unpacked(device, dm, trf, act_sc, wt_sc);
        let mut out = DmTensor::new();
        DstD::transpose_dm::<_, _, _, O, m![{ G }, { I }], L, _, _>(
            device,
            tmp.view(),
            out.view_mut(),
        );
        out
    }
}

fn finish_block_act<DstD, X, C, S, DstS, G, WtElem, TrfElem, L, DstElem, ActSc, WtSc>(
    device: &mut Device,
    dm: DmTensorView<'_, f8e4m3, X, C, S, Pair<G, WtElem>>,
    trf: &Trf<f8e4m3, X, C, S, L, Pair<G, TrfElem>>,
    act_sc: &Vrf<f32, X, C, S, ActSc>,
    wt_sc: &Vrf<f32, X, C, S, WtSc>,
) -> Dm<DstD, X, C, DstS, DstElem>
where
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    G: ConstMapping + 'static,
    WtElem: WeightDmElem,
    TrfElem: ActTrfElem,
    L: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
    ActSc: M,
    WtSc: M,
{
    type O<W> = <W as WeightDmElem>::Out;
    type I<T> = <T as ActTrfElem>::TrfRows;
    type Po<W, T> = Symbol<PacketPo<W, T, 1>>;

    if const { Packet::<WtElem, TrfElem, 1>::is_packed() } {
        if const {
            Check::is_packed::<G, O<WtElem>, I<TrfElem>, L, DstElem>(
                Packet::<WtElem, TrfElem, 1>::resolve().0,
            )
        } {
            run_block_packed(device, dm, trf, act_sc, wt_sc)
        } else {
            type PktNat<G, W, T, L> =
                m![{ G }, { O<W> } / ({ Po<W, T> }), { I<T> }, { O<W> } % ({ Po<W, T> }), { L }];
            let tmp: Dm<DstD, X, C, DstS, PktNat<G, WtElem, TrfElem, L>> =
                run_block_packed(device, dm, trf, act_sc, wt_sc);
            let mut out = DmTensor::new();
            if const { Check::is_natural::<G, O<WtElem>, I<TrfElem>, L, DstElem>() } {
                Stage::reorder_major::<DstD, _, _, _, m![{ G }, { O<WtElem> }], I<TrfElem>, L, _, _>(
                    device,
                    tmp.view(),
                    out.view_mut(),
                );
            } else {
                DstD::transpose_dm::<_, _, _, O<WtElem>, m![{ G }, { I<TrfElem> }], L, _, _>(
                    device,
                    tmp.view(),
                    out.view_mut(),
                );
            }
            out
        }
    } else if const { Check::is_natural::<G, O<WtElem>, I<TrfElem>, L, DstElem>() } {
        run_block_unpacked(device, dm, trf, act_sc, wt_sc)
    } else {
        type Nat<G, O, I, L> = m![{ G }, { O }, { I }, { L }];
        type NatDm<D, X, C, S, G, O, I, L> = Dm<D, X, C, S, Nat<G, O, I, L>>;
        let tmp: NatDm<DstD, X, C, DstS, G, O<WtElem>, I<TrfElem>, L> =
            run_block_unpacked(device, dm, trf, act_sc, wt_sc);
        let mut out = DmTensor::new();
        DstD::transpose_dm::<_, _, _, O<WtElem>, m![{ G }, { I<TrfElem> }], L, _, _>(
            device,
            tmp.view(),
            out.view_mut(),
        );
        out
    }
}

fn finish_channel_act<DstD, X, C, S, DstS, G, WtElem, TrfElem, L, DstElem, ActSc, WtSc>(
    device: &mut Device,
    dm: DmTensorView<'_, f8e4m3, X, C, S, Pair<G, WtElem>>,
    trf: &Trf<f8e4m3, X, C, S, L, Pair<G, TrfElem>>,
    act_sc: &Vrf<f32, X, C, DstS, ActSc>,
    wt_sc: &Vrf<f32, X, C, DstS, WtSc>,
) -> Dm<DstD, X, C, DstS, DstElem>
where
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    G: ConstMapping + 'static,
    WtElem: WeightDmElem,
    TrfElem: ActTrfElem,
    L: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
    ActSc: M,
    WtSc: M,
{
    type O<W> = <W as WeightDmElem>::Out;
    type I<T> = <T as ActTrfElem>::TrfRows;
    type K<T> = <T as ActTrfElem>::K;
    type Po<W, T> = Symbol<PacketPo<W, T, 1>>;
    type Pk<W, T> = Symbol<PacketPk<W, T, 1>>;
    type FPo<W, T> = Symbol<FetchPo<W, T, 1>>;
    type PktTime<G, W, T> = m![
        { G },
        { O<W> } / ({ Po<W, T> }),
        { I<T> },
        { O<W> } % ({ Po<W, T> })
    ];
    type FetchT<G, W, T> = m![
        { G },
        { O<W> } / ({ Po<W, T> }),
        { K<T> } / ({ Pk<W, T> }),
        { O<W> } % ({ Po<W, T> }) / ({ FPo<W, T> })
    ];
    type FetchP<W, T> = m![{ O<W> } % ({ FPo<W, T> }), { K<T> } % ({ Pk<W, T> })];
    type OuterT<G, W, T> = m![
        { G },
        { O<W> } / ({ Po<W, T> }),
        { K<T> } / ({ Pk<W, T> }),
        { I<T> }
    ];
    type OuterP<W, T> = m![{ O<W> } % ({ Po<W, T> }), { K<T> } % ({ Pk<W, T> })];
    type TimeT<G, W, T> = m![{ G }, { O<W> } / ({ Po<W, T> }), { I<T> }];
    type RowSize<W, L, D> = Symbol<ActDstRows<O<W>, L, D>>;
    type OutSize<W, L, D> = Symbol<ActDstOut<O<W>, L, D>>;
    type DstRowsRow<W, L, D> = m![{ D } / ({ OutSize<W, L, D> })];
    type DstRowsCol<W, L, D> = m![{ D } % ({ RowSize<W, L, D> })];
    type DstTrfRow<W, L, D> = m![{ DstRowsRow<W, L, D> } / ({ Symbol<SizeOf<L>> })];
    type DstTrfCol<W, L, D> = m![{ DstRowsCol<W, L, D> } / ({ Symbol<SizeOf<L>> })];
    type DstOutRow<W, L, D> = m![{ D } % ({ OutSize<W, L, D> })];
    type DstOutCol<W, L, D> = m![{ D } / ({ RowSize<W, L, D> })];

    if const { Packet::<WtElem, TrfElem, 1>::is_packed() } {
        if const {
            Check::is_packed::<G, O<WtElem>, I<TrfElem>, L, DstElem>(
                Packet::<WtElem, TrfElem, 1>::resolve().0,
            )
        } {
            run_channel_packed(device, dm, trf, act_sc, wt_sc)
        } else if const {
            G::SIZE == 1
                && !S::MAP.eq(DstS::MAP)
                && !Check::is_natural::<G, O<WtElem>, I<TrfElem>, L, DstElem>()
        } {
            let lane = device
                .main
                .begin(dm)
                .fetch::<FetchT<G, WtElem, TrfElem>, FetchP<WtElem, TrfElem>>()
                .collect::<FetchT<G, WtElem, TrfElem>, FetchP<WtElem, TrfElem>>()
                .contract_outer::<OuterT<G, WtElem, TrfElem>, OuterP<WtElem, TrfElem>, _, _, _>(trf)
                .contract_packet::<m![{ O<WtElem> } % ({ Po<WtElem, TrfElem> })]>()
                .contract_time::<TimeT<G, WtElem, TrfElem>>()
                .contract_lane::<PktTime<G, WtElem, TrfElem>, L>(LaneMode::Interleaved);

            let mut out = DmTensor::new();
            if const {
                Layout::packed_act::<O<WtElem>, I<TrfElem>, L, DstElem>(
                    Packet::<WtElem, TrfElem, 1>::resolve().0,
                )
            } {
                type PackedRed<D, L> = m![{ D } / ({ Symbol<SizeOf<L>> })];
                ChannelScale::reduced_view::<_, _, _, _, _, _, PackedRed<DstElem, L>, _, _, _, _>(
                    lane,
                    act_sc,
                    wt_sc,
                    out.view_mut(),
                );
            } else if const { Layout::act_out_major::<L, DstElem>() } {
                if const { DstTrfCol::<WtElem, L, DstElem>::SIZE == 1 } {
                    type ColRed1<W, T, L, D> = m![
                        { DstOutCol<W, L, D> } / ({ Po<W, T> }),
                        { DstOutCol<W, L, D> } % ({ Po<W, T> })
                    ];
                    ChannelScale::reduced_view::<
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                        ColRed1<WtElem, TrfElem, L, DstElem>,
                        _,
                        _,
                        _,
                        _,
                    >(lane, act_sc, wt_sc, out.view_mut());
                } else {
                    type ColRed<W, T, L, D> = m![
                        { DstOutCol<W, L, D> } / ({ Po<W, T> }),
                        { DstTrfCol<W, L, D> },
                        { DstOutCol<W, L, D> } % ({ Po<W, T> })
                    ];
                    type ColTmpE<W, T, L, D> = m![{ ColRed<W, T, L, D> }, { L }];
                    let mut tmp: Dm<DstD, X, C, DstS, ColTmpE<WtElem, TrfElem, L, DstElem>> =
                        DmTensor::new();
                    ChannelScale::reduced_view::<
                        _,
                        _,
                        _,
                        _,
                        _,
                        _,
                        ColRed<WtElem, TrfElem, L, DstElem>,
                        _,
                        _,
                        _,
                        _,
                    >(lane, act_sc, wt_sc, tmp.view_mut());
                    Stage::reorder_major::<
                        DstD,
                        _,
                        _,
                        _,
                        DstOutCol<WtElem, L, DstElem>,
                        DstTrfCol<WtElem, L, DstElem>,
                        L,
                        _,
                        _,
                    >(device, tmp.view(), out.view_mut());
                }
            } else if const { Layout::scatter_transpose::<DstD, O<WtElem>, L, DstElem>(true) } {
                type RowRed<W, T, L, D> = m![
                    { DstOutRow<W, L, D> } / ({ Po<W, T> }),
                    { DstTrfRow<W, L, D> },
                    { DstOutRow<W, L, D> } % ({ Po<W, T> })
                ];
                type RowTmpE<W, T, L, D> = m![{ RowRed<W, T, L, D> }, { L }];
                let mut tmp: Dm<DstD, X, C, DstS, RowTmpE<WtElem, TrfElem, L, DstElem>> =
                    DmTensor::new();
                ChannelScale::reduced_view::<
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    RowRed<WtElem, TrfElem, L, DstElem>,
                    _,
                    _,
                    _,
                    _,
                >(lane, act_sc, wt_sc, tmp.view_mut());
                DstD::transpose_dm::<
                    _,
                    _,
                    _,
                    DstOutRow<WtElem, L, DstElem>,
                    DstTrfRow<WtElem, L, DstElem>,
                    L,
                    _,
                    _,
                >(device, tmp.view(), out.view_mut());
            } else {
                type RowRed1<W, T, L, D> = m![
                    { DstOutRow<W, L, D> } / ({ Po<W, T> }),
                    { DstOutRow<W, L, D> } % ({ Po<W, T> })
                ];
                ChannelScale::reduced_transposed::<
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    RowRed1<WtElem, TrfElem, L, DstElem>,
                    _,
                    _,
                    _,
                    DstOutRow<WtElem, L, DstElem>,
                    m![1],
                    _,
                >(lane, act_sc, wt_sc, out.view_mut());
            }
            out
        } else {
            type PktNat<G, W, T, L> =
                m![{ G }, { O<W> } / ({ Po<W, T> }), { I<T> }, { O<W> } % ({ Po<W, T> }), { L }];
            let tmp: Dm<DstD, X, C, DstS, PktNat<G, WtElem, TrfElem, L>> =
                run_channel_packed(device, dm, trf, act_sc, wt_sc);
            let mut out = DmTensor::new();
            if const { Check::is_natural::<G, O<WtElem>, I<TrfElem>, L, DstElem>() } {
                Stage::reorder_major::<DstD, _, _, _, m![{ G }, { O<WtElem> }], I<TrfElem>, L, _, _>(
                    device,
                    tmp.view(),
                    out.view_mut(),
                );
            } else {
                DstD::transpose_dm::<_, _, _, O<WtElem>, m![{ G }, { I<TrfElem> }], L, _, _>(
                    device,
                    tmp.view(),
                    out.view_mut(),
                );
            }
            out
        }
    } else if const { Check::is_natural::<G, O<WtElem>, I<TrfElem>, L, DstElem>() } {
        run_channel_unpacked(device, dm, trf, act_sc, wt_sc)
    } else {
        type Nat<G, O, I, L> = m![{ G }, { O }, { I }, { L }];
        type NatDm<D, X, C, S, G, O, I, L> = Dm<D, X, C, S, Nat<G, O, I, L>>;
        let tmp: NatDm<DstD, X, C, DstS, G, O<WtElem>, I<TrfElem>, L> =
            run_channel_unpacked(device, dm, trf, act_sc, wt_sc);
        let mut out = DmTensor::new();
        DstD::transpose_dm::<_, _, _, O<WtElem>, m![{ G }, { I<TrfElem> }], L, _, _>(
            device,
            tmp.view(),
            out.view_mut(),
        );
        out
    }
}

fn run_block_packed<DstD, X, C, S, DstS, G, WtElem, TrfElem, L, OutE, ActSc, WtSc>(
    device: &mut Device,
    dm: DmTensorView<'_, f8e4m3, X, C, S, Pair<G, WtElem>>,
    trf: &Trf<f8e4m3, X, C, S, L, Pair<G, TrfElem>>,
    act_sc: &Vrf<f32, X, C, S, ActSc>,
    wt_sc: &Vrf<f32, X, C, S, WtSc>,
) -> Dm<DstD, X, C, DstS, OutE>
where
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    G: M,
    WtElem: WeightDmElem,
    TrfElem: ActTrfElem,
    L: M,
    OutE: M,
    ActSc: M,
    WtSc: M,
{
    type O<W> = <W as WeightDmElem>::Out;
    type I<T> = <T as ActTrfElem>::TrfRows;
    type K<T> = <T as ActTrfElem>::K;
    type Po<W, T> = Symbol<PacketPo<W, T, 1>>;
    type Pk<W, T> = Symbol<PacketPk<W, T, 1>>;
    type FPo<W, T> = Symbol<FetchPo<W, T, 1>>;

    if const { K::<TrfElem>::SIZE > 128 } {
        type Bg<K> = Symbol<BlockGroup<K>>;
        type PackedPartials<X, C, S, G, W, T, L> = Dm<
            f32,
            X,
            C,
            S,
            m![
                { G },
                { O<W> } / ({ Po<W, T> }),
                { K<T> } / ({ Bg<K<T>> }),
                { I<T> },
                { O<W> } % ({ Po<W, T> }),
                { L }
            ],
        >;
        let partials: PackedPartials<X, C, S, G, WtElem, TrfElem, L> = device
            .main
            .begin(dm)
            .fetch::<
                m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Pk<WtElem, TrfElem> }), { O<WtElem> } % ({ Po<WtElem, TrfElem> }) / ({ FPo<WtElem, TrfElem> })],
                m![{ O<WtElem> } % ({ FPo<WtElem, TrfElem> }), { K<TrfElem> } % ({ Pk<WtElem, TrfElem> })],
            >()
            .collect::<
                m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Pk<WtElem, TrfElem> }), { O<WtElem> } % ({ Po<WtElem, TrfElem> }) / ({ FPo<WtElem, TrfElem> })],
                m![{ O<WtElem> } % ({ FPo<WtElem, TrfElem> }), { K<TrfElem> } % ({ Pk<WtElem, TrfElem> })],
            >()
            .contract_outer::<
                m![
                    { G },
                    { O<WtElem> } / ({ Po<WtElem, TrfElem> }),
                    { K<TrfElem> } / ({ Bg<K<TrfElem>> }),
                    { K<TrfElem> } % ({ Bg<K<TrfElem>> }) / ({ Pk<WtElem, TrfElem> }),
                    { I<TrfElem> }
                ],
                m![{ O<WtElem> } % ({ Po<WtElem, TrfElem> }), { K<TrfElem> } % ({ Pk<WtElem, TrfElem> })],
                _,
                _,
                _,
            >(trf)
            .contract_packet::<m![{ O<WtElem> } % ({ Po<WtElem, TrfElem> })]>()
            .contract_time::<
                m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Bg<K<TrfElem>> }), { I<TrfElem> }],
            >()
            .contract_lane::<
                m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Bg<K<TrfElem>> }), { I<TrfElem> }, { O<WtElem> } % ({ Po<WtElem, TrfElem> })],
                L,
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Bg<K<TrfElem>> }), { I<TrfElem> }, { O<WtElem> } % ({ Po<WtElem, TrfElem> }), { L } / 4],
                m![{ L } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act_sc)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), wt_sc)
            .vector_widen_concat::<
                m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Bg<K<TrfElem>> }), { I<TrfElem> }, { O<WtElem> } % ({ Po<WtElem, TrfElem> })],
                L,
            >()
            .vector_final()
            .commit_trim::<L>()
            .commit();
        let widened = device
            .main
            .begin(partials.view())
            .fetch::<
                m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { I<TrfElem> }, { O<WtElem> } % ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Bg<K<TrfElem>> })],
                L,
            >()
            .collect::<
                m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { I<TrfElem> }, { O<WtElem> } % ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Bg<K<TrfElem>> })],
                L,
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { I<TrfElem> }, { O<WtElem> } % ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Bg<K<TrfElem>> }), { L } / 4],
                m![{ L } % 4],
            >()
            .vector_intra_slice_reduce::<
                <K<TrfElem> as AxisFactor>::Axis,
                m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { I<TrfElem> }, { O<WtElem> } % ({ Po<WtElem, TrfElem> }), { L } / 4],
                m![{ L } % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<
                m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { I<TrfElem> }, { O<WtElem> } % ({ Po<WtElem, TrfElem> })],
                L,
            >();
        return commit_widen(widened);
    }
    let widened = device
        .main
        .begin(dm)
        .fetch::<
            m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Pk<WtElem, TrfElem> }), { O<WtElem> } % ({ Po<WtElem, TrfElem> }) / ({ FPo<WtElem, TrfElem> })],
            m![{ O<WtElem> } % ({ FPo<WtElem, TrfElem> }), { K<TrfElem> } % ({ Pk<WtElem, TrfElem> })],
        >()
        .collect::<
            m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Pk<WtElem, TrfElem> }), { O<WtElem> } % ({ Po<WtElem, TrfElem> }) / ({ FPo<WtElem, TrfElem> })],
            m![{ O<WtElem> } % ({ FPo<WtElem, TrfElem> }), { K<TrfElem> } % ({ Pk<WtElem, TrfElem> })],
        >()
        .contract_outer::<
            m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Pk<WtElem, TrfElem> }), { I<TrfElem> }],
            m![{ O<WtElem> } % ({ Po<WtElem, TrfElem> }), { K<TrfElem> } % ({ Pk<WtElem, TrfElem> })],
            _,
            _,
            _,
        >(trf)
        .contract_packet::<m![{ O<WtElem> } % ({ Po<WtElem, TrfElem> })]>()
        .contract_time::<m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { I<TrfElem> }]>()
        .contract_lane::<
            m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { I<TrfElem> }, { O<WtElem> } % ({ Po<WtElem, TrfElem> })],
            L,
        >(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { I<TrfElem> }, { O<WtElem> } % ({ Po<WtElem, TrfElem> }), { L } / 4],
            m![{ L } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act_sc)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), wt_sc)
        .vector_widen_concat::<
            m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { I<TrfElem> }, { O<WtElem> } % ({ Po<WtElem, TrfElem> })],
            L,
        >();
    commit_widen(widened)
}

fn run_channel_packed<DstD, X, C, S, DstS, G, WtElem, TrfElem, L, OutE, ActSc, WtSc>(
    device: &mut Device,
    dm: DmTensorView<'_, f8e4m3, X, C, S, Pair<G, WtElem>>,
    trf: &Trf<f8e4m3, X, C, S, L, Pair<G, TrfElem>>,
    act_sc: &Vrf<f32, X, C, DstS, ActSc>,
    wt_sc: &Vrf<f32, X, C, DstS, WtSc>,
) -> Dm<DstD, X, C, DstS, OutE>
where
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    G: M,
    WtElem: WeightDmElem,
    TrfElem: ActTrfElem,
    L: M,
    OutE: M,
    ActSc: M,
    WtSc: M,
{
    type O<W> = <W as WeightDmElem>::Out;
    type I<T> = <T as ActTrfElem>::TrfRows;
    type K<T> = <T as ActTrfElem>::K;
    type Po<W, T> = Symbol<PacketPo<W, T, 1>>;
    type Pk<W, T> = Symbol<PacketPk<W, T, 1>>;
    type FPo<W, T> = Symbol<FetchPo<W, T, 1>>;
    type PktTime<G, W, T> =
        m![{ G }, { O<W> } / ({ Po<W, T> }), { I<T> }, { O<W> } % ({ Po<W, T> })];

    let lane = device
        .main
        .begin(dm)
        .fetch::<
            m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Pk<WtElem, TrfElem> }), { O<WtElem> } % ({ Po<WtElem, TrfElem> }) / ({ FPo<WtElem, TrfElem> })],
            m![{ O<WtElem> } % ({ FPo<WtElem, TrfElem> }), { K<TrfElem> } % ({ Pk<WtElem, TrfElem> })],
        >()
        .collect::<
            m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Pk<WtElem, TrfElem> }), { O<WtElem> } % ({ Po<WtElem, TrfElem> }) / ({ FPo<WtElem, TrfElem> })],
            m![{ O<WtElem> } % ({ FPo<WtElem, TrfElem> }), { K<TrfElem> } % ({ Pk<WtElem, TrfElem> })],
        >()
        .contract_outer::<
            m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { K<TrfElem> } / ({ Pk<WtElem, TrfElem> }), { I<TrfElem> }],
            m![{ O<WtElem> } % ({ Po<WtElem, TrfElem> }), { K<TrfElem> } % ({ Pk<WtElem, TrfElem> })],
            _,
            _,
            _,
        >(trf)
        .contract_packet::<m![{ O<WtElem> } % ({ Po<WtElem, TrfElem> })]>()
        .contract_time::<m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { I<TrfElem> }]>()
        .contract_lane::<PktTime<G, WtElem, TrfElem>, L>(LaneMode::Interleaved);
    let mut out = DmTensor::new();
    if const { S::MAP.eq(DstS::MAP) } {
        type RawDm<X, C, S, G, W, T, L> = Dm<f32, X, C, S, m![{ PktTime<G, W, T> }, { L }]>;
        let mut raw: RawDm<X, C, DstS, G, WtElem, TrfElem, L> = DmTensor::new();
        f32::commit_view(lane, raw.view_mut());
        ChannelScale::raw_view(&mut device.main, raw.view(), act_sc, wt_sc, out.view_mut());
    } else {
        ChannelScale::reduced_view::<_, _, _, _, _, _, PktTime<G, WtElem, TrfElem>, _, _, _, _>(
            lane,
            act_sc,
            wt_sc,
            out.view_mut(),
        );
    }
    out
}

fn run_block_unpacked<DstD, X, C, S, DstS, G, WtElem, TrfElem, L, OutE, ActSc, WtSc>(
    device: &mut Device,
    dm: DmTensorView<'_, f8e4m3, X, C, S, Pair<G, WtElem>>,
    trf: &Trf<f8e4m3, X, C, S, L, Pair<G, TrfElem>>,
    act_sc: &Vrf<f32, X, C, S, ActSc>,
    wt_sc: &Vrf<f32, X, C, S, WtSc>,
) -> Dm<DstD, X, C, DstS, OutE>
where
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    G: M,
    WtElem: WeightDmElem,
    TrfElem: ActTrfElem,
    L: M,
    OutE: M,
    ActSc: M,
    WtSc: M,
{
    type O<W> = <W as WeightDmElem>::Out;
    type I<T> = <T as ActTrfElem>::TrfRows;
    type K<T> = <T as ActTrfElem>::K;

    if const { K::<TrfElem>::SIZE > 128 } {
        type Bg<K> = Symbol<BlockGroup<K>>;
        type UnpackedPartials<X, C, S, G, W, T, L> =
            Dm<f32, X, C, S, m![{ G }, { O<W> }, { K<T> } / ({ Bg<K<T>> }), { I<T> }, { L }]>;
        let partials: UnpackedPartials<X, C, S, G, WtElem, TrfElem, L> = device
            .main
            .begin(dm)
            .fetch::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
            .collect::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
            .contract_outer::<
                m![
                    { G },
                    { O<WtElem> },
                    { K<TrfElem> } / ({ Bg<K<TrfElem>> }),
                    { K<TrfElem> } % ({ Bg<K<TrfElem>> }) / 64,
                    { I<TrfElem> }
                ],
                m![{ K<TrfElem> } % 64],
                _,
                _,
                _,
            >(trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / ({ Bg<K<TrfElem>> }), { I<TrfElem> }]>()
            .contract_lane::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / ({ Bg<K<TrfElem>> }), { I<TrfElem> }], L>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ G }, { O<WtElem> }, { K<TrfElem> } / ({ Bg<K<TrfElem>> }), { I<TrfElem> }, { L } / 4],
                m![{ L } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act_sc)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), wt_sc)
            .vector_widen_concat::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / ({ Bg<K<TrfElem>> }), { I<TrfElem> }], L>()
            .vector_final()
            .commit_trim::<L>()
            .commit();
        let widened = device
            .main
            .begin(partials.view())
            .fetch::<m![{ G }, { O<WtElem> }, { I<TrfElem> }, { K<TrfElem> } / ({ Bg<K<TrfElem>> })], L>()
            .collect::<m![{ G }, { O<WtElem> }, { I<TrfElem> }, { K<TrfElem> } / ({ Bg<K<TrfElem>> })], L>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ G }, { O<WtElem> }, { I<TrfElem> }, { K<TrfElem> } / ({ Bg<K<TrfElem>> }), { L } / 4],
                m![{ L } % 4],
            >()
            .vector_intra_slice_reduce::<
                <K<TrfElem> as AxisFactor>::Axis,
                m![{ G }, { O<WtElem> }, { I<TrfElem> }, { L } / 4],
                m![{ L } % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![{ G }, { O<WtElem> }, { I<TrfElem> }], L>();
        return commit_widen(widened);
    }
    let widened = device
        .main
        .begin(dm)
        .fetch::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
        .collect::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
        .contract_outer::<
            m![{ G }, { O<WtElem> }, { K<TrfElem> } / 64, { I<TrfElem> }],
            m![{ K<TrfElem> } % 64],
            _,
            _,
            _,
        >(trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ G }, { O<WtElem> }, { I<TrfElem> }]>()
        .contract_lane::<m![{ G }, { O<WtElem> }, { I<TrfElem> }], L>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ G }, { O<WtElem> }, { I<TrfElem> }, { L } / 4], m![{ L } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act_sc)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), wt_sc)
        .vector_widen_concat::<m![{ G }, { O<WtElem> }, { I<TrfElem> }], L>();
    commit_widen(widened)
}

fn run_channel_unpacked<DstD, X, C, S, DstS, G, WtElem, TrfElem, L, OutE, ActSc, WtSc>(
    device: &mut Device,
    dm: DmTensorView<'_, f8e4m3, X, C, S, Pair<G, WtElem>>,
    trf: &Trf<f8e4m3, X, C, S, L, Pair<G, TrfElem>>,
    act_sc: &Vrf<f32, X, C, DstS, ActSc>,
    wt_sc: &Vrf<f32, X, C, DstS, WtSc>,
) -> Dm<DstD, X, C, DstS, OutE>
where
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    G: M,
    WtElem: WeightDmElem,
    TrfElem: ActTrfElem,
    L: M,
    OutE: M,
    ActSc: M,
    WtSc: M,
{
    type O<W> = <W as WeightDmElem>::Out;
    type I<T> = <T as ActTrfElem>::TrfRows;
    type K<T> = <T as ActTrfElem>::K;
    type TimeE<G, W, T> = m![{ G }, { O<W> }, { I<T> }];

    let lane = device
        .main
        .begin(dm)
        .fetch::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
        .collect::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
        .contract_outer::<
            m![{ G }, { O<WtElem> }, { K<TrfElem> } / 64, { I<TrfElem> }],
            m![{ K<TrfElem> } % 64],
            _,
            _,
            _,
        >(trf)
        .contract_packet::<m![1]>()
        .contract_time::<TimeE<G, WtElem, TrfElem>>()
        .contract_lane::<TimeE<G, WtElem, TrfElem>, L>(LaneMode::Interleaved);
    let mut out = DmTensor::new();
    if const { S::MAP.eq(DstS::MAP) } {
        type RawDm<X, C, S, G, W, T, L> = Dm<f32, X, C, S, m![{ TimeE<G, W, T> }, { L }]>;
        let mut raw: RawDm<X, C, DstS, G, WtElem, TrfElem, L> = DmTensor::new();
        f32::commit_view(lane, raw.view_mut());
        ChannelScale::raw_view(&mut device.main, raw.view(), act_sc, wt_sc, out.view_mut());
    } else {
        ChannelScale::reduced_view::<_, _, _, _, _, _, TimeE<G, WtElem, TrfElem>, _, _, _, _>(
            lane,
            act_sc,
            wt_sc,
            out.view_mut(),
        );
    }
    out
}
