//! Batched BF16 and format-explicit split-scaled FP8 `Contract` ports preserving group digit `G`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    ActDstOutSize, ActDstRowsSize, ActTrfElem, Contract, ContractScalar, FetchPo, PacketKStep,
    PacketPk, PacketPo, WeightDmElem, act_out_major, check_packet, fp8_channel, is_packed_act_dst,
    is_packed_packet, needs_act_transpose, reorder_out_major, resolve_packet,
};
use crate::Op;
use crate::ops::method::{Direct, Main};
use crate::ops::scaled::{Fp8Block, Fp8Channel};
use crate::ops::transfer::{AxisFactor, ConstMapping, SizeOf};

mod bf16;
pub(crate) mod check;
use check::{
    check_layout, check_layout_packet, check_split_scales, check_split_scales_dst, is_natural,
    is_packed_natural,
};

struct BlockGroup<K>(PhantomData<fn() -> K>);

impl<K> Clone for BlockGroup<K> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<K> core::fmt::Debug for BlockGroup<K> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("BlockGroup")
    }
}

impl<K: M + 'static> AxisName for BlockGroup<K> {
    const NAME: Ident = Ident::new("BlockGroup");
    const SIZE: usize = if K::SIZE > 128 { 128 } else { 64 };
}

pub(super) type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;
pub(super) type Trf<D, X, C, S, L, E> = TrfTensor<D, X, C, S, L, E>;
type Vrf<D, X, C, S, E> = VrfTensor<D, X, C, S, E>;
type Widen<'a, X, C, S, T, L> = VectorTensor<
    'a,
    { Tu::Main },
    stage::Widen,
    f32,
    X,
    C,
    S,
    T,
    L,
    Fresh,
    { stage::VeOrder::IntraFirst },
>;

fn commit_widen<DstD, X, C, S, DstS, T, L, E>(
    stream: Widen<'_, X, C, S, T, L>,
) -> Dm<DstD, X, C, DstS, E>
where
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    T: M,
    L: M,
    E: M,
{
    if const { S::MAP.eq(DstS::MAP) } {
        let mut out = DmTensor::new();
        DstD::commit_view(stream.vector_final(), out.view_mut());
        out
    } else {
        DstD::commit_owned(
            stream
                .vector_inter_slice_reduce::<DstS, T>(InterSliceReduceOpF32::Add)
                .vector_final(),
        )
    }
}

fn run_fp8_block_natural<DstD, X, C, S, DstS, G, O, I, L, OutE, K, ActSc, WtSc>(
    d: &mut Device,
    dm: DmTensorView<'_, f8e4m3, X, C, S, Pair<G, Pair<O, K>>>,
    trf: &Trf<f8e4m3, X, C, S, L, Pair<G, Pair<I, K>>>,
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
    O: M,
    I: M,
    L: M,
    OutE: M,
    K: AxisFactor + 'static,
    ActSc: M,
    WtSc: M,
{
    if const { K::SIZE > 128 } {
        type Bg<K> = Symbol<BlockGroup<K>>;
        let p: Dm<f32, X, C, S, m![{ G }, { O }, { K } / ({ Bg<K> }), { I }, { L }]> = d
            .main
            .begin(dm)
            .fetch::<m![{ G }, { O }, { K } / 32], m![{ K } % 32]>()
            .collect::<m![{ G }, { O }, { K } / 32], m![{ K } % 32]>()
            .contract_outer::<
                m![{ G }, { O }, { K } / ({ Bg<K> }), { K } % ({ Bg<K> }) / 64, { I }],
                m![{ K } % 64],
                _, _, _,
            >(trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ G }, { O }, { K } / ({ Bg<K> }), { I }]>()
            .contract_lane::<m![{ G }, { O }, { K } / ({ Bg<K> }), { I }], L>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ G }, { O }, { K } / ({ Bg<K> }), { I }, { L } / 4],
                m![{ L } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act_sc)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), wt_sc)
            .vector_widen_concat::<m![{ G }, { O }, { K } / ({ Bg<K> }), { I }], L>()
            .vector_final()
            .commit_trim::<L>()
            .commit();
        let w = d
            .main
            .begin(p.view())
            .fetch::<m![{ G }, { O }, { I }, { K } / ({ Bg<K> })], L>()
            .collect::<m![{ G }, { O }, { I }, { K } / ({ Bg<K> })], L>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ G }, { O }, { I }, { K } / ({ Bg<K> }), { L } / 4],
                m![{ L } % 4],
            >()
            .vector_intra_slice_reduce::<
                K::Axis,
                m![{ G }, { O }, { I }, { L } / 4],
                m![{ L } % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![{ G }, { O }, { I }], L>();
        return commit_widen(w);
    }
    let w = d
        .main
        .begin(dm)
        .fetch::<m![{ G }, { O }, { K } / 32], m![{ K } % 32]>()
        .collect::<m![{ G }, { O }, { K } / 32], m![{ K } % 32]>()
        .contract_outer::<m![{ G }, { O }, { K } / 64, { I }], m![{ K } % 64], _, _, _>(trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ G }, { O }, { I }]>()
        .contract_lane::<m![{ G }, { O }, { I }], L>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ G }, { O }, { I }, { L } / 4], m![{ L } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act_sc)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), wt_sc)
        .vector_widen_concat::<m![{ G }, { O }, { I }], L>();
    commit_widen(w)
}

fn run_fp8_channel_natural<DstD, X, C, S, DstS, G, O, I, L, OutE, K, ActSc, WtSc>(
    d: &mut Device,
    dm: DmTensorView<'_, f8e4m3, X, C, S, Pair<G, Pair<O, K>>>,
    trf: &Trf<f8e4m3, X, C, S, L, Pair<G, Pair<I, K>>>,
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
    O: M,
    I: M,
    L: M,
    OutE: M,
    K: AxisFactor + 'static,
    ActSc: M,
    WtSc: M,
{
    let lane = d
        .main
        .begin(dm)
        .fetch::<m![{ G }, { O }, { K } / 32], m![{ K } % 32]>()
        .collect::<m![{ G }, { O }, { K } / 32], m![{ K } % 32]>()
        .contract_outer::<m![{ G }, { O }, { K } / 64, { I }], m![{ K } % 64], _, _, _>(trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ G }, { O }, { I }]>()
        .contract_lane::<m![{ G }, { O }, { I }], L>(LaneMode::Interleaved);
    if const { S::MAP.eq(DstS::MAP) } {
        let mut raw: Dm<f32, X, C, DstS, m![{ G }, { O }, { I }, { L }]> = DmTensor::new();
        f32::commit_view(lane, raw.view_mut());
        let scaled = d
            .main
            .begin(raw.view())
            .fetch::<m![{ G }, { O }, { I }], L>()
            .collect::<m![{ G }, { O }, { I }], L>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ G }, { O }, { I }, { L } / 4], m![{ L } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), wt_sc)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_sc)
            .vector_widen_concat::<m![{ G }, { O }, { I }], L>()
            .vector_final();
        DstD::commit_owned(scaled)
    } else {
        let scaled = lane
            .vector_init()
            .vector_inter_slice_reduce::<DstS, m![{ G }, { O }, { I }]>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ G }, { O }, { I }, { L } / 4], m![{ L } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), wt_sc)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_sc)
            .vector_widen_concat::<m![{ G }, { O }, { I }], L>()
            .vector_final();
        DstD::commit_owned(scaled)
    }
}

fn finish_fp8_block<DstD, X, C, S, DstS, G, O, I, L, DstElem, K, ActSc, WtSc>(
    d: &mut Device,
    dm: DmTensorView<'_, f8e4m3, X, C, S, Pair<G, Pair<O, K>>>,
    trf: &Trf<f8e4m3, X, C, S, L, Pair<G, Pair<I, K>>>,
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
    if const { is_natural::<G, O, I, L, DstElem>() } {
        run_fp8_block_natural(d, dm, trf, act_sc, wt_sc)
    } else {
        type Nat<G, O, I, L> = m![{ G }, { O }, { I }, { L }];
        let tmp: Dm<DstD, X, C, DstS, Nat<G, O, I, L>> =
            run_fp8_block_natural(d, dm, trf, act_sc, wt_sc);
        let mut out = DmTensor::new();
        DstD::transpose_dm::<_, _, _, O, m![{ G }, { I }], L, _, _>(d, tmp.view(), out.view_mut());
        out
    }
}

fn finish_fp8_channel<DstD, X, C, S, DstS, G, O, I, L, DstElem, K, ActSc, WtSc>(
    d: &mut Device,
    dm: DmTensorView<'_, f8e4m3, X, C, S, Pair<G, Pair<O, K>>>,
    trf: &Trf<f8e4m3, X, C, S, L, Pair<G, Pair<I, K>>>,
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
    if const { is_natural::<G, O, I, L, DstElem>() } {
        run_fp8_channel_natural(d, dm, trf, act_sc, wt_sc)
    } else {
        type Nat<G, O, I, L> = m![{ G }, { O }, { I }, { L }];
        let tmp: Dm<DstD, X, C, DstS, Nat<G, O, I, L>> =
            run_fp8_channel_natural(d, dm, trf, act_sc, wt_sc);
        let mut out = DmTensor::new();
        DstD::transpose_dm::<_, _, _, O, m![{ G }, { I }], L, _, _>(d, tmp.view(), out.view_mut());
        out
    }
}

fn run_fp8_block_packed<DstD, X, C, S, DstS, G, WtElem, TrfElem, L, OutE, ActSc, WtSc>(
    d: &mut Device,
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
        let p: Dm<
            f32,
            X,
            C,
            S,
            m![
                { G },
                { O<WtElem> } / ({ Po<WtElem, TrfElem> }),
                { K<TrfElem> } / ({ Bg<K<TrfElem>> }),
                { I<TrfElem> },
                { O<WtElem> } % ({ Po<WtElem, TrfElem> }),
                { L }
            ],
        > = d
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
                _, _, _,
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
        let w = d
            .main
            .begin(p.view())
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
        return commit_widen(w);
    }
    let w = d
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
            _, _, _,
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
    commit_widen(w)
}

fn run_fp8_channel_packed<DstD, X, C, S, DstS, G, WtElem, TrfElem, L, OutE, ActSc, WtSc>(
    d: &mut Device,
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

    let lane = d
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
            _, _, _,
        >(trf)
        .contract_packet::<m![{ O<WtElem> } % ({ Po<WtElem, TrfElem> })]>()
        .contract_time::<m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { I<TrfElem> }]>()
        .contract_lane::<PktTime<G, WtElem, TrfElem>, L>(LaneMode::Interleaved);
    if const { S::MAP.eq(DstS::MAP) } {
        let mut raw: Dm<f32, X, C, DstS, m![{ PktTime<G, WtElem, TrfElem> }, { L }]> =
            DmTensor::new();
        f32::commit_view(lane, raw.view_mut());
        let scaled = d
            .main
            .begin(raw.view())
            .fetch::<PktTime<G, WtElem, TrfElem>, L>()
            .collect::<PktTime<G, WtElem, TrfElem>, L>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ PktTime<G, WtElem, TrfElem> }, { L } / 4], m![{ L } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), wt_sc)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_sc)
            .vector_widen_concat::<PktTime<G, WtElem, TrfElem>, L>()
            .vector_final();
        DstD::commit_owned(scaled)
    } else {
        let scaled = lane
            .vector_init()
            .vector_inter_slice_reduce::<DstS, PktTime<G, WtElem, TrfElem>>(
                InterSliceReduceOpF32::Add,
            )
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ PktTime<G, WtElem, TrfElem> }, { L } / 4], m![{ L } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), wt_sc)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_sc)
            .vector_widen_concat::<PktTime<G, WtElem, TrfElem>, L>()
            .vector_final();
        DstD::commit_owned(scaled)
    }
}

fn finish_fp8_block_act<DstD, X, C, S, DstS, G, WtElem, TrfElem, L, DstElem, ActSc, WtSc>(
    d: &mut Device,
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

    if const { is_packed_packet::<WtElem, TrfElem, 1>() } {
        if const {
            is_packed_natural::<G, O<WtElem>, I<TrfElem>, L, DstElem>(
                resolve_packet::<WtElem, TrfElem, 1>().0,
            )
        } {
            run_fp8_block_packed(d, dm, trf, act_sc, wt_sc)
        } else {
            type PktNat<G, W, T, L> =
                m![{ G }, { O<W> } / ({ Po<W, T> }), { I<T> }, { O<W> } % ({ Po<W, T> }), { L }];
            let tmp: Dm<DstD, X, C, DstS, PktNat<G, WtElem, TrfElem, L>> =
                run_fp8_block_packed(d, dm, trf, act_sc, wt_sc);
            let mut out = DmTensor::new();
            if const { is_natural::<G, O<WtElem>, I<TrfElem>, L, DstElem>() } {
                reorder_out_major::<DstD, _, _, _, m![{ G }, { O<WtElem> }], I<TrfElem>, L, _, _>(
                    d,
                    tmp.view(),
                    out.view_mut(),
                );
            } else {
                DstD::transpose_dm::<_, _, _, O<WtElem>, m![{ G }, { I<TrfElem> }], L, _, _>(
                    d,
                    tmp.view(),
                    out.view_mut(),
                );
            }
            out
        }
    } else if const { is_natural::<G, O<WtElem>, I<TrfElem>, L, DstElem>() } {
        run_fp8_block_unpacked(d, dm, trf, act_sc, wt_sc)
    } else {
        type Nat<G, O, I, L> = m![{ G }, { O }, { I }, { L }];
        let tmp: Dm<DstD, X, C, DstS, Nat<G, O<WtElem>, I<TrfElem>, L>> =
            run_fp8_block_unpacked(d, dm, trf, act_sc, wt_sc);
        let mut out = DmTensor::new();
        DstD::transpose_dm::<_, _, _, O<WtElem>, m![{ G }, { I<TrfElem> }], L, _, _>(
            d,
            tmp.view(),
            out.view_mut(),
        );
        out
    }
}

fn finish_fp8_channel_act<DstD, X, C, S, DstS, G, WtElem, TrfElem, L, DstElem, ActSc, WtSc>(
    d: &mut Device,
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
    type RowSize<W, L, D> = Symbol<ActDstRowsSize<O<W>, L, D>>;
    type OutSize<W, L, D> = Symbol<ActDstOutSize<O<W>, L, D>>;
    type DstRowsRow<W, L, D> = m![{ D } / ({ OutSize<W, L, D> })];
    type DstRowsCol<W, L, D> = m![{ D } % ({ RowSize<W, L, D> })];
    type DstTrfRow<W, L, D> = m![{ DstRowsRow<W, L, D> } / ({ Symbol<SizeOf<L>> })];
    type DstTrfCol<W, L, D> = m![{ DstRowsCol<W, L, D> } / ({ Symbol<SizeOf<L>> })];
    type DstOutRow<W, L, D> = m![{ D } % ({ OutSize<W, L, D> })];
    type DstOutCol<W, L, D> = m![{ D } / ({ RowSize<W, L, D> })];

    if const { is_packed_packet::<WtElem, TrfElem, 1>() } {
        if const {
            is_packed_natural::<G, O<WtElem>, I<TrfElem>, L, DstElem>(
                resolve_packet::<WtElem, TrfElem, 1>().0,
            )
        } {
            run_fp8_channel_packed(d, dm, trf, act_sc, wt_sc)
        } else if const {
            G::SIZE == 1
                && !S::MAP.eq(DstS::MAP)
                && !is_natural::<G, O<WtElem>, I<TrfElem>, L, DstElem>()
        } {
            let lane = d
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
                is_packed_act_dst::<O<WtElem>, I<TrfElem>, L, DstElem>(
                    resolve_packet::<WtElem, TrfElem, 1>().0,
                )
            } {
                type PackedRed<D, L> = m![{ D } / ({ Symbol<SizeOf<L>> })];
                let scaled = lane
                    .vector_init()
                    .vector_inter_slice_reduce::<DstS, PackedRed<DstElem, L>>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ PackedRed<DstElem, L> }, { L } / 4], m![{ L } % 4]>(
                    )
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), wt_sc)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_sc)
                    .vector_widen_concat::<PackedRed<DstElem, L>, L>()
                    .vector_final();
                DstD::commit_view(scaled, out.view_mut());
            } else if const { act_out_major::<L, DstElem>() } {
                if const { DstTrfCol::<WtElem, L, DstElem>::SIZE == 1 } {
                    type ColRed1<W, T, L, D> = m![
                        { DstOutCol<W, L, D> } / ({ Po<W, T> }),
                        { DstOutCol<W, L, D> } % ({ Po<W, T> })
                    ];
                    let scaled = lane
                        .vector_init()
                        .vector_inter_slice_reduce::<DstS, ColRed1<WtElem, TrfElem, L, DstElem>>(
                            InterSliceReduceOpF32::Add,
                        )
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![{ ColRed1<WtElem, TrfElem, L, DstElem> }, { L } / 4],
                            m![{ L } % 4],
                        >()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), wt_sc)
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_sc)
                        .vector_widen_concat::<ColRed1<WtElem, TrfElem, L, DstElem>, L>()
                        .vector_final();
                    DstD::commit_view(scaled, out.view_mut());
                } else {
                    type ColRed<W, T, L, D> = m![
                        { DstOutCol<W, L, D> } / ({ Po<W, T> }),
                        { DstTrfCol<W, L, D> },
                        { DstOutCol<W, L, D> } % ({ Po<W, T> })
                    ];
                    type ColTmpE<W, T, L, D> = m![{ ColRed<W, T, L, D> }, { L }];
                    let mut tmp: Dm<DstD, X, C, DstS, ColTmpE<WtElem, TrfElem, L, DstElem>> =
                        DmTensor::new();
                    let scaled = lane
                        .vector_init()
                        .vector_inter_slice_reduce::<DstS, ColRed<WtElem, TrfElem, L, DstElem>>(
                            InterSliceReduceOpF32::Add,
                        )
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![{ ColRed<WtElem, TrfElem, L, DstElem> }, { L } / 4],
                            m![{ L } % 4],
                        >()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), wt_sc)
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_sc)
                        .vector_widen_concat::<ColRed<WtElem, TrfElem, L, DstElem>, L>()
                        .vector_final();
                    DstD::commit_view(scaled, tmp.view_mut());
                    reorder_out_major::<
                        DstD,
                        _,
                        _,
                        _,
                        DstOutCol<WtElem, L, DstElem>,
                        DstTrfCol<WtElem, L, DstElem>,
                        L,
                        _,
                        _,
                    >(d, tmp.view(), out.view_mut());
                }
            } else if const { needs_act_transpose::<DstD, O<WtElem>, L, DstElem>(true) } {
                type RowRed<W, T, L, D> = m![
                    { DstOutRow<W, L, D> } / ({ Po<W, T> }),
                    { DstTrfRow<W, L, D> },
                    { DstOutRow<W, L, D> } % ({ Po<W, T> })
                ];
                type RowTmpE<W, T, L, D> = m![{ RowRed<W, T, L, D> }, { L }];
                let mut tmp: Dm<DstD, X, C, DstS, RowTmpE<WtElem, TrfElem, L, DstElem>> =
                    DmTensor::new();
                let scaled = lane
                    .vector_init()
                    .vector_inter_slice_reduce::<DstS, RowRed<WtElem, TrfElem, L, DstElem>>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![{ RowRed<WtElem, TrfElem, L, DstElem> }, { L } / 4],
                        m![{ L } % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), wt_sc)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_sc)
                    .vector_widen_concat::<RowRed<WtElem, TrfElem, L, DstElem>, L>()
                    .vector_final();
                DstD::commit_view(scaled, tmp.view_mut());
                DstD::transpose_dm::<
                    _,
                    _,
                    _,
                    DstOutRow<WtElem, L, DstElem>,
                    DstTrfRow<WtElem, L, DstElem>,
                    L,
                    _,
                    _,
                >(d, tmp.view(), out.view_mut());
            } else {
                type RowRed1<W, T, L, D> = m![
                    { DstOutRow<W, L, D> } / ({ Po<W, T> }),
                    { DstOutRow<W, L, D> } % ({ Po<W, T> })
                ];
                let scaled = lane
                    .vector_init()
                    .vector_inter_slice_reduce::<DstS, RowRed1<WtElem, TrfElem, L, DstElem>>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![{ RowRed1<WtElem, TrfElem, L, DstElem> }, { L } / 4],
                        m![{ L } % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), wt_sc)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_sc)
                    .vector_widen_concat::<RowRed1<WtElem, TrfElem, L, DstElem>, L>()
                    .vector_final();
                DstD::commit_transposed::<
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    DstOutRow<WtElem, L, DstElem>,
                    m![1],
                    _,
                >(scaled, out.view_mut());
            }
            out
        } else {
            type PktNat<G, W, T, L> =
                m![{ G }, { O<W> } / ({ Po<W, T> }), { I<T> }, { O<W> } % ({ Po<W, T> }), { L }];
            let tmp: Dm<DstD, X, C, DstS, PktNat<G, WtElem, TrfElem, L>> =
                run_fp8_channel_packed(d, dm, trf, act_sc, wt_sc);
            let mut out = DmTensor::new();
            if const { is_natural::<G, O<WtElem>, I<TrfElem>, L, DstElem>() } {
                reorder_out_major::<DstD, _, _, _, m![{ G }, { O<WtElem> }], I<TrfElem>, L, _, _>(
                    d,
                    tmp.view(),
                    out.view_mut(),
                );
            } else {
                DstD::transpose_dm::<_, _, _, O<WtElem>, m![{ G }, { I<TrfElem> }], L, _, _>(
                    d,
                    tmp.view(),
                    out.view_mut(),
                );
            }
            out
        }
    } else if const { is_natural::<G, O<WtElem>, I<TrfElem>, L, DstElem>() } {
        run_fp8_channel_unpacked(d, dm, trf, act_sc, wt_sc)
    } else {
        type Nat<G, O, I, L> = m![{ G }, { O }, { I }, { L }];
        let tmp: Dm<DstD, X, C, DstS, Nat<G, O<WtElem>, I<TrfElem>, L>> =
            run_fp8_channel_unpacked(d, dm, trf, act_sc, wt_sc);
        let mut out = DmTensor::new();
        DstD::transpose_dm::<_, _, _, O<WtElem>, m![{ G }, { I<TrfElem> }], L, _, _>(
            d,
            tmp.view(),
            out.view_mut(),
        );
        out
    }
}

fn run_fp8_block_unpacked<DstD, X, C, S, DstS, G, WtElem, TrfElem, L, OutE, ActSc, WtSc>(
    d: &mut Device,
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
        let p: Dm<f32, X, C, S, m![{ G }, { O<WtElem> }, { K<TrfElem> } / ({ Bg<K<TrfElem>> }), { I<TrfElem> }, { L }]> = d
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
                _, _, _,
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
        let w = d
            .main
            .begin(p.view())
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
        return commit_widen(w);
    }
    let w = d
        .main
        .begin(dm)
        .fetch::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
        .collect::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
        .contract_outer::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / 64, { I<TrfElem> }], m![{ K<TrfElem> } % 64], _, _, _>(trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ G }, { O<WtElem> }, { I<TrfElem> }]>()
        .contract_lane::<m![{ G }, { O<WtElem> }, { I<TrfElem> }], L>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ G }, { O<WtElem> }, { I<TrfElem> }, { L } / 4], m![{ L } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act_sc)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), wt_sc)
        .vector_widen_concat::<m![{ G }, { O<WtElem> }, { I<TrfElem> }], L>();
    commit_widen(w)
}

fn run_fp8_channel_unpacked<DstD, X, C, S, DstS, G, WtElem, TrfElem, L, OutE, ActSc, WtSc>(
    d: &mut Device,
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
    let lane = d
        .main
        .begin(dm)
        .fetch::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
        .collect::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
        .contract_outer::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / 64, { I<TrfElem> }], m![{ K<TrfElem> } % 64], _, _, _>(trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ G }, { O<WtElem> }, { I<TrfElem> }]>()
        .contract_lane::<m![{ G }, { O<WtElem> }, { I<TrfElem> }], L>(LaneMode::Interleaved);
    if const { S::MAP.eq(DstS::MAP) } {
        let mut raw: Dm<f32, X, C, DstS, m![{ G }, { O<WtElem> }, { I<TrfElem> }, { L }]> =
            DmTensor::new();
        f32::commit_view(lane, raw.view_mut());
        let scaled = d
            .main
            .begin(raw.view())
            .fetch::<m![{ G }, { O<WtElem> }, { I<TrfElem> }], L>()
            .collect::<m![{ G }, { O<WtElem> }, { I<TrfElem> }], L>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ G }, { O<WtElem> }, { I<TrfElem> }, { L } / 4], m![{ L } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), wt_sc)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_sc)
            .vector_widen_concat::<m![{ G }, { O<WtElem> }, { I<TrfElem> }], L>()
            .vector_final();
        DstD::commit_owned(scaled)
    } else {
        let scaled = lane
            .vector_init()
            .vector_inter_slice_reduce::<DstS, m![{ G }, { O<WtElem> }, { I<TrfElem> }]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ G }, { O<WtElem> }, { I<TrfElem> }, { L } / 4], m![{ L } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), wt_sc)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_sc)
            .vector_widen_concat::<m![{ G }, { O<WtElem> }, { I<TrfElem> }], L>()
            .vector_final();
        DstD::commit_owned(scaled)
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
    Op<(
        &'a Trf<f8e4m3, X, C, S, L, Pair<G, TrfElem>>,
        &'b Vrf<f32, X, C, S, ActSc>,
        &'c Dm<f8e4m3, X, C, S, Pair<G, WtElem>>,
        &'d Vrf<f32, X, C, S, WtSc>,
    )> for Contract<Dm<DstD, X, C, DstS, DstElem>, Direct<Main, Fp8Block>>
{
    type Output = Dm<DstD, X, C, DstS, DstElem>;
    fn forward(
        &self,
        d: &mut Device,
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
        check_packet::<WtElem, TrfElem, L, 1>();
        check_layout_packet::<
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
        check_split_scales::<
            Fp8Block,
            G,
            m![{ I<TrfElem> }, { L }],
            O<WtElem>,
            K<TrfElem>,
            ActSc,
            WtSc,
        >();
        finish_fp8_block_act(d, wt.view(), act, act_sc, wt_sc)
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
    Op<(
        &'a Dm<f8e4m3, X, C, S, Pair<G, Pair<Rows, K>>>,
        &'b Vrf<f32, X, C, S, ActSc>,
        &'c Trf<f8e4m3, X, C, S, L, Pair<G, Pair<TrfOut, K>>>,
        &'d Vrf<f32, X, C, S, WtSc>,
    )> for Contract<Dm<DstD, X, C, DstS, DstElem>, Direct<Main, Fp8Block>>
{
    type Output = Dm<DstD, X, C, DstS, DstElem>;
    fn forward(
        &self,
        d: &mut Device,
        (act, act_sc, wt, wt_sc): (
            &'a Dm<f8e4m3, X, C, S, Pair<G, Pair<Rows, K>>>,
            &'b Vrf<f32, X, C, S, ActSc>,
            &'c Trf<f8e4m3, X, C, S, L, Pair<G, Pair<TrfOut, K>>>,
            &'d Vrf<f32, X, C, S, WtSc>,
        ),
    ) -> Self::Output {
        check_layout::<C, S, DstS, G, Rows, TrfOut, L, K, DstElem, 1, 64>();
        check_split_scales::<Fp8Block, G, Rows, m![{ TrfOut }, { L }], K, ActSc, WtSc>();
        finish_fp8_block(d, act.view(), wt, act_sc, wt_sc)
    }
}

fn run_batched_fp8_channel<DstD, X, C, S, DstS, L, G, TrfElem, WtElem, ActSc, WtSc, DstElem>(
    d: &mut Device,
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
    check_packet::<WtElem, TrfElem, L, 1>();
    check_layout_packet::<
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
    check_split_scales_dst::<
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
    finish_fp8_channel_act(d, wt.view(), act, act_sc, wt_sc)
}

/// Dispatches 4-arg FP8 per-channel Act-in-TRF contractions across unbatched and `G`-batched
/// layouts without coherence overlap.
pub trait SplitActWt<WtE: ConstMapping + 'static>: ConstMapping + 'static {
    fn contract_fp8_channel<DstD, X, C, S, DstS, L, ActSc, WtSc, DstElem>(
        d: &mut Device,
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
    fn contract_fp8_channel<DstD, X, C, S, DstS, L, ActSc, WtSc, DstElem>(
        d: &mut Device,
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
        fp8_channel::act_trf_direct(d, act, act_sc, wt.view(), wt_sc)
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
    fn contract_fp8_channel<DstD, X, C, S, DstS, L, ActSc, WtSc, DstElem>(
        d: &mut Device,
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
        run_batched_fp8_channel(d, act, act_sc, wt, wt_sc)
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
    fn contract_fp8_channel<DstD, X, C, S, DstS, L, ActSc, WtSc, DstElem>(
        d: &mut Device,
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
        fp8_channel::act_trf_direct(d, act, act_sc, wt.view(), wt_sc)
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
    fn contract_fp8_channel<DstD, X, C, S, DstS, L, ActSc, WtSc, DstElem>(
        d: &mut Device,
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
        fp8_channel::act_trf_direct(d, act, act_sc, wt.view(), wt_sc)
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
    fn contract_fp8_channel<DstD, X, C, S, DstS, L, ActSc, WtSc, DstElem>(
        d: &mut Device,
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
        run_batched_fp8_channel(d, act, act_sc, wt, wt_sc)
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
    Op<(
        &'a Trf<f8e4m3, X, C, S, L, TrfE>,
        &'b Vrf<f32, X, C, DstS, ActSc>,
        &'c Dm<f8e4m3, X, C, S, WtE>,
        &'d Vrf<f32, X, C, DstS, WtSc>,
    )> for Contract<Dm<DstD, X, C, DstS, DstElem>, Direct<Main, Fp8Channel>>
{
    type Output = Dm<DstD, X, C, DstS, DstElem>;
    fn forward(
        &self,
        d: &mut Device,
        (act, act_sc, wt, wt_sc): (
            &'a Trf<f8e4m3, X, C, S, L, TrfE>,
            &'b Vrf<f32, X, C, DstS, ActSc>,
            &'c Dm<f8e4m3, X, C, S, WtE>,
            &'d Vrf<f32, X, C, DstS, WtSc>,
        ),
    ) -> Self::Output {
        TrfE::contract_fp8_channel(d, act, act_sc, wt, wt_sc)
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
    Op<(
        &'a Dm<f8e4m3, X, C, S, Pair<G, Pair<Rows, K>>>,
        &'b Vrf<f32, X, C, DstS, ActSc>,
        &'c Trf<f8e4m3, X, C, S, L, Pair<G, Pair<TrfOut, K>>>,
        &'d Vrf<f32, X, C, DstS, WtSc>,
    )> for Contract<Dm<DstD, X, C, DstS, DstElem>, Direct<Main, Fp8Channel>>
{
    type Output = Dm<DstD, X, C, DstS, DstElem>;
    fn forward(
        &self,
        d: &mut Device,
        (act, act_sc, wt, wt_sc): (
            &'a Dm<f8e4m3, X, C, S, Pair<G, Pair<Rows, K>>>,
            &'b Vrf<f32, X, C, DstS, ActSc>,
            &'c Trf<f8e4m3, X, C, S, L, Pair<G, Pair<TrfOut, K>>>,
            &'d Vrf<f32, X, C, DstS, WtSc>,
        ),
    ) -> Self::Output {
        check_layout::<C, S, DstS, G, Rows, TrfOut, L, K, DstElem, 1, 64>();
        check_split_scales::<Fp8Channel, G, Rows, m![{ TrfOut }, { L }], K, ActSc, WtSc>();
        finish_fp8_channel(d, act.view(), wt, act_sc, wt_sc)
    }
}
