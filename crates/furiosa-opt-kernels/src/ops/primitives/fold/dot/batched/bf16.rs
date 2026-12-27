//! Batched BF16 `Contract` port preserving group digit `G`.

use furiosa_opt_std::prelude::*;

use super::{Check, Dm, Trf};
use crate::Module;
use crate::ops::primitives::fold::dot::layout::{FetchPo, Packet, PacketPk, PacketPo, Stage};
use crate::ops::primitives::fold::dot::{ActTrfElem, Contract, ContractScalar, WeightDmElem};
use crate::ops::primitives::method::{Direct, Main};
use crate::tensor::map::ConstMapping;

const BF16_BYTES: usize = 2;

impl<
    'a,
    'b,
    DstD: ContractScalar,
    X: M,
    C: M,
    S: ConstMapping,
    DstS: ConstMapping,
    L: ConstMapping + 'static,
    G: ConstMapping + 'static,
    TA: M + 'static,
    TB: M + 'static,
    WA: M + 'static,
    WB: M + 'static,
    DstElem: ConstMapping + 'static,
>
    Module<(
        &'a Trf<bf16, X, C, S, L, Pair<G, Pair<TA, TB>>>,
        &'b Dm<bf16, X, C, S, Pair<G, Pair<WA, WB>>>,
    )> for Contract<Dm<DstD, X, C, DstS, DstElem>, Direct<Main>>
where
    Pair<TA, TB>: ActTrfElem,
    Pair<WA, WB>: WeightDmElem,
{
    type Output = Dm<DstD, X, C, DstS, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, wt): (
            &'a Trf<bf16, X, C, S, L, Pair<G, Pair<TA, TB>>>,
            &'b Dm<bf16, X, C, S, Pair<G, Pair<WA, WB>>>,
        ),
    ) -> Self::Output {
        type TrfElem<A, B> = Pair<A, B>;
        type WtElem<A, B> = Pair<A, B>;
        type O<W> = <W as WeightDmElem>::Out;
        type I<T> = <T as ActTrfElem>::TrfRows;
        type K<T> = <T as ActTrfElem>::K;
        type Po<W, T> = Symbol<PacketPo<W, T, BF16_BYTES>>;

        Packet::<WtElem<WA, WB>, TrfElem<TA, TB>, BF16_BYTES>::check::<L>();
        Check::check_packed::<
            C,
            S,
            DstS,
            G,
            O<WtElem<WA, WB>>,
            I<TrfElem<TA, TB>>,
            L,
            K<TrfElem<TA, TB>>,
            DstElem,
            Po<WtElem<WA, WB>, TrfElem<TA, TB>>,
            BF16_BYTES,
            32,
        >();
        if const { Packet::<WtElem<WA, WB>, TrfElem<TA, TB>, BF16_BYTES>::is_packed() } {
            if const {
                Check::is_packed::<G, O<WtElem<WA, WB>>, I<TrfElem<TA, TB>>, L, DstElem>(
                    Packet::<WtElem<WA, WB>, TrfElem<TA, TB>, BF16_BYTES>::resolve().0,
                )
            } {
                run_packed(&mut device.main, act, wt.view())
            } else {
                type PktNat<G, W, T, L> = m![
                    { G }, { O<W> } / ({ Po<W, T> }), { I<T> }, { O<W> } % ({ Po<W, T> }), { L }
                ];
                let tmp = run_packed::<
                    DstD,
                    X,
                    C,
                    S,
                    DstS,
                    G,
                    WtElem<WA, WB>,
                    TrfElem<TA, TB>,
                    L,
                    PktNat<G, WtElem<WA, WB>, TrfElem<TA, TB>, L>,
                >(&mut device.main, act, wt.view());
                let mut out = DmTensor::new();
                if const { Check::is_natural::<G, O<WtElem<WA, WB>>, I<TrfElem<TA, TB>>, L, DstElem>() }
                {
                    Stage::reorder_major::<
                        DstD,
                        _,
                        _,
                        _,
                        m![{ G }, { O<WtElem<WA, WB>> }],
                        I<TrfElem<TA, TB>>,
                        L,
                        _,
                        _,
                    >(device, tmp.view(), out.view_mut());
                } else {
                    DstD::transpose_dm::<
                        _,
                        _,
                        _,
                        O<WtElem<WA, WB>>,
                        m![{ G }, { I<TrfElem<TA, TB>> }],
                        L,
                        _,
                        _,
                    >(device, tmp.view(), out.view_mut());
                }
                out
            }
        } else if const { Check::is_natural::<G, O<WtElem<WA, WB>>, I<TrfElem<TA, TB>>, L, DstElem>() }
        {
            run_natural(&mut device.main, act, wt.view())
        } else {
            type Nat<G, O, I, L> = m![{ G }, { O }, { I }, { L }];
            let tmp = run_natural::<
                DstD,
                X,
                C,
                S,
                DstS,
                G,
                WtElem<WA, WB>,
                TrfElem<TA, TB>,
                L,
                Nat<G, O<WtElem<WA, WB>>, I<TrfElem<TA, TB>>, L>,
            >(&mut device.main, act, wt.view());
            let mut out = DmTensor::new();
            DstD::transpose_dm::<
                _,
                _,
                _,
                O<WtElem<WA, WB>>,
                m![{ G }, { I<TrfElem<TA, TB>> }],
                L,
                _,
                _,
            >(device, tmp.view(), out.view_mut());
            out
        }
    }
}

fn run_natural<DstD, X, C, S, DstS, G, WtElem, TrfElem, L, OutE>(
    main: &mut TuContext<{ Tu::Main }>,
    act: &Trf<bf16, X, C, S, L, Pair<G, TrfElem>>,
    wt: DmTensorView<'_, bf16, X, C, S, Pair<G, WtElem>>,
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
{
    type O<W> = <W as WeightDmElem>::Out;
    type I<T> = <T as ActTrfElem>::TrfRows;
    type K<T> = <T as ActTrfElem>::K;

    let contracted = main
        .begin(wt)
        .fetch::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / 16], m![{ K<TrfElem> } % 16]>()
        .collect::<m![{ G }, { O<WtElem> }, { K<TrfElem> } / 16], m![{ K<TrfElem> } % 16]>()
        .contract_outer::<
            m![{ G }, { O<WtElem> }, { K<TrfElem> } / 32, { I<TrfElem> }],
            m![{ K<TrfElem> } % 32],
            _,
            _,
            _,
        >(act)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ G }, { O<WtElem> }, { I<TrfElem> }]>()
        .contract_lane::<m![{ G }, { O<WtElem> }, { I<TrfElem> }], L>(LaneMode::Interleaved);
    if const { S::MAP.eq(DstS::MAP) } {
        let mut out = DmTensor::new();
        DstD::commit_view(contracted, out.view_mut());
        out
    } else {
        DstD::commit_owned(
            contracted
                .vector_init()
                .vector_inter_slice_reduce::<DstS, m![{ G }, { O<WtElem> }, { I<TrfElem> }]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_final(),
        )
    }
}

fn run_packed<DstD, X, C, S, DstS, G, WtElem, TrfElem, L, OutE>(
    main: &mut TuContext<{ Tu::Main }>,
    act: &Trf<bf16, X, C, S, L, Pair<G, TrfElem>>,
    wt: DmTensorView<'_, bf16, X, C, S, Pair<G, WtElem>>,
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
{
    type O<W> = <W as WeightDmElem>::Out;
    type I<T> = <T as ActTrfElem>::TrfRows;
    type K<T> = <T as ActTrfElem>::K;
    type Po<W, T> = Symbol<PacketPo<W, T, BF16_BYTES>>;
    type Pk<W, T> = Symbol<PacketPk<W, T, BF16_BYTES>>;
    type FPo<W, T> = Symbol<FetchPo<W, T, BF16_BYTES>>;

    let contracted = main
        .begin(wt)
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
        >(act)
        .contract_packet::<m![{ O<WtElem> } % ({ Po<WtElem, TrfElem> })]>()
        .contract_time::<m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { I<TrfElem> }]>()
        .contract_lane::<
            m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { I<TrfElem> }, { O<WtElem> } % ({ Po<WtElem, TrfElem> })],
            L,
        >(LaneMode::Interleaved);
    if const { S::MAP.eq(DstS::MAP) } {
        let mut out = DmTensor::new();
        DstD::commit_view(contracted, out.view_mut());
        out
    } else {
        DstD::commit_owned(
            contracted
                .vector_init()
                .vector_inter_slice_reduce::<
                    DstS,
                    m![{ G }, { O<WtElem> } / ({ Po<WtElem, TrfElem> }), { I<TrfElem> }, { O<WtElem> } % ({ Po<WtElem, TrfElem> })],
                >(InterSliceReduceOpF32::Add)
                .vector_final(),
        )
    }
}
