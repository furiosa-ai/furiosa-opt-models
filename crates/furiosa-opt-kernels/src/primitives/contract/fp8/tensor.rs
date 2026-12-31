//! `Fp8Tensor`: rows in registers against a weight whose packets are fetched in the grain that the
//! rows are split by, the sums scaled by one scale of both.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::scales::Scales;
use super::{FP8_BYTES, FPo, K, OutSlice, Pk, PktTime, Po, Rows, TrfRows};
use crate::primitives::Command;
use crate::primitives::contract::layout::Split;
use crate::primitives::contract::{Contract, Operand, VRF_SCALE_LIMIT};

/// The elements of `K` that a fetch keeps together: those the rows in registers are split by.
#[derive(Clone, Debug)]
struct SplitK<W, T>(PhantomData<fn() -> (W, T)>);

impl<W: Operand<true>, T: Operand> AxisName for SplitK<W, T> {
    const NAME: Ident = Ident::new("SplitK");
    const SIZE: usize = {
        let pk = Split::of::<W, T, FP8_BYTES>().pk;
        if T::SPLIT > pk && T::SPLIT.is_multiple_of(pk) {
            T::SPLIT
        } else {
            pk
        }
    };
}

impl<DstD, Chips, Cluster, Slice, DstSlice, Lane, TrfElem, WeightElem, ScaleElem, DstElem>
    Command<(
        &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
        &DmTensor<f8e4m3, Chips, Cluster, Slice, WeightElem>,
        &VrfTensor<f32, Chips, Cluster, DstSlice, ScaleElem>,
    )> for Contract<DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>>
where
    DstD: CommitScalar<Lane = f32>,
    Chips: M,
    Cluster: M,
    Slice: M + 'static,
    DstSlice: M + 'static,
    Lane: M + 'static,
    TrfElem: Operand,
    WeightElem: Operand<true>,
    ScaleElem: M + 'static,
    DstElem: M + 'static,
{
    type Output = DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        (act_codes, weight_codes, scale): (
            &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
            &DmTensor<f8e4m3, Chips, Cluster, Slice, WeightElem>,
            &VrfTensor<f32, Chips, Cluster, DstSlice, ScaleElem>,
        ),
    ) -> Self::Output {
        Self::check_codes::<Cluster, Slice, DstSlice, Lane, TrfElem, WeightElem>();
        const {
            assert!(
                ScaleElem::SIZE * size_of::<f32>() <= VRF_SCALE_LIMIT,
                "Fp8Tensor VRF scale exceeds register cache budget"
            );
            assert!(
                ScaleElem::CONST.disjoint(Rows::<TrfElem, Lane>::CONST),
                "Fp8Tensor scale must be row-invariant"
            );
            assert!(
                Split::of::<WeightElem, TrfElem, FP8_BYTES>().is_packed(FP8_BYTES),
                "Fp8Tensor Contract requires packet-packed (Po, Pk) DM weights"
            );
        }
        let mut out = DmTensor::<DstD, Chips, Cluster, DstSlice, DstElem>::new();
        Scales::<_, _, _, _, m![1]> {
            weight: scale,
            act: None,
        }
        .commit_packed(
            device,
            (act_codes, weight_codes.view()),
            |main, act, weight| {
                type Grain<W, E> = Symbol<SplitK<W, E>>;
                type Feed<W, E> = m![
                    { OutSlice<W> } / ({ Po<W, E> }),
                    { K<E> } / ({ Grain<W, E> }),
                    { K<E> } % ({ Grain<W, E> }) / ({ Pk<W, E> })
                ];
                type CollectTime<W, E> = m![
                    { Feed<W, E> },
                    { OutSlice<W> } % ({ Po<W, E> }) / ({ FPo<W, E> })
                ];
                type CollectPkt<W, E> = m![
                    { OutSlice<W> } % ({ FPo<W, E> }),
                    { K<E> } % ({ Pk<W, E> })
                ];
                type Outputs<W, E> = m![{ OutSlice<W> } % ({ Po<W, E> })];
                type Taken<W, E> = m![{ Outputs<W, E> }, { K<E> } % ({ Pk<W, E> })];
                main.begin(weight)
                    .fetch::<Feed<WeightElem, TrfElem>, Taken<WeightElem, TrfElem>>()
                    .collect::<CollectTime<WeightElem, TrfElem>, CollectPkt<WeightElem, TrfElem>>()
                    .contract_outer::<
                        m![{ Feed<WeightElem, TrfElem> }, { TrfRows<TrfElem> }],
                        Taken<WeightElem, TrfElem>,
                        _,
                        _,
                        _,
                    >(act)
                    .contract_packet::<Outputs<WeightElem, TrfElem>>()
                    .contract_time::<m![
                        { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                        { TrfRows<TrfElem> }
                    ]>()
                    .contract_lane::<PktTime<WeightElem, TrfElem>, Lane>(LaneMode::Interleaved)
            },
            out.view_mut(),
        );
        out
    }
}
