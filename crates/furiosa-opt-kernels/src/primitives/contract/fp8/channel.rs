//! `Fp8Channel`: rows in registers against a weight with a scale for each output, the sums scaled
//! by both.

use furiosa_opt_std::prelude::*;

use super::scales::Scales;
use super::{FP8_BYTES, FPo, K, OutSlice, Pk, PktTime, Po, Rows, TrfRows};
use crate::primitives::Command;
use crate::primitives::contract::layout::{Split, Unsplit};
use crate::primitives::contract::{Contract, DPE_CHUNK_BYTES, Operand, VRF_SCALE_LIMIT};
use crate::tensor::quantization::{Quantization, Scaled};

impl<
    DstD,
    Chips,
    ActCluster,
    ActSlice,
    ScaleSlice,
    WCluster,
    WSlice,
    DstCluster,
    DstSlice,
    Lane,
    TrfElem,
    ActScale,
    WeightElem,
    WeightScaleSlice,
    WeightScaleDm,
    WeightScaleVrf,
    DstElem,
>
    Command<(
        &TrfTensor<f8e4m3, Chips, ActCluster, ActSlice, Lane, TrfElem>,
        &VrfTensor<f32, Chips, ActCluster, ScaleSlice, ActScale>,
        &Scaled<
            DmTensor<f8e4m3, Chips, WCluster, WSlice, WeightElem>,
            DmTensor<f32, Chips, WCluster, WeightScaleSlice, WeightScaleDm>,
            { Quantization::Fp8Channel },
        >,
        &VrfTensor<f32, Chips, ActCluster, ScaleSlice, WeightScaleVrf>,
    )> for Contract<DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>>
where
    DstD: CommitScalar<Lane = f32>,
    Chips: M,
    ActCluster: M,
    ActSlice: M + 'static,
    ScaleSlice: M + 'static,
    WCluster: M,
    WSlice: M,
    DstCluster: M,
    DstSlice: M,
    Lane: M + 'static,
    TrfElem: Operand,
    ActScale: M + 'static,
    WeightElem: Operand<true>,
    WeightScaleSlice: M,
    WeightScaleDm: M,
    WeightScaleVrf: M + 'static,
    DstElem: M + 'static,
{
    type Output = DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        (act_codes, act_scales, weight, weight_scales): (
            &TrfTensor<f8e4m3, Chips, ActCluster, ActSlice, Lane, TrfElem>,
            &VrfTensor<f32, Chips, ActCluster, ScaleSlice, ActScale>,
            &Scaled<
                DmTensor<f8e4m3, Chips, WCluster, WSlice, WeightElem>,
                DmTensor<f32, Chips, WCluster, WeightScaleSlice, WeightScaleDm>,
                { Quantization::Fp8Channel },
            >,
            &VrfTensor<f32, Chips, ActCluster, ScaleSlice, WeightScaleVrf>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                ActCluster::SIZE == WCluster::SIZE
                    && ActCluster::SIZE == DstCluster::SIZE
                    && ActSlice::SIZE == WSlice::SIZE
                    && ScaleSlice::SIZE == DstSlice::SIZE,
                "Fp8Channel Act-in-TRF cluster and slice counts must match"
            );
        }
        // SAFETY: equivalent physical cluster and slice counts; preserves per-slice layout.
        let codes = unsafe {
            weight
                .codes
                .view()
                .reshape::<Chips, ActCluster, ActSlice, WeightElem>()
        };
        Self::check_codes::<ActCluster, ActSlice, ScaleSlice, Lane, TrfElem, WeightElem>();
        const {
            assert!(
                (ActScale::SIZE + WeightScaleVrf::SIZE) * size_of::<f32>() <= VRF_SCALE_LIMIT,
                "Contract VRF scale operands exceed 7 KiB budget"
            );
            assert!(
                ScaleSlice::CONST
                    .concat(ActScale::CONST)
                    .contains_map(Rows::<TrfElem, Lane>::CONST)
                    && ScaleSlice::CONST
                        .concat(WeightScaleVrf::CONST)
                        .contains_map(OutSlice::<WeightElem>::CONST)
                    && ActScale::CONST.disjoint(OutSlice::<WeightElem>::CONST)
                    && WeightScaleVrf::CONST.disjoint(Rows::<TrfElem, Lane>::CONST),
                "Fp8Channel scale coverage must cover destination rows and output channels"
            );
        }
        let mut out: DmTensor<DstD, Chips, ActCluster, ScaleSlice, DstElem> = DmTensor::new();
        let scales = Scales {
            weight: weight_scales,
            act: Some(act_scales),
        };
        if const { Split::of::<WeightElem, TrfElem, FP8_BYTES>().is_packed(FP8_BYTES) } {
            // Packets of several outputs.
            scales.commit_packed(
                device,
                (act_codes, codes),
                |main, act, weight| {
                    type FetchTime<W, E> = m![
                        { OutSlice<W> } / ({ Po<W, E> }),
                        { K<E> } / ({ Pk<W, E> }),
                        { OutSlice<W> } % ({ Po<W, E> }) / ({ FPo<W, E> })
                    ];
                    type FetchPkt<W, E> = m![
                        { OutSlice<W> } % ({ FPo<W, E> }),
                        { K<E> } % ({ Pk<W, E> })
                    ];
                    main.begin(weight)
                        .fetch::<FetchTime<WeightElem, TrfElem>, FetchPkt<WeightElem, TrfElem>>()
                        .collect::<FetchTime<WeightElem, TrfElem>, FetchPkt<WeightElem, TrfElem>>()
                        .contract_outer::<m![
                            { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                            { K<TrfElem> } / ({ Pk<WeightElem, TrfElem> }),
                            { TrfRows<TrfElem> }
                        ], m![
                            { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }),
                            { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })
                        ], _, _, _>(act)
                        .contract_packet::<m![{ OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })]>()
                        .contract_time::<m![
                            { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                            { TrfRows<TrfElem> }
                        ]>()
                        .contract_lane::<PktTime<WeightElem, TrfElem>, Lane>(LaneMode::Interleaved)
                },
                out.view_mut(),
            );
        } else {
            // An output's row at a time.
            scales.commit_unpacked(
                device,
                (act_codes, codes),
                |main, act, weight| {
        type Chunk<E> = Symbol<Unsplit<K<E>, DPE_CHUNK_BYTES>>;
        type Flit<E> = Symbol<Unsplit<K<E>, { DPE_CHUNK_BYTES / 2 }>>;
        type Time<W, E> = m![{ OutSlice<W> }, { K<E> } / ({ Flit<E> })];
        type Packet<E> = m![{ K<E> } % ({ Flit<E> }) # 32];
        main.begin(weight)
            .fetch::<Time<WeightElem, TrfElem>, Packet<TrfElem>>()
            .collect::<Time<WeightElem, TrfElem>, Packet<TrfElem>>()
            .contract_outer::<
                m![{ OutSlice<WeightElem> }, { K<TrfElem> } / ({ Chunk<TrfElem> }), { TrfRows<TrfElem> }],
                m![{ K<TrfElem> } % ({ Chunk<TrfElem> }) # 64],
                _,
                _,
                _,
            >(act)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }]>()
            .contract_lane::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }], Lane>(
                LaneMode::Interleaved,
            )
},
                out.view_mut(),
            );
        }
        // SAFETY: equivalent physical cluster and slice counts; relabels output group axes.
        unsafe { out.reshape() }
    }
}
