//! `Fp8Channel`: rows in registers against a weight with a scale for each output, the sums scaled
//! by both.

use furiosa_opt_std::prelude::*;

use super::scales::Scales;
use super::{FP8_BYTES, FPo, K, OutSlice, Pk, PktTime, Po, Rows, TrfRows};
use crate::primitives::Command;
use crate::primitives::contract::layout::{Split, Unsplit};
use crate::primitives::contract::{Contract, DPE_CHUNK_BYTES, Operand, VRF_SCALE_LIMIT};
use crate::tensor::layout::SizeOf;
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
        let mut out: DmTensor<DstD, Chips, ActCluster, ScaleSlice, DstElem> = DmTensor::new();
        let scales = Scales {
            weight: weight_scales,
            act: Some(act_scales),
        };
        scales.commit_channel::<_, _, _, _, _, DstElem, _>(
            device,
            (act_codes, codes),
            out.view_mut(),
        );
        // SAFETY: equivalent physical cluster and slice counts; relabels output group axes.
        unsafe { out.reshape() }
    }
}

/// The products of rows in registers by packed weights, each times its row's and its output's
/// scale.
impl<D, X, C, S, DstS, Lane, RowE, RowScale, WeightE, WeightScale, E>
    Command<(
        &TrfTensor<f8e4m3, X, C, S, Lane, RowE>,
        &VrfTensor<f32, X, C, DstS, RowScale>,
        &DmTensor<f8e4m3, X, C, S, WeightE>,
        &VrfTensor<f32, X, C, DstS, WeightScale>,
    )> for Contract<DmTensor<D, X, C, DstS, E>>
where
    D: CommitScalar<Lane = f32>,
    X: M,
    C: M,
    S: M + 'static,
    DstS: M + 'static,
    Lane: M + 'static,
    RowE: Operand,
    RowScale: M + 'static,
    WeightE: Operand<true>,
    WeightScale: M + 'static,
    E: M + 'static,
{
    type Output = DmTensor<D, X, C, DstS, E>;

    fn execute(
        self,
        device: &mut Device,
        (row_codes, row_scales, codes, scales): (
            &TrfTensor<f8e4m3, X, C, S, Lane, RowE>,
            &VrfTensor<f32, X, C, DstS, RowScale>,
            &DmTensor<f8e4m3, X, C, S, WeightE>,
            &VrfTensor<f32, X, C, DstS, WeightScale>,
        ),
    ) -> Self::Output {
        let mut out = DmTensor::new();
        let scales = Scales {
            weight: scales,
            act: Some(row_scales),
        };
        scales.commit_channel::<_, _, _, _, _, E, _>(
            device,
            (row_codes, codes.view()),
            out.view_mut(),
        );
        out
    }
}

/// Into one tile of a buffer whose other tiles stay: `(buffer, tile)`, then the codes and scales of
/// the rows and those of the weights.
impl<D, X, C, S, DstS, Lane, RowE, RowScale, WeightE, WeightScale, Tile, E>
    Command<(
        (DmTensor<D, X, C, DstS, Pair<Tile, E>>, usize),
        (
            &TrfTensor<f8e4m3, X, C, S, Lane, RowE>,
            &VrfTensor<f32, X, C, DstS, RowScale>,
        ),
        (
            &DmTensor<f8e4m3, X, C, S, WeightE>,
            &VrfTensor<f32, X, C, DstS, WeightScale>,
        ),
    )> for Contract<DmTensor<D, X, C, DstS, Pair<Tile, E>>>
where
    D: CommitScalar<Lane = f32>,
    X: M,
    C: M,
    S: M + 'static,
    DstS: M + 'static,
    Lane: M + 'static,
    RowE: Operand,
    RowScale: M + 'static,
    WeightE: Operand<true>,
    WeightScale: M + 'static,
    Tile: M + 'static,
    E: M + 'static,
{
    type Output = DmTensor<D, X, C, DstS, Pair<Tile, E>>;

    fn execute(
        self,
        device: &mut Device,
        ((mut buffer, tile), (row_codes, row_scales), (codes, scales)): (
            (DmTensor<D, X, C, DstS, Pair<Tile, E>>, usize),
            (
                &TrfTensor<f8e4m3, X, C, S, Lane, RowE>,
                &VrfTensor<f32, X, C, DstS, RowScale>,
            ),
            (
                &DmTensor<f8e4m3, X, C, S, WeightE>,
                &VrfTensor<f32, X, C, DstS, WeightScale>,
            ),
        ),
    ) -> Self::Output {
        let place = buffer
            .view_mut()
            .tile::<Tile, 1, m![1 #{!} ({ Symbol<SizeOf<Tile>> }), { E }]>(tile);
        let scales = Scales {
            weight: scales,
            act: Some(row_scales),
        };
        scales.commit_channel::<_, _, _, _, _, E, _>(device, (row_codes, codes.view()), place);
        buffer
    }
}

impl<X: M, C: M, DstS: M + 'static, WeightScale: M + 'static, RowScale: M + 'static>
    Scales<'_, X, C, DstS, WeightScale, RowScale>
{
    /// Lays the scaled sums as `E` in a place whose element is `Into`.
    fn commit_channel<D, S, Lane, RowE, WeightE, E, Into>(
        self,
        device: &mut Device,
        (rows, codes): (
            &TrfTensor<f8e4m3, X, C, S, Lane, RowE>,
            DmTensorView<'_, f8e4m3, X, C, S, WeightE>,
        ),
        place: DmTensorViewMut<'_, D, X, C, DstS, Into>,
    ) where
        D: CommitScalar<Lane = f32>,
        S: M + 'static,
        Lane: M + 'static,
        RowE: Operand,
        WeightE: Operand<true>,
        E: M + 'static,
        Into: M,
    {
        Contract::<DmTensor<D, X, C, DstS, E>>::check_codes::<C, S, DstS, Lane, RowE, WeightE>();
        const {
            assert!(
                (RowScale::SIZE + WeightScale::SIZE) * size_of::<f32>() <= VRF_SCALE_LIMIT,
                "Contract VRF scale operands exceed 7 KiB budget"
            );
            assert!(
                DstS::CONST
                    .concat(RowScale::CONST)
                    .contains_map(Rows::<RowE, Lane>::CONST)
                    && DstS::CONST
                        .concat(WeightScale::CONST)
                        .contains_map(OutSlice::<WeightE>::CONST)
                    && RowScale::CONST.disjoint(OutSlice::<WeightE>::CONST)
                    && WeightScale::CONST.disjoint(Rows::<RowE, Lane>::CONST),
                "Fp8Channel scale coverage must cover destination rows and output channels"
            );
        }
        if const { Split::of::<WeightE, RowE, FP8_BYTES>().is_packed(FP8_BYTES) } {
            // Packets of several outputs.
            self.commit_packed::<_, _, _, _, _, E, _>(
                device,
                (rows, codes),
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
                        .fetch::<FetchTime<WeightE, RowE>, FetchPkt<WeightE, RowE>>()
                        .collect::<FetchTime<WeightE, RowE>, FetchPkt<WeightE, RowE>>()
                        .contract_outer::<m![
                            { OutSlice<WeightE> } / ({ Po<WeightE, RowE> }),
                            { K<RowE> } / ({ Pk<WeightE, RowE> }),
                            { TrfRows<RowE> }
                        ], m![
                            { OutSlice<WeightE> } % ({ Po<WeightE, RowE> }),
                            { K<RowE> } % ({ Pk<WeightE, RowE> })
                        ], _, _, _>(act)
                        .contract_packet::<m![{ OutSlice<WeightE> } % ({ Po<WeightE, RowE> })]>()
                        .contract_time::<m![
                            { OutSlice<WeightE> } / ({ Po<WeightE, RowE> }),
                            { TrfRows<RowE> }
                        ]>()
                        .contract_lane::<PktTime<WeightE, RowE>, Lane>(LaneMode::Interleaved)
                },
                place,
            );
        } else {
            // An output's row at a time.
            self.commit_unpacked::<_, _, _, _, _, E, _>(
                device,
                (rows, codes),
                |main, act, weight| {
                    type Chunk<E> = Symbol<Unsplit<K<E>, DPE_CHUNK_BYTES>>;
                    type Flit<E> = Symbol<Unsplit<K<E>, { DPE_CHUNK_BYTES / 2 }>>;
                    type Time<W, E> = m![{ OutSlice<W> }, { K<E> } / ({ Flit<E> })];
                    type Packet<E> = m![{ K<E> } % ({ Flit<E> }) # 32];
                    main.begin(weight)
            .fetch::<Time<WeightE, RowE>, Packet<RowE>>()
            .collect::<Time<WeightE, RowE>, Packet<RowE>>()
            .contract_outer::<
                m![{ OutSlice<WeightE> }, { K<RowE> } / ({ Chunk<RowE> }), { TrfRows<RowE> }],
                m![{ K<RowE> } % ({ Chunk<RowE> }) # 64],
                _,
                _,
                _,
            >(act)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ OutSlice<WeightE> }, { TrfRows<RowE> }]>()
            .contract_lane::<m![{ OutSlice<WeightE> }, { TrfRows<RowE> }], Lane>(
                LaneMode::Interleaved,
            )
                },
                place,
            );
        }
    }
}
