//! Weight-stationary `128x128` block-scaled FP8 linear (`Row128`-per-cluster, cluster-generic core).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::batched::{Bf16Rows, Fp8Rows};
pub(super) use super::block_types::{
    BlkPerSl, BlkRow, BlockFp8Scale, BlockFp8Weight, BlockScales, BurstRows, BurstSl, ChunkCount,
    ChunkOut, Cl, Cl2, GroupedBlockScales, GroupedFp8Scale, GroupedFp8Weight, HalfTwo, LowMcastSl,
    OutRed, RedSl, RedSl1k, Row128, Sl, SlBlock, WideCl, WideRow,
};
use crate::load::Load;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

/// Model-agnostic 512-slice `128x128` block-scaled FP8 linear leaf.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct BlockLinear<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M = Chip>(
    PhantomData<fn() -> (In, Out, MaxRows, Chips)>,
);

impl<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M>
    BlockLinear<In, Out, MaxRows, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Contracts multi-block weight `w_dm` against `(x_trf, sx_vrf, sw_vrf)` and stores `>= 256-B` bursts.
    pub(super) fn contract_store<Cluster: M, Dst: M>(
        device: &mut Device,
        w_dm: &DmTensor<
            f8e4m3,
            Chips,
            Cluster,
            Sl<In, Out>,
            m![Out % ({ Symbol<SlBlock<In, Out>> }) / 128, Out % 128, In % 128],
        >,
        sw_vrf: &VrfTensor<
            f32,
            Chips,
            Cluster,
            Sl<In, Out>,
            m![Out % ({ Symbol<SlBlock<In, Out>> }) / 128, 1 # 8],
        >,
        x_trf: &TrfTensor<
            f8e4m3,
            Chips,
            Cluster,
            Sl<In, Out>,
            m![Row128 % 8],
            m![In % 128 / 64, Row128 / 64, Row128 % 64 / 8, In % 64],
        >,
        sx_vrf: &VrfTensor<
            f32,
            Chips,
            Cluster,
            Sl<In, Out>,
            m![Row128 / 64, Row128 % 64 / 8, Row128 % 8],
        >,
        dst_tile: HbmTensorViewMut<'_, bf16, Chips, Dst>,
    ) {
        type Sb<I, O> = Symbol<SlBlock<I, O>>;
        type Or<I, O> = Symbol<OutRed<I, O>>;
        type Br<I, O> = Symbol<BurstRows<I, O>>;
        if const { In::SIZE == 1024 } {
            let y_dm: DmTensor<
                bf16,
                Chips,
                Cluster,
                RedSl1k<In, Out>,
                m![Row128 / 64, Row128 % 8, Out % ({ Sb<In, Out> })],
            > = device
                .main
                .begin(w_dm.view())
                .fetch::<m![Row128 / 64, Out % ({ Sb<In, Out> }) / 128, Out % 128, In % 128 / 32], m![In % 32]>()
                .collect::<m![Row128 / 64, Out % ({ Sb<In, Out> }) / 128, Out % 128, In % 128 / 32], m![In % 32]>()
                .contract_outer::<
                    m![Row128 / 64, Out % ({ Sb<In, Out> }) / 128, Out % 128, In % 128 / 64, Row128 % 64 / 8],
                    m![In % 64],
                    _,
                    _,
                    _,
                >(x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Row128 / 64, Out % ({ Sb<In, Out> }) / 128, Out % 128, Row128 % 64 / 8]>()
                .contract_lane::<
                    m![Row128 / 64, Out % ({ Sb<In, Out> }) / 128, Out % 128, Row128 % 64 / 8],
                    m![Row128 % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Row128 / 64, Out % ({ Sb<In, Out> }) / 128, Out % 128, Row128 % 64 / 8, Row128 % 8 / 4],
                    m![Row128 % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), sx_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), sw_vrf)
                .vector_widen_concat::<
                    m![Row128 / 64, Out % ({ Sb<In, Out> }) / 128, Out % 128, Row128 % 64 / 8],
                    m![Row128 % 8],
                >()
                .vector_inter_slice_reduce::<RedSl1k<In, Out>, m![Row128 / 64, Out % ({ Sb<In, Out> })]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_final()
                .cast::<bf16, m![Row128 % 8 # 16]>()
                .transpose::<m![Row128 / 64, Out % ({ Sb<In, Out> }) / 4, Row128 % 8], m![Out % 4 # 16]>()
                .commit_trim::<m![Out % 4]>()
                .commit();
            y_dm.view().to_hbm_view(&mut device.tdma, dst_tile);
            return;
        }

        let y_dm: DmTensor<
            bf16,
            Chips,
            Cluster,
            RedSl<In, Out>,
            m![Row128 % 8, Out % ({ Or<In, Out> })],
        > = device
            .main
            .begin(w_dm.view())
            .fetch::<m![Out % ({ Sb<In, Out> }) / 128, Out % 128, In % 128 / 32], m![In % 32]>()
            .collect::<m![Out % ({ Sb<In, Out> }) / 128, Out % 128, In % 128 / 32], m![In % 32]>()
            .contract_outer::<
                m![Out % ({ Sb<In, Out> }) / 128, Out % 128, In % 128 / 64, Row128 / 64, Row128 % 64 / 8],
                m![In % 64],
                _,
                _,
                _,
            >(x_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![Out % ({ Sb<In, Out> }) / 128, Out % 128, Row128 / 64, Row128 % 64 / 8]>()
            .contract_lane::<
                m![Out % ({ Sb<In, Out> }) / 128, Out % 128, Row128 / 64, Row128 % 64 / 8],
                m![Row128 % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Out % ({ Sb<In, Out> }) / 128, Out % 128, Row128 / 64, Row128 % 64 / 8, Row128 % 8 / 4],
                m![Row128 % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), sx_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), sw_vrf)
            .vector_widen_concat::<
                m![Out % ({ Sb<In, Out> }) / 128, Out % 128, Row128 / 64, Row128 % 64 / 8],
                m![Row128 % 8],
            >()
            .vector_inter_slice_reduce::<RedSl<In, Out>, m![Out % ({ Or<In, Out> })]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .cast::<bf16, m![Row128 % 8 # 16]>()
            .transpose::<m![Out % ({ Or<In, Out> }) / 4, Row128 % 8], m![Out % 4 # 16]>()
            .commit_trim::<m![Out % 4]>()
            .commit();

        if const { OutRed::<In, Out>::SIZE * 2 >= 256 } {
            y_dm.view().to_hbm_view(&mut device.tdma, dst_tile);
        } else {
            let y_burst: DmTensor<
                bf16,
                Chips,
                Cluster,
                BurstSl<In, Out>,
                m![Row128 % ({ Br<In, Out> }), Out % ({ Sb<In, Out> })],
            > = device
                .sub
                .begin(y_dm.view())
                .fetch::<
                    m![Row128 % ({ Br<In, Out> }), Row128 % 8 / ({ Br<In, Out> }), Out % ({ Or<In, Out> }) / 16],
                    m![Out % 16],
                >()
                .switch::<
                    BurstSl<In, Out>,
                    m![Row128 % ({ Br<In, Out> }), Out % ({ Or<In, Out> }) / 16, Out % ({ Sb<In, Out> }) / ({ Or<In, Out> })],
                >(SwitchConfig::InterTranspose {
                    slice1: const { SlBlock::<In, Out>::SIZE / OutRed::<In, Out>::SIZE },
                    slice0: 1,
                    time0: const { OutRed::<In, Out>::SIZE / 16 },
                })
                .collect::<
                    m![Row128 % ({ Br<In, Out> }), Out % ({ Or<In, Out> }) / 16, Out % ({ Sb<In, Out> }) / ({ Or<In, Out> })],
                    m![Out % 16],
                >()
                .commit_trim::<m![Out % 16]>()
                .commit();
            drop(y_dm);
            y_burst.view().to_hbm_view(&mut device.tdma, dst_tile);
        }
    }

    /// Runs `out = x @ weight^T` with `Out`-sharded `1x` weights on 2-chunk ops and `WideRow` on 1-chunk ops.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_fp8(
        &self,
        device: &mut Device,
        weight: HbmTensorView<'_, f8e4m3, Chips, m![Out / 128, In / 128, Out % 128, In % 128]>,
        w_scale: HbmTensorView<'_, f32, Chips, m![Out / 128, In / 128, 1 # 8]>,
        x: &Fp8Rows<MaxRows, In, Chips>,
        x_scale: &BlockScales<MaxRows, In, Chips>,
        live: &Value<Chips>,
        out: &mut Bf16Rows<MaxRows, Out, Chips>,
    ) {
        const {
            assert!(In::SIZE >= 1024 && In::SIZE <= 8192 && In::SIZE.is_multiple_of(1024));
            assert!(Out::SIZE >= 512 && Out::SIZE.is_multiple_of(128));
            assert!(MaxRows::SIZE >= WideRow::SIZE && MaxRows::SIZE.is_multiple_of(WideRow::SIZE));
        }
        self.forward_chunks(device, weight, w_scale, x, x_scale, live, out);
    }

    /// Runs `forward_fp8` on layer `layer` of stacked [`BlockFp8Weight`] / [`BlockFp8Scale`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer<Layers: AxisName>(
        &self,
        device: &mut Device,
        weight: &BlockFp8Weight<Layers, In, Out, Chips>,
        w_scale: &BlockFp8Scale<Layers, In, Out, Chips>,
        layer: usize,
        x: &Fp8Rows<MaxRows, In, Chips>,
        x_scale: &BlockScales<MaxRows, In, Chips>,
        live: &Value<Chips>,
        out: &mut Bf16Rows<MaxRows, Out, Chips>,
    ) {
        let w_owned: HbmTensor<f8e4m3, Chips, m![Out / 128, In / 128, Out % 128, In % 128]> = unsafe {
            weight
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, Out / 128, In / 128, Out % 128, In % 128]>(
                    layer,
                )
                .alias()
        };
        let ws_owned: HbmTensor<f32, Chips, m![Out / 128, In / 128, 1 # 8]> = unsafe {
            w_scale
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, Out / 128, In / 128, 1 # 8]>(layer)
                .alias()
        };
        self.forward_fp8(
            device,
            w_owned.view(),
            ws_owned.view(),
            x,
            x_scale,
            live,
            out,
        );
    }
}
