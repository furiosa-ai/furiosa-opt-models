//! Dual-cluster `sqrt(softplus(x))` weighted lookup methods for [`TableRouter`].

use core::borrow::Borrow;

use furiosa_opt_std::prelude::BitReq::{Ignore, One};
use furiosa_opt_std::prelude::*;

use super::Lane;
use super::group_score::NORM_FLOOR;
use super::plan_e8::{
    Chips4, PlanBuilderE8Constants, PlanBuilderE8Workspace,
    pack_dm::{PackTile512, pack_tile_dm},
};
use super::table::{TableMapping, TableRouter};
use crate::tensor::scalar::Value;

type DualCl = m![PackTile512 / 256];
type DualSl = m![PackTile512 % 256];

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);

impl<TopK: AxisName, Vocabulary: AxisName, const WEIGHT: u32, Chips: M, Table>
    TableRouter<TopK, Vocabulary, WEIGHT, Chips, Table>
where
    Table: Borrow<HbmTensor<i32, Chips, TableMapping<Vocabulary, TopK>>>,
{
    #[allow(clippy::too_many_arguments)]
    fn run_tiles<Rows: AxisName, Experts: AxisName>(
        &self,
        device: &mut Device,
        tokens: &HbmTensor<i32, Chips, m![Rows]>,
        logits: &HbmTensor<f32, Chips, m![Rows, Experts]>,
        iota: &HbmTensor<i32, Chips, m![Experts]>,
        count: &Value<Chips>,
        all_tiles: bool,
        mut emit_tile: impl FnMut(
            &mut Device,
            usize,
            DmTensor<i32, Chips, DualCl, DualSl, m![TopK, 1 # 2]>,
            DmTensor<f32, Chips, DualCl, DualSl, m![TopK, 1 # 2]>,
        ),
    ) {
        const {
            assert!(
                Rows::SIZE >= PackTile512::SIZE && Rows::SIZE.is_multiple_of(PackTile512::SIZE)
            );
            assert!(Experts::SIZE > 0 && Experts::SIZE <= 256 && Experts::SIZE.is_multiple_of(8));
            assert!(TopK::SIZE > 0 && Vocabulary::SIZE > 0);
        }
        let live = count.extent::<m![Rows]>();
        if live == 0 {
            return;
        }
        let tiles = if all_tiles {
            Rows::SIZE / PackTile512::SIZE
        } else {
            (live + PackTile512::SIZE - 1) / PackTile512::SIZE
        };
        let iota_dm: DmTensor<i32, Chips, DualCl, DualSl, m![Experts]> =
            iota.to_dm(&mut device.tdma);
        let tiled_tokens = unsafe {
            tokens
                .view()
                .reshape::<Chips, m![Rows / 512, PackTile512]>()
        };
        let tiled_logits = unsafe {
            logits
                .view()
                .reshape::<Chips, m![Rows / 512, PackTile512, Experts]>()
        };

        for t in 0..tiles {
            let tok_dm: DmTensor<i32, Chips, DualCl, DualSl, m![1 # 2]> = tiled_tokens
                .clone()
                .tile::<m![Rows / 512], 1, m![Rows / 512 = 1 # (Rows / 512), PackTile512]>(t)
                .to_dm(&mut device.tdma);
            let gathered_ids: DmTensor<i32, Chips, DualCl, DualSl, m![TopK, Lane]> =
                self.table.borrow().dma_gather_unscaled(&tok_dm);
            let chosen: DmTensor<i32, Chips, DualCl, DualSl, m![TopK, 1 # 2]> =
                unsafe { gathered_ids.reshape() };

            let log_dm: DmTensor<f32, Chips, DualCl, DualSl, m![Experts]> = tiled_logits
                .clone()
                .tile::<m![Rows / 512], 1, m![Rows / 512 = 1 # (Rows / 512), PackTile512, Experts]>(
                    t,
                )
                .to_dm(&mut device.tdma);
            let raw_vrf: VrfTensor<f32, Chips, DualCl, DualSl, m![Experts]> = device
                .sub
                .begin(log_dm.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .to_vrf();
            let clamped: DmTensor<f32, Chips, DualCl, DualSl, m![Experts]> = device
                .main
                .begin(log_dm.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Min, 20.0_f32)
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();
            drop(log_dm);
            let exp1: DmTensor<f32, Chips, DualCl, DualSl, m![Experts]> = device
                .main
                .begin(clamped.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                .vector_fp_unary(FpUnaryOp::Exp)
                .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
                .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();
            drop(clamped);
            let sp: DmTensor<f32, Chips, DualCl, DualSl, m![Experts]> = device
                .main
                .begin(exp1.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                .vector_fp_unary(FpUnaryOp::Log)
                .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, &raw_vrf)
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();
            drop(exp1);
            drop(raw_vrf);
            let scores_dm: DmTensor<f32, Chips, DualCl, DualSl, m![Experts]> = device
                .main
                .begin(sp.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                .vector_fp_unary(FpUnaryOp::Sqrt)
                .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();
            drop(sp);
            let scores_vrf: VrfTensor<f32, Chips, DualCl, DualSl, m![Experts]> = device
                .sub
                .begin(scores_dm.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .to_vrf();
            drop(scores_dm);

            let mut gathered: DmTensor<f32, Chips, DualCl, DualSl, m![TopK, 1 # 2]> =
                DmTensor::new();
            for at in 0..TopK::SIZE {
                let target_vrf: VrfTensor<i32, Chips, DualCl, DualSl, m![1 # 8]> = device
                    .sub
                    .begin(
                        chosen
                            .view()
                            .tile::<m![TopK], 1, m![TopK = 1 # (TopK), 1 # 2]>(at),
                    )
                    .fetch::<m![1], m![1 # 2]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let diff: DmTensor<i32, Chips, DualCl, DualSl, m![Experts]> = device
                    .main
                    .begin(iota_dm.view())
                    .fetch::<m![Experts / 8], m![Experts % 8]>()
                    .collect::<m![Experts / 8], m![Experts % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxp, &target_vrf)
                    .vector_final()
                    .commit_trim::<m![Experts % 8]>()
                    .commit();
                drop(target_vrf);
                device
                    .main
                    .begin(diff.view())
                    .fetch::<m![Experts / 8], m![Experts % 8]>()
                    .collect::<m![Experts / 8], m![Experts % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Equal(0),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_reinterpret::<f32>()
                    .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
                    .vector_logic(LogicBinaryOpF32::BitOr, Branched::rf(MATCHED, &scores_vrf))
                    .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                    .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(
                        IntraSliceReduceOpF32::Add,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit_view(
                        gathered
                            .view_mut()
                            .tile::<m![TopK], 1, m![TopK = 1 #{!} (TopK), 1 # 2]>(at),
                    );
            }
            drop(scores_vrf);

            let total: DmTensor<f32, Chips, DualCl, DualSl, m![1 # 8]> = device
                .main
                .begin(gathered.view())
                .fetch::<m![TopK], m![1 # 2]>()
                .collect::<m![TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_intra_slice_reduce::<TopK, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Add, f32::from_bits(NORM_FLOOR))
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let total_vrf: VrfTensor<f32, Chips, DualCl, DualSl, m![1 # 8]> = device
                .sub
                .begin(total.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            drop(total);

            let w_dm: DmTensor<f32, Chips, DualCl, DualSl, m![TopK, 1 # 2]> = device
                .main
                .begin(gathered.view())
                .fetch::<m![TopK], m![1 # 2]>()
                .collect::<m![TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), f32::from_bits(WEIGHT))
                .vector_fp_div(&total_vrf)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            drop(gathered);
            drop(total_vrf);

            emit_tile(device, t, chosen, w_dm);
        }
        drop(iota_dm);
    }
}

impl<TopK: AxisName, Vocabulary: AxisName, const WEIGHT: u32, Table>
    TableRouter<TopK, Vocabulary, WEIGHT, Chips4, Table>
where
    Table: Borrow<HbmTensor<i32, Chips4, TableMapping<Vocabulary, TopK>>>,
{
    #[allow(clippy::too_many_arguments)]
    pub fn route_plan<
        LocalRows: AxisName,
        Experts: AxisName,
        MaxGroups: AxisName,
        MaxRows: AxisName,
    >(
        &self,
        device: &mut Device,
        tokens: &HbmTensor<i32, Chips4, m![LocalRows]>,
        logits: &HbmTensor<f32, Chips4, m![LocalRows, Experts]>,
        iota: &HbmTensor<i32, Chips4, m![Experts]>,
        consts: &PlanBuilderE8Constants<Experts, MaxGroups, MaxRows, LocalRows, Chips4>,
        ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
        count: &Value<Chips4>,
    ) {
        self.run_tiles::<LocalRows, Experts>(
            device,
            tokens,
            logits,
            iota,
            count,
            true,
            |dev, t, ids_dm, w_dm| {
                pack_tile_dm::<Experts, MaxGroups, MaxRows, LocalRows, TopK>(
                    dev, consts, ws, ids_dm, w_dm, count, t,
                );
            },
        );
    }
}
