//! Lossless 8-bit slot combine and pair-local `AllToAll` orchestration.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::encode::{SlotTile, WeightTile, combine_encode};
use super::reduce::owner_reduce;
use super::{Comb256, PairI8, PairPeer, PairScale};
use crate::load::Load;
use crate::ops::collective::{ChipMap, Pieces};
use crate::tensor::{memory::residency::Residency, scalar::Value};

/// Lossless 8-bit (`i8 + per-256-elem f32 scale`) slot combine + pair `AllToAll` + owner sum + shared add.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct Tp2PairCombineReduce<
    SlotRows: AxisName,
    SlotsPerRow: AxisName,
    MaxLocal: AxisName,
    Hidden: AxisName,
>(PhantomData<fn() -> (SlotRows, SlotsPerRow, MaxLocal, Hidden)>);

impl<SlotRows: AxisName, SlotsPerRow: AxisName, MaxLocal: AxisName, Hidden: AxisName>
    Tp2PairCombineReduce<SlotRows, SlotsPerRow, MaxLocal, Hidden>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Combines BF16 slots to lossless `i8 + f32 scale`, invokes `work_shared_down` for exchange + shared
    /// projection, then dequantizes and sums both peers plus `shared_bf16` into BF16 `out_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub fn combine_reduce(
        &self,
        device: &mut Device,
        slots: &HbmTensor<bf16, ChipMap<4>, m![SlotRows, SlotsPerRow, Hidden]>,
        weights: &HbmTensor<f32, ChipMap<4>, m![SlotRows, 16]>,
        live_local: &Value<ChipMap<4>>,
        shared_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        local_i8: &mut PairI8<MaxLocal, Hidden>,
        local_sc: &mut PairScale<MaxLocal, Hidden>,
        exchanged_i8: &mut PairI8<MaxLocal, Hidden>,
        exchanged_sc: &mut PairScale<MaxLocal, Hidden>,
        out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        mut work_shared_down: impl FnMut(
            &mut Device,
            &PairI8<MaxLocal, Hidden>,
            &PairScale<MaxLocal, Hidden>,
            &mut PairI8<MaxLocal, Hidden>,
            &mut PairScale<MaxLocal, Hidden>,
            &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        ),
    ) {
        const {
            assert!(
                MaxLocal::SIZE >= Comb256::SIZE && MaxLocal::SIZE.is_multiple_of(Comb256::SIZE)
            );
            assert!(
                Hidden::SIZE >= 2048 && Hidden::SIZE.is_multiple_of(2048) && Hidden::SIZE <= 16_384
            );
            assert!(SlotRows::SIZE >= 2 * MaxLocal::SIZE);
            assert!(SlotsPerRow::SIZE > 0 && SlotsPerRow::SIZE <= 16);
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        let local_blks = (n_local + Comb256::SIZE - 1) / Comb256::SIZE;

        let s_pad: HbmTensor<
            bf16,
            ChipMap<4>,
            m![{ Symbol<Pieces<MaxLocal, 2>> } # SlotRows, SlotsPerRow, Hidden],
        > = unsafe { slots.view().alias() };
        let s_act: HbmTensor<
            bf16,
            ChipMap<4>,
            m![{ Symbol<Pieces<MaxLocal, 2>> }, SlotsPerRow, Hidden],
        > = unsafe { s_pad.view().alias() };
        let s_blk = unsafe {
            s_act
                .view()
                .reshape::<ChipMap<4>, m![PairPeer, MaxLocal / 256, Comb256, SlotsPerRow, Hidden]>()
        };
        let w_pad: HbmTensor<f32, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 2>> } # SlotRows, 16]> =
            unsafe { weights.view().alias() };
        let w_act: HbmTensor<f32, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 2>> }, 16]> =
            unsafe { w_pad.view().alias() };
        let w_blk = unsafe {
            w_act
                .view()
                .reshape::<ChipMap<4>, m![PairPeer, MaxLocal / 256, Comb256, 16]>()
        };

        let mut x_a: SlotTile<SlotsPerRow, Hidden> = DmTensor::new();
        let mut x_b: SlotTile<SlotsPerRow, Hidden> = DmTensor::new();
        let mut w_a: WeightTile<Hidden> = DmTensor::new();
        let mut w_b: WeightTile<Hidden> = DmTensor::new();

        let load_xw = |dev: &mut Device,
                       peer: usize,
                       blk: usize,
                       xd: &mut SlotTile<SlotsPerRow, Hidden>,
                       wd: &mut WeightTile<Hidden>| {
            s_blk
                .clone()
                .tile::<
                    m![PairPeer],
                    1,
                    m![PairPeer = 1 # 2, MaxLocal / 256, Comb256, SlotsPerRow, Hidden],
                >(peer)
                .tile::<
                    m![MaxLocal / 256],
                    1,
                    m![
                        PairPeer = 1 # 2,
                        MaxLocal / 256 = 1 # (MaxLocal / 256),
                        Comb256,
                        SlotsPerRow,
                        Hidden
                    ],
                >(blk)
                .to_dm_view(&mut dev.tdma, xd.view_mut());
            w_blk
                .clone()
                .tile::<m![PairPeer], 1, m![PairPeer = 1 # 2, MaxLocal / 256, Comb256, 16]>(peer)
                .tile::<
                    m![MaxLocal / 256],
                    1,
                    m![PairPeer = 1 # 2, MaxLocal / 256 = 1 # (MaxLocal / 256), Comb256, 16],
                >(blk)
                .to_dm_view(&mut dev.tdma, wd.view_mut());
        };

        for peer in 0..2usize {
            load_xw(device, peer, 0, &mut x_a, &mut w_a);
            let pairs = local_blks / 2;
            for pair in 0..pairs {
                let b0 = pair * 2;
                let b1 = b0 + 1;
                load_xw(device, peer, b1, &mut x_b, &mut w_b);
                combine_encode::<SlotsPerRow, MaxLocal, Hidden>(
                    device, &x_a, &w_a, peer, b0, local_i8, local_sc,
                );
                if b1 + 1 < local_blks {
                    load_xw(device, peer, b1 + 1, &mut x_a, &mut w_a);
                }
                combine_encode::<SlotsPerRow, MaxLocal, Hidden>(
                    device, &x_b, &w_b, peer, b1, local_i8, local_sc,
                );
            }
            if local_blks % 2 == 1 {
                combine_encode::<SlotsPerRow, MaxLocal, Hidden>(
                    device,
                    &x_a,
                    &w_a,
                    peer,
                    local_blks - 1,
                    local_i8,
                    local_sc,
                );
            }
        }
        drop(x_a);
        drop(x_b);
        drop(w_a);
        drop(w_b);

        work_shared_down(
            device,
            local_i8,
            local_sc,
            exchanged_i8,
            exchanged_sc,
            shared_bf16,
        );
        owner_reduce::<MaxLocal, Hidden>(
            device,
            n_local,
            exchanged_i8,
            exchanged_sc,
            shared_bf16,
            out_bf16,
        );
    }
}
