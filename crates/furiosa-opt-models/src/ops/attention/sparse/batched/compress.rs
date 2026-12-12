//! Online compressor pooling for single-half (`C128`) and 2-half (`C4`) ratios ([`PoolCompress`]).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Pair2, PoolHalf2, PoolTile, PoolTok4};
use crate::load::Load;
use crate::ops::attention::compressed::{
    OnlinePool,
    pool::{self, GateValue, StateField},
};
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

type PCl = m![1 # 2];
type PSl = m![PoolTile # 256];

/// Online softmax pool compressor folding 4-token blocks into RMS-normalized BF16 entries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct PoolCompress<const RATIO: usize, MaxRows: AxisName, Dim: AxisName, Chips: M = Chip>(
    PhantomData<fn() -> (MaxRows, Dim, Chips)>,
);

impl<const RATIO: usize, MaxRows: AxisName, Dim: AxisName, Chips: M>
    PoolCompress<RATIO, MaxRows, Dim, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    fn init_state(
        device: &mut Device,
        z0: &DmTensor<f32, Chips, PCl, PSl, m![Dim]>,
    ) -> pool::State<Dim, Chips, PCl, PSl> {
        let mut st: pool::State<Dim, Chips, PCl, PSl> = DmTensor::new();
        device
            .main
            .begin(z0.view())
            .fetch::<m![Dim / 8], m![Dim % 8]>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
            .vector_clip(ClipBinaryOpF32::Add, -1e30_f32)
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit_view(
                st.view_mut()
                    .tile::<m![StateField], 1, m![StateField = 1 #{!} 3, Dim]>(0),
            );
        for k in 1..3 {
            device
                .main
                .begin(z0.view())
                .fetch::<m![Dim / 8], m![Dim % 8]>()
                .collect::<m![Dim / 8], m![Dim % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
                .vector_final()
                .commit_trim::<m![Dim % 8]>()
                .commit_view(
                    st.view_mut()
                        .tile::<m![StateField], 1, m![StateField = 1 #{!} 3, Dim]>(k),
                );
        }
        st
    }

    fn add_gate(
        device: &mut Device,
        zt: &DmTensor<f32, Chips, PCl, PSl, m![Dim]>,
        at: &DmTensor<f32, Chips, PCl, PSl, m![Dim]>,
        item: &mut pool::Item<Dim, Chips, PCl, PSl>,
    ) {
        device
            .main
            .begin_interleaved::<Pair2, _, _, _, _, _>(zt.view(), at.view())
            .fetch::<m![Dim / 8, Pair2], m![Dim % 8]>()
            .collect::<m![Dim / 8, Pair2], m![Dim % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Pair2, m![Dim / 8]>()
            .vector_narrow_split::<m![Dim / 4], m![Dim % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![Dim / 8], m![Dim % 8]>()
            .vector_final()
            .commit_trim::<m![Dim % 8]>()
            .commit_view(
                item.view_mut()
                    .tile::<m![GateValue], 1, m![GateValue = 1 #{!} 2, Dim]>(0),
            );
    }

    /// Folds 4-token single-half compressor outputs (`C128`) into `[MaxRows / 4, Dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn fold_single(
        &self,
        device: &mut Device,
        z_in: &HbmTensor<f32, Chips, m![MaxRows, Dim]>,
        v_in: &HbmTensor<f32, Chips, m![MaxRows, Dim]>,
        ape_in: &HbmTensor<f32, Chips, m![MaxRows, Dim]>,
        norm_w: &HbmTensor<bf16, Chips, m![Dim]>,
        live: &Value<Chips>,
        out_entries: &mut HbmTensor<bf16, Chips, m![MaxRows / 4, Dim]>,
    ) {
        const {
            assert!(Dim::SIZE == 512 || Dim::SIZE == 1024);
            assert!(MaxRows::SIZE >= 256 && MaxRows::SIZE.is_multiple_of(256));
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let tiles = ((n_rows / 4) + PoolTile::SIZE - 1) / PoolTile::SIZE;
        if tiles == 0 {
            return;
        }
        let g_dm: DmTensor<bf16, Chips, PCl, PSl, m![Dim]> = norm_w.to_dm(&mut device.tdma);
        let g_vrf: VrfTensor<f32, Chips, PCl, PSl, m![Dim]> = device
            .sub
            .begin(g_dm.view())
            .fetch::<m![Dim / 16], m![Dim % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .to_vrf();
        drop(g_dm);

        let z_g = unsafe {
            z_in.view()
                .reshape::<Chips, m![MaxRows / 256, PoolTile, PoolTok4, Dim]>()
        };
        let v_g = unsafe {
            v_in.view()
                .reshape::<Chips, m![MaxRows / 256, PoolTile, PoolTok4, Dim]>()
        };
        let a_g = unsafe {
            ape_in
                .view()
                .reshape::<Chips, m![MaxRows / 256, PoolTile, PoolTok4, Dim]>()
        };
        let op = OnlinePool::<RATIO, Dim, Chips>::new();

        for t in 0..tiles {
            let z0: DmTensor<f32, Chips, PCl, PSl, m![Dim]> = z_g
                .clone()
                .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4, Dim]>(t)
                .tile::<m![PoolTok4], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4 = 1 # 4, Dim]>(0)
                .to_dm(&mut device.tdma);
            let mut st = Self::init_state(device, &z0);
            drop(z0);

            #[unroll]
            for tok in 0..4 {
                let zt: DmTensor<f32, Chips, PCl, PSl, m![Dim]> = z_g
                    .clone()
                    .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4, Dim]>(t)
                    .tile::<m![PoolTok4], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4 = 1 # 4, Dim]>(tok)
                    .to_dm(&mut device.tdma);
                let at: DmTensor<f32, Chips, PCl, PSl, m![Dim]> = a_g
                    .clone()
                    .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4, Dim]>(t)
                    .tile::<m![PoolTok4], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4 = 1 # 4, Dim]>(tok)
                    .to_dm(&mut device.tdma);
                let mut item: pool::Item<Dim, Chips, PCl, PSl> = DmTensor::new();
                v_g.clone()
                    .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4, Dim]>(t)
                    .tile::<m![PoolTok4], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4 = 1 # 4, Dim]>(tok)
                    .to_dm_view(
                        &mut device.tdma,
                        item.view_mut()
                            .tile::<m![GateValue], 1, m![GateValue = 1 #{!} 2, Dim]>(1),
                    );
                Self::add_gate(device, &zt, &at, &mut item);
                drop(zt);
                drop(at);
                st = op.fold(device, &st, &item);
                drop(item);
            }

            let closed = op.close(device, &st, Some(&g_vrf));
            drop(st);
            closed.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    out_entries
                        .view_mut()
                        .reshape::<Chips, m![MaxRows / 256, PoolTile, Dim]>()
                }
                .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), PoolTile, Dim]>(t),
            );
        }
        drop(g_vrf);
    }

    /// Folds 4-token x 2-half compressor outputs (`C4`, 8 terms) into `[MaxRows / 4, Dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn fold_halves(
        &self,
        device: &mut Device,
        z_in: &HbmTensor<f32, Chips, m![MaxRows, PoolHalf2, Dim]>,
        v_in: &HbmTensor<f32, Chips, m![MaxRows, PoolHalf2, Dim]>,
        ape_in: &HbmTensor<f32, Chips, m![MaxRows, PoolHalf2, Dim]>,
        norm_w: &HbmTensor<bf16, Chips, m![Dim]>,
        live: &Value<Chips>,
        out_entries: &mut HbmTensor<bf16, Chips, m![MaxRows / 4, Dim]>,
    ) {
        const {
            assert!(Dim::SIZE == 512 || Dim::SIZE == 128);
            assert!(MaxRows::SIZE >= 256 && MaxRows::SIZE.is_multiple_of(256));
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let tiles = ((n_rows / 4) + PoolTile::SIZE - 1) / PoolTile::SIZE;
        if tiles == 0 {
            return;
        }
        let g_dm: DmTensor<bf16, Chips, PCl, PSl, m![Dim]> = norm_w.to_dm(&mut device.tdma);
        let g_vrf: VrfTensor<f32, Chips, PCl, PSl, m![Dim]> = device
            .sub
            .begin(g_dm.view())
            .fetch::<m![Dim / 16], m![Dim % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Dim / 8], m![Dim % 8]>()
            .to_vrf();
        drop(g_dm);

        let z_g = unsafe {
            z_in.view()
                .reshape::<Chips, m![MaxRows / 256, PoolTile, PoolTok4, PoolHalf2, Dim]>()
        };
        let v_g = unsafe {
            v_in.view()
                .reshape::<Chips, m![MaxRows / 256, PoolTile, PoolTok4, PoolHalf2, Dim]>()
        };
        let a_g = unsafe {
            ape_in
                .view()
                .reshape::<Chips, m![MaxRows / 256, PoolTile, PoolTok4, PoolHalf2, Dim]>()
        };
        let op = OnlinePool::<RATIO, Dim, Chips>::new();

        for t in 0..tiles {
            let z0: DmTensor<f32, Chips, PCl, PSl, m![Dim]> = z_g
                .clone()
                .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4, PoolHalf2, Dim]>(t)
                .tile::<m![PoolTok4], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4 = 1 # 4, PoolHalf2, Dim]>(0)
                .tile::<m![PoolHalf2], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4 = 1 # 4, PoolHalf2 = 1 # 2, Dim]>(0)
                .to_dm(&mut device.tdma);
            let mut st = Self::init_state(device, &z0);
            drop(z0);

            #[unroll]
            for tok in 0..4 {
                #[unroll]
                for hh in 0..2 {
                    let zt: DmTensor<f32, Chips, PCl, PSl, m![Dim]> = z_g
                        .clone()
                        .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4, PoolHalf2, Dim]>(t)
                        .tile::<m![PoolTok4], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4 = 1 # 4, PoolHalf2, Dim]>(tok)
                        .tile::<m![PoolHalf2], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4 = 1 # 4, PoolHalf2 = 1 # 2, Dim]>(hh)
                        .to_dm(&mut device.tdma);
                    let at: DmTensor<f32, Chips, PCl, PSl, m![Dim]> = a_g
                        .clone()
                        .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4, PoolHalf2, Dim]>(t)
                        .tile::<m![PoolTok4], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4 = 1 # 4, PoolHalf2, Dim]>(tok)
                        .tile::<m![PoolHalf2], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4 = 1 # 4, PoolHalf2 = 1 # 2, Dim]>(hh)
                        .to_dm(&mut device.tdma);
                    let mut item: pool::Item<Dim, Chips, PCl, PSl> = DmTensor::new();
                    v_g.clone()
                        .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4, PoolHalf2, Dim]>(t)
                        .tile::<m![PoolTok4], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4 = 1 # 4, PoolHalf2, Dim]>(tok)
                        .tile::<m![PoolHalf2], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), PoolTile, PoolTok4 = 1 # 4, PoolHalf2 = 1 # 2, Dim]>(hh)
                        .to_dm_view(
                            &mut device.tdma,
                            item.view_mut()
                                .tile::<m![GateValue], 1, m![GateValue = 1 #{!} 2, Dim]>(1),
                        );
                    Self::add_gate(device, &zt, &at, &mut item);
                    drop(zt);
                    drop(at);
                    st = op.fold(device, &st, &item);
                    drop(item);
                }
            }

            let closed = op.close(device, &st, Some(&g_vrf));
            drop(st);
            closed.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    out_entries
                        .view_mut()
                        .reshape::<Chips, m![MaxRows / 256, PoolTile, Dim]>()
                }
                .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), PoolTile, Dim]>(t),
            );
        }
        drop(g_vrf);
    }
}
