//! Scalar-FP8 `TP4 VocabShard` (`HeadWave = 512`, `4` waves, static `rev_iota`, `0` per-tile HBM metadata).

use furiosa_opt_std::prelude::*;

use super::super::Chips;
use super::tail::{Exact43TailWeights, TailLane, VocabTile, VocabTiles};
use super::tail_reduce::{merge_red_dm, reduce_pair};
use super::tail_score::score_tile_red;
use super::types::{C4Hidden, C4LocalRows, HeadPeer4};
use crate::ops::collective::Pieces;

axes![HeadWave = 512];

pub(super) type HeadCl = m![HeadWave / 256];
pub(super) type HeadSl = m![VocabTile / 512, C4Hidden / 64];
pub(super) type HeadRedSl = m![VocabTile / 512, VocabTile % 512 / 256, HeadWave % 256 / 8];
pub(super) type RowSl = m![1 # 8, HeadWave % 256 / 8];

pub(super) type WTileDm =
    DmTensor<f8e4m3, Chips, HeadCl, HeadSl, m![VocabTile % 512, C4Hidden % 64]>;
type XTileDm = DmTensor<f8e4m3, Chips, HeadCl, HeadSl, m![HeadWave % 256, C4Hidden % 64]>;
pub(super) type XTileTrf = TrfTensor<
    f8e4m3,
    Chips,
    HeadCl,
    HeadSl,
    m![HeadWave % 8],
    m![HeadWave % 256 / 8, C4Hidden % 64],
>;

pub(super) fn load_tile(
    device: &mut Device,
    tail: &Exact43TailWeights,
    tile: usize,
    dst: &mut WTileDm,
) {
    tail.head_w
        .view()
        .tile::<m![VocabTiles], 1, m![
            VocabTiles = 1 # VocabTiles,
            VocabTile / 512,
            C4Hidden / 64,
            VocabTile % 512,
            C4Hidden % 64
        ]>(tile)
        .to_dm_view(&mut device.tdma, dst.view_mut());
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_vocab_shard(
    device: &mut Device,
    tail: &Exact43TailWeights,
    mut w_a: WTileDm,
    tail_global_fp8: &HbmTensor<f8e4m3, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden]>,
    _n_local: usize,
    local_max_f32: &mut HbmTensor<f32, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }]>,
    local_rev_i32: &mut HbmTensor<i32, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }]>,
) {
    let sc_dm: DmTensor<f32, Chips, HeadCl, HeadRedSl, m![1 # 8]> =
        tail.head_scale.view().to_dm(&mut device.tdma);

    let rev0_dm: DmTensor<i32, Chips, HeadCl, HeadRedSl, m![VocabTile % 256, HeadWave % 8]> = unsafe {
        tail.head_rev_id
            .view()
            .to_dm::<HeadCl, HeadRedSl, m![VocabTile % 256, TailLane]>(&mut device.tdma)
            .reshape()
    };

    let x_waves = unsafe {
        tail_global_fp8
            .view()
            .reshape::<Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> } / 512, HeadWave, C4Hidden]>()
    };
    let mut w_b = WTileDm::new();

    for wave in 0..HeadPeer4::SIZE {
        let x_dm: XTileDm = x_waves
            .clone()
            .tile::<m![{ Symbol<Pieces<C4LocalRows, 4>> } / 512], 1, m![
                { Symbol<Pieces<C4LocalRows, 4>> } / 512 = 1
                    # ({ Symbol<Pieces<C4LocalRows, 4>> } / 512),
                HeadWave,
                C4Hidden
            ]>(wave)
            .to_dm(&mut device.tdma);
        let x_trf: XTileTrf = device
            .sub
            .begin(x_dm.view())
            .fetch::<m![HeadWave % 8, HeadWave % 256 / 8, C4Hidden % 64 / 32], m![C4Hidden % 32]>()
            .collect::<m![HeadWave % 8, HeadWave % 256 / 8, C4Hidden % 64 / 32], m![C4Hidden % 32]>(
            )
            .to_trf();
        drop(x_dm);

        let mut tile_off_dm: DmTensor<i32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]> = device
            .main
            .begin(
                rev0_dm
                    .view()
                    .tile::<m![VocabTile % 256], 1, m![VocabTile % 256 = 1 # 256, HeadWave % 8]>(0),
            )
            .fetch::<m![1], m![HeadWave % 8]>()
            .collect::<m![1], m![HeadWave % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_final()
            .commit_trim::<m![HeadWave % 8]>()
            .commit();

        if wave != 0 {
            load_tile(device, tail, 0, &mut w_a);
        }
        load_tile(device, tail, 1, &mut w_b);
        let (mut acc_m, mut acc_r) = score_tile_red(
            device,
            tail,
            false,
            &w_a,
            &x_trf,
            &sc_dm,
            &rev0_dm,
            &mut tile_off_dm,
        );
        load_tile(device, tail, 2, &mut w_a);
        let (m1, r1) = score_tile_red(
            device,
            tail,
            false,
            &w_b,
            &x_trf,
            &sc_dm,
            &rev0_dm,
            &mut tile_off_dm,
        );
        (acc_m, acc_r) = merge_red_dm(device, acc_m, acc_r, m1, r1);

        for pair in 1..(VocabTiles::SIZE / 2 - 1) {
            let t0 = pair * 2;
            let t1 = t0 + 1;
            load_tile(device, tail, t1, &mut w_b);
            let (mt0, rt0) = score_tile_red(
                device,
                tail,
                false,
                &w_a,
                &x_trf,
                &sc_dm,
                &rev0_dm,
                &mut tile_off_dm,
            );
            (acc_m, acc_r) = merge_red_dm(device, acc_m, acc_r, mt0, rt0);
            load_tile(device, tail, t1 + 1, &mut w_a);
            let (mt1, rt1) = score_tile_red(
                device,
                tail,
                false,
                &w_b,
                &x_trf,
                &sc_dm,
                &rev0_dm,
                &mut tile_off_dm,
            );
            (acc_m, acc_r) = merge_red_dm(device, acc_m, acc_r, mt1, rt1);
        }
        load_tile(device, tail, 15, &mut w_b);
        let (m14, r14) = score_tile_red(
            device,
            tail,
            false,
            &w_a,
            &x_trf,
            &sc_dm,
            &rev0_dm,
            &mut tile_off_dm,
        );
        (acc_m, acc_r) = merge_red_dm(device, acc_m, acc_r, m14, r14);
        let (m15, r15) = score_tile_red(
            device,
            tail,
            true,
            &w_b,
            &x_trf,
            &sc_dm,
            &rev0_dm,
            &mut tile_off_dm,
        );
        (acc_m, acc_r) = merge_red_dm(device, acc_m, acc_r, m15, r15);
        drop(tile_off_dm);
        drop(x_trf);

        let g_max: DmTensor<f32, Chips, HeadCl, RowSl, m![VocabTile / 256, HeadWave % 8]> = device
            .sub
            .begin(acc_m.view())
            .fetch::<m![1], m![HeadWave % 8]>()
            .switch::<RowSl, m![VocabTile / 256]>(SwitchConfig::Broadcast1 {
                slice1: 8,
                slice0: 32,
            })
            .collect::<m![VocabTile / 256], m![HeadWave % 8]>()
            .commit_trim::<m![HeadWave % 8]>()
            .commit();
        drop(acc_m);
        let g_rev: DmTensor<i32, Chips, HeadCl, RowSl, m![VocabTile / 256, HeadWave % 8]> = device
            .sub
            .begin(acc_r.view())
            .fetch::<m![1], m![HeadWave % 8]>()
            .switch::<RowSl, m![VocabTile / 256]>(SwitchConfig::Broadcast1 {
                slice1: 8,
                slice0: 32,
            })
            .collect::<m![VocabTile / 256], m![HeadWave % 8]>()
            .commit_trim::<m![HeadWave % 8]>()
            .commit();
        drop(acc_r);

        let (out_m, out_r) =
            reduce_pair::<RowSl, VocabTile, m![VocabTile / 256]>(device, g_max, g_rev);
        type OutBurstSl = m![1 # 8, HeadWave % 256 / 64, 1 # 8];
        let out_m_b: DmTensor<f32, Chips, HeadCl, OutBurstSl, m![HeadWave % 64 / 8, HeadWave % 8]> =
            device
                .sub
                .begin(unsafe {
                    out_m.view().reshape::<
                        Chips,
                        HeadCl,
                        m![1 # 8, HeadWave % 256 / 64, HeadWave % 64 / 8],
                        m![HeadWave % 8],
                    >()
                })
                .fetch::<m![1], m![HeadWave % 8]>()
                .switch::<OutBurstSl, m![HeadWave % 64 / 8]>(SwitchConfig::Broadcast1 {
                    slice1: 8,
                    slice0: 1,
                })
                .collect::<m![HeadWave % 64 / 8], m![HeadWave % 8]>()
                .commit_trim::<m![HeadWave % 8]>()
                .commit();
        let out_r_b: DmTensor<i32, Chips, HeadCl, OutBurstSl, m![HeadWave % 64 / 8, HeadWave % 8]> =
            device
                .sub
                .begin(unsafe {
                    out_r.view().reshape::<
                        Chips,
                        HeadCl,
                        m![1 # 8, HeadWave % 256 / 64, HeadWave % 64 / 8],
                        m![HeadWave % 8],
                    >()
                })
                .fetch::<m![1], m![HeadWave % 8]>()
                .switch::<OutBurstSl, m![HeadWave % 64 / 8]>(SwitchConfig::Broadcast1 {
                    slice1: 8,
                    slice0: 1,
                })
                .collect::<m![HeadWave % 64 / 8], m![HeadWave % 8]>()
                .commit_trim::<m![HeadWave % 8]>()
                .commit();
        drop(out_m);
        drop(out_r);
        out_m_b.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                local_max_f32
                    .view_mut()
                    .reshape::<Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> } / 512, HeadWave]>()
            }
            .tile::<m![{ Symbol<Pieces<C4LocalRows, 4>> } / 512], 1, m![
                { Symbol<Pieces<C4LocalRows, 4>> } / 512 = 1
                    #{!} ({ Symbol<Pieces<C4LocalRows, 4>> } / 512),
                HeadWave
            ]>(wave),
        );
        out_r_b.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                local_rev_i32
                    .view_mut()
                    .reshape::<Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> } / 512, HeadWave]>()
            }
            .tile::<m![{ Symbol<Pieces<C4LocalRows, 4>> } / 512], 1, m![
                { Symbol<Pieces<C4LocalRows, 4>> } / 512 = 1
                    #{!} ({ Symbol<Pieces<C4LocalRows, 4>> } / 512),
                HeadWave
            ]>(wave),
        );
        drop(out_m_b);
        drop(out_r_b);
    }
    drop(w_a);
    drop(w_b);
    drop(rev0_dm);
    drop(sc_dm);
}
