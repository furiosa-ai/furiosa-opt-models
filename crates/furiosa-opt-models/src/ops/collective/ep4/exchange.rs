//! Runtime-count lossless INT8+scale 4-chip `AllToAll<4>` on `pdma` + double-buffered peer add.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    Blk32, Cl, CombBlk, ExchangedInt8, ExchangedScale, FastSl, GlobalRows, O4, Pair2, Peers4,
};
use crate::load::Load;
use crate::ops::collective::{ChipMap, Pieces};
use crate::tensor::memory::residency::Residency;
use crate::tensor::{parallel::Shard, scalar::Value};

/// Runtime-count 4-chip `AllToAll<4>` exchange + FP32 sum + residual add.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct PeerExchange<MaxLocal: AxisName, Hidden: AxisName>(
    PhantomData<fn() -> (MaxLocal, Hidden)>,
);

impl<MaxLocal: AxisName, Hidden: AxisName> PeerExchange<MaxLocal, Hidden> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Exchanges lossless `(i8, f32 scale)` `256`-row chunks on `pdma` with split overlap
    /// (`work0` behind chunk 0, `work1` behind remaining chunks), then adds peers + `shared_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn exchange_split(
        &self,
        device: &mut Device,
        local_i8: &GlobalRows<i8, MaxLocal, Hidden>,
        local_sc: &HbmTensor<f32, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden / 32]>,
        shared_out: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        ex_i8: &mut ExchangedInt8<MaxLocal, Hidden>,
        ex_sc: &mut ExchangedScale<MaxLocal, Hidden>,
        out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        mut work0: impl FnMut(&mut Device, &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>),
        mut work1: impl FnMut(&mut Device),
    ) {
        axes![Chunk256 = 256];
        const {
            assert!(
                MaxLocal::SIZE >= Chunk256::SIZE && MaxLocal::SIZE.is_multiple_of(Chunk256::SIZE)
            );
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        let chunks = (n_local + Chunk256::SIZE - 1) / Chunk256::SIZE;
        let src_i8 = unsafe {
            local_i8
                .view()
                .reshape::<ChipMap<4>, m![{ O4 }, MaxLocal / 256, Chunk256, Hidden]>()
        };
        let src_sc = unsafe {
            local_sc
                .view()
                .reshape::<ChipMap<4>, m![{ O4 }, MaxLocal / 256, Chunk256, Hidden / 32]>()
        };
        let mut send_c = |dev: &mut Device, c: usize| {
            let si = src_i8.clone().tile::<
                m![MaxLocal / 256],
                1,
                m![{ O4 }, MaxLocal / 256 = 1 # (MaxLocal / 256), Chunk256, Hidden],
            >(c);
            let di = unsafe {
                ex_i8.view_mut().reshape::<
                    m![{ O4 }],
                    m![{ Symbol<Shard<4>> }, MaxLocal / 256, Chunk256, Hidden],
                >()
            }
            .tile::<
                m![MaxLocal / 256],
                1,
                m![{ Symbol<Shard<4>> }, MaxLocal / 256 = 1 #{!} (MaxLocal / 256), Chunk256, Hidden],
            >(c);
            si.to_hbm_view(&mut dev.pdma, di);

            let ss = src_sc.clone().tile::<
                m![MaxLocal / 256],
                1,
                m![{ O4 }, MaxLocal / 256 = 1 # (MaxLocal / 256), Chunk256, Hidden / 32],
            >(c);
            let ds = unsafe {
                ex_sc.view_mut().reshape::<
                    m![{ O4 }],
                    m![{ Symbol<Shard<4>> }, MaxLocal / 256, Chunk256, Hidden / 32],
                >()
            }
            .tile::<
                m![MaxLocal / 256],
                1,
                m![{ Symbol<Shard<4>> }, MaxLocal / 256 = 1 #{!} (MaxLocal / 256), Chunk256, Hidden / 32],
            >(c);
            ss.to_hbm_view(&mut dev.pdma, ds);
        };
        send_c(device, 0);
        work0(device, shared_out);
        for c in 1..chunks {
            send_c(device, c);
        }
        work1(device);
        self.reduce_peers(device, ex_i8, ex_sc, shared_out, n_local, out_bf16);
    }

    /// Exchanges lossless `(i8, f32 scale)` `256`-row chunks on `pdma` overlapped with `work0`/`work1`,
    /// then dequantizes all 4 peers in FP32 and adds `shared_out` -> `out_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub fn exchange_int8(
        &self,
        device: &mut Device,
        local_i8: &GlobalRows<i8, MaxLocal, Hidden>,
        local_sc: &HbmTensor<f32, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden / 32]>,
        shared_out: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        ex_i8: &mut ExchangedInt8<MaxLocal, Hidden>,
        ex_sc: &mut ExchangedScale<MaxLocal, Hidden>,
        out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        work0: impl FnMut(&mut Device, &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>),
        work1: impl FnMut(&mut Device),
    ) {
        self.exchange_split(
            device, local_i8, local_sc, shared_out, live_local, ex_i8, ex_sc, out_bf16, work0,
            work1,
        );
    }

    fn reduce_peers(
        &self,
        device: &mut Device,
        ex_i8: &ExchangedInt8<MaxLocal, Hidden>,
        ex_sc: &ExchangedScale<MaxLocal, Hidden>,
        shared_out: &HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        n_local: usize,
        out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
    ) {
        type TileI8<H> = DmTensor<i8, ChipMap<4>, Cl, FastSl<H>, m![CombBlk % 4, H % (H / 16)]>;
        type TileSc<H> =
            DmTensor<f32, ChipMap<4>, Cl, FastSl<H>, m![CombBlk % 4, H % (H / 16) / 32]>;
        type TileF32<H> = DmTensor<f32, ChipMap<4>, Cl, FastSl<H>, m![CombBlk % 4, H % (H / 16)]>;

        let waves = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;
        let ex_i8_w = unsafe {
            ex_i8
                .view()
                .reshape::<ChipMap<4>, m![Peers4, MaxLocal / 128, CombBlk, Hidden]>()
        };
        let ex_sc_w = unsafe {
            ex_sc
                .view()
                .reshape::<ChipMap<4>, m![Peers4, MaxLocal / 128, CombBlk, Hidden / 32]>()
        };
        let sh_w = unsafe {
            shared_out
                .view()
                .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>()
        };
        let (mut qi_a, mut qi_b) = (TileI8::<Hidden>::new(), TileI8::<Hidden>::new());
        let (mut sc_a, mut sc_b) = (TileSc::<Hidden>::new(), TileSc::<Hidden>::new());

        let load_peer = |dev: &mut Device,
                         w: usize,
                         p: usize,
                         qd: &mut TileI8<Hidden>,
                         sd: &mut TileSc<Hidden>| {
            ex_i8_w
                .clone()
                .tile::<m![Peers4], 1, m![Peers4 = 1 # 4, MaxLocal / 128, CombBlk, Hidden]>(p)
                .tile::<
                    m![MaxLocal / 128],
                    1,
                    m![Peers4 = 1 # 4, MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden],
                >(w)
                .to_dm_view(&mut dev.tdma, qd.view_mut());
            ex_sc_w
                .clone()
                .tile::<m![Peers4], 1, m![Peers4 = 1 # 4, MaxLocal / 128, CombBlk, Hidden / 32]>(p)
                .tile::<
                    m![MaxLocal / 128],
                    1,
                    m![Peers4 = 1 # 4, MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden / 32],
                >(w)
                .to_dm_view(&mut dev.tdma, sd.view_mut());
        };

        let acc_peer = |dev: &mut Device,
                        acc: TileF32<Hidden>,
                        qd: &TileI8<Hidden>,
                        sd: &TileSc<Hidden>|
         -> TileF32<Hidden> {
            let sc_row: DmTensor<
                    f32,
                    ChipMap<4>,
                    Cl,
                    FastSl<Hidden>,
                    m![CombBlk % 4, Hidden % (Hidden / 16) / 32, 1 # 8],
                > = dev
                    .main
                    .begin(sd.view())
                    .fetch::<
                        m![CombBlk % 4, Hidden % (Hidden / 16) / 32 / 8],
                        m![Hidden % (Hidden / 16) / 32 % 8],
                    >()
                    .collect::<
                        m![CombBlk % 4, Hidden % (Hidden / 16) / 32 / 8],
                        m![Hidden % (Hidden / 16) / 32 % 8],
                    >()
                    .transpose::<
                        m![
                            CombBlk % 4,
                            Hidden % (Hidden / 16) / 32 / 8,
                            Hidden % (Hidden / 16) / 32 % 8
                        ],
                        m![1 # 8],
                    >()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            let sc_vrf: VrfTensor<
                f32,
                ChipMap<4>,
                Cl,
                FastSl<Hidden>,
                m![CombBlk % 4, Hidden % (Hidden / 16) / 32, 1 # 8],
            > = dev
                .sub
                .begin(sc_row.view())
                .fetch::<m![CombBlk % 4, Hidden % (Hidden / 16) / 32], m![1 # 8]>()
                .collect::<m![CombBlk % 4, Hidden % (Hidden / 16) / 32], m![1 # 8]>()
                .to_vrf();
            drop(sc_row);

            let q_blk = unsafe {
                qd.view().reshape::<
                        ChipMap<4>,
                        Cl,
                        FastSl<Hidden>,
                        m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32],
                    >()
            };
            let peer_blk: DmTensor<
                    f32,
                    ChipMap<4>,
                    Cl,
                    FastSl<Hidden>,
                    m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32],
                > = dev
                    .main
                    .begin(q_blk)
                    .fetch::<m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32 / 32], m![Blk32 % 32]>()
                    .fetch_cast::<i32>()
                    .collect::<m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32 / 8], m![Blk32 % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp_to_fp(31)
                    .vector_narrow_split::<
                        m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32 / 4],
                        m![Blk32 % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sc_vrf)
                    .vector_widen_concat::<
                        m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32 / 8],
                        m![Blk32 % 8],
                    >()
                    .vector_final()
                    .commit_trim::<m![Blk32 % 8]>()
                    .commit();
            drop(sc_vrf);
            let peer_f32: TileF32<Hidden> = unsafe { peer_blk.reshape() };

            let next: TileF32<Hidden> = dev
                .main
                .begin_interleaved::<Pair2, _, _, _, _, _>(acc.view(), peer_f32.view())
                .fetch::<m![CombBlk % 4, Hidden % (Hidden / 16) / 8, Pair2], m![Hidden % 8]>()
                .collect::<m![CombBlk % 4, Hidden % (Hidden / 16) / 8, Pair2], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Pair2, m![CombBlk % 4, Hidden % (Hidden / 16) / 8]>()
                .vector_narrow_split::<m![CombBlk % 4, Hidden % (Hidden / 16) / 4], m![Hidden % 4]>(
                )
                .vector_fp_zip(FpBinaryOp::AddF)
                .vector_widen_concat::<m![CombBlk % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>(
                )
                .vector_final()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            drop(acc);
            drop(peer_f32);
            next
        };

        for w in 0..waves {
            let sh_dm: DmTensor<
                bf16,
                ChipMap<4>,
                Cl,
                FastSl<Hidden>,
                m![CombBlk % 4, Hidden % (Hidden / 16)],
            > = sh_w
                .clone()
                .tile::<
                    m![MaxLocal / 128],
                    1,
                    m![MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden],
                >(w)
                .to_dm(&mut device.tdma);
            load_peer(device, w, 0, &mut qi_a, &mut sc_a);
            let mut acc: TileF32<Hidden> = device
                .main
                .begin(sh_dm.view())
                .fetch::<m![CombBlk % 4, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![CombBlk % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            drop(sh_dm);

            load_peer(device, w, 1, &mut qi_b, &mut sc_b);
            acc = acc_peer(device, acc, &qi_a, &sc_a);
            load_peer(device, w, 2, &mut qi_a, &mut sc_a);
            acc = acc_peer(device, acc, &qi_b, &sc_b);
            load_peer(device, w, 3, &mut qi_b, &mut sc_b);
            acc = acc_peer(device, acc, &qi_a, &sc_a);
            acc = acc_peer(device, acc, &qi_b, &sc_b);

            let out_dm: DmTensor<
                bf16,
                ChipMap<4>,
                Cl,
                FastSl<Hidden>,
                m![CombBlk % 4, Hidden % (Hidden / 16)],
            > = device
                .main
                .begin(acc.view())
                .fetch::<m![CombBlk % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                .collect::<m![CombBlk % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            drop(acc);
            out_dm.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    out_bf16
                        .view_mut()
                        .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>()
                }
                .tile::<
                    m![MaxLocal / 128],
                    1,
                    m![MaxLocal / 128 = 1 #{!} (MaxLocal / 128), CombBlk, Hidden],
                >(w),
            );
        }
    }
}
