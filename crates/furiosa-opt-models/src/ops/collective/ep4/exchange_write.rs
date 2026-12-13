//! Single-command FP8 `AllToAll<4>` + fused 1-pass-per-peer add + `ManifoldSite::write` in `FastSl` DM.

use furiosa_opt_std::prelude::*;

use super::{Cl, CombBlk, ExchangedFp8, FastSl, GlobalRows, O4, Pair2, PeerExchange, Peers4};
use crate::ops::collective::ChipMap;
use crate::ops::hyper::{HcDst, ManifoldSiteCache, StreamsHbm};
use crate::tensor::{parallel::Shard, scalar::Value};

axes![Terms5 = 5, TermsPad8 = 8];

impl<MaxLocal: AxisName, Hidden: AxisName> PeerExchange<MaxLocal, Hidden> {
    /// Exchanges scaled FP8 active `128`-row chunks on `pdma` overlapped with
    /// `work0`/`work1` + wave-0 stream/shared/factor prefetch, then fuses 4-peer add + `ManifoldMix`.
    #[allow(clippy::too_many_arguments)]
    pub fn exchange_write<Streams: AxisName>(
        &self,
        device: &mut Device,
        local_fp8: &GlobalRows<f8e4m3, MaxLocal, Hidden>,
        shared_out: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        streams_in: &StreamsHbm<ChipMap<4>, MaxLocal, Streams, Hidden>,
        site_cache: &ManifoldSiteCache<MaxLocal, ChipMap<4>>,
        live_local: &Value<ChipMap<4>>,
        inv_a2a_scale: f32,
        ex_fp8: &mut ExchangedFp8<MaxLocal, Hidden>,
        out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        out_streams: &mut StreamsHbm<ChipMap<4>, MaxLocal, Streams, Hidden>,
        mut work0: impl FnMut(&mut Device, &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>),
        mut work1: impl FnMut(&mut Device),
    ) {
        const {
            assert!(Streams::SIZE == 4);
            assert!(
                MaxLocal::SIZE >= CombBlk::SIZE && MaxLocal::SIZE.is_multiple_of(CombBlk::SIZE)
            );
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        let chunks = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;
        let src_f8 = unsafe {
            local_fp8
                .view()
                .reshape::<ChipMap<4>, m![{ O4 }, MaxLocal / 128, CombBlk, Hidden]>()
        };
        for c in 0..chunks {
            let sf = src_f8.clone().tile::<
                m![MaxLocal / 128],
                1,
                m![{ O4 }, MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden],
            >(c);
            let df = unsafe {
                ex_fp8.view_mut().reshape::<
                    m![{ O4 }],
                    m![{ Symbol<Shard<4>> }, MaxLocal / 128, CombBlk, Hidden],
                >()
            }
            .tile::<
                m![MaxLocal / 128],
                1,
                m![{ Symbol<Shard<4>> }, MaxLocal / 128 = 1 #{!} (MaxLocal / 128), CombBlk, Hidden],
            >(c);
            sf.to_hbm_view(&mut device.pdma, df);
        }

        work0(device, shared_out);
        work1(device);

        type PeersDm<H> =
            DmTensor<f8e4m3, ChipMap<4>, Cl, FastSl<H>, m![CombBlk % 4, Peers4, H % (H / 16)]>;
        type ShDm<H> = DmTensor<bf16, ChipMap<4>, Cl, FastSl<H>, m![CombBlk % 4, H % (H / 16)]>;
        type TermsDm<H> =
            DmTensor<bf16, ChipMap<4>, Cl, FastSl<H>, m![CombBlk % 4, Terms5, H % (H / 16)]>;
        type MixDm<H> = DmTensor<f32, ChipMap<4>, Cl, FastSl<H>, m![CombBlk % 4, TermsPad8, HcDst]>;

        let waves = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;
        let ex_w = unsafe {
            ex_fp8
                .view()
                .reshape::<ChipMap<4>, m![Peers4, MaxLocal / 128, CombBlk, Hidden]>()
        };
        let sh_w = unsafe {
            shared_out
                .view()
                .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>()
        };
        let s_w = unsafe {
            streams_in
                .view()
                .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Streams, Hidden]>()
        };
        let mw_w = unsafe {
            site_cache
                .mix_w
                .view()
                .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, TermsPad8, HcDst]>()
        };

        let (mut pr_a, mut pr_b) = (PeersDm::<Hidden>::new(), PeersDm::<Hidden>::new());
        let (mut sh_a, mut sh_b) = (ShDm::<Hidden>::new(), ShDm::<Hidden>::new());
        let (mut tm_a, mut tm_b) = (TermsDm::<Hidden>::new(), TermsDm::<Hidden>::new());
        let (mut fc_a, mut fc_b) = (MixDm::<Hidden>::new(), MixDm::<Hidden>::new());

        let load_meta = |dev: &mut Device,
                         w: usize,
                         sh: &mut ShDm<Hidden>,
                         tm: &mut TermsDm<Hidden>,
                         fc: &mut MixDm<Hidden>| {
            sh_w.clone()
                .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden]>(w)
                .to_dm_view(&mut dev.tdma, sh.view_mut());
            s_w.clone()
                .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Streams, Hidden]>(w)
                .to_dm_view(&mut dev.tdma, unsafe {
                    tm.view_mut().reshape::<ChipMap<4>, Cl, FastSl<Hidden>, m![CombBlk % 4, Streams # Terms5, Hidden % (Hidden / 16)]>()
                });
            mw_w.clone()
                .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, TermsPad8, HcDst]>(w)
                .to_dm_view(&mut dev.tdma, fc.view_mut());
        };
        let load_peers = |dev: &mut Device, w: usize, pr: &mut PeersDm<Hidden>| {
            #[unroll]
            for p in 0..4 {
                ex_w.clone()
                    .tile::<m![Peers4], 1, m![Peers4 = 1 # 4, MaxLocal / 128, CombBlk, Hidden]>(p)
                    .tile::<
                        m![MaxLocal / 128],
                        1,
                        m![Peers4 = 1 # 4, MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden],
                    >(w)
                    .to_dm_view(
                        &mut dev.tdma,
                        pr.view_mut().tile::<
                            m![Peers4],
                            1,
                            m![CombBlk % 4, Peers4 = 1 #{!} 4, Hidden % (Hidden / 16)],
                        >(p),
                    );
            }
        };

        let run_wave =
            |dev: &mut Device,
             w: usize,
             pr: &PeersDm<Hidden>,
             sh: &ShDm<Hidden>,
             tm: &mut TermsDm<Hidden>,
             fc: &MixDm<Hidden>,
             ob: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
             os: &mut StreamsHbm<ChipMap<4>, MaxLocal, Streams, Hidden>| {
                let coeff: VrfTensor<
                    f32,
                    ChipMap<4>,
                    Cl,
                    FastSl<Hidden>,
                    m![CombBlk % 4, Terms5, HcDst, 1 # 8],
                > = dev
                    .sub
                    .begin(unsafe {
                        fc.view().reshape::<
                        ChipMap<4>,
                        Cl,
                        FastSl<Hidden>,
                        m![CombBlk % 4, Terms5 # TermsPad8, HcDst],
                    >()
                    })
                    .fetch::<m![CombBlk % 4, Terms5, HcDst], m![1 # 8]>()
                    .collect::<m![CombBlk % 4, Terms5, HcDst], m![1 # 8]>()
                    .to_vrf();

                let p_sum: ShDm<Hidden> = dev
                .main
                .begin(pr.view())
                .fetch::<m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Peers4], m![Hidden % 32]>()
                .fetch_cast::<f32>()
                .collect::<
                    m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Peers4, Hidden % 32 / 8],
                    m![Hidden % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Peers4, Hidden % 32 / 4],
                    m![Hidden % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_a2a_scale)
                .vector_intra_slice_reduce::<
                    Peers4,
                    m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Hidden % 32 / 4],
                    m![Hidden % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![CombBlk % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();

                dev.main
                .begin_interleaved::<Pair2, _, _, _, _, _>(sh.view(), p_sum.view())
                .fetch::<m![CombBlk % 4, Pair2, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![CombBlk % 4, Pair2, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Pair2, m![CombBlk % 4, Hidden % (Hidden / 16) / 8]>()
                .vector_narrow_split::<m![CombBlk % 4, Hidden % (Hidden / 16) / 4], m![Hidden % 4]>()
                .vector_fp_zip(FpBinaryOp::AddF)
                .vector_widen_concat::<m![CombBlk % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit_view(tm.view_mut().tile::<
                    m![Terms5],
                    1,
                    m![CombBlk % 4, Terms5 = 1 #{!} Terms5, Hidden % (Hidden / 16)],
                >(Streams::SIZE));
                drop(p_sum);

                tm.view()
                .tile::<m![Terms5], 1, m![CombBlk % 4, Terms5 = 1 # Terms5, Hidden % (Hidden / 16)]>(
                    Streams::SIZE,
                )
                .to_hbm_view(
                    &mut dev.tdma,
                    unsafe {
                        ob.view_mut()
                            .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>()
                    }
                    .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 #{!} (MaxLocal / 128), CombBlk, Hidden]>(w),
                );

                let next_dm: DmTensor<
                bf16,
                ChipMap<4>,
                Cl,
                FastSl<Hidden>,
                m![CombBlk % 4, HcDst, Hidden % (Hidden / 16)],
            > = dev
                .main
                .begin(tm.view())
                .fetch::<m![CombBlk % 4, HcDst, Hidden % (Hidden / 16) / 16, Terms5], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![
                    CombBlk % 4,
                    HcDst,
                    Hidden % (Hidden / 16) / 16,
                    Terms5,
                    Hidden % 16 / 8
                ], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    CombBlk % 4,
                    HcDst,
                    Hidden % (Hidden / 16) / 16,
                    Terms5,
                    Hidden % 16 / 4
                ], m![Hidden % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &coeff)
                .vector_intra_slice_reduce::<
                    Terms5,
                    m![CombBlk % 4, HcDst, Hidden % (Hidden / 16) / 16, Hidden % 16 / 4],
                    m![Hidden % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![CombBlk % 4, HcDst, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
                drop(coeff);
                let next_s: DmTensor<
                    bf16,
                    ChipMap<4>,
                    Cl,
                    FastSl<Hidden>,
                    m![CombBlk % 4, Streams, Hidden % (Hidden / 16)],
                > = unsafe { next_dm.reshape() };
                next_s.view().to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    os.view_mut()
                        .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Streams, Hidden]>()
                }
                .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 #{!} (MaxLocal / 128), CombBlk, Streams, Hidden]>(w),
            );
            };

        load_meta(device, 0, &mut sh_a, &mut tm_a, &mut fc_a);
        load_peers(device, 0, &mut pr_a);
        for w in 0..waves {
            if w % 2 == 0 {
                if w + 1 < waves {
                    load_peers(device, w + 1, &mut pr_b);
                    load_meta(device, w + 1, &mut sh_b, &mut tm_b, &mut fc_b);
                }
                run_wave(
                    device,
                    w,
                    &pr_a,
                    &sh_a,
                    &mut tm_a,
                    &fc_a,
                    out_bf16,
                    out_streams,
                );
            } else {
                if w + 1 < waves {
                    load_peers(device, w + 1, &mut pr_a);
                    load_meta(device, w + 1, &mut sh_a, &mut tm_a, &mut fc_a);
                }
                run_wave(
                    device,
                    w,
                    &pr_b,
                    &sh_b,
                    &mut tm_b,
                    &fc_b,
                    out_bf16,
                    out_streams,
                );
            }
        }
    }
}
