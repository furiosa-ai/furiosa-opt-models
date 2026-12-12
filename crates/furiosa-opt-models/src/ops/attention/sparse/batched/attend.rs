//! Double-buffered 64-head DP-attention with online `attn_sink` softmax ([`SparseAttend`]).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::attend_out::{init_wave, quantize_out};
use super::attend_step::{KvTile, MaskTile, QTile, StatTile, attend_block};
use super::{
    AttnSl, Cl, Kblk, KvLandSl, KvPage32, MaskBiasBlocks, PageBlockOffsets, PagedLatentBlocks,
    QueryFp8, Rw, ScoreRedSl,
};
use crate::load::Load;
use crate::ops::linear::fp8::GroupedBlockScales;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

/// Double-buffered multi-head DP-attention leaf with `attn_sink` and additive mask bias.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct SparseAttend<MaxRows: AxisName, Heads: AxisName, HeadDim: AxisName, Chips: M = Chip>(
    PhantomData<fn() -> (MaxRows, Heads, HeadDim, Chips)>,
);

impl<MaxRows: AxisName, Heads: AxisName, HeadDim: AxisName, Chips: M + 'static>
    SparseAttend<MaxRows, Heads, HeadDim, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Runs online max-stabilized attention, emitting `256-B` grouped FP8 outputs directly from DM.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_fp8<
        Pages: AxisName,
        MaxBlocks: AxisName,
        Groups: AxisName,
        GroupWidth: AxisName,
        const BLOCKS: usize,
    >(
        &self,
        device: &mut Device,
        queries: &QueryFp8<MaxRows, Heads, HeadDim, Chips>,
        q_scales: &HbmTensor<f32, Chips, m![MaxRows, Heads]>,
        sinks: &HbmTensor<f32, Chips, m![Heads]>,
        cache: &PagedLatentBlocks<Pages, HeadDim, Chips>,
        offsets: &PageBlockOffsets<MaxRows, MaxBlocks, Chips>,
        mask_bias: &MaskBiasBlocks<MaxRows, MaxBlocks, Chips>,
        live: &Value<Chips>,
        base_qk_scale: f32,
        inv_kv_scale: f32,
        q_out: &mut HbmTensor<f8e4m3, Chips, m![MaxRows, Groups, GroupWidth]>,
        s_out: &mut GroupedBlockScales<MaxRows, Groups, GroupWidth, Chips>,
    ) {
        const {
            assert!(Heads::SIZE >= 8 && Heads::SIZE.is_multiple_of(8));
            assert!(HeadDim::SIZE >= 256 && HeadDim::SIZE.is_multiple_of(256));
            assert!(Groups::SIZE * GroupWidth::SIZE == Heads::SIZE * HeadDim::SIZE);
            assert!(Heads::SIZE.is_multiple_of(Groups::SIZE) && Heads::SIZE / Groups::SIZE == 8);
            assert!(MaxRows::SIZE >= Rw::SIZE && MaxRows::SIZE.is_multiple_of(Rw::SIZE));
            assert!(BLOCKS >= 1 && BLOCKS <= MaxBlocks::SIZE && BLOCKS <= 5);
        }
        type QsTile<H, C> = DmTensor<f32, C, Cl, ScoreRedSl, m![H]>;

        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + Rw::SIZE - 1) / Rw::SIZE;
        if waves == 0 {
            return;
        }
        let sink_flat: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads]> =
            sinks.to_dm(&mut device.tdma);
        let sink_init: StatTile<Heads, HeadDim, Chips> = device
            .main
            .begin(sink_flat.view())
            .fetch::<m![Heads / 8], m![Heads % 8]>()
            .collect::<m![Heads / 8], m![Heads % 8]>()
            .transpose::<m![Heads / 8, Heads % 8], m![1 # 8]>()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(sink_flat);

        let q_w = unsafe {
            queries
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, HeadDim / 128, Heads, HeadDim % 128]>()
        };
        let qs_w = unsafe {
            q_scales
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, Heads]>()
        };
        let off_w = offsets.view();
        let mask_w = mask_bias.view();

        let load_q = |dev: &mut Device,
                      w: usize,
                      qd: &mut QTile<Heads, HeadDim, Chips>,
                      qsd: &mut QsTile<Heads, Chips>| {
            q_w.clone()
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, HeadDim / 128, Heads, HeadDim % 128],
                >(w)
                .to_dm_view(&mut dev.tdma, qd.view_mut());
            qs_w.clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, Heads]>(w)
                .to_dm_view(&mut dev.tdma, qsd.view_mut());
        };
        let load_kv_mask = |dev: &mut Device,
                            w: usize,
                            blk: usize,
                            kvd: &mut KvTile<HeadDim, Chips>,
                            md: &mut MaskTile<Chips>| {
            let b_off: HbmTensor<i32, Chips, m![Rw, Kblk / 32]> = unsafe {
                off_w
                    .clone()
                    .tile::<
                        m![MaxRows / 128],
                        1,
                        m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks, Rw, Kblk / 32],
                    >(w)
                    .tile::<
                        m![MaxBlocks],
                        1,
                        m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks = 1 # MaxBlocks, Rw, Kblk / 32],
                    >(blk)
                    .alias()
            };
            cache
                .view()
                .gather::<m![Pages / 32], m![KvPage32, HeadDim]>()
                .by_byte_offsets::<m![Rw, Kblk / 32]>(&b_off)
                .to_dm_view(&mut dev.tdma, unsafe {
                    kvd.view_mut().reshape::<
                        Chips,
                        Cl,
                        KvLandSl<HeadDim>,
                        m![Kblk % 64 / 32, KvPage32, HeadDim % 256],
                    >()
                });
            mask_w
                .clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks, Rw, Kblk]>(
                    w,
                )
                .tile::<
                    m![MaxBlocks],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks = 1 # MaxBlocks, Rw, Kblk],
                >(blk)
                .to_dm_view(&mut dev.tdma, md.view_mut());
        };

        let (mut q_a, mut q_b) = (
            QTile::<Heads, HeadDim, Chips>::new(),
            QTile::<Heads, HeadDim, Chips>::new(),
        );
        let (mut qs_a, mut qs_b) = (QsTile::<Heads, Chips>::new(), QsTile::<Heads, Chips>::new());
        let (mut kv_a, mut kv_b) = (
            KvTile::<HeadDim, Chips>::new(),
            KvTile::<HeadDim, Chips>::new(),
        );
        let (mut m_a, mut m_b) = (MaskTile::<Chips>::new(), MaskTile::<Chips>::new());

        let run_wave =
            |dev: &mut Device,
             wave: usize,
             has_next: bool,
             q_cur: &QTile<Heads, HeadDim, Chips>,
             qs_cur: &QsTile<Heads, Chips>,
             q_nxt: &mut QTile<Heads, HeadDim, Chips>,
             qs_nxt: &mut QsTile<Heads, Chips>,
             kv_0: &mut KvTile<HeadDim, Chips>,
             kv_1: &mut KvTile<HeadDim, Chips>,
             mk_0: &mut MaskTile<Chips>,
             mk_1: &mut MaskTile<Chips>,
             qo: &mut HbmTensor<f8e4m3, Chips, m![MaxRows, Groups, GroupWidth]>,
             so: &mut GroupedBlockScales<MaxRows, Groups, GroupWidth, Chips>| {
                let (qk_scale_vrf, mut m_acc, mut l_acc, mut acc_num) =
                    init_wave(dev, q_cur, qs_cur, &sink_init, base_qk_scale);

                #[unroll]
                for blk in 0..BLOCKS {
                    let (kvd, md) = if blk % 2 == 0 {
                        if blk + 1 < BLOCKS {
                            load_kv_mask(dev, wave, blk + 1, kv_1, mk_1);
                        } else if has_next {
                            load_q(dev, wave + 1, q_nxt, qs_nxt);
                            load_kv_mask(dev, wave + 1, 0, kv_1, mk_1);
                        }
                        (&*kv_0, &*mk_0)
                    } else {
                        if blk + 1 < BLOCKS {
                            load_kv_mask(dev, wave, blk + 1, kv_0, mk_0);
                        } else if has_next {
                            load_q(dev, wave + 1, q_nxt, qs_nxt);
                            load_kv_mask(dev, wave + 1, 0, kv_0, mk_0);
                        }
                        (&*kv_1, &*mk_1)
                    };
                    (m_acc, l_acc, acc_num) =
                        attend_block(dev, q_cur, &qk_scale_vrf, kvd, md, m_acc, l_acc, acc_num);
                }
                drop(qk_scale_vrf);
                drop(m_acc);

                let inv_l: StatTile<Heads, HeadDim, Chips> = dev
                    .main
                    .begin(l_acc.view())
                    .fetch::<m![Heads], m![1 # 8]>()
                    .collect::<m![Heads], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_div_with_mode(BinaryArgMode::Mode10, inv_kv_scale)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                drop(l_acc);
                let inv_l_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
                    .sub
                    .begin(inv_l.view())
                    .fetch::<m![Heads], m![1 # 8]>()
                    .collect::<m![Heads], m![1 # 8]>()
                    .to_vrf();
                drop(inv_l);
                let q_dst = unsafe {
                    qo.view_mut()
                        .reshape::<Chips, m![MaxRows / 128, Rw, Heads, HeadDim]>()
                }
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rw, Heads, HeadDim],
                >(wave);
                let s_dst = unsafe {
                    so.view_mut().reshape::<Chips, m![
                        MaxRows / 128,
                        Heads / 8,
                        Rw / 64,
                        Heads % 8,
                        HeadDim / 128,
                        Rw % 64
                    ]>()
                }
                .tile::<m![MaxRows / 128], 1, m![
                    MaxRows / 128 = 1 #{!} (MaxRows / 128),
                    Heads / 8,
                    Rw / 64,
                    Heads % 8,
                    HeadDim / 128,
                    Rw % 64
                ]>(wave);
                quantize_out::<Heads, HeadDim, Groups, Chips, _, _>(
                    dev, acc_num, &inv_l_vrf, q_dst, s_dst,
                );
                drop(inv_l_vrf);
            };

        load_q(device, 0, &mut q_a, &mut qs_a);
        load_kv_mask(device, 0, 0, &mut kv_a, &mut m_a);
        let flip = BLOCKS % 2 == 1;
        let pairs = waves / 2;
        for pair in 0..pairs {
            let w0 = pair * 2;
            let w1 = w0 + 1;
            if !flip {
                run_wave(
                    device, w0, true, &q_a, &qs_a, &mut q_b, &mut qs_b, &mut kv_a, &mut kv_b,
                    &mut m_a, &mut m_b, q_out, s_out,
                );
                run_wave(
                    device,
                    w1,
                    w1 + 1 < waves,
                    &q_b,
                    &qs_b,
                    &mut q_a,
                    &mut qs_a,
                    &mut kv_a,
                    &mut kv_b,
                    &mut m_a,
                    &mut m_b,
                    q_out,
                    s_out,
                );
            } else {
                run_wave(
                    device, w0, true, &q_a, &qs_a, &mut q_b, &mut qs_b, &mut kv_a, &mut kv_b,
                    &mut m_a, &mut m_b, q_out, s_out,
                );
                run_wave(
                    device,
                    w1,
                    w1 + 1 < waves,
                    &q_b,
                    &qs_b,
                    &mut q_a,
                    &mut qs_a,
                    &mut kv_b,
                    &mut kv_a,
                    &mut m_b,
                    &mut m_a,
                    q_out,
                    s_out,
                );
            }
        }
        if waves % 2 == 1 {
            run_wave(
                device,
                waves - 1,
                false,
                &q_a,
                &qs_a,
                &mut q_b,
                &mut qs_b,
                &mut kv_a,
                &mut kv_b,
                &mut m_a,
                &mut m_b,
                q_out,
                s_out,
            );
        }
        drop(sink_init);
    }
}
