//! Double-buffered 64-head DP-attention with online `attn_sink` softmax ([`SparseAttend`]).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::attend_out::{preload_wave0, quantize_out_scaled};
use super::attend_step::{KvTile, MaskTile, QTile, StatTile, attend_block, attend_first};
use super::rotary_ops::load_rope_tile;
use super::{
    AttnRedSl, Cl, Kblk, KvLandSl, KvPage32, MaskBiasBlocks, PageBlockOffsets, PagedLatentBlocks,
    QueryFp8, Rw,
};
use crate::load::Load;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

pub(crate) use super::attend_step::{
    KvTile as AttendKvTile, MaskTile as AttendMaskTile, QTile as AttendQTile,
};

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

    #[allow(clippy::too_many_arguments)]
    pub fn preload_wave0_into<Pages: AxisName, MaxBlocks: AxisName>(
        &self,
        device: &mut Device,
        queries: &QueryFp8<MaxRows, Heads, HeadDim, Chips>,
        cache: &PagedLatentBlocks<Pages, HeadDim, Chips>,
        offsets: &PageBlockOffsets<MaxRows, MaxBlocks, Chips>,
        mask_bias: &MaskBiasBlocks<MaxRows, MaxBlocks, Chips>,
        qd: &mut QTile<Heads, HeadDim, Chips>,
        kvd: &mut KvTile<HeadDim, Chips>,
        md: &mut MaskTile<Chips>,
    ) {
        preload_wave0(device, queries, cache, offsets, mask_bias, qd, kvd, md);
    }

    /// Runs online max-stabilized attention starting from preloaded wave-0 `(q_a, kv_a, m_a)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_fp8_preloaded<
        Pages: AxisName,
        MaxBlocks: AxisName,
        Groups: AxisName,
        GroupWidth: AxisName,
        const BLOCKS: usize,
        OnLast: FnMut(&mut Device),
    >(
        &self,
        device: &mut Device,
        mut q_a: QTile<Heads, HeadDim, Chips>,
        mut kv_a: KvTile<HeadDim, Chips>,
        mut m_a: MaskTile<Chips>,
        queries: &QueryFp8<MaxRows, Heads, HeadDim, Chips>,
        sinks: &HbmTensor<f32, Chips, m![Heads]>,
        cache: &PagedLatentBlocks<Pages, HeadDim, Chips>,
        offsets: &PageBlockOffsets<MaxRows, MaxBlocks, Chips>,
        mask_bias: &MaskBiasBlocks<MaxRows, MaxBlocks, Chips>,
        rope_c: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        rope_s: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        live: &Value<Chips>,
        qk_scale: f32,
        out_scale: f32,
        q_out: &mut HbmTensor<f8e4m3, Chips, m![MaxRows, Groups, GroupWidth]>,
        mut on_last_wave: OnLast,
    ) {
        const {
            assert!(Heads::SIZE >= 8 && Heads::SIZE.is_multiple_of(8));
            assert!(HeadDim::SIZE >= 256 && HeadDim::SIZE.is_multiple_of(256));
            assert!(Groups::SIZE * GroupWidth::SIZE == Heads::SIZE * HeadDim::SIZE);
            assert!(Heads::SIZE.is_multiple_of(Groups::SIZE) && Heads::SIZE / Groups::SIZE == 8);
            assert!(MaxRows::SIZE >= Rw::SIZE && MaxRows::SIZE.is_multiple_of(Rw::SIZE));
            assert!(BLOCKS >= 1 && BLOCKS <= MaxBlocks::SIZE && BLOCKS <= 5);
        }

        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + Rw::SIZE - 1) / Rw::SIZE;
        if waves == 0 {
            drop(q_a);
            drop(kv_a);
            drop(m_a);
            return;
        }
        let sink_flat: DmTensor<f32, Chips, Cl, AttnRedSl, m![Heads]> =
            sinks.to_dm(&mut device.tdma);
        let sink_init: StatTile<Heads, Chips> = device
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
        let off_w = offsets.view();
        let mask_w = mask_bias.view();

        let load_q = |dev: &mut Device, w: usize, qd: &mut QTile<Heads, HeadDim, Chips>| {
            q_w.clone()
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, HeadDim / 128, Heads, HeadDim % 128],
                >(w)
                .to_dm_view(&mut dev.tdma, qd.view_mut());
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

        let mut q_b = QTile::<Heads, HeadDim, Chips>::new();
        let mut kv_b = KvTile::<HeadDim, Chips>::new();
        let mut m_b = MaskTile::<Chips>::new();

        let mut run_wave =
            |dev: &mut Device,
             wave: usize,
             has_next: bool,
             q_cur: &QTile<Heads, HeadDim, Chips>,
             q_nxt: &mut QTile<Heads, HeadDim, Chips>,
             kv_0: &mut KvTile<HeadDim, Chips>,
             kv_1: &mut KvTile<HeadDim, Chips>,
             mk_0: &mut MaskTile<Chips>,
             mk_1: &mut MaskTile<Chips>,
             qo: &mut HbmTensor<f8e4m3, Chips, m![MaxRows, Groups, GroupWidth]>| {
                if 1 < BLOCKS {
                    load_kv_mask(dev, wave, 1, kv_1, mk_1);
                } else if has_next {
                    load_q(dev, wave + 1, q_nxt);
                    load_kv_mask(dev, wave + 1, 0, kv_1, mk_1);
                } else {
                    on_last_wave(dev);
                }
                let (rc_b, rs_b) =
                    load_rope_tile::<MaxRows, HeadDim, Chips>(dev, wave, rope_c, rope_s);
                let (mut m_acc, mut l_acc, mut acc_num) =
                    attend_first(dev, q_cur, qk_scale, &*kv_0, &*mk_0, &sink_init);

                #[unroll]
                for blk in 1..BLOCKS {
                    let (kvd, md) = if blk % 2 == 0 {
                        if blk + 1 < BLOCKS {
                            load_kv_mask(dev, wave, blk + 1, kv_1, mk_1);
                        } else if has_next {
                            load_q(dev, wave + 1, q_nxt);
                            load_kv_mask(dev, wave + 1, 0, kv_1, mk_1);
                        } else {
                            on_last_wave(dev);
                        }
                        (&*kv_0, &*mk_0)
                    } else {
                        if blk + 1 < BLOCKS {
                            load_kv_mask(dev, wave, blk + 1, kv_0, mk_0);
                        } else if has_next {
                            load_q(dev, wave + 1, q_nxt);
                            load_kv_mask(dev, wave + 1, 0, kv_0, mk_0);
                        } else {
                            on_last_wave(dev);
                        }
                        (&*kv_1, &*mk_1)
                    };
                    (m_acc, l_acc, acc_num) =
                        attend_block(dev, q_cur, qk_scale, kvd, md, m_acc, l_acc, acc_num);
                }
                drop(m_acc);
                let q_dst = unsafe {
                    qo.view_mut()
                        .reshape::<Chips, m![MaxRows / 128, Rw, Heads, HeadDim]>()
                }
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rw, Heads, HeadDim],
                >(wave);
                quantize_out_scaled::<Heads, HeadDim, Chips, _>(
                    dev, l_acc, out_scale, acc_num, rc_b, rs_b, q_dst,
                );
            };

        let flip = BLOCKS % 2 == 1;
        let pairs = waves / 2;
        for pair in 0..pairs {
            let w0 = pair * 2;
            let w1 = w0 + 1;
            if !flip {
                run_wave(
                    device, w0, true, &q_a, &mut q_b, &mut kv_a, &mut kv_b, &mut m_a, &mut m_b,
                    q_out,
                );
                run_wave(
                    device,
                    w1,
                    w1 + 1 < waves,
                    &q_b,
                    &mut q_a,
                    &mut kv_a,
                    &mut kv_b,
                    &mut m_a,
                    &mut m_b,
                    q_out,
                );
            } else {
                run_wave(
                    device, w0, true, &q_a, &mut q_b, &mut kv_a, &mut kv_b, &mut m_a, &mut m_b,
                    q_out,
                );
                run_wave(
                    device,
                    w1,
                    w1 + 1 < waves,
                    &q_b,
                    &mut q_a,
                    &mut kv_b,
                    &mut kv_a,
                    &mut m_b,
                    &mut m_a,
                    q_out,
                );
            }
        }
        if waves % 2 == 1 {
            run_wave(
                device,
                waves - 1,
                false,
                &q_a,
                &mut q_b,
                &mut kv_a,
                &mut kv_b,
                &mut m_a,
                &mut m_b,
                q_out,
            );
        }
        drop(sink_init);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_fp8<
        Pages: AxisName,
        MaxBlocks: AxisName,
        Groups: AxisName,
        GroupWidth: AxisName,
        const BLOCKS: usize,
        OnLast: FnMut(&mut Device),
    >(
        &self,
        device: &mut Device,
        queries: &QueryFp8<MaxRows, Heads, HeadDim, Chips>,
        sinks: &HbmTensor<f32, Chips, m![Heads]>,
        cache: &PagedLatentBlocks<Pages, HeadDim, Chips>,
        offsets: &PageBlockOffsets<MaxRows, MaxBlocks, Chips>,
        mask_bias: &MaskBiasBlocks<MaxRows, MaxBlocks, Chips>,
        rope_c: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        rope_s: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        live: &Value<Chips>,
        qk_scale: f32,
        out_scale: f32,
        q_out: &mut HbmTensor<f8e4m3, Chips, m![MaxRows, Groups, GroupWidth]>,
        on_last_wave: OnLast,
    ) {
        let mut q_a = QTile::<Heads, HeadDim, Chips>::new();
        let mut kv_a = KvTile::<HeadDim, Chips>::new();
        let mut m_a = MaskTile::<Chips>::new();
        self.preload_wave0_into(
            device, queries, cache, offsets, mask_bias, &mut q_a, &mut kv_a, &mut m_a,
        );
        self.forward_fp8_preloaded::<Pages, MaxBlocks, Groups, GroupWidth, BLOCKS, OnLast>(
            device,
            q_a,
            kv_a,
            m_a,
            queries,
            sinks,
            cache,
            offsets,
            mask_bias,
            rope_c,
            rope_s,
            live,
            qk_scale,
            out_scale,
            q_out,
            on_last_wave,
        );
    }
}
