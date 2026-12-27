//! Decode wave-sliced KV cache loads, selective 256-key Pass-0/ping-pong reads, KV scatters,
//! and decode attention output stores.

use furiosa_opt_std::prelude::*;

use crate::models::decoder::attention::Head;
use crate::tensor::parallel::Chip;

use super::{
    AsrBatch, AsrKvSlots, AsrWave8, AsrWaves8, AttnCluster, AttnSlices, AttnSlicesW, BlkW32,
    DecodeKv256Dm, KvChunk128, KvChunk256, KvHbm, MaxAsrKvChunks128, MaxAsrKvChunks256, TalkGroups,
    TalkKvHeads, TalkQueries, TwoChunks,
};

type KvHbmW<'a, MaxChunks, KLen> =
    HbmTensorView<'a, bf16, Chip, m![TalkKvHeads, AsrWaves8, AsrWave8, MaxChunks, KLen, Head]>;

pub(crate) struct PreparedDecodeKvOffsets<'a> {
    full: &'a HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
    w1_1: Option<HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 1, AsrWave8 = 1]>>,
    w1_4: Option<HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 1, AsrWave8 = 4]>>,
    w1: Option<HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 1, AsrWave8]>>,
    w2: Option<HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 2, AsrWave8]>>,
    w4: Option<HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 4, AsrWave8]>>,
}

impl<'a> PreparedDecodeKvOffsets<'a> {
    pub(crate) fn prepare<const WAVES: usize>(
        device: &mut Device,
        kv_write_offsets: &'a HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
        kv_lanes: usize,
    ) -> Self {
        // SAFETY: `AsrBatch == AsrWaves8 * AsrWave8`.
        let off_w: HbmTensorView<'_, i32, Chip, m![TalkKvHeads, AsrWaves8, AsrWave8]> =
            unsafe { kv_write_offsets.view().reshape() };
        let mut out = Self {
            full: kv_write_offsets,
            w1_1: None,
            w1_4: None,
            w1: None,
            w2: None,
            w4: None,
        };
        macro_rules! prep_w {
            ($w:literal) => {{
                let mut off_t: HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = $w, AsrWave8]> =
                    HbmTensor::new();
                off_w
                    .tile::<m![AsrWaves8], $w, m![TalkKvHeads, AsrWaves8 = $w # 8, AsrWave8]>(0)
                    .to_hbm_view(&mut device.tdma, off_t.view_mut());
                Some(off_t)
            }};
        }
        if const { WAVES <= 1 } {
            let mut off_1: HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 1, AsrWave8 = 1]> =
                HbmTensor::new();
            let mut off_4: HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 1, AsrWave8 = 4]> =
                HbmTensor::new();
            let mut off_8: HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 1, AsrWave8]> =
                HbmTensor::new();
            let w0 =
                off_w.tile::<m![AsrWaves8], 1, m![TalkKvHeads, AsrWaves8 = 1 # 8, AsrWave8]>(0);
            if kv_lanes <= 1 {
                w0.tile::<m![AsrWave8], 1, m![TalkKvHeads, AsrWaves8 = 1 # 8, AsrWave8 = 1 # 8]>(0)
                    .to_hbm_view(&mut device.tdma, off_1.view_mut());
            } else if kv_lanes <= 4 {
                w0.tile::<m![AsrWave8], 4, m![TalkKvHeads, AsrWaves8 = 1 # 8, AsrWave8 = 4 # 8]>(0)
                    .to_hbm_view(&mut device.tdma, off_4.view_mut());
            } else {
                w0.to_hbm_view(&mut device.tdma, off_8.view_mut());
            }
            out.w1_1 = Some(off_1);
            out.w1_4 = Some(off_4);
            out.w1 = Some(off_8);
        } else if const { WAVES <= 2 } {
            out.w2 = prep_w!(2);
        } else if const { WAVES <= 4 } {
            out.w4 = prep_w!(4);
        }
        out
    }
}

pub(crate) fn load_decode_kv_chunk_k_waves<
    KLen: AxisName,
    MaxChunks: AxisName,
    const WAVES: usize,
>(
    device: &mut Device,
    kv_layer: &KvHbm,
    chunk: usize,
    kv_lanes: usize,
) -> DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![KLen, Head]> {
    // SAFETY: `AsrBatch == AsrWaves8 * AsrWave8` and `MaxAsrKvChunks * KvChunk == MaxChunks * KLen`.
    let kv_w: KvHbmW<'_, MaxChunks, KLen> = unsafe { kv_layer.view().reshape() };
    let mut dst_w: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![KLen, Head]> = DmTensor::new();

    macro_rules! load_chunk_w {
        ($w:literal) => {
            kv_w.tile::<m![AsrWaves8], $w, m![
                TalkKvHeads,
                AsrWaves8 = $w # 8,
                AsrWave8,
                MaxChunks,
                KLen,
                Head
            ]>(0)
            .tile::<m![MaxChunks], 1, m![
                TalkKvHeads,
                AsrWaves8 = $w # 8,
                AsrWave8,
                MaxChunks = 1 # ({ Symbol<MaxChunks> }),
                KLen,
                Head
            ]>(chunk)
            .to_dm_view(
                &mut device.tdma,
                dst_w.view_mut().slice_tile::<
                    m![AsrWaves8],
                    $w,
                    m![TalkKvHeads % 4, AsrWaves8 = $w #{!} 8, AsrWave8],
                >(0),
            );
        };
    }

    macro_rules! load_chunk_w0_lanes {
        ($lanes:literal) => {
            kv_w.tile::<m![AsrWaves8], 1, m![
                TalkKvHeads,
                AsrWaves8 = 1 # 8,
                AsrWave8,
                MaxChunks,
                KLen,
                Head
            ]>(0)
            .tile::<m![AsrWave8], $lanes, m![
                TalkKvHeads,
                AsrWaves8 = 1 # 8,
                AsrWave8 = $lanes # 8,
                MaxChunks,
                KLen,
                Head
            ]>(0)
            .tile::<m![MaxChunks], 1, m![
                TalkKvHeads,
                AsrWaves8 = 1 # 8,
                AsrWave8 = $lanes # 8,
                MaxChunks = 1 # ({ Symbol<MaxChunks> }),
                KLen,
                Head
            ]>(chunk)
            .to_dm_view(
                &mut device.tdma,
                dst_w
                    .view_mut()
                    .slice_tile::<
                        m![AsrWaves8],
                        1,
                        m![TalkKvHeads % 4, AsrWaves8 = 1 #{!} 8, AsrWave8],
                    >(0)
                    .slice_tile::<
                        m![AsrWave8],
                        $lanes,
                        m![TalkKvHeads % 4, AsrWaves8 = 1 #{!} 8, AsrWave8 = $lanes #{!} 8],
                    >(0),
            );
        };
    }

    if const { WAVES <= 1 } {
        if kv_lanes <= 1 {
            load_chunk_w0_lanes!(1);
        } else if kv_lanes <= 4 {
            load_chunk_w0_lanes!(4);
        } else {
            load_chunk_w!(1);
        }
    } else if const { WAVES <= 2 } {
        load_chunk_w!(2);
    } else if const { WAVES <= 4 } {
        load_chunk_w!(4);
    } else {
        kv_w.tile::<m![MaxChunks], 1, m![
            TalkKvHeads,
            AsrWaves8,
            AsrWave8,
            MaxChunks = 1 # ({ Symbol<MaxChunks> }),
            KLen,
            Head
        ]>(chunk)
            .to_dm_view(&mut device.tdma, dst_w.view_mut());
    }
    // SAFETY: `AsrWaves8 * AsrWave8 == AsrBatch`.
    unsafe { dst_w.reshape() }
}

pub(crate) fn store_attn_decode_waves<W: AxisName, const WAVES: usize>(
    device: &mut Device,
    out_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![TalkGroups, Head]>,
) -> HbmTensor<bf16, Chip, BlkW32<W, TalkQueries>> {
    type DecodeAttnStoreSlices = m![
        TalkKvHeads % 4,
        TalkGroups,
        Head / 64,
        AsrWaves8,
        AsrWave8 / 4
    ];
    // SAFETY: `AsrBatch == AsrWaves8 * AsrWave8` and `Head == 2 * 2 * 32`.
    let out_w: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        AttnSlicesW,
        m![TalkGroups, Head / 64, Head % 64 / 32, Head % 32],
    > = unsafe { out_dm.reshape() };
    let mut out_store: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        DecodeAttnStoreSlices,
        m![Head % 64 / 32, AsrWave8 % 4, Head % 32],
    > = DmTensor::new();
    out_w
        .view()
        .to_dm_view(&mut device.tdma, out_store.view_mut());
    let mut attn_hbm: HbmTensor<
        bf16,
        Chip,
        m![
            TalkKvHeads,
            TalkGroups,
            Head / 64,
            Head % 64 / 32,
            W,
            AsrWave8,
            Head % 32
        ],
    > = HbmTensor::new();
    macro_rules! store_w {
        ($w:literal) => {{
            // SAFETY: `W::SIZE == $w`.
            let dst_v: HbmTensorViewMut<
                '_,
                bf16,
                Chip,
                m![
                    TalkKvHeads,
                    TalkGroups,
                    Head / 64,
                    Head % 64 / 32,
                    AsrWaves8 = $w,
                    AsrWave8,
                    Head % 32
                ],
            > = unsafe { attn_hbm.view_mut().reshape() };
            out_store
                .view()
                .slice_tile::<
                    m![AsrWaves8],
                    $w,
                    m![
                        TalkKvHeads % 4,
                        TalkGroups,
                        Head / 64,
                        AsrWaves8 = $w # 8,
                        AsrWave8 / 4
                    ],
                >(0)
                .to_hbm_view(&mut device.tdma, dst_v);
        }};
    }
    if const { WAVES <= 1 } {
        store_w!(1);
    } else if const { WAVES <= 2 } {
        store_w!(2);
    } else if const { WAVES <= 4 } {
        store_w!(4);
    } else {
        // SAFETY: `W::SIZE == AsrWaves8::SIZE == 8`.
        let dst_v: HbmTensorViewMut<
            '_,
            bf16,
            Chip,
            m![
                TalkKvHeads,
                TalkGroups,
                Head / 64,
                Head % 64 / 32,
                AsrWaves8,
                AsrWave8,
                Head % 32
            ],
        > = unsafe { attn_hbm.view_mut().reshape() };
        out_store.view().to_hbm_view(&mut device.tdma, dst_v);
    }
    // SAFETY: `TalkKvHeads * TalkGroups * (Head / 32) == TalkQueries / 32`.
    unsafe { attn_hbm.reshape() }
}

pub(crate) fn scatter_kv_decode_waves<const WAVES: usize>(
    device: &mut Device,
    k_layer: &mut KvHbm,
    v_layer: &mut KvHbm,
    k_dm_1d: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
    v_dm_1d: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
    kv_offsets: &PreparedDecodeKvOffsets<'_>,
    kv_lanes: usize,
) {
    macro_rules! scatter_pair {
        ($off:expr, $k_view:expr, $v_view:expr) => {{
            // SAFETY: `TalkKvHeads * AsrBatch * MaxAsrKvChunks * KvChunk == AsrKvSlots`.
            let k_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
                unsafe { k_layer.view_mut().reshape() };
            k_flat
                .scatter::<m![AsrKvSlots], m![Head]>()
                .by_byte_offsets($off)
                .from_dm_view(&mut device.tdma, $k_view);
            let v_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
                unsafe { v_layer.view_mut().reshape() };
            v_flat
                .scatter::<m![AsrKvSlots], m![Head]>()
                .by_byte_offsets($off)
                .from_dm_view(&mut device.tdma, $v_view);
        }};
    }

    // SAFETY: `AsrBatch == AsrWaves8 * AsrWave8`.
    let k_w: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlicesW, m![Head]> =
        unsafe { k_dm_1d.clone().reshape() };
    let v_w: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlicesW, m![Head]> =
        unsafe { v_dm_1d.clone().reshape() };

    macro_rules! scatter_w {
        ($w:literal, $field:ident) => {
            scatter_pair!(
                kv_offsets.$field.as_ref().unwrap().view(),
                k_w.slice_tile::<m![AsrWaves8], $w, m![TalkKvHeads % 4, AsrWaves8 = $w # 8, AsrWave8]>(0),
                v_w.slice_tile::<m![AsrWaves8], $w, m![TalkKvHeads % 4, AsrWaves8 = $w # 8, AsrWave8]>(0)
            )
        };
    }

    macro_rules! scatter_w0_lanes {
        ($lanes:literal, $field:ident) => {
            scatter_pair!(
                kv_offsets.$field.as_ref().unwrap().view(),
                k_w.slice_tile::<m![AsrWaves8], 1, m![TalkKvHeads % 4, AsrWaves8 = 1 # 8, AsrWave8]>(0)
                    .slice_tile::<m![AsrWave8], $lanes, m![TalkKvHeads % 4, AsrWaves8 = 1 # 8, AsrWave8 = $lanes # 8]>(0),
                v_w.slice_tile::<m![AsrWaves8], 1, m![TalkKvHeads % 4, AsrWaves8 = 1 # 8, AsrWave8]>(0)
                    .slice_tile::<m![AsrWave8], $lanes, m![TalkKvHeads % 4, AsrWaves8 = 1 # 8, AsrWave8 = $lanes # 8]>(0)
            )
        };
    }

    if const { WAVES <= 1 } {
        if kv_lanes <= 1 {
            scatter_w0_lanes!(1, w1_1);
        } else if kv_lanes <= 4 {
            scatter_w0_lanes!(4, w1_4);
        } else {
            scatter_w!(1, w1);
        }
    } else if const { WAVES <= 2 } {
        scatter_w!(2, w2);
    } else if const { WAVES <= 4 } {
        scatter_w!(4, w4);
    } else {
        scatter_pair!(kv_offsets.full.view(), k_dm_1d, v_dm_1d);
    }
}

/// Minimal single-descriptor decode KV scatter for `FastAsrMixedLaunch`.
#[inline(always)]
pub(crate) fn scatter_kv_decode_mixed(
    device: &mut Device,
    k_layer: &mut KvHbm,
    v_layer: &mut KvHbm,
    k_dm: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
    v_dm: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
    kv_write_offsets: &HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
) {
    // SAFETY: `TalkKvHeads * AsrBatch * MaxAsrKvChunks * KvChunk == AsrKvSlots`.
    let k_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
        unsafe { k_layer.view_mut().reshape() };
    let v_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
        unsafe { v_layer.view_mut().reshape() };
    k_flat
        .scatter::<m![AsrKvSlots], m![Head]>()
        .by_byte_offsets(kv_write_offsets.view())
        .from_dm_view(&mut device.tdma, k_dm);
    v_flat
        .scatter::<m![AsrKvSlots], m![Head]>()
        .by_byte_offsets(kv_write_offsets.view())
        .from_dm_view(&mut device.tdma, v_dm);
}

/// Selectively overwrite ONLY the waves with `wave_chunks[w] > c_start_64` in an already-initialized
/// finite 256-key DM buffer (`[TwoChunks, KvChunk128, Head]`) directly from HBM `kv_layer`.
pub(crate) fn load_decode_kv_256_selective_into<const HALF: usize, const WAVES: usize>(
    device: &mut Device,
    kv_layer: &KvHbm,
    dst_w: &mut DecodeKv256Dm,
    chunk: usize,
    c_start_64: usize,
    wave_chunks: &[usize; 8],
    kv_lanes: usize,
) {
    // SAFETY: `AsrBatch == 8 * 8` and `MaxAsrKvChunks * KvChunk == 4 * 2 * 128 == 8 * 128`.
    let kv_256: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![
            TalkKvHeads,
            AsrWaves8,
            AsrWave8,
            MaxAsrKvChunks256,
            TwoChunks,
            KvChunk128,
            Head
        ],
    > = unsafe { kv_layer.view().reshape() };
    let kv_128: KvHbmW<'_, MaxAsrKvChunks128, KvChunk128> = unsafe { kv_layer.view().reshape() };

    macro_rules! load_with_mode {
        ($mode:ident, $src:expr, $max_ch:ty, $n_ch:literal, [$($tail:tt)*], $dst_base:expr, range($start:expr, $len:literal)) => {
            $src.tile::<m![AsrWaves8], $len, m![
                TalkKvHeads,
                AsrWaves8 = $len # 8,
                AsrWave8,
                $max_ch,
                $($tail)*
            ]>($start)
            .tile::<m![$max_ch], 1, m![
                TalkKvHeads,
                AsrWaves8 = $len # 8,
                AsrWave8,
                $max_ch = 1 # $n_ch,
                $($tail)*
            ]>(chunk)
            .to_dm_view(
                &mut device.tdma,
                $dst_base.slice_tile::<
                    m![AsrWaves8],
                    $len,
                    m![TalkKvHeads % 4, AsrWaves8 = $len #{!} 8, AsrWave8],
                >($start),
            );
        };
        ($mode:ident, $src:expr, $max_ch:ty, $n_ch:literal, [$($tail:tt)*], $dst_base:expr, w0_lanes($lanes:literal)) => {
            $src.tile::<m![AsrWaves8], 1, m![
                TalkKvHeads,
                AsrWaves8 = 1 # 8,
                AsrWave8,
                $max_ch,
                $($tail)*
            ]>(0)
            .tile::<m![AsrWave8], $lanes, m![
                TalkKvHeads,
                AsrWaves8 = 1 # 8,
                AsrWave8 = $lanes # 8,
                $max_ch,
                $($tail)*
            ]>(0)
            .tile::<m![$max_ch], 1, m![
                TalkKvHeads,
                AsrWaves8 = 1 # 8,
                AsrWave8 = $lanes # 8,
                $max_ch = 1 # $n_ch,
                $($tail)*
            ]>(chunk)
            .to_dm_view(
                &mut device.tdma,
                $dst_base
                    .slice_tile::<
                        m![AsrWaves8],
                        1,
                        m![TalkKvHeads % 4, AsrWaves8 = 1 #{!} 8, AsrWave8],
                    >(0)
                    .slice_tile::<
                        m![AsrWave8],
                        $lanes,
                        m![TalkKvHeads % 4, AsrWaves8 = 1 #{!} 8, AsrWave8 = $lanes #{!} 8],
                    >(0),
            );
        };
        ($mode:ident, $src:expr, $max_ch:ty, $n_ch:literal, [$($tail:tt)*], $dst_base:expr, all) => {
            $src.tile::<m![$max_ch], 1, m![
                TalkKvHeads,
                AsrWaves8,
                AsrWave8,
                $max_ch = 1 # $n_ch,
                $($tail)*
            ]>(chunk)
            .to_dm_view(&mut device.tdma, $dst_base);
        };
    }

    macro_rules! dispatch_half {
        ($($sel:tt)+) => {
            if const { HALF < 2 } {
                load_with_mode!(
                    h128,
                    kv_128,
                    MaxAsrKvChunks128,
                    8,
                    [KvChunk128, Head],
                    dst_w
                        .view_mut()
                        .tile::<m![TwoChunks], 1, m![TwoChunks = 1 #{!} 2, KvChunk128, Head]>(HALF),
                    $($sel)+
                );
            } else {
                load_with_mode!(
                    h256,
                    kv_256,
                    MaxAsrKvChunks256,
                    4,
                    [TwoChunks, KvChunk128, Head],
                    dst_w.view_mut(),
                    $($sel)+
                );
            }
        };
    }

    macro_rules! load_waves_1by1 {
        ($($w:literal),+) => {
            $(
                if wave_chunks[$w] > c_start_64 {
                    dispatch_half!(range($w, 1));
                }
            )+
        };
    }

    if const { WAVES <= 1 } {
        if kv_lanes <= 1 {
            dispatch_half!(w0_lanes(1));
        } else if kv_lanes <= 4 {
            dispatch_half!(w0_lanes(4));
        } else {
            dispatch_half!(range(0, 1));
        }
    } else if const { WAVES <= 2 } {
        load_waves_1by1!(0, 1);
    } else if const { WAVES <= 4 } {
        load_waves_1by1!(0, 1, 2, 3);
    } else {
        let mut need_count = 0usize;
        #[unroll]
        for w in 0..8 {
            if wave_chunks[w] > c_start_64 {
                need_count += 1;
            }
        }
        if need_count >= 8 {
            dispatch_half!(all);
        } else {
            load_waves_1by1!(0, 1, 2, 3, 4, 5, 6, 7);
        }
    }
}

/// Load Pass-0 (`keys 0..256`) for both K and V into `[TwoChunks, KvChunk128, Head]` DM buffers,
/// selectively skipping `128..256` HBM reads for short waves while cross-copying finite Pass-0 data.
pub(crate) fn load_decode_kv_256_pass0_pair<const WAVES: usize>(
    device: &mut Device,
    k_layer: &KvHbm,
    v_layer: &KvHbm,
    wasted_128_256: usize,
    wave_chunks: &[usize; 8],
    kv_lanes: usize,
) -> (DecodeKv256Dm, DecodeKv256Dm) {
    let min_wasted = if const { WAVES <= 2 } { 1usize } else { 2usize };
    if const { WAVES >= 2 } && wasted_128_256 >= min_wasted {
        let mut k_buf: DecodeKv256Dm = DmTensor::new();
        let mut v_buf: DecodeKv256Dm = DmTensor::new();
        // SAFETY: `AsrBatch == 8 * 8` and `MaxAsrKvChunks * KvChunk == 8 * 128`.
        let k_128: KvHbmW<'_, MaxAsrKvChunks128, KvChunk128> = unsafe { k_layer.view().reshape() };
        let v_128: KvHbmW<'_, MaxAsrKvChunks128, KvChunk128> = unsafe { v_layer.view().reshape() };

        macro_rules! load_half0 {
            ($src:expr, $dst:expr) => {{
                let dst0 = $dst
                    .view_mut()
                    .tile::<m![TwoChunks], 1, m![TwoChunks = 1 #{!} 2, KvChunk128, Head]>(0);
                macro_rules! load_w {
                    ($w:literal) => {
                        $src.tile::<m![AsrWaves8], $w, m![TalkKvHeads, AsrWaves8 = $w # 8, AsrWave8, MaxAsrKvChunks128, KvChunk128, Head]>(0)
                            .tile::<m![MaxAsrKvChunks128], 1, m![TalkKvHeads, AsrWaves8 = $w # 8, AsrWave8, MaxAsrKvChunks128 = 1 # 8, KvChunk128, Head]>(0)
                            .to_dm_view(&mut device.tdma, dst0.slice_tile::<m![AsrWaves8], $w, m![TalkKvHeads % 4, AsrWaves8 = $w #{!} 8, AsrWave8]>(0));
                    };
                }
                if const { WAVES <= 2 } {
                    load_w!(2);
                } else if const { WAVES <= 4 } {
                    load_w!(4);
                } else {
                    $src.tile::<m![MaxAsrKvChunks128], 1, m![TalkKvHeads, AsrWaves8, AsrWave8, MaxAsrKvChunks128 = 1 # 8, KvChunk128, Head]>(0)
                        .to_dm_view(&mut device.tdma, dst0);
                }
            }};
        }

        macro_rules! copy_half0_to_half1 {
            ($src:expr, $dst:expr) => {
                device
                    .main
                    .begin(
                        $src.view()
                            .tile::<m![TwoChunks], 1, m![TwoChunks = 1 # 2, KvChunk128, Head]>(0),
                    )
                    .fetch::<m![KvChunk128, Head / 16], m![Head % 16]>()
                    .collect::<m![KvChunk128, Head / 16], m![Head % 16]>()
                    .commit_trim::<m![Head % 16]>()
                    .commit_view(
                        $dst.view_mut()
                            .tile::<m![TwoChunks], 1, m![TwoChunks = 1 #{!} 2, KvChunk128, Head]>(1),
                    );
            };
        }

        load_half0!(k_128, k_buf);
        load_half0!(v_128, v_buf);
        copy_half0_to_half1!(k_buf, v_buf);
        load_decode_kv_256_selective_into::<1, WAVES>(
            device,
            v_layer,
            &mut v_buf,
            1,
            2,
            wave_chunks,
            kv_lanes,
        );
        copy_half0_to_half1!(v_buf, k_buf);
        load_decode_kv_256_selective_into::<1, WAVES>(
            device,
            k_layer,
            &mut k_buf,
            1,
            2,
            wave_chunks,
            kv_lanes,
        );
        (k_buf, v_buf)
    } else {
        // SAFETY: `AsrBatch == AsrWaves8 * AsrWave8` and `KvChunk256 == TwoChunks * KvChunk128`.
        let k_buf: DecodeKv256Dm = unsafe {
            load_decode_kv_chunk_k_waves::<KvChunk256, MaxAsrKvChunks256, WAVES>(
                device, k_layer, 0, kv_lanes,
            )
            .reshape()
        };
        let v_buf: DecodeKv256Dm = unsafe {
            load_decode_kv_chunk_k_waves::<KvChunk256, MaxAsrKvChunks256, WAVES>(
                device, v_layer, 0, kv_lanes,
            )
            .reshape()
        };
        (k_buf, v_buf)
    }
}

/// Selectively prefetch pass `c256 >= 1` (`256*c256 .. 256*(c256+1)`) into `dst_w`.
pub(crate) fn load_decode_kv_256_next_selective_into<const WAVES: usize>(
    device: &mut Device,
    kv_layer: &KvHbm,
    dst_w: &mut DecodeKv256Dm,
    c256: usize,
    active_chunks: usize,
    wave_chunks: &[usize; 8],
    kv_lanes: usize,
) {
    let c_start_64 = 4 * c256;
    if active_chunks <= c_start_64 + 2 {
        load_decode_kv_256_selective_into::<0, WAVES>(
            device,
            kv_layer,
            dst_w,
            2 * c256,
            c_start_64,
            wave_chunks,
            kv_lanes,
        );
    } else {
        load_decode_kv_256_selective_into::<2, WAVES>(
            device,
            kv_layer,
            dst_w,
            c256,
            c_start_64,
            wave_chunks,
            kv_lanes,
        );
    }
}
