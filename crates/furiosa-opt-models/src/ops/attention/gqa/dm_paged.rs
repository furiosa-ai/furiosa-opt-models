//! Dual-tier DM-output paged GQA attention (`Dm<Windowed<...>>`):
//! - `live <= 128`: reads queries from HBM and writes attended outputs directly into `output.dm`
//!   (`DmRows`), eliminating the `attn` HBM write + `quant_o::Begin` HBM read round-trip.
//! - `live > 128`: runs `flash_pe_wide` / `flash_pe` / `pass_hbm_pipelined` into `output.hbm`.

use furiosa_opt_std::prelude::*;

use super::flash_pe::PeQRows;
use super::flash_shared::{Cl2, Sl32};
use super::paged::Pages;
use super::partition::Geometry;
use super::{
    Cache, Cluster, KeyValue, Layout, Merged, Paged, TileRows, Tiles, Windowed, flash_pe,
    flash_pe_wide, flash_shared, shard,
};
use crate::ops::index::table::BlockIndex;
use crate::ops::linear::{DmHalf2, DmLane8, DmRowGrp8, DmRows, KChunk};
use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::tensor::cache::{Block, Blocks};
use crate::tensor::memory::Dm;
use crate::{Begin, Module, Op};

axes![
    PeChunks2 = 2,
    PeTiles4 = 4,
    PeChunks8 = 8,
    PeTiles1 = 1,
    GrpHalves2 = 2,
    Grp4 = 4,
    Active64 = 64,
    Groups16 = 16,
    Seqs1 = 1,
    Active128 = 128,
    Groups8 = 8,
    Seqs2 = 2,
    Blks2 = 2,
    Keys32 = 32,
    Blks4 = 4,
    Keys64 = 64,
    WideCl2 = 2,
    WideCache4k = 4096,
    WideBlocks4k = 256,
    WideCache2k = 2048,
    WideBlocks2k = 128,
    WideCache1k = 1024,
    WideBlocks1k = 64,
    SharedSl64 = 64,
    SharedR2 = 2,
    SharedSl256 = 256,
    SharedR4 = 4
];

type SingleCl = m![1 # 2];
type WideSlices4k<H> = m![H, WideCache4k / 128];
type WideMerged4k<H> = m![H, 1 # 32];
type DualPart8k<H, G, D, const S: usize, C> = Geometry<
    C,
    m![WideCl2],
    WideSlices4k<H>,
    m![H, 32],
    WideMerged4k<H>,
    m![1],
    m![G],
    m![D],
    m![WideCache4k % 128],
    WideCache4k,
    32,
    S,
>;
type SinglePart4k<H, G, D, const S: usize, C> = Geometry<
    C,
    SingleCl,
    WideSlices4k<H>,
    m![H, 32],
    WideMerged4k<H>,
    m![1],
    m![G],
    m![D],
    m![WideCache4k % 128],
    WideCache4k,
    32,
    S,
>;
type WideSlices2k<H> = m![H, WideCache2k / 64];
type WideMerged2k<H> = m![H, 1 # 32];
type DualPart4k<H, G, D, const S: usize, C> = Geometry<
    C,
    m![WideCl2],
    WideSlices2k<H>,
    m![H, 32],
    WideMerged2k<H>,
    m![1],
    m![G],
    m![D],
    m![WideCache2k % 64],
    WideCache2k,
    32,
    S,
>;
type SinglePart2k<H, G, D, const S: usize, C> = Geometry<
    C,
    SingleCl,
    WideSlices2k<H>,
    m![H, 32],
    WideMerged2k<H>,
    m![1],
    m![G],
    m![D],
    m![WideCache2k % 64],
    WideCache2k,
    32,
    S,
>;
type WideSlices1k<H> = m![H, WideCache1k / 32];
type WideMerged1k<H> = m![H, 1 # 32];
type WidePart1k<H, G, D, const S: usize, C> = Geometry<
    C,
    SingleCl,
    WideSlices1k<H>,
    m![H, 32],
    WideMerged1k<H>,
    m![1],
    m![G],
    m![D],
    m![WideCache1k % 32],
    WideCache1k,
    32,
    S,
>;

fn is_shared_windows<
    Rows: AxisName,
    Windows: AxisName,
    Active: AxisName,
    Sl: AxisName,
    Rps: AxisName,
    Chips: M,
>(
    device: &mut Device,
    table: &HbmTensor<i32, Chips, m![Rows, Windows, BlockIndex]>,
    lengths: &crate::ops::index::table::BlockCounts<Rows, Windows, Chips>,
    rest: usize,
) -> bool {
    const {
        assert!(Active::SIZE == Sl::SIZE * Rps::SIZE);
        assert!(Rows::SIZE.is_multiple_of(Active::SIZE));
        assert!(Sl::SIZE <= 256 && Sl::SIZE.is_multiple_of(8));
        assert!(BlockIndex::SIZE.is_multiple_of(8));
    }
    let mut acc: DmTensor<i32, Chips, SingleCl, m![1 # 256], m![1 # 8]> = DmTensor::new();
    let check_win = |device: &mut Device,
                     at: usize|
     -> DmTensor<i32, Chips, SingleCl, m![1 # 256], m![1 # 8]> {
        let mut row0_dm: DmTensor<i32, Chips, SingleCl, m![Sl # 256], m![BlockIndex]> =
            DmTensor::new();
        table
            .view()
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(0)
            .tile::<m![Windows], 1, m![Rows = 1 # Rows, Windows = 1 # Windows, BlockIndex]>(at)
            .to_dm_view(&mut device.tdma, row0_dm.view_mut());
        let row0_vrf: VrfTensor<
            i32,
            Chips,
            SingleCl,
            m![Sl # 256],
            m![BlockIndex / 8, BlockIndex % 8],
        > = device
            .sub
            .begin(row0_dm.view())
            .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
            .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
            .to_vrf();
        drop(row0_dm);

        let mut tab_dm: DmTensor<i32, Chips, SingleCl, m![Sl # 256], m![Rps, BlockIndex]> =
            DmTensor::new();
        // SAFETY: `Rows == (Rows / Active) * Sl * Rps`; tile 0 selects contiguous rows `0..Active`.
        unsafe {
            table
                .view()
                .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, BlockIndex]>(at)
                .reshape::<Chips, m![Rows / Active, Sl, Rps, Windows = 1 # Windows, BlockIndex]>()
        }
        .tile::<m![Rows / Active], 1, m![
            Rows / Active = 1 # (Rows / Active),
            Sl,
            Rps,
            Windows = 1 # Windows,
            BlockIndex
        ]>(0)
        .to_dm_view(&mut device.tdma, tab_dm.view_mut());

        let per_slice: DmTensor<i32, Chips, SingleCl, m![Sl # 256], m![Rps, 1 # 8]> = device
            .main
            .begin(tab_dm.view())
            .fetch::<m![Rps, BlockIndex / 8], m![BlockIndex % 8]>()
            .collect::<m![Rps, BlockIndex / 8], m![BlockIndex % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitXor, &row0_vrf)
            .vector_narrow_split::<m![Rps, BlockIndex / 4], m![BlockIndex % 4]>()
            .vector_intra_slice_reduce::<BlockIndex, m![Rps], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(tab_dm);

        let mut gathered: DmTensor<i32, Chips, SingleCl, m![1 # 256], m![Sl, Rps, 1 # 8]> =
            DmTensor::new();
        per_slice
            .view()
            .to_dm_view(&mut device.tdma, gathered.view_mut());
        // SAFETY: `Sl * Rps == Active`, preserving per-row max-xor layout.
        let gathered_flat: DmTensor<i32, Chips, SingleCl, m![1 # 256], m![Active, 1 # 8]> =
            unsafe { gathered.reshape() };

        let tab_diff: DmTensor<i32, Chips, SingleCl, m![1 # 256], m![1 # 8]> = device
            .main
            .begin(gathered_flat.view())
            .fetch::<m![Active], m![1 # 8]>()
            .collect::<m![Active], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<Active, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        let mut len_dm: DmTensor<i32, Chips, SingleCl, m![1 # 256], m![Active]> = DmTensor::new();
        // SAFETY: window `at` block counts for first `Active` rows (`<= 4 KB` on slice 0).
        unsafe {
            lengths
                .view()
                .tile::<m![Windows], 1, m![Windows = 1 # Windows, Rows]>(at)
                .reshape::<Chips, m![Windows = 1 # Windows, Active # Rows]>()
        }
        .to_dm_view(&mut device.tdma, len_dm.view_mut());
        let mut len0_dm: DmTensor<i32, Chips, SingleCl, m![1 # 256], m![1 # 8]> = DmTensor::new();
        lengths
            .view()
            .tile::<m![Windows], 1, m![Windows = 1 # Windows, Rows]>(at)
            .tile::<m![Rows], 1, m![Windows = 1 # Windows, Rows = 1 # Rows]>(0)
            .to_dm_view(&mut device.tdma, len0_dm.view_mut());
        let len0_vrf: VrfTensor<i32, Chips, SingleCl, m![1 # 256], m![1 # 8]> = device
            .sub
            .begin(len0_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let tab_vrf: VrfTensor<i32, Chips, SingleCl, m![1 # 256], m![1 # 8]> = device
            .sub
            .begin(tab_diff.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        device
            .main
            .begin(len_dm.view())
            .fetch::<m![Active / 8], m![Active % 8]>()
            .collect::<m![Active / 8], m![Active % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitXor, &len0_vrf)
            .vector_narrow_split::<m![Active / 4], m![Active % 4]>()
            .vector_intra_slice_reduce::<Active, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpI32::Max, &tab_vrf)
            .vector_clip(ClipBinaryOpI32::Min, 1)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    };
    let d0 = check_win(device, 0);
    d0.view().to_dm_view(&mut device.tdma, acc.view_mut());
    for step in 0..rest {
        let dw = check_win(device, step + 1);
        let dw_vrf: VrfTensor<i32, Chips, SingleCl, m![1 # 256], m![1 # 8]> = device
            .sub
            .begin(dw.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let merged: DmTensor<i32, Chips, SingleCl, m![1 # 256], m![1 # 8]> = device
            .main
            .begin(acc.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitOr, &dw_vrf)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        merged.view().to_dm_view(&mut device.tdma, acc.view_mut());
    }
    let mut out: crate::tensor::scalar::Value<Chips> = HbmTensor::new();
    acc.view().to_hbm_view(&mut device.tdma, out.view_mut());
    out.extent::<m![2]>() == 0
}

fn store_row0_dm<
    Rows: AxisName,
    Queries: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
    Cl: M,
    Sl: M,
>(
    device: &mut Device,
    merged: &DmTensor<bf16, Chips, Cl, Sl, m![1, Groups, Head]>,
    out: &mut DmRows<Rows, Queries, 32, Chips>,
) {
    type Kc<Q> = Symbol<KChunk<Q, 32>>;
    // SAFETY: `C0 = 8` puts row 0 in `DmRowGrp8[0]`, half 0, lane 0 across both clusters.
    let dst = unsafe {
        out.dm
            .view_mut()
            .slice_tile::<m![DmRowGrp8], 1, m![
                DmRowGrp8 = 1 #{!} DmRowGrp8,
                Queries / ({ Kc<Queries> })
            ]>(0)
            .tile::<m![DmHalf2], 1, m![
                DmHalf2 = 1 #{!} DmHalf2,
                DmLane8,
                Queries % ({ Kc<Queries> })
            ]>(0)
            .tile::<m![DmLane8], 1, m![
                DmHalf2 = 1 #{!} DmHalf2,
                DmLane8 = 1 #{!} DmLane8,
                Queries % ({ Kc<Queries> })
            ]>(0)
            .reshape::<
                Chips,
                m![2],
                m![1 # DmRowGrp8, Heads, Groups],
                m![1 # DmHalf2, 1 # DmLane8, Head],
            >()
    };
    merged.view().to_dm_view(&mut device.tdma, dst);
}

#[allow(clippy::too_many_arguments)]
fn attend_live1_hbm_to_dm<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    Chips: M,
    const SCALE: usize,
>(
    device: &mut Device,
    q_heads: HbmTensorView<'_, bf16, Chips, m![Rows, Heads, Groups, Head]>,
    blocks: &Blocks<Heads, Head, bf16, Chips>,
    read: &Pages<Rows, Windows, Chips>,
    rest: usize,
    output: &mut DmRows<Rows, Queries, 32, Chips>,
    mut on_tail: impl FnMut(&mut Device),
) {
    if const { Heads::SIZE == 8 && Windows::SIZE.is_multiple_of(16) } && rest >= 15 {
        let q0: DmTensor<bf16, Chips, m![2], m![Heads, 32], m![1, Groups, Head]> = q_heads
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Heads, Groups, Head]>(0)
            .to_dm(&mut device.tdma);
        // SAFETY: broadcast clusters `2` and slices `32` match `WideCl2` and `WideSlices4k`.
        let q_dm: DmTensor<bf16, Chips, m![WideCl2], WideSlices4k<Heads>, m![1, Groups, Head]> =
            unsafe { q0.reshape() };
        let load_8k = |device: &mut Device, at: usize| {
            // SAFETY: row 0 groups 16 consecutive 32-block windows contiguously into 2 clusters x 256 blocks.
            let entries: HbmTensor<i32, Chips, m![WideCl2, WideBlocks4k]> = unsafe {
                read.table
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(0)
                    .reshape::<Chips, m![Rows = 1 # Rows, Windows / 16, WideCl2, WideBlocks4k]>()
                    .tile::<m![Windows / 16], 1, m![
                        Rows = 1 # Rows,
                        Windows / 16 = 1 # (Windows / 16),
                        WideCl2,
                        WideBlocks4k
                    ]>(at)
                    .alias()
            };
            let raw: DmTensor<
                bf16,
                Chips,
                m![WideCl2],
                m![Heads, WideBlocks4k / 8],
                m![1, KeyValue, WideBlocks4k % 8, Block, Head],
            > = blocks
                .tokens
                .gather::<m![1], m![Block, KeyValue, Heads, Head]>()
                .by_byte_offsets(&entries)
                .to_dm(&mut device.tdma);
            // SAFETY: eight 16-token blocks fill each shard's 128 token slots.
            let kv: DmTensor<
                bf16,
                Chips,
                m![WideCl2],
                WideSlices4k<Heads>,
                m![1, KeyValue, WideCache4k % 128, Head],
            > = unsafe { raw.reshape() };
            let mut bias: DmTensor<
                f32,
                Chips,
                m![WideCl2],
                WideSlices4k<Heads>,
                m![1, Groups, WideCache4k % 128],
            > = DmTensor::new();
            // SAFETY: row 0 groups 16 consecutive 512-token windows into 2 clusters x 4096 slots.
            unsafe {
                read.bias
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, Cache]>(0)
                    .reshape::<Chips, m![Rows = 1 # Rows, Windows / 16, WideCl2, WideCache4k]>()
            }
            .tile::<m![Windows / 16], 1, m![
                Rows = 1 # Rows,
                Windows / 16 = 1 # (Windows / 16),
                WideCl2,
                WideCache4k
            ]>(at)
            .to_dm_view(&mut device.tdma, bias.view_mut());
            (kv, bias)
        };
        let attend_8k_first = |device: &mut Device,
                               kv: DmTensor<
            bf16,
            Chips,
            m![WideCl2],
            WideSlices4k<Heads>,
            m![1, KeyValue, WideCache4k % 128, Head],
        >,
                               bias: DmTensor<
            f32,
            Chips,
            m![WideCl2],
            WideSlices4k<Heads>,
            m![1, Groups, WideCache4k % 128],
        >| {
            <DualPart8k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::attend_online_first::<
                m![1],
                _,
                _,
                _,
            >(
                device,
                q_dm.view(),
                kv.view().tile::<m![KeyValue], 1, m![
                    1,
                    KeyValue = 1 # 2,
                    WideCache4k % 128,
                    Head
                ]>(0),
                kv.view().tile::<m![KeyValue], 1, m![
                    1,
                    KeyValue = 1 # 2,
                    WideCache4k % 128,
                    Head
                ]>(1),
                bias.view(),
            )
        };
        let attend_8k_next =
            |device: &mut Device,
             kv: DmTensor<
                bf16,
                Chips,
                m![WideCl2],
                WideSlices4k<Heads>,
                m![1, KeyValue, WideCache4k % 128, Head],
            >,
             bias: DmTensor<
                f32,
                Chips,
                m![WideCl2],
                WideSlices4k<Heads>,
                m![1, Groups, WideCache4k % 128],
            >,
             o: shard::Partial<DualPart8k<Heads, Groups, Head, SCALE, Chips>>,
             m: shard::Local<DualPart8k<Heads, Groups, Head, SCALE, Chips>>,
             l: shard::Local<DualPart8k<Heads, Groups, Head, SCALE, Chips>>| {
                <DualPart8k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::attend_online_next::<
                m![1],
                _,
                _,
                _,
            >(
                device,
                q_dm.view(),
                kv.view().tile::<m![KeyValue], 1, m![
                    1,
                    KeyValue = 1 # 2,
                    WideCache4k % 128,
                    Head
                ]>(0),
                kv.view().tile::<m![KeyValue], 1, m![
                    1,
                    KeyValue = 1 # 2,
                    WideCache4k % 128,
                    Head
                ]>(1),
                bias.view(),
                o,
                m,
                l,
            )
            };
        let mut finish_8k =
            |device: &mut Device,
             o: shard::Partial<DualPart8k<Heads, Groups, Head, SCALE, Chips>>,
             m: shard::Local<DualPart8k<Heads, Groups, Head, SCALE, Chips>>,
             l: shard::Local<DualPart8k<Heads, Groups, Head, SCALE, Chips>>| {
                let mut c0_o =
                    shard::Partial::<SinglePart4k<Heads, Groups, Head, SCALE, Chips>>::new();
                let mut c0_m =
                    shard::Local::<SinglePart4k<Heads, Groups, Head, SCALE, Chips>>::new();
                let mut c0_l =
                    shard::Local::<SinglePart4k<Heads, Groups, Head, SCALE, Chips>>::new();
                let mut c1_o =
                    shard::Partial::<SinglePart4k<Heads, Groups, Head, SCALE, Chips>>::new();
                let mut c1_m =
                    shard::Local::<SinglePart4k<Heads, Groups, Head, SCALE, Chips>>::new();
                let mut c1_l =
                    shard::Local::<SinglePart4k<Heads, Groups, Head, SCALE, Chips>>::new();
                o.view()
                    .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(0)
                    .to_dm_view(&mut device.tdma, c0_o.view_mut());
                m.view()
                    .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(0)
                    .to_dm_view(&mut device.tdma, c0_m.view_mut());
                l.view()
                    .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(0)
                    .to_dm_view(&mut device.tdma, c0_l.view_mut());
                o.view()
                    .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(1)
                    .to_dm_view(&mut device.tdma, c1_o.view_mut());
                m.view()
                    .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(1)
                    .to_dm_view(&mut device.tdma, c1_m.view_mut());
                l.view()
                    .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(1)
                    .to_dm_view(&mut device.tdma, c1_l.view_mut());
                let (fo, fm, fl) =
                <SinglePart4k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::fold_online(
                    device,
                    (c0_o, c0_m, c0_l),
                    (c1_o, c1_m, c1_l),
                );
                let merged =
                <SinglePart4k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::merge_online(
                    device, fo, fm, fl,
                );
                store_row0_dm::<Rows, Queries, Heads, Groups, Head, Chips, _, _>(
                    device, &merged, output,
                );
            };
        let wide_rest = rest / 16;
        if wide_rest == 1 {
            let (kv0, bias0) = load_8k(device, 0);
            let (kv1, bias1) = load_8k(device, 1);
            on_tail(device);
            let (o, m, l) = attend_8k_first(device, kv0, bias0);
            let (o, m, l) = attend_8k_next(device, kv1, bias1, o, m, l);
            finish_8k(device, o, m, l);
        } else {
            let (kv0, bias0) = load_8k(device, 0);
            let (mut o, mut m, mut l) = attend_8k_first(device, kv0, bias0);
            for at in 0..wide_rest {
                let (kv_w, bias_w) = load_8k(device, at + 1);
                (o, m, l) = attend_8k_next(device, kv_w, bias_w, o, m, l);
            }
            on_tail(device);
            finish_8k(device, o, m, l);
        }
    } else if const { Heads::SIZE == 8 && Windows::SIZE.is_multiple_of(8) } && rest == 7 {
        let q0: DmTensor<bf16, Chips, m![2], m![Heads, 32], m![1, Groups, Head]> = q_heads
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Heads, Groups, Head]>(0)
            .to_dm(&mut device.tdma);
        // SAFETY: broadcast clusters `2` and slices `32` match `WideCl2` and `WideSlices2k`.
        let q_dm: DmTensor<bf16, Chips, m![WideCl2], WideSlices2k<Heads>, m![1, Groups, Head]> =
            unsafe { q0.reshape() };
        // SAFETY: row 0 groups 8 consecutive 32-block windows across 2 clusters x 128 blocks.
        let entries: HbmTensor<i32, Chips, m![WideCl2, WideBlocks2k]> = unsafe {
            read.table
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(0)
                .reshape::<Chips, m![Rows = 1 # Rows, Windows / 8, WideCl2, WideBlocks2k]>()
                .tile::<m![Windows / 8], 1, m![
                    Rows = 1 # Rows,
                    Windows / 8 = 1 # (Windows / 8),
                    WideCl2,
                    WideBlocks2k
                ]>(0)
                .alias()
        };
        let raw: DmTensor<
            bf16,
            Chips,
            m![WideCl2],
            m![Heads, WideBlocks2k / 4],
            m![1, KeyValue, WideBlocks2k % 4, Block, Head],
        > = blocks
            .tokens
            .gather::<m![1], m![Block, KeyValue, Heads, Head]>()
            .by_byte_offsets(&entries)
            .to_dm(&mut device.tdma);
        // SAFETY: four 16-token blocks fill each shard's 64 token slots.
        let kv: DmTensor<
            bf16,
            Chips,
            m![WideCl2],
            WideSlices2k<Heads>,
            m![1, KeyValue, WideCache2k % 64, Head],
        > = unsafe { raw.reshape() };
        let mut bias: DmTensor<
            f32,
            Chips,
            m![WideCl2],
            WideSlices2k<Heads>,
            m![1, Groups, WideCache2k % 64],
        > = DmTensor::new();
        // SAFETY: row 0 groups 8 consecutive 512-token windows into 2 clusters x 2048 slots.
        unsafe {
            read.bias
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, Cache]>(0)
                .reshape::<Chips, m![Rows = 1 # Rows, Windows / 8, WideCl2, WideCache2k]>()
        }
        .tile::<m![Windows / 8], 1, m![
            Rows = 1 # Rows,
            Windows / 8 = 1 # (Windows / 8),
            WideCl2,
            WideCache2k
        ]>(0)
        .to_dm_view(&mut device.tdma, bias.view_mut());
        on_tail(device);
        let (o, m, l) =
            <DualPart4k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::attend_online_first::<
                m![1],
                _,
                _,
                _,
            >(
                device,
                q_dm.view(),
                kv.view().tile::<m![KeyValue], 1, m![
                    1,
                    KeyValue = 1 # 2,
                    WideCache2k % 64,
                    Head
                ]>(0),
                kv.view().tile::<m![KeyValue], 1, m![
                    1,
                    KeyValue = 1 # 2,
                    WideCache2k % 64,
                    Head
                ]>(1),
                bias.view(),
            );
        drop(kv);
        drop(bias);
        let mut c0_o = shard::Partial::<SinglePart2k<Heads, Groups, Head, SCALE, Chips>>::new();
        let mut c0_m = shard::Local::<SinglePart2k<Heads, Groups, Head, SCALE, Chips>>::new();
        let mut c0_l = shard::Local::<SinglePart2k<Heads, Groups, Head, SCALE, Chips>>::new();
        let mut c1_o = shard::Partial::<SinglePart2k<Heads, Groups, Head, SCALE, Chips>>::new();
        let mut c1_m = shard::Local::<SinglePart2k<Heads, Groups, Head, SCALE, Chips>>::new();
        let mut c1_l = shard::Local::<SinglePart2k<Heads, Groups, Head, SCALE, Chips>>::new();
        o.view()
            .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(0)
            .to_dm_view(&mut device.tdma, c0_o.view_mut());
        m.view()
            .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(0)
            .to_dm_view(&mut device.tdma, c0_m.view_mut());
        l.view()
            .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(0)
            .to_dm_view(&mut device.tdma, c0_l.view_mut());
        o.view()
            .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(1)
            .to_dm_view(&mut device.tdma, c1_o.view_mut());
        m.view()
            .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(1)
            .to_dm_view(&mut device.tdma, c1_m.view_mut());
        l.view()
            .cluster_tile::<m![WideCl2], 1, m![WideCl2 = 1 # 2]>(1)
            .to_dm_view(&mut device.tdma, c1_l.view_mut());
        let (fo, fm, fl) =
            <SinglePart2k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::fold_online(
                device,
                (c0_o, c0_m, c0_l),
                (c1_o, c1_m, c1_l),
            );
        let merged =
            <SinglePart2k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::merge_online(
                device, fo, fm, fl,
            );
        store_row0_dm::<Rows, Queries, Heads, Groups, Head, Chips, _, _>(device, &merged, output);
    } else if const { Heads::SIZE == 8 && Windows::SIZE.is_multiple_of(8) } && rest >= 4 {
        let q0: DmTensor<bf16, Chips, SingleCl, m![Heads, 32], m![1, Groups, Head]> = q_heads
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Heads, Groups, Head]>(0)
            .to_dm(&mut device.tdma);
        // SAFETY: broadcast slices match the 32 shards per KV head across Cluster 0's 256 slices.
        let q_dm: DmTensor<bf16, Chips, SingleCl, WideSlices4k<Heads>, m![1, Groups, Head]> =
            unsafe { q0.reshape() };
        let wide_rest = rest / 8;
        let load_4k = |device: &mut Device, at: usize| {
            // SAFETY: row 0 groups 8 consecutive 32-block windows contiguously into 256 blocks.
            let entries: HbmTensor<i32, Chips, m![WideBlocks4k]> = unsafe {
                read.table
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(0)
                    .reshape::<Chips, m![Rows = 1 # Rows, Windows / 8, WideBlocks4k]>()
                    .tile::<m![Windows / 8], 1, m![
                        Rows = 1 # Rows,
                        Windows / 8 = 1 # (Windows / 8),
                        WideBlocks4k
                    ]>(at)
                    .alias()
            };
            let raw: DmTensor<
                bf16,
                Chips,
                SingleCl,
                m![Heads, WideBlocks4k / 8],
                m![1, KeyValue, WideBlocks4k % 8, Block, Head],
            > = blocks
                .tokens
                .gather::<m![1], m![Block, KeyValue, Heads, Head]>()
                .by_byte_offsets(&entries)
                .to_dm(&mut device.tdma);
            // SAFETY: eight 16-token blocks fill each shard's 128 token slots.
            let kv: DmTensor<
                bf16,
                Chips,
                SingleCl,
                WideSlices4k<Heads>,
                m![1, KeyValue, WideCache4k % 128, Head],
            > = unsafe { raw.reshape() };
            let mut bias: DmTensor<
                f32,
                Chips,
                SingleCl,
                WideSlices4k<Heads>,
                m![1, Groups, WideCache4k % 128],
            > = DmTensor::new();
            // SAFETY: row 0 groups 8 consecutive 512-token windows into 4096 slots.
            unsafe {
                read.bias
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, Cache]>(0)
                    .reshape::<Chips, m![Rows = 1 # Rows, Windows / 8, WideCache4k]>()
            }
            .tile::<m![Windows / 8], 1, m![
                Rows = 1 # Rows,
                Windows / 8 = 1 # (Windows / 8),
                WideCache4k
            ]>(at)
            .to_dm_view(&mut device.tdma, bias.view_mut());
            (kv, bias)
        };
        let (kv0, bias0) = load_4k(device, 0);
        let (mut o, mut m, mut l) =
            <SinglePart4k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::attend_online_first::<
                m![1],
                _,
                _,
                _,
            >(
                device,
                q_dm.view(),
                kv0.view().tile::<m![KeyValue], 1, m![
                    1,
                    KeyValue = 1 # 2,
                    WideCache4k % 128,
                    Head
                ]>(0),
                kv0.view().tile::<m![KeyValue], 1, m![
                    1,
                    KeyValue = 1 # 2,
                    WideCache4k % 128,
                    Head
                ]>(1),
                bias0.view(),
            );
        drop(kv0);
        drop(bias0);
        for at in 0..wide_rest {
            let (kv_w, bias_w) = load_4k(device, at + 1);
            (o, m, l) =
                <SinglePart4k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::attend_online_next::<
                    m![1],
                    _,
                    _,
                    _,
                >(
                    device,
                    q_dm.view(),
                    kv_w.view().tile::<m![KeyValue], 1, m![
                        1,
                        KeyValue = 1 # 2,
                        WideCache4k % 128,
                        Head
                    ]>(0),
                    kv_w.view().tile::<m![KeyValue], 1, m![
                        1,
                        KeyValue = 1 # 2,
                        WideCache4k % 128,
                        Head
                    ]>(1),
                    bias_w.view(),
                    o,
                    m,
                    l,
                );
            drop(kv_w);
            drop(bias_w);
        }
        on_tail(device);
        let merged =
            <SinglePart4k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::merge_online(
                device, o, m, l,
            );
        store_row0_dm::<Rows, Queries, Heads, Groups, Head, Chips, _, _>(device, &merged, output);
    } else {
        let q0: DmTensor<bf16, Chips, SingleCl, m![Heads, 32], m![1, Groups, Head]> = q_heads
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Heads, Groups, Head]>(0)
            .to_dm(&mut device.tdma);
        // SAFETY: broadcast slices match the 32 shards per KV head across Cluster 0's 256 slices.
        let q_dm: DmTensor<bf16, Chips, SingleCl, WideSlices1k<Heads>, m![1, Groups, Head]> =
            unsafe { q0.reshape() };
        // SAFETY: row 0 groups 2 consecutive 32-block windows contiguously into 64 blocks.
        let entries: HbmTensor<i32, Chips, m![WideBlocks1k]> = unsafe {
            read.table
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(0)
                .reshape::<Chips, m![Rows = 1 # Rows, Windows / 2, WideBlocks1k]>()
                .tile::<m![Windows / 2], 1, m![
                    Rows = 1 # Rows,
                    Windows / 2 = 1 # (Windows / 2),
                    WideBlocks1k
                ]>(0)
                .alias()
        };
        let raw: DmTensor<
            bf16,
            Chips,
            SingleCl,
            m![Heads, WideBlocks1k / 2],
            m![1, KeyValue, WideBlocks1k % 2, Block, Head],
        > = blocks
            .tokens
            .gather::<m![1], m![Block, KeyValue, Heads, Head]>()
            .by_byte_offsets(&entries)
            .to_dm(&mut device.tdma);
        // SAFETY: two 16-token blocks fill each shard's 32 token slots.
        let kv: DmTensor<
            bf16,
            Chips,
            SingleCl,
            WideSlices1k<Heads>,
            m![1, KeyValue, WideCache1k % 32, Head],
        > = unsafe { raw.reshape() };
        let mut bias: DmTensor<
            f32,
            Chips,
            SingleCl,
            WideSlices1k<Heads>,
            m![1, Groups, WideCache1k % 32],
        > = DmTensor::new();
        // SAFETY: row 0 groups 2 consecutive 512-token windows into 1024 slots.
        unsafe {
            read.bias
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, Cache]>(0)
                .reshape::<Chips, m![Rows = 1 # Rows, Windows / 2, WideCache1k]>()
        }
        .tile::<m![Windows / 2], 1, m![
            Rows = 1 # Rows,
            Windows / 2 = 1 # (Windows / 2),
            WideCache1k
        ]>(0)
        .to_dm_view(&mut device.tdma, bias.view_mut());
        on_tail(device);
        let (o, m, l) =
            <WidePart1k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::attend_online_first::<
                m![1],
                _,
                _,
                _,
            >(
                device,
                q_dm.view(),
                kv.view()
                    .tile::<m![KeyValue], 1, m![1, KeyValue = 1 # 2, WideCache1k % 32, Head]>(0),
                kv.view()
                    .tile::<m![KeyValue], 1, m![1, KeyValue = 1 # 2, WideCache1k % 32, Head]>(1),
                bias.view(),
            );
        let merged =
            <WidePart1k<Heads, Groups, Head, SCALE, Chips> as shard::Partition>::merge_online(
                device, o, m, l,
            );
        store_row0_dm::<Rows, Queries, Heads, Groups, Head, Chips, _, _>(device, &merged, output);
    }
}

fn load_staged_hbm<
    Rows: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
    const N: usize,
>(
    device: &mut Device,
    q_heads: HbmTensorView<'_, bf16, Chips, m![Rows, Heads, Groups, Head]>,
    tile: usize,
) -> DmTensor<
    bf16,
    Chips,
    Cluster<Rows>,
    Merged<Rows, Heads>,
    m![{ TileRows<Rows, N> }, Groups, Head],
> {
    let mut staged: DmTensor<
        bf16,
        Chips,
        Cluster<Rows>,
        Merged<Rows, Heads>,
        m![{ TileRows<Rows, N> }, Groups, Head],
    > = DmTensor::new();
    // SAFETY: `Rows` splits into `[Tiles, TileRows, Lanes]` in row order.
    unsafe {
        q_heads.reshape::<Chips, m![
            { Tiles<Rows, N> },
            { TileRows<Rows, N> },
            { Layout<Rows>::Lanes },
            Heads,
            Groups,
            Head
        ]>()
    }
    .tile::<Tiles<Rows, N>, 1, m![
        { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
        { TileRows<Rows, N> },
        { Layout<Rows>::Lanes },
        Heads,
        Groups,
        Head
    ]>(tile)
    .to_dm_view(&mut device.tdma, staged.view_mut());
    staged
}

fn store_merged_c0_8<
    Rows: AxisName,
    Queries: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    merged: &DmTensor<
        bf16,
        Chips,
        Cluster<Rows>,
        Merged<Rows, Heads>,
        m![{ TileRows<Rows, 8> }, Groups, Head],
    >,
    out: &mut DmRows<Rows, Queries, 32, Chips>,
) {
    type Kc<Q> = Symbol<KChunk<Q, 32>>;
    // SAFETY: `C0 = 8` writes 8 rows to `DmRowGrp8`, half 0, lane 0 across both clusters.
    let dst = unsafe {
        out.dm
            .view_mut()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 #{!} DmHalf2, DmLane8, Queries % ({ Kc<Queries> })]>(0)
            .tile::<m![DmLane8], 1, m![
                DmHalf2 = 1 #{!} DmHalf2,
                DmLane8 = 1 #{!} DmLane8,
                Queries % ({ Kc<Queries> })
            ]>(0)
            .reshape::<
                Chips,
                m![2],
                m![{ TileRows<Rows, 8> }, { Layout<Rows>::Lanes }, Heads, Groups],
                m![1 # DmHalf2, 1 # DmLane8, Head],
            >()
    };
    merged.view().to_dm_view(&mut device.tdma, dst);
}

fn store_merged_tile32<
    Rows: AxisName,
    Queries: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    merged: &DmTensor<
        bf16,
        Chips,
        Cluster<Rows>,
        Merged<Rows, Heads>,
        m![{ TileRows<Rows, 32> }, Groups, Head],
    >,
    tile: usize,
    out: &mut DmRows<Rows, Queries, 32, Chips>,
) {
    type Kc<Q> = Symbol<KChunk<Q, 32>>;
    let half = tile / 2;
    let sub = tile % 2;
    // SAFETY: `tile` writes 32 rows into (`half`, `sub`) across both clusters.
    let half_dst = unsafe {
        out.dm
            .view_mut()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 #{!} DmHalf2, DmLane8, Queries % ({ Kc<Queries> })]>(half)
            .reshape::<
                Chips,
                m![2],
                m![GrpHalves2, Grp4, Queries / ({ Kc<Queries> })],
                m![DmHalf2 = 1 #{!} DmHalf2, DmLane8, Queries % ({ Kc<Queries> })],
            >()
    };
    if sub == 0 {
        // SAFETY: slice half 0 holds row groups 0..4 (`32` rows).
        let dst = unsafe {
            half_dst
                .slice_tile::<m![GrpHalves2], 1, m![
                    GrpHalves2 = 1 #{!} GrpHalves2,
                    Grp4,
                    Queries / ({ Kc<Queries> })
                ]>(0)
                .reshape::<
                    Chips,
                    m![2],
                    m![1 # GrpHalves2, { TileRows<Rows, 32> }, Heads, Groups],
                    m![1 # DmHalf2, { Layout<Rows>::Lanes }, Head],
                >()
        };
        merged.view().to_dm_view(&mut device.tdma, dst);
    } else {
        // SAFETY: slice half 1 holds row groups 4..8 (`32` rows).
        let dst = unsafe {
            half_dst
                .slice_tile::<m![GrpHalves2], 1, m![
                    GrpHalves2 = 1 #{!} GrpHalves2,
                    Grp4,
                    Queries / ({ Kc<Queries> })
                ]>(1)
                .reshape::<
                    Chips,
                    m![2],
                    m![1 # GrpHalves2, { TileRows<Rows, 32> }, Heads, Groups],
                    m![1 # DmHalf2, { Layout<Rows>::Lanes }, Head],
                >()
        };
        merged.view().to_dm_view(&mut device.tdma, dst);
    }
}

fn store_short_out64<
    Rows: AxisName,
    Queries: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    out_dm: &DmTensor<bf16, Chips, m![Cl2], m![Heads, Sl32], m![Seqs1, Groups, Head]>,
    out: &mut DmRows<Rows, Queries, 32, Chips>,
) {
    type Kc<Q> = Symbol<KChunk<Q, 32>>;
    // SAFETY: half 0 stores 64 rows `[Cl2=2, Sl32=32, Seqs1=1]` across both clusters.
    let dst = unsafe {
        out.dm
            .view_mut()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 #{!} DmHalf2, DmLane8, Queries % ({ Kc<Queries> })]>(0)
            .reshape::<
                Chips,
                m![2],
                m![Cl2, Sl32 / 8, Heads, Groups],
                m![1 # DmHalf2, Sl32 % 8, Seqs1, Head],
            >()
    };
    out_dm.view().to_dm_view(&mut device.tdma, dst);
}

fn store_short_out128<
    Rows: AxisName,
    Queries: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    out_dm: &DmTensor<bf16, Chips, m![Cl2], m![Heads, Sl32], m![Seqs2, Groups, Head]>,
    out: &mut DmRows<Rows, Queries, 32, Chips>,
) {
    // SAFETY: 128 rows `[Cl2=2, Sl32=32, Seqs2=2]` stored into `[DmHalf2=2, DmRowGrp8=8, DmLane8=8]`.
    let dst = unsafe {
        out.dm
            .view_mut()
            .reshape::<Chips, m![2], m![Sl32 / 4, Heads, Groups], m![Cl2, Sl32 % 4, Seqs2, Head]>()
    };
    out_dm.view().to_dm_view(&mut device.tdma, dst);
}

fn store_pe_out128<
    Rows: AxisName,
    Queries: AxisName,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    out_dm: &flash_pe::PeAcc<PeTiles1, Heads, Groups, Head, bf16, Chips>,
    out: &mut DmRows<Rows, Queries, 32, Chips>,
) {
    // SAFETY: `PeAcc` 128 rows `[PeQRows/8=16, PeQRows%8=8]` stored into `DmRows` across both clusters.
    let dst = unsafe {
        out.dm.view_mut().reshape::<
            Chips,
            m![2],
            m![PeQRows / 8 % 8, Heads, Groups],
            m![PeTiles1, PeQRows / 64, PeQRows % 8, Head],
        >()
    };
    out_dm.view().to_dm_view(&mut device.tdma, dst);
}

impl<Heads: AxisName, Groups: AxisName, Head: AxisName, const SCALE: usize>
    Dm<Windowed<Heads, Groups, Head, SCALE>>
{
    fn attend_with_guest<Windows: AxisName, Rows: AxisName, Queries: AxisName, Chips: M>(
        &self,
        device: &mut Device,
        (query, blocks, read, raw_live): (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, bf16, Chips>,
            &Pages<Rows, Windows, Chips>,
            usize,
        ),
        mut on_tail: impl FnMut(&mut Device),
    ) -> DmRows<Rows, Queries, 32, Chips> {
        const {
            assert!(Queries::SIZE == Heads::SIZE * Groups::SIZE * Head::SIZE);
            assert!(Heads::SIZE * Groups::SIZE == 32);
            assert!(Head::SIZE == 128);
            assert!(Heads::SIZE == 8 && Groups::SIZE == 4);
            assert!(Rows::SIZE == 1024);
        }
        let live = if raw_live > 0 { raw_live } else { 1 };
        let rest = read.rest.extent::<m![{ Symbol<super::Rest<Windows>> }]>();
        // SAFETY: `Queries == Heads * Groups * Head`, preserving row-major cell order.
        let q_heads = unsafe {
            query
                .view()
                .reshape::<Chips, m![Rows, Heads, Groups, Head]>()
        };
        let history = Paged {
            blocks,
            table: &read.table,
            lengths: &read.lengths,
        };
        let mut output = DmRows::<Rows, Queries, 32, Chips> {
            dm: DmTensor::new(),
            hbm: HbmTensor::new(),
        };
        if live > 128 {
            let mut out_h: HbmTensor<bf16, Chips, m![Rows, Heads, Groups, Head]> = HbmTensor::new();
            let shared_hit = if live == Rows::SIZE {
                is_shared_windows::<Rows, Windows, Rows, SharedSl256, SharedR4, Chips>(
                    device,
                    &read.table,
                    &read.lengths,
                    rest,
                )
            } else {
                false
            };
            if shared_hit && live == Rows::SIZE && (rest == 1 || rest == 3) {
                flash_pe_wide::attend_flash_pe_1024_with::<
                    Rows,
                    Heads,
                    Groups,
                    Head,
                    Windows,
                    Chips,
                    SCALE,
                >(
                    device, q_heads, &history, &read.bias, rest, &mut out_h, on_tail,
                );
            } else if shared_hit && live == Rows::SIZE {
                flash_pe::attend_flash_pe::<
                    Rows,
                    PeChunks2,
                    PeTiles4,
                    Heads,
                    Groups,
                    Head,
                    Windows,
                    Chips,
                    2,
                    64,
                    64,
                    SCALE,
                >(device, q_heads, &history, &read.bias, rest, &mut out_h);
                on_tail(device);
            } else {
                let wide = live.div_ceil(32);
                for tile in 0..wide {
                    self.0.pass_hbm_pipelined::<Rows, Windows, _, Chips, 32, 2>(
                        device,
                        (q_heads.clone(), &history, &read.bias, rest),
                        tile,
                        &mut out_h,
                    );
                }
                on_tail(device);
            }
            // SAFETY: inverse of row-major head reshaping above.
            let hbm: HbmTensor<bf16, Chips, m![Rows, Queries]> = unsafe { out_h.reshape() };
            output.hbm = hbm;
        } else if live == 1 {
            attend_live1_hbm_to_dm::<Heads, Groups, Head, Windows, Rows, Queries, Chips, SCALE>(
                device,
                q_heads,
                blocks,
                read,
                rest,
                &mut output,
                on_tail,
            );
        } else {
            let shared_hit = if live == 128 {
                is_shared_windows::<Rows, Windows, Active128, SharedSl64, SharedR2, Chips>(
                    device,
                    &read.table,
                    &read.lengths,
                    rest,
                )
            } else {
                false
            };
            if shared_hit && live == 128 {
                // SAFETY: `Rows == PeChunks8 * PeTiles1 * PeQRows`.
                let q_dm: flash_pe::PeAcc<PeTiles1, Heads, Groups, Head, bf16, Chips> = unsafe {
                    q_heads.reshape::<Chips, m![
                        PeChunks8,
                        PeTiles1,
                        PeQRows / 8,
                        PeQRows % 8,
                        Heads,
                        Groups,
                        Head
                    ]>()
                }
                .tile::<m![PeChunks8], 1, m![
                    PeChunks8 = 1 # PeChunks8,
                    PeTiles1,
                    PeQRows / 8,
                    PeQRows % 8,
                    Heads,
                    Groups,
                    Head
                ]>(0)
                .to_dm(&mut device.tdma);
                let out_dm = flash_pe::attend_flash_pe_dm128::<
                    Rows,
                    PeChunks8,
                    PeTiles1,
                    Heads,
                    Groups,
                    Head,
                    Windows,
                    Chips,
                    SCALE,
                >(device, q_dm, &history, &read.bias, rest, on_tail);
                store_pe_out128::<Rows, Queries, Heads, Groups, Head, Chips>(
                    device,
                    &out_dm,
                    &mut output,
                );
            } else {
                let mut handled_short = false;
                if !shared_hit && rest == 0 && (live == 64 || live == 128) {
                    if live == 64 {
                        let max_b = flash_shared::max_win0_blocks::<Rows, Windows, Active64, Chips>(
                            device,
                            &read.lengths,
                        );
                        if max_b <= 4 {
                            // SAFETY: `Rows == Groups16 * Cl2 * Sl32 * Seqs1`.
                            let q_dm: DmTensor<
                                bf16,
                                Chips,
                                m![Cl2],
                                m![Heads, Sl32],
                                m![Seqs1, Groups, Head],
                            > = unsafe {
                                q_heads.clone().reshape::<Chips, m![
                                    Groups16,
                                    Cl2,
                                    Sl32,
                                    Seqs1,
                                    Heads,
                                    Groups,
                                    Head
                                ]>()
                            }
                            .tile::<m![Groups16], 1, m![
                                Groups16 = 1 # Groups16,
                                Cl2,
                                Sl32,
                                Seqs1,
                                Heads,
                                Groups,
                                Head
                            ]>(0)
                            .to_dm(&mut device.tdma);
                            let out_dm = if max_b <= 2 {
                                flash_shared::attend_short_decode_dm_with::<
                                    Rows,
                                    Groups16,
                                    Seqs1,
                                    Blks2,
                                    Keys32,
                                    Heads,
                                    Groups,
                                    Head,
                                    Windows,
                                    Chips,
                                    SCALE,
                                >(
                                    device, q_dm, &history, &read.bias, &mut on_tail
                                )
                            } else {
                                flash_shared::attend_short_decode_dm_with::<
                                    Rows,
                                    Groups16,
                                    Seqs1,
                                    Blks4,
                                    Keys64,
                                    Heads,
                                    Groups,
                                    Head,
                                    Windows,
                                    Chips,
                                    SCALE,
                                >(
                                    device, q_dm, &history, &read.bias, &mut on_tail
                                )
                            };
                            store_short_out64::<Rows, Queries, Heads, Groups, Head, Chips>(
                                device,
                                &out_dm,
                                &mut output,
                            );
                            handled_short = true;
                        }
                    } else {
                        let max_b = flash_shared::max_win0_blocks::<Rows, Windows, Active128, Chips>(
                            device,
                            &read.lengths,
                        );
                        if max_b <= 4 {
                            // SAFETY: `Rows == Groups8 * Cl2 * Sl32 * Seqs2`.
                            let q_dm: DmTensor<
                                bf16,
                                Chips,
                                m![Cl2],
                                m![Heads, Sl32],
                                m![Seqs2, Groups, Head],
                            > = unsafe {
                                q_heads.clone().reshape::<Chips, m![
                                    Groups8,
                                    Cl2,
                                    Sl32,
                                    Seqs2,
                                    Heads,
                                    Groups,
                                    Head
                                ]>()
                            }
                            .tile::<m![Groups8], 1, m![
                                Groups8 = 1 # Groups8,
                                Cl2,
                                Sl32,
                                Seqs2,
                                Heads,
                                Groups,
                                Head
                            ]>(0)
                            .to_dm(&mut device.tdma);
                            let out_dm = if max_b <= 2 {
                                flash_shared::attend_short_decode_dm_with::<
                                    Rows,
                                    Groups8,
                                    Seqs2,
                                    Blks2,
                                    Keys32,
                                    Heads,
                                    Groups,
                                    Head,
                                    Windows,
                                    Chips,
                                    SCALE,
                                >(
                                    device, q_dm, &history, &read.bias, &mut on_tail
                                )
                            } else {
                                flash_shared::attend_short_decode_dm_with::<
                                    Rows,
                                    Groups8,
                                    Seqs2,
                                    Blks4,
                                    Keys64,
                                    Heads,
                                    Groups,
                                    Head,
                                    Windows,
                                    Chips,
                                    SCALE,
                                >(
                                    device, q_dm, &history, &read.bias, &mut on_tail
                                )
                            };
                            store_short_out128::<Rows, Queries, Heads, Groups, Head, Chips>(
                                device,
                                &out_dm,
                                &mut output,
                            );
                            handled_short = true;
                        }
                    }
                }
                if !handled_short {
                    if live <= 8 {
                        let staged = load_staged_hbm::<Rows, Heads, Groups, Head, Chips, 8>(
                            device, q_heads, 0,
                        );
                        if rest == 1 {
                            self.0.pass_pipelined_with::<Rows, Windows, _, Chips, 8, 1>(
                                device,
                                (&history, &read.bias, 1),
                                0,
                                staged,
                                |d, m| {
                                    store_merged_c0_8::<Rows, Queries, Heads, Groups, Head, Chips>(
                                        d,
                                        &m,
                                        &mut output,
                                    );
                                },
                                on_tail,
                            );
                        } else {
                            self.0.pass_pipelined_with::<Rows, Windows, _, Chips, 8, 2>(
                                device,
                                (&history, &read.bias, rest),
                                0,
                                staged,
                                |d, m| {
                                    store_merged_c0_8::<Rows, Queries, Heads, Groups, Head, Chips>(
                                        d,
                                        &m,
                                        &mut output,
                                    );
                                },
                                on_tail,
                            );
                        }
                    } else {
                        let wide = live.div_ceil(32);
                        if rest == 1 && wide == 4 {
                            self.0
                                .pass_4tiles_2win_paged_with::<Rows, Windows, Chips, 32>(
                                    device,
                                    (&history, &read.bias),
                                    |d, t| {
                                        load_staged_hbm::<Rows, Heads, Groups, Head, Chips, 32>(
                                            d,
                                            q_heads.clone(),
                                            t,
                                        )
                                    },
                                    |d, t, m| {
                                        store_merged_tile32::<
                                            Rows,
                                            Queries,
                                            Heads,
                                            Groups,
                                            Head,
                                            Chips,
                                        >(
                                            d, &m, t, &mut output
                                        );
                                    },
                                    on_tail,
                                );
                        } else if wide == 1 && rest == 7 {
                            let staged = load_staged_hbm::<Rows, Heads, Groups, Head, Chips, 32>(
                                device, q_heads, 0,
                            );
                            self.0.pass_8win_paged_with::<Rows, Windows, Chips, 32>(
                                device,
                                (&history, &read.bias),
                                0,
                                staged,
                                |d, m| {
                                    store_merged_tile32::<Rows, Queries, Heads, Groups, Head, Chips>(
                                        d,
                                        &m,
                                        0,
                                        &mut output,
                                    );
                                },
                                on_tail,
                            );
                        } else if wide == 1 && rest == 1 {
                            let staged = load_staged_hbm::<Rows, Heads, Groups, Head, Chips, 32>(
                                device, q_heads, 0,
                            );
                            self.0
                                .pass_pipelined_with::<Rows, Windows, _, Chips, 32, 1>(
                                    device,
                                    (&history, &read.bias, 1),
                                    0,
                                    staged,
                                    |d, m| {
                                        store_merged_tile32::<
                                            Rows,
                                            Queries,
                                            Heads,
                                            Groups,
                                            Head,
                                            Chips,
                                        >(
                                            d, &m, 0, &mut output
                                        );
                                    },
                                    on_tail,
                                );
                        } else if rest == 0 {
                            for tile in 0..wide {
                                let staged = load_staged_hbm::<Rows, Heads, Groups, Head, Chips, 32>(
                                    device,
                                    q_heads.clone(),
                                    tile,
                                );
                                self.0
                                    .pass_pipelined_with::<Rows, Windows, _, Chips, 32, 0>(
                                        device,
                                        (&history, &read.bias, 0),
                                        tile,
                                        staged,
                                        |d, m| {
                                            store_merged_tile32::<
                                                Rows,
                                                Queries,
                                                Heads,
                                                Groups,
                                                Head,
                                                Chips,
                                            >(
                                                d, &m, tile, &mut output
                                            );
                                        },
                                        |_| {},
                                    );
                            }
                            on_tail(device);
                        } else if rest == 1 {
                            for tile in 0..wide {
                                let staged = load_staged_hbm::<Rows, Heads, Groups, Head, Chips, 32>(
                                    device,
                                    q_heads.clone(),
                                    tile,
                                );
                                self.0
                                    .pass_pipelined_with::<Rows, Windows, _, Chips, 32, 1>(
                                        device,
                                        (&history, &read.bias, 1),
                                        tile,
                                        staged,
                                        |d, m| {
                                            store_merged_tile32::<
                                                Rows,
                                                Queries,
                                                Heads,
                                                Groups,
                                                Head,
                                                Chips,
                                            >(
                                                d, &m, tile, &mut output
                                            );
                                        },
                                        |_| {},
                                    );
                            }
                            on_tail(device);
                        } else {
                            for tile in 0..wide {
                                let staged = load_staged_hbm::<Rows, Heads, Groups, Head, Chips, 32>(
                                    device,
                                    q_heads.clone(),
                                    tile,
                                );
                                self.0
                                    .pass_pipelined_with::<Rows, Windows, _, Chips, 32, 2>(
                                        device,
                                        (&history, &read.bias, rest),
                                        tile,
                                        staged,
                                        |d, m| {
                                            store_merged_tile32::<
                                                Rows,
                                                Queries,
                                                Heads,
                                                Groups,
                                                Head,
                                                Chips,
                                            >(
                                                d, &m, tile, &mut output
                                            );
                                        },
                                        |_| {},
                                    );
                            }
                            on_tail(device);
                        }
                    }
                }
            }
        }
        output
    }
}

impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    Chips: M,
    const SCALE: usize,
>
    !Op<(
        &HbmTensor<bf16, Chips, m![Rows, Queries]>,
        &Blocks<Heads, Head, bf16, Chips>,
        &Pages<Rows, Windows, Chips>,
        usize,
    )> for Dm<Windowed<Heads, Groups, Head, SCALE>>
{
}

impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    Chips: M,
    const SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, bf16, Chips>,
            &Pages<Rows, Windows, Chips>,
            usize,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Dm<Windowed<Heads, Groups, Head, SCALE>>
{
    type Output = DmRows<Rows, Queries, 32, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, bf16, Chips>,
            &Pages<Rows, Windows, Chips>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "Dm<gqa::Windowed> executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Dm<gqa::Windowed> requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "Dm<gqa::Windowed> requires Quant::Inherit or Quant::Bf16"
            );
        }
        self.attend_with_guest(device, input, |_| {})
    }
}

impl<
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    Chips: M,
    const SCALE: usize,
    PlainEnvArg: PlainEnv,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, bf16, Chips>,
            &Pages<Rows, Windows, Chips>,
            usize,
        ),
        PlainEnvArg,
        &mut (),
    > for Dm<Windowed<Heads, Groups, Head, SCALE>>
{
    type Output = DmRows<Rows, Queries, 32, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, bf16, Chips>,
            &Pages<Rows, Windows, Chips>,
            usize,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    'a,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    W0: AxisName,
    const P0: usize,
    Chips: M,
    Guest,
    const SCALE: usize,
>
    !Op<(
        &HbmTensor<bf16, Chips, m![Rows, Queries]>,
        &Blocks<Heads, Head, bf16, Chips>,
        &Pages<Rows, Windows, Chips>,
        &'a DmRows<Rows, W0, P0, Chips>,
        &Guest,
        usize,
    )> for Dm<Windowed<Heads, Groups, Head, SCALE>>
{
}

impl<
    'a,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    W0: AxisName,
    const P0: usize,
    Chips: M,
    Guest,
    Slab,
    const SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, bf16, Chips>,
            &Pages<Rows, Windows, Chips>,
            &'a DmRows<Rows, W0, P0, Chips>,
            &Guest,
            usize,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Dm<Windowed<Heads, Groups, Head, SCALE>>
where
    Slab: Default,
    Guest: for<'s> Module<
            Begin<(&'a DmRows<Rows, W0, P0, Chips>, usize)>,
            Method<{ Context::Tdma }, { Transfer::Noop }, { Quant::Inherit }>,
            &'s mut (),
            Output = (Slab, ()),
        > + for<'b, 's> Module<
            Begin<(&'b mut Slab, usize)>,
            Method<{ Context::Tdma }, { Transfer::Noop }, { Quant::Inherit }>,
            &'s mut (),
            Output = (),
        >,
{
    type Output = (DmRows<Rows, Queries, 32, Chips>, Slab);

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (query, blocks, read, _res, guest, raw_live): (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, bf16, Chips>,
            &Pages<Rows, Windows, Chips>,
            &'a DmRows<Rows, W0, P0, Chips>,
            &Guest,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "Dm<gqa::Windowed> executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Dm<gqa::Windowed> requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "Dm<gqa::Windowed> requires Quant::Inherit or Quant::Bf16"
            );
        }
        let mut slab = Slab::default();
        let attn = self.attend_with_guest(device, (query, blocks, read, raw_live), |d| {
            guest.forward(
                d,
                <Method<{ Context::Tdma }, { Transfer::Noop }, { Quant::Inherit }>>::default(),
                &mut (),
                Begin((&mut slab, raw_live)),
            );
        });
        (attn, slab)
    }
}

impl<
    'a,
    Heads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Rows: AxisName,
    Queries: AxisName,
    W0: AxisName,
    const P0: usize,
    Chips: M,
    Guest,
    Slab,
    const SCALE: usize,
    PlainEnvArg: PlainEnv,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, bf16, Chips>,
            &Pages<Rows, Windows, Chips>,
            &'a DmRows<Rows, W0, P0, Chips>,
            &Guest,
            usize,
        ),
        PlainEnvArg,
        &mut (),
    > for Dm<Windowed<Heads, Groups, Head, SCALE>>
where
    Slab: Default,
    Guest: for<'s> Module<
            Begin<(&'a DmRows<Rows, W0, P0, Chips>, usize)>,
            Method<{ Context::Tdma }, { Transfer::Noop }, { Quant::Inherit }>,
            &'s mut (),
            Output = (Slab, ()),
        > + for<'b, 's> Module<
            Begin<(&'b mut Slab, usize)>,
            Method<{ Context::Tdma }, { Transfer::Noop }, { Quant::Inherit }>,
            &'s mut (),
            Output = (),
        >,
{
    type Output = (DmRows<Rows, Queries, 32, Chips>, Slab);

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HbmTensor<bf16, Chips, m![Rows, Queries]>,
            &Blocks<Heads, Head, bf16, Chips>,
            &Pages<Rows, Windows, Chips>,
            &'a DmRows<Rows, W0, P0, Chips>,
            &Guest,
            usize,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}
