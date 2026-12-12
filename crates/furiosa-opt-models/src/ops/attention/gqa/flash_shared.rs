//! 8-shard shared-KV FlashAttention for prefill over paged 512-token windows, plus single-slice
//! short-context decode attention (`<= 64` tokens per sequence, zero sharding).

use furiosa_opt_std::prelude::*;

use super::{Cache, KeyValue, Paged};
use crate::ops::index::table::BlockIndex;
use crate::ops::vector::Zip;
use crate::tensor::cache::Block;
use crate::tensor::mapping::{BroadcastClusters, BroadcastSlices};
use crate::tensor::scalar::Value;

axes![
    Cl2 = 2,
    QSl4 = 4,
    Sl32 = 32,
    Shards8 = 8,
    ShardKeys = 64,
    Summand = 2
];

const PRESENT: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

type ShardSlices<KvHeads> = m![KvHeads, QSl4, Shards8];
type AgreedSlices<KvHeads> = m![KvHeads, QSl4, 8];
type MergedSlices<KvHeads> = m![KvHeads, QSl4, 1 # 8];

type Stat<Strips, SubRow, KvHeads, Groups, Chips> =
    DmTensor<f32, Chips, m![Cl2], ShardSlices<KvHeads>, m![Strips, SubRow, Groups, 1 # 8]>;
type StatVrf<Strips, SubRow, KvHeads, Groups, Chips> =
    VrfTensor<f32, Chips, m![Cl2], ShardSlices<KvHeads>, m![Strips, SubRow, Groups, 1 # 8]>;
type Acc<Strips, SubRow, KvHeads, Groups, Head, D, Chips> =
    DmTensor<D, Chips, m![Cl2], ShardSlices<KvHeads>, m![Strips, SubRow, Groups, Head]>;
type BiasVrf<SubRow, KvHeads, Chips> =
    VrfTensor<f32, Chips, m![Cl2], ShardSlices<KvHeads>, m![SubRow, ShardKeys]>;
type KvDm<KvHeads, Head, Chips> =
    DmTensor<bf16, Chips, m![Cl2], ShardSlices<KvHeads>, m![KeyValue, ShardKeys, Head]>;
type BiasDm<Strips, SubRow, KvHeads, Chips> =
    DmTensor<f32, Chips, m![Cl2], ShardSlices<KvHeads>, m![Strips, SubRow, ShardKeys]>;

#[derive(Clone, Debug)]
pub(super) struct WinAxis<const N: usize>;

impl<const N: usize> AxisName for WinAxis<N> {
    const NAME: Ident = Ident::new("FlashWinAxis");
    const SIZE: usize = N;
}

struct State<
    Strips: AxisName,
    SubRow: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
> {
    o: Acc<Strips, SubRow, KvHeads, Groups, Head, f32, Chips>,
    m: Stat<Strips, SubRow, KvHeads, Groups, Chips>,
    l: Stat<Strips, SubRow, KvHeads, Groups, Chips>,
}

fn load_window_kv_only<
    Rows: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M,
>(
    device: &mut Device,
    history: &Paged<'_, Rows, KvHeads, Head, Windows, Chips>,
    at: usize,
) -> KvDm<KvHeads, Head, Chips> {
    // SAFETY: row 0's `BlockIndex` entries for window `at` are contiguous in HBM.
    let entries: HbmTensor<i32, Chips, m![BlockIndex]> = unsafe {
        history
            .table
            .view()
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(0)
            .tile::<m![Windows], 1, m![Rows = 1 # Rows, Windows = 1 # Windows, BlockIndex]>(at)
            .alias()
    };
    let kv_raw: DmTensor<
        bf16,
        Chips,
        m![2],
        m![KvHeads, 4, BlockIndex / 4],
        m![KeyValue, BlockIndex % 4, Block, Head],
    > = history
        .blocks
        .tokens
        .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
        .by_byte_offsets(&entries)
        .to_dm(&mut device.tdma);
    // SAFETY: broadcast `2` and `4` match `Cl2` and `QSl4`; `BlockIndex / 4 == Shards8` and
    // `(BlockIndex % 4) * Block == ShardKeys`.
    unsafe { kv_raw.reshape() }
}

pub(super) fn classify_all_chunks_win<
    Rows: AxisName,
    Chunks: AxisName,
    Windows: AxisName,
    Chips: M,
    const NWIN: usize,
    const REDUCE_SL: usize,
>(
    device: &mut Device,
    bias: &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
) -> HbmTensor<i32, Chips, m![Chunks, { Symbol<WinAxis<NWIN>> }]> {
    #[derive(Clone, Debug)]
    struct SlAx<const N: usize>;
    impl<const N: usize> AxisName for SlAx<N> {
        const NAME: Ident = Ident::new("FlashBatchSl");
        const SIZE: usize = N;
    }
    #[derive(Clone, Debug)]
    struct ChunkLocalRows<R0, C0, const S: usize>(core::marker::PhantomData<(R0, C0)>);
    impl<R0: AxisName, C0: AxisName, const S: usize> AxisName for ChunkLocalRows<R0, C0, S> {
        const NAME: Ident = Ident::new("FlashBatchLocalRows");
        const SIZE: usize = (R0::SIZE / C0::SIZE) / S;
    }
    #[derive(Clone, Debug)]
    struct ChunkSliceElems<R0, C0, const S: usize>(core::marker::PhantomData<(R0, C0)>);
    impl<R0: AxisName, C0: AxisName, const S: usize> AxisName for ChunkSliceElems<R0, C0, S> {
        const NAME: Ident = Ident::new("FlashBatchSliceElems");
        const SIZE: usize = ((R0::SIZE / C0::SIZE) / S) * Cache::SIZE;
    }
    #[derive(Clone, Debug)]
    struct HalfWin<const N: usize>;
    impl<const N: usize> AxisName for HalfWin<N> {
        const NAME: Ident = Ident::new("FlashBatchHalfWin");
        const SIZE: usize = if N == 4 { 2 } else { N };
    }
    #[derive(Clone, Debug)]
    struct WinCl<const N: usize>;
    impl<const N: usize> AxisName for WinCl<N> {
        const NAME: Ident = Ident::new("FlashBatchWinCl");
        const SIZE: usize = if N == 4 { 2 } else { 1 };
    }
    type Sa<const S: usize> = Symbol<SlAx<S>>;
    type Clr<R0, C0, const S: usize> = Symbol<ChunkLocalRows<R0, C0, S>>;
    type Cse<R0, C0, const S: usize> = Symbol<ChunkSliceElems<R0, C0, S>>;
    type Wa<const N: usize> = Symbol<WinAxis<N>>;
    type Hw<const N: usize> = Symbol<HalfWin<N>>;
    type Wc<const N: usize> = Symbol<WinCl<N>>;
    type Cl<const N: usize> = m![{ Wc<N> } # 2];
    type Sl<C0, const N: usize, const S: usize> = m![C0, { Hw<N> }, { Sa<S> }];
    type SlRed<C0, const N: usize, const S: usize> = m![C0, { Hw<N> }, { Broadcast<S> }];

    const {
        assert!(Chunks::SIZE * HalfWin::<NWIN>::SIZE * REDUCE_SL == 256);
        assert!(NWIN == 2 || NWIN == 4);
        assert!(Windows::SIZE.is_multiple_of(NWIN));
        assert!((Rows::SIZE / Chunks::SIZE).is_multiple_of(REDUCE_SL));
        assert!(ChunkSliceElems::<Rows, Chunks, REDUCE_SL>::SIZE.is_multiple_of(8));
    }

    let mut raw: DmTensor<
        f32,
        Chips,
        Cl<NWIN>,
        Sl<Chunks, NWIN, REDUCE_SL>,
        m![{ Clr<Rows, Chunks, REDUCE_SL> }, Cache],
    > = DmTensor::new();
    // SAFETY: `Rows == Chunks * REDUCE_SL * ChunkLocalRows`, `Windows == (Windows / NWIN) * WinCl * HalfWin`.
    unsafe {
        bias.view().reshape::<Chips, m![
            Chunks,
            { Sa<REDUCE_SL> },
            { Clr<Rows, Chunks, REDUCE_SL> },
            Windows / ({ Wa<NWIN> }),
            { Wc<NWIN> },
            { Hw<NWIN> },
            Cache
        ]>()
    }
    .tile::<m![Windows / ({ Wa<NWIN> })], 1, m![
        Chunks,
        { Sa<REDUCE_SL> },
        { Clr<Rows, Chunks, REDUCE_SL> },
        Windows / ({ Wa<NWIN> }) = 1 # (Windows / ({ Wa<NWIN> })),
        { Wc<NWIN> },
        { Hw<NWIN> },
        Cache
    ]>(0)
    .to_dm_view(&mut device.tdma, raw.view_mut());
    // SAFETY: `ChunkLocalRows * Cache == ChunkSliceElems`.
    let flat: DmTensor<
        f32,
        Chips,
        Cl<NWIN>,
        Sl<Chunks, NWIN, REDUCE_SL>,
        m![{ Cse<Rows, Chunks, REDUCE_SL> }],
    > = unsafe { raw.reshape() };

    let any_valid: DmTensor<f32, Chips, Cl<NWIN>, SlRed<Chunks, NWIN, REDUCE_SL>, m![1 # 8]> =
        device
            .main
            .begin(flat.view())
            .fetch::<
                m![{ Cse<Rows, Chunks, REDUCE_SL> } / 8],
                m![{ Cse<Rows, Chunks, REDUCE_SL> } % 8],
            >()
            .collect::<
                m![{ Cse<Rows, Chunks, REDUCE_SL> } / 8],
                m![{ Cse<Rows, Chunks, REDUCE_SL> } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0.0f32); 4]))
            .vector_logic(LogicBinaryOpF32::BitAnd, 0.0f32)
            .vector_logic(
                LogicBinaryOpF32::BitOr,
                Branched::imm(
                    TagGuard::matches([
                        BitReq::One,
                        BitReq::Ignore,
                        BitReq::Ignore,
                        BitReq::Ignore,
                    ]),
                    1.0f32,
                ),
            )
            .vector_narrow_split::<
                m![{ Cse<Rows, Chunks, REDUCE_SL> } / 4],
                m![{ Cse<Rows, Chunks, REDUCE_SL> } % 4],
            >()
            .vector_intra_slice_reduce::<ChunkSliceElems<Rows, Chunks, REDUCE_SL>, m![1], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<SlRed<Chunks, NWIN, REDUCE_SL>, m![1]>(
                InterSliceReduceOpF32::Max,
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

    let any_masked: DmTensor<f32, Chips, Cl<NWIN>, SlRed<Chunks, NWIN, REDUCE_SL>, m![1 # 8]> =
        device
            .main
            .begin(flat.view())
            .fetch::<
                m![{ Cse<Rows, Chunks, REDUCE_SL> } / 8],
                m![{ Cse<Rows, Chunks, REDUCE_SL> } % 8],
            >()
            .collect::<
                m![{ Cse<Rows, Chunks, REDUCE_SL> } / 8],
                m![{ Cse<Rows, Chunks, REDUCE_SL> } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0.0f32); 4]))
            .vector_logic(LogicBinaryOpF32::BitAnd, 0.0f32)
            .vector_logic(
                LogicBinaryOpF32::BitOr,
                Branched::imm(
                    TagGuard::matches([
                        BitReq::Zero,
                        BitReq::Ignore,
                        BitReq::Ignore,
                        BitReq::Ignore,
                    ]),
                    1.0f32,
                ),
            )
            .vector_narrow_split::<
                m![{ Cse<Rows, Chunks, REDUCE_SL> } / 4],
                m![{ Cse<Rows, Chunks, REDUCE_SL> } % 4],
            >()
            .vector_intra_slice_reduce::<ChunkSliceElems<Rows, Chunks, REDUCE_SL>, m![1], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<SlRed<Chunks, NWIN, REDUCE_SL>, m![1]>(
                InterSliceReduceOpF32::Max,
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
    drop(flat);

    let mut av0: DmTensor<f32, Chips, Cl<NWIN>, m![1 # 256], m![Chunks, { Hw<NWIN> }, 1 # 8]> =
        DmTensor::new();
    // SAFETY: all `REDUCE_SL` slices hold the same reduced scalar; slice 0 of each `(chunk, hw)` gathers it.
    unsafe {
        any_valid
            .view()
            .reshape::<Chips, Cl<NWIN>, Sl<Chunks, NWIN, REDUCE_SL>, m![1 # 8]>()
    }
    .slice_tile::<m![{ Sa<REDUCE_SL> }], 1, m![
        Chunks,
        { Hw<NWIN> },
        { Sa<REDUCE_SL> } = 1 # ({ Sa<REDUCE_SL> })
    ]>(0)
    .to_dm_view(&mut device.tdma, av0.view_mut());
    let mut am0: DmTensor<f32, Chips, Cl<NWIN>, m![1 # 256], m![Chunks, { Hw<NWIN> }, 1 # 8]> =
        DmTensor::new();
    // SAFETY: all `REDUCE_SL` slices hold the same reduced scalar; slice 0 of each `(chunk, hw)` gathers it.
    unsafe {
        any_masked
            .view()
            .reshape::<Chips, Cl<NWIN>, Sl<Chunks, NWIN, REDUCE_SL>, m![1 # 8]>()
    }
    .slice_tile::<m![{ Sa<REDUCE_SL> }], 1, m![
        Chunks,
        { Hw<NWIN> },
        { Sa<REDUCE_SL> } = 1 # ({ Sa<REDUCE_SL> })
    ]>(0)
    .to_dm_view(&mut device.tdma, am0.view_mut());
    drop(any_valid);
    drop(any_masked);

    // `code = any_valid * (2.0 - any_masked)`: 0 = all masked (skip), 1 = mixed, 2 = all valid (unmasked).
    let two_minus_am: VrfTensor<
        f32,
        Chips,
        Cl<NWIN>,
        m![1 # 256],
        m![Chunks, { Hw<NWIN> }, 1 # 8],
    > = device
        .main
        .begin(am0.view())
        .fetch::<m![Chunks, { Hw<NWIN> }], m![1 # 8]>()
        .collect::<m![Chunks, { Hw<NWIN> }], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
        .vector_fp_binary(FpBinaryOp::AddF, 2.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    drop(am0);
    let code_dm: DmTensor<i32, Chips, Cl<NWIN>, m![1 # 256], m![Chunks, { Hw<NWIN> }]> = device
        .main
        .begin(av0.view())
        .fetch::<m![Chunks, { Hw<NWIN> }], m![1 # 8]>()
        .collect::<m![Chunks, { Hw<NWIN> }], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &two_minus_am)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_fp_to_fxp(31)
        .vector_final()
        .transpose::<m![Chunks, { Hw<NWIN> } / 2], m![{ Hw<NWIN> } % 2 # 8]>()
        .commit_trim::<m![{ Hw<NWIN> } % 2]>()
        .commit();
    drop(av0);
    drop(two_minus_am);
    let mut out: HbmTensor<i32, Chips, m![Chunks, { Wa<NWIN> }]> = HbmTensor::new();
    // SAFETY: `WinAxis<NWIN> == WinCl<NWIN> * HalfWin<NWIN>`.
    let out_view = unsafe {
        out.view_mut()
            .reshape::<Chips, m![Chunks, { Wc<NWIN> }, { Hw<NWIN> }]>()
    };
    code_dm.view().to_hbm_view(&mut device.tdma, out_view);
    out
}

pub(super) fn read_chunk_win_flag<Chunks: AxisName, Chips: M, const NWIN: usize>(
    device: &mut Device,
    flags: &HbmTensor<i32, Chips, m![Chunks, { Symbol<WinAxis<NWIN>> }]>,
    chunk: usize,
    w: usize,
) -> usize {
    let mut one: Value<Chips> = HbmTensor::new();
    flags
        .view()
        .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, { Symbol<WinAxis<NWIN>> }]>(chunk)
        .tile::<m![{ Symbol<WinAxis<NWIN>> }], 1, m![
            Chunks = 1 # Chunks,
            { Symbol<WinAxis<NWIN>> } = 1 # ({ Symbol<WinAxis<NWIN>> })
        ]>(w)
        .to_hbm_view(&mut device.tdma, one.view_mut());
    one.extent::<m![3]>()
}

fn shard_qk_and_max_unmasked<
    Strips: AxisName,
    SubRow: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    q_dm: &Acc<Strips, SubRow, KvHeads, Groups, Head, bf16, Chips>,
    kv_dm: &KvDm<KvHeads, Head, Chips>,
    scale: f32,
) -> (
    DmTensor<bf16, Chips, m![Cl2], ShardSlices<KvHeads>, m![Strips, SubRow, Groups, ShardKeys]>,
    Stat<Strips, SubRow, KvHeads, Groups, Chips>,
) {
    let key_trf: TrfTensor<
        bf16,
        Chips,
        m![Cl2],
        ShardSlices<KvHeads>,
        m![ShardKeys % 8],
        m![ShardKeys / 8, Head],
    > = device
        .sub
        .begin(
            kv_dm
                .view()
                .tile::<m![KeyValue], 1, m![KeyValue = 1 # 2, ShardKeys, Head]>(0),
        )
        .fetch::<m![ShardKeys % 8, ShardKeys / 8, Head / 16], m![Head % 16]>()
        .collect::<m![ShardKeys % 8, ShardKeys / 8, Head / 16], m![Head % 16]>()
        .to_trf();

    let logits: DmTensor<
        bf16,
        Chips,
        m![Cl2],
        ShardSlices<KvHeads>,
        m![Strips, SubRow, Groups, ShardKeys],
    > = device
        .main
        .begin(q_dm.view())
        .fetch::<m![Strips, SubRow, Groups, Head / 16], m![Head % 16]>()
        .collect::<m![Strips, SubRow, Groups, Head / 16], m![Head % 16]>()
        .contract_outer::<
            m![Strips, SubRow, Groups, Head / 32, ShardKeys / 8],
            m![Head % 32],
            _,
            _,
            _,
        >(&key_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Strips, SubRow, Groups, ShardKeys / 8]>()
        .contract_lane::<m![Strips, SubRow, Groups, ShardKeys / 8], m![ShardKeys % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_scale(scale)
        .vector_final()
        .cast::<bf16, m![ShardKeys % 8 # 16]>()
        .commit_trim::<m![ShardKeys % 8]>()
        .commit();
    drop(key_trf);

    let m_win: Stat<Strips, SubRow, KvHeads, Groups, Chips> = device
        .main
        .begin(logits.view())
        .fetch::<m![Strips, SubRow, Groups, ShardKeys / 16], m![ShardKeys % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Strips, SubRow, Groups, ShardKeys / 8], m![ShardKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Strips, SubRow, Groups, ShardKeys / 4], m![ShardKeys % 4]>()
        .vector_intra_slice_reduce::<ShardKeys, m![Strips, SubRow, Groups], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    (logits, m_win)
}

fn update_loaded_window_unmasked<
    Strips: AxisName,
    SubRow: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    q_dm: &Acc<Strips, SubRow, KvHeads, Groups, Head, bf16, Chips>,
    kv_dm: KvDm<KvHeads, Head, Chips>,
    divisor: f32,
    state: State<Strips, SubRow, KvHeads, Groups, Head, Chips>,
) -> State<Strips, SubRow, KvHeads, Groups, Head, Chips> {
    let State {
        o: o_acc,
        m: m_acc,
        l: l_acc,
    } = state;
    let (logits, m_win) = shard_qk_and_max_unmasked(device, q_dm, &kv_dm, divisor);

    let m_old_vrf: StatVrf<Strips, SubRow, KvHeads, Groups, Chips> = device
        .sub
        .begin(m_acc.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .to_vrf();
    let m_new: Stat<Strips, SubRow, KvHeads, Groups, Chips> = device
        .main
        .begin(m_win.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, &m_old_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(m_old_vrf);
    drop(m_win);

    let m_new_vrf: StatVrf<Strips, SubRow, KvHeads, Groups, Chips> = device
        .sub
        .begin(m_new.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .to_vrf();
    let alpha_vrf: StatVrf<Strips, SubRow, KvHeads, Groups, Chips> = device
        .main
        .begin(m_acc.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_new_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    drop(m_acc);

    let o_scaled: Acc<Strips, SubRow, KvHeads, Groups, Head, f32, Chips> = device
        .main
        .begin(o_acc.view())
        .fetch::<m![Strips, SubRow, Groups, Head / 8], m![Head % 8]>()
        .collect::<m![Strips, SubRow, Groups, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Strips, SubRow, Groups, Head / 8, Head % 8 / 4], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
        .vector_widen_concat::<m![Strips, SubRow, Groups, Head / 8], m![Head % 8]>()
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    drop(o_acc);

    let l_scaled: Stat<Strips, SubRow, KvHeads, Groups, Chips> = device
        .main
        .begin(l_acc.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(l_acc);
    drop(alpha_vrf);

    let (pv, s_vrf) = shard_exp_pv_and_sum_vrf(device, logits, &m_new_vrf, kv_dm);
    drop(m_new_vrf);

    let l_next: Stat<Strips, SubRow, KvHeads, Groups, Chips> = device
        .main
        .begin(l_scaled.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &s_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(s_vrf);
    drop(l_scaled);

    let o_next: Acc<Strips, SubRow, KvHeads, Groups, Head, f32, Chips> = device
        .main
        .begin_interleaved::<Summand, _, _, _, _, _>(o_scaled.view(), pv.view())
        .fetch::<m![Strips, SubRow, Groups, Head / 8, Summand], m![Head % 8]>()
        .collect::<m![Strips, SubRow, Groups, Head / 8, Summand], m![Head % 8]>()
        .vector_init()
        .vector_zip::<
            Summand,
            m![Strips, SubRow, Groups, Head / 8],
            m![Strips, SubRow, Groups, Head / 4],
            m![Head % 4],
        >(FpBinaryOp::AddF)
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    drop(o_scaled);
    drop(pv);

    State {
        o: o_next,
        m: m_new,
        l: l_next,
    }
}

fn load_window<
    Rows: AxisName,
    Chunks: AxisName,
    Strips: AxisName,
    SubRow: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M,
>(
    device: &mut Device,
    history: &Paged<'_, Rows, KvHeads, Head, Windows, Chips>,
    bias: &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
    chunk: usize,
    at: usize,
) -> (
    KvDm<KvHeads, Head, Chips>,
    BiasDm<Strips, SubRow, KvHeads, Chips>,
) {
    let kv_dm = load_window_kv_only(device, history, at);

    let mut bias_raw: DmTensor<
        f32,
        Chips,
        m![Cl2],
        m![8, QSl4, Shards8],
        m![Strips, SubRow, ShardKeys],
    > = DmTensor::new();
    // SAFETY: `Rows == Chunks * Cl2 * QSl4 * Strips * SubRow` and `Cache == Shards8 * ShardKeys`.
    unsafe {
        bias.view().reshape::<Chips, m![
            Chunks, Cl2, QSl4, Strips, SubRow, Windows, Shards8, ShardKeys
        ]>()
    }
    .tile::<m![Chunks], 1, m![
        Chunks = 1 # Chunks,
        Cl2,
        QSl4,
        Strips,
        SubRow,
        Windows,
        Shards8,
        ShardKeys
    ]>(chunk)
    .tile::<m![Windows], 1, m![
        Chunks = 1 # Chunks,
        Cl2,
        QSl4,
        Strips,
        SubRow,
        Windows = 1 # Windows,
        Shards8,
        ShardKeys
    ]>(at)
    .to_dm_view(&mut device.tdma, bias_raw.view_mut());
    // SAFETY: broadcast `8` copies match `KvHeads` (all 8 KV heads share the same causal mask).
    let bias_dm: BiasDm<Strips, SubRow, KvHeads, Chips> = unsafe { bias_raw.reshape() };

    (kv_dm, bias_dm)
}

fn shard_qk_and_max<
    Strips: AxisName,
    SubRow: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    q_dm: &Acc<Strips, SubRow, KvHeads, Groups, Head, bf16, Chips>,
    kv_dm: &KvDm<KvHeads, Head, Chips>,
    bias_dm: BiasDm<Strips, SubRow, KvHeads, Chips>,
    scale: f32,
) -> (
    DmTensor<bf16, Chips, m![Cl2], ShardSlices<KvHeads>, m![Strips, SubRow, Groups, ShardKeys]>,
    Stat<Strips, SubRow, KvHeads, Groups, Chips>,
) {
    let key_trf: TrfTensor<
        bf16,
        Chips,
        m![Cl2],
        ShardSlices<KvHeads>,
        m![ShardKeys % 8],
        m![ShardKeys / 8, Head],
    > = device
        .sub
        .begin(
            kv_dm
                .view()
                .tile::<m![KeyValue], 1, m![KeyValue = 1 # 2, ShardKeys, Head]>(0),
        )
        .fetch::<m![ShardKeys % 8, ShardKeys / 8, Head / 16], m![Head % 16]>()
        .collect::<m![ShardKeys % 8, ShardKeys / 8, Head / 16], m![Head % 16]>()
        .to_trf();

    let mut logits: DmTensor<
        bf16,
        Chips,
        m![Cl2],
        ShardSlices<KvHeads>,
        m![Strips, SubRow, Groups, ShardKeys],
    > = DmTensor::new();

    #[unroll]
    for s in 0..Strips::SIZE {
        let bias_vrf: BiasVrf<SubRow, KvHeads, Chips> = device
            .sub
            .begin(
                bias_dm
                    .view()
                    .tile::<m![Strips], 1, m![Strips = 1 # Strips, SubRow, ShardKeys]>(s),
            )
            .fetch::<m![SubRow, ShardKeys / 8], m![ShardKeys % 8]>()
            .collect::<m![SubRow, ShardKeys / 8], m![ShardKeys % 8]>()
            .to_vrf();

        device
            .main
            .begin(
                q_dm.view()
                    .tile::<m![Strips], 1, m![Strips = 1 # Strips, SubRow, Groups, Head]>(s),
            )
            .fetch::<m![SubRow, Groups, Head / 16], m![Head % 16]>()
            .collect::<m![SubRow, Groups, Head / 16], m![Head % 16]>()
            .contract_outer::<m![SubRow, Groups, Head / 32, ShardKeys / 8], m![Head % 32], _, _, _>(
                &key_trf,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![SubRow, Groups, ShardKeys / 8]>()
            .contract_lane::<m![SubRow, Groups, ShardKeys / 8], m![ShardKeys % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_scale(scale)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
            .vector_final()
            .cast::<bf16, m![ShardKeys % 8 # 16]>()
            .commit_trim::<m![ShardKeys % 8]>()
            .commit_view(logits.view_mut().tile::<m![Strips], 1, m![
                Strips = 1 #{!} Strips,
                SubRow,
                Groups,
                ShardKeys
            ]>(s));
        drop(bias_vrf);
    }
    drop(key_trf);
    drop(bias_dm);

    let m_win: Stat<Strips, SubRow, KvHeads, Groups, Chips> = device
        .main
        .begin(logits.view())
        .fetch::<m![Strips, SubRow, Groups, ShardKeys / 16], m![ShardKeys % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Strips, SubRow, Groups, ShardKeys / 8], m![ShardKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Strips, SubRow, Groups, ShardKeys / 4], m![ShardKeys % 4]>()
        .vector_intra_slice_reduce::<ShardKeys, m![Strips, SubRow, Groups], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    (logits, m_win)
}

fn shard_exp_pv_and_sum_dm<
    Strips: AxisName,
    SubRow: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    logits: DmTensor<
        bf16,
        Chips,
        m![Cl2],
        ShardSlices<KvHeads>,
        m![Strips, SubRow, Groups, ShardKeys],
    >,
    m_new_dm: &Stat<Strips, SubRow, KvHeads, Groups, Chips>,
    kv_dm: KvDm<KvHeads, Head, Chips>,
) -> (
    Acc<Strips, SubRow, KvHeads, Groups, Head, f32, Chips>,
    Stat<Strips, SubRow, KvHeads, Groups, Chips>,
) {
    let m_vrf: StatVrf<Strips, SubRow, KvHeads, Groups, Chips> = device
        .sub
        .begin(m_new_dm.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .to_vrf();

    let weights: DmTensor<
        bf16,
        Chips,
        m![Cl2],
        ShardSlices<KvHeads>,
        m![Strips, SubRow, Groups, ShardKeys],
    > = device
        .main
        .begin(logits.view())
        .fetch::<m![Strips, SubRow, Groups, ShardKeys / 16], m![ShardKeys % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Strips, SubRow, Groups, ShardKeys / 8], m![ShardKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_split::<m![Strips, SubRow, Groups, ShardKeys / 4], m![ShardKeys % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Strips, SubRow, Groups, ShardKeys / 8], m![ShardKeys % 8]>()
        .vector_final()
        .cast::<bf16, m![ShardKeys % 8 # 16]>()
        .commit_trim::<m![ShardKeys % 8]>()
        .commit();
    drop(logits);
    drop(m_vrf);

    let s_win: Stat<Strips, SubRow, KvHeads, Groups, Chips> = device
        .main
        .begin(weights.view())
        .fetch::<m![Strips, SubRow, Groups, ShardKeys / 16], m![ShardKeys % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Strips, SubRow, Groups, ShardKeys / 8], m![ShardKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Strips, SubRow, Groups, ShardKeys / 4], m![ShardKeys % 4]>()
        .vector_intra_slice_reduce::<ShardKeys, m![Strips, SubRow, Groups], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let val_t: DmTensor<bf16, Chips, m![Cl2], ShardSlices<KvHeads>, m![Head, ShardKeys]> = device
        .main
        .begin(
            kv_dm
                .view()
                .tile::<m![KeyValue], 1, m![KeyValue = 1 # 2, ShardKeys, Head]>(1),
        )
        .fetch::<m![Head / 8, ShardKeys], m![Head % 8 # 16]>()
        .collect::<m![Head / 8, ShardKeys], m![Head % 8 # 16]>()
        .transpose::<m![Head / 8, ShardKeys / 4, Head % 8], m![ShardKeys % 4 # 16]>()
        .commit_trim::<m![ShardKeys % 4]>()
        .commit();
    drop(kv_dm);
    let val_trf: TrfTensor<
        bf16,
        Chips,
        m![Cl2],
        ShardSlices<KvHeads>,
        m![Head % 8],
        m![Head / 8, ShardKeys],
    > = device
        .sub
        .begin(val_t.view())
        .fetch::<m![Head % 8, Head / 8, ShardKeys / 16], m![ShardKeys % 16]>()
        .collect::<m![Head % 8, Head / 8, ShardKeys / 16], m![ShardKeys % 16]>()
        .to_trf();
    drop(val_t);

    let pv: Acc<Strips, SubRow, KvHeads, Groups, Head, f32, Chips> = device
        .main
        .begin(weights.view())
        .fetch::<m![Strips, SubRow, Groups, ShardKeys / 16], m![ShardKeys % 16]>()
        .collect::<m![Strips, SubRow, Groups, ShardKeys / 16], m![ShardKeys % 16]>()
        .contract_outer::<
            m![Strips, SubRow, Groups, ShardKeys / 32, Head / 8],
            m![ShardKeys % 32],
            _,
            _,
            _,
        >(&val_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Strips, SubRow, Groups, Head / 8]>()
        .contract_lane::<m![Strips, SubRow, Groups, Head / 8], m![Head % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![Head % 8]>()
        .commit();
    drop(val_trf);
    drop(weights);

    (pv, s_win)
}

fn shard_exp_pv_and_sum_vrf<
    Strips: AxisName,
    SubRow: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    logits: DmTensor<
        bf16,
        Chips,
        m![Cl2],
        ShardSlices<KvHeads>,
        m![Strips, SubRow, Groups, ShardKeys],
    >,
    m_new_vrf: &StatVrf<Strips, SubRow, KvHeads, Groups, Chips>,
    kv_dm: KvDm<KvHeads, Head, Chips>,
) -> (
    Acc<Strips, SubRow, KvHeads, Groups, Head, f32, Chips>,
    StatVrf<Strips, SubRow, KvHeads, Groups, Chips>,
) {
    let weights: DmTensor<
        bf16,
        Chips,
        m![Cl2],
        ShardSlices<KvHeads>,
        m![Strips, SubRow, Groups, ShardKeys],
    > = device
        .main
        .begin(logits.view())
        .fetch::<m![Strips, SubRow, Groups, ShardKeys / 16], m![ShardKeys % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Strips, SubRow, Groups, ShardKeys / 8], m![ShardKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_split::<m![Strips, SubRow, Groups, ShardKeys / 4], m![ShardKeys % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, m_new_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Strips, SubRow, Groups, ShardKeys / 8], m![ShardKeys % 8]>()
        .vector_final()
        .cast::<bf16, m![ShardKeys % 8 # 16]>()
        .commit_trim::<m![ShardKeys % 8]>()
        .commit();
    drop(logits);

    let s_vrf: StatVrf<Strips, SubRow, KvHeads, Groups, Chips> = device
        .main
        .begin(weights.view())
        .fetch::<m![Strips, SubRow, Groups, ShardKeys / 16], m![ShardKeys % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Strips, SubRow, Groups, ShardKeys / 8], m![ShardKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Strips, SubRow, Groups, ShardKeys / 4], m![ShardKeys % 4]>()
        .vector_intra_slice_reduce::<ShardKeys, m![Strips, SubRow, Groups], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);

    let val_t: DmTensor<bf16, Chips, m![Cl2], ShardSlices<KvHeads>, m![Head, ShardKeys]> = device
        .main
        .begin(
            kv_dm
                .view()
                .tile::<m![KeyValue], 1, m![KeyValue = 1 # 2, ShardKeys, Head]>(1),
        )
        .fetch::<m![Head / 8, ShardKeys], m![Head % 8 # 16]>()
        .collect::<m![Head / 8, ShardKeys], m![Head % 8 # 16]>()
        .transpose::<m![Head / 8, ShardKeys / 4, Head % 8], m![ShardKeys % 4 # 16]>()
        .commit_trim::<m![ShardKeys % 4]>()
        .commit();
    drop(kv_dm);
    let val_trf: TrfTensor<
        bf16,
        Chips,
        m![Cl2],
        ShardSlices<KvHeads>,
        m![Head % 8],
        m![Head / 8, ShardKeys],
    > = device
        .sub
        .begin(val_t.view())
        .fetch::<m![Head % 8, Head / 8, ShardKeys / 16], m![ShardKeys % 16]>()
        .collect::<m![Head % 8, Head / 8, ShardKeys / 16], m![ShardKeys % 16]>()
        .to_trf();
    drop(val_t);

    let pv: Acc<Strips, SubRow, KvHeads, Groups, Head, f32, Chips> = device
        .main
        .begin(weights.view())
        .fetch::<m![Strips, SubRow, Groups, ShardKeys / 16], m![ShardKeys % 16]>()
        .collect::<m![Strips, SubRow, Groups, ShardKeys / 16], m![ShardKeys % 16]>()
        .contract_outer::<
            m![Strips, SubRow, Groups, ShardKeys / 32, Head / 8],
            m![ShardKeys % 32],
            _,
            _,
            _,
        >(&val_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Strips, SubRow, Groups, Head / 8]>()
        .contract_lane::<m![Strips, SubRow, Groups, Head / 8], m![Head % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![Head % 8]>()
        .commit();
    drop(val_trf);
    drop(weights);

    (pv, s_vrf)
}

fn update_loaded_window<
    Strips: AxisName,
    SubRow: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    q_dm: &Acc<Strips, SubRow, KvHeads, Groups, Head, bf16, Chips>,
    kv_dm: KvDm<KvHeads, Head, Chips>,
    bias_dm: BiasDm<Strips, SubRow, KvHeads, Chips>,
    divisor: f32,
    state: State<Strips, SubRow, KvHeads, Groups, Head, Chips>,
) -> State<Strips, SubRow, KvHeads, Groups, Head, Chips> {
    let State {
        o: o_acc,
        m: m_acc,
        l: l_acc,
    } = state;
    let (logits, m_win) = shard_qk_and_max(device, q_dm, &kv_dm, bias_dm, divisor);

    let m_old_vrf: StatVrf<Strips, SubRow, KvHeads, Groups, Chips> = device
        .sub
        .begin(m_acc.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .to_vrf();
    let m_new: Stat<Strips, SubRow, KvHeads, Groups, Chips> = device
        .main
        .begin(m_win.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, &m_old_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(m_old_vrf);
    drop(m_win);

    let m_new_vrf: StatVrf<Strips, SubRow, KvHeads, Groups, Chips> = device
        .sub
        .begin(m_new.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .to_vrf();
    let alpha_vrf: StatVrf<Strips, SubRow, KvHeads, Groups, Chips> = device
        .main
        .begin(m_acc.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_new_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    drop(m_acc);

    let o_scaled: Acc<Strips, SubRow, KvHeads, Groups, Head, f32, Chips> = device
        .main
        .begin(o_acc.view())
        .fetch::<m![Strips, SubRow, Groups, Head / 8], m![Head % 8]>()
        .collect::<m![Strips, SubRow, Groups, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Strips, SubRow, Groups, Head / 8, Head % 8 / 4], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
        .vector_widen_concat::<m![Strips, SubRow, Groups, Head / 8], m![Head % 8]>()
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    drop(o_acc);

    let l_scaled: Stat<Strips, SubRow, KvHeads, Groups, Chips> = device
        .main
        .begin(l_acc.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(l_acc);
    drop(alpha_vrf);

    let (pv, s_vrf) = shard_exp_pv_and_sum_vrf(device, logits, &m_new_vrf, kv_dm);
    drop(m_new_vrf);

    let l_next: Stat<Strips, SubRow, KvHeads, Groups, Chips> = device
        .main
        .begin(l_scaled.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &s_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(s_vrf);
    drop(l_scaled);

    let o_next: Acc<Strips, SubRow, KvHeads, Groups, Head, f32, Chips> = device
        .main
        .begin_interleaved::<Summand, _, _, _, _, _>(o_scaled.view(), pv.view())
        .fetch::<m![Strips, SubRow, Groups, Head / 8, Summand], m![Head % 8]>()
        .collect::<m![Strips, SubRow, Groups, Head / 8, Summand], m![Head % 8]>()
        .vector_init()
        .vector_zip::<
            Summand,
            m![Strips, SubRow, Groups, Head / 8],
            m![Strips, SubRow, Groups, Head / 4],
            m![Head % 4],
        >(FpBinaryOp::AddF)
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    drop(o_scaled);
    drop(pv);

    State {
        o: o_next,
        m: m_new,
        l: l_next,
    }
}

fn merge_shards_to_hbm<
    Rows: AxisName,
    Chunks: AxisName,
    Strips: AxisName,
    SubRow: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    state: State<Strips, SubRow, KvHeads, Groups, Head, Chips>,
    chunk: usize,
    out: &mut HbmTensor<bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
) {
    let State { o, m, l } = state;

    let m_global_raw: DmTensor<
        f32,
        Chips,
        m![Cl2],
        AgreedSlices<KvHeads>,
        m![Strips, SubRow, Groups, 1 # 8],
    > = device
        .main
        .begin(m.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<AgreedSlices<KvHeads>, m![Strips, SubRow, Groups]>(
            InterSliceReduceOpF32::Max,
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: all 8 shard slices hold the identical global max.
    let m_global: Stat<Strips, SubRow, KvHeads, Groups, Chips> = unsafe { m_global_raw.reshape() };
    let m_global_vrf: StatVrf<Strips, SubRow, KvHeads, Groups, Chips> = device
        .sub
        .begin(m_global.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .to_vrf();
    drop(m_global);

    let beta_dm: Stat<Strips, SubRow, KvHeads, Groups, Chips> = device
        .main
        .begin(m.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_global_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(m_global_vrf);
    drop(m);

    let beta_vrf: StatVrf<Strips, SubRow, KvHeads, Groups, Chips> = device
        .sub
        .begin(beta_dm.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .to_vrf();
    let l_global_raw: DmTensor<
        f32,
        Chips,
        m![Cl2],
        AgreedSlices<KvHeads>,
        m![Strips, SubRow, Groups, 1 # 8],
    > = device
        .main
        .begin(l.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &beta_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 1e-6f32 / 8.0f32)
        .vector_inter_slice_reduce::<AgreedSlices<KvHeads>, m![Strips, SubRow, Groups]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(l);
    drop(beta_vrf);
    // SAFETY: all 8 shard slices hold the identical global denominator.
    let l_global: Stat<Strips, SubRow, KvHeads, Groups, Chips> = unsafe { l_global_raw.reshape() };
    let l_global_vrf: StatVrf<Strips, SubRow, KvHeads, Groups, Chips> = device
        .sub
        .begin(l_global.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .to_vrf();
    drop(l_global);

    let share_vrf: StatVrf<Strips, SubRow, KvHeads, Groups, Chips> = device
        .main
        .begin(beta_dm.view())
        .fetch::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .collect::<m![Strips, SubRow, Groups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div(&l_global_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    drop(beta_dm);
    drop(l_global_vrf);

    let o_merged_raw: DmTensor<
        bf16,
        Chips,
        m![Cl2],
        AgreedSlices<KvHeads>,
        m![Strips, SubRow, Groups, Head],
    > = device
        .main
        .begin(o.view())
        .fetch::<m![Strips, SubRow, Groups, Head / 8], m![Head % 8]>()
        .collect::<m![Strips, SubRow, Groups, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Strips, SubRow, Groups, Head / 8, Head % 8 / 4], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &share_vrf)
        .vector_widen_concat::<m![Strips, SubRow, Groups, Head / 8], m![Head % 8]>()
        .vector_inter_slice_reduce::<AgreedSlices<KvHeads>, m![Strips, SubRow, Groups, Head / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit();
    drop(o);
    drop(share_vrf);

    // SAFETY: every shard slice holds the merged output; slice 0 (`1 # 8`) writes directly to HBM.
    let o_merged: DmTensor<
        bf16,
        Chips,
        m![Cl2],
        ShardSlices<KvHeads>,
        m![Strips, SubRow, Groups, Head],
    > = unsafe { o_merged_raw.reshape() };
    // SAFETY: `Rows == Chunks * Cl2 * QSl4 * Strips * SubRow`.
    let out_view = unsafe {
        out.view_mut()
            .reshape::<Chips, m![Chunks, Cl2, QSl4, Strips, SubRow, KvHeads, Groups, Head]>()
    }
    .tile::<m![Chunks], 1, m![
        Chunks = 1 #{!} Chunks,
        Cl2,
        QSl4,
        Strips,
        SubRow,
        KvHeads,
        Groups,
        Head
    ]>(chunk);
    o_merged
        .view()
        .slice_tile::<m![Shards8], 1, m![KvHeads, QSl4, Shards8 = 1 # Shards8]>(0)
        .to_hbm_view(&mut device.tdma, out_view);
}

pub(super) fn attend_flash_shared<
    Rows: AxisName,
    Chunks: AxisName,
    Strips: AxisName,
    SubRow: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M,
    const ACTIVE_CHUNKS: usize,
    const REDUCE_SL: usize,
    const SCALE: usize,
>(
    device: &mut Device,
    query: HbmTensorView<'_, bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
    history: &Paged<'_, Rows, KvHeads, Head, Windows, Chips>,
    bias: &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
    rest: usize,
    out: &mut HbmTensor<bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
) {
    const {
        assert!(Rows::SIZE == Chunks::SIZE * Cl2::SIZE * QSl4::SIZE * Strips::SIZE * SubRow::SIZE);
        assert!(ACTIVE_CHUNKS >= 1 && ACTIVE_CHUNKS <= Chunks::SIZE);
        assert!(KvHeads::SIZE == 8);
        assert!(Head::SIZE == 128);
        assert!(Cache::SIZE == Shards8::SIZE * ShardKeys::SIZE);
    }

    let divisor: f32 = f32::from_bits(SCALE as u32);

    let load_q = |device: &mut Device,
                  chunk: usize|
     -> Acc<Strips, SubRow, KvHeads, Groups, Head, bf16, Chips> {
        let mut q_staged: DmTensor<
            bf16,
            Chips,
            m![Cl2],
            MergedSlices<KvHeads>,
            m![Strips, SubRow, Groups, Head],
        > = DmTensor::new();
        // SAFETY: `Rows == Chunks * Cl2 * QSl4 * Strips * SubRow`.
        unsafe {
            query
                .clone()
                .reshape::<Chips, m![Chunks, Cl2, QSl4, Strips, SubRow, KvHeads, Groups, Head]>()
        }
        .tile::<m![Chunks], 1, m![
            Chunks = 1 # Chunks,
            Cl2,
            QSl4,
            Strips,
            SubRow,
            KvHeads,
            Groups,
            Head
        ]>(chunk)
        .to_dm_view(&mut device.tdma, q_staged.view_mut());
        let q_dm: Acc<Strips, SubRow, KvHeads, Groups, Head, bf16, Chips> = device
            .sub
            .begin(q_staged.view())
            .fetch::<m![Strips, SubRow, Groups, Head / 16], m![Head % 16]>()
            .switch::<ShardSlices<KvHeads>, m![Strips, SubRow, Groups, Head / 16]>(
                SwitchConfig::CustomBroadcast { ring_size: 8 },
            )
            .collect::<m![Strips, SubRow, Groups, Head / 16], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit();
        drop(q_staged);
        q_dm
    };

    if rest == 0 {
        for chunk in 0..ACTIVE_CHUNKS {
            let q_dm = load_q(device, chunk);
            let (kv0, bias0) =
                load_window::<Rows, Chunks, Strips, SubRow, KvHeads, Head, Windows, Chips>(
                    device, history, bias, chunk, 0,
                );
            let (logits0, m0) = shard_qk_and_max(device, &q_dm, &kv0, bias0, divisor);
            let (pv0, l0) = shard_exp_pv_and_sum_dm(device, logits0, &m0, kv0);
            drop(q_dm);
            merge_shards_to_hbm::<Rows, Chunks, Strips, SubRow, KvHeads, Groups, Head, Chips>(
                device,
                State {
                    o: pv0,
                    m: m0,
                    l: l0,
                },
                chunk,
                out,
            );
        }
    }
    if rest == 1 {
        if const { Chunks::SIZE == 4 && ACTIVE_CHUNKS == 4 } {
            let flags =
                classify_all_chunks_win::<Rows, Chunks, Windows, Chips, 2, REDUCE_SL>(device, bias);
            for chunk in 0..ACTIVE_CHUNKS {
                let m0_cls = read_chunk_win_flag::<Chunks, Chips, 2>(device, &flags, chunk, 0);
                let m1_cls = read_chunk_win_flag::<Chunks, Chips, 2>(device, &flags, chunk, 1);
                if m1_cls == 0 {
                    let q_dm = load_q(device, chunk);
                    let (kv0, bias0) =
                        load_window::<Rows, Chunks, Strips, SubRow, KvHeads, Head, Windows, Chips>(
                            device, history, bias, chunk, 0,
                        );
                    let (logits0, m0) = shard_qk_and_max(device, &q_dm, &kv0, bias0, divisor);
                    let (pv0, l0) = shard_exp_pv_and_sum_dm(device, logits0, &m0, kv0);
                    drop(q_dm);
                    merge_shards_to_hbm::<Rows, Chunks, Strips, SubRow, KvHeads, Groups, Head, Chips>(
                        device,
                        State {
                            o: pv0,
                            m: m0,
                            l: l0,
                        },
                        chunk,
                        out,
                    );
                } else if m0_cls == 2 {
                    let q_dm = load_q(device, chunk);
                    let kv0 = load_window_kv_only(device, history, 0);
                    let (logits0, m0) = shard_qk_and_max_unmasked(device, &q_dm, &kv0, divisor);
                    let (kv1, bias1) =
                        load_window::<Rows, Chunks, Strips, SubRow, KvHeads, Head, Windows, Chips>(
                            device, history, bias, chunk, 1,
                        );
                    let (pv0, l0) = shard_exp_pv_and_sum_dm(device, logits0, &m0, kv0);
                    let state = update_loaded_window(
                        device,
                        &q_dm,
                        kv1,
                        bias1,
                        divisor,
                        State {
                            o: pv0,
                            m: m0,
                            l: l0,
                        },
                    );
                    drop(q_dm);
                    merge_shards_to_hbm::<Rows, Chunks, Strips, SubRow, KvHeads, Groups, Head, Chips>(
                        device, state, chunk, out,
                    );
                } else {
                    let q_dm = load_q(device, chunk);
                    let (kv0, bias0) =
                        load_window::<Rows, Chunks, Strips, SubRow, KvHeads, Head, Windows, Chips>(
                            device, history, bias, chunk, 0,
                        );
                    let (logits0, m0) = shard_qk_and_max(device, &q_dm, &kv0, bias0, divisor);
                    let (kv1, bias1) =
                        load_window::<Rows, Chunks, Strips, SubRow, KvHeads, Head, Windows, Chips>(
                            device, history, bias, chunk, 1,
                        );
                    let (pv0, l0) = shard_exp_pv_and_sum_dm(device, logits0, &m0, kv0);
                    let state = update_loaded_window(
                        device,
                        &q_dm,
                        kv1,
                        bias1,
                        divisor,
                        State {
                            o: pv0,
                            m: m0,
                            l: l0,
                        },
                    );
                    drop(q_dm);
                    merge_shards_to_hbm::<Rows, Chunks, Strips, SubRow, KvHeads, Groups, Head, Chips>(
                        device, state, chunk, out,
                    );
                }
            }
        } else {
            for chunk in 0..ACTIVE_CHUNKS {
                let q_dm = load_q(device, chunk);
                let (kv0, bias0) =
                    load_window::<Rows, Chunks, Strips, SubRow, KvHeads, Head, Windows, Chips>(
                        device, history, bias, chunk, 0,
                    );
                let (logits0, m0) = shard_qk_and_max(device, &q_dm, &kv0, bias0, divisor);
                let (kv1, bias1) =
                    load_window::<Rows, Chunks, Strips, SubRow, KvHeads, Head, Windows, Chips>(
                        device, history, bias, chunk, 1,
                    );
                let (pv0, l0) = shard_exp_pv_and_sum_dm(device, logits0, &m0, kv0);
                let state = update_loaded_window(
                    device,
                    &q_dm,
                    kv1,
                    bias1,
                    divisor,
                    State {
                        o: pv0,
                        m: m0,
                        l: l0,
                    },
                );
                drop(q_dm);
                merge_shards_to_hbm::<Rows, Chunks, Strips, SubRow, KvHeads, Groups, Head, Chips>(
                    device, state, chunk, out,
                );
            }
        }
    }
    if rest == 3 {
        if const { Chunks::SIZE == 4 && ACTIVE_CHUNKS == 4 } {
            let flags =
                classify_all_chunks_win::<Rows, Chunks, Windows, Chips, 4, REDUCE_SL>(device, bias);
            for chunk in 0..ACTIVE_CHUNKS {
                let m0_cls = read_chunk_win_flag::<Chunks, Chips, 4>(device, &flags, chunk, 0);
                let m1_cls = read_chunk_win_flag::<Chunks, Chips, 4>(device, &flags, chunk, 1);
                let m2_cls = read_chunk_win_flag::<Chunks, Chips, 4>(device, &flags, chunk, 2);
                let m3_cls = read_chunk_win_flag::<Chunks, Chips, 4>(device, &flags, chunk, 3);
                let c01 = m0_cls + m1_cls;
                if c01 == 4 {
                    if m3_cls == 0 {
                        let q_dm = load_q(device, chunk);
                        let kv0 = load_window_kv_only(device, history, 0);
                        let (logits0, m0) = shard_qk_and_max_unmasked(device, &q_dm, &kv0, divisor);
                        let kv1 = load_window_kv_only(device, history, 1);
                        let (pv0, l0) = shard_exp_pv_and_sum_dm(device, logits0, &m0, kv0);
                        let (kv2, bias2) =
                            load_window::<
                                Rows,
                                Chunks,
                                Strips,
                                SubRow,
                                KvHeads,
                                Head,
                                Windows,
                                Chips,
                            >(device, history, bias, chunk, 2);
                        let state = update_loaded_window_unmasked(
                            device,
                            &q_dm,
                            kv1,
                            divisor,
                            State {
                                o: pv0,
                                m: m0,
                                l: l0,
                            },
                        );
                        let state = update_loaded_window(device, &q_dm, kv2, bias2, divisor, state);
                        drop(q_dm);
                        merge_shards_to_hbm::<
                            Rows,
                            Chunks,
                            Strips,
                            SubRow,
                            KvHeads,
                            Groups,
                            Head,
                            Chips,
                        >(device, state, chunk, out);
                    } else if m2_cls == 2 {
                        let q_dm = load_q(device, chunk);
                        let kv0 = load_window_kv_only(device, history, 0);
                        let (logits0, m0) = shard_qk_and_max_unmasked(device, &q_dm, &kv0, divisor);
                        let kv1 = load_window_kv_only(device, history, 1);
                        let (pv0, l0) = shard_exp_pv_and_sum_dm(device, logits0, &m0, kv0);
                        let kv2 = load_window_kv_only(device, history, 2);
                        let state = update_loaded_window_unmasked(
                            device,
                            &q_dm,
                            kv1,
                            divisor,
                            State {
                                o: pv0,
                                m: m0,
                                l: l0,
                            },
                        );
                        let (kv3, bias3) =
                            load_window::<
                                Rows,
                                Chunks,
                                Strips,
                                SubRow,
                                KvHeads,
                                Head,
                                Windows,
                                Chips,
                            >(device, history, bias, chunk, 3);
                        let state =
                            update_loaded_window_unmasked(device, &q_dm, kv2, divisor, state);
                        let state = update_loaded_window(device, &q_dm, kv3, bias3, divisor, state);
                        drop(q_dm);
                        merge_shards_to_hbm::<
                            Rows,
                            Chunks,
                            Strips,
                            SubRow,
                            KvHeads,
                            Groups,
                            Head,
                            Chips,
                        >(device, state, chunk, out);
                    } else {
                        let q_dm = load_q(device, chunk);
                        let (kv0, bias0) =
                            load_window::<
                                Rows,
                                Chunks,
                                Strips,
                                SubRow,
                                KvHeads,
                                Head,
                                Windows,
                                Chips,
                            >(device, history, bias, chunk, 0);
                        let (logits0, m0) = shard_qk_and_max(device, &q_dm, &kv0, bias0, divisor);
                        let (pv0, l0) = shard_exp_pv_and_sum_dm(device, logits0, &m0, kv0);
                        let mut state = State {
                            o: pv0,
                            m: m0,
                            l: l0,
                        };
                        #[unroll]
                        for step in 0..3 {
                            let (kv_w, bias_w) = load_window::<
                                Rows,
                                Chunks,
                                Strips,
                                SubRow,
                                KvHeads,
                                Head,
                                Windows,
                                Chips,
                            >(
                                device, history, bias, chunk, step + 1
                            );
                            state =
                                update_loaded_window(device, &q_dm, kv_w, bias_w, divisor, state);
                        }
                        drop(q_dm);
                        merge_shards_to_hbm::<
                            Rows,
                            Chunks,
                            Strips,
                            SubRow,
                            KvHeads,
                            Groups,
                            Head,
                            Chips,
                        >(device, state, chunk, out);
                    }
                } else {
                    let q_dm = load_q(device, chunk);
                    let (kv0, bias0) =
                        load_window::<Rows, Chunks, Strips, SubRow, KvHeads, Head, Windows, Chips>(
                            device, history, bias, chunk, 0,
                        );
                    let (logits0, m0) = shard_qk_and_max(device, &q_dm, &kv0, bias0, divisor);
                    let (pv0, l0) = shard_exp_pv_and_sum_dm(device, logits0, &m0, kv0);
                    let mut state = State {
                        o: pv0,
                        m: m0,
                        l: l0,
                    };
                    #[unroll]
                    for step in 0..3 {
                        let (kv_w, bias_w) =
                            load_window::<
                                Rows,
                                Chunks,
                                Strips,
                                SubRow,
                                KvHeads,
                                Head,
                                Windows,
                                Chips,
                            >(device, history, bias, chunk, step + 1);
                        state = update_loaded_window(device, &q_dm, kv_w, bias_w, divisor, state);
                    }
                    drop(q_dm);
                    merge_shards_to_hbm::<Rows, Chunks, Strips, SubRow, KvHeads, Groups, Head, Chips>(
                        device, state, chunk, out,
                    );
                }
            }
        } else {
            for chunk in 0..ACTIVE_CHUNKS {
                let q_dm = load_q(device, chunk);
                let (kv0, bias0) =
                    load_window::<Rows, Chunks, Strips, SubRow, KvHeads, Head, Windows, Chips>(
                        device, history, bias, chunk, 0,
                    );
                let (logits0, m0) = shard_qk_and_max(device, &q_dm, &kv0, bias0, divisor);
                let (pv0, l0) = shard_exp_pv_and_sum_dm(device, logits0, &m0, kv0);
                let mut state = State {
                    o: pv0,
                    m: m0,
                    l: l0,
                };
                #[unroll]
                for step in 0..3 {
                    let (kv_w, bias_w) =
                        load_window::<Rows, Chunks, Strips, SubRow, KvHeads, Head, Windows, Chips>(
                            device,
                            history,
                            bias,
                            chunk,
                            step + 1,
                        );
                    state = update_loaded_window(device, &q_dm, kv_w, bias_w, divisor, state);
                }
                drop(q_dm);
                merge_shards_to_hbm::<Rows, Chunks, Strips, SubRow, KvHeads, Groups, Head, Chips>(
                    device, state, chunk, out,
                );
            }
        }
    }
    if rest > 1 {
        if rest != 3 {
            #[unroll]
            for chunk in 0..ACTIVE_CHUNKS {
                let q_dm = load_q(device, chunk);
                let (kv0, bias0) =
                    load_window::<Rows, Chunks, Strips, SubRow, KvHeads, Head, Windows, Chips>(
                        device, history, bias, chunk, 0,
                    );
                let (logits0, m0) = shard_qk_and_max(device, &q_dm, &kv0, bias0, divisor);
                let (pv0, l0) = shard_exp_pv_and_sum_dm(device, logits0, &m0, kv0);
                let mut state = State {
                    o: pv0,
                    m: m0,
                    l: l0,
                };
                for step in 0..rest {
                    let (kv_w, bias_w) =
                        load_window::<Rows, Chunks, Strips, SubRow, KvHeads, Head, Windows, Chips>(
                            device,
                            history,
                            bias,
                            chunk,
                            step + 1,
                        );
                    state = update_loaded_window(device, &q_dm, kv_w, bias_w, divisor, state);
                }
                drop(q_dm);
                merge_shards_to_hbm::<Rows, Chunks, Strips, SubRow, KvHeads, Groups, Head, Chips>(
                    device, state, chunk, out,
                );
            }
        }
    }
}

pub(super) fn max_win0_blocks<Rows: AxisName, Windows: AxisName, Active: AxisName, Chips: M>(
    device: &mut Device,
    lengths: &crate::ops::index::table::BlockCounts<Rows, Windows, Chips>,
) -> usize {
    const {
        assert!(Rows::SIZE.is_multiple_of(Active::SIZE));
        assert!(Active::SIZE.is_multiple_of(8));
    }
    let mut len_dm: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![Active]> =
        DmTensor::new();
    // SAFETY: `Active # Rows` reads window 0 block counts for the first `Active` rows.
    unsafe {
        lengths
            .view()
            .tile::<m![Windows], 1, m![Windows = 1 # Windows, Rows]>(0)
            .reshape::<Chips, m![Windows = 1 # Windows, Active # Rows]>()
    }
    .to_dm_view(&mut device.tdma, len_dm.view_mut());
    let hi: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> = device
        .main
        .begin(len_dm.view())
        .fetch::<m![Active / 8], m![Active % 8]>()
        .collect::<m![Active / 8], m![Active % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Active / 4], m![Active % 4]>()
        .vector_intra_slice_reduce::<Active, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpI32::Max, 0)
        .vector_clip(ClipBinaryOpI32::Min, 5)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mut out: Value<Chips> = HbmTensor::new();
    hi.view().to_hbm_view(&mut device.tdma, out.view_mut());
    out.extent::<m![6]>()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attend_short_decode_dm<
    Rows: AxisName,
    RowGroups: AxisName,
    SeqsPerSlice: AxisName,
    ShortBlocks: AxisName,
    ShortKeys: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M,
    const SCALE: usize,
>(
    device: &mut Device,
    q_dm: DmTensor<bf16, Chips, m![Cl2], m![KvHeads, Sl32], m![SeqsPerSlice, Groups, Head]>,
    history: &Paged<'_, Rows, KvHeads, Head, Windows, Chips>,
    bias: &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
) -> DmTensor<bf16, Chips, m![Cl2], m![KvHeads, Sl32], m![SeqsPerSlice, Groups, Head]> {
    attend_short_decode_dm_with::<
        Rows,
        RowGroups,
        SeqsPerSlice,
        ShortBlocks,
        ShortKeys,
        KvHeads,
        Groups,
        Head,
        Windows,
        Chips,
        SCALE,
    >(device, q_dm, history, bias, |_| {})
}

pub(super) fn attend_short_decode_dm_with<
    Rows: AxisName,
    RowGroups: AxisName,
    SeqsPerSlice: AxisName,
    ShortBlocks: AxisName,
    ShortKeys: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M,
    const SCALE: usize,
>(
    device: &mut Device,
    q_dm: DmTensor<bf16, Chips, m![Cl2], m![KvHeads, Sl32], m![SeqsPerSlice, Groups, Head]>,
    history: &Paged<'_, Rows, KvHeads, Head, Windows, Chips>,
    bias: &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
    mut on_tail: impl FnMut(&mut Device),
) -> DmTensor<bf16, Chips, m![Cl2], m![KvHeads, Sl32], m![SeqsPerSlice, Groups, Head]> {
    const {
        assert!(Rows::SIZE == RowGroups::SIZE * Cl2::SIZE * Sl32::SIZE * SeqsPerSlice::SIZE);
        assert!(KvHeads::SIZE == 8);
        assert!(Head::SIZE == 128);
        assert!(BlockIndex::SIZE.is_multiple_of(ShortBlocks::SIZE));
        assert!(Cache::SIZE.is_multiple_of(ShortKeys::SIZE));
        assert!(ShortKeys::SIZE == ShortBlocks::SIZE * Block::SIZE);
        assert!(ShortKeys::SIZE.is_multiple_of(16));
    }

    let divisor: f32 = f32::from_bits(SCALE as u32);

    let mut entries: HbmTensor<i32, Chips, m![Cl2, Sl32, SeqsPerSlice, ShortBlocks]> =
        HbmTensor::new();
    // SAFETY: select rows `0..Active` in window 0 and their first `ShortBlocks` block offsets.
    unsafe {
        history.table.view().reshape::<Chips, m![
            RowGroups,
            Cl2,
            Sl32,
            SeqsPerSlice,
            Windows,
            BlockIndex / ShortBlocks,
            ShortBlocks
        ]>()
    }
    .tile::<m![RowGroups], 1, m![
        RowGroups = 1 # RowGroups,
        Cl2,
        Sl32,
        SeqsPerSlice,
        Windows,
        BlockIndex / ShortBlocks,
        ShortBlocks
    ]>(0)
    .tile::<m![Windows], 1, m![
        RowGroups = 1 # RowGroups,
        Cl2,
        Sl32,
        SeqsPerSlice,
        Windows = 1 # Windows,
        BlockIndex / ShortBlocks,
        ShortBlocks
    ]>(0)
    .tile::<m![BlockIndex / ShortBlocks], 1, m![
        RowGroups = 1 # RowGroups,
        Cl2,
        Sl32,
        SeqsPerSlice,
        Windows = 1 # Windows,
        BlockIndex / ShortBlocks = 1 # (BlockIndex / ShortBlocks),
        ShortBlocks
    ]>(0)
    .to_hbm_view(&mut device.tdma, entries.view_mut());

    let kv_raw: DmTensor<
        bf16,
        Chips,
        m![Cl2],
        m![KvHeads, Sl32],
        m![SeqsPerSlice, KeyValue, ShortBlocks, Block, Head],
    > = history
        .blocks
        .tokens
        .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
        .by_byte_offsets(&entries)
        .to_dm(&mut device.tdma);
    // SAFETY: `ShortBlocks * Block == ShortKeys`.
    let kv_dm: DmTensor<
        bf16,
        Chips,
        m![Cl2],
        m![KvHeads, Sl32],
        m![SeqsPerSlice, KeyValue, ShortKeys, Head],
    > = unsafe { kv_raw.reshape() };

    let mut bias_raw: DmTensor<f32, Chips, m![Cl2], m![8, Sl32], m![SeqsPerSlice, ShortKeys]> =
        DmTensor::new();
    // SAFETY: select rows `0..Active` in window 0 and their first `ShortKeys` bias entries.
    unsafe {
        bias.view().reshape::<Chips, m![
            RowGroups,
            Cl2,
            Sl32,
            SeqsPerSlice,
            Windows,
            Cache / ShortKeys,
            ShortKeys
        ]>()
    }
    .tile::<m![RowGroups], 1, m![
        RowGroups = 1 # RowGroups,
        Cl2,
        Sl32,
        SeqsPerSlice,
        Windows,
        Cache / ShortKeys,
        ShortKeys
    ]>(0)
    .tile::<m![Windows], 1, m![
        RowGroups = 1 # RowGroups,
        Cl2,
        Sl32,
        SeqsPerSlice,
        Windows = 1 # Windows,
        Cache / ShortKeys,
        ShortKeys
    ]>(0)
    .tile::<m![Cache / ShortKeys], 1, m![
        RowGroups = 1 # RowGroups,
        Cl2,
        Sl32,
        SeqsPerSlice,
        Windows = 1 # Windows,
        Cache / ShortKeys = 1 # (Cache / ShortKeys),
        ShortKeys
    ]>(0)
    .to_dm_view(&mut device.tdma, bias_raw.view_mut());
    // SAFETY: broadcast `8` copies match `KvHeads`.
    let bias_dm: DmTensor<f32, Chips, m![Cl2], m![KvHeads, Sl32], m![SeqsPerSlice, ShortKeys]> =
        unsafe { bias_raw.reshape() };
    on_tail(device);

    let mut out_dm: DmTensor<
        bf16,
        Chips,
        m![Cl2],
        m![KvHeads, Sl32],
        m![SeqsPerSlice, Groups, Head],
    > = DmTensor::new();

    #[unroll]
    for s in 0..SeqsPerSlice::SIZE {
        let key_trf: TrfTensor<
            bf16,
            Chips,
            m![Cl2],
            m![KvHeads, Sl32],
            m![ShortKeys % 8],
            m![ShortKeys / 8, Head],
        > = device
            .sub
            .begin(
                kv_dm
                    .view()
                    .tile::<m![SeqsPerSlice], 1, m![
                        SeqsPerSlice = 1 # SeqsPerSlice,
                        KeyValue,
                        ShortKeys,
                        Head
                    ]>(s)
                    .tile::<m![KeyValue], 1, m![
                        SeqsPerSlice = 1 # SeqsPerSlice,
                        KeyValue = 1 # 2,
                        ShortKeys,
                        Head
                    ]>(0),
            )
            .fetch::<m![ShortKeys % 8, ShortKeys / 8, Head / 16], m![Head % 16]>()
            .collect::<m![ShortKeys % 8, ShortKeys / 8, Head / 16], m![Head % 16]>()
            .to_trf();

        let bias_vrf: VrfTensor<f32, Chips, m![Cl2], m![KvHeads, Sl32], m![Groups, ShortKeys]> =
            device
                .sub
                .begin(
                    bias_dm
                        .view()
                        .tile::<m![SeqsPerSlice], 1, m![SeqsPerSlice = 1 # SeqsPerSlice, ShortKeys]>(
                            s,
                        ),
                )
                .fetch::<m![Groups, ShortKeys / 8], m![ShortKeys % 8]>()
                .collect::<m![Groups, ShortKeys / 8], m![ShortKeys % 8]>()
                .to_vrf();

        let logits: DmTensor<bf16, Chips, m![Cl2], m![KvHeads, Sl32], m![Groups, ShortKeys]> =
            device
                .main
                .begin(q_dm.view().tile::<m![SeqsPerSlice], 1, m![
                    SeqsPerSlice = 1 # SeqsPerSlice,
                    Groups,
                    Head
                ]>(s))
                .fetch::<m![Groups, Head / 16], m![Head % 16]>()
                .collect::<m![Groups, Head / 16], m![Head % 16]>()
                .contract_outer::<m![Groups, Head / 32, ShortKeys / 8], m![Head % 32], _, _, _>(
                    &key_trf,
                )
                .contract_packet::<m![1]>()
                .contract_time::<m![Groups, ShortKeys / 8]>()
                .contract_lane::<m![Groups, ShortKeys / 8], m![ShortKeys % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_scale(divisor)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
                .vector_final()
                .cast::<bf16, m![ShortKeys % 8 # 16]>()
                .commit_trim::<m![ShortKeys % 8]>()
                .commit();
        drop(key_trf);
        drop(bias_vrf);

        let m_vrf: VrfTensor<f32, Chips, m![Cl2], m![KvHeads, Sl32], m![Groups, 1 # 8]> = device
            .main
            .begin(logits.view())
            .fetch::<m![Groups, ShortKeys / 16], m![ShortKeys % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Groups, ShortKeys / 8], m![ShortKeys % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Groups, ShortKeys / 4], m![ShortKeys % 4]>()
            .vector_intra_slice_reduce::<ShortKeys, m![Groups], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);

        let weights: DmTensor<bf16, Chips, m![Cl2], m![KvHeads, Sl32], m![Groups, ShortKeys]> =
            device
                .main
                .begin(logits.view())
                .fetch::<m![Groups, ShortKeys / 16], m![ShortKeys % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Groups, ShortKeys / 8], m![ShortKeys % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
                .vector_narrow_split::<m![Groups, ShortKeys / 4], m![ShortKeys % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_vrf))
                .vector_fp_unary(FpUnaryOp::Exp)
                .vector_widen_concat::<m![Groups, ShortKeys / 8], m![ShortKeys % 8]>()
                .vector_final()
                .cast::<bf16, m![ShortKeys % 8 # 16]>()
                .commit_trim::<m![ShortKeys % 8]>()
                .commit();
        drop(logits);
        drop(m_vrf);

        let sum_vrf: VrfTensor<f32, Chips, m![Cl2], m![KvHeads, Sl32], m![Groups, 1 # 8]> = device
            .main
            .begin(weights.view())
            .fetch::<m![Groups, ShortKeys / 16], m![ShortKeys % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Groups, ShortKeys / 8], m![ShortKeys % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Groups, ShortKeys / 4], m![ShortKeys % 4]>()
            .vector_intra_slice_reduce::<ShortKeys, m![Groups], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, 1e-6f32)
            .vector_final()
            .to_vrf(&mut device.sub);

        let val_t: DmTensor<bf16, Chips, m![Cl2], m![KvHeads, Sl32], m![Head, ShortKeys]> = device
            .main
            .begin(
                kv_dm
                    .view()
                    .tile::<m![SeqsPerSlice], 1, m![
                        SeqsPerSlice = 1 # SeqsPerSlice,
                        KeyValue,
                        ShortKeys,
                        Head
                    ]>(s)
                    .tile::<m![KeyValue], 1, m![
                        SeqsPerSlice = 1 # SeqsPerSlice,
                        KeyValue = 1 # 2,
                        ShortKeys,
                        Head
                    ]>(1),
            )
            .fetch::<m![Head / 8, ShortKeys], m![Head % 8 # 16]>()
            .collect::<m![Head / 8, ShortKeys], m![Head % 8 # 16]>()
            .transpose::<m![Head / 8, ShortKeys / 4, Head % 8], m![ShortKeys % 4 # 16]>()
            .commit_trim::<m![ShortKeys % 4]>()
            .commit();
        let val_trf: TrfTensor<
            bf16,
            Chips,
            m![Cl2],
            m![KvHeads, Sl32],
            m![Head % 8],
            m![Head / 8, ShortKeys],
        > = device
            .sub
            .begin(val_t.view())
            .fetch::<m![Head % 8, Head / 8, ShortKeys / 16], m![ShortKeys % 16]>()
            .collect::<m![Head % 8, Head / 8, ShortKeys / 16], m![ShortKeys % 16]>()
            .to_trf();
        drop(val_t);

        device
            .main
            .begin(weights.view())
            .fetch::<m![Groups, ShortKeys / 16], m![ShortKeys % 16]>()
            .collect::<m![Groups, ShortKeys / 16], m![ShortKeys % 16]>()
            .contract_outer::<m![Groups, ShortKeys / 32, Head / 8], m![ShortKeys % 32], _, _, _>(
                &val_trf,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![Groups, Head / 8]>()
            .contract_lane::<m![Groups, Head / 8], m![Head % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Groups, Head / 8, Head % 8 / 4], m![Head % 4]>()
            .vector_fp_div(&sum_vrf)
            .vector_widen_concat::<m![Groups, Head / 8], m![Head % 8]>()
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit_view(out_dm.view_mut().tile::<m![SeqsPerSlice], 1, m![
                SeqsPerSlice = 1 #{!} SeqsPerSlice,
                Groups,
                Head
            ]>(s));
        drop(val_trf);
        drop(weights);
        drop(sum_vrf);
    }

    out_dm
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attend_short_decode<
    Rows: AxisName,
    RowGroups: AxisName,
    SeqsPerSlice: AxisName,
    ShortBlocks: AxisName,
    ShortKeys: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M,
    const SCALE: usize,
>(
    device: &mut Device,
    query: HbmTensorView<'_, bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
    history: &Paged<'_, Rows, KvHeads, Head, Windows, Chips>,
    bias: &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
    out: &mut HbmTensor<bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
) {
    // SAFETY: `Rows == RowGroups * Cl2 * Sl32 * SeqsPerSlice`.
    let q_dm: DmTensor<bf16, Chips, m![Cl2], m![KvHeads, Sl32], m![SeqsPerSlice, Groups, Head]> =
        unsafe {
            query.reshape::<Chips, m![RowGroups, Cl2, Sl32, SeqsPerSlice, KvHeads, Groups, Head]>()
        }
        .tile::<m![RowGroups], 1, m![
            RowGroups = 1 # RowGroups,
            Cl2,
            Sl32,
            SeqsPerSlice,
            KvHeads,
            Groups,
            Head
        ]>(0)
        .to_dm(&mut device.tdma);
    let out_dm = attend_short_decode_dm::<
        Rows,
        RowGroups,
        SeqsPerSlice,
        ShortBlocks,
        ShortKeys,
        KvHeads,
        Groups,
        Head,
        Windows,
        Chips,
        SCALE,
    >(device, q_dm, history, bias);
    // SAFETY: `Rows == RowGroups * Cl2 * Sl32 * SeqsPerSlice`.
    let out_view = unsafe {
        out.view_mut()
            .reshape::<Chips, m![RowGroups, Cl2, Sl32, SeqsPerSlice, KvHeads, Groups, Head]>()
    }
    .tile::<m![RowGroups], 1, m![
        RowGroups = 1 #{!} RowGroups,
        Cl2,
        Sl32,
        SeqsPerSlice,
        KvHeads,
        Groups,
        Head
    ]>(0);
    out_dm.view().to_hbm_view(&mut device.tdma, out_view);
}
