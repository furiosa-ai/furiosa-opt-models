//! Zero-shard intra-PE FlashAttention for prefill over paged 512-token windows (`KvHeads = 8`,
//! `Groups = 4`, `Head = 128`): each 64-slice PE owns one KV head across `Groups x 16` query row
//! groups, reading each KV window once from HBM and broadcasting 128-token panels into TRF via
//! intra-PE switch with zero inter-slice shard reduction.

use furiosa_opt_std::prelude::*;

use super::flash_shared::{classify_all_chunks_win, read_chunk_win_flag};
use super::{Cache, KeyValue, Paged};
use crate::ops::index::table::BlockIndex;
use crate::ops::vector::Zip;
use crate::tensor::cache::Block;

axes![
    PeQRows = 128,
    PanelKeys = 128,
    Panels4 = 4,
    KvBlks8 = 8,
    Summand = 2
];

const PRESENT: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

type PeCluster<KvHeads> = m![KvHeads / 4];
type PeSlice<KvHeads, Groups> = m![KvHeads % 4, Groups, PeQRows / 8];
type KeyStage<KvHeads> = m![
    KvHeads % 4,
    PanelKeys / 8 % 8,
    PanelKeys / 64,
    PanelKeys / 2 % 4
];
type SwitchedKeys<KvHeads, Head> = m![KvHeads % 4, PanelKeys / 8 % 8, PanelKeys / 64, Head / 32];
type ValSlice<KvHeads, Head> = m![KvHeads % 4, Head / 16, PanelKeys / 16];
type PeLanding<KvHeads> = m![KvHeads % 4, KvBlks8 # 64];

pub(super) type PeAcc<Tiles, KvHeads, Groups, Head, D, Chips> =
    DmTensor<D, Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, m![Tiles, PeQRows % 8, Head]>;
type PeStat<Tiles, KvHeads, Groups, Chips> = DmTensor<
    f32,
    Chips,
    PeCluster<KvHeads>,
    PeSlice<KvHeads, Groups>,
    m![Tiles, PeQRows % 8, 1 # 8],
>;
type PeStatVrf<Tiles, KvHeads, Groups, Chips> = VrfTensor<
    f32,
    Chips,
    PeCluster<KvHeads>,
    PeSlice<KvHeads, Groups>,
    m![Tiles, PeQRows % 8, 1 # 8],
>;
type PeScores<Tiles, KvHeads, Groups, Chips> = DmTensor<
    bf16,
    Chips,
    PeCluster<KvHeads>,
    PeSlice<KvHeads, Groups>,
    m![Tiles, PeQRows % 8, PanelKeys],
>;
type PeWinScores<Tiles, KvHeads, Groups, Chips> = DmTensor<
    bf16,
    Chips,
    PeCluster<KvHeads>,
    PeSlice<KvHeads, Groups>,
    m![Tiles, PeQRows % 8, Panels4, PanelKeys],
>;
type PeWinFlat<Tiles, KvHeads, Groups, Chips> = DmTensor<
    bf16,
    Chips,
    PeCluster<KvHeads>,
    PeSlice<KvHeads, Groups>,
    m![Tiles, PeQRows % 8, Cache],
>;
type PeBiasDm<Tiles, KvHeads, Groups, Chips> = DmTensor<
    f32,
    Chips,
    PeCluster<KvHeads>,
    PeSlice<KvHeads, Groups>,
    m![Tiles, PeQRows % 8, PanelKeys],
>;
type PeKeysTrf<KvHeads, Groups, Head, Chips> = TrfTensor<
    bf16,
    Chips,
    PeCluster<KvHeads>,
    PeSlice<KvHeads, Groups>,
    m![PanelKeys % 8],
    m![
        Head % 32 / 16,
        PanelKeys / 8 % 8,
        PanelKeys / 64,
        Head / 32,
        Head % 16
    ],
>;
type PeValsTrf<KvHeads, Groups, Head, Chips> = TrfTensor<
    bf16,
    Chips,
    PeCluster<KvHeads>,
    PeSlice<KvHeads, Groups>,
    m![Head % 8],
    m![Head % 16 / 8, Head / 16, PanelKeys],
>;
type WinKeys<KvHeads, Head, Chips> =
    DmTensor<bf16, Chips, PeCluster<KvHeads>, KeyStage<KvHeads>, m![Panels4, PanelKeys % 2, Head]>;
type WinVals<KvHeads, Head, Chips> = DmTensor<
    bf16,
    Chips,
    PeCluster<KvHeads>,
    ValSlice<KvHeads, Head>,
    m![Panels4, PanelKeys % 16, Head % 16],
>;

struct PeState<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M> {
    o: PeAcc<Tiles, KvHeads, Groups, Head, f32, Chips>,
    m: PeStat<Tiles, KvHeads, Groups, Chips>,
    l: PeStat<Tiles, KvHeads, Groups, Chips>,
}

fn gather_window<Rows: AxisName, KvHeads: AxisName, Head: AxisName, Windows: AxisName, Chips: M>(
    device: &mut Device,
    history: &Paged<'_, Rows, KvHeads, Head, Windows, Chips>,
    at: usize,
) -> (WinKeys<KvHeads, Head, Chips>, WinVals<KvHeads, Head, Chips>) {
    // SAFETY: row 0's 32 block offsets for window `at` are contiguous and split into 4 x 8 blocks.
    let entries: HbmTensor<i32, Chips, m![Panels4, KvBlks8]> = unsafe {
        history
            .table
            .view()
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(0)
            .tile::<m![Windows], 1, m![Rows = 1 # Rows, Windows = 1 # Windows, BlockIndex]>(at)
            .reshape::<Chips, m![Rows = 1 # Rows, Windows = 1 # Windows, Panels4, KvBlks8]>()
            .alias()
    };
    let landed: DmTensor<
        bf16,
        Chips,
        PeCluster<KvHeads>,
        PeLanding<KvHeads>,
        m![Panels4, Block, KeyValue, Head],
    > = history
        .blocks
        .tokens
        .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
        .by_byte_offsets(&entries)
        .to_dm(&mut device.tdma);
    // SAFETY: `KvBlks8 * Block == PanelKeys (128)`, keeping all cells in block order.
    let rows = unsafe {
        landed.view().reshape::<
            Chips,
            PeCluster<KvHeads>,
            m![KvHeads % 4, PanelKeys / 16 # 64],
            m![Panels4, PanelKeys % 16, KeyValue, Head],
        >()
    };
    let mut keys = WinKeys::<KvHeads, Head, Chips>::new();
    let mut vals = WinVals::<KvHeads, Head, Chips>::new();
    rows.clone()
        .tile::<m![KeyValue], 1, m![Panels4, PanelKeys % 16, KeyValue = 1 # 2, Head]>(0)
        .to_dm_view(&mut device.tdma, keys.view_mut());
    rows.tile::<m![KeyValue], 1, m![Panels4, PanelKeys % 16, KeyValue = 1 # 2, Head]>(1)
        .to_dm_view(&mut device.tdma, vals.view_mut());
    drop(landed);
    (keys, vals)
}

fn fill_keys<KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M, E: M>(
    device: &mut Device,
    keys_panel: DmTensorView<'_, bf16, Chips, PeCluster<KvHeads>, KeyStage<KvHeads>, E>,
) -> PeKeysTrf<KvHeads, Groups, Head, Chips> {
    let switched: DmTensor<
        bf16,
        Chips,
        PeCluster<KvHeads>,
        SwitchedKeys<KvHeads, Head>,
        m![PanelKeys % 8, Head % 32],
    > = device
        .main
        .begin(keys_panel)
        .fetch::<m![PanelKeys % 2, Head / 16], m![Head % 16]>()
        .switch::<SwitchedKeys<KvHeads, Head>, m![PanelKeys % 2, Head % 32 / 16, PanelKeys / 2 % 4]>(
            SwitchConfig::InterTranspose {
                slice1: 4,
                slice0: 1,
                time0: 2,
            },
        )
        .collect::<m![PanelKeys % 2, Head % 32 / 16, PanelKeys / 2 % 4], m![Head % 16]>()
        .commit_trim::<m![Head % 16]>()
        .commit();
    device
        .sub
        .begin(switched.view())
        .fetch::<m![PanelKeys % 8, Head % 32 / 16], m![Head % 16]>()
        .switch::<PeSlice<KvHeads, Groups>, m![
            PanelKeys % 8,
            Head % 32 / 16,
            PanelKeys / 8 % 8,
            PanelKeys / 64,
            Head / 32
        ]>(SwitchConfig::Broadcast01 {
            slice1: 8,
            slice0: 8,
            time0: 1,
        })
        .collect::<m![
            PanelKeys % 8,
            Head % 32 / 16,
            PanelKeys / 8 % 8,
            PanelKeys / 64,
            Head / 32
        ], m![Head % 16]>()
        .to_trf()
}

fn fill_values<KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M, E: M>(
    device: &mut Device,
    vals_panel: DmTensorView<'_, bf16, Chips, PeCluster<KvHeads>, ValSlice<KvHeads, Head>, E>,
) -> PeValsTrf<KvHeads, Groups, Head, Chips> {
    let val_t: DmTensor<
        bf16,
        Chips,
        PeCluster<KvHeads>,
        ValSlice<KvHeads, Head>,
        m![Head % 16, PanelKeys % 16],
    > = device
        .main
        .begin(vals_panel)
        .fetch::<m![PanelKeys % 16], m![Head % 16]>()
        .collect::<m![PanelKeys % 16], m![Head % 16]>()
        .transpose::<m![PanelKeys % 16 / 4, Head % 16], m![PanelKeys % 4 # 16]>()
        .commit_trim::<m![PanelKeys % 4]>()
        .commit();
    device
        .sub
        .begin(val_t.view())
        .fetch::<m![Head % 8, Head % 16 / 8], m![PanelKeys % 16]>()
        .switch::<PeSlice<KvHeads, Groups>, m![Head % 8, Head % 16 / 8, Head / 16, PanelKeys / 16]>(
            SwitchConfig::Broadcast01 {
                slice1: 8,
                slice0: 8,
                time0: 1,
            },
        )
        .collect::<m![Head % 8, Head % 16 / 8, Head / 16, PanelKeys / 16], m![PanelKeys % 16]>()
        .to_trf()
}

fn load_panel_bias<
    Rows: AxisName,
    Chunks: AxisName,
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Windows: AxisName,
    Chips: M,
>(
    device: &mut Device,
    bias: &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
    chunk: usize,
    at: usize,
    panel: usize,
) -> PeBiasDm<Tiles, KvHeads, Groups, Chips> {
    let mut raw: DmTensor<
        f32,
        Chips,
        m![2],
        m![4, 4, PeQRows / 8],
        m![Tiles, PeQRows % 8, PanelKeys],
    > = DmTensor::new();
    // SAFETY: `Rows == Chunks * Tiles * PeQRows` and `Cache == Panels4 * PanelKeys`.
    unsafe {
        bias.view().reshape::<Chips, m![
            Chunks,
            Tiles,
            PeQRows / 8,
            PeQRows % 8,
            Windows,
            Panels4,
            PanelKeys
        ]>()
    }
    .tile::<m![Chunks], 1, m![
        Chunks = 1 # Chunks,
        Tiles,
        PeQRows / 8,
        PeQRows % 8,
        Windows,
        Panels4,
        PanelKeys
    ]>(chunk)
    .tile::<m![Windows], 1, m![
        Chunks = 1 # Chunks,
        Tiles,
        PeQRows / 8,
        PeQRows % 8,
        Windows = 1 # Windows,
        Panels4,
        PanelKeys
    ]>(at)
    .tile::<m![Panels4], 1, m![
        Chunks = 1 # Chunks,
        Tiles,
        PeQRows / 8,
        PeQRows % 8,
        Windows = 1 # Windows,
        Panels4 = 1 # Panels4,
        PanelKeys
    ]>(panel)
    .to_dm_view(&mut device.tdma, raw.view_mut());
    // SAFETY: broadcast `(2, 4, 4)` matches `(KvHeads/4, KvHeads%4, Groups)` since causal bias is head-shared.
    unsafe { raw.reshape() }
}

fn score_masked<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    q_dm: &PeAcc<Tiles, KvHeads, Groups, Head, bf16, Chips>,
    k_trf: &PeKeysTrf<KvHeads, Groups, Head, Chips>,
    bias_dm: PeBiasDm<Tiles, KvHeads, Groups, Chips>,
    scale: f32,
) -> PeScores<Tiles, KvHeads, Groups, Chips> {
    let mut scores = PeScores::<Tiles, KvHeads, Groups, Chips>::new();
    #[unroll]
    for t in 0..Tiles::SIZE {
        let bias_vrf: VrfTensor<
            f32,
            Chips,
            PeCluster<KvHeads>,
            PeSlice<KvHeads, Groups>,
            m![PeQRows % 8, PanelKeys],
        > = device
            .sub
            .begin(
                bias_dm
                    .view()
                    .tile::<m![Tiles], 1, m![Tiles = 1 # Tiles, PeQRows % 8, PanelKeys]>(t),
            )
            .fetch::<m![PeQRows % 8, PanelKeys / 8], m![PanelKeys % 8]>()
            .collect::<m![PeQRows % 8, PanelKeys / 8], m![PanelKeys % 8]>()
            .to_vrf();
        device
            .main
            .begin(
                q_dm.view()
                    .tile::<m![Tiles], 1, m![Tiles = 1 # Tiles, PeQRows % 8, Head]>(t),
            )
            .fetch::<m![PeQRows % 8 / 2, PanelKeys / 8 % 8, Head / 16], m![PeQRows % 2, Head % 16]>()
            .collect::<m![PeQRows % 8 / 2, PanelKeys / 8 % 8, Head / 16, PeQRows % 2], m![
                Head % 16
            ]>()
            .contract_outer::<
                m![PeQRows % 8 / 2, PanelKeys / 8 % 8, Head / 16, PanelKeys / 64],
                m![PeQRows % 2, Head % 16],
                _,
                _,
                _,
            >(k_trf)
            .contract_packet::<m![PeQRows % 2]>()
            .contract_time::<m![PeQRows % 8 / 2, PanelKeys / 8 % 8, PanelKeys / 64]>()
            .contract_lane::<
                m![PeQRows % 8 / 2, PanelKeys / 8 % 8, PanelKeys / 64, PeQRows % 2],
                m![PanelKeys % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_scale(scale)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
            .vector_final()
            .cast::<bf16, m![PanelKeys % 8 # 16]>()
            .commit_trim::<m![PanelKeys % 8]>()
            .commit_view(
                scores
                    .view_mut()
                    .tile::<m![Tiles], 1, m![Tiles = 1 #{!} Tiles, PeQRows % 8, PanelKeys]>(t),
            );
        drop(bias_vrf);
    }
    drop(bias_dm);
    scores
}

fn weigh_panel<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    weights: &PeScores<Tiles, KvHeads, Groups, Chips>,
    v_trf: &PeValsTrf<KvHeads, Groups, Head, Chips>,
) -> PeAcc<Tiles, KvHeads, Groups, Head, f32, Chips> {
    device
        .main
        .begin(weights.view())
        .fetch::<m![Tiles, PeQRows % 8, PanelKeys / 16], m![PanelKeys % 16]>()
        .collect::<m![Tiles, PeQRows % 8, PanelKeys / 16], m![PanelKeys % 16]>()
        .contract_outer::<
            m![Tiles, PeQRows % 8, PanelKeys / 32, Head / 16, Head % 16 / 8],
            m![PanelKeys % 32],
            _,
            _,
            _,
        >(v_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Tiles, PeQRows % 8, Head / 16, Head % 16 / 8]>()
        .contract_lane::<m![Tiles, PeQRows % 8, Head / 16, Head % 16 / 8], m![Head % 8]>(
            LaneMode::Interleaved,
        )
        .commit_trim::<m![Head % 8]>()
        .commit()
}

fn seed_panel<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    scores: PeScores<Tiles, KvHeads, Groups, Chips>,
    v_trf: PeValsTrf<KvHeads, Groups, Head, Chips>,
) -> PeState<Tiles, KvHeads, Groups, Head, Chips> {
    let m: PeStat<Tiles, KvHeads, Groups, Chips> = device
        .main
        .begin(scores.view())
        .fetch::<m![Tiles, PeQRows % 8, PanelKeys / 16], m![PanelKeys % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tiles, PeQRows % 8, PanelKeys / 8], m![PanelKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tiles, PeQRows % 8, PanelKeys / 4], m![PanelKeys % 4]>()
        .vector_intra_slice_reduce::<PanelKeys, m![Tiles, PeQRows % 8], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let m_vrf: PeStatVrf<Tiles, KvHeads, Groups, Chips> = device
        .sub
        .begin(m.view())
        .fetch::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .collect::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .to_vrf();
    let weights: PeScores<Tiles, KvHeads, Groups, Chips> = device
        .main
        .begin(scores.view())
        .fetch::<m![Tiles, PeQRows % 8, PanelKeys / 16], m![PanelKeys % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tiles, PeQRows % 8, PanelKeys / 8], m![PanelKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_split::<m![Tiles, PeQRows % 8, PanelKeys / 4], m![PanelKeys % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Tiles, PeQRows % 8, PanelKeys / 8], m![PanelKeys % 8]>()
        .vector_final()
        .cast::<bf16, m![PanelKeys % 8 # 16]>()
        .commit_trim::<m![PanelKeys % 8]>()
        .commit();
    drop(scores);
    drop(m_vrf);
    let l: PeStat<Tiles, KvHeads, Groups, Chips> = device
        .main
        .begin(weights.view())
        .fetch::<m![Tiles, PeQRows % 8, PanelKeys / 16], m![PanelKeys % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tiles, PeQRows % 8, PanelKeys / 8], m![PanelKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tiles, PeQRows % 8, PanelKeys / 4], m![PanelKeys % 4]>()
        .vector_intra_slice_reduce::<PanelKeys, m![Tiles, PeQRows % 8], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let o = weigh_panel(device, &weights, &v_trf);
    drop(weights);
    drop(v_trf);
    PeState { o, m, l }
}

fn finalize_pe_dm<
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    state: PeState<Tiles, KvHeads, Groups, Head, Chips>,
) -> PeAcc<Tiles, KvHeads, Groups, Head, bf16, Chips> {
    let PeState { o, m, l } = state;
    drop(m);
    let inv_l: PeStatVrf<Tiles, KvHeads, Groups, Chips> = device
        .sub
        .begin(l.view())
        .fetch::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .collect::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-6f32)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    drop(l);
    let out_dm: PeAcc<Tiles, KvHeads, Groups, Head, bf16, Chips> = device
        .main
        .begin(o.view())
        .fetch::<m![Tiles, PeQRows % 8, Head / 8], m![Head % 8]>()
        .collect::<m![Tiles, PeQRows % 8, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tiles, PeQRows % 8, Head / 8, Head % 8 / 4], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_l)
        .vector_widen_concat::<m![Tiles, PeQRows % 8, Head / 8], m![Head % 8]>()
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit();
    drop(o);
    drop(inv_l);
    out_dm
}

fn finish_chunk<
    Rows: AxisName,
    Chunks: AxisName,
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    state: PeState<Tiles, KvHeads, Groups, Head, Chips>,
    chunk: usize,
    out: &mut HbmTensor<bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
) {
    let out_dm = finalize_pe_dm(device, state);
    // SAFETY: `Rows == Chunks * Tiles * PeQRows`, preserving row-major head order.
    let dst = unsafe {
        out.view_mut().reshape::<Chips, m![
            Chunks,
            Tiles,
            PeQRows / 8,
            PeQRows % 8,
            KvHeads,
            Groups,
            Head
        ]>()
    }
    .tile::<m![Chunks], 1, m![
        Chunks = 1 #{!} Chunks,
        Tiles,
        PeQRows / 8,
        PeQRows % 8,
        KvHeads,
        Groups,
        Head
    ]>(chunk);
    out_dm.view().to_hbm_view(&mut device.tdma, dst);
}

fn score_unmasked_into<
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    q_dm: &PeAcc<Tiles, KvHeads, Groups, Head, bf16, Chips>,
    k_trf: &PeKeysTrf<KvHeads, Groups, Head, Chips>,
    scale: f32,
    out: &mut PeWinScores<Tiles, KvHeads, Groups, Chips>,
    panel: usize,
) {
    device
        .main
        .begin(q_dm.view())
        .fetch::<m![Tiles, PeQRows % 8 / 2, PanelKeys / 8 % 8, Head / 16], m![
            PeQRows % 2,
            Head % 16
        ]>()
        .collect::<m![Tiles, PeQRows % 8 / 2, PanelKeys / 8 % 8, Head / 16, PeQRows % 2], m![
            Head % 16
        ]>()
        .contract_outer::<
            m![Tiles, PeQRows % 8 / 2, PanelKeys / 8 % 8, Head / 16, PanelKeys / 64],
            m![PeQRows % 2, Head % 16],
            _,
            _,
            _,
        >(k_trf)
        .contract_packet::<m![PeQRows % 2]>()
        .contract_time::<m![Tiles, PeQRows % 8 / 2, PanelKeys / 8 % 8, PanelKeys / 64]>()
        .contract_lane::<
            m![Tiles, PeQRows % 8 / 2, PanelKeys / 8 % 8, PanelKeys / 64, PeQRows % 2],
            m![PanelKeys % 8],
        >(LaneMode::Interleaved)
        .vector_init()
        .vector_scale(scale)
        .vector_final()
        .cast::<bf16, m![PanelKeys % 8 # 16]>()
        .commit_trim::<m![PanelKeys % 8]>()
        .commit_view(out.view_mut().tile::<m![Panels4], 1, m![
            Tiles,
            PeQRows % 8,
            Panels4 = 1 #{!} Panels4,
            PanelKeys
        ]>(panel));
}

fn score_masked_into<
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    q_dm: &PeAcc<Tiles, KvHeads, Groups, Head, bf16, Chips>,
    k_trf: &PeKeysTrf<KvHeads, Groups, Head, Chips>,
    bias_dm: PeBiasDm<Tiles, KvHeads, Groups, Chips>,
    scale: f32,
    out: &mut PeWinScores<Tiles, KvHeads, Groups, Chips>,
    panel: usize,
) {
    for t in 0..Tiles::SIZE {
        let bias_vrf: VrfTensor<
            f32,
            Chips,
            PeCluster<KvHeads>,
            PeSlice<KvHeads, Groups>,
            m![PeQRows % 8, PanelKeys],
        > = device
            .sub
            .begin(
                bias_dm
                    .view()
                    .tile::<m![Tiles], 1, m![Tiles = 1 # Tiles, PeQRows % 8, PanelKeys]>(t),
            )
            .fetch::<m![PeQRows % 8, PanelKeys / 8], m![PanelKeys % 8]>()
            .collect::<m![PeQRows % 8, PanelKeys / 8], m![PanelKeys % 8]>()
            .to_vrf();
        device
            .main
            .begin(
                q_dm.view()
                    .tile::<m![Tiles], 1, m![Tiles = 1 # Tiles, PeQRows % 8, Head]>(t),
            )
            .fetch::<m![PeQRows % 8 / 2, PanelKeys / 8 % 8, Head / 16], m![PeQRows % 2, Head % 16]>()
            .collect::<m![PeQRows % 8 / 2, PanelKeys / 8 % 8, Head / 16, PeQRows % 2], m![
                Head % 16
            ]>()
            .contract_outer::<
                m![PeQRows % 8 / 2, PanelKeys / 8 % 8, Head / 16, PanelKeys / 64],
                m![PeQRows % 2, Head % 16],
                _,
                _,
                _,
            >(k_trf)
            .contract_packet::<m![PeQRows % 2]>()
            .contract_time::<m![PeQRows % 8 / 2, PanelKeys / 8 % 8, PanelKeys / 64]>()
            .contract_lane::<
                m![PeQRows % 8 / 2, PanelKeys / 8 % 8, PanelKeys / 64, PeQRows % 2],
                m![PanelKeys % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_scale(scale)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
            .vector_final()
            .cast::<bf16, m![PanelKeys % 8 # 16]>()
            .commit_trim::<m![PanelKeys % 8]>()
            .commit_view(
                out.view_mut()
                    .tile::<m![Panels4], 1, m![
                        Tiles,
                        PeQRows % 8,
                        Panels4 = 1 #{!} Panels4,
                        PanelKeys
                    ]>(panel)
                    .tile::<m![Tiles], 1, m![
                        Tiles = 1 #{!} Tiles,
                        PeQRows % 8,
                        Panels4 = 1 #{!} Panels4,
                        PanelKeys
                    ]>(t),
            );
        drop(bias_vrf);
    }
    drop(bias_dm);
}

fn weigh_panel_view<
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
    W: M,
>(
    device: &mut Device,
    weights: DmTensorView<'_, bf16, Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, W>,
    v_trf: &PeValsTrf<KvHeads, Groups, Head, Chips>,
) -> PeAcc<Tiles, KvHeads, Groups, Head, f32, Chips> {
    device
        .main
        .begin(weights)
        .fetch::<m![Tiles, PeQRows % 8, PanelKeys / 16], m![PanelKeys % 16]>()
        .collect::<m![Tiles, PeQRows % 8, PanelKeys / 16], m![PanelKeys % 16]>()
        .contract_outer::<
            m![Tiles, PeQRows % 8, PanelKeys / 32, Head / 16, Head % 16 / 8],
            m![PanelKeys % 32],
            _,
            _,
            _,
        >(v_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Tiles, PeQRows % 8, Head / 16, Head % 16 / 8]>()
        .contract_lane::<m![Tiles, PeQRows % 8, Head / 16, Head % 16 / 8], m![Head % 8]>(
            LaneMode::Interleaved,
        )
        .commit_trim::<m![Head % 8]>()
        .commit()
}

fn add_acc<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    a: PeAcc<Tiles, KvHeads, Groups, Head, f32, Chips>,
    b: PeAcc<Tiles, KvHeads, Groups, Head, f32, Chips>,
) -> PeAcc<Tiles, KvHeads, Groups, Head, f32, Chips> {
    let out = device
        .main
        .begin_interleaved::<Summand, _, _, _, _, _>(a.view(), b.view())
        .fetch::<m![Tiles, PeQRows % 8, Head / 8, Summand], m![Head % 8]>()
        .collect::<m![Tiles, PeQRows % 8, Head / 8, Summand], m![Head % 8]>()
        .vector_init()
        .vector_zip::<
            Summand,
            m![Tiles, PeQRows % 8, Head / 8],
            m![Tiles, PeQRows % 8, Head / 4],
            m![Head % 4],
        >(FpBinaryOp::AddF)
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    drop(a);
    drop(b);
    out
}

fn weigh_window<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    weights: PeWinScores<Tiles, KvHeads, Groups, Chips>,
    vals: WinVals<KvHeads, Head, Chips>,
) -> PeAcc<Tiles, KvHeads, Groups, Head, f32, Chips> {
    let v0 = fill_values::<KvHeads, Groups, Head, Chips, _>(
        device,
        vals.view()
            .tile::<m![Panels4], 1, m![Panels4 = 1 # Panels4, PanelKeys % 16, Head % 16]>(0),
    );
    let mut acc = weigh_panel_view::<Tiles, KvHeads, Groups, Head, Chips, _>(
        device,
        weights.view().tile::<m![Panels4], 1, m![
            Tiles,
            PeQRows % 8,
            Panels4 = 1 # Panels4,
            PanelKeys
        ]>(0),
        &v0,
    );
    drop(v0);
    for p in 1..Panels4::SIZE {
        let v_p = fill_values::<KvHeads, Groups, Head, Chips, _>(
            device,
            vals.view()
                .tile::<m![Panels4], 1, m![Panels4 = 1 # Panels4, PanelKeys % 16, Head % 16]>(p),
        );
        let pv = weigh_panel_view::<Tiles, KvHeads, Groups, Head, Chips, _>(
            device,
            weights.view().tile::<m![Panels4], 1, m![
                Tiles,
                PeQRows % 8,
                Panels4 = 1 # Panels4,
                PanelKeys
            ]>(p),
            &v_p,
        );
        drop(v_p);
        acc = add_acc(device, acc, pv);
    }
    drop(weights);
    drop(vals);
    acc
}

fn seed_window<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    win_scores: PeWinScores<Tiles, KvHeads, Groups, Chips>,
    vals: WinVals<KvHeads, Head, Chips>,
) -> PeState<Tiles, KvHeads, Groups, Head, Chips> {
    // SAFETY: `Panels4 * PanelKeys == Cache (512)`, keeping all 512 keys consecutive.
    let flat: PeWinFlat<Tiles, KvHeads, Groups, Chips> = unsafe { win_scores.reshape() };
    let m: PeStat<Tiles, KvHeads, Groups, Chips> = device
        .main
        .begin(flat.view())
        .fetch::<m![Tiles, PeQRows % 8, Cache / 16], m![Cache % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tiles, PeQRows % 8, Cache / 8], m![Cache % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tiles, PeQRows % 8, Cache / 4], m![Cache % 4]>()
        .vector_intra_slice_reduce::<Cache, m![Tiles, PeQRows % 8], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let m_vrf: PeStatVrf<Tiles, KvHeads, Groups, Chips> = device
        .sub
        .begin(m.view())
        .fetch::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .collect::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .to_vrf();
    let flat_w: PeWinFlat<Tiles, KvHeads, Groups, Chips> = device
        .main
        .begin(flat.view())
        .fetch::<m![Tiles, PeQRows % 8, Cache / 16], m![Cache % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tiles, PeQRows % 8, Cache / 8], m![Cache % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_split::<m![Tiles, PeQRows % 8, Cache / 4], m![Cache % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Tiles, PeQRows % 8, Cache / 8], m![Cache % 8]>()
        .vector_final()
        .cast::<bf16, m![Cache % 8 # 16]>()
        .commit_trim::<m![Cache % 8]>()
        .commit();
    drop(flat);
    drop(m_vrf);
    let l: PeStat<Tiles, KvHeads, Groups, Chips> = device
        .main
        .begin(flat_w.view())
        .fetch::<m![Tiles, PeQRows % 8, Cache / 16], m![Cache % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tiles, PeQRows % 8, Cache / 8], m![Cache % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tiles, PeQRows % 8, Cache / 4], m![Cache % 4]>()
        .vector_intra_slice_reduce::<Cache, m![Tiles, PeQRows % 8], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: `Cache == Panels4 * PanelKeys`.
    let weights: PeWinScores<Tiles, KvHeads, Groups, Chips> = unsafe { flat_w.reshape() };
    let o = weigh_window(device, weights, vals);
    PeState { o, m, l }
}

fn fold_window<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    win_scores: PeWinScores<Tiles, KvHeads, Groups, Chips>,
    vals: WinVals<KvHeads, Head, Chips>,
    state: PeState<Tiles, KvHeads, Groups, Head, Chips>,
) -> PeState<Tiles, KvHeads, Groups, Head, Chips> {
    let PeState {
        o: o_acc,
        m: m_acc,
        l: l_acc,
    } = state;
    // SAFETY: `Panels4 * PanelKeys == Cache (512)`.
    let flat: PeWinFlat<Tiles, KvHeads, Groups, Chips> = unsafe { win_scores.reshape() };
    let m_win: PeStat<Tiles, KvHeads, Groups, Chips> = device
        .main
        .begin(flat.view())
        .fetch::<m![Tiles, PeQRows % 8, Cache / 16], m![Cache % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tiles, PeQRows % 8, Cache / 8], m![Cache % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tiles, PeQRows % 8, Cache / 4], m![Cache % 4]>()
        .vector_intra_slice_reduce::<Cache, m![Tiles, PeQRows % 8], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let m_old_vrf: PeStatVrf<Tiles, KvHeads, Groups, Chips> = device
        .sub
        .begin(m_acc.view())
        .fetch::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .collect::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .to_vrf();
    let m_new: PeStat<Tiles, KvHeads, Groups, Chips> = device
        .main
        .begin(m_win.view())
        .fetch::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .collect::<m![Tiles, PeQRows % 8], m![1 # 8]>()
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
    let m_new_vrf: PeStatVrf<Tiles, KvHeads, Groups, Chips> = device
        .sub
        .begin(m_new.view())
        .fetch::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .collect::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .to_vrf();
    let alpha_vrf: PeStatVrf<Tiles, KvHeads, Groups, Chips> = device
        .main
        .begin(m_acc.view())
        .fetch::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .collect::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_new_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    drop(m_acc);
    let o_scaled: PeAcc<Tiles, KvHeads, Groups, Head, f32, Chips> = device
        .main
        .begin(o_acc.view())
        .fetch::<m![Tiles, PeQRows % 8, Head / 8], m![Head % 8]>()
        .collect::<m![Tiles, PeQRows % 8, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tiles, PeQRows % 8, Head / 8, Head % 8 / 4], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
        .vector_widen_concat::<m![Tiles, PeQRows % 8, Head / 8], m![Head % 8]>()
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    drop(o_acc);
    let l_scaled: PeStat<Tiles, KvHeads, Groups, Chips> = device
        .main
        .begin(l_acc.view())
        .fetch::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .collect::<m![Tiles, PeQRows % 8], m![1 # 8]>()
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
    let flat_w: PeWinFlat<Tiles, KvHeads, Groups, Chips> = device
        .main
        .begin(flat.view())
        .fetch::<m![Tiles, PeQRows % 8, Cache / 16], m![Cache % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tiles, PeQRows % 8, Cache / 8], m![Cache % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_split::<m![Tiles, PeQRows % 8, Cache / 4], m![Cache % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_new_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Tiles, PeQRows % 8, Cache / 8], m![Cache % 8]>()
        .vector_final()
        .cast::<bf16, m![Cache % 8 # 16]>()
        .commit_trim::<m![Cache % 8]>()
        .commit();
    drop(flat);
    drop(m_new_vrf);
    let l_win_vrf: PeStatVrf<Tiles, KvHeads, Groups, Chips> = device
        .main
        .begin(flat_w.view())
        .fetch::<m![Tiles, PeQRows % 8, Cache / 16], m![Cache % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tiles, PeQRows % 8, Cache / 8], m![Cache % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tiles, PeQRows % 8, Cache / 4], m![Cache % 4]>()
        .vector_intra_slice_reduce::<Cache, m![Tiles, PeQRows % 8], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    let l_next: PeStat<Tiles, KvHeads, Groups, Chips> = device
        .main
        .begin(l_scaled.view())
        .fetch::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .collect::<m![Tiles, PeQRows % 8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &l_win_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(l_scaled);
    drop(l_win_vrf);
    // SAFETY: `Cache == Panels4 * PanelKeys`.
    let weights: PeWinScores<Tiles, KvHeads, Groups, Chips> = unsafe { flat_w.reshape() };
    let pv = weigh_window(device, weights, vals);
    let o_next = add_acc(device, o_scaled, pv);
    PeState {
        o: o_next,
        m: m_new,
        l: l_next,
    }
}

fn seed_window_unmasked<
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    q_dm: &PeAcc<Tiles, KvHeads, Groups, Head, bf16, Chips>,
    keys: WinKeys<KvHeads, Head, Chips>,
    vals: WinVals<KvHeads, Head, Chips>,
    scale: f32,
) -> PeState<Tiles, KvHeads, Groups, Head, Chips> {
    let mut win_scores = PeWinScores::<Tiles, KvHeads, Groups, Chips>::new();
    for p in 0..Panels4::SIZE {
        let k_cur = fill_keys::<KvHeads, Groups, Head, Chips, _>(
            device,
            keys.view()
                .tile::<m![Panels4], 1, m![Panels4 = 1 # Panels4, PanelKeys % 2, Head]>(p),
        );
        score_unmasked_into(device, q_dm, &k_cur, scale, &mut win_scores, p);
        drop(k_cur);
    }
    drop(keys);
    seed_window(device, win_scores, vals)
}

fn fold_window_unmasked<
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    q_dm: &PeAcc<Tiles, KvHeads, Groups, Head, bf16, Chips>,
    keys: WinKeys<KvHeads, Head, Chips>,
    vals: WinVals<KvHeads, Head, Chips>,
    scale: f32,
    state: PeState<Tiles, KvHeads, Groups, Head, Chips>,
) -> PeState<Tiles, KvHeads, Groups, Head, Chips> {
    let mut win_scores = PeWinScores::<Tiles, KvHeads, Groups, Chips>::new();
    for p in 0..Panels4::SIZE {
        let k_cur = fill_keys::<KvHeads, Groups, Head, Chips, _>(
            device,
            keys.view()
                .tile::<m![Panels4], 1, m![Panels4 = 1 # Panels4, PanelKeys % 2, Head]>(p),
        );
        score_unmasked_into(device, q_dm, &k_cur, scale, &mut win_scores, p);
        drop(k_cur);
    }
    drop(keys);
    fold_window(device, win_scores, vals, state)
}

#[allow(clippy::too_many_arguments)]
fn seed_window_masked<
    Rows: AxisName,
    Chunks: AxisName,
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M,
>(
    device: &mut Device,
    q_dm: &PeAcc<Tiles, KvHeads, Groups, Head, bf16, Chips>,
    keys: WinKeys<KvHeads, Head, Chips>,
    vals: WinVals<KvHeads, Head, Chips>,
    bias: &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
    chunk: usize,
    at: usize,
    scale: f32,
) -> PeState<Tiles, KvHeads, Groups, Head, Chips> {
    let mut win_scores = PeWinScores::<Tiles, KvHeads, Groups, Chips>::new();
    for p in 0..Panels4::SIZE {
        let k_cur = fill_keys::<KvHeads, Groups, Head, Chips, _>(
            device,
            keys.view()
                .tile::<m![Panels4], 1, m![Panels4 = 1 # Panels4, PanelKeys % 2, Head]>(p),
        );
        let bias_dm = load_panel_bias::<Rows, Chunks, Tiles, KvHeads, Groups, Windows, Chips>(
            device, bias, chunk, at, p,
        );
        score_masked_into(device, q_dm, &k_cur, bias_dm, scale, &mut win_scores, p);
        drop(k_cur);
    }
    drop(keys);
    seed_window(device, win_scores, vals)
}

#[allow(clippy::too_many_arguments)]
fn fold_window_masked<
    Rows: AxisName,
    Chunks: AxisName,
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M,
>(
    device: &mut Device,
    q_dm: &PeAcc<Tiles, KvHeads, Groups, Head, bf16, Chips>,
    keys: WinKeys<KvHeads, Head, Chips>,
    vals: WinVals<KvHeads, Head, Chips>,
    bias: &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
    chunk: usize,
    at: usize,
    scale: f32,
    state: PeState<Tiles, KvHeads, Groups, Head, Chips>,
) -> PeState<Tiles, KvHeads, Groups, Head, Chips> {
    let mut win_scores = PeWinScores::<Tiles, KvHeads, Groups, Chips>::new();
    for p in 0..Panels4::SIZE {
        let k_cur = fill_keys::<KvHeads, Groups, Head, Chips, _>(
            device,
            keys.view()
                .tile::<m![Panels4], 1, m![Panels4 = 1 # Panels4, PanelKeys % 2, Head]>(p),
        );
        let bias_dm = load_panel_bias::<Rows, Chunks, Tiles, KvHeads, Groups, Windows, Chips>(
            device, bias, chunk, at, p,
        );
        score_masked_into(device, q_dm, &k_cur, bias_dm, scale, &mut win_scores, p);
        drop(k_cur);
    }
    drop(keys);
    fold_window(device, win_scores, vals, state)
}

pub(super) fn attend_flash_pe_dm128<
    Rows: AxisName,
    Chunks: AxisName,
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M,
    const SCALE: usize,
>(
    device: &mut Device,
    q_dm: PeAcc<Tiles, KvHeads, Groups, Head, bf16, Chips>,
    history: &Paged<'_, Rows, KvHeads, Head, Windows, Chips>,
    bias: &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
    rest: usize,
    mut on_tail: impl FnMut(&mut Device),
) -> PeAcc<Tiles, KvHeads, Groups, Head, bf16, Chips> {
    const {
        assert!(Rows::SIZE == Chunks::SIZE * Tiles::SIZE * PeQRows::SIZE);
        assert!(Chunks::SIZE == 8 && Tiles::SIZE == 1);
        assert!(KvHeads::SIZE == 8 && Groups::SIZE == 4 && Head::SIZE == 128);
        assert!(Cache::SIZE == Panels4::SIZE * PanelKeys::SIZE);
    }
    let scale: f32 = f32::from_bits(SCALE as u32);
    if rest == 0 {
        let mut len0: HbmTensor<i32, Chips, m![1]> = HbmTensor::new();
        history
            .lengths
            .view()
            .tile::<m![Windows], 1, m![Windows = 1 # Windows, Rows]>(0)
            .tile::<m![Rows], 1, m![Windows = 1 # Windows, Rows = 1 # Rows]>(0)
            .to_hbm_view(&mut device.tdma, len0.view_mut());
        let win0_blks = len0.extent::<m![33]>();
        if win0_blks <= KvBlks8::SIZE {
            // SAFETY: first 8 block entries of row 0 window 0 are contiguous in HBM.
            let entries: HbmTensor<i32, Chips, m![KvBlks8]> = unsafe {
                history
                    .table
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(0)
                    .tile::<m![Windows], 1, m![Rows = 1 # Rows, Windows = 1 # Windows, BlockIndex]>(
                        0,
                    )
                    .reshape::<Chips, m![Rows = 1 # Rows, Windows = 1 # Windows, Panels4, KvBlks8]>(
                    )
                    .tile::<m![Panels4], 1, m![
                        Rows = 1 # Rows,
                        Windows = 1 # Windows,
                        Panels4 = 1 # Panels4,
                        KvBlks8
                    ]>(0)
                    .alias()
            };
            let landed: DmTensor<
                bf16,
                Chips,
                PeCluster<KvHeads>,
                PeLanding<KvHeads>,
                m![Block, KeyValue, Head],
            > = history
                .blocks
                .tokens
                .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
                .by_byte_offsets(&entries)
                .to_dm(&mut device.tdma);
            // SAFETY: `KvBlks8 * Block == PanelKeys (128)`.
            let rows = unsafe {
                landed.view().reshape::<
                    Chips,
                    PeCluster<KvHeads>,
                    m![KvHeads % 4, PanelKeys / 16 # 64],
                    m![PanelKeys % 16, KeyValue, Head],
                >()
            };
            let mut k0: DmTensor<
                bf16,
                Chips,
                PeCluster<KvHeads>,
                KeyStage<KvHeads>,
                m![PanelKeys % 2, Head],
            > = DmTensor::new();
            let mut v0: DmTensor<
                bf16,
                Chips,
                PeCluster<KvHeads>,
                ValSlice<KvHeads, Head>,
                m![PanelKeys % 16, Head % 16],
            > = DmTensor::new();
            rows.clone()
                .tile::<m![KeyValue], 1, m![PanelKeys % 16, KeyValue = 1 # 2, Head]>(0)
                .to_dm_view(&mut device.tdma, k0.view_mut());
            rows.tile::<m![KeyValue], 1, m![PanelKeys % 16, KeyValue = 1 # 2, Head]>(1)
                .to_dm_view(&mut device.tdma, v0.view_mut());
            drop(landed);
            let bias_dm = load_panel_bias::<Rows, Chunks, Tiles, KvHeads, Groups, Windows, Chips>(
                device, bias, 0, 0, 0,
            );
            on_tail(device);
            let k_trf = fill_keys::<KvHeads, Groups, Head, Chips, _>(device, k0.view());
            drop(k0);
            let scores = score_masked(device, &q_dm, &k_trf, bias_dm, scale);
            drop(k_trf);
            drop(q_dm);
            let v_trf = fill_values::<KvHeads, Groups, Head, Chips, _>(device, v0.view());
            drop(v0);
            let state = seed_panel(device, scores, v_trf);
            finalize_pe_dm(device, state)
        } else {
            let (keys0, vals0) = gather_window(device, history, 0);
            let state =
                seed_window_masked::<Rows, Chunks, Tiles, KvHeads, Groups, Head, Windows, Chips>(
                    device, &q_dm, keys0, vals0, bias, 0, 0, scale,
                );
            drop(q_dm);
            on_tail(device);
            finalize_pe_dm(device, state)
        }
    } else {
        let (keys0, vals0) = gather_window(device, history, 0);
        let mut state =
            seed_window_masked::<Rows, Chunks, Tiles, KvHeads, Groups, Head, Windows, Chips>(
                device, &q_dm, keys0, vals0, bias, 0, 0, scale,
            );
        for step in 0..rest {
            let (keys_w, vals_w) = gather_window(device, history, step + 1);
            state = fold_window_masked::<Rows, Chunks, Tiles, KvHeads, Groups, Head, Windows, Chips>(
                device,
                &q_dm,
                keys_w,
                vals_w,
                bias,
                0,
                step + 1,
                scale,
                state,
            );
        }
        drop(q_dm);
        on_tail(device);
        finalize_pe_dm(device, state)
    }
}

pub(super) fn attend_flash_pe<
    Rows: AxisName,
    Chunks: AxisName,
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M,
    const ACTIVE_CHUNKS: usize,
    const REDUCE2: usize,
    const REDUCE4: usize,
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
        assert!(Rows::SIZE == Chunks::SIZE * Tiles::SIZE * PeQRows::SIZE);
        assert!(ACTIVE_CHUNKS >= 1 && ACTIVE_CHUNKS <= Chunks::SIZE);
        assert!(KvHeads::SIZE == 8);
        assert!(Groups::SIZE == 4);
        assert!(Head::SIZE == 128);
        assert!(Cache::SIZE == Panels4::SIZE * PanelKeys::SIZE);
    }

    let scale: f32 = f32::from_bits(SCALE as u32);

    let load_q =
        |device: &mut Device, chunk: usize| -> PeAcc<Tiles, KvHeads, Groups, Head, bf16, Chips> {
            // SAFETY: `Rows == Chunks * Tiles * PeQRows`, preserving row-major head order.
            unsafe {
                query.clone().reshape::<Chips, m![
                    Chunks,
                    Tiles,
                    PeQRows / 8,
                    PeQRows % 8,
                    KvHeads,
                    Groups,
                    Head
                ]>()
            }
            .tile::<m![Chunks], 1, m![
                Chunks = 1 # Chunks,
                Tiles,
                PeQRows / 8,
                PeQRows % 8,
                KvHeads,
                Groups,
                Head
            ]>(chunk)
            .to_dm(&mut device.tdma)
        };

    if rest == 0 {
        if const { Chunks::SIZE == 8 && ACTIVE_CHUNKS == 1 && Tiles::SIZE == 1 } {
            let mut len0: HbmTensor<i32, Chips, m![1]> = HbmTensor::new();
            history
                .lengths
                .view()
                .tile::<m![Windows], 1, m![Windows = 1 # Windows, Rows]>(0)
                .tile::<m![Rows], 1, m![Windows = 1 # Windows, Rows = 1 # Rows]>(0)
                .to_hbm_view(&mut device.tdma, len0.view_mut());
            let win0_blks = len0.extent::<m![33]>();
            let q_dm = load_q(device, 0);
            if win0_blks <= KvBlks8::SIZE {
                // SAFETY: first 8 block entries of row 0 window 0 are contiguous in HBM.
                let entries: HbmTensor<i32, Chips, m![KvBlks8]> = unsafe {
                    history
                        .table
                        .view()
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(0)
                        .tile::<m![Windows], 1, m![Rows = 1 # Rows, Windows = 1 # Windows, BlockIndex]>(0)
                        .reshape::<Chips, m![Rows = 1 # Rows, Windows = 1 # Windows, Panels4, KvBlks8]>()
                        .tile::<m![Panels4], 1, m![
                            Rows = 1 # Rows,
                            Windows = 1 # Windows,
                            Panels4 = 1 # Panels4,
                            KvBlks8
                        ]>(0)
                        .alias()
                };
                let landed: DmTensor<
                    bf16,
                    Chips,
                    PeCluster<KvHeads>,
                    PeLanding<KvHeads>,
                    m![Block, KeyValue, Head],
                > = history
                    .blocks
                    .tokens
                    .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
                    .by_byte_offsets(&entries)
                    .to_dm(&mut device.tdma);
                // SAFETY: `KvBlks8 * Block == PanelKeys (128)`.
                let rows = unsafe {
                    landed.view().reshape::<
                        Chips,
                        PeCluster<KvHeads>,
                        m![KvHeads % 4, PanelKeys / 16 # 64],
                        m![PanelKeys % 16, KeyValue, Head],
                    >()
                };
                let mut k0: DmTensor<
                    bf16,
                    Chips,
                    PeCluster<KvHeads>,
                    KeyStage<KvHeads>,
                    m![PanelKeys % 2, Head],
                > = DmTensor::new();
                let mut v0: DmTensor<
                    bf16,
                    Chips,
                    PeCluster<KvHeads>,
                    ValSlice<KvHeads, Head>,
                    m![PanelKeys % 16, Head % 16],
                > = DmTensor::new();
                rows.clone()
                    .tile::<m![KeyValue], 1, m![PanelKeys % 16, KeyValue = 1 # 2, Head]>(0)
                    .to_dm_view(&mut device.tdma, k0.view_mut());
                rows.tile::<m![KeyValue], 1, m![PanelKeys % 16, KeyValue = 1 # 2, Head]>(1)
                    .to_dm_view(&mut device.tdma, v0.view_mut());
                drop(landed);
                let bias_dm = load_panel_bias::<Rows, Chunks, Tiles, KvHeads, Groups, Windows, Chips>(
                    device, bias, 0, 0, 0,
                );
                let k_trf = fill_keys::<KvHeads, Groups, Head, Chips, _>(device, k0.view());
                drop(k0);
                let scores = score_masked(device, &q_dm, &k_trf, bias_dm, scale);
                drop(k_trf);
                drop(q_dm);
                let v_trf = fill_values::<KvHeads, Groups, Head, Chips, _>(device, v0.view());
                drop(v0);
                let state = seed_panel(device, scores, v_trf);
                finish_chunk::<Rows, Chunks, Tiles, KvHeads, Groups, Head, Chips>(
                    device, state, 0, out,
                );
            } else {
                let (keys0, vals0) = gather_window(device, history, 0);
                let state = seed_window_masked::<
                    Rows,
                    Chunks,
                    Tiles,
                    KvHeads,
                    Groups,
                    Head,
                    Windows,
                    Chips,
                >(device, &q_dm, keys0, vals0, bias, 0, 0, scale);
                drop(q_dm);
                finish_chunk::<Rows, Chunks, Tiles, KvHeads, Groups, Head, Chips>(
                    device, state, 0, out,
                );
            }
        } else {
            for chunk in 0..ACTIVE_CHUNKS {
                let q_dm = load_q(device, chunk);
                let (keys0, vals0) = gather_window(device, history, 0);
                let state = seed_window_masked::<
                    Rows,
                    Chunks,
                    Tiles,
                    KvHeads,
                    Groups,
                    Head,
                    Windows,
                    Chips,
                >(device, &q_dm, keys0, vals0, bias, chunk, 0, scale);
                drop(q_dm);
                finish_chunk::<Rows, Chunks, Tiles, KvHeads, Groups, Head, Chips>(
                    device, state, chunk, out,
                );
            }
        }
    } else if const { Chunks::SIZE == 2 && ACTIVE_CHUNKS == 2 } && rest == 1 {
        let flags =
            classify_all_chunks_win::<Rows, Chunks, Windows, Chips, 2, REDUCE2>(device, bias);
        for chunk in 0..ACTIVE_CHUNKS {
            let m0_cls = read_chunk_win_flag::<Chunks, Chips, 2>(device, &flags, chunk, 0);
            let m1_cls = read_chunk_win_flag::<Chunks, Chips, 2>(device, &flags, chunk, 1);
            let q_dm = load_q(device, chunk);
            let (keys0, vals0) = gather_window(device, history, 0);
            let mut state = if m0_cls == 2 {
                seed_window_unmasked(device, &q_dm, keys0, vals0, scale)
            } else {
                seed_window_masked::<Rows, Chunks, Tiles, KvHeads, Groups, Head, Windows, Chips>(
                    device, &q_dm, keys0, vals0, bias, chunk, 0, scale,
                )
            };
            if m1_cls != 0 {
                let (keys1, vals1) = gather_window(device, history, 1);
                state = fold_window_masked::<
                    Rows,
                    Chunks,
                    Tiles,
                    KvHeads,
                    Groups,
                    Head,
                    Windows,
                    Chips,
                >(device, &q_dm, keys1, vals1, bias, chunk, 1, scale, state);
            }
            drop(q_dm);
            finish_chunk::<Rows, Chunks, Tiles, KvHeads, Groups, Head, Chips>(
                device, state, chunk, out,
            );
        }
    } else if const { Chunks::SIZE == 2 && ACTIVE_CHUNKS == 2 } && rest == 3 {
        let flags =
            classify_all_chunks_win::<Rows, Chunks, Windows, Chips, 4, REDUCE4>(device, bias);
        for chunk in 0..ACTIVE_CHUNKS {
            let m0_cls = read_chunk_win_flag::<Chunks, Chips, 4>(device, &flags, chunk, 0);
            let m1_cls = read_chunk_win_flag::<Chunks, Chips, 4>(device, &flags, chunk, 1);
            let m2_cls = read_chunk_win_flag::<Chunks, Chips, 4>(device, &flags, chunk, 2);
            let m3_cls = read_chunk_win_flag::<Chunks, Chips, 4>(device, &flags, chunk, 3);
            let q_dm = load_q(device, chunk);
            let (keys0, vals0) = gather_window(device, history, 0);
            let mut state = if m0_cls == 2 {
                seed_window_unmasked(device, &q_dm, keys0, vals0, scale)
            } else {
                seed_window_masked::<Rows, Chunks, Tiles, KvHeads, Groups, Head, Windows, Chips>(
                    device, &q_dm, keys0, vals0, bias, chunk, 0, scale,
                )
            };
            let (keys1, vals1) = gather_window(device, history, 1);
            state = if m1_cls == 2 {
                fold_window_unmasked(device, &q_dm, keys1, vals1, scale, state)
            } else {
                fold_window_masked::<Rows, Chunks, Tiles, KvHeads, Groups, Head, Windows, Chips>(
                    device, &q_dm, keys1, vals1, bias, chunk, 1, scale, state,
                )
            };
            if m2_cls != 0 {
                let (keys2, vals2) = gather_window(device, history, 2);
                state = if m2_cls == 2 {
                    fold_window_unmasked(device, &q_dm, keys2, vals2, scale, state)
                } else {
                    fold_window_masked::<Rows, Chunks, Tiles, KvHeads, Groups, Head, Windows, Chips>(
                        device, &q_dm, keys2, vals2, bias, chunk, 2, scale, state,
                    )
                };
            }
            if m3_cls != 0 {
                let (keys3, vals3) = gather_window(device, history, 3);
                state = fold_window_masked::<
                    Rows,
                    Chunks,
                    Tiles,
                    KvHeads,
                    Groups,
                    Head,
                    Windows,
                    Chips,
                >(device, &q_dm, keys3, vals3, bias, chunk, 3, scale, state);
            }
            drop(q_dm);
            finish_chunk::<Rows, Chunks, Tiles, KvHeads, Groups, Head, Chips>(
                device, state, chunk, out,
            );
        }
    } else {
        for chunk in 0..ACTIVE_CHUNKS {
            let q_dm = load_q(device, chunk);
            let (keys0, vals0) = gather_window(device, history, 0);
            let mut state =
                seed_window_masked::<Rows, Chunks, Tiles, KvHeads, Groups, Head, Windows, Chips>(
                    device, &q_dm, keys0, vals0, bias, chunk, 0, scale,
                );
            for step in 0..rest {
                let (keys_w, vals_w) = gather_window(device, history, step + 1);
                state = fold_window_masked::<
                    Rows,
                    Chunks,
                    Tiles,
                    KvHeads,
                    Groups,
                    Head,
                    Windows,
                    Chips,
                >(
                    device,
                    &q_dm,
                    keys_w,
                    vals_w,
                    bias,
                    chunk,
                    step + 1,
                    scale,
                    state,
                );
            }
            drop(q_dm);
            finish_chunk::<Rows, Chunks, Tiles, KvHeads, Groups, Head, Chips>(
                device, state, chunk, out,
            );
        }
    }
}
