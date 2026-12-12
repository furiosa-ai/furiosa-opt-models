//! Wide 1024-row (`Tiles = 8`) zero-shard intra-PE FlashAttention for prefill (`P1024`, `P1024+1K`).
//! Runs unified `Tiles8` QK, softmax, and 2-row-packet `Dims32` PV across all 1024 rows on shared
//! windows (zero duplicate K/V broadcasts, zero per-panel `add_acc` partials) with lightweight
//! in-place causal masking on diagonal halves.

use furiosa_opt_std::prelude::*;

use super::{Cache, KeyValue, Paged};
use crate::ops::index::table::BlockIndex;
use crate::ops::vector::Zip;
use crate::tensor::cache::Block;

axes![
    PeQRows = 128,
    PanelKeys = 128,
    Panels4 = 4,
    KvBlks8 = 8,
    Tiles8 = 8,
    Tiles4 = 4,
    Halves2 = 2,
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
type ValDimsSlice<KvHeads, Head> = m![KvHeads % 4, Head % 32 / 16, Panels4, PanelKeys / 16];
type PeLanding<KvHeads> = m![KvHeads % 4, KvBlks8 # 64];

type PeAcc<Tiles, KvHeads, Groups, Head, D, Chips> =
    DmTensor<D, Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, m![Tiles, PeQRows % 8, Head]>;
type PeAccF32<Tiles, KvHeads, Groups, Head, Chips> = DmTensor<
    f32,
    Chips,
    PeCluster<KvHeads>,
    PeSlice<KvHeads, Groups>,
    m![
        Tiles,
        PeQRows % 8 / 2,
        Head / 32,
        Head % 32 / 8,
        PeQRows % 2,
        Head % 8
    ],
>;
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
type PeDimsTrf<KvHeads, Groups, Head, Chips> = TrfTensor<
    bf16,
    Chips,
    PeCluster<KvHeads>,
    PeSlice<KvHeads, Groups>,
    m![Head % 8],
    m![
        Head % 16 / 8,
        Head % 32 / 16,
        Panels4,
        PanelKeys / 16,
        PanelKeys % 16
    ],
>;
type WinKeys<KvHeads, Head, Chips> =
    DmTensor<bf16, Chips, PeCluster<KvHeads>, KeyStage<KvHeads>, m![Panels4, PanelKeys % 2, Head]>;
type SwitchedWinKeys<KvHeads, Head, Chips> = DmTensor<
    bf16,
    Chips,
    PeCluster<KvHeads>,
    SwitchedKeys<KvHeads, Head>,
    m![Panels4, PanelKeys % 8, Head % 32],
>;
type WinValsDims<KvHeads, Head, Chips> = DmTensor<
    bf16,
    Chips,
    PeCluster<KvHeads>,
    ValDimsSlice<KvHeads, Head>,
    m![Head / 32, PanelKeys % 16, Head % 16],
>;
type TransposedValsDims<KvHeads, Head, Chips> = DmTensor<
    bf16,
    Chips,
    PeCluster<KvHeads>,
    ValDimsSlice<KvHeads, Head>,
    m![Head / 32, Head % 16, PanelKeys % 16],
>;
type DiagBias<KvHeads, Groups, Chips> =
    DmTensor<f32, Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, m![PeQRows % 8, PanelKeys]>;

fn gather_window<Rows: AxisName, KvHeads: AxisName, Head: AxisName, Windows: AxisName, Chips: M>(
    device: &mut Device,
    history: &Paged<'_, Rows, KvHeads, Head, Windows, Chips>,
    at: usize,
) -> (
    WinKeys<KvHeads, Head, Chips>,
    WinValsDims<KvHeads, Head, Chips>,
) {
    // SAFETY: row 0's 32 block offsets for window `at` split cleanly into 4 x 8 blocks.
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
    // SAFETY: `KvBlks8 * Block == PanelKeys (128)`.
    let rows = unsafe {
        landed.view().reshape::<
            Chips,
            PeCluster<KvHeads>,
            m![KvHeads % 4, PanelKeys / 16 # 64],
            m![Panels4, PanelKeys % 16, KeyValue, Head],
        >()
    };
    let mut keys = WinKeys::<KvHeads, Head, Chips>::new();
    let mut vals = WinValsDims::<KvHeads, Head, Chips>::new();
    rows.clone()
        .tile::<m![KeyValue], 1, m![Panels4, PanelKeys % 16, KeyValue = 1 # 2, Head]>(0)
        .to_dm_view(&mut device.tdma, keys.view_mut());
    rows.tile::<m![KeyValue], 1, m![Panels4, PanelKeys % 16, KeyValue = 1 # 2, Head]>(1)
        .to_dm_view(&mut device.tdma, vals.view_mut());
    drop(landed);
    (keys, vals)
}

fn prepare_keys<KvHeads: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    keys: WinKeys<KvHeads, Head, Chips>,
) -> SwitchedWinKeys<KvHeads, Head, Chips> {
    let out = device
        .main
        .begin(keys.view())
        .fetch::<m![Panels4, PanelKeys % 2, Head / 16], m![Head % 16]>()
        .switch::<SwitchedKeys<KvHeads, Head>, m![
            Panels4,
            PanelKeys % 2,
            Head % 32 / 16,
            PanelKeys / 2 % 4
        ]>(SwitchConfig::InterTranspose {
            slice1: 4,
            slice0: 1,
            time0: 2,
        })
        .collect::<m![Panels4, PanelKeys % 2, Head % 32 / 16, PanelKeys / 2 % 4], m![Head % 16]>()
        .commit_trim::<m![Head % 16]>()
        .commit();
    drop(keys);
    out
}

fn broadcast_key_panel<KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    switched: &SwitchedWinKeys<KvHeads, Head, Chips>,
    panel: usize,
) -> PeKeysTrf<KvHeads, Groups, Head, Chips> {
    device
        .sub
        .begin(
            switched
                .view()
                .tile::<m![Panels4], 1, m![Panels4 = 1 # Panels4, PanelKeys % 8, Head % 32]>(panel),
        )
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

fn prepare_vals_dims<KvHeads: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    vals: WinValsDims<KvHeads, Head, Chips>,
) -> TransposedValsDims<KvHeads, Head, Chips> {
    let out = device
        .main
        .begin(vals.view())
        .fetch::<m![Head / 32, PanelKeys % 16], m![Head % 16]>()
        .collect::<m![Head / 32, PanelKeys % 16], m![Head % 16]>()
        .transpose::<m![Head / 32, PanelKeys % 16 / 4, Head % 16], m![PanelKeys % 4 # 16]>()
        .commit_trim::<m![PanelKeys % 4]>()
        .commit();
    drop(vals);
    out
}

fn broadcast_val_dims<KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    val_t: &TransposedValsDims<KvHeads, Head, Chips>,
    d: usize,
) -> PeDimsTrf<KvHeads, Groups, Head, Chips> {
    device
        .sub
        .begin(
            val_t
                .view()
                .tile::<m![Head / 32], 1, m![Head / 32 = 1 # 4, Head % 16, PanelKeys % 16]>(d),
        )
        .fetch::<m![Head % 8, Head % 16 / 8], m![PanelKeys % 16]>()
        .switch::<PeSlice<KvHeads, Groups>, m![
            Head % 8,
            Head % 16 / 8,
            Head % 32 / 16,
            Panels4,
            PanelKeys / 16
        ]>(SwitchConfig::Broadcast01 {
            slice1: 8,
            slice0: 8,
            time0: 1,
        })
        .collect::<m![
            Head % 8,
            Head % 16 / 8,
            Head % 32 / 16,
            Panels4,
            PanelKeys / 16
        ], m![PanelKeys % 16]>()
        .to_trf()
}

fn weigh_dims_tile<
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    weights: &PeWinScores<Tiles, KvHeads, Groups, Chips>,
    v_trf: &PeDimsTrf<KvHeads, Groups, Head, Chips>,
    out: &mut PeAccF32<Tiles, KvHeads, Groups, Head, Chips>,
    d: usize,
) {
    device
        .main
        .begin(weights.view())
        .fetch::<m![Tiles, PeQRows % 8 / 2, Panels4, PanelKeys / 16], m![
            PeQRows % 2,
            PanelKeys % 16
        ]>()
        .collect::<m![Tiles, PeQRows % 8 / 2, Panels4, PanelKeys / 16, PeQRows % 2], m![
            PanelKeys % 16
        ]>()
        .contract_outer::<
            m![Tiles, PeQRows % 8 / 2, Panels4, PanelKeys / 16, Head % 32 / 16, Head % 16 / 8],
            m![PeQRows % 2, PanelKeys % 16],
            _,
            _,
            _,
        >(v_trf)
        .contract_packet::<m![PeQRows % 2]>()
        .contract_time::<m![Tiles, PeQRows % 8 / 2, Head % 32 / 16, Head % 16 / 8]>()
        .contract_lane::<
            m![Tiles, PeQRows % 8 / 2, Head % 32 / 16, Head % 16 / 8, PeQRows % 2],
            m![Head % 8],
        >(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit_view(out.view_mut().tile::<m![Head / 32], 1, m![
            Tiles,
            PeQRows % 8 / 2,
            Head / 32 = 1 #{!} 4,
            Head % 32 / 8,
            PeQRows % 2,
            Head % 8
        ]>(d));
}

fn weigh_window_dims<
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
>(
    device: &mut Device,
    weights: PeWinScores<Tiles, KvHeads, Groups, Chips>,
    val_t: &TransposedValsDims<KvHeads, Head, Chips>,
) -> PeAccF32<Tiles, KvHeads, Groups, Head, Chips> {
    let mut out = PeAccF32::<Tiles, KvHeads, Groups, Head, Chips>::new();
    let v0 = broadcast_val_dims::<KvHeads, Groups, Head, Chips>(device, val_t, 0);
    let v1 = broadcast_val_dims::<KvHeads, Groups, Head, Chips>(device, val_t, 1);
    weigh_dims_tile(device, &weights, &v0, &mut out, 0);
    drop(v0);
    let v2 = broadcast_val_dims::<KvHeads, Groups, Head, Chips>(device, val_t, 2);
    weigh_dims_tile(device, &weights, &v1, &mut out, 1);
    drop(v1);
    let v3 = broadcast_val_dims::<KvHeads, Groups, Head, Chips>(device, val_t, 3);
    weigh_dims_tile(device, &weights, &v2, &mut out, 2);
    drop(v2);
    weigh_dims_tile(device, &weights, &v3, &mut out, 3);
    drop(v3);
    drop(weights);
    out
}

fn load_diag_bias<
    Rows: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Windows: AxisName,
    Chips: M,
>(
    device: &mut Device,
    bias: &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
    win: usize,
) -> DiagBias<KvHeads, Groups, Chips> {
    let mut bcast: DmTensor<f32, Chips, m![2], m![4, 4, PeQRows / 8], m![PeQRows % 8, PanelKeys]> =
        DmTensor::new();
    // SAFETY: tile 0 x panel 0 of causal window `win` holds the 128x128 diagonal causal mask.
    unsafe {
        bias.view().reshape::<Chips, m![
            Tiles8,
            PeQRows / 8,
            PeQRows % 8,
            Windows,
            Panels4,
            PanelKeys
        ]>()
    }
    .tile::<m![Tiles8], 1, m![
        Tiles8 = 1 # Tiles8,
        PeQRows / 8,
        PeQRows % 8,
        Windows,
        Panels4,
        PanelKeys
    ]>(0)
    .tile::<m![Windows], 1, m![
        Tiles8 = 1 # Tiles8,
        PeQRows / 8,
        PeQRows % 8,
        Windows = 1 # Windows,
        Panels4,
        PanelKeys
    ]>(win)
    .tile::<m![Panels4], 1, m![
        Tiles8 = 1 # Tiles8,
        PeQRows / 8,
        PeQRows % 8,
        Windows = 1 # Windows,
        Panels4 = 1 # Panels4,
        PanelKeys
    ]>(0)
    .to_dm_view(&mut device.tdma, bcast.view_mut());
    // SAFETY: broadcast `(2, 4, 4)` matches `(KvHeads/4, KvHeads%4, Groups)`.
    unsafe { bcast.reshape() }
}

fn score_unmasked_view<
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
    Qe: M,
>(
    device: &mut Device,
    q_view: DmTensorView<'_, bf16, Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, Qe>,
    k_trf: &PeKeysTrf<KvHeads, Groups, Head, Chips>,
    scale: f32,
    out: &mut PeWinScores<Tiles, KvHeads, Groups, Chips>,
    panel: usize,
) {
    device
        .main
        .begin(q_view)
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

fn score_unmasked_pingpong<
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
    Qe: M,
>(
    device: &mut Device,
    q_view: DmTensorView<'_, bf16, Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, Qe>,
    keys: WinKeys<KvHeads, Head, Chips>,
    scale: f32,
) -> PeWinScores<Tiles, KvHeads, Groups, Chips> {
    let switched = prepare_keys(device, keys);
    let mut win_scores = PeWinScores::<Tiles, KvHeads, Groups, Chips>::new();
    let k0 = broadcast_key_panel::<KvHeads, Groups, Head, Chips>(device, &switched, 0);
    let k1 = broadcast_key_panel::<KvHeads, Groups, Head, Chips>(device, &switched, 1);
    score_unmasked_view(device, q_view.clone(), &k0, scale, &mut win_scores, 0);
    drop(k0);
    let k2 = broadcast_key_panel::<KvHeads, Groups, Head, Chips>(device, &switched, 2);
    score_unmasked_view(device, q_view.clone(), &k1, scale, &mut win_scores, 1);
    drop(k1);
    let k3 = broadcast_key_panel::<KvHeads, Groups, Head, Chips>(device, &switched, 3);
    score_unmasked_view(device, q_view.clone(), &k2, scale, &mut win_scores, 2);
    drop(k2);
    score_unmasked_view(device, q_view, &k3, scale, &mut win_scores, 3);
    drop(k3);
    drop(switched);
    win_scores
}

fn score_single_tile<
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
    Qe: M,
>(
    device: &mut Device,
    q_tile: DmTensorView<'_, bf16, Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, Qe>,
    k_trf: &PeKeysTrf<KvHeads, Groups, Head, Chips>,
    scale: f32,
    diag_vrf: Option<
        &VrfTensor<
            f32,
            Chips,
            PeCluster<KvHeads>,
            PeSlice<KvHeads, Groups>,
            m![PeQRows % 8, PanelKeys],
        >,
    >,
    out: &mut PeWinScores<Tiles, KvHeads, Groups, Chips>,
    t: usize,
    p: usize,
) {
    let dst = out
        .view_mut()
        .tile::<m![Tiles], 1, m![Tiles = 1 #{!} Tiles, PeQRows % 8, Panels4, PanelKeys]>(t)
        .tile::<m![Panels4], 1, m![
            Tiles = 1 #{!} Tiles,
            PeQRows % 8,
            Panels4 = 1 #{!} Panels4,
            PanelKeys
        ]>(p);
    let base = device
        .main
        .begin(q_tile)
        .fetch::<m![PeQRows % 8 / 2, PanelKeys / 8 % 8, Head / 16], m![PeQRows % 2, Head % 16]>()
        .collect::<m![PeQRows % 8 / 2, PanelKeys / 8 % 8, Head / 16, PeQRows % 2], m![Head % 16]>()
        .contract_outer::<m![
            PeQRows % 8 / 2,
            PanelKeys / 8 % 8,
            Head / 16,
            PanelKeys / 64
        ], m![PeQRows % 2, Head % 16], _, _, _>(k_trf)
        .contract_packet::<m![PeQRows % 2]>()
        .contract_time::<m![PeQRows % 8 / 2, PanelKeys / 8 % 8, PanelKeys / 64]>()
        .contract_lane::<m![
            PeQRows % 8 / 2,
            PanelKeys / 8 % 8,
            PanelKeys / 64,
            PeQRows % 2
        ], m![PanelKeys % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_scale(scale);
    if let Some(bias) = diag_vrf {
        base.vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, bias)
            .vector_final()
            .cast::<bf16, m![PanelKeys % 8 # 16]>()
            .commit_trim::<m![PanelKeys % 8]>()
            .commit_view(dst);
    } else {
        base.vector_final()
            .cast::<bf16, m![PanelKeys % 8 # 16]>()
            .commit_trim::<m![PanelKeys % 8]>()
            .commit_view(dst);
    }
}

fn fill_neginf_tile<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName, Chips: M>(
    device: &mut Device,
    diag_dm: &DiagBias<KvHeads, Groups, Chips>,
    scores: &mut PeWinScores<Tiles, KvHeads, Groups, Chips>,
    t: usize,
    p: usize,
) {
    device
        .main
        .begin(diag_dm.view())
        .fetch::<m![PeQRows % 8, PanelKeys / 8], m![PanelKeys % 8]>()
        .collect::<m![PeQRows % 8, PanelKeys / 8], m![PanelKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Min, f32::NEG_INFINITY)
        .vector_final()
        .cast::<bf16, m![PanelKeys % 8 # 16]>()
        .commit_trim::<m![PanelKeys % 8]>()
        .commit_view(
            scores
                .view_mut()
                .tile::<m![Tiles], 1, m![Tiles = 1 #{!} Tiles, PeQRows % 8, Panels4, PanelKeys]>(t)
                .tile::<m![Panels4], 1, m![
                    Tiles = 1 #{!} Tiles,
                    PeQRows % 8,
                    Panels4 = 1 #{!} Panels4,
                    PanelKeys
                ]>(p),
        );
}

fn score_causal_pingpong_8<KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    q_all8: &PeAcc<Tiles8, KvHeads, Groups, Head, bf16, Chips>,
    keys: WinKeys<KvHeads, Head, Chips>,
    diag_dm: &DiagBias<KvHeads, Groups, Chips>,
    scale: f32,
) -> PeWinScores<Tiles8, KvHeads, Groups, Chips> {
    let switched = prepare_keys(device, keys);
    let diag_vrf: VrfTensor<
        f32,
        Chips,
        PeCluster<KvHeads>,
        PeSlice<KvHeads, Groups>,
        m![PeQRows % 8, PanelKeys],
    > = device
        .sub
        .begin(diag_dm.view())
        .fetch::<m![PeQRows % 8, PanelKeys / 8], m![PanelKeys % 8]>()
        .collect::<m![PeQRows % 8, PanelKeys / 8], m![PanelKeys % 8]>()
        .to_vrf();
    let mut win_scores = PeWinScores::<Tiles8, KvHeads, Groups, Chips>::new();
    let q_t = |t: usize| {
        q_all8
            .view()
            .tile::<m![Tiles8], 1, m![Tiles8 = 1 # Tiles8, PeQRows % 8, Head]>(t)
    };
    // SAFETY: `Tiles8 == Halves2 * Tiles4`.
    let q_h1 = unsafe {
        q_all8
            .view()
            .reshape::<Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, m![Halves2, Tiles4, PeQRows % 8, Head]>()
    }
    .tile::<m![Halves2], 1, m![Halves2 = 1 # Halves2, Tiles4, PeQRows % 8, Head]>(1);
    let run_h1 = |device: &mut Device,
                  k_trf: &PeKeysTrf<KvHeads, Groups, Head, Chips>,
                  out: &mut PeWinScores<Tiles8, KvHeads, Groups, Chips>,
                  p: usize| {
        // SAFETY: `Tiles8 == Halves2 * Tiles4`.
        let dst = unsafe {
            out.view_mut().reshape::<
                Chips,
                PeCluster<KvHeads>,
                PeSlice<KvHeads, Groups>,
                m![Halves2, Tiles4, PeQRows % 8, Panels4, PanelKeys],
            >()
        }
        .tile::<m![Halves2], 1, m![Halves2 = 1 #{!} Halves2, Tiles4, PeQRows % 8, Panels4, PanelKeys]>(1)
        .tile::<m![Panels4], 1, m![
            Halves2 = 1 #{!} Halves2,
            Tiles4,
            PeQRows % 8,
            Panels4 = 1 #{!} Panels4,
            PanelKeys
        ]>(p);
        device
            .main
            .begin(q_h1.clone())
            .fetch::<m![Tiles4, PeQRows % 8 / 2, PanelKeys / 8 % 8, Head / 16], m![
                PeQRows % 2,
                Head % 16
            ]>()
            .collect::<m![Tiles4, PeQRows % 8 / 2, PanelKeys / 8 % 8, Head / 16, PeQRows % 2], m![
                Head % 16
            ]>()
            .contract_outer::<
                m![Tiles4, PeQRows % 8 / 2, PanelKeys / 8 % 8, Head / 16, PanelKeys / 64],
                m![PeQRows % 2, Head % 16],
                _,
                _,
                _,
            >(k_trf)
            .contract_packet::<m![PeQRows % 2]>()
            .contract_time::<m![Tiles4, PeQRows % 8 / 2, PanelKeys / 8 % 8, PanelKeys / 64]>()
            .contract_lane::<
                m![Tiles4, PeQRows % 8 / 2, PanelKeys / 8 % 8, PanelKeys / 64, PeQRows % 2],
                m![PanelKeys % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_scale(scale)
            .vector_final()
            .cast::<bf16, m![PanelKeys % 8 # 16]>()
            .commit_trim::<m![PanelKeys % 8]>()
            .commit_view(dst);
    };

    let k0 = broadcast_key_panel::<KvHeads, Groups, Head, Chips>(device, &switched, 0);
    let k1 = broadcast_key_panel::<KvHeads, Groups, Head, Chips>(device, &switched, 1);
    score_single_tile(
        device,
        q_t(0),
        &k0,
        scale,
        Some(&diag_vrf),
        &mut win_scores,
        0,
        0,
    );
    score_single_tile(device, q_t(1), &k0, scale, None, &mut win_scores, 1, 0);
    score_single_tile(device, q_t(2), &k0, scale, None, &mut win_scores, 2, 0);
    score_single_tile(device, q_t(3), &k0, scale, None, &mut win_scores, 3, 0);
    run_h1(device, &k0, &mut win_scores, 0);
    drop(k0);

    let k2 = broadcast_key_panel::<KvHeads, Groups, Head, Chips>(device, &switched, 2);
    fill_neginf_tile(device, diag_dm, &mut win_scores, 0, 1);
    score_single_tile(
        device,
        q_t(1),
        &k1,
        scale,
        Some(&diag_vrf),
        &mut win_scores,
        1,
        1,
    );
    score_single_tile(device, q_t(2), &k1, scale, None, &mut win_scores, 2, 1);
    score_single_tile(device, q_t(3), &k1, scale, None, &mut win_scores, 3, 1);
    run_h1(device, &k1, &mut win_scores, 1);
    drop(k1);

    let k3 = broadcast_key_panel::<KvHeads, Groups, Head, Chips>(device, &switched, 3);
    fill_neginf_tile(device, diag_dm, &mut win_scores, 0, 2);
    fill_neginf_tile(device, diag_dm, &mut win_scores, 1, 2);
    score_single_tile(
        device,
        q_t(2),
        &k2,
        scale,
        Some(&diag_vrf),
        &mut win_scores,
        2,
        2,
    );
    score_single_tile(device, q_t(3), &k2, scale, None, &mut win_scores, 3, 2);
    run_h1(device, &k2, &mut win_scores, 2);
    drop(k2);

    fill_neginf_tile(device, diag_dm, &mut win_scores, 0, 3);
    fill_neginf_tile(device, diag_dm, &mut win_scores, 1, 3);
    fill_neginf_tile(device, diag_dm, &mut win_scores, 2, 3);
    score_single_tile(
        device,
        q_t(3),
        &k3,
        scale,
        Some(&diag_vrf),
        &mut win_scores,
        3,
        3,
    );
    run_h1(device, &k3, &mut win_scores, 3);
    drop(k3);
    drop(diag_vrf);
    drop(switched);
    win_scores
}

fn score_causal_pingpong_4<KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    q_all8: &PeAcc<Tiles8, KvHeads, Groups, Head, bf16, Chips>,
    keys: WinKeys<KvHeads, Head, Chips>,
    diag_dm: &DiagBias<KvHeads, Groups, Chips>,
    scale: f32,
) -> PeWinScores<Tiles4, KvHeads, Groups, Chips> {
    let switched = prepare_keys(device, keys);
    let diag_vrf: VrfTensor<
        f32,
        Chips,
        PeCluster<KvHeads>,
        PeSlice<KvHeads, Groups>,
        m![PeQRows % 8, PanelKeys],
    > = device
        .sub
        .begin(diag_dm.view())
        .fetch::<m![PeQRows % 8, PanelKeys / 8], m![PanelKeys % 8]>()
        .collect::<m![PeQRows % 8, PanelKeys / 8], m![PanelKeys % 8]>()
        .to_vrf();
    let mut win_scores = PeWinScores::<Tiles4, KvHeads, Groups, Chips>::new();
    let q_t = |t: usize| {
        q_all8
            .view()
            .tile::<m![Tiles8], 1, m![Tiles8 = 1 # Tiles8, PeQRows % 8, Head]>(4 + t)
    };
    let k0 = broadcast_key_panel::<KvHeads, Groups, Head, Chips>(device, &switched, 0);
    let k1 = broadcast_key_panel::<KvHeads, Groups, Head, Chips>(device, &switched, 1);
    score_single_tile(
        device,
        q_t(0),
        &k0,
        scale,
        Some(&diag_vrf),
        &mut win_scores,
        0,
        0,
    );
    score_single_tile(device, q_t(1), &k0, scale, None, &mut win_scores, 1, 0);
    score_single_tile(device, q_t(2), &k0, scale, None, &mut win_scores, 2, 0);
    score_single_tile(device, q_t(3), &k0, scale, None, &mut win_scores, 3, 0);
    drop(k0);

    let k2 = broadcast_key_panel::<KvHeads, Groups, Head, Chips>(device, &switched, 2);
    fill_neginf_tile(device, diag_dm, &mut win_scores, 0, 1);
    score_single_tile(
        device,
        q_t(1),
        &k1,
        scale,
        Some(&diag_vrf),
        &mut win_scores,
        1,
        1,
    );
    score_single_tile(device, q_t(2), &k1, scale, None, &mut win_scores, 2, 1);
    score_single_tile(device, q_t(3), &k1, scale, None, &mut win_scores, 3, 1);
    drop(k1);

    let k3 = broadcast_key_panel::<KvHeads, Groups, Head, Chips>(device, &switched, 3);
    fill_neginf_tile(device, diag_dm, &mut win_scores, 0, 2);
    fill_neginf_tile(device, diag_dm, &mut win_scores, 1, 2);
    score_single_tile(
        device,
        q_t(2),
        &k2,
        scale,
        Some(&diag_vrf),
        &mut win_scores,
        2,
        2,
    );
    score_single_tile(device, q_t(3), &k2, scale, None, &mut win_scores, 3, 2);
    drop(k2);

    fill_neginf_tile(device, diag_dm, &mut win_scores, 0, 3);
    fill_neginf_tile(device, diag_dm, &mut win_scores, 1, 3);
    fill_neginf_tile(device, diag_dm, &mut win_scores, 2, 3);
    score_single_tile(
        device,
        q_t(3),
        &k3,
        scale,
        Some(&diag_vrf),
        &mut win_scores,
        3,
        3,
    );
    drop(k3);
    drop(diag_vrf);
    drop(switched);
    win_scores
}

fn add_acc<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName, Chips: M>(
    device: &mut Device,
    a: PeAccF32<Tiles, KvHeads, Groups, Head, Chips>,
    b: PeAccF32<Tiles, KvHeads, Groups, Head, Chips>,
) -> PeAccF32<Tiles, KvHeads, Groups, Head, Chips> {
    let out = device
        .main
        .begin_interleaved::<Summand, _, _, _, _, _>(a.view(), b.view())
        .fetch::<m![
            Tiles,
            PeQRows % 8 / 2,
            Head / 32,
            Head % 32 / 8,
            PeQRows % 2,
            Summand
        ], m![Head % 8]>()
        .collect::<m![
            Tiles,
            PeQRows % 8 / 2,
            Head / 32,
            Head % 32 / 8,
            PeQRows % 2,
            Summand
        ], m![Head % 8]>()
        .vector_init()
        .vector_zip::<Summand, m![
            Tiles,
            PeQRows % 8 / 2,
            Head / 32,
            Head % 32 / 8,
            PeQRows % 2
        ], m![
            Tiles,
            PeQRows % 8 / 2,
            Head / 32,
            Head % 32 / 8,
            PeQRows % 2,
            Head % 8 / 4
        ], m![Head % 4]>(FpBinaryOp::AddF)
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    drop(a);
    drop(b);
    out
}

fn softmax_seed<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName, Chips: M>(
    device: &mut Device,
    win_scores: PeWinScores<Tiles, KvHeads, Groups, Chips>,
) -> (
    PeWinScores<Tiles, KvHeads, Groups, Chips>,
    PeStat<Tiles, KvHeads, Groups, Chips>,
    PeStat<Tiles, KvHeads, Groups, Chips>,
) {
    // SAFETY: `Panels4 * PanelKeys == Cache (512)`.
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
    (weights, m, l)
}

fn softmax_fold_views<
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
    Oe: M,
    Me: M,
    Le: M,
>(
    device: &mut Device,
    win_scores: PeWinScores<Tiles, KvHeads, Groups, Chips>,
    o_acc: DmTensorView<'_, f32, Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, Oe>,
    m_acc: DmTensorView<'_, f32, Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, Me>,
    l_acc: DmTensorView<'_, f32, Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, Le>,
) -> (
    PeWinScores<Tiles, KvHeads, Groups, Chips>,
    PeAccF32<Tiles, KvHeads, Groups, Head, Chips>,
    PeStat<Tiles, KvHeads, Groups, Chips>,
    PeStat<Tiles, KvHeads, Groups, Chips>,
) {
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
        .begin(m_acc.clone())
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
        .begin(m_acc)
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
    let o_scaled: PeAccF32<Tiles, KvHeads, Groups, Head, Chips> = device
        .main
        .begin(o_acc)
        .fetch::<m![
            Tiles,
            PeQRows % 8 / 2,
            Head / 32,
            Head % 32 / 8,
            PeQRows % 2
        ], m![Head % 8]>()
        .collect::<m![
            Tiles,
            PeQRows % 8 / 2,
            Head / 32,
            Head % 32 / 8,
            PeQRows % 2
        ], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![
            Tiles,
            PeQRows % 8 / 2,
            Head / 32,
            Head % 32 / 8,
            PeQRows % 2,
            Head % 8 / 4
        ], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
        .vector_widen_concat::<m![
            Tiles,
            PeQRows % 8 / 2,
            Head / 32,
            Head % 32 / 8,
            PeQRows % 2
        ], m![Head % 8]>()
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    let l_scaled: PeStat<Tiles, KvHeads, Groups, Chips> = device
        .main
        .begin(l_acc)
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
    (weights, o_scaled, m_new, l_next)
}

fn finish_half_views<
    Rows: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Chips: M,
    Oe: M,
    Le: M,
>(
    device: &mut Device,
    o_view: DmTensorView<'_, f32, Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, Oe>,
    l_view: DmTensorView<'_, f32, Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, Le>,
    half: usize,
    out: &mut HbmTensor<bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
) {
    let inv_l: PeStatVrf<Tiles4, KvHeads, Groups, Chips> = device
        .sub
        .begin(l_view)
        .fetch::<m![Tiles4, PeQRows % 8], m![1 # 8]>()
        .collect::<m![Tiles4, PeQRows % 8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-6f32)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let out_dm: PeAcc<Tiles4, KvHeads, Groups, Head, bf16, Chips> = device
        .main
        .begin(o_view)
        .fetch::<m![
            Tiles4,
            PeQRows % 8 / 2,
            PeQRows % 2,
            Head / 32,
            Head % 32 / 8
        ], m![Head % 8]>()
        .collect::<m![Tiles4, PeQRows % 8, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tiles4, PeQRows % 8, Head / 8, Head % 8 / 4], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_l)
        .vector_widen_concat::<m![Tiles4, PeQRows % 8, Head / 8], m![Head % 8]>()
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit();
    drop(inv_l);
    // SAFETY: `Rows == Halves2 * Tiles4 * PeQRows (1024)`.
    let dst = unsafe {
        out.view_mut().reshape::<Chips, m![
            Halves2,
            Tiles4,
            PeQRows / 8,
            PeQRows % 8,
            KvHeads,
            Groups,
            Head
        ]>()
    }
    .tile::<m![Halves2], 1, m![
        Halves2 = 1 #{!} Halves2,
        Tiles4,
        PeQRows / 8,
        PeQRows % 8,
        KvHeads,
        Groups,
        Head
    ]>(half);
    out_dm.view().to_hbm_view(&mut device.tdma, dst);
}

/// Wide `Rows = 1024` causal / prefix-causal FlashAttention (`rest == 1` or `rest == 3`).
pub(super) fn attend_flash_pe_1024<
    Rows: AxisName,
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
    rest: usize,
    out: &mut HbmTensor<bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
) {
    const {
        assert!(Rows::SIZE == 1024);
        assert!(KvHeads::SIZE == 8);
        assert!(Groups::SIZE == 4);
        assert!(Head::SIZE == 128);
        assert!(Cache::SIZE == Panels4::SIZE * PanelKeys::SIZE);
    }
    let scale = f32::from_bits(SCALE as u32);
    // SAFETY: `Rows == Tiles8 * PeQRows (1024)`.
    let q_all8: PeAcc<Tiles8, KvHeads, Groups, Head, bf16, Chips> = unsafe {
        query.reshape::<Chips, m![Tiles8, PeQRows / 8, PeQRows % 8, KvHeads, Groups, Head]>()
    }
    .to_dm(&mut device.tdma);

    if rest == 1 {
        let (k0, v0) = gather_window(device, history, 0);
        let diag_dm = load_diag_bias::<Rows, KvHeads, Groups, Windows, Chips>(device, bias, 0);
        let s0 = score_causal_pingpong_8(device, &q_all8, k0, &diag_dm, scale);
        let (k1, v1) = gather_window(device, history, 1);
        let (w0, m0, l0) = softmax_seed(device, s0);
        let vt0 = prepare_vals_dims(device, v0);
        let o0 = weigh_window_dims(device, w0, &vt0);
        drop(vt0);
        // SAFETY: `Tiles8 == Halves2 * Tiles4`.
        let o0_h0 = unsafe {
            o0.view()
                .reshape::<Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, m![
                    Halves2,
                    Tiles4,
                    PeQRows % 8 / 2,
                    Head / 32,
                    Head % 32 / 8,
                    PeQRows % 2,
                    Head % 8
                ]>()
        }
        .tile::<m![Halves2], 1, m![
            Halves2 = 1 # Halves2,
            Tiles4,
            PeQRows % 8 / 2,
            Head / 32,
            Head % 32 / 8,
            PeQRows % 2,
            Head % 8
        ]>(0);
        let l0_h0 = unsafe {
            l0.view()
                .reshape::<Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, m![Halves2, Tiles4, PeQRows % 8, 1 # 8]>()
        }
        .tile::<m![Halves2], 1, m![Halves2 = 1 # Halves2, Tiles4, PeQRows % 8, 1 # 8]>(0);
        finish_half_views(device, o0_h0, l0_h0, 0, out);

        let s1 = score_causal_pingpong_4(device, &q_all8, k1, &diag_dm, scale);
        drop(q_all8);
        drop(diag_dm);
        let o0_h1 = unsafe {
            o0.view()
                .reshape::<Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, m![
                    Halves2,
                    Tiles4,
                    PeQRows % 8 / 2,
                    Head / 32,
                    Head % 32 / 8,
                    PeQRows % 2,
                    Head % 8
                ]>()
        }
        .tile::<m![Halves2], 1, m![
            Halves2 = 1 # Halves2,
            Tiles4,
            PeQRows % 8 / 2,
            Head / 32,
            Head % 32 / 8,
            PeQRows % 2,
            Head % 8
        ]>(1);
        let m0_h1 = unsafe {
            m0.view()
                .reshape::<Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, m![Halves2, Tiles4, PeQRows % 8, 1 # 8]>()
        }
        .tile::<m![Halves2], 1, m![Halves2 = 1 # Halves2, Tiles4, PeQRows % 8, 1 # 8]>(1);
        let l0_h1 = unsafe {
            l0.view()
                .reshape::<Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, m![Halves2, Tiles4, PeQRows % 8, 1 # 8]>()
        }
        .tile::<m![Halves2], 1, m![Halves2 = 1 # Halves2, Tiles4, PeQRows % 8, 1 # 8]>(1);
        let (w1, o1_sc, m1, l1) = softmax_fold_views(device, s1, o0_h1, m0_h1, l0_h1);
        drop(o0);
        drop(m0);
        drop(l0);
        let vt1 = prepare_vals_dims(device, v1);
        let pv1 = weigh_window_dims(device, w1, &vt1);
        drop(vt1);
        let o1 = add_acc(device, o1_sc, pv1);
        drop(m1);
        finish_half_views(device, o1.view(), l1.view(), 1, out);
    } else {
        let (k0, v0) = gather_window(device, history, 0);
        let s0 = score_unmasked_pingpong::<Tiles8, KvHeads, Groups, Head, Chips, _>(
            device,
            q_all8.view(),
            k0,
            scale,
        );
        let (k1, v1) = gather_window(device, history, 1);
        let (w0, m0, l0) = softmax_seed(device, s0);
        let vt0 = prepare_vals_dims(device, v0);
        let o0 = weigh_window_dims(device, w0, &vt0);
        drop(vt0);

        let s1 = score_unmasked_pingpong::<Tiles8, KvHeads, Groups, Head, Chips, _>(
            device,
            q_all8.view(),
            k1,
            scale,
        );
        let (k2, v2) = gather_window(device, history, 2);
        let (w1, o1_sc, m1, l1) = softmax_fold_views(device, s1, o0.view(), m0.view(), l0.view());
        drop(o0);
        drop(m0);
        drop(l0);
        let vt1 = prepare_vals_dims(device, v1);
        let pv1 = weigh_window_dims(device, w1, &vt1);
        drop(vt1);
        let o1 = add_acc(device, o1_sc, pv1);

        let diag_dm = load_diag_bias::<Rows, KvHeads, Groups, Windows, Chips>(device, bias, 2);
        let s2 = score_causal_pingpong_8(device, &q_all8, k2, &diag_dm, scale);
        let (k3, v3) = gather_window(device, history, 3);
        let (w2, o2_sc, m2, l2) = softmax_fold_views(device, s2, o1.view(), m1.view(), l1.view());
        drop(o1);
        drop(m1);
        drop(l1);
        let vt2 = prepare_vals_dims(device, v2);
        let pv2 = weigh_window_dims(device, w2, &vt2);
        drop(vt2);
        let o2 = add_acc(device, o2_sc, pv2);
        let o2_h0 = unsafe {
            o2.view()
                .reshape::<Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, m![
                    Halves2,
                    Tiles4,
                    PeQRows % 8 / 2,
                    Head / 32,
                    Head % 32 / 8,
                    PeQRows % 2,
                    Head % 8
                ]>()
        }
        .tile::<m![Halves2], 1, m![
            Halves2 = 1 # Halves2,
            Tiles4,
            PeQRows % 8 / 2,
            Head / 32,
            Head % 32 / 8,
            PeQRows % 2,
            Head % 8
        ]>(0);
        let l2_h0 = unsafe {
            l2.view()
                .reshape::<Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, m![Halves2, Tiles4, PeQRows % 8, 1 # 8]>()
        }
        .tile::<m![Halves2], 1, m![Halves2 = 1 # Halves2, Tiles4, PeQRows % 8, 1 # 8]>(0);
        finish_half_views(device, o2_h0, l2_h0, 0, out);

        let s3 = score_causal_pingpong_4(device, &q_all8, k3, &diag_dm, scale);
        drop(q_all8);
        drop(diag_dm);
        let o2_h1 = unsafe {
            o2.view()
                .reshape::<Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, m![
                    Halves2,
                    Tiles4,
                    PeQRows % 8 / 2,
                    Head / 32,
                    Head % 32 / 8,
                    PeQRows % 2,
                    Head % 8
                ]>()
        }
        .tile::<m![Halves2], 1, m![
            Halves2 = 1 # Halves2,
            Tiles4,
            PeQRows % 8 / 2,
            Head / 32,
            Head % 32 / 8,
            PeQRows % 2,
            Head % 8
        ]>(1);
        let m2_h1 = unsafe {
            m2.view()
                .reshape::<Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, m![Halves2, Tiles4, PeQRows % 8, 1 # 8]>()
        }
        .tile::<m![Halves2], 1, m![Halves2 = 1 # Halves2, Tiles4, PeQRows % 8, 1 # 8]>(1);
        let l2_h1 = unsafe {
            l2.view()
                .reshape::<Chips, PeCluster<KvHeads>, PeSlice<KvHeads, Groups>, m![Halves2, Tiles4, PeQRows % 8, 1 # 8]>()
        }
        .tile::<m![Halves2], 1, m![Halves2 = 1 # Halves2, Tiles4, PeQRows % 8, 1 # 8]>(1);
        let (w3, o3_sc, m3, l3) = softmax_fold_views(device, s3, o2_h1, m2_h1, l2_h1);
        drop(o2);
        drop(m2);
        drop(l2);
        let vt3 = prepare_vals_dims(device, v3);
        let pv3 = weigh_window_dims(device, w3, &vt3);
        drop(vt3);
        let o3 = add_acc(device, o3_sc, pv3);
        drop(m3);
        finish_half_views(device, o3.view(), l3.view(), 1, out);
    }
}
