use super::*;
use crate::Module;

axes![
    Panels4 = 4,
    Summand = 2,
    Tail7 = 7,
    Tail6 = 6,
    Tail5 = 5,
    Tail3 = 3,
    Tail2 = 2
];

type ValDimsSlice<KvHeads, Head> = m![KvHeads % 4, Head % 32 / 16, Panels4, Cache / 16];
type WinKeys<KvHeads, Head> =
    DmTensor<bf16, Chip, Cluster<KvHeads>, fresh::KeyStage<KvHeads>, m![Panels4, Cache % 2, Head]>;
type SwitchedWinKeys<KvHeads, Head> = DmTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    fresh::Switched<KvHeads, Head>,
    m![Panels4, Cache % 8, Head % 32],
>;
type WinValsDims<KvHeads, Head> = DmTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    ValDimsSlice<KvHeads, Head>,
    m![Head / 32, Cache % 16, Head % 16],
>;
type TransposedValsDims<KvHeads, Head> = DmTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    ValDimsSlice<KvHeads, Head>,
    m![Head / 32, Head % 16, Cache % 16],
>;
type PeDimsTrf<KvHeads, Groups, Head> = TrfTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![Head % 8],
    m![
        Head % 16 / 8,
        Head % 32 / 16,
        Panels4,
        Cache / 16,
        Cache % 16
    ],
>;
/// Scores in FP32: a BF16 score of 32 is off by up to 0.125, a tenth of its softmax weight.
type WinScores<Tiles, KvHeads, Groups> = DmTensor<
    f32,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Symbol<Tiles> }, Rows % 8, Panels4, Cache],
>;
type WinWeights<Tiles, KvHeads, Groups> = DmTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Symbol<Tiles> }, Rows % 8, Panels4, Cache],
>;
type WinFlat<D, Tiles, KvHeads, Groups> = DmTensor<
    D,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Symbol<Tiles> }, Rows % 8, { Keys<Half> }],
>;
type AccF32<Tiles, KvHeads, Groups, Head> = DmTensor<
    f32,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![
        { Symbol<Tiles> },
        Rows % 8 / 2,
        Head / 32,
        Head % 32 / 8,
        Rows % 2,
        Head % 8
    ],
>;
type Stat<Tiles, KvHeads, Groups> = state::Running<KvHeads, Groups, Tiles>;
type StatVrf<Tiles, KvHeads, Groups> = VrfTensor<
    f32,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Symbol<Tiles> }, Rows % 8, 1 # 8],
>;
type DiagBias<KvHeads, Groups> =
    DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Rows % 8, Cache]>;

fn load_diag_bias<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    All: AxisName,
    W: AxisName,
>(
    device: &mut Device,
    input: &Input<'_, KvHeads, Groups, Head, All, W>,
) -> DiagBias<KvHeads, Groups> {
    let diag_i8 = Module::forward(&Diagonal, &mut *device, input);
    let visible: VrfTensor<
        i4,
        Chip,
        Cluster<KvHeads>,
        Slice<KvHeads, Groups>,
        m![Rows % 8, Cache],
    > = device
        .main
        .begin(diag_i8.view())
        .fetch::<m![Rows % 8, Cache / 8], m![Cache % 8]>()
        .fetch_cast::<i32>()
        .collect::<m![Rows % 8, Cache / 8], m![Cache % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0i32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_log(&mut device.sub);
    let mut zeros = DiagBias::<KvHeads, Groups>::new();
    zeros.view_mut().memset(0.0f32, &mut device.sub);
    let bias = device
        .main
        .begin(zeros.view())
        .fetch::<m![Rows % 8, Cache / 8], m![Cache % 8]>()
        .collect::<m![Rows % 8, Cache / 8], m![Cache % 8]>()
        .vector_init()
        .vector_tagged(&visible)
        .vector_narrow_split::<m![Rows % 8, Cache / 4], m![Cache % 4]>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(state::PRESENT, f32::NEG_INFINITY),
        )
        .vector_widen_concat::<m![Rows % 8, Cache / 8], m![Cache % 8]>()
        .vector_final()
        .commit_trim::<m![Cache % 8]>()
        .commit();
    drop(visible);
    bias
}

fn load_keys_dm<KvHeads: AxisName, Head: AxisName, All: AxisName>(
    device: &mut Device,
    key: &HbmTensor<bf16, Chip, m![All, KvHeads, Head]>,
    row: usize,
) -> WinKeys<KvHeads, Head> {
    unsafe {
        key.view()
            .tile::<m![All], 512, m![All = 512 # All, KvHeads, Head]>(row)
            .reshape::<Chip, m![Panels4 # (All / Cache), Cache, KvHeads, Head]>()
    }
    .to_dm(&mut device.tdma)
}

fn switch_keys<KvHeads: AxisName, Head: AxisName>(
    device: &mut Device,
    keys: WinKeys<KvHeads, Head>,
) -> SwitchedWinKeys<KvHeads, Head> {
    device
        .main
        .begin(keys.view())
        .fetch::<m![Panels4, Cache % 2, Head / 16], m![Head % 16]>()
        .switch::<
            fresh::Switched<KvHeads, Head>,
            m![Panels4, Cache % 2, Head % 32 / 16, Cache / 2 % 4],
        >(SwitchConfig::InterTranspose {
            slice1: 4,
            slice0: 1,
            time0: 2,
        })
        .collect::<m![Panels4, Cache % 2, Head % 32 / 16, Cache / 2 % 4], m![Head % 16]>()
        .commit_trim::<m![Head % 16]>()
        .commit()
}

fn broadcast_key_panel<KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    device: &mut Device,
    switched: &SwitchedWinKeys<KvHeads, Head>,
    panel: usize,
) -> fresh::Keys<KvHeads, Groups, Head> {
    Module::forward(
        &fresh::RegisterKeys::<Groups>(PhantomData),
        device,
        switched
            .view()
            .tile::<m![Panels4], 1, m![Panels4 = 1 # Panels4, Cache % 8, Head % 32]>(panel),
    )
}

fn load_vals_dm<KvHeads: AxisName, Head: AxisName, All: AxisName>(
    device: &mut Device,
    value: &HbmTensor<bf16, Chip, m![All, KvHeads, Head]>,
    row: usize,
) -> WinValsDims<KvHeads, Head> {
    unsafe {
        value
            .view()
            .tile::<m![All], 512, m![All = 512 # All, KvHeads, Head]>(row)
            .reshape::<Chip, m![Panels4 # (All / Cache), Cache, KvHeads, Head]>()
    }
    .to_dm(&mut device.tdma)
}

/// The four panels of `rows` from row `row`, the fourth zero past its row `last`.
fn cut_window<KvHeads: AxisName, Head: AxisName, All: AxisName>(
    device: &mut Device,
    (rows, row): (&HbmTensor<bf16, Chip, m![All, KvHeads, Head]>, usize),
    ended: (&Causal, usize),
) -> HbmTensor<bf16, Chip, m![Panels4, Cache, KvHeads, Head]> {
    let zeroed = fresh::cut::<KvHeads, Head, _>(&mut *device, Cache::rows(rows, row + 384), ended);
    let mut window = HbmTensor::new();
    // SAFETY: four contiguous 128-row panels from any row.
    unsafe {
        rows.view()
            .tile::<m![All], 512, m![All = 512 # All, KvHeads, Head]>(row)
            .reshape::<Chip, m![Panels4 # (All / Cache), Cache, KvHeads, Head]>()
    }
    .to_hbm_view(&mut device.tdma, window.view_mut());
    zeroed.view().to_hbm_view(
        &mut device.tdma,
        window
            .view_mut()
            .tile::<m![Panels4], 1, m![Panels4 = 1 #{!} Panels4, Cache, KvHeads, Head]>(3),
    );
    window
}

fn transpose_vals<KvHeads: AxisName, Head: AxisName>(
    device: &mut Device,
    vals: WinValsDims<KvHeads, Head>,
) -> TransposedValsDims<KvHeads, Head> {
    device
        .main
        .begin(vals.view())
        .fetch::<m![Head / 32, Cache % 16], m![Head % 16]>()
        .collect::<m![Head / 32, Cache % 16], m![Head % 16]>()
        .transpose::<m![Head / 32, Cache % 16 / 4, Head % 16], m![Cache % 4 # 16]>()
        .commit_trim::<m![Cache % 4]>()
        .commit()
}

fn broadcast_val_dims<KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    device: &mut Device,
    val_t: &TransposedValsDims<KvHeads, Head>,
    d: usize,
) -> PeDimsTrf<KvHeads, Groups, Head> {
    device
        .sub
        .begin(
            val_t
                .view()
                .tile::<m![Head / 32], 1, m![Head / 32 = 1 # (Head / 32), Head % 16, Cache % 16]>(d),
        )
        .fetch::<m![Head % 8, Head % 16 / 8], m![Cache % 16]>()
        .switch::<
            Slice<KvHeads, Groups>,
            m![Head % 8, Head % 16 / 8, Head % 32 / 16, Panels4, Cache / 16],
        >(SwitchConfig::Broadcast01 {
            slice1: 8,
            slice0: 8,
            time0: 1,
        })
        .collect::<
            m![Head % 8, Head % 16 / 8, Head % 32 / 16, Panels4, Cache / 16],
            m![Cache % 16],
        >()
        .to_trf()
}

fn weigh_dims_tile<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    device: &mut Device,
    weights: &WinWeights<Tiles, KvHeads, Groups>,
    v_trf: &PeDimsTrf<KvHeads, Groups, Head>,
    out: &mut AccF32<Tiles, KvHeads, Groups, Head>,
    d: usize,
) {
    device
        .main
        .begin(weights.view())
        .fetch::<m![{ Symbol<Tiles> }, Rows % 8 / 2, Panels4, Cache / 16], m![
            Rows % 2,
            Cache % 16
        ]>()
        .collect::<
            m![{ Symbol<Tiles> }, Rows % 8 / 2, Panels4, Cache / 16, Rows % 2],
            m![Cache % 16],
        >()
        .contract_outer::<
            m![
                { Symbol<Tiles> },
                Rows % 8 / 2,
                Panels4,
                Cache / 16,
                Head % 32 / 16,
                Head % 16 / 8
            ],
            m![Rows % 2, Cache % 16],
            _,
            _,
            _,
        >(v_trf)
        .contract_packet::<m![Rows % 2]>()
        .contract_time::<m![{ Symbol<Tiles> }, Rows % 8 / 2, Head % 32 / 16, Head % 16 / 8]>()
        .contract_lane::<
            m![
                { Symbol<Tiles> },
                Rows % 8 / 2,
                Head % 32 / 16,
                Head % 16 / 8,
                Rows % 2
            ],
            m![Head % 8],
        >(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit_view(out.view_mut().tile::<m![Head / 32], 1, m![
            { Symbol<Tiles> },
            Rows % 8 / 2,
            Head / 32 = 1 #{!} (Head / 32),
            Head % 32 / 8,
            Rows % 2,
            Head % 8
        ]>(d));
}

fn weigh_window_dims<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    device: &mut Device,
    weights: &WinWeights<Tiles, KvHeads, Groups>,
    val_t: &TransposedValsDims<KvHeads, Head>,
) -> AccF32<Tiles, KvHeads, Groups, Head> {
    let mut out = AccF32::<Tiles, KvHeads, Groups, Head>::new();
    let v0 = broadcast_val_dims::<KvHeads, Groups, Head>(device, val_t, 0);
    let v1 = broadcast_val_dims::<KvHeads, Groups, Head>(device, val_t, 1);
    weigh_dims_tile(device, weights, &v0, &mut out, 0);
    drop(v0);
    let v2 = broadcast_val_dims::<KvHeads, Groups, Head>(device, val_t, 2);
    weigh_dims_tile(device, weights, &v1, &mut out, 1);
    drop(v1);
    let v3 = broadcast_val_dims::<KvHeads, Groups, Head>(device, val_t, 3);
    weigh_dims_tile(device, weights, &v2, &mut out, 2);
    drop(v2);
    weigh_dims_tile(device, weights, &v3, &mut out, 3);
    drop(v3);
    out
}

fn score_single_tile<
    Tiles: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Qe: M,
>(
    device: &mut Device,
    q_tile: DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Qe>,
    k_trf: &fresh::Keys<KvHeads, Groups, Head>,
    scale: f32,
    diag_vrf: Option<
        &VrfTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Rows % 8, Cache]>,
    >,
    out: &mut WinScores<Tiles, KvHeads, Groups>,
    t: usize,
    p: usize,
) {
    let dst = out
        .view_mut()
        .tile::<
            m![{ Symbol<Tiles> }],
            1,
            m![{ Symbol<Tiles> } = 1 #{!} ({ Symbol<Tiles> }), Rows % 8, Panels4, Cache],
        >(t)
        .tile::<
            m![Panels4],
            1,
            m![
                { Symbol<Tiles> } = 1 #{!} ({ Symbol<Tiles> }),
                Rows % 8,
                Panels4 = 1 #{!} Panels4,
                Cache
            ],
        >(p);
    let base = device
        .main
        .begin(q_tile)
        .fetch::<m![Rows % 8 / 2, Cache / 8 % 8, Head / 16], m![Rows % 2, Head % 16]>()
        .collect::<m![Rows % 8 / 2, Cache / 8 % 8, Head / 16, Rows % 2], m![Head % 16]>()
        .contract_outer::<
            m![Rows % 8 / 2, Cache / 8 % 8, Head / 16, Cache / 64],
            m![Rows % 2, Head % 16],
            _,
            _,
            _,
        >(k_trf)
        .contract_packet::<m![Rows % 2]>()
        .contract_time::<m![Rows % 8 / 2, Cache / 8 % 8, Cache / 64]>()
        .contract_lane::<m![Rows % 8 / 2, Cache / 8 % 8, Cache / 64, Rows % 2], m![Cache % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_scale(scale);
    if let Some(bias) = diag_vrf {
        base.vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, bias)
            .vector_final()
            .commit_trim::<m![Cache % 8]>()
            .commit_view(dst);
    } else {
        base.vector_final()
            .commit_trim::<m![Cache % 8]>()
            .commit_view(dst);
    }
}

fn fill_neginf_tile<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    diag_dm: &DiagBias<KvHeads, Groups>,
    scores: &mut WinScores<Tiles, KvHeads, Groups>,
    t: usize,
    p: usize,
) {
    device
        .main
        .begin(diag_dm.view())
        .fetch::<m![Rows % 8, Cache / 8], m![Cache % 8]>()
        .collect::<m![Rows % 8, Cache / 8], m![Cache % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Min, f32::NEG_INFINITY)
        .vector_final()
        .commit_trim::<m![Cache % 8]>()
        .commit_view(
            scores
                .view_mut()
                .tile::<
                    m![{ Symbol<Tiles> }],
                    1,
                    m![{ Symbol<Tiles> } = 1 #{!} ({ Symbol<Tiles> }), Rows % 8, Panels4, Cache],
                >(t)
                .tile::<
                    m![Panels4],
                    1,
                    m![
                        { Symbol<Tiles> } = 1 #{!} ({ Symbol<Tiles> }),
                        Rows % 8,
                        Panels4 = 1 #{!} Panels4,
                        Cache
                    ],
                >(p),
        );
}

fn score_tail_tiles<
    Tiles: AxisName,
    R: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const N: usize,
>(
    device: &mut Device,
    q_all: &history::Group<KvHeads, Groups, Head, TilePair>,
    k_trf: &fresh::Keys<KvHeads, Groups, Head>,
    scale: f32,
    out: &mut WinScores<Tiles, KvHeads, Groups>,
    q_start: usize,
    dst_start: usize,
    p: usize,
) {
    let q_slice = unsafe {
        q_all
            .view()
            .tile::<
                m![{ Symbol<TilePair> }],
                N,
                m![{ Symbol<TilePair> } = { N } # ({ Symbol<TilePair> }), Rows % 8, Head],
            >(q_start)
            .reshape::<
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<R> } # ({ Symbol<TilePair> }), Rows % 8, Head],
            >()
    };
    let dst = unsafe {
        out.view_mut()
            .tile::<
                m![{ Symbol<Tiles> }],
                N,
                m![{ Symbol<Tiles> } = { N } #{!} ({ Symbol<Tiles> }), Rows % 8, Panels4, Cache],
            >(dst_start)
            .tile::<
                m![Panels4],
                1,
                m![
                    { Symbol<Tiles> } = { N } #{!} ({ Symbol<Tiles> }),
                    Rows % 8,
                    Panels4 = 1 #{!} Panels4,
                    Cache
                ],
            >(p)
            .reshape::<
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<R> } #{!} ({ Symbol<Tiles> }), Rows % 8, Panels4 = 1 #{!} Panels4, Cache],
            >()
    };
    device
        .main
        .begin(q_slice)
        .fetch::<m![{ Symbol<R> }, Rows % 8 / 2, Cache / 8 % 8, Head / 16], m![
            Rows % 2,
            Head % 16
        ]>()
        .collect::<
            m![{ Symbol<R> }, Rows % 8 / 2, Cache / 8 % 8, Head / 16, Rows % 2],
            m![Head % 16],
        >()
        .contract_outer::<
            m![{ Symbol<R> }, Rows % 8 / 2, Cache / 8 % 8, Head / 16, Cache / 64],
            m![Rows % 2, Head % 16],
            _,
            _,
            _,
        >(k_trf)
        .contract_packet::<m![Rows % 2]>()
        .contract_time::<m![{ Symbol<R> }, Rows % 8 / 2, Cache / 8 % 8, Cache / 64]>()
        .contract_lane::<
            m![{ Symbol<R> }, Rows % 8 / 2, Cache / 8 % 8, Cache / 64, Rows % 2],
            m![Cache % 8],
        >(LaneMode::Interleaved)
        .vector_init()
        .vector_scale(scale)
        .vector_final()
        .commit_trim::<m![Cache % 8]>()
        .commit_view(dst);
}

fn score_causal_8<KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    device: &mut Device,
    q_all: &history::Group<KvHeads, Groups, Head, TilePair>,
    switched: &SwitchedWinKeys<KvHeads, Head>,
    diag_dm: &DiagBias<KvHeads, Groups>,
    scale: f32,
) -> WinScores<TilePair, KvHeads, Groups> {
    let diag_vrf: VrfTensor<
        f32,
        Chip,
        Cluster<KvHeads>,
        Slice<KvHeads, Groups>,
        m![Rows % 8, Cache],
    > = device
        .sub
        .begin(diag_dm.view())
        .fetch::<m![Rows % 8, Cache / 8], m![Cache % 8]>()
        .collect::<m![Rows % 8, Cache / 8], m![Cache % 8]>()
        .to_vrf();
    let mut scores = WinScores::<TilePair, KvHeads, Groups>::new();
    let q_t = |t: usize| {
        q_all
            .view()
            .tile::<m![{ Symbol<TilePair> }], 1, m![{ TileOf<TilePair> }, Rows % 8, Head]>(t)
    };

    let k0 = broadcast_key_panel::<KvHeads, Groups, Head>(device, switched, 0);
    let k1 = broadcast_key_panel::<KvHeads, Groups, Head>(device, switched, 1);
    score_single_tile(
        device,
        q_t(0),
        &k0,
        scale,
        Some(&diag_vrf),
        &mut scores,
        0,
        0,
    );
    score_tail_tiles::<TilePair, Tail7, _, _, _, 7>(
        device,
        q_all,
        &k0,
        scale,
        &mut scores,
        1,
        1,
        0,
    );
    drop(k0);

    let k2 = broadcast_key_panel::<KvHeads, Groups, Head>(device, switched, 2);
    fill_neginf_tile(device, diag_dm, &mut scores, 0, 1);
    score_single_tile(
        device,
        q_t(1),
        &k1,
        scale,
        Some(&diag_vrf),
        &mut scores,
        1,
        1,
    );
    score_tail_tiles::<TilePair, Tail6, _, _, _, 6>(
        device,
        q_all,
        &k1,
        scale,
        &mut scores,
        2,
        2,
        1,
    );
    drop(k1);

    let k3 = broadcast_key_panel::<KvHeads, Groups, Head>(device, switched, 3);
    fill_neginf_tile(device, diag_dm, &mut scores, 0, 2);
    fill_neginf_tile(device, diag_dm, &mut scores, 1, 2);
    score_single_tile(
        device,
        q_t(2),
        &k2,
        scale,
        Some(&diag_vrf),
        &mut scores,
        2,
        2,
    );
    score_tail_tiles::<TilePair, Tail5, _, _, _, 5>(
        device,
        q_all,
        &k2,
        scale,
        &mut scores,
        3,
        3,
        2,
    );
    drop(k2);

    fill_neginf_tile(device, diag_dm, &mut scores, 0, 3);
    fill_neginf_tile(device, diag_dm, &mut scores, 1, 3);
    fill_neginf_tile(device, diag_dm, &mut scores, 2, 3);
    score_single_tile(
        device,
        q_t(3),
        &k3,
        scale,
        Some(&diag_vrf),
        &mut scores,
        3,
        3,
    );
    score_tail_tiles::<TilePair, TileGroup, _, _, _, 4>(
        device,
        q_all,
        &k3,
        scale,
        &mut scores,
        4,
        4,
        3,
    );
    drop(k3);
    drop(diag_vrf);
    scores
}

fn score_causal_4<KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    device: &mut Device,
    q_all: &history::Group<KvHeads, Groups, Head, TilePair>,
    switched: &SwitchedWinKeys<KvHeads, Head>,
    diag_dm: &DiagBias<KvHeads, Groups>,
    scale: f32,
) -> WinScores<TileGroup, KvHeads, Groups> {
    let diag_vrf: VrfTensor<
        f32,
        Chip,
        Cluster<KvHeads>,
        Slice<KvHeads, Groups>,
        m![Rows % 8, Cache],
    > = device
        .sub
        .begin(diag_dm.view())
        .fetch::<m![Rows % 8, Cache / 8], m![Cache % 8]>()
        .collect::<m![Rows % 8, Cache / 8], m![Cache % 8]>()
        .to_vrf();
    let mut scores = WinScores::<TileGroup, KvHeads, Groups>::new();
    let q_t = |t: usize| {
        q_all
            .view()
            .tile::<m![{ Symbol<TilePair> }], 1, m![{ TileOf<TilePair> }, Rows % 8, Head]>(4 + t)
    };
    let k0 = broadcast_key_panel::<KvHeads, Groups, Head>(device, switched, 0);
    let k1 = broadcast_key_panel::<KvHeads, Groups, Head>(device, switched, 1);
    score_single_tile(
        device,
        q_t(0),
        &k0,
        scale,
        Some(&diag_vrf),
        &mut scores,
        0,
        0,
    );
    score_tail_tiles::<TileGroup, Tail3, _, _, _, 3>(
        device,
        q_all,
        &k0,
        scale,
        &mut scores,
        5,
        1,
        0,
    );
    drop(k0);

    let k2 = broadcast_key_panel::<KvHeads, Groups, Head>(device, switched, 2);
    fill_neginf_tile(device, diag_dm, &mut scores, 0, 1);
    score_single_tile(
        device,
        q_t(1),
        &k1,
        scale,
        Some(&diag_vrf),
        &mut scores,
        1,
        1,
    );
    score_tail_tiles::<TileGroup, Tail2, _, _, _, 2>(
        device,
        q_all,
        &k1,
        scale,
        &mut scores,
        6,
        2,
        1,
    );
    drop(k1);

    let k3 = broadcast_key_panel::<KvHeads, Groups, Head>(device, switched, 3);
    fill_neginf_tile(device, diag_dm, &mut scores, 0, 2);
    fill_neginf_tile(device, diag_dm, &mut scores, 1, 2);
    score_single_tile(
        device,
        q_t(2),
        &k2,
        scale,
        Some(&diag_vrf),
        &mut scores,
        2,
        2,
    );
    score_single_tile(device, q_t(3), &k2, scale, None, &mut scores, 3, 2);
    drop(k2);

    fill_neginf_tile(device, diag_dm, &mut scores, 0, 3);
    fill_neginf_tile(device, diag_dm, &mut scores, 1, 3);
    fill_neginf_tile(device, diag_dm, &mut scores, 2, 3);
    score_single_tile(
        device,
        q_t(3),
        &k3,
        scale,
        Some(&diag_vrf),
        &mut scores,
        3,
        3,
    );
    drop(k3);
    drop(diag_vrf);
    scores
}

fn softmax_safe<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    win_scores: WinScores<Tiles, KvHeads, Groups>,
) -> (
    WinWeights<Tiles, KvHeads, Groups>,
    Stat<Tiles, KvHeads, Groups>,
    Stat<Tiles, KvHeads, Groups>,
) {
    let flat: WinFlat<f32, Tiles, KvHeads, Groups> = unsafe { win_scores.reshape() };
    let m: Stat<Tiles, KvHeads, Groups> = device
        .main
        .begin(flat.view())
        .fetch::<m![{ Symbol<Tiles> }, Rows % 8, { Keys<Half> } / 8], m![{ Keys<Half> } % 8]>()
        .collect::<m![{ Symbol<Tiles> }, Rows % 8, { Keys<Half> } / 8], m![{ Keys<Half> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Symbol<Tiles> }, Rows % 8, { Keys<Half> } / 4],
            m![{ Keys<Half> } % 4],
        >()
        .vector_intra_slice_reduce::<
            <Half as Panel>::Keys,
            m![{ Symbol<Tiles> }, Rows % 8],
            m![1 # 4],
        >(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let m_vrf: StatVrf<Tiles, KvHeads, Groups> = device
        .sub
        .begin(m.view())
        .fetch::<m![{ Symbol<Tiles> }, Rows % 8], m![1 # 8]>()
        .collect::<m![{ Symbol<Tiles> }, Rows % 8], m![1 # 8]>()
        .to_vrf();
    let flat_w: WinFlat<bf16, Tiles, KvHeads, Groups> = device
        .main
        .begin(flat.view())
        .fetch::<m![{ Symbol<Tiles> }, Rows % 8, { Keys<Half> } / 8], m![{ Keys<Half> } % 8]>()
        .collect::<m![{ Symbol<Tiles> }, Rows % 8, { Keys<Half> } / 8], m![{ Keys<Half> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_split::<
            m![{ Symbol<Tiles> }, Rows % 8, { Keys<Half> } / 4],
            m![{ Keys<Half> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(state::PRESENT, &m_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<
            m![{ Symbol<Tiles> }, Rows % 8, { Keys<Half> } / 8],
            m![{ Keys<Half> } % 8],
        >()
        .vector_final()
        .cast::<bf16, m![{ Keys<Half> } % 8 # 16]>()
        .commit_trim::<m![{ Keys<Half> } % 8]>()
        .commit();
    drop(m_vrf);
    let l = Module::forward(&history::Totals::<Half>(PhantomData), &mut *device, &flat_w);
    let weights: WinWeights<Tiles, KvHeads, Groups> = unsafe { flat_w.reshape() };
    (weights, m, l)
}

fn lse_from_ml<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    m: &Stat<Tiles, KvHeads, Groups>,
    l: &Stat<Tiles, KvHeads, Groups>,
) -> Stat<Tiles, KvHeads, Groups> {
    let m_vrf: StatVrf<Tiles, KvHeads, Groups> = device
        .sub
        .begin(m.view())
        .fetch::<m![{ Symbol<Tiles> }, Rows % 8], m![1 # 8]>()
        .collect::<m![{ Symbol<Tiles> }, Rows % 8], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(l.view())
        .fetch::<m![{ Symbol<Tiles> }, Rows % 8], m![1 # 8]>()
        .collect::<m![{ Symbol<Tiles> }, Rows % 8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Log)
        .vector_fp_binary(FpBinaryOp::AddF, &m_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn softmax_lse<Tiles: AxisName, KvHeads: AxisName, Groups: AxisName, Le: M>(
    device: &mut Device,
    win_scores: WinScores<Tiles, KvHeads, Groups>,
    lse_view: DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Le>,
) -> (
    WinWeights<Tiles, KvHeads, Groups>,
    Stat<Tiles, KvHeads, Groups>,
) {
    let flat: WinFlat<f32, Tiles, KvHeads, Groups> = unsafe { win_scores.reshape() };
    let lse_vrf: StatVrf<Tiles, KvHeads, Groups> = device
        .sub
        .begin(lse_view)
        .fetch::<m![{ Symbol<Tiles> }, Rows % 8], m![1 # 8]>()
        .collect::<m![{ Symbol<Tiles> }, Rows % 8], m![1 # 8]>()
        .to_vrf();
    let flat_w: WinFlat<bf16, Tiles, KvHeads, Groups> = device
        .main
        .begin(flat.view())
        .fetch::<m![{ Symbol<Tiles> }, Rows % 8, { Keys<Half> } / 8], m![{ Keys<Half> } % 8]>()
        .collect::<m![{ Symbol<Tiles> }, Rows % 8, { Keys<Half> } / 8], m![{ Keys<Half> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
        .vector_narrow_split::<
            m![{ Symbol<Tiles> }, Rows % 8, { Keys<Half> } / 4],
            m![{ Keys<Half> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(state::PRESENT, &lse_vrf))
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<
            m![{ Symbol<Tiles> }, Rows % 8, { Keys<Half> } / 8],
            m![{ Keys<Half> } % 8],
        >()
        .vector_final()
        .cast::<bf16, m![{ Keys<Half> } % 8 # 16]>()
        .commit_trim::<m![{ Keys<Half> } % 8]>()
        .commit();
    drop(lse_vrf);
    let dl = Module::forward(&history::Totals::<Half>(PhantomData), &mut *device, &flat_w);
    let weights: WinWeights<Tiles, KvHeads, Groups> = unsafe { flat_w.reshape() };
    (weights, dl)
}

pub(super) fn attend_pair_fresh<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    All: AxisName,
    W: AxisName,
>(
    device: &mut Device,
    input: &Input<'_, KvHeads, Groups, Head, All, W>,
    row0: usize,
    record: Record,
) -> (
    history::Group<KvHeads, Groups, Head, TilePair>,
    state::Carry<KvHeads, Groups, Head, TilePair>,
    state::Running<KvHeads, Groups, TilePair>,
) {
    let queries: history::Group<KvHeads, Groups, Head, TilePair> = unsafe {
        input
            .query
            .view()
            .tile::<m![All], 1024, m![All = 1024 # All, KvHeads, Groups, Head]>(row0)
            .reshape::<Chip, m![{ Symbol<TilePair> } # (All / Rows), Rows, KvHeads, Groups, Head]>()
    }
    .to_dm(&mut device.tdma);
    let diag_dm = load_diag_bias(device, input);
    let keys0_dm = load_keys_dm(device, input.key, row0);
    let keys0 = switch_keys(device, keys0_dm);
    let scores0 = score_causal_8(device, &queries, &keys0, &diag_dm, input.attention.scale);
    drop(keys0);
    let val0_dm = load_vals_dm(device, input.value, row0);
    let (w0, m0, l0) = softmax_safe(device, scores0);
    let val0_t = transpose_vals(device, val0_dm);
    let mut keys1_dm = load_keys_dm(device, input.key, row0 + 512);
    // NaN in a row past the chunk's last survives a mask and a zero weight, so those keys and
    // values are zero; a pair holds them only in its last tile.
    let ended = (input.causal, record.last());
    for _ in 0..record.cut(TilePair::SIZE - 1) {
        cut_window(device, (input.key, row0 + 512), ended)
            .view()
            .to_dm_view(&mut device.tdma, keys1_dm.view_mut());
    }
    let pv0 = weigh_window_dims(device, &w0, &val0_t);
    drop(w0);
    drop(val0_t);
    let lse0 = lse_from_ml(device, &m0, &l0);
    drop(m0);

    let keys1 = switch_keys(device, keys1_dm);
    let scores1 = score_causal_4(device, &queries, &keys1, &diag_dm, input.attention.scale);
    drop(keys1);
    drop(diag_dm);
    let mut val1_dm = load_vals_dm(device, input.value, row0 + 512);
    for _ in 0..record.cut(TilePair::SIZE - 1) {
        cut_window(device, (input.value, row0 + 512), ended)
            .view()
            .to_dm_view(&mut device.tdma, val1_dm.view_mut());
    }
    let lse0_h1 = unsafe {
        lse0.view().reshape::<
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Rows % 8, 1 # 8],
        >()
    }
    .tile::<m![{ Symbol<Halves> }], 1, HalfOf<m![1 # 8]>>(1);
    let (w1, dl1) = softmax_lse(device, scores1, lse0_h1.clone());
    let val1_t = transpose_vals(device, val1_dm);
    let pv1 = weigh_window_dims(device, &w1, &val1_t);
    drop(w1);
    drop(val1_t);

    let mut carry = state::Carry::<KvHeads, Groups, Head, TilePair>::new();
    let mut running = state::Running::<KvHeads, Groups, TilePair>::new();

    let l0_h0 = unsafe {
        l0.view().reshape::<
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Rows % 8, 1 # 8],
        >()
    }
    .tile::<m![{ Symbol<Halves> }], 1, HalfOf<m![1 # 8]>>(0);
    let inv_l0_h0: StatVrf<TileGroup, KvHeads, Groups> = device
        .sub
        .begin(l0_h0)
        .fetch::<m![{ Symbol<TileGroup> }, Rows % 8], m![1 # 8]>()
        .collect::<m![{ Symbol<TileGroup> }, Rows % 8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-30f32)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let pv0_h0 = unsafe {
        pv0.view().reshape::<
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Rows % 8 / 2, Head / 32, Head % 32 / 8, Rows % 2, Head % 8],
        >()
    }
    .tile::<
        m![{ Symbol<Halves> }],
        1,
        m![{ Symbol<Halves> } = 1 # ({ Symbol<Halves> }), { Symbol<TileGroup> }, Rows % 8 / 2, Head / 32, Head % 32 / 8, Rows % 2, Head % 8],
    >(0);
    let carry_h0_dst = unsafe {
        carry.view_mut().reshape::<
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Rows % 8, Head],
        >()
    }
    .tile::<m![{ Symbol<Halves> }], 1, HalfSlot<m![Head]>>(0);
    device
        .main
        .begin(pv0_h0)
        .fetch::<m![{ Symbol<TileGroup> }, Rows % 8 / 2, Rows % 2, Head / 32, Head % 32 / 8], m![Head % 8]>()
        .collect::<m![{ Symbol<TileGroup> }, Rows % 8, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Symbol<TileGroup> }, Rows % 8, Head / 8, Head % 8 / 4], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_l0_h0)
        .vector_widen_concat::<m![{ Symbol<TileGroup> }, Rows % 8, Head / 8], m![Head % 8]>()
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit_view(carry_h0_dst);
    drop(inv_l0_h0);

    let lse0_h0 = unsafe {
        lse0.view().reshape::<
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Rows % 8, 1 # 8],
        >()
    }
    .tile::<m![{ Symbol<Halves> }], 1, HalfOf<m![1 # 8]>>(0);
    let run_h0_dst = unsafe {
        running.view_mut().reshape::<
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Rows % 8, 1 # 8],
        >()
    }
    .tile::<m![{ Symbol<Halves> }], 1, HalfSlot<m![1 # 8]>>(0);
    device
        .main
        .begin(lse0_h0)
        .fetch::<m![{ Symbol<TileGroup> }, Rows % 8], m![1 # 8]>()
        .collect::<m![{ Symbol<TileGroup> }, Rows % 8], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit_view(run_h0_dst);

    let denom: Stat<TileGroup, KvHeads, Groups> = device
        .main
        .begin(dl1.view())
        .fetch::<m![{ Symbol<TileGroup> }, Rows % 8], m![1 # 8]>()
        .collect::<m![{ Symbol<TileGroup> }, Rows % 8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, 1.0f32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(dl1);
    let lse0_h1_vrf: StatVrf<TileGroup, KvHeads, Groups> = device
        .sub
        .begin(lse0_h1)
        .fetch::<m![{ Symbol<TileGroup> }, Rows % 8], m![1 # 8]>()
        .collect::<m![{ Symbol<TileGroup> }, Rows % 8], m![1 # 8]>()
        .to_vrf();
    let run_h1_dst = unsafe {
        running.view_mut().reshape::<
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Rows % 8, 1 # 8],
        >()
    }
    .tile::<m![{ Symbol<Halves> }], 1, HalfSlot<m![1 # 8]>>(1);
    device
        .main
        .begin(denom.view())
        .fetch::<m![{ Symbol<TileGroup> }, Rows % 8], m![1 # 8]>()
        .collect::<m![{ Symbol<TileGroup> }, Rows % 8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Log)
        .vector_fp_binary(FpBinaryOp::AddF, &lse0_h1_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit_view(run_h1_dst);
    drop(lse0_h1_vrf);

    let l0_h1 = unsafe {
        l0.view().reshape::<
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Rows % 8, 1 # 8],
        >()
    }
    .tile::<m![{ Symbol<Halves> }], 1, HalfOf<m![1 # 8]>>(1);
    let w_new: StatVrf<TileGroup, KvHeads, Groups> = device
        .sub
        .begin(denom.view())
        .fetch::<m![{ Symbol<TileGroup> }, Rows % 8], m![1 # 8]>()
        .collect::<m![{ Symbol<TileGroup> }, Rows % 8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let w_old: StatVrf<TileGroup, KvHeads, Groups> = device
        .main
        .begin(l0_h1)
        .fetch::<m![{ Symbol<TileGroup> }, Rows % 8], m![1 # 8]>()
        .collect::<m![{ Symbol<TileGroup> }, Rows % 8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, &w_new)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    drop(denom);

    let pv0_h1 = unsafe {
        pv0.view().reshape::<
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Rows % 8 / 2, Head / 32, Head % 32 / 8, Rows % 2, Head % 8],
        >()
    }
    .tile::<
        m![{ Symbol<Halves> }],
        1,
        m![{ Symbol<Halves> } = 1 # ({ Symbol<Halves> }), { Symbol<TileGroup> }, Rows % 8 / 2, Head / 32, Head % 32 / 8, Rows % 2, Head % 8],
    >(1)
    .unpad::<m![{ Symbol<TileGroup> }, Rows % 8 / 2, Head / 32, Head % 32 / 8, Rows % 2, Head % 8]>();
    let carry_h1_dst = unsafe {
        carry.view_mut().reshape::<
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Rows % 8, Head],
        >()
    }
    .tile::<m![{ Symbol<Halves> }], 1, HalfSlot<m![Head]>>(1);
    device
        .main
        .begin_interleaved::<Summand, _, _, _, _, _>(pv0_h1, pv1.view())
        .fetch::<
            m![{ Symbol<TileGroup> }, Rows % 8 / 2, Rows % 2, Head / 32, Head % 32 / 8, Summand],
            m![Head % 8],
        >()
        .collect::<m![{ Symbol<TileGroup> }, Rows % 8, Head / 8, Summand], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Summand, m![{ Symbol<TileGroup> }, Rows % 8, Head / 8]>()
        .vector_narrow_split::<
            m![{ Symbol<TileGroup> }, Rows % 8, Head / 8, Head % 8 / 4],
            m![Head % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_old, ())
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), (), &w_new)
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![{ Symbol<TileGroup> }, Rows % 8, Head / 8], m![Head % 8]>()
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit_view(carry_h1_dst);
    drop(w_old);
    drop(w_new);

    (queries, carry, running)
}
