use super::*;
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::contramap::{Columns, Fill, SwitchConfig};
use crate::primitives::order::{Lanes as _, Packets};
use crate::primitives::reduce::Along;
use crate::primitives::tag;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{
    Contract, Map, Reduce, Transport, ZipWith, contract, contramap, map, reduce, zip_with,
};
use crate::tensor::{alloc, hbm, view};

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
    m![{ Symbol<Tiles> }, Row % 8, Panels4, Cache],
>;
type WinWeights<Tiles, KvHeads, Groups> = DmTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Symbol<Tiles> }, Row % 8, Panels4, Cache],
>;
type WinFlat<D, Tiles, KvHeads, Groups> = DmTensor<
    D,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Symbol<Tiles> }, Row % 8, { Keys<Half> }],
>;
type AccF32<Tiles, KvHeads, Groups, Head> = DmTensor<
    f32,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![
        { Symbol<Tiles> },
        Row % 8 / 2,
        Head / 32,
        Head % 32 / 8,
        Row % 2,
        Head % 8
    ],
>;
type Stat<Tiles, KvHeads, Groups> = state::Running<KvHeads, Groups, Tiles>;
type StatVrf<Tiles, KvHeads, Groups> = VrfTensor<
    f32,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Symbol<Tiles> }, Row % 8, 1 # 8],
>;
type DiagBias<KvHeads, Groups> =
    DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Row % 8, Cache]>;

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName, All: AxisName, W: AxisName>
    Input<'_, KvHeads, Groups, Head, All, W>
{
    #[inline(always)]
    fn bias(&self, device: &mut Device) -> DiagBias<KvHeads, Groups> {
        let diag_i8 = self.diagonal(device);
        let visible: VrfTensor<
            i4,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![Row % 8, Cache],
        > = map(
            device,
            Map::<VrfTensor<i4, _, _, _, _>>::tags([
                Cmp::Equal(0i32),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]),
            diag_i8.view(),
        );
        let mut zeros = alloc::<DiagBias<KvHeads, Groups>>();
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            (Fill::<0>, zeros.view_mut()),
        );
        let bias = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, visible| {
                x.tagged(visible)
                    .fp(|x| x.add(tag::imm(state::PRESENT, f32::NEG_INFINITY)))
            }),
            (zeros.view(), &visible),
        );
        drop(visible);
        bias
    }
}

impl<KvHeads: AxisName, Head: AxisName> Cached<KvHeads, Head> {
    #[inline(always)]
    fn window_keys<All: AxisName>(
        device: &mut Device,
        key: &HbmTensor<bf16, Chip, m![All, KvHeads, Head]>,
        row: usize,
    ) -> WinKeys<KvHeads, Head> {
        contramap::<WinKeys<KvHeads, Head>, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<
                HbmTensorView<_, Chip, m![Panels4 # (All / Cache), Cache, KvHeads, Head]>,
                _,
            >(view::tile::<
                m![All],
                512,
                m![All = 512 # All, KvHeads, Head],
                _,
            >(key.view(), row)),
        )
    }

    #[inline(always)]
    fn switch(device: &mut Device, keys: WinKeys<KvHeads, Head>) -> SwitchedWinKeys<KvHeads, Head> {
        contramap::<
            DmTensor<_, _, _, fresh::Switched<KvHeads, Head>, _>,
            { Transport::Switch(Tu::Main) },
            Packets<
                m![Panels4, Cache % 2, Head % 32 / 16, Cache / 2 % 4],
                m![Head % 16],
                m![Head % 16],
                m![Panels4, Cache % 2, Head / 16],
                m![Head % 16],
            >,
            _,
        >(
            &mut *device,
            (
                keys.view(),
                SwitchConfig::InterTranspose {
                    slice1: 4,
                    slice0: 1,
                    time0: 2,
                },
            ),
        )
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Scoring<KvHeads, Groups, Head> {
    #[inline(always)]
    fn panel(
        device: &mut Device,
        switched: &SwitchedWinKeys<KvHeads, Head>,
        panel: usize,
    ) -> fresh::Keys<KvHeads, Groups, Head> {
        Scoring::<_, Groups, _>::register_keys(
            device,
            view::tile::<m![Panels4], 1, m![Panels4 = 1 # Panels4, Cache % 8, Head % 32], _>(
                switched.view(),
                panel,
            ),
        )
    }
}

impl<KvHeads: AxisName, Head: AxisName> Cached<KvHeads, Head> {
    #[inline(always)]
    fn window_values<All: AxisName>(
        device: &mut Device,
        value: &HbmTensor<bf16, Chip, m![All, KvHeads, Head]>,
        row: usize,
    ) -> WinValsDims<KvHeads, Head> {
        contramap::<WinValsDims<KvHeads, Head>, { Transport::Tdma }, (), _>(
            device,
            view::relabel::<
                HbmTensorView<_, Chip, m![Panels4 # (All / Cache), Cache, KvHeads, Head]>,
                _,
            >(view::tile::<
                m![All],
                512,
                m![All = 512 # All, KvHeads, Head],
                _,
            >(value.view(), row)),
        )
    }

    /// The four panels of `rows` from row `row`, the fourth zero past its row `last`.
    #[inline(always)]
    fn cut_four<All: AxisName>(
        device: &mut Device,
        (rows, row): (&HbmTensor<bf16, Chip, m![All, KvHeads, Head]>, usize),
        ended: (&Causal, usize),
    ) -> HbmTensor<bf16, Chip, m![Panels4, Cache, KvHeads, Head]> {
        let zeroed =
            Cached::<KvHeads, Head>::cut(&mut *device, Cache::rows(rows, row + 384), ended);
        let mut window = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::relabel::<
                    HbmTensorView<_, Chip, m![Panels4 # (All / Cache), Cache, KvHeads, Head]>,
                    _,
                >(view::tile::<
                    m![All],
                    512,
                    m![All = 512 # All, KvHeads, Head],
                    _,
                >(rows.view(), row)),
                window.view_mut(),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                zeroed.view(),
                view::tile::<m![Panels4], 1, m![Panels4 = 1 #{!} Panels4, Cache, KvHeads, Head], _>(
                    window.view_mut(),
                    3,
                ),
            ),
        );
        window
    }

    #[inline(always)]
    fn transpose(
        device: &mut Device,
        vals: WinValsDims<KvHeads, Head>,
    ) -> TransposedValsDims<KvHeads, Head> {
        contramap::<
            _,
            { Transport::Te(Tu::Main) },
            Columns<bf16, m![Head / 32], m![Head % 16], m![Cache % 16]>,
            _,
        >(device, vals.view())
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Scoring<KvHeads, Groups, Head> {
    #[inline(always)]
    fn window_channels(
        device: &mut Device,
        val_t: &TransposedValsDims<KvHeads, Head>,
        d: usize,
    ) -> PeDimsTrf<KvHeads, Groups, Head> {
        contramap::<
            TrfTensor<_, _, _, _, _, _>,
            { Transport::Switch(Tu::Sub) },
            Packets<
                m![Head % 8, Head % 16 / 8, Head % 32 / 16, Panels4, Cache / 16],
                m![Cache % 16],
                m![Cache % 16],
                m![Head % 8, Head % 16 / 8],
                m![Cache % 16],
            >,
            _,
        >(
            device,
            (
                view::tile::<
                    m![Head / 32],
                    1,
                    m![Head / 32 = 1 # (Head / 32), Head % 16, Cache % 16],
                    _,
                >(val_t.view(), d),
                SwitchConfig::Broadcast01 {
                    slice1: 8,
                    slice0: 8,
                    time0: 1,
                },
            ),
        )
    }

    #[inline(always)]
    fn weigh_channels<Tiles: AxisName>(
        device: &mut Device,
        weights: &WinWeights<Tiles, KvHeads, Groups>,
        v_trf: &PeDimsTrf<KvHeads, Groups, Head>,
        out: &mut AccF32<Tiles, KvHeads, Groups, Head>,
        d: usize,
    ) {
        contract(
            device,
            Contract::<
                AccF32<Tiles, KvHeads, Groups, Head>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![{ Symbol<Tiles> }, Row % 8 / 2, Panels4, Cache / 16, Row % 2],
                        m![Cache % 16],
                        m![Cache % 16],
                        m![{ Symbol<Tiles> }, Row % 8 / 2, Panels4, Cache / 16],
                        m![Row % 2, Cache % 16],
                    >,
                    Packets<
                        m![
                            { Symbol<Tiles> },
                            Row % 8 / 2,
                            Panels4,
                            Cache / 16,
                            Head % 32 / 16,
                            Head % 16 / 8
                        ],
                        m![Row % 2, Cache % 16],
                    >,
                    Packets<
                        m![{ Symbol<Tiles> }, Row % 8 / 2, Head % 32 / 16, Head % 16 / 8],
                        m![Row % 2],
                    >,
                    Packets<
                        m![
                            { Symbol<Tiles> },
                            Row % 8 / 2,
                            Head % 32 / 16,
                            Head % 16 / 8,
                            Row % 2
                        ],
                        m![Head % 8],
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| x.plain()),
            (
                weights.view(),
                v_trf,
                view::tile::<
                    m![Head / 32],
                    1,
                    m![ { Symbol<Tiles> }, Row % 8 / 2, Head / 32 = 1 #{!} (Head / 32), Head % 32 / 8, Row % 2, Head % 8 ],
                    _,
                >(out.view_mut(), d),
            ),
        );
    }

    #[inline(always)]
    fn weigh_four<Tiles: AxisName>(
        device: &mut Device,
        weights: &WinWeights<Tiles, KvHeads, Groups>,
        val_t: &TransposedValsDims<KvHeads, Head>,
    ) -> AccF32<Tiles, KvHeads, Groups, Head> {
        let mut out = alloc::<AccF32<Tiles, KvHeads, Groups, Head>>();
        let v0 = Scoring::<KvHeads, Groups, Head>::window_channels(device, val_t, 0);
        let v1 = Scoring::<KvHeads, Groups, Head>::window_channels(device, val_t, 1);
        Scoring::weigh_channels(device, weights, &v0, &mut out, 0);
        drop(v0);
        let v2 = Scoring::<KvHeads, Groups, Head>::window_channels(device, val_t, 2);
        Scoring::weigh_channels(device, weights, &v1, &mut out, 1);
        drop(v1);
        let v3 = Scoring::<KvHeads, Groups, Head>::window_channels(device, val_t, 3);
        Scoring::weigh_channels(device, weights, &v2, &mut out, 2);
        drop(v2);
        Scoring::weigh_channels(device, weights, &v3, &mut out, 3);
        drop(v3);
        out
    }

    #[inline(always)]
    fn score_one<Tiles: AxisName, Qe: M>(
        device: &mut Device,
        q_tile: DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Qe>,
        k_trf: &fresh::Keys<KvHeads, Groups, Head>,
        scale: f32,
        diag_vrf: Option<
            &VrfTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Row % 8, Cache]>,
        >,
        out: &mut WinScores<Tiles, KvHeads, Groups>,
        (t, p): (usize, usize),
    ) {
        let dst = view::tile::<
            m![Panels4],
            1,
            m![ { Symbol<Tiles> } = 1 #{!} ({ Symbol<Tiles> }), Row % 8, Panels4 = 1 #{!} Panels4, Cache ],
            _,
        >(
            view::tile::<
                m![{ Symbol<Tiles> }],
                1,
                m![{ Symbol<Tiles> } = 1 #{!} ({ Symbol<Tiles> }), Row % 8, Panels4, Cache],
                _,
            >(out.view_mut(), t),
            p,
        );
        type ScoreOrder<Head> = Nest<
            Packets<
                m![Row % 8 / 2, Cache / 8 % 8, Head / 16, Row % 2],
                m![Head % 16],
                m![Head % 16],
                m![Row % 8 / 2, Cache / 8 % 8, Head / 16],
                m![Row % 2, Head % 16],
            >,
            Packets<m![Row % 8 / 2, Cache / 8 % 8, Head / 16, Cache / 64], m![Row % 2, Head % 16]>,
            Packets<m![Row % 8 / 2, Cache / 8 % 8, Cache / 64], m![Row % 2]>,
            Packets<m![Row % 8 / 2, Cache / 8 % 8, Cache / 64, Row % 2], m![Cache % 8]>,
        >;
        if let Some(bias) = diag_vrf {
            contract(
                device,
                Contract::<
                    DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![1]>,
                    { Transport::Direct(Tu::Main) },
                    ScoreOrder<Head>,
                >::then(LaneMode::Interleaved, |x| {
                    x.scale(scale).plain().plus(bias)
                }),
                (q_tile, k_trf, dst),
            );
        } else {
            contract(
                device,
                Contract::<
                    DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![1]>,
                    { Transport::Direct(Tu::Main) },
                    ScoreOrder<Head>,
                >::then(LaneMode::Interleaved, |x| x.scale(scale)),
                (q_tile, k_trf, dst),
            );
        }
    }
}

impl<KvHeads: AxisName, Groups: AxisName> Queried<KvHeads, Groups> {
    #[inline(always)]
    fn bar<Tiles: AxisName>(
        device: &mut Device,
        diag_dm: &DiagBias<KvHeads, Groups>,
        scores: &mut WinScores<Tiles, KvHeads, Groups>,
        t: usize,
        p: usize,
    ) {
        zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, m![Row % 8, Cache]>>::eights(|x, ()| {
                x.plain().min(f32::NEG_INFINITY)
            }),
            (
                diag_dm.view(),
                (),
                view::tile::<
                    m![Panels4],
                    1,
                    m![{ Symbol<Tiles> } = 1 #{!} ({ Symbol<Tiles> }), Row % 8, Panels4 = 1 #{!} Panels4, Cache],
                    _,
                >(
                    view::tile::<
                        m![{ Symbol<Tiles> }],
                        1,
                        m![{ Symbol<Tiles> } = 1 #{!} ({ Symbol<Tiles> }), Row % 8, Panels4, Cache],
                        _,
                    >(scores.view_mut(), t),
                    p,
                ),
            ),
        );
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Scoring<KvHeads, Groups, Head> {
    #[inline(always)]
    fn score_tail<Tiles: AxisName, R: AxisName, const N: usize>(
        device: &mut Device,
        q_all: &history::Group<KvHeads, Groups, Head, TilePair>,
        k_trf: &fresh::Keys<KvHeads, Groups, Head>,
        scale: f32,
        out: &mut WinScores<Tiles, KvHeads, Groups>,
        (q_start, dst_start, p): (usize, usize, usize),
    ) {
        let q_slice = view::relabel::<
            DmTensorView<
                _,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<R> } # ({ Symbol<TilePair> }), Row % 8, Head],
            >,
            _,
        >(view::tile::<
            m![{ Symbol<TilePair> }],
            N,
            m![{ Symbol<TilePair> } = { N } # ({ Symbol<TilePair> }), Row % 8, Head],
            _,
        >(q_all.view(), q_start));
        let dst = view::relabel::<
            DmTensorViewMut<
                _,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<R> } #{!} ({ Symbol<Tiles> }), Row % 8, Panels4 = 1 #{!} Panels4, Cache],
            >,
            _,
        >(view::tile::<
            m![Panels4],
            1,
            m![ { Symbol<Tiles> } = { N } #{!} ({ Symbol<Tiles> }), Row % 8, Panels4 = 1 #{!} Panels4, Cache ],
            _,
        >(
            view::tile::<
                m![{ Symbol<Tiles> }],
                N,
                m![{ Symbol<Tiles> } = { N } #{!} ({ Symbol<Tiles> }), Row % 8, Panels4, Cache],
                _,
            >(out.view_mut(), dst_start),
            p,
        ));
        contract(
            device,
            Contract::<
                DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![1]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![{ Symbol<R> }, Row % 8 / 2, Cache / 8 % 8, Head / 16, Row % 2],
                        m![Head % 16],
                        m![Head % 16],
                        m![{ Symbol<R> }, Row % 8 / 2, Cache / 8 % 8, Head / 16],
                        m![Row % 2, Head % 16],
                    >,
                    Packets<
                        m![{ Symbol<R> }, Row % 8 / 2, Cache / 8 % 8, Head / 16, Cache / 64],
                        m![Row % 2, Head % 16],
                    >,
                    Packets<m![{ Symbol<R> }, Row % 8 / 2, Cache / 8 % 8, Cache / 64], m![Row % 2]>,
                    Packets<
                        m![{ Symbol<R> }, Row % 8 / 2, Cache / 8 % 8, Cache / 64, Row % 2],
                        m![Cache % 8],
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| x.scale(scale)),
            (q_slice, k_trf, dst),
        );
    }

    #[inline(always)]
    fn score_eight(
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
            m![Row % 8, Cache],
        > = contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            diag_dm.view(),
        );
        let mut scores = alloc::<WinScores<TilePair, KvHeads, Groups>>();
        let q_t = |t: usize| {
            view::tile::<m![{ Symbol<TilePair> }], 1, m![{ TileOf<TilePair> }, Row % 8, Head], _>(
                q_all.view(),
                t,
            )
        };

        let k0 = Scoring::<KvHeads, Groups, Head>::panel(device, switched, 0);
        let k1 = Scoring::<KvHeads, Groups, Head>::panel(device, switched, 1);
        Scoring::score_one(
            device,
            q_t(0),
            &k0,
            scale,
            Some(&diag_vrf),
            &mut scores,
            (0, 0),
        );
        Scoring::score_tail::<TilePair, Tail7, 7>(
            device,
            q_all,
            &k0,
            scale,
            &mut scores,
            (1, 1, 0),
        );
        drop(k0);

        let k2 = Scoring::<KvHeads, Groups, Head>::panel(device, switched, 2);
        Queried::bar(device, diag_dm, &mut scores, 0, 1);
        Scoring::score_one(
            device,
            q_t(1),
            &k1,
            scale,
            Some(&diag_vrf),
            &mut scores,
            (1, 1),
        );
        Scoring::score_tail::<TilePair, Tail6, 6>(
            device,
            q_all,
            &k1,
            scale,
            &mut scores,
            (2, 2, 1),
        );
        drop(k1);

        let k3 = Scoring::<KvHeads, Groups, Head>::panel(device, switched, 3);
        Queried::bar(device, diag_dm, &mut scores, 0, 2);
        Queried::bar(device, diag_dm, &mut scores, 1, 2);
        Scoring::score_one(
            device,
            q_t(2),
            &k2,
            scale,
            Some(&diag_vrf),
            &mut scores,
            (2, 2),
        );
        Scoring::score_tail::<TilePair, Tail5, 5>(
            device,
            q_all,
            &k2,
            scale,
            &mut scores,
            (3, 3, 2),
        );
        drop(k2);

        Queried::bar(device, diag_dm, &mut scores, 0, 3);
        Queried::bar(device, diag_dm, &mut scores, 1, 3);
        Queried::bar(device, diag_dm, &mut scores, 2, 3);
        Scoring::score_one(
            device,
            q_t(3),
            &k3,
            scale,
            Some(&diag_vrf),
            &mut scores,
            (3, 3),
        );
        Scoring::score_tail::<TilePair, TileGroup, 4>(
            device,
            q_all,
            &k3,
            scale,
            &mut scores,
            (4, 4, 3),
        );
        drop(k3);
        drop(diag_vrf);
        scores
    }

    #[inline(always)]
    fn score_four(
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
            m![Row % 8, Cache],
        > = contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            diag_dm.view(),
        );
        let mut scores = alloc::<WinScores<TileGroup, KvHeads, Groups>>();
        let q_t = |t: usize| {
            view::tile::<m![{ Symbol<TilePair> }], 1, m![{ TileOf<TilePair> }, Row % 8, Head], _>(
                q_all.view(),
                4 + t,
            )
        };
        let k0 = Scoring::<KvHeads, Groups, Head>::panel(device, switched, 0);
        let k1 = Scoring::<KvHeads, Groups, Head>::panel(device, switched, 1);
        Scoring::score_one(
            device,
            q_t(0),
            &k0,
            scale,
            Some(&diag_vrf),
            &mut scores,
            (0, 0),
        );
        Scoring::score_tail::<TileGroup, Tail3, 3>(
            device,
            q_all,
            &k0,
            scale,
            &mut scores,
            (5, 1, 0),
        );
        drop(k0);

        let k2 = Scoring::<KvHeads, Groups, Head>::panel(device, switched, 2);
        Queried::bar(device, diag_dm, &mut scores, 0, 1);
        Scoring::score_one(
            device,
            q_t(1),
            &k1,
            scale,
            Some(&diag_vrf),
            &mut scores,
            (1, 1),
        );
        Scoring::score_tail::<TileGroup, Tail2, 2>(
            device,
            q_all,
            &k1,
            scale,
            &mut scores,
            (6, 2, 1),
        );
        drop(k1);

        let k3 = Scoring::<KvHeads, Groups, Head>::panel(device, switched, 3);
        Queried::bar(device, diag_dm, &mut scores, 0, 2);
        Queried::bar(device, diag_dm, &mut scores, 1, 2);
        Scoring::score_one(
            device,
            q_t(2),
            &k2,
            scale,
            Some(&diag_vrf),
            &mut scores,
            (2, 2),
        );
        Scoring::score_one(device, q_t(3), &k2, scale, None, &mut scores, (3, 2));
        drop(k2);

        Queried::bar(device, diag_dm, &mut scores, 0, 3);
        Queried::bar(device, diag_dm, &mut scores, 1, 3);
        Queried::bar(device, diag_dm, &mut scores, 2, 3);
        Scoring::score_one(
            device,
            q_t(3),
            &k3,
            scale,
            Some(&diag_vrf),
            &mut scores,
            (3, 3),
        );
        drop(k3);
        drop(diag_vrf);
        scores
    }
}

impl<KvHeads: AxisName, Groups: AxisName> Queried<KvHeads, Groups> {
    #[inline(always)]
    fn softmax_safe<Tiles: AxisName>(
        device: &mut Device,
        win_scores: WinScores<Tiles, KvHeads, Groups>,
    ) -> (
        WinWeights<Tiles, KvHeads, Groups>,
        Stat<Tiles, KvHeads, Groups>,
        Stat<Tiles, KvHeads, Groups>,
    ) {
        let flat: WinFlat<f32, Tiles, KvHeads, Groups> = view::relabel(win_scores);
        let m: Stat<Tiles, KvHeads, Groups> = reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                Stat<Tiles, KvHeads, Groups>,
                Along<
                    <Half as Panel>::Keys,
                    Packets<
                        m![{ Symbol<Tiles> }, Row % 8, { Keys<Half> } / 8],
                        m![{ Keys<Half> } % 8],
                    >,
                    m![{ Symbol<Tiles> }, Row % 8],
                >,
            >::on(|x| x.fours(), |m| m.pad()),
            flat.view(),
        );
        let (weights, l) = Queried::softmax_flat(device, flat, m.view());
        (weights, m, l)
    }

    #[inline(always)]
    fn log_sum<Tiles: AxisName>(
        device: &mut Device,
        m: &Stat<Tiles, KvHeads, Groups>,
        l: &Stat<Tiles, KvHeads, Groups>,
    ) -> Stat<Tiles, KvHeads, Groups> {
        let m_vrf: StatVrf<Tiles, KvHeads, Groups> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                m.view(),
            );
        zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, m_vrf| {
                x.plain().first().ln().add(m_vrf).pad()
            }),
            (l.view(), &m_vrf),
        )
    }

    #[inline(always)]
    fn softmax_flat<Tiles: AxisName, Le: M>(
        device: &mut Device,
        flat: WinFlat<f32, Tiles, KvHeads, Groups>,
        base: DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Le>,
    ) -> (
        WinWeights<Tiles, KvHeads, Groups>,
        Stat<Tiles, KvHeads, Groups>,
    ) {
        let base_vrf: StatVrf<Tiles, KvHeads, Groups> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, base,
            );
        let flat_w: WinFlat<bf16, Tiles, KvHeads, Groups> = zip_with(
            device,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, base_vrf| {
                x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                    .fp(|x| x.sub(tag::reg(state::PRESENT, base_vrf)).exp())
            }),
            (flat.view(), &base_vrf),
        );
        drop(base_vrf);
        let l = Queried::totals::<Half, _>(device, &flat_w);
        let weights: WinWeights<Tiles, KvHeads, Groups> = view::relabel(flat_w);
        (weights, l)
    }

    #[inline(always)]
    fn softmax_lse<Tiles: AxisName, Le: M>(
        device: &mut Device,
        win_scores: WinScores<Tiles, KvHeads, Groups>,
        lse_view: DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Le>,
    ) -> (
        WinWeights<Tiles, KvHeads, Groups>,
        Stat<Tiles, KvHeads, Groups>,
    ) {
        let flat: WinFlat<f32, Tiles, KvHeads, Groups> = view::relabel(win_scores);
        Queried::softmax_flat(device, flat, lse_view)
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName, All: AxisName, W: AxisName>
    Input<'_, KvHeads, Groups, Head, All, W>
{
    #[inline(always)]
    pub(super) fn attend_fresh(
        &self,
        device: &mut Device,
        row0: usize,
        record: Record,
    ) -> (
        history::Group<KvHeads, Groups, Head, TilePair>,
        state::Carry<KvHeads, Groups, Head, TilePair>,
        state::Running<KvHeads, Groups, TilePair>,
    ) {
        let queries = contramap::<
            history::Group<KvHeads, Groups, Head, TilePair>,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::relabel::<
                HbmTensorView<
                    _,
                    Chip,
                    m![{ Symbol<TilePair> } # (All / Row), Row, KvHeads, Groups, Head],
                >,
                _,
            >(view::tile::<
                m![All],
                1024,
                m![All = 1024 # All, KvHeads, Groups, Head],
                _,
            >(self.query.view(), row0)),
        );
        let diag_dm = self.bias(device);
        let keys0_dm = Cached::window_keys(device, self.key, row0);
        let keys0 = Cached::switch(device, keys0_dm);
        let scores0 =
            Scoring::score_eight(device, &queries, &keys0, &diag_dm, self.attention.scale);
        drop(keys0);
        let val0_dm = Cached::window_values(device, self.value, row0);
        let (w0, m0, l0) = Queried::softmax_safe(device, scores0);
        let val0_t = Cached::transpose(device, val0_dm);
        let mut keys1_dm = Cached::window_keys(device, self.key, row0 + 512);
        // NaN in a row past the chunk's last survives a mask and a zero weight, so those keys and
        // values are zero; a pair holds them only in its last tile.
        let ended = (self.causal, record.last());
        for _ in 0..record.cut(TilePair::SIZE - 1) {
            let window = Cached::cut_four(device, (self.key, row0 + 512), ended);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (window.view(), keys1_dm.view_mut()),
            );
        }
        let pv0 = Scoring::weigh_four(device, &w0, &val0_t);
        drop(w0);
        drop(val0_t);
        let lse0 = Queried::log_sum(device, &m0, &l0);
        drop(m0);

        let keys1 = Cached::switch(device, keys1_dm);
        let scores1 = Scoring::score_four(device, &queries, &keys1, &diag_dm, self.attention.scale);
        drop(keys1);
        drop(diag_dm);
        let mut val1_dm = Cached::window_values(device, self.value, row0 + 512);
        for _ in 0..record.cut(TilePair::SIZE - 1) {
            let window = Cached::cut_four(device, (self.value, row0 + 512), ended);
            contramap::<_, { Transport::Tdma }, (), _>(device, (window.view(), val1_dm.view_mut()));
        }
        fn stat_half<'a, KvHeads: AxisName, Groups: AxisName>(
            stat: &'a Stat<TilePair, KvHeads, Groups>,
            h: usize,
        ) -> DmTensorView<'a, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, HalfOf<m![1 # 8]>>
        {
            view::tile::<m![{ Symbol<Halves> }], 1, HalfOf<m![1 # 8]>, _>(
                view::relabel::<
                    DmTensorView<
                        _,
                        Chip,
                        Cluster<KvHeads>,
                        Slice<KvHeads, Groups>,
                        m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Row % 8, 1 # 8],
                    >,
                    _,
                >(stat.view()),
                h,
            )
        }
        fn stat_mut<'a, KvHeads: AxisName, Groups: AxisName>(
            stat: &'a mut Stat<TilePair, KvHeads, Groups>,
            h: usize,
        ) -> DmTensorViewMut<
            'a,
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            HalfSlot<m![1 # 8]>,
        > {
            view::tile::<m![{ Symbol<Halves> }], 1, HalfSlot<m![1 # 8]>, _>(
                view::relabel::<
                    DmTensorViewMut<
                        _,
                        Chip,
                        Cluster<KvHeads>,
                        Slice<KvHeads, Groups>,
                        m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Row % 8, 1 # 8],
                    >,
                    _,
                >(stat.view_mut()),
                h,
            )
        }
        fn carry_mut<'a, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
            carry: &'a mut state::Carry<KvHeads, Groups, Head, TilePair>,
            h: usize,
        ) -> DmTensorViewMut<
            'a,
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            HalfSlot<m![Head]>,
        > {
            view::tile::<m![{ Symbol<Halves> }], 1, HalfSlot<m![Head]>, _>(
                view::relabel::<
                    DmTensorViewMut<
                        _,
                        Chip,
                        Cluster<KvHeads>,
                        Slice<KvHeads, Groups>,
                        m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Row % 8, Head],
                    >,
                    _,
                >(carry.view_mut()),
                h,
            )
        }
        fn pv_half<'a, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
            pv: &'a AccF32<TilePair, KvHeads, Groups, Head>,
            h: usize,
        ) -> DmTensorView<
            'a,
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<Halves> } = 1 # ({ Symbol<Halves> }), { Symbol<TileGroup> }, Row % 8 / 2, Head / 32, Head % 32 / 8, Row % 2, Head % 8],
        > {
            view::tile::<
                m![{ Symbol<Halves> }],
                1,
                m![{ Symbol<Halves> } = 1 # ({ Symbol<Halves> }), { Symbol<TileGroup> }, Row % 8 / 2, Head / 32, Head % 32 / 8, Row % 2, Head % 8],
                _,
            >(
                view::relabel::<
                    DmTensorView<
                        _,
                        Chip,
                        Cluster<KvHeads>,
                        Slice<KvHeads, Groups>,
                        m![{ Symbol<Halves> }, { Symbol<TileGroup> }, Row % 8 / 2, Head / 32, Head % 32 / 8, Row % 2, Head % 8],
                    >,
                    _,
                >(pv.view()),
                h,
            )
        }

        let lse0_h1 = stat_half(&lse0, 1);
        let (w1, dl1) = Queried::softmax_lse(device, scores1, lse0_h1.clone());
        let val1_t = Cached::transpose(device, val1_dm);
        let pv1 = Scoring::weigh_four(device, &w1, &val1_t);
        drop(w1);
        drop(val1_t);

        let mut carry = alloc::<state::Carry<KvHeads, Groups, Head, TilePair>>();
        let mut running = alloc::<state::Running<KvHeads, Groups, TilePair>>();

        let inv_l0_h0: StatVrf<TileGroup, KvHeads, Groups> = map(
            device,
            Map::<
                StatVrf<TileGroup, KvHeads, Groups>,
                Packets<m![{ Symbol<TileGroup> }, Row % 8], m![1 # 8]>,
                { Tu::Sub },
            >::on(|x| x.first().add(1e-30f32).rdiv(1.0f32).pad()),
            stat_half(&l0, 0),
        );
        zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, m![{ Symbol<TileGroup> }, Row % 8, Head]>>::on(
                |x, inv_l0_h0| x.mul(inv_l0_h0),
            ),
            (pv_half(&pv0, 0), &inv_l0_h0, carry_mut(&mut carry, 0)),
        );
        drop(inv_l0_h0);

        contramap::<
            DmTensor<_, _, _, _, m![{ Symbol<TileGroup> }, Row % 8, 1 # 8]>,
            { Transport::Direct(Tu::Main) },
            (),
            _,
        >(device, (stat_half(&lse0, 0), stat_mut(&mut running, 0)));

        let denom: Stat<TileGroup, KvHeads, Groups> = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, ()| x.plain().plus(1.0f32)),
            (dl1.view(), ()),
        );
        drop(dl1);
        let lse0_h1_vrf: StatVrf<TileGroup, KvHeads, Groups> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, lse0_h1,
            );
        zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, m![{ Symbol<TileGroup> }, Row % 8, 1 # 8]>>::eights(
                |x, lse0_h1_vrf| x.plain().first().ln().add(lse0_h1_vrf).pad(),
            ),
            (denom.view(), &lse0_h1_vrf, stat_mut(&mut running, 1)),
        );
        drop(lse0_h1_vrf);

        let l0_h1 = stat_half(&l0, 1);
        let w_new: StatVrf<TileGroup, KvHeads, Groups> = map(
            device,
            Map::<
                StatVrf<TileGroup, KvHeads, Groups>,
                Packets<m![{ Symbol<TileGroup> }, Row % 8], m![1 # 8]>,
                { Tu::Sub },
            >::on(|x| x.first().rdiv(1.0f32).pad()),
            denom.view(),
        );
        let w_old: StatVrf<TileGroup, KvHeads, Groups> = map(
            device,
            Map::<
                StatVrf<TileGroup, KvHeads, Groups>,
                Packets<m![{ Symbol<TileGroup> }, Row % 8], m![1 # 8]>,
            >::on(|x| x.first().rdiv(&w_new).pad()),
            l0_h1,
        );
        drop(denom);

        let pv0_h1 = pv_half(&pv0, 1)
        .unpad::<m![{ Symbol<TileGroup> }, Row % 8 / 2, Head / 32, Head % 32 / 8, Row % 2, Head % 8]>();
        zip_with(
            device,
            ZipWith::<
                DmTensor<
                    f32,
                    Chip,
                    Cluster<KvHeads>,
                    Slice<KvHeads, Groups>,
                    m![{ Symbol<TileGroup> }, Row % 8, Head],
                >,
                Interleave<m![{ Symbol<TileGroup> }, Row % 8, Head / 8]>,
            >::with(|pair, (w_old, w_new)| {
                pair.mul(w_old, ()).mul1((), w_new).zip_add()
            }),
            (
                pv0_h1,
                pv1.view(),
                (&w_old, &w_new),
                carry_mut(&mut carry, 1),
            ),
        );
        drop(w_old);
        drop(w_new);

        (queries, carry, running)
    }
}
