//! Shared zero-cost macros for 4-time-parallel (`T4 x O2 x K32`) stride-2 `conv2d2` / `conv2d3`.

/// Load one 4-time-parallel input tile (`pair_raw` + 1-tap `third_raw`) for `conv2d2`/`conv2d3`.
macro_rules! load_conv_t4_tile {
    (
        $device:expr,
        $in_view:expr,
        $k:expr,
        $p:expr,
        $t:expr,
        tiles_per_cg = $tiles_per_cg:literal,
        pairs_ax = $pairs_ax:ident,
        pairs_total = $pairs_total:literal,
        freq_ax = $freq_ax:ident $(,)?
    ) => {{
        let cg = $k / $tiles_per_cg;
        let ti = $k % $tiles_per_cg;
        let in_cg = $in_view.tile::<CG8<C>, 1, m![
            { CG8<C> } = 1 # ({ CG8<C> }),
            FlatIn / 144,
            $pairs_ax,
            TimeTap,
            Chunk8 / 4,
            Chunk4,
            $freq_ax,
            FreqPair,
            ConvIn % 16
        ]>(cg);
        in_cg
            .tile::<m![$pairs_ax], 4, m![
                { CG8<C> } = 1 # ({ CG8<C> }),
                FlatIn / 144,
                $pairs_ax = 4 # $pairs_total,
                TimeTap,
                Chunk8 / 4,
                Chunk4,
                $freq_ax,
                FreqPair,
                ConvIn % 16
            ]>(ti * 4)
            .to_dm_view(&mut $device.tdma, $p.view_mut());
        in_cg
            .tile::<m![$pairs_ax], 4, m![
                { CG8<C> } = 1 # ({ CG8<C> }),
                FlatIn / 144,
                $pairs_ax = 4 # $pairs_total,
                TimeTap,
                Chunk8 / 4,
                Chunk4,
                $freq_ax,
                FreqPair,
                ConvIn % 16
            ]>(ti * 4 + 1)
            .tile::<m![TimeTap], 1, m![
                { CG8<C> } = 1 # ({ CG8<C> }),
                FlatIn / 144,
                $pairs_ax = 4 # $pairs_total,
                TimeTap = 1 # 2,
                Chunk8 / 4,
                Chunk4,
                $freq_ax,
                FreqPair,
                ConvIn % 16
            ]>(0)
            .to_dm_view(&mut $device.tdma, $t.view_mut());
    }};
}

/// Assemble the 9-tap im2col DM buffer from `(pair_raw, third_raw)` in 6 fused `main` copies.
macro_rules! build_conv_t4_col {
    (
        $device:expr,
        $pair_raw:expr,
        $third_raw:expr,
        $col_dm:expr,
        sl = $sl:ty,
        freq_ax = $freq_ax:ident,
        freq_total = $freq_total:literal,
        freq_m1 = $freq_m1:literal $(,)?
    ) => {{
        let pair_tap2: DmTensorView<
            '_,
            bf16,
            Chip,
            C2Cl,
            $sl,
            m![TimeTap, Chunk4, $freq_ax, Tap9 = 2, ConvIn % 16],
        > = unsafe { $pair_raw.view().reshape() };
        for kt in 0..2 {
            $device
                .main
                .begin(pair_tap2.tile::<m![TimeTap], 1, m![
                    TimeTap = 1 # 2,
                    Chunk4,
                    $freq_ax,
                    Tap9 = 2,
                    ConvIn % 16
                ]>(kt))
                .fetch::<m![Chunk4, $freq_ax, Tap9 = 2], m![ConvIn % 16]>()
                .collect::<m![Chunk4, $freq_ax, Tap9 = 2], m![ConvIn % 16]>()
                .commit_trim::<m![ConvIn % 16]>()
                .commit_view(
                    $col_dm
                        .view_mut()
                        .tile::<m![Tap9], 2, m![Chunk4, $freq_ax, Tap9 = 2 #{!} 9, ConvIn % 16]>(
                            kt * 3 + 1,
                        ),
                );

            let odd = $pair_raw
                .view()
                .tile::<m![TimeTap], 1, m![TimeTap = 1 # 2, Chunk4, $freq_ax, FreqPair, ConvIn % 16]>(kt)
                .tile::<m![FreqPair], 1, m![TimeTap = 1 # 2, Chunk4, $freq_ax, FreqPair = 1 # 2, ConvIn % 16]>(1);
            $device
                .main
                .begin(odd.tile::<m![$freq_ax], $freq_m1, m![
                    TimeTap = 1 # 2,
                    Chunk4,
                    $freq_ax = $freq_m1 # $freq_total,
                    FreqPair = 1 # 2,
                    ConvIn % 16
                ]>(0))
                .fetch::<m![Chunk4, $freq_ax = $freq_m1], m![ConvIn % 16]>()
                .collect::<m![Chunk4, $freq_ax = $freq_m1], m![ConvIn % 16]>()
                .commit_trim::<m![ConvIn % 16]>()
                .commit_view(
                    $col_dm
                        .view_mut()
                        .tile::<m![Tap9], 1, m![Chunk4, $freq_ax, Tap9 = 1 #{!} 9, ConvIn % 16]>(kt * 3)
                        .tile::<m![$freq_ax], $freq_m1, m![
                            Chunk4,
                            $freq_ax = $freq_m1 #{!} $freq_total,
                            Tap9 = 1 #{!} 9,
                            ConvIn % 16
                        ]>(1),
                );
        }
        {
            let third_tap2: DmTensorView<
                '_,
                bf16,
                Chip,
                C2Cl,
                $sl,
                m![Chunk4, $freq_ax, Tap9 = 2, ConvIn % 16],
            > = unsafe { $third_raw.view().reshape() };
            $device
                .main
                .begin(third_tap2)
                .fetch::<m![Chunk4, $freq_ax, Tap9 = 2], m![ConvIn % 16]>()
                .collect::<m![Chunk4, $freq_ax, Tap9 = 2], m![ConvIn % 16]>()
                .commit_trim::<m![ConvIn % 16]>()
                .commit_view(
                    $col_dm
                        .view_mut()
                        .tile::<m![Tap9], 2, m![Chunk4, $freq_ax, Tap9 = 2 #{!} 9, ConvIn % 16]>(7),
                );
            let odd = $third_raw
                .view()
                .tile::<m![FreqPair], 1, m![TimeTap = 1, Chunk4, $freq_ax, FreqPair = 1 # 2, ConvIn % 16]>(1);
            $device
                .main
                .begin(odd.tile::<m![$freq_ax], $freq_m1, m![
                    TimeTap = 1,
                    Chunk4,
                    $freq_ax = $freq_m1 # $freq_total,
                    FreqPair = 1 # 2,
                    ConvIn % 16
                ]>(0))
                .fetch::<m![Chunk4, $freq_ax = $freq_m1], m![ConvIn % 16]>()
                .collect::<m![Chunk4, $freq_ax = $freq_m1], m![ConvIn % 16]>()
                .commit_trim::<m![ConvIn % 16]>()
                .commit_view(
                    $col_dm
                        .view_mut()
                        .tile::<m![Tap9], 1, m![Chunk4, $freq_ax, Tap9 = 1 #{!} 9, ConvIn % 16]>(6)
                        .tile::<m![$freq_ax], $freq_m1, m![
                            Chunk4,
                            $freq_ax = $freq_m1 #{!} $freq_total,
                            Tap9 = 1 #{!} 9,
                            ConvIn % 16
                        ]>(1),
                );
        }
    }};
}
