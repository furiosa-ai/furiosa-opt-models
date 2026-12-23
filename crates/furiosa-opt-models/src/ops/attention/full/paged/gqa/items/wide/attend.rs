use super::*;
use crate::Module;

/// Attends each wide row of `items` over its history in `pool` into `attended`, 16 columns a wave
/// under the last wave's chain; `boundary` runs `guests` times once the last history is in flight.
impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Rows: AxisName,
    H,
    S,
    Env: Copy,
>
    Module<
        (
            (
                &HeadRows<Rows, KvHeads, Groups, Head>,
                &mut HeadRows<Rows, KvHeads, Groups, Head>,
            ),
            (
                &Wide<KvHeads, Head, Waves>,
                Shape,
                (&Gather, Layer<&Blocks<KvHeads, Head>>),
            ),
            ((&H, &mut S), usize),
        ),
        Env,
        &mut (),
    > for Attention<KvHeads, Groups, Head>
where
    H: for<'d, 's> Module<&'s mut S, Env, &'d mut (), Output = ()>,
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        env: Env,
        _: &mut (),
        ((query, attended), (items, shape, pool), ((boundary, state), guests)): (
            (
                &HeadRows<Rows, KvHeads, Groups, Head>,
                &mut HeadRows<Rows, KvHeads, Groups, Head>,
            ),
            (
                &Wide<KvHeads, Head, Waves>,
                Shape,
                (&Gather, Layer<&Blocks<KvHeads, Head>>),
            ),
            ((&H, &mut S), usize),
        ),
    ) {
        self.run_wide::<Waves, Rows, H, S, Env, false>(
            context,
            env,
            (query, attended),
            (items, shape, pool),
            (boundary, state, guests),
        );
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Attention<KvHeads, Groups, Head> {
    pub(in super::super) fn run_wide<
        Waves: AxisName,
        Rows: AxisName,
        H,
        S,
        Env: Copy,
        const SINGLE: bool,
    >(
        &self,
        context: &mut Device,
        env: Env,
        (query, attended): (
            &HeadRows<Rows, KvHeads, Groups, Head>,
            &mut HeadRows<Rows, KvHeads, Groups, Head>,
        ),
        (items, shape, pool): (
            &Wide<KvHeads, Head, Waves>,
            Shape,
            (&Gather, Layer<&Blocks<KvHeads, Head>>),
        ),
        (boundary, state, guests): (&H, &mut S, usize),
    ) -> Self::WideRounded<Waves>
    where
        H: for<'d, 's> Module<&'s mut S, Env, &'d mut (), Output = ()>,
    {
        let history = |context: &mut Device, wave: usize, half: usize| -> Self::WideHalfInDm {
            let tables = &items.tables;
            let indices = &Tables::half(&tables.entries, wave, half);
            let read = Read {
                pool: pool.1,
                indices,
                output: PhantomData,
            };
            let lengths = &Tables::wave(&tables.lengths, wave);
            let prefix = Prefix {
                read,
                lengths,
                offset: (half * HalfTime::SIZE) as i32,
                sparse: PhantomData::<m![HalfTime]>,
            };
            pool.0.forward(&mut *context, env, &mut (), prefix)
        };
        // Pair `pair`'s queries written in their half of `queries`: a column's query puts one
        // (head, group) row on a token slice, which its chain spreads over the column on chip.
        let to_dm = |context: &mut Device,
                     (queries, pair): (&mut Self::WideQueries<Waves>, usize)| {
            let rows = Tables::pair(&items.tables.queries, pair);
            query
                .gather::<m![Rows], m![KvHeads, Groups, Head]>()
                .by_byte_offsets(&rows)
                .to_dm_view(
                    &mut context.tdma,
                    queries
                        .view_mut()
                        .tile::<m![Waves % 4 / 2], 1, m![1 #{!} 2, Waves % 2, Head]>(pair % 2),
                );
        };
        // Pair `pair`'s rounded rows stored: a group's columns write its row with the same bytes,
        // a column of no item its own sink.
        let store = |context: &mut Device,
                     pair: usize,
                     rounded: &Self::WideRounded<Waves>,
                     attended: HbmTensorViewMut<
            '_,
            bf16,
            Chip,
            m![Rows, KvHeads, Groups, Head],
        >| {
            // SAFETY: each slice of a group holds its item's rows, so each column's first does.
            let leads: DmTensorView<
                '_,
                bf16,
                Chip,
                Self::ItemCluster,
                ColumnSlices<m![1 # 16]>,
                m![Waves % 2, KvHeads % ({ Local<KvHeads> }), Groups, Head],
            > = unsafe { rounded.view().reshape() };
            let outputs = Tables::pair(&items.tables.outputs, pair);
            attended
                .scatter::<m![Rows], m![KvHeads, Groups, Head]>()
                .by_byte_offsets(outputs.view())
                .from_dm_view(&mut context.tdma, leads);
        };
        // Wave `wave`'s items' f32 outputs and log-sum-exps kept in their slots, which only a merge
        // reads, so a launch of one-item rows skips them.
        let keep = |context: &mut Device,
                    wave: usize,
                    (output, mass, top): Self::WideKept,
                    (partials, scales): &mut (
            Self::WidePartials<Columns>,
            Self::WideScales<Columns>,
        )| {
            let tables = &items.tables;
            for _ in 0..shape.merges.min(1) {
                let lse: Self::WideLocal = context
                    .main
                    .begin(mass.view())
                    .fetch::<m![KvHeads % ({ Local<KvHeads> }), Groups], m![1 # 8]>()
                    .collect::<m![KvHeads % ({ Local<KvHeads> }), Groups], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_unary(FpUnaryOp::Log)
                    .vector_fp_binary(FpBinaryOp::AddF, &top)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                // SAFETY: each slice of a group holds its item's, so each column's first does.
                let (output, lse): (
                    DmTensorView<
                        '_,
                        f32,
                        Chip,
                        Self::ItemCluster,
                        ColumnSlices<m![1 # 16]>,
                        m![KvHeads % ({ Local<KvHeads> }), Groups, Head],
                    >,
                    DmTensorView<
                        '_,
                        f32,
                        Chip,
                        Self::ItemCluster,
                        ColumnSlices<m![1 # 16]>,
                        m![KvHeads % ({ Local<KvHeads> }), Groups, Lane],
                    >,
                ) = unsafe { (output.view().reshape(), lse.view().reshape()) };
                let (to, by) = (
                    Tables::wave(&tables.partials, wave),
                    Tables::wave(&tables.scales, wave),
                );
                let partials = partials
                    .view_mut()
                    .scatter::<m![Columns], m![KvHeads, Groups, Head]>();
                partials
                    .by_byte_offsets(to.view())
                    .from_dm_view(&mut context.tdma, output);
                let scales = scales
                    .view_mut()
                    .scatter::<m![Columns], m![KvHeads, Groups, Lane]>();
                scales
                    .by_byte_offsets(by.view())
                    .from_dm_view(&mut context.tdma, lse);
            }
        };
        let spread = |context: &mut Device,
                      queries: &Self::WideQueries<Waves>,
                      limits: &Self::WideLimits<Waves>,
                      wave: usize|
         -> (
            Self::WideDm<bf16, m![{ Self::WideRows }, Head]>,
            Self::WideVrf<i32, m![1 # 8]>,
        ) {
            let heads: Self::WideDm<bf16, m![{ Self::WideRows }, Head]> = Self::spread::<
                m![Head / 16],
                m![Head / 16, KvHeads % ({ Local<KvHeads> }), Groups],
                _,
                _,
                _,
                _,
                _,
            >(
                context,
                (queries, wave),
                SwitchConfig::CustomBroadcast { ring_size: 16 },
            );
            let limit: Self::WideLimit = context
                .main
                .begin(
                    limits
                        .view()
                        .tile::<m![Waves], 1, m![Waves = 1 # Waves, 1 # 8]>(wave),
                )
                .fetch::<m![1], m![1 # 8]>()
                .switch::<ColumnSlices<m![Block]>, m![1]>(SwitchConfig::CustomBroadcast {
                    ring_size: 16,
                })
                .collect::<m![1], m![1 # 8]>()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let limit: Self::WideVrf<i32, m![1 # 8]> = context
                .sub
                .begin(limit.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            (heads, limit)
        };
        let attend_single =
            |context: &mut Device,
             (shape, (keys, limits)): (Shape, (&Self::WideKeys, &Self::WideLimits<Waves>)),
             ((queries, in_dm), wave): (
                (&Self::WideQueries<Waves>, &Self::WideHalfInDm),
                usize,
            ),
             rounded: &mut Self::WideRounded<Waves>|
             -> Self::WideKept {
                let (heads, limit) = spread(context, queries, limits, wave);
                // SAFETY: half 0 holds the first 32 slots of `keys` in order.
                let keys_view = unsafe {
                    keys.view()
                        .tile::<m![Time / 32], 1, m![Time / 32 = 1 # 2, Time % 32]>(0)
                        .reshape::<
                            Chip,
                            Self::ItemCluster,
                            ColumnSlices<m![Block]>,
                            m![HalfTime # Time],
                        >()
                };
                self.attend::<m![Groups], m![HalfTime / 8], _, _, _, _, _, _>(
                    context,
                    ((&heads, &limit), (keys_view, in_dm)),
                    (shape.units, shape.depth),
                    (wave, rounded),
                )
            };
        let attend_half = |context: &mut Device,
                           (heads, limit): (
            &Self::WideDm<bf16, m![{ Self::WideRows }, Head]>,
            &Self::WideVrf<i32, m![1 # 8]>,
        ),
                           (keys, in_dm): (&Self::WideKeys, &Self::WideHalfInDm),
                           (half, units): (usize, usize)|
         -> Self::WidePart {
            // SAFETY: each 32-slot half of `keys` keeps the slot order of its wave half.
            let keys_view = unsafe {
                keys.view()
                        .tile::<m![Time / 32], 1, m![Time / 32 = 1 # 2, Time % 32]>(half)
                        .reshape::<
                            Chip,
                            Self::ItemCluster,
                            ColumnSlices<m![Block]>,
                            m![HalfTime # Time],
                        >()
            };
            self.attend_part::<m![Groups], m![HalfTime / 8], _, _, _, _, _>(
                context,
                ((heads, limit), (keys_view, in_dm)),
                (units, shape.depth),
            )
        };
        let half_units = HalfTime::SIZE / 8;
        if const { SINGLE } {
            let mut rounded = <Self::WideRounded<Waves>>::new();
            let mut queries = <Self::WideQueries<Waves>>::new();
            let keys: Self::WideKeys = items.keys.to_dm(&mut context.tdma);
            let limits: Self::WideLimits<Waves> = items.limits.to_dm(&mut context.tdma);
            to_dm(context, (&mut queries, 0));
            if shape.units <= half_units {
                let h0 = history(context, 0, 0);
                boundary.forward(&mut *context, env, &mut (), &mut *state);
                attend_single(
                    context,
                    (shape, (&keys, &limits)),
                    ((&queries, &h0), 0),
                    &mut rounded,
                );
            } else {
                let u1 = shape.units - half_units;
                let h0 = history(context, 0, 0);
                let h1 = history(context, 0, 1);
                let (heads, limit) = spread(context, &queries, &limits, 0);
                let part0 = attend_half(context, (&heads, &limit), (&keys, &h0), (0, half_units));
                boundary.forward(&mut *context, env, &mut (), &mut *state);
                let part1 = attend_half(context, (&heads, &limit), (&keys, &h1), (1, u1));
                Self::merge_parts(context, &part0, &part1, (0, &mut rounded));
            }
            rounded
        } else {
            let (any, rest) = (shape.waves.min(1), shape.waves.max(1) - 1);
            for _ in 0..any {
                let mut kept = (
                    <Self::WidePartials<Columns>>::new(),
                    <Self::WideScales<Columns>>::new(),
                );
                let mut rounded = <Self::WideRounded<Waves>>::new();
                let mut queries = <Self::WideQueries<Waves>>::new();
                let keys: Self::WideKeys = items.keys.to_dm(&mut context.tdma);
                let limits: Self::WideLimits<Waves> = items.limits.to_dm(&mut context.tdma);
                to_dm(context, (&mut queries, 0));
                if shape.units <= half_units {
                    let step_single_pairs =
                        |context: &mut Device,
                         queries: &mut Self::WideQueries<Waves>,
                         rounded: &mut Self::WideRounded<Waves>,
                         kept: &mut (Self::WidePartials<Columns>, Self::WideScales<Columns>),
                         attended: &mut HeadRows<Rows, KvHeads, Groups, Head>|
                         -> Self::WideHalfInDm {
                            let mut in_dm = history(context, 0, 0);
                            for pair in 0..rest / 2 {
                                let next = history(context, 2 * pair + 1, 0);
                                let first = attend_single(
                                    context,
                                    (shape, (&keys, &limits)),
                                    ((queries, &in_dm), 2 * pair),
                                    rounded,
                                );
                                to_dm(context, (queries, pair + 1));
                                keep(context, 2 * pair, first, kept);
                                in_dm = history(context, 2 * pair + 2, 0);
                                let second = attend_single(
                                    context,
                                    (shape, (&keys, &limits)),
                                    ((queries, &next), 2 * pair + 1),
                                    rounded,
                                );
                                store(context, pair, rounded, attended.view_mut());
                                keep(context, 2 * pair + 1, second, kept);
                            }
                            in_dm
                        };
                    if rest % 2 != 0 {
                        let in_dm = step_single_pairs(
                            context,
                            &mut queries,
                            &mut rounded,
                            &mut kept,
                            attended,
                        );
                        let other = history(context, rest, 0);
                        let first = attend_single(
                            context,
                            (shape, (&keys, &limits)),
                            ((&queries, &in_dm), rest - 1),
                            &mut rounded,
                        );
                        keep(context, rest - 1, first, &mut kept);
                        for _ in 0..guests {
                            boundary.forward(&mut *context, env, &mut (), &mut *state);
                        }
                        let second = attend_single(
                            context,
                            (shape, (&keys, &limits)),
                            ((&queries, &other), rest),
                            &mut rounded,
                        );
                        store(context, rest / 2, &rounded, attended.view_mut());
                        keep(context, rest, second, &mut kept);
                    } else {
                        let in_dm = step_single_pairs(
                            context,
                            &mut queries,
                            &mut rounded,
                            &mut kept,
                            attended,
                        );
                        for _ in 0..guests {
                            boundary.forward(&mut *context, env, &mut (), &mut *state);
                        }
                        let only = attend_single(
                            context,
                            (shape, (&keys, &limits)),
                            ((&queries, &in_dm), rest),
                            &mut rounded,
                        );
                        store(context, rest / 2, &rounded, attended.view_mut());
                        keep(context, rest, only, &mut kept);
                    }
                } else {
                    let u1 = shape.units - half_units;
                    let step_pairs =
                        |context: &mut Device,
                         queries: &mut Self::WideQueries<Waves>,
                         rounded: &mut Self::WideRounded<Waves>,
                         kept: &mut (Self::WidePartials<Columns>, Self::WideScales<Columns>),
                         attended: &mut HeadRows<Rows, KvHeads, Groups, Head>|
                         -> Self::WideHalfInDm {
                            let mut h0 = history(context, 0, 0);
                            for pair in 0..rest / 2 {
                                let w0 = 2 * pair;
                                let w1 = 2 * pair + 1;
                                let h1 = history(context, w0, 1);
                                let (heads0, limit0) = spread(context, queries, &limits, w0);
                                let p0 = attend_half(
                                    context,
                                    (&heads0, &limit0),
                                    (&keys, &h0),
                                    (0, half_units),
                                );
                                let next_h0 = history(context, w1, 0);
                                let p1 =
                                    attend_half(context, (&heads0, &limit0), (&keys, &h1), (1, u1));
                                let first = Self::merge_parts(context, &p0, &p1, (w0, rounded));
                                to_dm(context, (queries, pair + 1));
                                keep(context, w0, first, kept);
                                let next_h1 = history(context, w1, 1);
                                let (heads1, limit1) = spread(context, queries, &limits, w1);
                                let p0 = attend_half(
                                    context,
                                    (&heads1, &limit1),
                                    (&keys, &next_h0),
                                    (0, half_units),
                                );
                                h0 = history(context, 2 * pair + 2, 0);
                                let p1 = attend_half(
                                    context,
                                    (&heads1, &limit1),
                                    (&keys, &next_h1),
                                    (1, u1),
                                );
                                let second = Self::merge_parts(context, &p0, &p1, (w1, rounded));
                                store(context, pair, rounded, attended.view_mut());
                                keep(context, w1, second, kept);
                            }
                            h0
                        };
                    if rest % 2 != 0 {
                        let h0 =
                            step_pairs(context, &mut queries, &mut rounded, &mut kept, attended);
                        let w0 = rest - 1;
                        let h1 = history(context, w0, 1);
                        let (heads0, limit0) = spread(context, &queries, &limits, w0);
                        let p0 =
                            attend_half(context, (&heads0, &limit0), (&keys, &h0), (0, half_units));
                        let other_h0 = history(context, rest, 0);
                        let p1 = attend_half(context, (&heads0, &limit0), (&keys, &h1), (1, u1));
                        let first = Self::merge_parts(context, &p0, &p1, (w0, &mut rounded));
                        keep(context, w0, first, &mut kept);
                        let other_h1 = history(context, rest, 1);
                        let (heads1, limit1) = spread(context, &queries, &limits, rest);
                        let p0 = attend_half(
                            context,
                            (&heads1, &limit1),
                            (&keys, &other_h0),
                            (0, half_units),
                        );
                        for _ in 0..guests {
                            boundary.forward(&mut *context, env, &mut (), &mut *state);
                        }
                        let p1 =
                            attend_half(context, (&heads1, &limit1), (&keys, &other_h1), (1, u1));
                        let second = Self::merge_parts(context, &p0, &p1, (rest, &mut rounded));
                        store(context, rest / 2, &rounded, attended.view_mut());
                        keep(context, rest, second, &mut kept);
                    } else {
                        let h0 =
                            step_pairs(context, &mut queries, &mut rounded, &mut kept, attended);
                        let h1 = history(context, rest, 1);
                        let (heads, limit) = spread(context, &queries, &limits, rest);
                        let p0 =
                            attend_half(context, (&heads, &limit), (&keys, &h0), (0, half_units));
                        for _ in 0..guests {
                            boundary.forward(&mut *context, env, &mut (), &mut *state);
                        }
                        let p1 = attend_half(context, (&heads, &limit), (&keys, &h1), (1, u1));
                        let only = Self::merge_parts(context, &p0, &p1, (rest, &mut rounded));
                        store(context, rest / 2, &rounded, attended.view_mut());
                        keep(context, rest, only, &mut kept);
                    }
                }
                for tile in 0..shape.merges {
                    let merge = (&kept.0, &kept.1);
                    self.forward(
                        &mut *context,
                        env,
                        &mut (),
                        (items, merge, tile, attended.view_mut()),
                    );
                }
            }
            Self::WideRounded::<Waves>::new()
        }
    }

    pub(in super::super) fn attend_wide_wave<Waves: AxisName, Rows: AxisName>(
        &self,
        context: &mut Device,
        query: &HeadRows<Rows, KvHeads, Groups, Head>,
        items: &Wide<KvHeads, Head, Waves>,
        shape: Shape,
        pool: (&Gather, Layer<&Blocks<KvHeads, Head>>),
        wave: usize,
        attended: &mut HeadRows<Rows, KvHeads, Groups, Head>,
        kept: &mut (Partials<KvHeads, Groups, Head>, Scales<KvHeads, Groups>),
    ) {
        let history = |context: &mut Device, half: usize| -> Self::WideHalfInDm {
            let tables = &items.tables;
            let indices = &Tables::half(&tables.entries, wave, half);
            let lengths = &Tables::wave(&tables.lengths, wave);
            pool.0.forward(
                &mut *context,
                (),
                &mut (),
                Prefix {
                    read: Read {
                        pool: pool.1,
                        indices,
                        output: PhantomData,
                    },
                    lengths,
                    offset: (half * HalfTime::SIZE) as i32,
                    sparse: PhantomData::<m![HalfTime]>,
                },
            )
        };
        let keys: Self::WideKeys = items.keys.to_dm(&mut context.tdma);
        let limits: Self::WideLimits<Waves> = items.limits.to_dm(&mut context.tdma);
        let rows = Tables::wave(&items.tables.queries, wave);
        let queries: DmTensor<
            bf16,
            Chip,
            Self::ItemCluster,
            ColumnSlices<m![KvHeads % ({ Local<KvHeads> }) # 4, Groups # 4]>,
            m![Head],
        > = query
            .gather::<m![Rows], m![KvHeads, Groups, Head]>()
            .by_byte_offsets(&rows)
            .to_dm(&mut context.tdma);
        let heads: Self::WideDm<bf16, m![{ Self::WideRows }, Head]> = context
            .main
            .begin(queries.view())
            .fetch::<m![Head / 16], m![Head % 16]>()
            .switch::<
                ColumnSlices<m![Block]>,
                m![Head / 16, KvHeads % ({ Local<KvHeads> }), Groups],
            >(SwitchConfig::CustomBroadcast { ring_size: 16 })
            .collect::<m![Head / 16, KvHeads % ({ Local<KvHeads> }), Groups], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit();
        let limit: Self::WideLimit = context
            .main
            .begin(
                limits
                    .view()
                    .tile::<m![Waves], 1, m![Waves = 1 # Waves, 1 # 8]>(wave),
            )
            .fetch::<m![1], m![1 # 8]>()
            .switch::<ColumnSlices<m![Block]>, m![1]>(SwitchConfig::CustomBroadcast {
                ring_size: 16,
            })
            .collect::<m![1], m![1 # 8]>()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let limit: Self::WideVrf<i32, m![1 # 8]> = context
            .sub
            .begin(limit.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let mut rounded = <Self::WideRounded<Waves>>::new();
        let half_units = HalfTime::SIZE / 8;
        let result = if shape.units <= half_units {
            let h0 = history(context, 0);
            // SAFETY: half 0 holds the first 32 slots of `keys` in order.
            let keys_view = unsafe {
                keys.view()
                    .tile::<m![Time / 32], 1, m![Time / 32 = 1 # 2, Time % 32]>(0)
                    .reshape::<
                        Chip,
                        Self::ItemCluster,
                        ColumnSlices<m![Block]>,
                        m![HalfTime # Time],
                    >()
            };
            self.attend::<m![Groups], m![HalfTime / 8], _, _, _, _, _, _>(
                context,
                ((&heads, &limit), (keys_view, &h0)),
                (shape.units, shape.depth),
                (0, &mut rounded),
            )
        } else {
            let u1 = shape.units - half_units;
            let h0 = history(context, 0);
            let h1 = history(context, 1);
            let attend_half = |context: &mut Device,
                               in_dm: &Self::WideHalfInDm,
                               half: usize,
                               units: usize|
             -> Self::WidePart {
                // SAFETY: each 32-slot half of `keys` keeps the slot order of its wave half.
                let keys_view = unsafe {
                    keys.view()
                        .tile::<m![Time / 32], 1, m![Time / 32 = 1 # 2, Time % 32]>(half)
                        .reshape::<
                            Chip,
                            Self::ItemCluster,
                            ColumnSlices<m![Block]>,
                            m![HalfTime # Time],
                        >()
                };
                self.attend_part::<m![Groups], m![HalfTime / 8], _, _, _, _, _>(
                    context,
                    ((&heads, &limit), (keys_view, in_dm)),
                    (units, shape.depth),
                )
            };
            let p0 = attend_half(context, &h0, 0, half_units);
            let p1 = attend_half(context, &h1, 1, u1);
            Self::merge_parts(context, &p0, &p1, (0, &mut rounded))
        };
        // SAFETY: each slice of a group holds its item's rows, so each column's first does.
        let leads: DmTensorView<
            '_,
            bf16,
            Chip,
            Self::ItemCluster,
            ColumnSlices<m![1 # 16]>,
            m![Waves % 2, KvHeads % ({ Local<KvHeads> }), Groups, Head],
        > = unsafe { rounded.view().reshape() };
        let lead = leads
            .tile::<m![Waves % 2], 1, m![1 # 2, KvHeads % ({ Local<KvHeads> }), Groups, Head]>(0);
        let outputs = Tables::wave(&items.tables.outputs, wave);
        attended
            .view_mut()
            .scatter::<m![Rows], m![KvHeads, Groups, Head]>()
            .by_byte_offsets(outputs.view())
            .from_dm_view(&mut context.tdma, lead);
        let (output, mass, top) = result;
        for _ in 0..shape.merges.min(1) {
            let lse: Self::WideLocal = context
                .main
                .begin(mass.view())
                .fetch::<m![KvHeads % ({ Local<KvHeads> }), Groups], m![1 # 8]>()
                .collect::<m![KvHeads % ({ Local<KvHeads> }), Groups], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_unary(FpUnaryOp::Log)
                .vector_fp_binary(FpBinaryOp::AddF, &top)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            // SAFETY: each slice of a group holds its item's, so each column's first does.
            let (out_view, lse_view): (
                DmTensorView<
                    '_,
                    f32,
                    Chip,
                    Self::ItemCluster,
                    ColumnSlices<m![1 # 16]>,
                    m![KvHeads % ({ Local<KvHeads> }), Groups, Head],
                >,
                DmTensorView<
                    '_,
                    f32,
                    Chip,
                    Self::ItemCluster,
                    ColumnSlices<m![1 # 16]>,
                    m![KvHeads % ({ Local<KvHeads> }), Groups, Lane],
                >,
            ) = unsafe { (output.view().reshape(), lse.view().reshape()) };
            let to = Tables::wave(&items.tables.partials, wave);
            let by = Tables::wave(&items.tables.scales, wave);
            kept.0
                .view_mut()
                .scatter::<m![Columns], m![KvHeads, Groups, Head]>()
                .by_byte_offsets(to.view())
                .from_dm_view(&mut context.tdma, out_view);
            kept.1
                .view_mut()
                .scatter::<m![Columns], m![KvHeads, Groups, Lane]>()
                .by_byte_offsets(by.view())
                .from_dm_view(&mut context.tdma, lse_view);
        }
    }
}
