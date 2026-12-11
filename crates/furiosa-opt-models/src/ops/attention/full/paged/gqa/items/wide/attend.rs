use super::*;
use crate::Module;

/// Attends each wide row of `items` over its history in `pool` into `attended`, 16 columns a wave
/// under the last wave's chain; `boundary` runs `guests` times once the last history is in flight.
impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    QRows: AxisName,
    ORows: AxisName,
    Chips: M + 'static,
    Kv: attend::ItemKvScalar,
    Time: AxisName,
    H,
    S,
    Env: Copy,
>
    Module<
        (
            (
                &HeadRows<QRows, KvHeads, Groups, Head, Chips>,
                &mut HeadRows<ORows, KvHeads, Groups, Head, Chips>,
            ),
            (
                &Wide<KvHeads, Head, Waves, Chips, Time>,
                Shape,
                (&Gather, Layer<&Blocks<KvHeads, Head, Kv, Chips>>),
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
                &HeadRows<QRows, KvHeads, Groups, Head, Chips>,
                &mut HeadRows<ORows, KvHeads, Groups, Head, Chips>,
            ),
            (
                &Wide<KvHeads, Head, Waves, Chips, Time>,
                Shape,
                (&Gather, Layer<&Blocks<KvHeads, Head, Kv, Chips>>),
            ),
            ((&H, &mut S), usize),
        ),
    ) {
        self.run_wide::<Waves, QRows, ORows, Chips, Kv, Time, H, S, Env, false>(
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
        QRows: AxisName,
        ORows: AxisName,
        Chips: M + 'static,
        Kv: attend::ItemKvScalar,
        Time: AxisName,
        H,
        S,
        Env: Copy,
        const SINGLE: bool,
    >(
        &self,
        context: &mut Device,
        env: Env,
        (query, attended): (
            &HeadRows<QRows, KvHeads, Groups, Head, Chips>,
            &mut HeadRows<ORows, KvHeads, Groups, Head, Chips>,
        ),
        (items, shape, pool): (
            &Wide<KvHeads, Head, Waves, Chips, Time>,
            Shape,
            (&Gather, Layer<&Blocks<KvHeads, Head, Kv, Chips>>),
        ),
        (boundary, state, guests): (&H, &mut S, usize),
    ) -> Self::WideRounded<Waves, Chips>
    where
        H: for<'d, 's> Module<&'s mut S, Env, &'d mut (), Output = ()>,
    {
        // Wave `wave`'s history, in flight.
        let history = |context: &mut Device, wave: usize| -> Self::WideInDm<Kv, Chips, Time> {
            let tables = &items.tables;
            let indices = &Tables::<Waves, Chips, Time>::wave(&tables.entries, wave);
            let read = Read {
                pool: pool.1,
                indices,
                output: PhantomData,
            };
            let lengths = &Tables::<Waves, Chips, Time>::wave(&tables.lengths, wave);
            let prefix = Prefix {
                read,
                lengths,
                offset: 0,
                sparse: PhantomData::<m![Time]>,
            };
            pool.0.forward(&mut *context, env, &mut (), prefix)
        };
        // Pair `pair`'s queries written in their half of `queries`: a column's query puts one
        // (head, group) row on a token slice, which its chain spreads over the column on chip.
        let to_dm =
            |context: &mut Device,
             (queries, pair): (&mut Self::WideQueries<Waves, Chips>, usize)| {
                let rows = Tables::<Waves, Chips, Time>::pair(&items.tables.queries, pair);
                query
                    .gather::<m![QRows], m![KvHeads, Groups, Head]>()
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
                     rounded: &Self::WideRounded<Waves, Chips>,
                     attended: HbmTensorViewMut<
            '_,
            bf16,
            Chips,
            m![ORows, KvHeads, Groups, Head],
        >| {
            // SAFETY: each slice of a group holds its item's rows, so each column's first does.
            let leads: DmTensorView<
                '_,
                bf16,
                Chips,
                Self::ItemCluster,
                ColumnSlices<m![1 # 16]>,
                m![Waves % 2, KvHeads % ({ Local<KvHeads> }), Groups, Head],
            > = unsafe { rounded.view().reshape() };
            let outputs = Tables::<Waves, Chips, Time>::pair(&items.tables.outputs, pair);
            attended
                .scatter::<m![ORows], m![KvHeads, Groups, Head]>()
                .by_byte_offsets(outputs.view())
                .from_dm_view(&mut context.tdma, leads);
        };
        // Wave `wave`'s items' f32 outputs and log-sum-exps kept in their slots, which only a merge
        // reads, so a launch of one-item rows skips them.
        let keep = |context: &mut Device,
                    wave: usize,
                    (output, mass, top): Self::WideKept<Chips>,
                    (partials, scales): &mut (
            Self::WidePartials<Columns, Chips>,
            Self::WideScales<Columns, Chips>,
        )| {
            let tables = &items.tables;
            for _ in 0..shape.merges.min(1) {
                let lse: Self::WideLocal<Chips> = context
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
                        Chips,
                        Self::ItemCluster,
                        ColumnSlices<m![1 # 16]>,
                        m![KvHeads % ({ Local<KvHeads> }), Groups, Head],
                    >,
                    DmTensorView<
                        '_,
                        f32,
                        Chips,
                        Self::ItemCluster,
                        ColumnSlices<m![1 # 16]>,
                        m![KvHeads % ({ Local<KvHeads> }), Groups, Lane],
                    >,
                ) = unsafe { (output.view().reshape(), lse.view().reshape()) };
                let (to, by) = (
                    Tables::<Waves, Chips, Time>::wave(&tables.partials, wave),
                    Tables::<Waves, Chips, Time>::wave(&tables.scales, wave),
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
        // Wave `wave`'s chain: every column's item scored and normalized over its group, its rows
        // rounded into their half of `rounded`; what a merge keeps of it returned.
        let attend = |context: &mut Device,
                      (shape, (keys, limits)): (
            Shape,
            (
                &Self::WideKeys<Chips, Time>,
                &Self::WideLimits<Waves, Chips>,
            ),
        ),
                      ((queries, in_dm), wave): (
            (
                &Self::WideQueries<Waves, Chips>,
                &Self::WideInDm<Kv, Chips, Time>,
            ),
            usize,
        ),
                      rounded: &mut Self::WideRounded<Waves, Chips>|
         -> Self::WideKept<Chips> {
            let heads: Self::WideDm<bf16, m![{ Self::WideRows }, Head], Chips> = Self::spread::<
                m![Head / 16],
                m![Head / 16, KvHeads % ({ Local<KvHeads> }), Groups],
                _,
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
            // A column's limit, which its first slice holds, spread over its token slices.
            let limit: Self::WideLimit<Chips> = context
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
            let limit: Self::WideVrf<i32, m![1 # 8], Chips> = context
                .sub
                .begin(limit.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            self.attend::<m![Groups], m![Time / 8], _, _, _, _, _, _, _, _>(
                context,
                ((&heads, &limit), (keys, in_dm)),
                (shape.units, shape.depth),
                (wave, rounded),
            )
        };
        let setup = |context: &mut Device| {
            let rounded = <Self::WideRounded<Waves, Chips>>::new();
            let mut queries = <Self::WideQueries<Waves, Chips>>::new();
            let keys: Self::WideKeys<Chips, Time> = items.keys.to_dm(&mut context.tdma);
            let limits: Self::WideLimits<Waves, Chips> = items.limits.to_dm(&mut context.tdma);
            to_dm(context, (&mut queries, 0));
            let in_dm = history(context, 0);
            (rounded, queries, keys, limits, in_dm)
        };
        if const { SINGLE } {
            let (mut rounded, queries, keys, limits, in_dm) = setup(context);
            boundary.forward(&mut *context, env, &mut (), &mut *state);
            attend(
                context,
                (shape, (&keys, &limits)),
                ((&queries, &in_dm), 0),
                &mut rounded,
            );
            rounded
        } else {
            let (any, rest) = (shape.waves.min(1), shape.waves.max(1) - 1);
            for _ in 0..any {
                let mut kept = (
                    <Self::WidePartials<Columns, Chips>>::new(),
                    <Self::WideScales<Columns, Chips>>::new(),
                );
                let (mut rounded, mut queries, keys, limits, mut in_dm) = setup(context);
                let chain =
                    |context: &mut Device,
                     queries: &Self::WideQueries<Waves, Chips>,
                     in_dm: &Self::WideInDm<Kv, Chips, Time>,
                     (wave, rounded): (usize, &mut Self::WideRounded<Waves, Chips>)| {
                        attend(
                            context,
                            (shape, (&keys, &limits)),
                            ((queries, in_dm), wave),
                            rounded,
                        )
                    };
                // Two waves a trip into alternating buffers, each under the other's chain; a history
                // issues once the last arrives, behind the next pair's queries or this pair's rows.
                if shape.merges == 0 {
                    for pair in 0..rest / 2 {
                        let next = history(context, 2 * pair + 1);
                        let _ = chain(context, &queries, &in_dm, (2 * pair, &mut rounded));
                        to_dm(context, (&mut queries, pair + 1));
                        in_dm = history(context, 2 * pair + 2);
                        let _ = chain(context, &queries, &next, (2 * pair + 1, &mut rounded));
                        store(context, pair, &rounded, attended.view_mut());
                    }
                    for _ in 0..rest % 2 {
                        let other = history(context, rest);
                        let _ = chain(context, &queries, &in_dm, (rest - 1, &mut rounded));
                        for _ in 0..guests {
                            boundary.forward(&mut *context, env, &mut (), &mut *state);
                        }
                        let _ = chain(context, &queries, &other, (rest, &mut rounded));
                        store(context, rest / 2, &rounded, attended.view_mut());
                    }
                    for _ in 0..1 - rest % 2 {
                        for _ in 0..guests {
                            boundary.forward(&mut *context, env, &mut (), &mut *state);
                        }
                        let _ = chain(context, &queries, &in_dm, (rest, &mut rounded));
                        store(context, rest / 2, &rounded, attended.view_mut());
                    }
                } else {
                    for pair in 0..rest / 2 {
                        let next = history(context, 2 * pair + 1);
                        let first = chain(context, &queries, &in_dm, (2 * pair, &mut rounded));
                        to_dm(context, (&mut queries, pair + 1));
                        keep(context, 2 * pair, first, &mut kept);
                        in_dm = history(context, 2 * pair + 2);
                        let second = chain(context, &queries, &next, (2 * pair + 1, &mut rounded));
                        store(context, pair, &rounded, attended.view_mut());
                        keep(context, 2 * pair + 1, second, &mut kept);
                    }
                    // The weight queues behind the last wave's history and the stores issued before it: a
                    // store behind the weight would hold the chain that rounds into the stored rows.
                    for _ in 0..rest % 2 {
                        let other = history(context, rest);
                        let first = chain(context, &queries, &in_dm, (rest - 1, &mut rounded));
                        keep(context, rest - 1, first, &mut kept);
                        for _ in 0..guests {
                            boundary.forward(&mut *context, env, &mut (), &mut *state);
                        }
                        let second = chain(context, &queries, &other, (rest, &mut rounded));
                        store(context, rest / 2, &rounded, attended.view_mut());
                        keep(context, rest, second, &mut kept);
                    }
                    // A last wave alone: its pair's second wave is past the last, whose rows go to the
                    // sinks.
                    for _ in 0..1 - rest % 2 {
                        for _ in 0..guests {
                            boundary.forward(&mut *context, env, &mut (), &mut *state);
                        }
                        let only = chain(context, &queries, &in_dm, (rest, &mut rounded));
                        store(context, rest / 2, &rounded, attended.view_mut());
                        keep(context, rest, only, &mut kept);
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
            }
            Self::WideRounded::<Waves, Chips>::new()
        }
    }
}
