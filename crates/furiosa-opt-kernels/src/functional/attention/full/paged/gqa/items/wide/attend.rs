use super::*;
use crate::Module;
use crate::functional::embedding::gather::gather_prefix;
use crate::primitives::{Keyed, Transport, ZipWith, contramap, flat_map, zip_with};
use crate::tensor::cache::Block;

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
>
    Module<(
        (
            &HeadRows<QRows, KvHeads, Groups, Head, Chips>,
            &mut HeadRows<ORows, KvHeads, Groups, Head, Chips>,
        ),
        (
            &Wide<KvHeads, Head, Waves, Chips, Time>,
            Shape,
            Layer<&Blocks<KvHeads, Head, Block, Kv, Chips>>,
        ),
        ((&H, &mut S), usize),
    )> for Attention<KvHeads, Groups, Head>
where
    H: for<'s> Module<&'s mut S, Output = ()>,
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        ((query, attended), (items, shape, pool), ((boundary, state), guests)): (
            (
                &HeadRows<QRows, KvHeads, Groups, Head, Chips>,
                &mut HeadRows<ORows, KvHeads, Groups, Head, Chips>,
            ),
            (
                &Wide<KvHeads, Head, Waves, Chips, Time>,
                Shape,
                Layer<&Blocks<KvHeads, Head, Block, Kv, Chips>>,
            ),
            ((&H, &mut S), usize),
        ),
    ) {
        // Wave `wave`'s history, in flight.
        let history = |context: &mut Device, wave: usize| -> Self::WideInDm<Kv, Chips, Time> {
            let tables = &items.tables;
            let indices = &row(&tables.entries, wave);
            let read = Read {
                pool: pool,
                indices,
                output: PhantomData,
            };
            let lengths = &row(&tables.lengths, wave);
            let prefix = Prefix {
                read,
                lengths,
                offset: 0,
                sparse: PhantomData::<m![Time]>,
            };
            gather_prefix(&mut *context, prefix)
        };
        // Pair `pair`'s queries written in their half of `queries`: a column's query puts one
        // (head, group) row on a token slice, which its chain spreads over the column on chip.
        let to_dm =
            |context: &mut Device,
             (queries, pair): (&mut Self::WideQueries<Waves, Chips>, usize)| {
                let rows = row_pair(&items.tables.queries, pair);
                flat_map::<DmTensor<_, _, _, _, _>, Keyed<m![QRows], m![KvHeads, Groups, Head]>, _>(
                    context,
                    (
                        query,
                        &rows,
                        queries
                            .view_mut()
                            .tile::<m![Waves % 4 / 2], 1, m![1 #{!} 2, Waves % 2, Head]>(pair % 2),
                    ),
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
            let outputs = row_pair(&items.tables.outputs, pair);
            flat_map::<HbmTensor<_, _, _>, Keyed<m![ORows], m![KvHeads, Groups, Head]>, _>(
                context,
                (attended, &outputs, leads),
            );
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
                let lse: Self::WideLocal<Chips> = zip_with(
                    context,
                    ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, top| {
                        x.plain().first().ln().add(top).pad()
                    }),
                    (mass.view(), &top),
                );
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
                ) = (unsafe { output.view().reshape() }, unsafe {
                    lse.view().reshape()
                });
                let (to, by) = (row(&tables.partials, wave), row(&tables.scales, wave));
                flat_map::<HbmTensor<_, _, _>, Keyed<m![Columns], m![KvHeads, Groups, Head]>, _>(
                    context,
                    (partials.view_mut(), &to, output),
                );
                flat_map::<HbmTensor<_, _, _>, Keyed<m![Columns], m![KvHeads, Groups, Lane]>, _>(
                    context,
                    (scales.view_mut(), &by, lse),
                );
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
            let limit: Self::WideLimit<Chips> =
                contramap::<DmTensor<_, _, _, _, _>, { Transport::Switch(Tu::Main) }, (), _>(
                    context,
                    (
                        limits
                            .view()
                            .tile::<m![Waves], 1, m![Waves = 1 # Waves, 1 # 8]>(wave),
                        SwitchConfig::CustomBroadcast { ring_size: 16 },
                    ),
                );
            let limit: Self::WideVrf<i32, m![1 # 8], Chips> =
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    context,
                    limit.view(),
                );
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
            let keys = contramap::<Self::WideKeys<Chips, Time>, { Transport::Tdma }, (), _>(
                context,
                &items.keys,
            );
            let limits = contramap::<Self::WideLimits<Waves, Chips>, { Transport::Tdma }, (), _>(
                context,
                &items.limits,
            );
            to_dm(context, (&mut queries, 0));
            let in_dm = history(context, 0);
            (rounded, queries, keys, limits, in_dm)
        };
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
            if const { Kv::SPLIT_LOOP } && shape.merges == 0 {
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
                        boundary.forward(&mut *context, &mut *state);
                    }
                    let _ = chain(context, &queries, &other, (rest, &mut rounded));
                    store(context, rest / 2, &rounded, attended.view_mut());
                }
                for _ in 0..1 - rest % 2 {
                    for _ in 0..guests {
                        boundary.forward(&mut *context, &mut *state);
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
                        boundary.forward(&mut *context, &mut *state);
                    }
                    let second = chain(context, &queries, &other, (rest, &mut rounded));
                    store(context, rest / 2, &rounded, attended.view_mut());
                    keep(context, rest, second, &mut kept);
                }
                // A last wave alone: its pair's second wave is past the last, whose rows go to the
                // sinks.
                for _ in 0..1 - rest % 2 {
                    for _ in 0..guests {
                        boundary.forward(&mut *context, &mut *state);
                    }
                    let only = chain(context, &queries, &in_dm, (rest, &mut rounded));
                    store(context, rest / 2, &rounded, attended.view_mut());
                    keep(context, rest, only, &mut kept);
                }
                for tile in 0..shape.merges {
                    let merge = (&kept.0, &kept.1);
                    self.forward(&mut *context, (items, merge, tile, attended.view_mut()));
                }
            }
        }
    }
}
