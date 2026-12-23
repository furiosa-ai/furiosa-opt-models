use super::*;
use crate::Module;

/// Attends each packed row of `items` over its history in `pool` into `attended`, 64 columns a wave
/// under the last wave's chain; `boundary` runs `guests` times once the last history is in flight.
impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName, Rows: AxisName, H, S, Env: Copy>
    Module<
        (
            (
                &HeadRows<Rows, KvHeads, Groups, Head>,
                &mut HeadRows<Rows, KvHeads, Groups, Head>,
            ),
            (
                &Packed<KvHeads, Head>,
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
                &Packed<KvHeads, Head>,
                Shape,
                (&Gather, Layer<&Blocks<KvHeads, Head>>),
            ),
            ((&H, &mut S), usize),
        ),
    ) {
        // Wave `wave`'s history, in flight: a column's block rounds, each block's 16 tokens four
        // on each of its token slices.
        let history = |context: &mut Device, wave: usize| -> Self::PackedInDm {
            let tables = &items.tables;
            let indices = &Tables::wave(&tables.entries, wave);
            let read = Read {
                pool: pool.1,
                indices,
                output: PhantomData,
            };
            let lengths = &Tables::wave(&tables.lengths, wave);
            let prefix = Prefix {
                read,
                lengths,
                offset: 0,
                sparse: PhantomData::<m![Round]>,
            };
            let in_dm: Self::PackedDm<
                bf16,
                m![Round, Block % 4, KeyValue, KvHeads % ({ Local<KvHeads> }), Head],
            > = pool.0.forward(&mut *context, env, &mut (), prefix);
            // SAFETY: a slice's block rounds of four tokens each are its 64 slots in order.
            unsafe { in_dm.reshape() }
        };
        // Pair `pair`'s queries and lane limits into their halves of `lanes`: a column's two rows
        // put a head on a token slice for its chain to spread, and its limits on each slice.
        let to_dm =
            |context: &mut Device,
             ((queries, limits), pair): (&mut Self::PackedLanes<Waves>, usize)| {
                let rows = Tables::pair(&items.tables.queries, pair);
                query
                    .gather::<m![Rows], m![KvHeads, Groups, Head]>()
                    .by_byte_offsets(&rows)
                    .to_dm_view(
                        &mut context.tdma,
                        queries
                            .view_mut()
                            .tile::<
                                m![Waves % 4 / 2],
                                1,
                                m![1 #{!} 2, Waves % 2, Pack, Groups, Head],
                            >(
                                pair % 2,
                            ),
                    );
                Tables::pair(&items.limits, pair).view().to_dm_view(
                    &mut context.tdma,
                    limits
                        .view_mut()
                        .tile::<m![Waves % 4 / 2], 1, m![1 #{!} 2, Waves % 2, Pack, 1 # 8]>(
                            pair % 2,
                        ),
                );
            };
        // Pair `pair`'s rounded rows stored: a group's first column writes its lanes' rows, every
        // other column lane its own sink.
        let store = |context: &mut Device,
                     pair: usize,
                     rounded: &Self::PackedRounded<Waves>,
                     attended: HbmTensorViewMut<
            '_,
            bf16,
            Chip,
            m![Rows, KvHeads, Groups, Head],
        >| {
            // SAFETY: each slice of a group holds its lanes' rows, so each column's first does.
            let leads: DmTensorView<
                '_,
                bf16,
                Chip,
                Self::ItemCluster,
                m![Column, 1 # 4],
                m![Waves % 2, Pack, KvHeads % ({ Local<KvHeads> }), Groups, Head],
            > = unsafe { rounded.view().reshape() };
            let outputs = Tables::pair(&items.tables.outputs, pair);
            attended
                .scatter::<m![Rows], m![KvHeads, Groups, Head]>()
                .by_byte_offsets(outputs.view())
                .from_dm_view(&mut context.tdma, leads);
        };
        // Wave `wave`'s rounded rows stored, the last wave of a launch and the first of its pair: a
        // group's first column writes its lanes' rows, every other column lane its own sink.
        let last =
            |context: &mut Device,
             wave: usize,
             rounded: &Self::PackedRounded<Waves>,
             attended: HbmTensorViewMut<'_, bf16, Chip, m![Rows, KvHeads, Groups, Head]>| {
                // SAFETY: each slice of a group holds its lanes' rows, so each column's first does.
                let leads: DmTensorView<
                    '_,
                    bf16,
                    Chip,
                    Self::ItemCluster,
                    m![Column, 1 # 4],
                    m![Waves % 2, Pack, KvHeads % ({ Local<KvHeads> }), Groups, Head],
                > = unsafe { rounded.view().reshape() };
                let lead =
                    leads.tile::<
                        m![Waves % 2],
                        1,
                        m![1 # 2, Pack, KvHeads % ({ Local<KvHeads> }), Groups, Head],
                    >(wave % 2);
                let outputs = Tables::wave(&items.tables.outputs, wave);
                attended
                    .scatter::<m![Rows], m![KvHeads, Groups, Head]>()
                    .by_byte_offsets(outputs.view())
                    .from_dm_view(&mut context.tdma, lead);
            };
        // Wave `wave`'s chain: both lanes of every group scored and normalized over the group,
        // their rows rounded into their half of `rounded`.
        let attend = |context: &mut Device,
                      (shape, keys): (Shape, &Self::PackedKeys),
                      (((queries, limits), in_dm), wave): (
            (&Self::PackedLanes<Waves>, &Self::PackedInDm),
            usize,
        ),
                      rounded: &mut Self::PackedRounded<Waves>| {
            let heads: Self::PackedDm<bf16, m![{ Self::PackedRows }, Head]> = Self::spread::<
                m![Pack, Groups, Head / 16],
                m![Pack, Groups, Head / 16, KvHeads % ({ Local<KvHeads> })],
                _,
                _,
                _,
                _,
                _,
            >(
                context,
                (queries, wave),
                SwitchConfig::CustomBroadcast { ring_size: 4 },
            );
            let limit: Self::PackedVrf<i32, m![Pack, 1 # 8]> = context
                .sub
                .begin(
                    limits
                        .view()
                        .tile::<m![Waves % 4], 1, m![1 # 4, Pack, 1 # 8]>(wave % 4),
                )
                .fetch::<m![Pack], m![1 # 8]>()
                .collect::<m![Pack], m![1 # 8]>()
                .to_vrf();
            self.attend::<m![Pack, Groups], m![Pack, Slot / 8], _, _, _, _, _, _>(
                context,
                ((&heads, &limit), (keys.view(), in_dm)),
                (shape.units, shape.depth),
                (wave, rounded),
            );
        };
        // Waves after the first; the whole layer's work of a domain without rows runs no trip.
        let (any, rest) = (shape.waves.min(1), shape.waves.max(1) - 1);
        for _ in 0..any {
            let mut rounded = <Self::PackedRounded<Waves>>::new();
            let mut lanes = (
                <Self::PackedQueries<Waves>>::new(),
                <Self::PackedLimits<Waves>>::new(),
            );
            // Only while the layer attends: a launch-long table on chip would hold its memory
            // through every other module.
            let keys: Self::PackedKeys = items.keys.to_dm(&mut context.tdma);
            to_dm(context, (&mut lanes, 0));
            let chain =
                |context: &mut Device,
                 lanes: &Self::PackedLanes<Waves>,
                 in_dm: &Self::PackedInDm,
                 (wave, rounded): (usize, &mut Self::PackedRounded<Waves>)| {
                    attend(context, (shape, &keys), ((lanes, in_dm), wave), rounded)
                };
            for pair in 0..rest / 2 {
                let in_dm = history(context, 2 * pair);
                chain(context, &lanes, &in_dm, (2 * pair, &mut rounded));
                to_dm(context, (&mut lanes, pair + 1));
                let next = history(context, 2 * pair + 1);
                chain(context, &lanes, &next, (2 * pair + 1, &mut rounded));
                store(context, pair, &rounded, attended.view_mut());
            }
            for _ in 0..rest % 2 {
                let in_dm = history(context, rest - 1);
                chain(context, &lanes, &in_dm, (rest - 1, &mut rounded));
                let other = history(context, rest);
                for _ in 0..guests {
                    boundary.forward(&mut *context, env, &mut (), &mut *state);
                }
                chain(context, &lanes, &other, (rest, &mut rounded));
                store(context, rest / 2, &rounded, attended.view_mut());
            }
            for _ in 0..1 - rest % 2 {
                let in_dm = history(context, rest);
                for _ in 0..guests {
                    boundary.forward(&mut *context, env, &mut (), &mut *state);
                }
                chain(context, &lanes, &in_dm, (rest, &mut rounded));
                last(context, rest, &rounded, attended.view_mut());
            }
        }
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Attention<KvHeads, Groups, Head> {
    pub(in super::super) fn attend_packed_wave<Rows: AxisName>(
        &self,
        context: &mut Device,
        query: &HeadRows<Rows, KvHeads, Groups, Head>,
        items: &Packed<KvHeads, Head>,
        shape: Shape,
        pool: (&Gather, Layer<&Blocks<KvHeads, Head>>),
        wave: usize,
        attended: &mut HeadRows<Rows, KvHeads, Groups, Head>,
    ) {
        let keys: Self::PackedKeys = items.keys.to_dm(&mut context.tdma);
        let rows = Tables::wave(&items.tables.queries, wave);
        let queries: DmTensor<
            bf16,
            Chip,
            Self::ItemCluster,
            m![Column, KvHeads % ({ Local<KvHeads> }) # 4],
            m![Pack, Groups, Head],
        > = query
            .gather::<m![Rows], m![KvHeads, Groups, Head]>()
            .by_byte_offsets(&rows)
            .to_dm(&mut context.tdma);
        let limit_dm: Self::PackedDm<i32, m![Pack, 1 # 8]> =
            Tables::wave(&items.limits, wave).to_dm(&mut context.tdma);
        let entries = Tables::wave(&items.tables.entries, wave);
        let lengths = Tables::wave(&items.tables.lengths, wave);
        let in_dm: Self::PackedDm<
            bf16,
            m![Round, Block % 4, KeyValue, KvHeads % ({ Local<KvHeads> }), Head],
        > = pool.0.forward(
            &mut *context,
            (),
            &mut (),
            Prefix {
                read: Read {
                    pool: pool.1,
                    indices: &entries,
                    output: PhantomData,
                },
                lengths: &lengths,
                offset: 0,
                sparse: PhantomData::<m![Round]>,
            },
        );
        // SAFETY: a slice's block rounds of four tokens each are its 64 slots in order.
        let in_dm: Self::PackedInDm = unsafe { in_dm.reshape() };
        let heads: Self::PackedDm<bf16, m![{ Self::PackedRows }, Head]> = context
            .main
            .begin(queries.view())
            .fetch::<m![Pack, Groups, Head / 16], m![Head % 16]>()
            .switch::<
                m![Column, Block / 4],
                m![Pack, Groups, Head / 16, KvHeads % ({ Local<KvHeads> })],
            >(SwitchConfig::CustomBroadcast { ring_size: 4 })
            .collect::<
                m![Pack, Groups, Head / 16, KvHeads % ({ Local<KvHeads> })],
                m![Head % 16],
            >()
            .commit_trim::<m![Head % 16]>()
            .commit();
        let limit: Self::PackedVrf<i32, m![Pack, 1 # 8]> = context
            .sub
            .begin(limit_dm.view())
            .fetch::<m![Pack], m![1 # 8]>()
            .collect::<m![Pack], m![1 # 8]>()
            .to_vrf();
        let mut rounded = <Self::PackedRounded<Waves>>::new();
        self.attend::<m![Pack, Groups], m![Pack, Slot / 8], _, _, _, _, _, _>(
            context,
            ((&heads, &limit), (keys.view(), &in_dm)),
            (shape.units, shape.depth),
            (0, &mut rounded),
        );
        // SAFETY: each slice of a group holds its lanes' rows, so each column's first does.
        let leads: DmTensorView<
            '_,
            bf16,
            Chip,
            Self::ItemCluster,
            m![Column, 1 # 4],
            m![Waves % 2, Pack, KvHeads % ({ Local<KvHeads> }), Groups, Head],
        > = unsafe { rounded.view().reshape() };
        let lead = leads.tile::<
            m![Waves % 2],
            1,
            m![1 # 2, Pack, KvHeads % ({ Local<KvHeads> }), Groups, Head],
        >(0);
        let outputs = Tables::wave(&items.tables.outputs, wave);
        attended
            .view_mut()
            .scatter::<m![Rows], m![KvHeads, Groups, Head]>()
            .by_byte_offsets(outputs.view())
            .from_dm_view(&mut context.tdma, lead);
    }
}
