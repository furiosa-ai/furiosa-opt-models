use super::*;
use crate::Module;
use crate::functional::embedding::gather::gather_prefix;
use crate::primitives::{Keyed, Transport, contramap, flat_map};
use crate::tensor::cache::Block;

/// Attends each packed row of `items` over its history in `pool` into `attended`, 64 columns a wave
/// under the last wave's chain; `boundary` runs `guests` times once the last history is in flight.
impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    QRows: AxisName,
    ORows: AxisName,
    Chips: M + 'static,
    Kv: attend::ItemKvScalar,
    H,
    S,
>
    Module<(
        (
            &HeadRows<QRows, KvHeads, Groups, Head, Chips>,
            &mut HeadRows<ORows, KvHeads, Groups, Head, Chips>,
        ),
        (
            &Packed<KvHeads, Head, Chips>,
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
                &Packed<KvHeads, Head, Chips>,
                Shape,
                Layer<&Blocks<KvHeads, Head, Block, Kv, Chips>>,
            ),
            ((&H, &mut S), usize),
        ),
    ) {
        // Wave `wave`'s history, in flight: a column's block rounds, each block's 16 tokens four
        // on each of its token slices.
        let history = |context: &mut Device, wave: usize| -> Self::PackedInDm<Kv, Chips> {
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
                sparse: PhantomData::<m![Round]>,
            };
            let in_dm: Self::PackedDm<
                Kv,
                m![Round, Block % 4, KeyValue, KvHeads % ({ Local<KvHeads> }), Head],
                Chips,
            > = gather_prefix(&mut *context, prefix);
            // SAFETY: a slice's block rounds of four tokens each are its 64 slots in order.
            unsafe { in_dm.reshape() }
        };
        // Pair `pair`'s queries and lane limits into their halves of `lanes`: a column's two rows
        // put a head on a token slice for its chain to spread, and its limits on each slice.
        let to_dm =
            |context: &mut Device,
             ((queries, limits), pair): (&mut Self::PackedLanes<Waves, Chips>, usize)| {
                let rows = row_pair(&items.tables.queries, pair);
                flat_map::<DmTensor<_, _, _, _, _>, Keyed<m![QRows], m![KvHeads, Groups, Head]>, _>(context, (query, &rows, queries
                            .view_mut()
                            .tile::<
                                m![Waves % 4 / 2],
                                1,
                                m![1 #{!} 2, Waves % 2, Pack, Groups, Head],
                            >(
                                pair % 2,
                            )));
                contramap::<_, { Transport::Tdma }, (), _>(
                    context,
                    (
                        row_pair(&items.limits, pair).view(),
                        limits
                            .view_mut()
                            .tile::<m![Waves % 4 / 2], 1, m![1 #{!} 2, Waves % 2, Pack, 1 # 8]>(
                                pair % 2,
                            ),
                    ),
                );
            };
        // Pair `pair`'s rounded rows stored: a group's first column writes its lanes' rows, every
        // other column lane its own sink.
        let store = |context: &mut Device,
                     pair: usize,
                     rounded: &Self::PackedRounded<Waves, Chips>,
                     attended: HbmTensorViewMut<
            '_,
            bf16,
            Chips,
            m![ORows, KvHeads, Groups, Head],
        >| {
            // SAFETY: each slice of a group holds its lanes' rows, so each column's first does.
            let leads: DmTensorView<
                '_,
                bf16,
                Chips,
                Self::ItemCluster,
                m![Column, 1 # 4],
                m![Waves % 2, Pack, KvHeads % ({ Local<KvHeads> }), Groups, Head],
            > = unsafe { rounded.view().reshape() };
            let outputs = row_pair(&items.tables.outputs, pair);
            flat_map::<HbmTensor<_, _, _>, Keyed<m![ORows], m![KvHeads, Groups, Head]>, _>(
                context,
                (attended, &outputs, leads),
            );
        };
        // Wave `wave`'s rounded rows stored, the last wave of a launch and the first of its pair: a
        // group's first column writes its lanes' rows, every other column lane its own sink.
        let last = |context: &mut Device,
                    wave: usize,
                    rounded: &Self::PackedRounded<Waves, Chips>,
                    attended: HbmTensorViewMut<
            '_,
            bf16,
            Chips,
            m![ORows, KvHeads, Groups, Head],
        >| {
            // SAFETY: each slice of a group holds its lanes' rows, so each column's first does.
            let leads: DmTensorView<
                '_,
                bf16,
                Chips,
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
            let outputs = row(&items.tables.outputs, wave);
            flat_map::<HbmTensor<_, _, _>, Keyed<m![ORows], m![KvHeads, Groups, Head]>, _>(
                context,
                (attended, &outputs, lead),
            );
        };
        // Wave `wave`'s chain: both lanes of every group scored and normalized over the group,
        // their rows rounded into their half of `rounded`.
        let attend = |context: &mut Device,
                      (shape, keys): (Shape, &Self::PackedKeys<Chips>),
                      (((queries, limits), in_dm), wave): (
            (
                &Self::PackedLanes<Waves, Chips>,
                &Self::PackedInDm<Kv, Chips>,
            ),
            usize,
        ),
                      rounded: &mut Self::PackedRounded<Waves, Chips>| {
            let heads: Self::PackedDm<bf16, m![{ Self::PackedRows }, Head], Chips> = Self::spread::<
                m![Pack, Groups, Head / 16],
                m![Pack, Groups, Head / 16, KvHeads % ({ Local<KvHeads> })],
                _,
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
            let limit: Self::PackedVrf<i32, m![Pack, 1 # 8], Chips> =
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    context,
                    limits
                        .view()
                        .tile::<m![Waves % 4], 1, m![1 # 4, Pack, 1 # 8]>(wave % 4),
                );
            self.attend::<m![Pack, Groups], m![Pack, Slot / 8], _, _, _, _, _, _, _, _>(
                context,
                ((&heads, &limit), (keys, in_dm)),
                (shape.units, shape.depth),
                (wave, rounded),
            );
        };
        // Waves after the first; the whole layer's work of a domain without rows runs no trip.
        let (any, rest) = (shape.waves.min(1), shape.waves.max(1) - 1);
        for _ in 0..any {
            let mut rounded = <Self::PackedRounded<Waves, Chips>>::new();
            let mut lanes = (
                <Self::PackedQueries<Waves, Chips>>::new(),
                <Self::PackedLimits<Waves, Chips>>::new(),
            );
            // Only while the layer attends: a launch-long table on chip would hold its memory
            // through every other module.
            let keys = contramap::<Self::PackedKeys<Chips>, { Transport::Tdma }, (), _>(
                context,
                &items.keys,
            );
            to_dm(context, (&mut lanes, 0));
            let mut in_dm = history(context, 0);
            let chain =
                |context: &mut Device,
                 lanes: &Self::PackedLanes<Waves, Chips>,
                 in_dm: &Self::PackedInDm<Kv, Chips>,
                 (wave, rounded): (usize, &mut Self::PackedRounded<Waves, Chips>)| {
                    attend(context, (shape, &keys), ((lanes, in_dm), wave), rounded)
                };
            // Two waves a trip into alternating buffers, each under the other's chain; a history
            // issues once the last arrives, behind the next pair's queries or this pair's rows.
            for pair in 0..rest / 2 {
                let next = history(context, 2 * pair + 1);
                chain(context, &lanes, &in_dm, (2 * pair, &mut rounded));
                to_dm(context, (&mut lanes, pair + 1));
                in_dm = history(context, 2 * pair + 2);
                chain(context, &lanes, &next, (2 * pair + 1, &mut rounded));
                store(context, pair, &rounded, attended.view_mut());
            }
            // The weight queues behind the last wave's history and the stores issued before it: a
            // store behind the weight would hold the chain that rounds into the stored rows.
            for _ in 0..rest % 2 {
                let other = history(context, rest);
                chain(context, &lanes, &in_dm, (rest - 1, &mut rounded));
                for _ in 0..guests {
                    boundary.forward(&mut *context, &mut *state);
                }
                chain(context, &lanes, &other, (rest, &mut rounded));
                store(context, rest / 2, &rounded, attended.view_mut());
            }
            // A last wave alone: its pair's second wave is past the last, so it stores its own
            // rows.
            for _ in 0..1 - rest % 2 {
                for _ in 0..guests {
                    boundary.forward(&mut *context, &mut *state);
                }
                chain(context, &lanes, &in_dm, (rest, &mut rounded));
                last(context, rest, &rounded, attended.view_mut());
            }
        }
    }
}
