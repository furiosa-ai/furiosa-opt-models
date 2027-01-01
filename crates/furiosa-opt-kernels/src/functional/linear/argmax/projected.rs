//! The argmax of a projection onto more outputs than data memory holds, such as a vocabulary: each
//! slice keeps one pass of its block of weight rows at a time, and each pass issues the next pass's
//! weights before its own contraction, so the weights stream under the compute.
//!
//! - A pass's logits, each plus its bias, fold to each row's maximum and the rank of its first
//!   token while the pass is live; the passes' summaries then fold to the row's token.
//! - Every row of the input's envelope is projected, its lanes staged once a call.

use super::{Argmax, Selected};
use crate::functional::linear::Groups;
use crate::functional::normalization;
use crate::functional::normalization::{FeatureSlices, Spread};
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::contramap::{ClusterSwap, SwitchConfig};
use crate::primitives::hardware::engine::{TRF, VRF};
use crate::primitives::order::{Lanes as _, Packets};
use crate::primitives::reduce::Down;
use crate::primitives::{Contract, Map, Reduce, Transport, contract, contramap, map, reduce};
use crate::tensor::layout::RowGroups as Layout;
use crate::tensor::{Chip, alloc, dm, prelude::*, view};
use core::marker::PhantomData;

/// A slice's data memory is sixteen pages of 32 KiB.
const PAGE: usize = 32 * 1024;

/// Data memory two passes of BF16 weights may take: the rest holds a pass's FP32 logits, the
/// resident per-vocabulary vectors and the staged rows.
const WEIGHTS: usize = 9 * PAGE;

/// The most vocabulary rows a pass holds.
const ROWS: usize = 264;

/// The most passes unrolled together: each keeps the address of its own slot in the scratchpad,
/// which holds fewer than 64 of them.
const RUN: usize = 48;

/// A pass's rows come eight at a time, since a per-vocabulary vector holds eight rows a word.
const STEP: usize = 8;

/// Bytes that memory moves at once.
const BURST: usize = 256;

/// A slice's vocabulary rows one pass holds: the most rows, at most `ROWS`, whole multiples of
/// `STEP` and two passes within `WEIGHTS`, that split the slice's block of rows into passes.
#[derive(Clone, Debug)]
pub(crate) struct Pass<Hidden, V>(PhantomData<(Hidden, V)>);

impl<Hidden: AxisName, V: AxisName> AxisName for Pass<Hidden, V> {
    const NAME: Ident = Ident::new("Pass");

    const SIZE: usize = {
        let fit = WEIGHTS / (2 * 2 * <Chunk<Hidden> as M>::SIZE);
        let most = if fit < ROWS { fit } else { ROWS };
        let block = <Block<Hidden, V> as M>::SIZE;
        let mut rows = most - most % STEP;
        while rows > 0 && !block.is_multiple_of(rows) {
            rows -= STEP;
        }
        assert!(
            rows > 0,
            "no pass of whole steps splits the vocabulary block"
        );
        rows
    };
}

type PassRows<Hidden, V> = Symbol<Pass<Hidden, V>>;

/// The hidden features each slice contracts, its block of every hidden row.
#[derive(Clone, Debug)]
pub(crate) struct StreamTile<Hidden>(PhantomData<Hidden>);

impl<Hidden: AxisName> AxisName for StreamTile<Hidden> {
    const NAME: Ident = Ident::new("Contraction");

    const SIZE: usize = {
        let feature = <normalization::Chunk<Hidden> as AxisName>::SIZE;
        let mut chunk = match 2 * ROWS * (Hidden::SIZE / 16) * 2 <= WEIGHTS {
            true => Hidden::SIZE / 16,
            false => Hidden::SIZE / 32,
        };
        loop {
            // Slices share bursts evenly, or two bursts at least are a slice's own: of any other
            // share, memory reads the rest of a burst for no slice.
            let bytes = chunk * size_of::<bf16>();
            let whole =
                bytes.is_multiple_of(BURST) || BURST.is_multiple_of(bytes) || bytes > 2 * BURST;
            if chunk.is_multiple_of(feature) && whole {
                break chunk;
            }
            chunk *= 2;
        }
    };
}

type Chunk<Hidden> = Symbol<StreamTile<Hidden>>;

/// One of `PARTS` equal parts of the rows a projection's registers hold at once, 128 at most.
#[derive(Clone, Debug)]
pub(crate) struct Held<Hidden, const PARTS: usize = 1>(PhantomData<Hidden>);

impl<Hidden: AxisName, const PARTS: usize> AxisName for Held<Hidden, PARTS> {
    const NAME: Ident = Ident::new("Rows");
    const SIZE: usize = {
        let mut rows = 128;
        while rows * <Chunk<Hidden> as M>::SIZE * size_of::<bf16>() > TRF {
            rows /= 2;
        }
        rows / PARTS
    };
}

/// The features of each input row that one slice of a [`Spread`] holds.
type Feature<Hidden> = Symbol<normalization::Chunk<Hidden>>;

/// The slices sharing one row's contraction, `Hidden / chunk`.
type Parts<Hidden> = m![Hidden / ({ Chunk<Hidden> })];
/// The vocabulary rows one slice writes over every pass, `V * parts / 512`: its block of the
/// rows, `PassRows` a pass, since the blocks fill the `256 / parts` slots of both clusters.
type Block<Hidden, V> = m![(V, { Parts<Hidden> }) / 512];
/// The passes a slice's block takes.
type Passes<Hidden, V> = m![{ Block<Hidden, V> } / ({ PassRows<Hidden, V> })];

type Cluster<V> = m![V / (V / 2)];
type Slice<Hidden, V> =
    m![V % (V / 2) / ({ Block<Hidden, V> }), 1 # ({ m![1] }), { Parts<Hidden> }];
type Reduced<Hidden, V> = m![
    V % (V / 2) / ({ Block<Hidden, V> }),
    1 # ({ m![1] }),
    { m![1 # ({ Parts<Hidden> })] }
];

/// A vocabulary row's row groups, padded by one: a 512-byte step would hit the same four of a
/// slice's sixteen banks each cycle, which the emitter serializes against the weight stream.
type PaddedGroups = m![17];

/// One pass's logits of every row, in its vocabulary block's reduced slice.
type Logits<Hidden, V, R, P = Chip> = DmTensor<
    f32,
    P,
    Cluster<V>,
    Reduced<Hidden, V>,
    m![
        V % ({ PassRows<Hidden, V> }),
        { Groups<R> } # ({ PaddedGroups }),
        { Layout<R>::Lanes } # 8
    ],
>;

type Weights<P, Hidden, V> = DmTensor<
    bf16,
    P,
    Cluster<V>,
    Slice<Hidden, V>,
    m![
        V % ({ PassRows<Hidden, V> }),
        Hidden % ({ Chunk<Hidden> })
    ],
>;

/// The rows as the tensor-register lanes of every slice, each slice the rows' features in its chunk.
type Register<P, Hidden, V, R> = TrfTensor<
    bf16,
    P,
    Cluster<V>,
    Slice<Hidden, V>,
    m![{ Layout<R>::Lanes }],
    m![{ Groups<R> }, Hidden % ({ Chunk<Hidden> })],
>;

/// One per-vocabulary vector, every pass of each slice's block resident at once.
pub(crate) type Columns<Hidden, V, D, P = Chip> = DmTensor<
    D,
    P,
    Cluster<V>,
    Reduced<Hidden, V>,
    m![
        V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> }),
        V % ({ PassRows<Hidden, V> })
    ],
>;
/// One pass of a resident per-vocabulary vector.
type Column<Hidden, V> = m![
    1 # (V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })),
    V % ({ PassRows<Hidden, V> })
];

type PassTokens<Hidden, V> = m![V % ({ PassRows<Hidden, V> })];
type Index<Hidden, V> = m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })];
type Lanes<R> = m![{ Layout<R>::Lanes } # 8];

/// The rows' lanes, a group a packet.
type OfRows<R> = Packets<Groups<R>, Lanes<R>>;
/// Each row's fold over its `Count` summaries, the rows of `Batch` at a time.
type OverSummaries<V, Count, Batch, R> =
    Down<V, Packets<m![{ Batch }, { Count }], Lanes<R>>, Batch, Lanes<R>>;

/// The row groups whose `Count` summaries a pass holds in registers: the most that divide the groups
/// and leave the registers their cache.
#[derive(Clone, Debug)]
struct BatchSize<R, Count>(PhantomData<(R, Count)>);

impl<R: AxisName, Count: M + 'static> AxisName for BatchSize<R, Count> {
    const NAME: Ident = Ident::new("BatchSize");

    const SIZE: usize = {
        let mut size = if R::SIZE <= 64 {
            <Groups<R> as M>::SIZE
        } else {
            8
        };
        while size > 1 && size * Count::SIZE * 32 > VRF - 1024 {
            size /= 2;
        }
        assert!(<Groups<R> as M>::SIZE.is_multiple_of(size));
        size
    };
}

type Batch<R, Count> = m![{ Groups<R> } % ({ Symbol<BatchSize<R, Count>> })];

/// Takes every logit difference of at least 2^-100 in magnitude past -2^26, where the exponential
/// is 0: a smaller nonzero difference needs logits below 2^-76.
const SCALE: f32 = 1.0e38;
type Batches<R, Count> = m![{ Groups<R> } / ({ Symbol<BatchSize<R, Count>> })];

/// Each row's `Count` summaries in every slice of `S`.
type Summaries<P, D, V, Count, S, R> =
    DmTensor<D, P, Cluster<V>, S, m![{ Count }, { Groups<R> }, { Lanes<R> }]>;
/// Each row's one summary in every slice of `S`.
type Summary<P, D, V, S, R> = DmTensor<D, P, Cluster<V>, S, m![{ Groups<R> }, { Lanes<R> }]>;
type Stored<P, D, Hidden, V, R> = Summaries<P, D, V, Index<Hidden, V>, Reduced<Hidden, V>, R>;
/// One cluster's vocabulary groups.
type Blocks<Hidden, V> = m![V % (V / 2) / ({ Block<Hidden, V> })];

/// Every group's row summaries, in one slice of each cluster.
type Gathered<P, D, Hidden, V, R> = Summaries<P, D, V, Blocks<Hidden, V>, m![1 # 256], R>;
type Global<P, D, V, R> = Summary<P, D, V, m![1 # 256], R>;

impl<Hidden: AxisName, V: AxisName> Pass<Hidden, V> {
    /// Pass `at`'s maxima and the ranks of their first tokens, kept in the pass's slot.
    #[inline(always)]
    fn push<R: AxisName, P: M + 'static>(
        context: &mut Device,
        logits: &Logits<Hidden, V, R, P>,
        indices: &Columns<Hidden, V, i32, P>,
        (maximum, rank): (
            &mut Stored<P, f32, Hidden, V, R>,
            &mut Stored<P, i32, Hidden, V, R>,
        ),
        at: usize,
    ) {
        let iota = view::tile::<Index<Hidden, V>, 1, Column<Hidden, V>, _>(indices.view(), at);
        // Two lane halves remain in the reduction, of an eight-slot accumulator; the tensor unit
        // commits both summaries to their pass's slots, leaving DMA to the weight stream.
        type Slot<Hidden, V, R> = m![1 #{!} ({ Index<Hidden, V> }), { Groups<R> }, { Lanes<R> }];
        type Kept<P, D, Hidden, V, R> =
            DmTensor<D, P, Cluster<V>, Reduced<Hidden, V>, Slot<Hidden, V, R>>;
        type OverPass<Hidden, V, R> = OverSummaries<V, PassTokens<Hidden, V>, Groups<R>, R>;
        reduce(
            &mut *context,
            Reduce::<{ ReduceOp::Max }, Kept<P, f32, Hidden, V, R>, OverPass<Hidden, V, R>>::on(
                |logit| logit.fours(),
                |maximum| maximum.eights(),
            ),
            (
                logits.view(),
                view::tile::<Index<Hidden, V>, 1, Slot<Hidden, V, R>, _>(maximum.view_mut(), at),
            ),
        );
        let largest = contramap::<
            VrfTensor<f32, P, Cluster<V>, Reduced<Hidden, V>, m![{ Groups<R> }, { Lanes<R> }]>,
            { Transport::Direct(Tu::Sub) },
            OfRows<R>,
            _,
        >(
            &mut *context,
            view::tile::<
                Index<Hidden, V>,
                1,
                m![1 # ({ Index<Hidden, V> }), { Groups<R> }, { Lanes<R> }],
                _,
            >(maximum.view(), at),
        );
        // The token numbers as floats, the factor of a row's maxima below.
        type OfTokens<Hidden, V> = Packets<m![{ PassTokens<Hidden, V> } / 8], m![V % 8]>;
        let numbers = map(
            &mut *context,
            Map::<
                DmTensor<f32, P, Cluster<V>, Reduced<Hidden, V>, PassTokens<Hidden, V>>,
                OfTokens<Hidden, V>,
            >::words(|token| token.from_fixed(31)),
            iota,
        );
        let numbers = contramap::<
            VrfTensor<f32, P, Cluster<V>, Reduced<Hidden, V>, PassTokens<Hidden, V>>,
            { Transport::Direct(Tu::Sub) },
            OfTokens<Hidden, V>,
            _,
        >(&mut *context, numbers.view());
        // Only a maximum's difference is zero, the scale taking the rest past -2^26 or to -inf: exp
        // is 1 at the maxima, 0 elsewhere, and its largest token-number product is the first's.
        reduce(
            context,
            Reduce::<{ ReduceOp::Max }, Kept<P, i32, Hidden, V, R>, OverPass<Hidden, V, R>>::on(
                |logit| logit.fours().sub(&largest).mul(SCALE).exp().mul1(&numbers),
                |rank| rank.eights().to_fixed(31),
            ),
            (
                logits.view(),
                view::tile::<Index<Hidden, V>, 1, Slot<Hidden, V, R>, _>(rank.view_mut(), at),
            ),
        );
    }
}

/// The ranks and maxima of each row's summaries, and the row's maximum.
type Tied<'a, P, V, Count, S, R> = (
    &'a Summaries<P, i32, V, Count, S, R>,
    &'a Summaries<P, f32, V, Count, S, R>,
    &'a Summary<P, f32, V, S, R>,
);

impl<Hidden: AxisName, V: AxisName> Pass<Hidden, V> {
    /// The passes unrolled together: the most, at most [`RUN`], that split them evenly.
    const TOGETHER: usize = {
        let passes = <Passes<Hidden, V> as M>::SIZE;
        let mut run = if passes < RUN { passes } else { RUN };
        while !passes.is_multiple_of(run) {
            run -= 1;
        }
        run
    };

    /// Writes a per-vocabulary vector in DM as columns.
    #[inline(always)]
    pub(crate) fn land<D: MaterializableScalar, P: M + 'static>(
        device: &mut Device,
        vector: &HbmTensor<D, P, m![V]>,
    ) -> Columns<Hidden, V, D, P> {
        contramap::<Columns<Hidden, V, D, P>, { Transport::Tdma }, (), _>(device, vector.view())
    }

    /// Runs `pass` on each pass's written weights, pass `p + 1`'s weights issued before pass `p` runs.
    #[inline(always)]
    fn each<P: M + 'static>(
        device: &mut Device,
        weight: &HbmTensor<bf16, P, m![V, Hidden]>,
        mut pass: impl FnMut(&mut Device, &Weights<P, Hidden, V>, usize),
    ) {
        let mut run = |device: &mut Device, start: usize| {
            let mut current = contramap::<Weights<P, Hidden, V>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<
                    m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })],
                    1,
                    m![ V / ({ Block<Hidden, V> }), V % ({ PassRows<Hidden, V> }) # ({ Block<Hidden, V> }), Hidden ],
                    _,
                >(weight.view(), start),
            );
            #[unroll]
            for step in 0..const { Self::TOGETHER } {
                let mut next: Weights<P, Hidden, V> = dm();
                if step + 1 < const { Self::TOGETHER } {
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            view::tile::<
                                m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })],
                                1,
                                m![ V / ({ Block<Hidden, V> }), V % ({ PassRows<Hidden, V> }) # ({ Block<Hidden, V> }), Hidden ],
                                _,
                            >(weight.view(), start + step + 1),
                            next.view_mut(),
                        ),
                    );
                }
                pass(&mut *device, &current, start + step);
                current = next;
            }
        };
        if const { <Passes<Hidden, V> as M>::SIZE <= RUN } {
            run(device, 0);
        } else {
            for at in 0..const { <Passes<Hidden, V> as M>::SIZE / Self::TOGETHER } {
                run(&mut *device, at * const { Self::TOGETHER });
            }
        }
    }

    /// The bias of pass `at`'s outputs.
    #[inline(always)]
    fn offsets<P: M + 'static>(
        device: &mut Device,
        bias: &Columns<Hidden, V, f32, P>,
        at: usize,
    ) -> VrfTensor<f32, P, Cluster<V>, Reduced<Hidden, V>, m![V % ({ PassRows<Hidden, V> })]> {
        contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            view::tile::<
                m![V % ({ Block<Hidden, V> }) / ({ PassRows<Hidden, V> })],
                1,
                Column<Hidden, V>,
                _,
            >(bias.view(), at),
        )
    }

    /// The input rows as the tensor-register lanes of every slice, each slice the rows' features in
    /// its chunk.
    #[inline(always)]
    fn lanes<R: AxisName, P: M + 'static>(
        device: &mut Device,
        input: &Spread<Hidden, R, P>,
    ) -> Register<P, Hidden, V, R> {
        type Element<Hidden, R> = m![R, Hidden % ({ Feature<Hidden> })];
        type C<Hidden> = Chunk<Hidden>;
        type Slices<Hidden, V> = Slice<Hidden, V>;
        if const { Hidden::SIZE == 16 * 256 } {
            // Every slice holds sixteen features in both clusters, preserving the source addresses.
            let input: DmTensorView<_, _, Cluster<V>, m![Hidden / 16 # 256], Element<Hidden, R>> =
                view::relabel(input.view());
            contramap::<
                TrfTensor<_, _, _, _, _, _>,
                { Transport::Switch(Tu::Sub) },
                Packets<
                    m![
                        { Layout<R>::Lanes },
                        { Groups<R> },
                        Hidden % ({ C<Hidden> }) / 16
                    ],
                    m![Hidden % 16],
                    m![Hidden % 16],
                    m![{ Layout<R>::Lanes }, { Groups<R> }],
                    m![Hidden % 16],
                >,
                _,
            >(
                device,
                (
                    input,
                    SwitchConfig::TransposedBroadcast1 {
                        slice1: Hidden::SIZE / <C<Hidden> as M>::SIZE,
                        slice0: <C<Hidden> as M>::SIZE / 16,
                    },
                ),
            )
        } else if const { Hidden::SIZE > 16 * 256 } {
            // A slice holds several switch packets, delivered with other slices' parts innermost, so
            // the parts are written in DM before their lanes fill in feature order.
            let input = view::relabel::<
                DmTensorView<_, P, Cluster<V>, FeatureSlices<Hidden>, Element<Hidden, R>>,
                _,
            >(input.view());
            let mut staged: DmTensor<
                bf16,
                P,
                Cluster<V>,
                Slices<Hidden, V>,
                m![{ Groups<R> }, { Layout<R>::Lanes }, Hidden % ({ C<Hidden> })],
            > = dm();
            contramap::<
                DmTensor<_, _, _, Slices<Hidden, V>, m![1]>,
                { Transport::Switch(Tu::Sub) },
                Packets<
                    m![
                        { Layout<R>::Lanes },
                        { Groups<R> },
                        Hidden % ({ Feature<Hidden> }) / 16,
                        Hidden % ({ C<Hidden> }) / ({ Feature<Hidden> })
                    ],
                    m![Hidden % 16],
                    m![Hidden % 16],
                    m![
                        { Layout<R>::Lanes },
                        { Groups<R> },
                        Hidden % ({ Feature<Hidden> }) / 16
                    ],
                    m![Hidden % 16],
                >,
                _,
            >(
                &mut *device,
                (
                    input,
                    SwitchConfig::CustomBroadcast { ring_size: 256 },
                    staged.view_mut(),
                ),
            );
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                staged.view(),
            )
        } else {
            // Both physical clusters already hold every row; only the logical cluster axis changes.
            let input = view::relabel::<
                DmTensorView<_, P, Cluster<V>, m![Hidden / 16 # 256], Element<Hidden, R>>,
                _,
            >(input.view());
            contramap::<
                TrfTensor<_, _, _, _, _, _>,
                { Transport::Switch(Tu::Sub) },
                Packets<
                    m![
                        { Layout<R>::Lanes },
                        { Groups<R> },
                        Hidden % ({ C<Hidden> }) / 16
                    ],
                    m![Hidden % 16],
                    m![Hidden % 16],
                    m![{ Layout<R>::Lanes }, { Groups<R> }],
                    m![Hidden % 16],
                >,
                _,
            >(
                device,
                (input, SwitchConfig::CustomBroadcast { ring_size: 256 }),
            )
        }
    }
}

/// Each row's first maximum among its products with the vocabulary rows `weight` plus `bias`, by
/// `indices`, the reversed token IDs: a pass's logits are folded while they are live, so no row's
/// are stored whole.
impl<Hidden, V, R, P: M + 'static> Argmax
    for (
        &Spread<Hidden, R, P>,
        &HbmTensor<bf16, P, m![V, Hidden]>,
        &Columns<Hidden, V, f32, P>,
        &Columns<Hidden, V, i32, P>,
    )
where
    Hidden: AxisName,
    V: AxisName,
    R: AxisName,
{
    type Output = Selected<R, P>;

    #[inline(always)]
    fn forward(self, context: &mut Device) -> Self::Output {
        let (input, weight, bias, indices) = self;
        let mut maxima: Stored<P, f32, Hidden, V, R> = dm();
        let mut ranks: Stored<P, i32, Hidden, V, R> = dm();
        let lanes = Pass::<Hidden, V>::lanes(context, input);
        Pass::<Hidden, V>::each(context, weight, |device, weight, pass| {
            let bias = Pass::<Hidden, V>::offsets(device, bias, pass);
            let logits: Logits<Hidden, V, R, P> = contract(
                &mut *device,
                Contract::<
                    Logits<Hidden, V, R, P>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<
                            m![{ PassTokens<Hidden, V> }, Hidden % ({ Chunk<Hidden> }) / 16],
                            m![Hidden % 16],
                        >,
                        Packets<
                            m![{ PassTokens<Hidden, V> }, Hidden % ({ Chunk<Hidden> }) / 32, { Groups<R> }],
                            m![Hidden % 32],
                        >,
                        Packets<m![{ PassTokens<Hidden, V> }, { Groups<R> }], m![1]>,
                        Packets<m![{ PassTokens<Hidden, V> }, { Groups<R> }], Lanes<R>>,
                    >,
                >::then(LaneMode::Interleaved, |x| {
                    x.reduce_slices::<{ ReduceOp::Sum }, _, m![
                        V % ({ PassRows<Hidden, V> }),
                        { Groups<R> }
                    ]>()
                    .plain()
                    .fp(|x| x.add(&bias))
                }),
                (weight.view(), &lanes, ()),
            );
            Pass::push(device, &logits, indices, (&mut maxima, &mut ranks), pass);
        });
        // Tensor-unit operations run on one live slice per vocabulary group, where each group
        // settles its maximum and rank; tensor DMA gathers the summaries to fold per cluster.
        let local = reduce(
            &mut *context,
            Reduce::<
                { ReduceOp::Max },
                Summary<P, f32, V, Reduced<Hidden, V>, R>,
                OverSummaries<V, Index<Hidden, V>, Groups<R>, R>,
            >::on(|maximum| maximum.fours(), |maximum| maximum.eights()),
            maxima.view(),
        );
        let rank = BatchSize::<R, Index<Hidden, V>>::rank::<V, Reduced<Hidden, V>, _>(
            context,
            (&ranks, &maxima, &local),
        );
        // The groups' maxima and ranks move to one slice of each cluster.
        let mut maxima: Gathered<P, f32, Hidden, V, R> = dm();
        contramap::<_, { Transport::Tdma }, (), _>(context, (local.view(), maxima.view_mut()));
        let mut ranks: Gathered<P, i32, Hidden, V, R> = dm();
        contramap::<_, { Transport::Tdma }, (), _>(context, (rank.view(), ranks.view_mut()));
        let maximum = reduce(
            &mut *context,
            Reduce::<
                { ReduceOp::Max },
                Global<P, f32, V, R>,
                OverSummaries<V, Blocks<Hidden, V>, Groups<R>, R>,
            >::on(|maximum| maximum.fours(), |maximum| maximum.eights()),
            maxima.view(),
        );
        let other = contramap::<Global<P, f32, V, R>, { Transport::Tdma }, ClusterSwap, _>(
            context, &maximum,
        );
        let other = contramap::<
            VrfTensor<f32, P, Cluster<V>, m![1 # 256], m![{ Groups<R> }, { Lanes<R> }]>,
            { Transport::Direct(Tu::Sub) },
            OfRows<R>,
            _,
        >(&mut *context, other.view());
        let maximum = map(
            &mut *context,
            Map::<Global<P, f32, V, R>, OfRows<R>>::on(|x| x.max(&other)),
            maximum.view(),
        );
        let rank = BatchSize::<R, Blocks<Hidden, V>>::rank::<V, m![1 # 256], _>(
            context,
            (&ranks, &maxima, &maximum),
        );
        let other =
            contramap::<Global<P, i32, V, R>, { Transport::Tdma }, ClusterSwap, _>(context, &rank);
        let other = contramap::<
            VrfTensor<i32, P, Cluster<V>, m![1 # 256], m![{ Groups<R> }, { Lanes<R> }]>,
            { Transport::Direct(Tu::Sub) },
            OfRows<R>,
            _,
        >(&mut *context, other.view());
        let rank = map(
            &mut *context,
            Map::<Global<P, i32, V, R>, OfRows<R>>::words(|x| x.max(&other)),
            rank.view(),
        );
        let token = map(
            &mut *context,
            Map::<Global<P, i32, V, R>, OfRows<R>>::words(|rank| rank.rsub(V::SIZE as i32 - 1)),
            rank.view(),
        );
        if const { R::SIZE == 1 } {
            let token: DmTensor<i32, P, m![1 # 2], m![1 # 256], m![{ Groups<R> }, { Lanes<R> }]> =
                view::relabel(token);
            let mut output = alloc::<Selected<R, P>>();
            contramap::<_, { Transport::Tdma }, (), _>(context, (token.view(), output.view_mut()));
            output
        } else {
            view::relabel(token)
        }
    }
}

impl<Count: M + 'static, R: AxisName> BatchSize<R, Count> {
    /// Each row's largest rank among its `Count` summaries that tie its maximum, in every slice of
    /// `S`.
    #[inline(always)]
    fn rank<V: AxisName, S: M, P: M + 'static>(
        context: &mut Device,
        (ranks, maxima, maximum): Tied<'_, P, V, Count, S, R>,
    ) -> Summary<P, i32, V, S, R> {
        let maximum = contramap::<
            VrfTensor<f32, P, Cluster<V>, S, m![{ Groups<R> }, { Lanes<R> }]>,
            { Transport::Direct(Tu::Sub) },
            OfRows<R>,
            _,
        >(&mut *context, maximum.view());
        let shifted =
            map(
                &mut *context,
                Map::<
                    Summaries<P, f32, V, Count, S, R>,
                    Packets<m![{ Count }, { Groups<R> }], Lanes<R>>,
                >::fours(|x| x.sub(&maximum)),
                maxima.view(),
            );
        type Tile<Count, R> =
            m![{ Count }, 1 # ({ Batches<R, Count> }), { Batch<R, Count> }, { Lanes<R> }];
        type Place<Count, R> =
            m![1 #{!} ({ Batches<R, Count> }), { Batch<R, Count> }, { Lanes<R> }];
        let mut rank: Summary<P, i32, V, S, R> = dm();
        #[unroll]
        for batch in 0..<Batches<R, Count> as M>::SIZE {
            let ranks = contramap::<
                VrfTensor<i32, P, Cluster<V>, S, m![{ Batch<R, Count> }, { Count }, { Lanes<R> }]>,
                { Transport::Direct(Tu::Sub) },
                Packets<m![{ Batch<R, Count> }, { Count }], Lanes<R>>,
                _,
            >(
                &mut *context,
                view::tile::<Batches<R, Count>, 1, Tile<Count, R>, _>(ranks.view(), batch),
            );
            reduce(
                &mut *context,
                Reduce::<
                    { ReduceOp::Max },
                    DmTensor<i32, P, Cluster<V>, S, Place<Count, R>>,
                    OverSummaries<V, Count, Batch<R, Count>, R>,
                >::on(
                    |difference| difference.bits().add_sat(&ranks).fours(),
                    |rank| rank.eights(),
                ),
                (
                    view::tile::<Batches<R, Count>, 1, Tile<Count, R>, _>(shifted.view(), batch),
                    view::tile::<Batches<R, Count>, 1, Place<Count, R>, _>(rank.view_mut(), batch),
                ),
            );
        }
        rank
    }
}
