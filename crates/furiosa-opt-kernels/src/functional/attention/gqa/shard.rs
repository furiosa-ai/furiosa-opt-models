use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

use crate::functional::attention::softmax::merge::merge;
use crate::primitives::contract::Nest;
use crate::primitives::contramap::Transposed;
use crate::primitives::order::Packets;
use crate::primitives::reduce::{Along, Down};
use crate::primitives::{
    Contract, Map, Reduce, Transport, ZipWith, contract, contramap, map, reduce, zip_with,
};

type Chip<G> = <G as Partition>::Chip;

axes![Summand = 2];

/// The row groups `Count` that partition `G` attends in one pass.
struct Sharded<G, Count>(PhantomData<(G, Count)>);

type Slots<G, Count, D = bf16> = DmTensor<
    D,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ Count }, { <G as Partition>::Groups }, {
        <G as Partition>::Keys
    }],
>;

type Mask<G, Count> = VrfTensor<
    f32,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ Count }, { <G as Partition>::Groups }, {
        <G as Partition>::Keys
    }],
>;

pub(crate) type Local<G, Count = <G as Partition>::Rows> = DmTensor<
    f32,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{Count}, {<G as Partition>::Groups}, 1 # 8],
>;

type Statistics<G, Count = <G as Partition>::Rows> = VrfTensor<
    f32,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{Count}, {<G as Partition>::Groups}, 1 # 8],
>;

pub(crate) type Partial<G, Count = <G as Partition>::Rows> = DmTensor<
    f32,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ Count }, { <G as Partition>::Groups }, {
        <G as Partition>::Head
    }],
>;

type Terms<G> = DmTensor<
    f32,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![
        { <G as Partition>::Rows },
        { <G as Partition>::Groups },
        { <G as Partition>::Head } / 8,
        Summand,
        { <G as Partition>::Head } % 8
    ],
>;

pub(crate) type Attended<G> = DmTensor<
    bf16,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Merged,
    m![{ <G as Partition>::Rows }, { <G as Partition>::Groups }, {
        <G as Partition>::Head
    }],
>;

/// The mappings and the score scale that shard-local attention shares with its softmax reduction.
pub(crate) trait Partition: Sized {
    type Chip: M;
    type Cluster: M;
    type Slices: M;
    type Agreed: M;
    type Merged: M;
    type Rows: M;
    type Groups: M;
    type Head: M;
    type Keys: M;
    type Key: AxisName;

    const SHARDS: usize;
    /// The immediate the logits are divided by; its reciprocal is exactly the score scale.
    const DIVISOR: f32;

    fn windows(
        device: &mut Device,
        rest: usize,
        mut window: impl FnMut(&mut Device, usize) -> (Partial<Self>, Local<Self>),
    ) -> Attended<Self> {
        let first = window(device, 0);
        Self::folded(device, first, rest, window)
    }

    /// [`Self::windows`] whose first window has been attended.
    fn folded(
        device: &mut Device,
        (mut carry, mut running): (Partial<Self>, Local<Self>),
        rest: usize,
        mut window: impl FnMut(&mut Device, usize) -> (Partial<Self>, Local<Self>),
    ) -> Attended<Self> {
        for at in 0..rest {
            let (partial, lse) = window(device, at + 1);
            (carry, running) = Self::fold(device, &carry, &running, &partial, &lse);
        }
        Self::joined(device, (carry, running))
    }

    /// The heads of windows folded into one, over all their shards.
    fn joined(
        device: &mut Device,
        (carry, running): (Partial<Self>, Local<Self>),
    ) -> Attended<Self> {
        // Each of a head's shard slices adds its part of the epsilon, so it is added once.
        merge::<
            Self::Key,
            m![1],
            m![{ Self::Rows }, { Self::Groups }],
            Self::Head,
            Self::Agreed,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        >(
            device,
            (carry.view(), running.view()),
            const { 1e-6f32 / Self::SHARDS as f32 },
        )
    }

    fn attend<Count: M, Q: M, K: M, B: M, P: M, L: M>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, Q>,
        key: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, K>,
        value: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, K>,
        bias: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, B>,
        partial: DmTensorViewMut<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, P>,
        lse: DmTensorViewMut<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, L>,
    ) {
        let key = Sharded::<Self, Count>::keys(device, key);
        let logits: Slots<Self, Count> =
            Sharded::<Self, Count>::qk_logits::<bf16, _, _>(device, query, &key, bias);
        // Shard-local softmax avoids broadcasting scores and three inter-slice reductions.
        // Its sum returns as a register operand for normalizing the shard's weighted values.
        type WideKeys<G, Count> = Packets<
            m![
                { Count },
                { <G as Partition>::Groups },
                { <G as Partition>::Keys } / 8
            ],
            m![{ <G as Partition>::Keys } % 8],
            m![{ <G as Partition>::Keys } % 8],
            m![
                { Count },
                { <G as Partition>::Groups },
                { <G as Partition>::Keys } / 16
            ],
            m![{ <G as Partition>::Keys } % 16],
        >;
        let max: Statistics<Self, Count> = reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                Statistics<Self, Count>,
                Along<Self::Key, WideKeys<Self, Count>, m![{ Count }, { Self::Groups }]>,
            >::on(|x| x.narrow(), |m| m.pad()),
            logits.view(),
        );
        let weight: Slots<Self, Count> = zip_with(
            device,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, max| {
                x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                    .narrow()
                    .sub(Branched::rf(PRESENT, max))
                    .exp()
                    .widen()
            }),
            (logits.view(), &max),
        );
        // Empty shards need a finite divisor before their mass is marked absent.
        let sum: Local<Self, Count> = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                Local<Self, Count>,
                Along<Self::Key, WideKeys<Self, Count>, m![{ Count }, { Self::Groups }]>,
            >::on(|x| x.narrow(), |s| s.pad().plus(1e-6f32)),
            weight.view(),
        );
        let total = Sharded::<Self, Count>::operand(device, &sum);
        zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, m![{ Count }, { Self::Groups }, 1 # 8]>>::eights(
                |x, max| x.plain().first().ln().add(max).pad(),
            ),
            (sum.view(), &max, lse),
        );
        let value = Sharded::<Self, Count>::by_channel(device, value);
        let value = Sharded::<Self, Count>::values(device, &value);
        Sharded::<Self, Count>::weighted_sum(device, &weight, &total, &value, partial);
    }

    fn attend_precise<Count: M, Q: M, K: M, B: M, P: M, L: M>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, Q>,
        key: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, K>,
        value: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, K>,
        bias: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, B>,
        partial: DmTensorViewMut<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, P>,
        lse: DmTensorViewMut<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, L>,
    ) {
        // Both reads of the window come first, so the next may land in its place under the rest.
        let key = Sharded::<Self, Count>::keys(device, key);
        let value = Sharded::<Self, Count>::by_channel(device, value);
        let logits: Slots<Self, Count, f32> =
            Sharded::<Self, Count>::qk_logits::<f32, _, _>(device, query, &key, bias);
        type NarrowKeys<G, Count> = Packets<
            m![
                { Count },
                { <G as Partition>::Groups },
                { <G as Partition>::Keys } / 8
            ],
            m![{ <G as Partition>::Keys } % 8],
        >;
        let max: Statistics<Self, Count> = reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                Statistics<Self, Count>,
                Along<Self::Key, NarrowKeys<Self, Count>, m![{ Count }, { Self::Groups }]>,
            >::on(|x| x.narrow(), |m| m.pad()),
            logits.view(),
        );
        let weight: Slots<Self, Count, f32> = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, max| {
                x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                    .narrow()
                    .sub(Branched::rf(PRESENT, max))
                    .exp()
                    .widen()
            }),
            (logits.view(), &max),
        );
        // Empty shards need a finite divisor before their mass is marked absent.
        let sum: Local<Self, Count> = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                Local<Self, Count>,
                Along<Self::Key, NarrowKeys<Self, Count>, m![{ Count }, { Self::Groups }]>,
            >::on(|x| x.narrow(), |s| s.pad().plus(1e-6f32)),
            weight.view(),
        );
        let total = Sharded::<Self, Count>::operand(device, &sum);
        zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, m![{ Count }, { Self::Groups }, 1 # 8]>>::eights(
                |x, max| x.plain().first().ln().add(max).pad(),
            ),
            (sum.view(), &max, lse),
        );
        // Retain the softmax rounding residual through a second BF16 contraction.
        let high: Slots<Self, Count> = map(
            device,
            Map::<DmTensor<bf16, _, _, _, _>>::cast(),
            weight.view(),
        );
        let rounded: Mask<Self, Count> = contramap::<
            Mask<Self, Count>,
            { Transport::Direct(Tu::Sub) },
            Packets<
                m![{ Count }, { Self::Groups }, { Self::Keys } / 8],
                m![{ Self::Keys } % 8],
                m![{ Self::Keys } % 8],
                m![{ Count }, { Self::Groups }, { Self::Keys } / 16],
                m![{ Self::Keys } % 16],
            >,
            _,
        >(device, high.view());
        let low: Slots<Self, Count> = zip_with(
            device,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, rounded| {
                x.plain().narrow().sub(rounded).widen()
            }),
            (weight.view(), &rounded),
        );
        let mut a = Partial::<Self, Count>::new();
        let mut b = Partial::<Self, Count>::new();
        let value = Sharded::<Self, Count>::values(device, &value);
        Sharded::<Self, Count>::weighted_sum(device, &high, &total, &value, a.view_mut());
        Sharded::<Self, Count>::weighted_sum(device, &low, &total, &value, b.view_mut());
        zip_with(
            device,
            ZipWith::<
                Partial<Self, Count>,
                crate::primitives::zip_with::Interleave<
                    m![{ Count }, { Self::Groups }, { Self::Head } / 8],
                >,
            >::on(|pair, ()| pair.zip_add()),
            (a.view(), b.view(), (), partial),
        );
    }

    #[inline]
    fn fold(
        device: &mut Device,
        carry: &Partial<Self>,
        running: &Local<Self>,
        partial: &Partial<Self>,
        lse: &Local<Self>,
    ) -> (Partial<Self>, Local<Self>) {
        let shifted =
            |device: &mut Device, statistic: &Local<Self>, top: &Statistics<Self>| -> Local<Self> {
                zip_with(
                    device,
                    ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, top| {
                        x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                            .first()
                            .sub(Branched::rf(PRESENT, top))
                            .exp()
                            .pad()
                    }),
                    (statistic.view(), top),
                )
            };
        let share = |device: &mut Device,
                     shifted: &Local<Self>,
                     divisor: &Statistics<Self>|
         -> Statistics<Self> {
            map(device, Map::<Statistics<Self>, Packets<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>>::on(
                |x| x.first().div(divisor).pad(),
            ), shifted.view())
        };
        let scaled = |device: &mut Device,
                      term: &Partial<Self>,
                      share: &Statistics<Self>,
                      terms: &mut Terms<Self>,
                      at: usize| {
            zip_with(device, ZipWith::<DmTensor<f32, _, _, _, m![{ Self::Rows }, { Self::Groups }, { Self::Head }]>>::eights(
                |x,
                share| x.plain().narrow().mul(share).widen(),
            ), (
                    term.view(),
                    share,
                    terms
                        .view_mut()
                        .tile::<m![Summand], 1, m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8, Summand = 1 #{!} 2, { Self::Head } % 8]>(at),
                ));
        };
        let held: Statistics<Self> = Sharded::<Self, _>::operand(device, running);
        let top: Statistics<Self> = map(
            device,
            Map::<Statistics<Self>, Packets<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>>::on(
                |x| x.first().pad().max(&held),
            ),
            lse.view(),
        );
        let old = shifted(device, running, &top);
        let new = shifted(device, lse, &top);
        let new_operand: Statistics<Self> = Sharded::<Self, _>::operand(device, &new);
        let total: Local<Self> = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, new_operand| {
                x.plain().first().pad().plus(new_operand).max(1e-6f32)
            }),
            (old.view(), &new_operand),
        );
        let divisor: Statistics<Self> = Sharded::<Self, _>::operand(device, &total);
        let mut terms = Terms::<Self>::new();
        let old_share = share(device, &old, &divisor);
        scaled(device, carry, &old_share, &mut terms, 0);
        let new_share = share(device, &new, &divisor);
        scaled(device, partial, &new_share, &mut terms, 1);
        let folded: Partial<Self> = reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                Partial<Self>,
                Down<
                    Summand,
                    Packets<
                        m![
                            { Self::Rows },
                            { Self::Groups },
                            { Self::Head } / 8,
                            Summand
                        ],
                        m![{ Self::Head } % 8],
                    >,
                    m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                    m![{ Self::Head } % 8],
                >,
            >::on(|x| x.narrow(), |s| s.widen()),
            terms.view(),
        );
        let statistic: Local<Self> = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, top| {
                x.plain().first().ln().add(top).pad()
            }),
            (total.view(), &top),
        );
        (folded, statistic)
    }
}

const PRESENT: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// A shard's keys in registers, eight a lane group.
type Keys<G, Count> = TrfTensor<
    bf16,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ <G as Partition>::Keys } % 8],
    m![{ Count }, { <G as Partition>::Keys } / 8, {
        <G as Partition>::Head
    }],
>;

/// A shard's values, each channel over every key.
type ByChannel<G, Count> = DmTensor<
    bf16,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ Count }, { <G as Partition>::Head }, {
        <G as Partition>::Keys
    }],
>;

/// [`ByChannel`] in registers, eight channels a lane group.
type Values<G, Count> = TrfTensor<
    bf16,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ <G as Partition>::Head } % 8],
    m![{ Count }, { <G as Partition>::Head } / 8, {
        <G as Partition>::Keys
    }],
>;

impl<G: Partition, Count: M> Sharded<G, Count> {
    #[inline(always)]
    fn keys<K: M>(
        device: &mut Device,
        chunk: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, K>,
    ) -> Keys<G, Count> {
        contramap::<Keys<G, Count>, { Transport::Direct(Tu::Sub) }, (), _>(device, chunk)
    }

    #[inline(always)]
    fn qk_logits<Out: CommitScalar<Lane = f32> + FetchCast<f32>, Q: M, B: M>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, Q>,
        key: &Keys<G, Count>,
        bias: DmTensorView<'_, f32, Chip<G>, G::Cluster, G::Slices, B>,
    ) -> Slots<G, Count, Out> {
        type BiasOrder<G, Count> = Packets<
            m![
                { Count },
                { <G as Partition>::Groups },
                { <G as Partition>::Keys } / 8
            ],
            m![{ <G as Partition>::Keys } % 8],
        >;
        let mask: Mask<G, Count> = map(
            device,
            Map::<Mask<G, Count>, BiasOrder<G, Count>>::tagged([Cmp::Equal(0.0f32); 4], |x| {
                x.and(0.0f32).or(Branched::imm(
                    TagGuard::matches([
                        BitReq::One,
                        BitReq::Ignore,
                        BitReq::Ignore,
                        BitReq::Ignore,
                    ]),
                    f32::from_bits(u32::MAX),
                ))
            }),
            bias.clone(),
        );
        let bias: Mask<G, Count> = map(
            device,
            Map::<Mask<G, Count>, BiasOrder<G, Count>>::tagged([Cmp::Equal(0.0f32); 4], |x| {
                x.and(0.0f32).or(Branched::imm(
                    TagGuard::matches([
                        BitReq::Zero,
                        BitReq::Ignore,
                        BitReq::Ignore,
                        BitReq::Ignore,
                    ]),
                    f32::NEG_INFINITY,
                ))
            }),
            bias,
        );
        contract(
            device,
            Contract::<
                Slots<G, Count, Out>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![{ Count }, { G::Groups }, { G::Head } / 16], m![{ G::Head } % 16]>,
                    Packets<
                        m![{ Count }, { G::Groups }, { G::Head } / 32, { G::Keys } / 8],
                        m![{ G::Head } % 32],
                    >,
                    Packets<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![1]>,
                    Packets<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain()
                    .and(&mask)
                    .narrow()
                    .div(G::DIVISOR)
                    .widen()
                    .plus(&bias)
            }),
            (query, key, ()),
        )
    }

    #[inline(always)]
    fn by_channel<K: M>(
        device: &mut Device,
        chunk: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, K>,
    ) -> ByChannel<G, Count> {
        // Four channel groups of the same keys in turn: the rows of consecutive keys start in one bank,
        // and 64 reads of one bank in a row would hold the pass behind every transfer in flight.
        contramap::<
            ByChannel<G, Count>,
            { Transport::Te(Tu::Main) },
            Transposed<
                Packets<
                    m![
                        { Count },
                        { G::Head } / 32,
                        { G::Keys } / 4,
                        { G::Head } % 32 / 8,
                        { G::Keys } % 4
                    ],
                    m![{ G::Head } % 8 # 16],
                >,
                m![
                    { Count },
                    { G::Head } / 32,
                    { G::Keys } / 4,
                    { G::Head } % 32 / 8,
                    { G::Head } % 8
                ],
                m![{ G::Keys } % 4],
            >,
            _,
        >(device, chunk)
    }

    #[inline(always)]
    fn values(device: &mut Device, value: &ByChannel<G, Count>) -> Values<G, Count> {
        contramap::<Values<G, Count>, { Transport::Direct(Tu::Sub) }, (), _>(device, value.view())
    }

    #[inline(always)]
    fn weighted_sum<P: M>(
        device: &mut Device,
        weight: &Slots<G, Count>,
        total: &Statistics<G, Count>,
        value: &Values<G, Count>,
        output: DmTensorViewMut<'_, f32, Chip<G>, G::Cluster, G::Slices, P>,
    ) {
        contract(
            device,
            Contract::<
                Partial<G, Count>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![{ Count }, { G::Groups }, { G::Keys } / 16], m![{ G::Keys } % 16]>,
                    Packets<
                        m![{ Count }, { G::Groups }, { G::Keys } / 16, { G::Head } / 8],
                        m![{ G::Keys } % 16],
                    >,
                    Packets<m![{ Count }, { G::Groups }, { G::Head } / 8], m![1]>,
                    Packets<m![{ Count }, { G::Groups }, { G::Head } / 8], m![{ G::Head } % 8]>,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain().narrow().div(total).widen()
            }),
            (weight.view(), value, output),
        );
    }

    #[inline(always)]
    fn operand(device: &mut Device, scalar: &Local<G, Count>) -> Statistics<G, Count> {
        contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            scalar.view(),
        )
    }
}
