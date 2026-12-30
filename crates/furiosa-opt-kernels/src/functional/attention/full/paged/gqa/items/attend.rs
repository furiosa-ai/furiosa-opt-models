use super::*;
use crate::primitives::Prefix;
use crate::primitives::contract::Nest;
use crate::primitives::hardware::ve::{Looked, Packets, Turned};
use crate::primitives::reduce::Along;
use crate::primitives::{
    Contract, Map, Monoid, Reduce, Transport, ZipWith, contract, contramap, map, reduce, zip_with,
};

/// Keys and values as the pool stores them, and the schedule that fits their fetch rate.
pub(crate) trait ItemKvScalar: MaterializableScalar + FetchCast<f32> {
    /// The factors of slots `T` outside and inside a head's 32-channel chunk of prepared values.
    type Outer<T: AxisName>: M;
    type Inner<T: AxisName>: M;
    /// Whether waves no row merges run a loop of their own, which keeps nothing for a merge and
    /// repeats the commands of the loop that does.
    const SPLIT_LOOP: bool;

    fn score_keys<
        KvHeads: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
        L: M,
        R: M,
    >(
        context: &mut Device,
        keys: DmTensorView<
            '_,
            Self,
            Chips,
            Cluster,
            S,
            m![T, KeyValue = 1 # 2, KvHeads % ({ Local<KvHeads> }), Head],
        >,
        lanes: &TrfTensor<bf16, Chips, Cluster, S, L, m![KvHeads % ({ Local<KvHeads> }), Head]>,
        scale: f32,
        units: usize,
        raw: DmTensorViewMut<'_, f32, Chips, Cluster, S, m![T / 8, { R }, T % 8]>,
    );

    /// The values of the first `units` units, every non-finite one zero.
    fn prepare_values<KvHeads: AxisName, Head: AxisName, Chips: M, Cluster: M, S: M, T: AxisName>(
        context: &mut Device,
        vals: DmTensorView<
            '_,
            Self,
            Chips,
            Cluster,
            S,
            m![T, KeyValue = 1 # 2, KvHeads % ({ Local<KvHeads> }), Head],
        >,
        units: usize,
    ) -> DmTensor<
        bf16,
        Chips,
        Cluster,
        S,
        m![
            { Self::Outer<T> },
            KvHeads % ({ Local<KvHeads> }),
            Head / 32,
            { Self::Inner<T> },
            Head % 32
        ],
    >;

    fn score_slot_keys<
        KvHeads: AxisName,
        Groups: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
        J: AxisName,
    >(
        context: &mut Device,
        keys: DmTensorView<'_, Self, Chips, Cluster, S, m![J, T, KeyValue = 1 # 2, KvHeads, Head]>,
        lanes: &TrfTensor<bf16, Chips, Cluster, S, m![Groups], m![J, KvHeads, Head]>,
        scale: f32,
    ) -> DmTensor<f32, Chips, Cluster, S, m![{ m![J, KvHeads, Groups] }, T]>;
}

impl ItemKvScalar for bf16 {
    type Outer<T: AxisName> = m![1];
    type Inner<T: AxisName> = m![T];
    const SPLIT_LOOP: bool = false;

    fn score_keys<
        KvHeads: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
        L: M,
        R: M,
    >(
        context: &mut Device,
        keys: DmTensorView<
            '_,
            Self,
            Chips,
            Cluster,
            S,
            m![T, KeyValue = 1 # 2, KvHeads % ({ Local<KvHeads> }), Head],
        >,
        lanes: &TrfTensor<bf16, Chips, Cluster, S, L, m![KvHeads % ({ Local<KvHeads> }), Head]>,
        scale: f32,
        units: usize,
        raw: DmTensorViewMut<'_, f32, Chips, Cluster, S, m![T / 8, { R }, T % 8]>,
    ) {
        type Keys<T, KvHeads> = m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8];
        type Fetches<T, KvHeads, Head> =
            Packets<m![{ Keys<T, KvHeads> }, Head / 16], m![Head % 16]>;
        contract(
            &mut *context,
            Contract::<
                DmTensor<f32, _, _, _, m![1]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Fetches<T, KvHeads, Head>,
                    Packets<m![{ Keys<T, KvHeads> }, Head / 32], m![Head % 32]>,
                    Packets<Keys<T, KvHeads>, m![1]>,
                    Packets<
                        Keys<T, KvHeads>,
                        m![{ L } # 8],
                        Turned<
                            m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8 / 2, { L }],
                            m![T % 2],
                        >,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| x.scale(scale)),
            (keys, lanes, (raw, Prefix::<m![T / 8]>::new(units))),
        );
    }

    fn prepare_values<
        KvHeads: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
    >(
        context: &mut Device,
        vals: DmTensorView<
            '_,
            Self,
            Chips,
            Cluster,
            S,
            m![T, KeyValue = 1 # 2, KvHeads % ({ Local<KvHeads> }), Head],
        >,
        _: usize,
    ) -> DmTensor<
        bf16,
        Chips,
        Cluster,
        S,
        m![1, KvHeads % ({ Local<KvHeads> }), Head / 32, T, Head % 32],
    > {
        zip_with(
            context,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, ()| {
                x.compared([
                    Cmp::Less(f32::INFINITY),
                    Cmp::Greater(f32::NEG_INFINITY),
                    Cmp::False,
                    Cmp::False,
                ])
                .and(Branched::imm(CLEARED, 0.0f32).imm(SECOND_CLEARED, 0.0f32))
            }),
            (vals, ()),
        )
    }

    fn score_slot_keys<
        KvHeads: AxisName,
        Groups: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
        J: AxisName,
    >(
        context: &mut Device,
        keys: DmTensorView<'_, Self, Chips, Cluster, S, m![J, T, KeyValue = 1 # 2, KvHeads, Head]>,
        lanes: &TrfTensor<bf16, Chips, Cluster, S, m![Groups], m![J, KvHeads, Head]>,
        scale: f32,
    ) -> DmTensor<f32, Chips, Cluster, S, m![{ m![J, KvHeads, Groups] }, T]> {
        contract(
            &mut *context,
            Contract::<
                DmTensor<f32, _, _, _, _>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![J, KvHeads, T, Head / 16], m![Head % 16]>,
                    Packets<m![J, KvHeads, T, Head / 32], m![Head % 32]>,
                    Packets<m![J, KvHeads, T], m![1]>,
                    Packets<
                        m![J, KvHeads, T],
                        m![Groups # 8],
                        Turned<m![J, KvHeads, T / 2, Groups], m![T % 2]>,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| x.scale(scale)),
            (keys, lanes, ()),
        )
    }
}

impl ItemKvScalar for f8e4m3 {
    type Outer<T: AxisName> = m![T / 8];
    type Inner<T: AxisName> = m![T % 8];
    const SPLIT_LOOP: bool = true;

    fn score_keys<
        KvHeads: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
        L: M,
        R: M,
    >(
        context: &mut Device,
        keys: DmTensorView<
            '_,
            Self,
            Chips,
            Cluster,
            S,
            m![T, KeyValue = 1 # 2, KvHeads % ({ Local<KvHeads> }), Head],
        >,
        lanes: &TrfTensor<bf16, Chips, Cluster, S, L, m![KvHeads % ({ Local<KvHeads> }), Head]>,
        scale: f32,
        units: usize,
        raw: DmTensorViewMut<'_, f32, Chips, Cluster, S, m![T / 8, { R }, T % 8]>,
    ) {
        contract(
            context,
            Contract::<
                DmTensor<f32, Chips, Cluster, S, m![T / 8, { R }, T % 8]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Looked<
                        bf16,
                        Packets<
                            m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8, Head / 16],
                            m![Head % 16],
                        >,
                    >,
                    Packets<
                        m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8, Head / 32],
                        m![Head % 32],
                    >,
                    Packets<m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8], m![1]>,
                    Packets<
                        m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8],
                        m![{ L } # 8],
                        Turned<
                            m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8 / 2, { L }],
                            m![T % 2],
                        >,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| x.scale(scale)),
            (keys, lanes, (raw, Prefix::<m![T / 8]>::new(units))),
        );
    }

    fn prepare_values<
        KvHeads: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
    >(
        context: &mut Device,
        vals: DmTensorView<
            '_,
            Self,
            Chips,
            Cluster,
            S,
            m![T, KeyValue = 1 # 2, KvHeads % ({ Local<KvHeads> }), Head],
        >,
        units: usize,
    ) -> DmTensor<
        bf16,
        Chips,
        Cluster,
        S,
        m![T / 8, KvHeads % ({ Local<KvHeads> }), Head / 32, T % 8, Head % 32],
    > {
        let mut out: DmTensor<
            bf16,
            Chips,
            Cluster,
            S,
            m![T / 8, KvHeads % ({ Local<KvHeads> }), Head / 32, T % 8, Head % 32],
        > = DmTensor::new();
        map(
            context,
            Map::<
                DmTensor<
                    bf16,
                    Chips,
                    Cluster,
                    S,
                    m![T / 8, KvHeads % ({ Local<KvHeads> }), Head / 32, T % 8, Head % 32],
                >,
                Packets<
                    m![T / 8, KvHeads % ({ Local<KvHeads> }), Head / 32, T % 8, Head % 32 / 8],
                    m![Head % 8],
                >,
            >::on(|x| x),
            (vals, out.view_mut(), Prefix::<m![T / 8]>::new(units)),
        );
        out
    }

    fn score_slot_keys<
        KvHeads: AxisName,
        Groups: AxisName,
        Head: AxisName,
        Chips: M,
        Cluster: M,
        S: M,
        T: AxisName,
        J: AxisName,
    >(
        context: &mut Device,
        keys: DmTensorView<'_, Self, Chips, Cluster, S, m![J, T, KeyValue = 1 # 2, KvHeads, Head]>,
        lanes: &TrfTensor<bf16, Chips, Cluster, S, m![Groups], m![J, KvHeads, Head]>,
        scale: f32,
    ) -> DmTensor<f32, Chips, Cluster, S, m![{ m![J, KvHeads, Groups] }, T]> {
        contract(
            context,
            Contract::<
                DmTensor<f32, Chips, Cluster, S, m![{ m![J, KvHeads, Groups] }, T]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Looked<bf16, Packets<m![J, KvHeads, T, Head / 16], m![Head % 16]>>,
                    Packets<m![J, KvHeads, T, Head / 32], m![Head % 32]>,
                    Packets<m![J, KvHeads, T], m![1]>,
                    Packets<
                        m![J, KvHeads, T],
                        m![Groups # 8],
                        Turned<m![J, KvHeads, T / 2, Groups], m![T % 2]>,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| x.scale(scale)),
            (keys, lanes, ()),
        )
    }
}

#[allow(
    dead_code,
    reason = "the lint misses uses of inherent associated types"
)]
impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Attention<KvHeads, Groups, Head> {
    /// A tensor of every token slice `S` of a cluster's columns, `E` its elements.
    pub(super) type ItemDm<S: M, D: Scalar, E: M, Chips: M> =
        DmTensor<D, Chips, Self::ItemCluster, S, E>;
    pub(super) type ItemVrf<S: M, D: MaterializableScalar, E: M, Chips: M> =
        VrfTensor<D, Chips, Self::ItemCluster, S, E>;
    /// A head's 32-channel chunk of consecutive slots is contiguous, so the value contraction's
    /// fetch steps slots 64 bytes apart rather than on one bank group.
    type ItemValues<S: M, T: AxisName, Chips: M, Kv: ItemKvScalar> = Self::ItemDm<
        S,
        bf16,
        m![
            { Kv::Outer<T> },
            KvHeads % ({ Local<KvHeads> }),
            Head / 32,
            { Kv::Inner<T> },
            Head % 32
        ],
        Chips,
    >;
    /// What a merge keeps of a wave on slices `S` of rows `R`: each row's f32 output, mass and
    /// largest score.
    pub(super) type Kept<S: M, R: M, Chips: M> = (
        Self::ItemDm<S, f32, m![{ R }, Head], Chips>,
        Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips>,
        Self::ItemVrf<S, f32, m![{ R }, 1 # 8], Chips>,
    );

    /// Wave `wave`'s queries of `queries`, each query row `R` spread by `switch` over the token
    /// slices `S` of its column: fetched as `F` and switched as `W`.
    pub(super) fn spread<F: M, W: M, Q: M, P: M, Waves: AxisName, S: M, R: M, Chips: M>(
        context: &mut Device,
        (queries, wave): (
            &DmTensor<bf16, Chips, Self::ItemCluster, P, m![Waves % 4, { Q }]>,
            usize,
        ),
        switch: SwitchConfig,
    ) -> Self::ItemDm<S, bf16, m![{ R }, Head], Chips> {
        contramap::<
            DmTensor<_, _, _, S, _>,
            { Transport::Switch(Tu::Main) },
            Packets<W, m![Head % 16], m![Head % 16], F, m![Head % 16]>,
            _,
        >(
            &mut *context,
            (
                queries
                    .view()
                    .tile::<m![Waves % 4], 1, m![1 # 4, { Q }]>(wave % 4),
                switch,
            ),
        )
    }

    /// Wave `wave`'s chain on slices `S`: query lanes scored over `in_dm`'s first `units` units
    /// below their `limit`, normalized over `2^depth` slices into `rounded`; returns what merges.
    pub(super) fn attend<
        L: M,
        U: M,
        S: M,
        T: AxisName,
        R: M,
        Keys: M,
        Limit: M,
        Waves: AxisName,
        Chips: M,
        Kv: ItemKvScalar,
    >(
        &self,
        context: &mut Device,
        ((heads, limit), (keys, in_dm)): (
            (
                &Self::ItemDm<S, bf16, m![{ R }, Head], Chips>,
                &Self::ItemVrf<S, i32, Limit, Chips>,
            ),
            (
                &Self::ItemDm<S, i32, Keys, Chips>,
                &Self::ItemDm<S, Kv, m![T, KeyValue, KvHeads % ({ Local<KvHeads> }), Head], Chips>,
            ),
        ),
        (units, depth): (usize, usize),
        (wave, rounded): (
            usize,
            &mut Self::ItemDm<S, bf16, m![Waves % 2, { R }, Head], Chips>,
        ),
    ) -> Self::Kept<S, R, Chips> {
        let operand = |context: &mut Device,
                       local: &Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips>|
         -> Self::ItemVrf<S, f32, m![{ R }, 1 # 8], Chips> {
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                context,
                local.view(),
            )
        };
        // The slots each row sees, as tags: those whose key position is below its limit.
        let distance: Self::ItemDm<S, i32, Keys, Chips> = zip_with(
            context,
            ZipWith::<DmTensor<i32, _, _, _, _>>::words(|x, limit| x.sub(limit)),
            (keys.view(), limit),
        );
        let present: Self::ItemVrf<S, i4, m![{ R }, T], Chips> = map(
            context,
            Map::<VrfTensor<i4, _, _, _, _>>::tags([
                Cmp::Less(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]),
            distance.view(),
        );
        let lanes: TrfTensor<
            bf16,
            Chips,
            Self::ItemCluster,
            S,
            L,
            m![KvHeads % ({ Local<KvHeads> }), Head],
        > = contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            context,
            heads.view(),
        );
        // Every row's scores over each slice's first `units` eight-slot units, from one key
        // stream; later slots keep any bits.
        let mut raw = <Self::ItemDm<S, f32, m![T / 8, { R }, T % 8], Chips>>::new();
        Kv::score_keys::<KvHeads, Head, Chips, Self::ItemCluster, S, T, L, R>(
            context,
            in_dm.view().tile::<
                m![KeyValue],
                1,
                m![T, KeyValue = 1 # 2, KvHeads % ({ Local<KvHeads> }), Head],
            >(0),
            &lanes,
            self.scale,
            units,
            raw.view_mut(),
        );
        // The values, every non-finite one zero: a slot past a column's blocks may hold any
        // bits, and a zero probability times NaN is NaN.
        let values: Self::ItemValues<S, T, Chips, Kv> =
            Kv::prepare_values::<KvHeads, Head, Chips, Self::ItemCluster, S, T>(
                context,
                in_dm
                    .view()
                    .tile::<
                        m![KeyValue],
                        1,
                        m![T, KeyValue = 1 # 2, KvHeads % ({ Local<KvHeads> }), Head],
                    >(1),
                units,
            );
        // Each row's largest score over its group, the scores masked as read.
        let local: Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips> = reduce(
            context,
            Reduce::<
                { Monoid::Max },
                Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips>,
                Along<T, Packets<m![{ R }, T / 8], m![T % 8]>, R>,
            >::untagged(
                |x| {
                    x.tagged(&present)
                        .and(Branched::imm(CLEARED, 0.0f32))
                        .narrow()
                        .add(Branched::imm(CLEARED, f32::NEG_INFINITY))
                },
                |m| m.pad(),
            ),
            raw.view(),
        );
        let top: Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips> = reduce(
            context,
            Reduce::<
                { Monoid::Max },
                Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips>,
                reduce::Slices<Packets<R, m![1 # 8]>>,
            >::new()
            .within(reduce::Span(depth)),
            local.view(),
        );
        let top = operand(context, &top);
        // Unnormalized probabilities, so each row's largest is exactly one in bf16; a masked
        // key's zero less infinity is negative infinity, whose probability is zero.
        let probabilities: Self::ItemDm<S, bf16, m![{ R }, T], Chips> = zip_with(
            context,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, (present, top)| {
                x.tagged(present)
                    .and(Branched::imm(CLEARED, 0.0f32))
                    .narrow()
                    .sub(Branched::imm(CLEARED, f32::INFINITY).rf(ADMITTED, top))
                    .exp()
                    .widen()
            }),
            (raw.view(), (&present, &top)),
        );
        // Each row's mass over its group, the rounded probabilities summed so the weights
        // divide to one; an empty row's mass is the epsilon, so its output is zero.
        let local: Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips> = reduce(
            context,
            Reduce::<
                { Monoid::Sum },
                Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips>,
                Along<T, Packets<m![{ R }, T / 8], m![T % 8]>, R>,
            >::on(|x| x.narrow(), |s| s.pad().plus(1e-6f32 / 2.0)),
            probabilities.view(),
        );
        let mass: Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips> = reduce(
            context,
            Reduce::<
                { Monoid::Sum },
                Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips>,
                reduce::Slices<Packets<R, m![1 # 8]>>,
            >::new()
            .within(reduce::Span(depth)),
            local.view(),
        );
        let total = operand(context, &mass);
        let weights: TrfTensor<
            bf16,
            Chips,
            Self::ItemCluster,
            S,
            L,
            m![KvHeads % ({ Local<KvHeads> }), T],
        > = contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            context,
            probabilities.view(),
        );
        // Each row's attention in f32 on every slice of its group: the scored units' values
        // weighted by every lane, reduced over the group and divided by the mass in one pass.
        let output: Self::ItemDm<S, f32, m![{ R }, Head], Chips> = contract(
            context,
            Contract::<
                Self::ItemDm<S, f32, m![{ R }, Head], Chips>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![Head / 32, KvHeads % ({ Local<KvHeads> }), T, Head % 32 / 16],
                        m![Head % 16],
                        m![Head % 16],
                        m![Head / 32, KvHeads % ({ Local<KvHeads> }), T],
                        m![Head % 32],
                    >,
                    Packets<m![Head / 32, KvHeads % ({ Local<KvHeads> }), T], m![Head % 32]>,
                    Packets<m![Head / 32, KvHeads % ({ Local<KvHeads> })], m![Head % 32]>,
                    Packets<
                        m![Head / 32, KvHeads % ({ Local<KvHeads> }), { L }, Head % 32 / 8],
                        m![Head % 8],
                    >,
                >,
            >::then(LaneMode::Sequential, |x| {
                x.reduce_span::<{ Monoid::Sum }>(reduce::Span(depth))
                    .plain()
                    .narrow()
                    .div(&total)
                    .widen()
            })
            .first(Prefix::<m![T / 8]>::new(units)),
            (values.view(), &weights, ()),
        );
        zip_with(
            context,
            ZipWith::<DmTensor<bf16, _, _, _, m![{ R }, Head]>>::eights(|x, ()| x.plain()),
            (
                output.view(),
                (),
                rounded
                    .view_mut()
                    .tile::<m![Waves % 2], 1, m![1 #{!} 2, { R }, Head]>(wave % 2),
            ),
        );
        (output, mass, top)
    }
}
