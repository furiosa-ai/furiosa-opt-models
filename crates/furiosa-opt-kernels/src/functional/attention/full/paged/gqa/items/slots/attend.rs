use super::*;
use crate::Module;
use crate::primitives::contract::Nest;
use crate::primitives::hardware::ve::Packets;
use crate::primitives::reduce::Along;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{
    Contract, Entry, Keyed, Lengths, Map, Monoid, Reduce, Transport, ZipWith, contract, contramap,
    flat_map, map, reduce, zip_with,
};
use crate::tensor::cache::Block;

impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    QRows: AxisName,
    ORows: AxisName,
    D: ItemKvScalar,
    T: AxisName,
    J: AxisName,
    Chips: M + 'static,
    H,
    S,
>
    Module<(
        (
            &HeadRows<QRows, KvHeads, Groups, Head, Chips>,
            &mut HeadRows<ORows, KvHeads, Groups, Head, Chips>,
        ),
        (
            &Slots<KvHeads, Head, Waves, T, J, Chips>,
            Shape,
            Layer<&Blocks<KvHeads, Head, Block, D, Chips>>,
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
                &Slots<KvHeads, Head, Waves, T, J, Chips>,
                Shape,
                Layer<&Blocks<KvHeads, Head, Block, D, Chips>>,
            ),
            ((&H, &mut S), usize),
        ),
    ) {
        const {
            assert!(
                T::SIZE == Run::<KvHeads, D>::SIZE && J::SIZE == Slot::<KvHeads, D>::SIZE,
                "a column's runs hold a slice's 64 KiB of records"
            );
            assert!(
                T::SIZE.is_multiple_of(16),
                "a run's blocks fill whole 16-block register rows"
            );
            assert!(Groups::SIZE <= 4);
            assert!(Head::SIZE == 128);
        };
        let history_into =
            |context: &mut Device, wave: usize, dst: &mut Self::SlotsInDm<Chips, D, T, J>| {
                let indices = row(&items.entries, wave);
                let lengths = row(&items.lengths, wave);
                // SAFETY: the host bounds every index up to the longest run by this layer's blocks.
                flat_map::<DmTensor<_, _, _, _, _>, (), _>(
                    context,
                    (
                        unsafe { Entry::unchecked(&pool.blocks.tokens, pool.entry) },
                        &indices,
                        Lengths::<m![T], _, true>::new(&lengths, 0),
                        dst.view_mut(),
                    ),
                )
            };
        let gather_q =
            |context: &mut Device, grp: usize, dst: &mut Self::SlotsQueries<Chips, J>| {
                let grp_queries = row(&items.queries, grp);
                flat_map::<DmTensor<_, _, _, _, _>, Keyed<m![QRows], m![KvHeads, Groups, Head]>, _>(
                    context,
                    (query, &grp_queries, dst.view_mut()),
                );
            };
        let broadcast_q = |context: &mut Device,
                           staged: &Self::SlotsQueries<Chips, J>|
         -> Self::SlotsDm<Chips, bf16, m![{ Self::SlotsRows<J> }, Head]> {
            contramap::<
                DmTensor<_, _, _, ColumnSlices<m![Block]>, _>,
                { Transport::Switch(Tu::Main) },
                Packets<
                    m![J, KvHeads, Groups, Head / 16],
                    m![Head % 16],
                    m![Head % 16],
                    m![J, KvHeads, Groups, Head / 16],
                    m![Head % 16],
                >,
                _,
            >(
                &mut *context,
                (
                    staged.view(),
                    SwitchConfig::CustomBroadcast { ring_size: 16 },
                ),
            )
        };
        let (any, rest) = (shape.groups.min(1), shape.waves.max(1) - 1);
        // The waves of a group two at a time but for its last one or two: a wave in `current`
        // attends while the next arrives in `other`.
        let pairs = |context: &mut Device,
                     (base, tables): (usize, Self::SlotsTables<'_, Chips, T, J, Waves>),
                     (current, other): (
            &mut Self::SlotsInDm<Chips, D, T, J>,
            &mut Self::SlotsInDm<Chips, D, T, J>,
        ),
                     (even, odd, scale): (
            &mut Running<Self::SlotsLocal<Chips, J>, Self::SlotsPartial<Chips, J>>,
            &mut Running<Self::SlotsLocal<Chips, J>, Self::SlotsPartial<Chips, J>>,
            &mut Self::SlotsLocal<Chips, J>,
        )| {
            history_into(context, base + 1, other);
            let wave = (base, (&*odd, &mut *even, &mut *scale));
            self.slots_wave::<D, T, J, Waves, Chips, true>(context, tables, (current, wave));
            history_into(context, base + 2, current);
            let wave = (base + 1, (&*even, &mut *odd, &mut *scale));
            self.slots_wave::<D, T, J, Waves, Chips, false>(context, tables, (other, wave));
            for pair in 1..rest / 2 {
                history_into(context, base + 2 * pair + 1, other);
                let wave = (base + 2 * pair, (&*odd, &mut *even, &mut *scale));
                self.slots_wave::<D, T, J, Waves, Chips, false>(context, tables, (current, wave));
                history_into(context, base + 2 * pair + 2, current);
                let wave = (base + 2 * pair + 1, (&*even, &mut *odd, &mut *scale));
                self.slots_wave::<D, T, J, Waves, Chips, false>(context, tables, (other, wave));
            }
        };
        for _ in 0..any {
            let positions = contramap::<Self::SlotsDm<Chips, i32, m![T]>, { Transport::Tdma }, (), _>(
                context,
                &items.positions,
            );
            let limits = contramap::<Self::SlotsLimits<Chips, Waves, J>, { Transport::Tdma }, (), _>(
                context,
                &items.limits,
            );
            let mut staged = <Self::SlotsQueries<Chips, J>>::new();
            let mut buf_a = <Self::SlotsInDm<Chips, D, T, J>>::new();
            let mut buf_b = <Self::SlotsInDm<Chips, D, T, J>>::new();
            let (mut even, mut odd) = (self.slots_state(), self.slots_state());
            let mut scale = <Self::SlotsLocal<Chips, J>>::new();
            gather_q(context, 0, &mut staged);
            history_into(context, 0, &mut buf_a);
            if rest == 0 {
                for grp in 0..shape.groups {
                    let base = grp * shape.waves;
                    let grp_outputs = row(&items.outputs, grp);
                    let has_next = (shape.groups - 1 - grp).min(1);
                    let is_last_grp = (1 - has_next) * guests;
                    let heads = broadcast_q(context, &staged);
                    let tables = ((&positions, &limits, &heads), shape.slices);
                    for _ in 0..has_next {
                        gather_q(context, grp + 1, &mut staged);
                        if grp % 2 == 0 {
                            history_into(context, base + shape.waves, &mut buf_b);
                        } else {
                            history_into(context, base + shape.waves, &mut buf_a);
                        }
                    }
                    for _ in 0..is_last_grp {
                        boundary.forward(&mut *context, &mut *state);
                    }
                    let wave = (base, (&odd, &mut even, &mut scale));
                    let rounded = if grp % 2 == 0 {
                        self.slots_last::<D, T, J, Waves, Chips, true>(
                            context,
                            tables,
                            (&buf_a, wave),
                        )
                    } else {
                        self.slots_last::<D, T, J, Waves, Chips, true>(
                            context,
                            tables,
                            (&buf_b, wave),
                        )
                    };
                    self.slots_scatter::<J, _, Chips>(
                        context,
                        (&grp_outputs, &rounded),
                        attended.view_mut(),
                    );
                }
            } else if rest % 2 == 1 {
                for grp in 0..shape.groups {
                    let base = grp * shape.waves;
                    let grp_outputs = row(&items.outputs, grp);
                    let has_next = (shape.groups - 1 - grp).min(1);
                    let is_last_grp = (1 - has_next) * guests;
                    let heads = broadcast_q(context, &staged);
                    let tables = ((&positions, &limits, &heads), shape.slices);
                    if rest == 1 {
                        history_into(context, base + 1, &mut buf_b);
                        let wave = (base, (&odd, &mut even, &mut scale));
                        self.slots_wave::<D, T, J, Waves, Chips, true>(
                            context,
                            tables,
                            (&buf_a, wave),
                        );
                    } else {
                        pairs(
                            context,
                            (base, tables),
                            (&mut buf_a, &mut buf_b),
                            (&mut even, &mut odd, &mut scale),
                        );
                        history_into(context, base + rest, &mut buf_b);
                        let wave = (base + rest - 1, (&odd, &mut even, &mut scale));
                        self.slots_wave::<D, T, J, Waves, Chips, false>(
                            context,
                            tables,
                            (&buf_a, wave),
                        );
                    }
                    for _ in 0..has_next {
                        gather_q(context, grp + 1, &mut staged);
                        history_into(context, base + shape.waves, &mut buf_a);
                    }
                    for _ in 0..is_last_grp {
                        boundary.forward(&mut *context, &mut *state);
                    }
                    let wave = (base + rest, (&even, &mut odd, &mut scale));
                    let rounded = self.slots_last::<D, T, J, Waves, Chips, false>(
                        context,
                        tables,
                        (&buf_b, wave),
                    );
                    self.slots_scatter::<J, _, Chips>(
                        context,
                        (&grp_outputs, &rounded),
                        attended.view_mut(),
                    );
                }
            } else {
                for gpair in 0..shape.groups / 2 {
                    let grp = 2 * gpair;
                    let base = grp * shape.waves;
                    let grp_outputs = row(&items.outputs, grp);
                    let heads = broadcast_q(context, &staged);
                    let tables = ((&positions, &limits, &heads), shape.slices);
                    pairs(
                        context,
                        (base, tables),
                        (&mut buf_a, &mut buf_b),
                        (&mut even, &mut odd, &mut scale),
                    );
                    gather_q(context, grp + 1, &mut staged);
                    history_into(context, base + shape.waves, &mut buf_b);
                    let wave = (base + rest, (&odd, &mut even, &mut scale));
                    let rounded = self.slots_last::<D, T, J, Waves, Chips, false>(
                        context,
                        tables,
                        (&buf_a, wave),
                    );
                    self.slots_scatter::<J, _, Chips>(
                        context,
                        (&grp_outputs, &rounded),
                        attended.view_mut(),
                    );

                    let grp = 2 * gpair + 1;
                    let base = grp * shape.waves;
                    let grp_outputs = row(&items.outputs, grp);
                    let has_next = (shape.groups - 1 - grp).min(1);
                    let is_last_grp = (1 - has_next) * guests;
                    let heads = broadcast_q(context, &staged);
                    let tables = ((&positions, &limits, &heads), shape.slices);
                    pairs(
                        context,
                        (base, tables),
                        (&mut buf_b, &mut buf_a),
                        (&mut even, &mut odd, &mut scale),
                    );
                    for _ in 0..has_next {
                        gather_q(context, grp + 1, &mut staged);
                        history_into(context, base + shape.waves, &mut buf_a);
                    }
                    for _ in 0..is_last_grp {
                        boundary.forward(&mut *context, &mut *state);
                    }
                    let wave = (base + rest, (&odd, &mut even, &mut scale));
                    let rounded = self.slots_last::<D, T, J, Waves, Chips, false>(
                        context,
                        tables,
                        (&buf_b, wave),
                    );
                    self.slots_scatter::<J, _, Chips>(
                        context,
                        (&grp_outputs, &rounded),
                        attended.view_mut(),
                    );
                }
                for _ in 0..shape.groups % 2 {
                    let grp = shape.groups - 1;
                    let base = grp * shape.waves;
                    let grp_outputs = row(&items.outputs, grp);
                    let heads = broadcast_q(context, &staged);
                    let tables = ((&positions, &limits, &heads), shape.slices);
                    pairs(
                        context,
                        (base, tables),
                        (&mut buf_a, &mut buf_b),
                        (&mut even, &mut odd, &mut scale),
                    );
                    for _ in 0..guests {
                        boundary.forward(&mut *context, &mut *state);
                    }
                    let wave = (base + rest, (&odd, &mut even, &mut scale));
                    let rounded = self.slots_last::<D, T, J, Waves, Chips, false>(
                        context,
                        tables,
                        (&buf_a, wave),
                    );
                    self.slots_scatter::<J, _, Chips>(
                        context,
                        (&grp_outputs, &rounded),
                        attended.view_mut(),
                    );
                }
            }
        }
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Attention<KvHeads, Groups, Head> {
    fn slots_state<J: AxisName, Chips: M>(
        &self,
    ) -> Running<Self::SlotsLocal<Chips, J>, Self::SlotsPartial<Chips, J>> {
        Running {
            peak: <Self::SlotsLocal<Chips, J>>::new(),
            mass: <Self::SlotsLocal<Chips, J>>::new(),
            sum: <Self::SlotsPartial<Chips, J>>::new(),
        }
    }

    fn slots_operand<J: AxisName, Chips: M>(
        context: &mut Device,
        tensor: &Self::SlotsLocal<Chips, J>,
    ) -> Self::SlotsOperand<Chips, J> {
        contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            context,
            tensor.view(),
        )
    }

    /// A wave's scores, the keys each row sees, its values and each row's highest score a slice.
    fn slots_scores<D: ItemKvScalar, T: AxisName, J: AxisName, Waves: AxisName, Chips: M>(
        &self,
        context: &mut Device,
        ((positions, limits, heads), _): Self::SlotsTables<'_, Chips, T, J, Waves>,
        (in_dm, wave): (&Self::SlotsInDm<Chips, D, T, J>, usize),
    ) -> (
        Self::SlotsScores<Chips, T, J>,
        Self::SlotsVrf<Chips, i4, m![{ Self::SlotsRows<J> }, T]>,
        Self::SlotsDecoded<Chips, T, J>,
        Self::SlotsLocal<Chips, J>,
    ) {
        let lanes: TrfTensor<
            bf16,
            Chips,
            m![Half],
            ColumnSlices<m![Block]>,
            m![Groups],
            m![J, KvHeads, Head],
        > = contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            context,
            heads.view(),
        );
        let scores: Self::SlotsScores<Chips, T, J> = D::score_slot_keys::<
            KvHeads,
            Groups,
            Head,
            Chips,
            m![Half],
            ColumnSlices<m![Block]>,
            T,
            J,
        >(
            context,
            in_dm
                .view()
                .tile::<m![KeyValue], 1, m![J, T, KeyValue = 1 # 2, KvHeads, Head]>(0),
            &lanes,
            self.scale,
        );
        let limit: Self::SlotsDm<Chips, i32, m![J, 1 # 8]> = contramap::<
            Self::SlotsDm<Chips, i32, m![J, 1 # 8]>,
            { Transport::Switch(Tu::Main) },
            (),
            _,
        >(
            context,
            (
                limits
                    .view()
                    .tile::<m![Waves], 1, m![Waves = 1 # Waves, J, 1 # 8]>(wave),
                SwitchConfig::CustomBroadcast { ring_size: 16 },
            ),
        );
        let limit: Self::SlotsVrf<Chips, i32, m![J, 1 # 8]> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                context,
                limit.view(),
            );
        let distance: Self::SlotsDm<Chips, i32, m![J, T]> = zip_with(
            context,
            ZipWith::<DmTensor<i32, _, _, _, _>>::words(|x, limit| x.sub(limit)),
            (positions.view(), &limit),
        );
        let present: Self::SlotsVrf<Chips, i4, m![{ Self::SlotsRows<J> }, T]> = map(
            context,
            Map::<VrfTensor<i4, _, _, _, _>>::tags([
                Cmp::Less(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]),
            distance.view(),
        );
        let values: Self::SlotsDecoded<Chips, T, J> = zip_with(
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
            (
                in_dm
                    .view()
                    .tile::<m![KeyValue], 1, m![J, T, KeyValue = 1 # 2, KvHeads, Head]>(1),
                (),
            ),
        );
        let local: Self::SlotsLocal<Chips, J> = reduce(
            context,
            Reduce::<
                { Monoid::Max },
                Self::SlotsLocal<Chips, J>,
                Along<T, Packets<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>, Self::SlotsRows<J>>,
            >::untagged(
                |x| {
                    x.tagged(&present)
                        .and(Branched::imm(CLEARED, 0.0f32))
                        .narrow()
                        .add(Branched::imm(CLEARED, f32::NEG_INFINITY))
                },
                |m| m.pad(),
            ),
            scores.view(),
        );
        (scores, present, values, local)
    }

    /// The visible keys' weights below each row's peak in the register, and their sum a slice.
    fn slots_weights<T: AxisName, J: AxisName, Chips: M>(
        &self,
        context: &mut Device,
        (scores, present, top): (
            &Self::SlotsScores<Chips, T, J>,
            &Self::SlotsVrf<Chips, i4, m![{ Self::SlotsRows<J> }, T]>,
            &Self::SlotsOperand<Chips, J>,
        ),
    ) -> (
        TrfTensor<bf16, Chips, m![Half], ColumnSlices<m![Block]>, m![Groups], m![J, KvHeads, T]>,
        Self::SlotsLocal<Chips, J>,
    ) {
        let probabilities: Self::SlotsWeights<Chips, T, J> = zip_with(
            context,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, (present, top)| {
                x.tagged(present)
                    .and(Branched::imm(CLEARED, 0.0f32))
                    .narrow()
                    .sub(Branched::imm(CLEARED, f32::INFINITY).rf(ADMITTED, top))
                    .exp()
                    .widen()
            }),
            (scores.view(), (present, top)),
        );
        let weights: TrfTensor<
            bf16,
            Chips,
            m![Half],
            ColumnSlices<m![Block]>,
            m![Groups],
            m![J, KvHeads, T],
        > = contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            context,
            probabilities.view(),
        );
        let local: Self::SlotsLocal<Chips, J> = reduce(
            context,
            Reduce::<
                { Monoid::Sum },
                Self::SlotsLocal<Chips, J>,
                Along<T, Packets<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>, Self::SlotsRows<J>>,
            >::on(|x| x.narrow(), |s| s.pad()),
            probabilities.view(),
        );
        (weights, local)
    }

    fn slots_body<D: ItemKvScalar, T: AxisName, J: AxisName, Waves: AxisName, Chips: M>(
        &self,
        context: &mut Device,
        tables @ (_, slices): Self::SlotsTables<'_, Chips, T, J, Waves>,
        (in_dm, (wave, (old, new, scale))): (
            &Self::SlotsInDm<Chips, D, T, J>,
            (
                usize,
                (
                    &Running<Self::SlotsLocal<Chips, J>, Self::SlotsPartial<Chips, J>>,
                    &mut Running<Self::SlotsLocal<Chips, J>, Self::SlotsPartial<Chips, J>>,
                    &mut Self::SlotsLocal<Chips, J>,
                ),
            ),
        ),
    ) -> (Self::SlotsPartial<Chips, J>, Self::SlotsOperand<Chips, J>) {
        let (scores, present, values, local) =
            self.slots_scores::<D, T, J, Waves, Chips>(context, tables, (in_dm, wave));
        let before = Self::slots_operand::<J, Chips>(context, &old.peak);
        reduce(
            context,
            Reduce::<
                { Monoid::Max },
                Self::SlotsLocal<Chips, J>,
                reduce::Slices<Packets<Self::SlotsRows<J>, m![1 # 8]>>,
            >::after(|x| x.max(&before))
            .within(reduce::Span(slices)),
            (local.view(), new.peak.view_mut()),
        );
        let top = Self::slots_operand::<J, Chips>(context, &new.peak);
        // Until a wave holds keys of a row, its peak is minus infinity and it carries nothing: two
        // such peaks have no difference to scale by.
        zip_with(
            context,
            ZipWith::<DmTensor<f32, _, _, _, m![{ Self::SlotsRows<J> }, 1 # 8]>>::eights(
                |x, top| {
                    x.compared([
                        Cmp::Greater(f32::NEG_INFINITY),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ])
                    .first()
                    .sub(Branched::imm(CLEARED, f32::INFINITY).rf(ADMITTED, top))
                    .exp()
                    .pad()
                },
            ),
            (old.peak.view(), &top, scale.view_mut()),
        );
        let (weights, local) =
            self.slots_weights::<T, J, Chips>(context, (&scores, &present, &top));
        let now: Self::SlotsLocal<Chips, J> = reduce(
            context,
            Reduce::<
                { Monoid::Sum },
                Self::SlotsLocal<Chips, J>,
                reduce::Slices<Packets<Self::SlotsRows<J>, m![1 # 8]>>,
            >::new()
            .within(reduce::Span(slices)),
            local.view(),
        );
        let weighted: Self::SlotsPartial<Chips, J> = contract(
            context,
            Contract::<
                Self::SlotsPartial<Chips, J>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![J, KvHeads, Head / 32, T, Head % 32 / 16],
                        m![Head % 16],
                        m![Head % 16],
                        m![J, KvHeads, Head / 32, T],
                        m![Head % 32],
                    >,
                    Packets<m![J, KvHeads, Head / 32, T], m![Head % 32]>,
                    Packets<m![J, KvHeads, Head / 32], m![Head % 32]>,
                    Packets<m![J, KvHeads, Head / 32, Groups, Head % 32 / 8], m![Head % 8]>,
                >,
            >::then(LaneMode::Sequential, |x| {
                x.reduce_span::<{ Monoid::Sum }>(reduce::Span(slices))
            }),
            (values.view(), &weights, ()),
        );
        let factor = Self::slots_operand::<J, Chips>(context, scale);
        // SAFETY: `1 # 8` and `Lane` lay out the same eight cells of each row.
        let (carried, wave_mass, mass): (
            Self::SlotsView<'_, Chips, m![{ Self::SlotsRows<J> }, Lane]>,
            Self::SlotsView<'_, Chips, m![{ Self::SlotsRows<J> }, Lane]>,
            Self::SlotsViewMut<'_, Chips, m![{ Self::SlotsRows<J> }, Lane]>,
        ) = (
            unsafe { old.mass.view().reshape() },
            unsafe { now.view().reshape() },
            unsafe { new.mass.view_mut().reshape() },
        );
        zip_with(
            context,
            ZipWith::<
                Self::SlotsDm<Chips, f32, m![{ Self::SlotsRows<J> }, Lane]>,
                Interleave<Self::SlotsRows<J>>,
            >::on(|pair, factor| pair.mul(factor, ()).zip_add()),
            (carried, wave_mass, &factor, mass),
        );
        (weighted, factor)
    }

    fn slots_first_body<D: ItemKvScalar, T: AxisName, J: AxisName, Waves: AxisName, Chips: M>(
        &self,
        context: &mut Device,
        tables @ (_, slices): Self::SlotsTables<'_, Chips, T, J, Waves>,
        (in_dm, (wave, new)): (
            &Self::SlotsInDm<Chips, D, T, J>,
            (
                usize,
                &mut Running<Self::SlotsLocal<Chips, J>, Self::SlotsPartial<Chips, J>>,
            ),
        ),
    ) -> (
        Self::SlotsDecoded<Chips, T, J>,
        TrfTensor<bf16, Chips, m![Half], ColumnSlices<m![Block]>, m![Groups], m![J, KvHeads, T]>,
    ) {
        let (scores, present, values, local) =
            self.slots_scores::<D, T, J, Waves, Chips>(context, tables, (in_dm, wave));
        reduce(
            context,
            Reduce::<
                { Monoid::Max },
                Self::SlotsLocal<Chips, J>,
                reduce::Slices<Packets<Self::SlotsRows<J>, m![1 # 8]>>,
            >::new()
            .within(reduce::Span(slices)),
            (local.view(), new.peak.view_mut()),
        );
        let top = Self::slots_operand::<J, Chips>(context, &new.peak);
        let (weights, local) =
            self.slots_weights::<T, J, Chips>(context, (&scores, &present, &top));
        reduce(
            context,
            Reduce::<
                { Monoid::Sum },
                Self::SlotsLocal<Chips, J>,
                reduce::Slices<Packets<Self::SlotsRows<J>, m![1 # 8]>>,
            >::new()
            .within(reduce::Span(slices)),
            (local.view(), new.mass.view_mut()),
        );
        (values, weights)
    }

    fn slots_wave<
        D: ItemKvScalar,
        T: AxisName,
        J: AxisName,
        Waves: AxisName,
        Chips: M,
        const FIRST: bool,
    >(
        &self,
        context: &mut Device,
        tables: Self::SlotsTables<'_, Chips, T, J, Waves>,
        (in_dm, (wave, (old, new, scale))): (
            &Self::SlotsInDm<Chips, D, T, J>,
            (
                usize,
                (
                    &Running<Self::SlotsLocal<Chips, J>, Self::SlotsPartial<Chips, J>>,
                    &mut Running<Self::SlotsLocal<Chips, J>, Self::SlotsPartial<Chips, J>>,
                    &mut Self::SlotsLocal<Chips, J>,
                ),
            ),
        ),
    ) {
        if const { FIRST } {
            let (values, weights) = self.slots_first_body::<D, T, J, Waves, Chips>(
                context,
                tables,
                (in_dm, (wave, new)),
            );
            contract(
                context,
                Contract::<
                    Self::SlotsPartial<Chips, J>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<
                            m![J, KvHeads, Head / 32, T, Head % 32 / 16],
                            m![Head % 16],
                            m![Head % 16],
                            m![J, KvHeads, Head / 32, T],
                            m![Head % 32],
                        >,
                        Packets<m![J, KvHeads, Head / 32, T], m![Head % 32]>,
                        Packets<m![J, KvHeads, Head / 32], m![Head % 32]>,
                        Packets<m![J, KvHeads, Head / 32, Groups, Head % 32 / 8], m![Head % 8]>,
                    >,
                >::then(LaneMode::Sequential, |x| {
                    x.reduce_span::<{ Monoid::Sum }>(reduce::Span(tables.1))
                }),
                (values.view(), &weights, new.sum.view_mut()),
            );
        } else {
            let (weighted, factor) = self.slots_body::<D, T, J, Waves, Chips>(
                context,
                tables,
                (in_dm, (wave, (old, new, scale))),
            );
            zip_with(
                context,
                ZipWith::<
                    Self::SlotsPartial<Chips, J>,
                    Interleave<m![{ Self::SlotsRows<J> }, Head / 8]>,
                >::on(|pair, factor| pair.mul(factor, ()).zip_add()),
                (old.sum.view(), weighted.view(), &factor, new.sum.view_mut()),
            );
        }
    }

    fn slots_last<
        D: ItemKvScalar,
        T: AxisName,
        J: AxisName,
        Waves: AxisName,
        Chips: M,
        const FIRST: bool,
    >(
        &self,
        context: &mut Device,
        tables: Self::SlotsTables<'_, Chips, T, J, Waves>,
        (in_dm, (wave, (old, new, scale))): (
            &Self::SlotsInDm<Chips, D, T, J>,
            (
                usize,
                (
                    &Running<Self::SlotsLocal<Chips, J>, Self::SlotsPartial<Chips, J>>,
                    &mut Running<Self::SlotsLocal<Chips, J>, Self::SlotsPartial<Chips, J>>,
                    &mut Self::SlotsLocal<Chips, J>,
                ),
            ),
        ),
    ) -> Self::SlotsDm<Chips, bf16, m![{ Self::SlotsRows<J> }, Head]> {
        if const { FIRST } {
            let (values, weights) = self.slots_first_body::<D, T, J, Waves, Chips>(
                context,
                tables,
                (in_dm, (wave, new)),
            );
            let weighted: Self::SlotsPartial<Chips, J> = contract(
                context,
                Contract::<
                    Self::SlotsPartial<Chips, J>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<
                            m![J, KvHeads, Head / 32, T, Head % 32 / 16],
                            m![Head % 16],
                            m![Head % 16],
                            m![J, KvHeads, Head / 32, T],
                            m![Head % 32],
                        >,
                        Packets<m![J, KvHeads, Head / 32, T], m![Head % 32]>,
                        Packets<m![J, KvHeads, Head / 32], m![Head % 32]>,
                        Packets<m![J, KvHeads, Head / 32, Groups, Head % 32 / 8], m![Head % 8]>,
                    >,
                >::then(LaneMode::Sequential, |x| {
                    x.reduce_span::<{ Monoid::Sum }>(reduce::Span(tables.1))
                }),
                (values.view(), &weights, ()),
            );
            let total: Self::SlotsOperand<Chips, J> = map(
                context,
                Map::<Self::SlotsOperand<Chips, J>, Packets<Self::SlotsRows<J>, m![1 # 8]>>::on(
                    |x| x.plus(1e-6f32 / 2.0),
                ),
                new.mass.view(),
            );
            zip_with(
                context,
                ZipWith::<DmTensor<bf16, _, _, _, _>>::on(|x, total| x.div(total)),
                (weighted.view(), &total),
            )
        } else {
            let (weighted, factor) = self.slots_body::<D, T, J, Waves, Chips>(
                context,
                tables,
                (in_dm, (wave, (old, new, scale))),
            );
            let total: Self::SlotsOperand<Chips, J> = map(
                context,
                Map::<Self::SlotsOperand<Chips, J>, Packets<Self::SlotsRows<J>, m![1 # 8]>>::on(
                    |x| x.plus(1e-6f32 / 2.0),
                ),
                new.mass.view(),
            );
            zip_with(
                context,
                ZipWith::<
                    Self::SlotsDm<Chips, bf16, m![{ Self::SlotsRows<J> }, Head]>,
                    Interleave<m![{ Self::SlotsRows<J> }, Head / 8]>,
                >::on(|pair, (factor, total)| {
                    pair.mul(factor, ()).zip_add().div(total)
                }),
                (old.sum.view(), weighted.view(), (&factor, &total)),
            )
        }
    }

    fn slots_scatter<J: AxisName, Rows: AxisName, Chips: M + 'static>(
        &self,
        context: &mut Device,
        (outputs, rounded): (
            &HbmTensor<i32, Chips, m![Half, Column, J]>,
            &Self::SlotsDm<Chips, bf16, m![{ Self::SlotsRows<J> }, Head]>,
        ),
        attended: HbmTensorViewMut<'_, bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
    ) {
        // SAFETY: each token slice of a column holds its slots' rows, so its first does.
        let leads: DmTensorView<
            '_,
            bf16,
            Chips,
            m![Half],
            ColumnSlices<m![1 # 16]>,
            m![J, KvHeads, Groups, Head],
        > = unsafe { rounded.view().reshape() };
        flat_map::<HbmTensor<_, _, _>, Keyed<m![Rows], m![KvHeads, Groups, Head]>, _>(
            context,
            (attended, outputs, leads),
        );
    }
}
