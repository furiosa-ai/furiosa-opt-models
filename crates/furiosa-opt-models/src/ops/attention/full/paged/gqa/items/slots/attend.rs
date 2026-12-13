use super::*;

axes![Term = 2];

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
    Env: Copy,
>
    Module<
        (
            (
                &HeadRows<QRows, KvHeads, Groups, Head, Chips>,
                &mut HeadRows<ORows, KvHeads, Groups, Head, Chips>,
            ),
            (
                &Slots<KvHeads, Head, Waves, T, J, Chips>,
                Shape,
                Layer<&Blocks<KvHeads, Head, D, Chips>>,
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
                &Slots<KvHeads, Head, Waves, T, J, Chips>,
                Shape,
                Layer<&Blocks<KvHeads, Head, D, Chips>>,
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
        let history_into = |context: &mut Device,
                            wave: usize,
                            dst: &mut Self::SlotsInDm<Chips, D, T, J>| {
            let indices = Slots::<KvHeads, Head, Waves, T, J, Chips>::wave(&items.entries, wave);
            let lengths = Slots::<KvHeads, Head, Waves, T, J, Chips>::wave(&items.lengths, wave);
            // SAFETY: the host bounds every index up to the longest run by this layer's blocks.
            unsafe {
                pool.blocks
                    .tokens
                    .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
                    .by_byte_offsets(&indices)
                    .prefix::<m![T], _>(&lengths, 0)
                    .overfetch()
                    .entry(pool.entry)
                    .unchecked()
                    .to_dm_view(&mut context.tdma, dst.view_mut())
            }
        };
        let gather_q =
            |context: &mut Device, grp: usize, dst: &mut Self::SlotsQueries<Chips, J>| {
                let grp_queries =
                    Slots::<KvHeads, Head, Waves, T, J, Chips>::group(&items.queries, grp);
                query
                    .gather::<m![QRows], m![KvHeads, Groups, Head]>()
                    .by_byte_offsets(&grp_queries)
                    .to_dm_view(&mut context.tdma, dst.view_mut());
            };
        let broadcast_q = |context: &mut Device,
                           staged: &Self::SlotsQueries<Chips, J>|
         -> Self::SlotsDm<Chips, bf16, m![{ Self::SlotsRows<J> }, Head]> {
            context
                .main
                .begin(staged.view())
                .fetch::<m![J, KvHeads, Groups, Head / 16], m![Head % 16]>()
                .switch::<ColumnSlices<m![Block]>, m![J, KvHeads, Groups, Head / 16]>(
                    SwitchConfig::CustomBroadcast { ring_size: 16 },
                )
                .collect::<m![J, KvHeads, Groups, Head / 16], m![Head % 16]>()
                .commit_trim::<m![Head % 16]>()
                .commit()
        };
        let (any, rest) = (shape.groups.min(1), shape.waves.max(1) - 1);
        for _ in 0..any {
            let positions: Self::SlotsDm<Chips, i32, m![T]> =
                items.positions.to_dm(&mut context.tdma);
            let limits: Self::SlotsLimits<Chips, Waves, J> = items.limits.to_dm(&mut context.tdma);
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
                    let grp_outputs =
                        Slots::<KvHeads, Head, Waves, T, J, Chips>::group(&items.outputs, grp);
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
                        boundary.forward(&mut *context, env, &mut (), &mut *state);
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
                    let grp_outputs =
                        Slots::<KvHeads, Head, Waves, T, J, Chips>::group(&items.outputs, grp);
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
                        history_into(context, base + 1, &mut buf_b);
                        let wave = (base, (&odd, &mut even, &mut scale));
                        self.slots_wave::<D, T, J, Waves, Chips, true>(
                            context,
                            tables,
                            (&buf_a, wave),
                        );
                        history_into(context, base + 2, &mut buf_a);
                        let wave = (base + 1, (&even, &mut odd, &mut scale));
                        self.slots_wave::<D, T, J, Waves, Chips, false>(
                            context,
                            tables,
                            (&buf_b, wave),
                        );
                        for pair in 1..rest / 2 {
                            history_into(context, base + 2 * pair + 1, &mut buf_b);
                            let wave = (base + 2 * pair, (&odd, &mut even, &mut scale));
                            self.slots_wave::<D, T, J, Waves, Chips, false>(
                                context,
                                tables,
                                (&buf_a, wave),
                            );
                            history_into(context, base + 2 * pair + 2, &mut buf_a);
                            let wave = (base + 2 * pair + 1, (&even, &mut odd, &mut scale));
                            self.slots_wave::<D, T, J, Waves, Chips, false>(
                                context,
                                tables,
                                (&buf_b, wave),
                            );
                        }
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
                        boundary.forward(&mut *context, env, &mut (), &mut *state);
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
                    let grp_outputs =
                        Slots::<KvHeads, Head, Waves, T, J, Chips>::group(&items.outputs, grp);
                    let heads = broadcast_q(context, &staged);
                    let tables = ((&positions, &limits, &heads), shape.slices);
                    history_into(context, base + 1, &mut buf_b);
                    let wave = (base, (&odd, &mut even, &mut scale));
                    self.slots_wave::<D, T, J, Waves, Chips, true>(context, tables, (&buf_a, wave));
                    history_into(context, base + 2, &mut buf_a);
                    let wave = (base + 1, (&even, &mut odd, &mut scale));
                    self.slots_wave::<D, T, J, Waves, Chips, false>(
                        context,
                        tables,
                        (&buf_b, wave),
                    );
                    for pair in 1..rest / 2 {
                        history_into(context, base + 2 * pair + 1, &mut buf_b);
                        let wave = (base + 2 * pair, (&odd, &mut even, &mut scale));
                        self.slots_wave::<D, T, J, Waves, Chips, false>(
                            context,
                            tables,
                            (&buf_a, wave),
                        );
                        history_into(context, base + 2 * pair + 2, &mut buf_a);
                        let wave = (base + 2 * pair + 1, (&even, &mut odd, &mut scale));
                        self.slots_wave::<D, T, J, Waves, Chips, false>(
                            context,
                            tables,
                            (&buf_b, wave),
                        );
                    }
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
                    let grp_outputs =
                        Slots::<KvHeads, Head, Waves, T, J, Chips>::group(&items.outputs, grp);
                    let has_next = (shape.groups - 1 - grp).min(1);
                    let is_last_grp = (1 - has_next) * guests;
                    let heads = broadcast_q(context, &staged);
                    let tables = ((&positions, &limits, &heads), shape.slices);
                    history_into(context, base + 1, &mut buf_a);
                    let wave = (base, (&odd, &mut even, &mut scale));
                    self.slots_wave::<D, T, J, Waves, Chips, true>(context, tables, (&buf_b, wave));
                    history_into(context, base + 2, &mut buf_b);
                    let wave = (base + 1, (&even, &mut odd, &mut scale));
                    self.slots_wave::<D, T, J, Waves, Chips, false>(
                        context,
                        tables,
                        (&buf_a, wave),
                    );
                    for pair in 1..rest / 2 {
                        history_into(context, base + 2 * pair + 1, &mut buf_a);
                        let wave = (base + 2 * pair, (&odd, &mut even, &mut scale));
                        self.slots_wave::<D, T, J, Waves, Chips, false>(
                            context,
                            tables,
                            (&buf_b, wave),
                        );
                        history_into(context, base + 2 * pair + 2, &mut buf_b);
                        let wave = (base + 2 * pair + 1, (&even, &mut odd, &mut scale));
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
                        boundary.forward(&mut *context, env, &mut (), &mut *state);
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
                    let grp_outputs =
                        Slots::<KvHeads, Head, Waves, T, J, Chips>::group(&items.outputs, grp);
                    let heads = broadcast_q(context, &staged);
                    let tables = ((&positions, &limits, &heads), shape.slices);
                    history_into(context, base + 1, &mut buf_b);
                    let wave = (base, (&odd, &mut even, &mut scale));
                    self.slots_wave::<D, T, J, Waves, Chips, true>(context, tables, (&buf_a, wave));
                    history_into(context, base + 2, &mut buf_a);
                    let wave = (base + 1, (&even, &mut odd, &mut scale));
                    self.slots_wave::<D, T, J, Waves, Chips, false>(
                        context,
                        tables,
                        (&buf_b, wave),
                    );
                    for pair in 1..rest / 2 {
                        history_into(context, base + 2 * pair + 1, &mut buf_b);
                        let wave = (base + 2 * pair, (&odd, &mut even, &mut scale));
                        self.slots_wave::<D, T, J, Waves, Chips, false>(
                            context,
                            tables,
                            (&buf_a, wave),
                        );
                        history_into(context, base + 2 * pair + 2, &mut buf_a);
                        let wave = (base + 2 * pair + 1, (&even, &mut odd, &mut scale));
                        self.slots_wave::<D, T, J, Waves, Chips, false>(
                            context,
                            tables,
                            (&buf_b, wave),
                        );
                    }
                    for _ in 0..guests {
                        boundary.forward(&mut *context, env, &mut (), &mut *state);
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
        context
            .sub
            .begin(tensor.view())
            .fetch::<Self::SlotsRows<J>, m![1 # 8]>()
            .collect::<Self::SlotsRows<J>, m![1 # 8]>()
            .to_vrf()
    }

    fn slots_body<D: ItemKvScalar, T: AxisName, J: AxisName, Waves: AxisName, Chips: M>(
        &self,
        context: &mut Device,
        ((positions, limits, heads), slices): (
            (
                &Self::SlotsDm<Chips, i32, m![T]>,
                &Self::SlotsLimits<Chips, Waves, J>,
                &Self::SlotsDm<Chips, bf16, m![{ Self::SlotsRows<J> }, Head]>,
            ),
            usize,
        ),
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
        let lanes: TrfTensor<
            bf16,
            Chips,
            m![Half],
            ColumnSlices<m![Block]>,
            m![Groups],
            m![J, KvHeads, Head],
        > = context
            .sub
            .begin(heads.view())
            .fetch::<m![Groups, J, KvHeads, Head / 16], m![Head % 16]>()
            .collect::<m![Groups, J, KvHeads, Head / 16], m![Head % 16]>()
            .to_trf();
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
        let limit: Self::SlotsDm<Chips, i32, m![J, 1 # 8]> = context
            .main
            .begin(
                limits
                    .view()
                    .tile::<m![Waves], 1, m![Waves = 1 # Waves, J, 1 # 8]>(wave),
            )
            .fetch::<m![J], m![1 # 8]>()
            .switch::<ColumnSlices<m![Block]>, m![J]>(SwitchConfig::CustomBroadcast {
                ring_size: 16,
            })
            .collect::<m![J], m![1 # 8]>()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let limit: Self::SlotsVrf<Chips, i32, m![J, 1 # 8]> = context
            .sub
            .begin(limit.view())
            .fetch::<m![J], m![1 # 8]>()
            .collect::<m![J], m![1 # 8]>()
            .to_vrf();
        let distance: Self::SlotsDm<Chips, i32, m![J, T]> = context
            .main
            .begin(positions.view())
            .fetch::<m![J, T / 8], m![T % 8]>()
            .collect::<m![J, T / 8], m![T % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, &limit)
            .vector_final()
            .commit_trim::<m![T % 8]>()
            .commit();
        let present: Self::SlotsVrf<Chips, i4, m![{ Self::SlotsRows<J> }, T]> = context
            .main
            .begin(distance.view())
            .fetch::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .collect::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_log(&mut context.sub);
        let values: Self::SlotsDecoded<Chips, T, J> = context
            .main
            .begin(
                in_dm
                    .view()
                    .tile::<m![KeyValue], 1, m![J, T, KeyValue = 1 # 2, KvHeads, Head]>(1),
            )
            .fetch::<m![J, KvHeads, T, Head / 8], m![Head % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![J, KvHeads, T, Head / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(f32::INFINITY),
                Cmp::Greater(f32::NEG_INFINITY),
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(
                LogicBinaryOpF32::BitAnd,
                Branched::imm(CLEARED, 0.0f32).imm(SECOND_CLEARED, 0.0f32),
            )
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit();
        let local: Self::SlotsLocal<Chips, J> = context
            .main
            .begin(scores.view())
            .fetch::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .collect::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .vector_init()
            .vector_tagged(&present)
            .vector_logic(LogicBinaryOpF32::BitAnd, Branched::imm(CLEARED, 0.0f32))
            .vector_narrow_split::<m![{ Self::SlotsRows<J> }, T / 4], m![T % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(CLEARED, f32::NEG_INFINITY))
            .vector_intra_slice_reduce::<T, Self::SlotsRows<J>, m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let before = Self::slots_operand::<J, Chips>(context, &old.peak);
        context
            .main
            .begin(local.view())
            .fetch::<Self::SlotsRows<J>, m![1 # 8]>()
            .collect::<Self::SlotsRows<J>, m![1 # 8]>()
            .vector_init()
            .vector_inter_slice_reduce_span(InterSliceReduceOpF32::Max, slices)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Max, &before)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(new.peak.view_mut());
        let top = Self::slots_operand::<J, Chips>(context, &new.peak);
        context
            .main
            .begin(old.peak.view())
            .fetch::<Self::SlotsRows<J>, m![1 # 8]>()
            .collect::<Self::SlotsRows<J>, m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &top)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(scale.view_mut());
        let probabilities: Self::SlotsWeights<Chips, T, J> = context
            .main
            .begin(scores.view())
            .fetch::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .collect::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .vector_init()
            .vector_tagged(&present)
            .vector_logic(LogicBinaryOpF32::BitAnd, Branched::imm(CLEARED, 0.0f32))
            .vector_narrow_split::<m![{ Self::SlotsRows<J> }, T / 4], m![T % 4]>()
            .vector_fp_binary(
                FpBinaryOp::SubF,
                Branched::imm(CLEARED, f32::INFINITY).rf(ADMITTED, &top),
            )
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .vector_final()
            .cast::<bf16, m![T % 8 # 16]>()
            .commit_trim::<m![T % 8]>()
            .commit();
        let weights: TrfTensor<
            bf16,
            Chips,
            m![Half],
            ColumnSlices<m![Block]>,
            m![Groups],
            m![J, KvHeads, T],
        > = context
            .sub
            .begin(probabilities.view())
            .fetch::<m![Groups, J, KvHeads, T / 16], m![T % 16]>()
            .collect::<m![Groups, J, KvHeads, T / 16], m![T % 16]>()
            .to_trf();
        let local: Self::SlotsLocal<Chips, J> = context
            .main
            .begin(probabilities.view())
            .fetch::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Self::SlotsRows<J> }, T / 4], m![T % 4]>()
            .vector_intra_slice_reduce::<T, Self::SlotsRows<J>, m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let now: Self::SlotsLocal<Chips, J> = context
            .main
            .begin(local.view())
            .fetch::<Self::SlotsRows<J>, m![1 # 8]>()
            .collect::<Self::SlotsRows<J>, m![1 # 8]>()
            .vector_init()
            .vector_inter_slice_reduce_span(InterSliceReduceOpF32::Add, slices)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let weighted: Self::SlotsPartial<Chips, J> = context
            .main
            .begin(values.view())
            .fetch::<m![J, KvHeads, Head / 32, T], m![Head % 32]>()
            .collect::<m![J, KvHeads, Head / 32, T, Head % 32 / 16], m![Head % 16]>()
            .contract_outer::<m![J, KvHeads, Head / 32, T], m![Head % 32], _, _, _>(&weights)
            .contract_packet::<m![Head % 32]>()
            .contract_time::<m![J, KvHeads, Head / 32]>()
            .contract_lane::<m![J, KvHeads, Head / 32, Groups, Head % 32 / 8], m![Head % 8]>(
                LaneMode::Sequential,
            )
            .vector_init()
            .vector_inter_slice_reduce_span(InterSliceReduceOpF32::Add, slices)
            .vector_final()
            .commit_trim::<m![Head % 8]>()
            .commit();
        let factor = Self::slots_operand::<J, Chips>(context, scale);
        // SAFETY: `1 # 8` and `Lane` lay out the same eight cells of each row.
        let (carried, wave_mass, mass): (
            Self::SlotsView<'_, Chips, m![{ Self::SlotsRows<J> }, Lane]>,
            Self::SlotsView<'_, Chips, m![{ Self::SlotsRows<J> }, Lane]>,
            Self::SlotsViewMut<'_, Chips, m![{ Self::SlotsRows<J> }, Lane]>,
        ) = unsafe {
            (
                old.mass.view().reshape(),
                now.view().reshape(),
                new.mass.view_mut().reshape(),
            )
        };
        context
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(carried, wave_mass)
            .fetch::<m![{ Self::SlotsRows<J> }, Term], m![Lane]>()
            .collect::<m![{ Self::SlotsRows<J> }, Term], m![Lane]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, Self::SlotsRows<J>>()
            .vector_narrow_split::<m![{ Self::SlotsRows<J> }, Lane / 4], m![Lane % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &factor, ())
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<Self::SlotsRows<J>, m![Lane]>()
            .vector_final()
            .commit_trim::<m![Lane]>()
            .commit_view(mass);
        (weighted, factor)
    }

    fn slots_first_body<D: ItemKvScalar, T: AxisName, J: AxisName, Waves: AxisName, Chips: M>(
        &self,
        context: &mut Device,
        ((positions, limits, heads), slices): (
            (
                &Self::SlotsDm<Chips, i32, m![T]>,
                &Self::SlotsLimits<Chips, Waves, J>,
                &Self::SlotsDm<Chips, bf16, m![{ Self::SlotsRows<J> }, Head]>,
            ),
            usize,
        ),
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
        let lanes: TrfTensor<
            bf16,
            Chips,
            m![Half],
            ColumnSlices<m![Block]>,
            m![Groups],
            m![J, KvHeads, Head],
        > = context
            .sub
            .begin(heads.view())
            .fetch::<m![Groups, J, KvHeads, Head / 16], m![Head % 16]>()
            .collect::<m![Groups, J, KvHeads, Head / 16], m![Head % 16]>()
            .to_trf();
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
        let limit: Self::SlotsDm<Chips, i32, m![J, 1 # 8]> = context
            .main
            .begin(
                limits
                    .view()
                    .tile::<m![Waves], 1, m![Waves = 1 # Waves, J, 1 # 8]>(wave),
            )
            .fetch::<m![J], m![1 # 8]>()
            .switch::<ColumnSlices<m![Block]>, m![J]>(SwitchConfig::CustomBroadcast {
                ring_size: 16,
            })
            .collect::<m![J], m![1 # 8]>()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let limit: Self::SlotsVrf<Chips, i32, m![J, 1 # 8]> = context
            .sub
            .begin(limit.view())
            .fetch::<m![J], m![1 # 8]>()
            .collect::<m![J], m![1 # 8]>()
            .to_vrf();
        let distance: Self::SlotsDm<Chips, i32, m![J, T]> = context
            .main
            .begin(positions.view())
            .fetch::<m![J, T / 8], m![T % 8]>()
            .collect::<m![J, T / 8], m![T % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, &limit)
            .vector_final()
            .commit_trim::<m![T % 8]>()
            .commit();
        let present: Self::SlotsVrf<Chips, i4, m![{ Self::SlotsRows<J> }, T]> = context
            .main
            .begin(distance.view())
            .fetch::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .collect::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_log(&mut context.sub);
        let values: Self::SlotsDecoded<Chips, T, J> = context
            .main
            .begin(
                in_dm
                    .view()
                    .tile::<m![KeyValue], 1, m![J, T, KeyValue = 1 # 2, KvHeads, Head]>(1),
            )
            .fetch::<m![J, KvHeads, T, Head / 8], m![Head % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![J, KvHeads, T, Head / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(f32::INFINITY),
                Cmp::Greater(f32::NEG_INFINITY),
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(
                LogicBinaryOpF32::BitAnd,
                Branched::imm(CLEARED, 0.0f32).imm(SECOND_CLEARED, 0.0f32),
            )
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit();
        let local: Self::SlotsLocal<Chips, J> = context
            .main
            .begin(scores.view())
            .fetch::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .collect::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .vector_init()
            .vector_tagged(&present)
            .vector_logic(LogicBinaryOpF32::BitAnd, Branched::imm(CLEARED, 0.0f32))
            .vector_narrow_split::<m![{ Self::SlotsRows<J> }, T / 4], m![T % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(CLEARED, f32::NEG_INFINITY))
            .vector_intra_slice_reduce::<T, Self::SlotsRows<J>, m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        context
            .main
            .begin(local.view())
            .fetch::<Self::SlotsRows<J>, m![1 # 8]>()
            .collect::<Self::SlotsRows<J>, m![1 # 8]>()
            .vector_init()
            .vector_inter_slice_reduce_span(InterSliceReduceOpF32::Max, slices)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(new.peak.view_mut());
        let top = Self::slots_operand::<J, Chips>(context, &new.peak);
        let probabilities: Self::SlotsWeights<Chips, T, J> = context
            .main
            .begin(scores.view())
            .fetch::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .collect::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .vector_init()
            .vector_tagged(&present)
            .vector_logic(LogicBinaryOpF32::BitAnd, Branched::imm(CLEARED, 0.0f32))
            .vector_narrow_split::<m![{ Self::SlotsRows<J> }, T / 4], m![T % 4]>()
            .vector_fp_binary(
                FpBinaryOp::SubF,
                Branched::imm(CLEARED, f32::INFINITY).rf(ADMITTED, &top),
            )
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .vector_final()
            .cast::<bf16, m![T % 8 # 16]>()
            .commit_trim::<m![T % 8]>()
            .commit();
        let weights: TrfTensor<
            bf16,
            Chips,
            m![Half],
            ColumnSlices<m![Block]>,
            m![Groups],
            m![J, KvHeads, T],
        > = context
            .sub
            .begin(probabilities.view())
            .fetch::<m![Groups, J, KvHeads, T / 16], m![T % 16]>()
            .collect::<m![Groups, J, KvHeads, T / 16], m![T % 16]>()
            .to_trf();
        let local: Self::SlotsLocal<Chips, J> = context
            .main
            .begin(probabilities.view())
            .fetch::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Self::SlotsRows<J> }, T / 8], m![T % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Self::SlotsRows<J> }, T / 4], m![T % 4]>()
            .vector_intra_slice_reduce::<T, Self::SlotsRows<J>, m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        context
            .main
            .begin(local.view())
            .fetch::<Self::SlotsRows<J>, m![1 # 8]>()
            .collect::<Self::SlotsRows<J>, m![1 # 8]>()
            .vector_init()
            .vector_inter_slice_reduce_span(InterSliceReduceOpF32::Add, slices)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(new.mass.view_mut());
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
        tables: (
            (
                &Self::SlotsDm<Chips, i32, m![T]>,
                &Self::SlotsLimits<Chips, Waves, J>,
                &Self::SlotsDm<Chips, bf16, m![{ Self::SlotsRows<J> }, Head]>,
            ),
            usize,
        ),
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
            context
                .main
                .begin(values.view())
                .fetch::<m![J, KvHeads, Head / 32, T], m![Head % 32]>()
                .collect::<m![J, KvHeads, Head / 32, T, Head % 32 / 16], m![Head % 16]>()
                .contract_outer::<m![J, KvHeads, Head / 32, T], m![Head % 32], _, _, _>(&weights)
                .contract_packet::<m![Head % 32]>()
                .contract_time::<m![J, KvHeads, Head / 32]>()
                .contract_lane::<m![J, KvHeads, Head / 32, Groups, Head % 32 / 8], m![Head % 8]>(
                    LaneMode::Sequential,
                )
                .vector_init()
                .vector_inter_slice_reduce_span(InterSliceReduceOpF32::Add, tables.1)
                .vector_final()
                .commit_trim::<m![Head % 8]>()
                .commit_view(new.sum.view_mut());
        } else {
            let (weighted, factor) = self.slots_body::<D, T, J, Waves, Chips>(
                context,
                tables,
                (in_dm, (wave, (old, new, scale))),
            );
            context
                .main
                .begin_interleaved::<Term, _, _, _, _, _>(old.sum.view(), weighted.view())
                .fetch::<m![{ Self::SlotsRows<J> }, Head / 8, Term], m![Head % 8]>()
                .collect::<m![{ Self::SlotsRows<J> }, Head / 8, Term], m![Head % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Term, m![{ Self::SlotsRows<J> }, Head / 8]>()
                .vector_narrow_split::<m![{ Self::SlotsRows<J> }, Head / 4], m![Head % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &factor, ())
                .vector_fp_zip(FpBinaryOp::AddF)
                .vector_widen_concat::<m![{ Self::SlotsRows<J> }, Head / 8], m![Head % 8]>()
                .vector_final()
                .commit_trim::<m![Head % 8]>()
                .commit_view(new.sum.view_mut());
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
        tables: (
            (
                &Self::SlotsDm<Chips, i32, m![T]>,
                &Self::SlotsLimits<Chips, Waves, J>,
                &Self::SlotsDm<Chips, bf16, m![{ Self::SlotsRows<J> }, Head]>,
            ),
            usize,
        ),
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
            let weighted: Self::SlotsPartial<Chips, J> = context
                .main
                .begin(values.view())
                .fetch::<m![J, KvHeads, Head / 32, T], m![Head % 32]>()
                .collect::<m![J, KvHeads, Head / 32, T, Head % 32 / 16], m![Head % 16]>()
                .contract_outer::<m![J, KvHeads, Head / 32, T], m![Head % 32], _, _, _>(&weights)
                .contract_packet::<m![Head % 32]>()
                .contract_time::<m![J, KvHeads, Head / 32]>()
                .contract_lane::<m![J, KvHeads, Head / 32, Groups, Head % 32 / 8], m![Head % 8]>(
                    LaneMode::Sequential,
                )
                .vector_init()
                .vector_inter_slice_reduce_span(InterSliceReduceOpF32::Add, tables.1)
                .vector_final()
                .commit_trim::<m![Head % 8]>()
                .commit();
            let total: Self::SlotsOperand<Chips, J> = context
                .main
                .begin(new.mass.view())
                .fetch::<Self::SlotsRows<J>, m![1 # 8]>()
                .collect::<Self::SlotsRows<J>, m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, 1e-6f32 / 2.0)
                .vector_final()
                .to_vrf(&mut context.sub);
            context
                .main
                .begin(weighted.view())
                .fetch::<m![{ Self::SlotsRows<J> }, Head / 8], m![Head % 8]>()
                .collect::<m![{ Self::SlotsRows<J> }, Head / 8], m![Head % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ Self::SlotsRows<J> }, Head / 4], m![Head % 4]>()
                .vector_fp_div(&total)
                .vector_widen_concat::<m![{ Self::SlotsRows<J> }, Head / 8], m![Head % 8]>()
                .vector_final()
                .cast::<bf16, m![Head % 8 # 16]>()
                .commit_trim::<m![Head % 8]>()
                .commit()
        } else {
            let (weighted, factor) = self.slots_body::<D, T, J, Waves, Chips>(
                context,
                tables,
                (in_dm, (wave, (old, new, scale))),
            );
            let total: Self::SlotsOperand<Chips, J> = context
                .main
                .begin(new.mass.view())
                .fetch::<Self::SlotsRows<J>, m![1 # 8]>()
                .collect::<Self::SlotsRows<J>, m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, 1e-6f32 / 2.0)
                .vector_final()
                .to_vrf(&mut context.sub);
            context
                .main
                .begin_interleaved::<Term, _, _, _, _, _>(old.sum.view(), weighted.view())
                .fetch::<m![{ Self::SlotsRows<J> }, Head / 8, Term], m![Head % 8]>()
                .collect::<m![{ Self::SlotsRows<J> }, Head / 8, Term], m![Head % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Term, m![{ Self::SlotsRows<J> }, Head / 8]>()
                .vector_narrow_split::<m![{ Self::SlotsRows<J> }, Head / 4], m![Head % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &factor, ())
                .vector_fp_zip(FpBinaryOp::AddF)
                .vector_fp_div(&total)
                .vector_widen_concat::<m![{ Self::SlotsRows<J> }, Head / 8], m![Head % 8]>()
                .vector_final()
                .cast::<bf16, m![Head % 8 # 16]>()
                .commit_trim::<m![Head % 8]>()
                .commit()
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
        attended
            .scatter::<m![Rows], m![KvHeads, Groups, Head]>()
            .by_byte_offsets(outputs.view())
            .from_dm_view(&mut context.tdma, leads);
    }
}
