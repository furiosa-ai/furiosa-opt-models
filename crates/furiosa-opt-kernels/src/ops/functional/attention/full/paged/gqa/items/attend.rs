use super::*;

/// Keys and values as the pool stores them, and the schedule that fits their fetch rate.
pub trait ItemKvScalar: MaterializableScalar + FetchCast<f32> {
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
        context
            .main
            .begin(keys)
            .fetch::<m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8, Head / 16], m![Head % 16]>()
            .collect::<m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8, Head / 16], m![Head % 16]>()
            .contract_outer::<
                m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8, Head / 32],
                m![Head % 32],
                _,
                _,
                _,
            >(lanes)
            .contract_packet::<m![1]>()
            .contract_time::<m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8]>()
            .contract_lane::<
                m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8],
                m![{ L } # 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_scale(scale)
            .vector_final()
            .transpose::<
                m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8 / 2, { L }],
                m![T % 2 # 8],
            >()
            .commit_trim::<m![T % 2]>()
            .commit_prefix::<m![T / 8], _, _>(raw, units);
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
        context
            .main
            .begin(vals)
            .fetch::<
                m![T, KvHeads % ({ Local<KvHeads> }), Head / 32, Head % 32 / 8],
                m![Head % 8],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![T, KvHeads % ({ Local<KvHeads> }), Head / 32, Head % 32 / 8],
                m![Head % 8],
            >()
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
            .commit()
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
        context
            .main
            .begin(keys)
            .fetch::<m![J, KvHeads, T, Head / 16], m![Head % 16]>()
            .collect::<m![J, KvHeads, T, Head / 16], m![Head % 16]>()
            .contract_outer::<m![J, KvHeads, T, Head / 32], m![Head % 32], _, _, _>(lanes)
            .contract_packet::<m![1]>()
            .contract_time::<m![J, KvHeads, T]>()
            .contract_lane::<m![J, KvHeads, T], m![Groups # 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_scale(scale)
            .vector_final()
            .transpose::<m![J, KvHeads, T / 2, Groups], m![T % 2 # 8]>()
            .commit_trim::<m![T % 2]>()
            .commit()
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
        context
            .main
            .begin(keys)
            .fetch::<m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8, Head / 16], m![Head % 16]>()
            .fetch_table_lookup::<bf16>()
            .collect::<m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8, Head / 16], m![Head % 16]>()
            .contract_outer::<
                m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8, Head / 32],
                m![Head % 32],
                _,
                _,
                _,
            >(lanes)
            .contract_packet::<m![1]>()
            .contract_time::<m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8]>()
            .contract_lane::<
                m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8],
                m![{ L } # 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_scale(scale)
            .vector_final()
            .transpose::<
                m![T / 8, KvHeads % ({ Local<KvHeads> }), T % 8 / 2, { L }],
                m![T % 2 # 8],
            >()
            .commit_trim::<m![T % 2]>()
            .commit_prefix::<m![T / 8], _, _>(raw, units);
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
        context
            .main
            .begin(vals)
            .fetch::<
                m![T / 8, KvHeads % ({ Local<KvHeads> }), Head / 32, T % 8, Head % 32 / 8],
                m![Head % 8],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![T / 8, KvHeads % ({ Local<KvHeads> }), Head / 32, T % 8, Head % 32 / 8],
                m![Head % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit_prefix::<m![T / 8], _, _>(out.view_mut(), units);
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
        context
            .main
            .begin(keys)
            .fetch::<m![J, KvHeads, T, Head / 16], m![Head % 16]>()
            .fetch_table_lookup::<bf16>()
            .collect::<m![J, KvHeads, T, Head / 16], m![Head % 16]>()
            .contract_outer::<m![J, KvHeads, T, Head / 32], m![Head % 32], _, _, _>(lanes)
            .contract_packet::<m![1]>()
            .contract_time::<m![J, KvHeads, T]>()
            .contract_lane::<m![J, KvHeads, T], m![Groups # 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_scale(scale)
            .vector_final()
            .transpose::<m![J, KvHeads, T / 2, Groups], m![T % 2 # 8]>()
            .commit_trim::<m![T % 2]>()
            .commit()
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
        context
            .main
            .begin(
                queries
                    .view()
                    .tile::<m![Waves % 4], 1, m![1 # 4, { Q }]>(wave % 4),
            )
            .fetch::<F, m![Head % 16]>()
            .switch::<S, W>(switch)
            .collect::<W, m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit()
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
        // `local`'s `op` over each row's group, on every slice of it.
        let span = |context: &mut Device,
                    local: &Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips>,
                    op: InterSliceReduceOpF32|
         -> Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips> {
            context
                .main
                .begin(local.view())
                .fetch::<R, m![1 # 8]>()
                .collect::<R, m![1 # 8]>()
                .vector_init()
                .vector_inter_slice_reduce_span(op, depth)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit()
        };
        let operand = |context: &mut Device,
                       local: &Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips>|
         -> Self::ItemVrf<S, f32, m![{ R }, 1 # 8], Chips> {
            context
                .sub
                .begin(local.view())
                .fetch::<R, m![1 # 8]>()
                .collect::<R, m![1 # 8]>()
                .to_vrf()
        };
        // The slots each row sees, as tags: those whose key position is below its limit.
        let distance: Self::ItemDm<S, i32, Keys, Chips> = context
            .main
            .begin(keys.view())
            .fetch::<U, m![T % 8]>()
            .collect::<U, m![T % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, limit)
            .vector_final()
            .commit_trim::<m![T % 8]>()
            .commit();
        let present: Self::ItemVrf<S, i4, m![{ R }, T], Chips> = context
            .main
            .begin(distance.view())
            .fetch::<m![{ R }, T / 8], m![T % 8]>()
            .collect::<m![{ R }, T / 8], m![T % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_log(&mut context.sub);
        let lanes: TrfTensor<
            bf16,
            Chips,
            Self::ItemCluster,
            S,
            L,
            m![KvHeads % ({ Local<KvHeads> }), Head],
        > = context
            .sub
            .begin(heads.view())
            .fetch::<m![{ L }, KvHeads % ({ Local<KvHeads> }), Head / 16], m![Head % 16]>()
            .collect::<m![{ L }, KvHeads % ({ Local<KvHeads> }), Head / 16], m![Head % 16]>()
            .to_trf();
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
        let local: Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips> = context
            .main
            .begin(raw.view())
            .fetch::<m![{ R }, T / 8], m![T % 8]>()
            .collect::<m![{ R }, T / 8], m![T % 8]>()
            .vector_init()
            .vector_tagged(&present)
            .vector_logic(LogicBinaryOpF32::BitAnd, Branched::imm(CLEARED, 0.0f32))
            .vector_narrow_split::<m![{ R }, T / 4], m![T % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(CLEARED, f32::NEG_INFINITY))
            .vector_intra_slice_reduce::<T, R, m![1 # 4]>(IntraSliceReduceOpF32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let top = span(context, &local, InterSliceReduceOpF32::Max);
        let top = operand(context, &top);
        // Unnormalized probabilities, so each row's largest is exactly one in bf16; a masked
        // key's zero less infinity is negative infinity, whose probability is zero.
        let probabilities: Self::ItemDm<S, bf16, m![{ R }, T], Chips> = context
            .main
            .begin(raw.view())
            .fetch::<m![{ R }, T / 8], m![T % 8]>()
            .collect::<m![{ R }, T / 8], m![T % 8]>()
            .vector_init()
            .vector_tagged(&present)
            .vector_logic(LogicBinaryOpF32::BitAnd, Branched::imm(CLEARED, 0.0f32))
            .vector_narrow_split::<m![{ R }, T / 4], m![T % 4]>()
            .vector_fp_binary(
                FpBinaryOp::SubF,
                Branched::imm(CLEARED, f32::INFINITY).rf(ADMITTED, &top),
            )
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![{ R }, T / 8], m![T % 8]>()
            .vector_final()
            .cast::<bf16, m![T % 8 # 16]>()
            .commit_trim::<m![T % 8]>()
            .commit();
        // Each row's mass over its group, the rounded probabilities summed so the weights
        // divide to one; an empty row's mass is the epsilon, so its output is zero.
        let local: Self::ItemDm<S, f32, m![{ R }, 1 # 8], Chips> = context
            .main
            .begin(probabilities.view())
            .fetch::<m![{ R }, T / 8], m![T % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ R }, T / 8], m![T % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ R }, T / 4], m![T % 4]>()
            .vector_intra_slice_reduce::<T, R, m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, 1e-6f32 / 2.0)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let mass = span(context, &local, InterSliceReduceOpF32::Add);
        let total = operand(context, &mass);
        let weights: TrfTensor<
            bf16,
            Chips,
            Self::ItemCluster,
            S,
            L,
            m![KvHeads % ({ Local<KvHeads> }), T],
        > = context
            .sub
            .begin(probabilities.view())
            .fetch::<m![{ L }, KvHeads % ({ Local<KvHeads> }), T / 16], m![T % 16]>()
            .collect::<m![{ L }, KvHeads % ({ Local<KvHeads> }), T / 16], m![T % 16]>()
            .to_trf();
        // Each row's attention in f32 on every slice of its group: the scored units' values
        // weighted by every lane, reduced over the group and divided by the mass in one pass.
        let output: Self::ItemDm<S, f32, m![{ R }, Head], Chips> = context
            .main
            .begin(values.view())
            .fetch::<m![Head / 32, KvHeads % ({ Local<KvHeads> }), T], m![Head % 32]>()
            .collect::<
                m![Head / 32, KvHeads % ({ Local<KvHeads> }), T, Head % 32 / 16],
                m![Head % 16],
            >()
            .contract_outer::<
                m![Head / 32, KvHeads % ({ Local<KvHeads> }), T],
                m![Head % 32],
                _,
                _,
                _,
            >(&weights)
            .contract_packet::<m![Head % 32]>()
            .contract_time_prefix::<m![Head / 32, KvHeads % ({ Local<KvHeads> })], m![T / 8]>(units)
            .contract_lane::<
                m![Head / 32, KvHeads % ({ Local<KvHeads> }), { L }, Head % 32 / 8],
                m![Head % 8],
            >(
                LaneMode::Sequential,
            )
            .vector_init()
            .vector_inter_slice_reduce_span(InterSliceReduceOpF32::Add, depth)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Head / 32, KvHeads % ({ Local<KvHeads> }), { L }, Head % 32 / 4],
                m![Head % 4],
            >()
            .vector_fp_div(&total)
            .vector_widen_concat::<
                m![Head / 32, KvHeads % ({ Local<KvHeads> }), { L }, Head % 32 / 8],
                m![Head % 8],
            >()
            .vector_final()
            .commit_trim::<m![Head % 8]>()
            .commit();
        context
            .main
            .begin(output.view())
            .fetch::<m![{ R }, Head / 8], m![Head % 8]>()
            .collect::<m![{ R }, Head / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit_view(
                rounded
                    .view_mut()
                    .tile::<m![Waves % 2], 1, m![1 #{!} 2, { R }, Head]>(wave % 2),
            );
        (output, mass, top)
    }
}
