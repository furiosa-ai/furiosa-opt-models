use super::Cache;
use crate::ops::attention::softmax::merge::merge;
use crate::ops::vector::Zip;
use crate::tensor::cache::KeyValue;
use furiosa_opt_std::prelude::*;

type Chip<G> = <G as Partition>::Chip;

axes![Summand = 2];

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
    m![{ Count }, { <G as Partition>::Keys }],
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

type Terms<G, Count = <G as Partition>::Rows> = DmTensor<
    f32,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![
        { Count },
        { <G as Partition>::Groups },
        { <G as Partition>::Head } / 8,
        Summand,
        { <G as Partition>::Head } % 8
    ],
>;

pub(crate) type Attended<G, Count = <G as Partition>::Rows> = DmTensor<
    bf16,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Merged,
    m![{ Count }, { <G as Partition>::Groups }, {
        <G as Partition>::Head
    }],
>;

pub(crate) type SharedKeyTrf<G> = TrfTensor<
    bf16,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ <G as Partition>::Keys } % 8],
    m![{ <G as Partition>::Keys } / 8, { <G as Partition>::Head }],
>;

pub(crate) type SharedValTrf<G> = TrfTensor<
    bf16,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ <G as Partition>::Head } % 8],
    m![{ <G as Partition>::Head } / 8, { <G as Partition>::Keys }],
>;

pub(crate) trait KvScalar: MaterializableScalar + FetchCast<f32> {
    fn load_key_trf<G: Partition, Count: M, K: M>(
        device: &mut Device,
        chunk: DmTensorView<'_, Self, Chip<G>, G::Cluster, G::Slices, K>,
    ) -> TrfTensor<
        bf16,
        Chip<G>,
        G::Cluster,
        G::Slices,
        m![{ G::Keys } % 8],
        m![{ Count }, { G::Keys } / 8, { G::Head }],
    >;

    fn load_shared_key_trf<G: Partition, K: M>(
        device: &mut Device,
        key: DmTensorView<'_, Self, Chip<G>, G::Cluster, G::Slices, K>,
    ) -> SharedKeyTrf<G>;

    fn transpose_val<G: Partition, Count: M, K: M>(
        device: &mut Device,
        chunk: DmTensorView<'_, Self, Chip<G>, G::Cluster, G::Slices, K>,
    ) -> DmTensor<bf16, Chip<G>, G::Cluster, G::Slices, m![{ Count }, { G::Head }, { G::Keys }]>;

    fn transpose_shared_val<G: Partition, K: M>(
        device: &mut Device,
        value: DmTensorView<'_, Self, Chip<G>, G::Cluster, G::Slices, K>,
    ) -> DmTensor<bf16, Chip<G>, G::Cluster, G::Slices, m![{ G::Head }, { G::Keys }]>;

    fn decode_shared_single<KvHeads: AxisName, Head: AxisName, Chips: M>(
        device: &mut Device,
        raw: super::SharedSingleDm<KvHeads, Head, Chips, Self>,
    ) -> super::SharedSingleDm<KvHeads, Head, Chips, bf16>;

    fn decode_single_kv<Cluster: M, Slices: M, Head: AxisName, Chips: M>(
        device: &mut Device,
        raw: DmTensor<Self, Chips, Cluster, Slices, m![KeyValue, Cache % 64, Head]>,
    ) -> DmTensor<bf16, Chips, Cluster, Slices, m![KeyValue, Cache % 64, Head]>;
}

impl KvScalar for bf16 {
    fn load_key_trf<G: Partition, Count: M, K: M>(
        device: &mut Device,
        chunk: DmTensorView<'_, Self, Chip<G>, G::Cluster, G::Slices, K>,
    ) -> TrfTensor<
        bf16,
        Chip<G>,
        G::Cluster,
        G::Slices,
        m![{ G::Keys } % 8],
        m![{ Count }, { G::Keys } / 8, { G::Head }],
    > {
        device
            .sub
            .begin(chunk)
            .fetch::<m![
                { G::Keys } % 8,
                { Count },
                { G::Keys } / 8,
                { G::Head } / 16
            ], m![{ G::Head } % 16]>()
            .collect::<m![
                { G::Keys } % 8,
                { Count },
                { G::Keys } / 8,
                { G::Head } / 16
            ], m![{ G::Head } % 16]>()
            .to_trf()
    }

    fn load_shared_key_trf<G: Partition, K: M>(
        device: &mut Device,
        key: DmTensorView<'_, Self, Chip<G>, G::Cluster, G::Slices, K>,
    ) -> SharedKeyTrf<G> {
        device
            .sub
            .begin(key)
            .fetch::<m![{ G::Keys } % 8, { G::Keys } / 8, { G::Head } / 16], m![{ G::Head } % 16]>()
            .collect::<m![{ G::Keys } % 8, { G::Keys } / 8, { G::Head } / 16], m![{ G::Head } % 16]>()
            .to_trf()
    }

    fn transpose_val<G: Partition, Count: M, K: M>(
        device: &mut Device,
        chunk: DmTensorView<'_, Self, Chip<G>, G::Cluster, G::Slices, K>,
    ) -> DmTensor<bf16, Chip<G>, G::Cluster, G::Slices, m![{ Count }, { G::Head }, { G::Keys }]>
    {
        device
            .main
            .begin(chunk)
            .fetch::<m![{ Count }, { G::Head } / 8, { G::Keys }], m![{ G::Head } % 8 # 16]>()
            .collect::<m![{ Count }, { G::Head } / 8, { G::Keys }], m![{ G::Head } % 8 # 16]>()
            .transpose::<
                m![{ Count }, { G::Head } / 8, { G::Keys } / 4, { G::Head } % 8],
                m![{ G::Keys } % 4 # 16],
            >()
            .commit_trim::<m![{ G::Keys } % 4]>()
            .commit()
    }

    fn transpose_shared_val<G: Partition, K: M>(
        device: &mut Device,
        value: DmTensorView<'_, Self, Chip<G>, G::Cluster, G::Slices, K>,
    ) -> DmTensor<bf16, Chip<G>, G::Cluster, G::Slices, m![{ G::Head }, { G::Keys }]> {
        device
            .main
            .begin(value)
            .fetch::<m![{ G::Head } / 8, { G::Keys }], m![{ G::Head } % 8 # 16]>()
            .collect::<m![{ G::Head } / 8, { G::Keys }], m![{ G::Head } % 8 # 16]>()
            .transpose::<m![{ G::Head } / 8, { G::Keys } / 4, { G::Head } % 8], m![
                { G::Keys } % 4 # 16
            ]>()
            .commit_trim::<m![{ G::Keys } % 4]>()
            .commit()
    }

    fn decode_shared_single<KvHeads: AxisName, Head: AxisName, Chips: M>(
        _: &mut Device,
        raw: super::SharedSingleDm<KvHeads, Head, Chips, Self>,
    ) -> super::SharedSingleDm<KvHeads, Head, Chips, bf16> {
        raw
    }

    fn decode_single_kv<Cluster: M, Slices: M, Head: AxisName, Chips: M>(
        _: &mut Device,
        raw: DmTensor<Self, Chips, Cluster, Slices, m![KeyValue, Cache % 64, Head]>,
    ) -> DmTensor<bf16, Chips, Cluster, Slices, m![KeyValue, Cache % 64, Head]> {
        raw
    }
}

impl KvScalar for f8e4m3 {
    fn load_key_trf<G: Partition, Count: M, K: M>(
        device: &mut Device,
        chunk: DmTensorView<'_, Self, Chip<G>, G::Cluster, G::Slices, K>,
    ) -> TrfTensor<
        bf16,
        Chip<G>,
        G::Cluster,
        G::Slices,
        m![{ G::Keys } % 8],
        m![{ Count }, { G::Keys } / 8, { G::Head }],
    > {
        let decoded: DmTensor<
            bf16,
            Chip<G>,
            G::Cluster,
            G::Slices,
            m![{ G::Keys } % 8, { Count }, { G::Keys } / 8, { G::Head }],
        > = device
            .main
            .begin(chunk)
            .fetch::<m![
                { G::Keys } % 8,
                { Count },
                { G::Keys } / 8,
                { G::Head } / 16
            ], m![{ G::Head } % 16]>()
            .fetch_table_lookup::<bf16>()
            .collect::<m![
                { G::Keys } % 8,
                { Count },
                { G::Keys } / 8,
                { G::Head } / 16
            ], m![{ G::Head } % 16]>()
            .commit_trim::<m![{ G::Head } % 16]>()
            .commit();
        device
            .sub
            .begin(decoded.view())
            .fetch::<m![
                { G::Keys } % 8,
                { Count },
                { G::Keys } / 8,
                { G::Head } / 16
            ], m![{ G::Head } % 16]>()
            .collect::<m![
                { G::Keys } % 8,
                { Count },
                { G::Keys } / 8,
                { G::Head } / 16
            ], m![{ G::Head } % 16]>()
            .to_trf()
    }

    fn load_shared_key_trf<G: Partition, K: M>(
        device: &mut Device,
        key: DmTensorView<'_, Self, Chip<G>, G::Cluster, G::Slices, K>,
    ) -> SharedKeyTrf<G> {
        let decoded: DmTensor<
            bf16,
            Chip<G>,
            G::Cluster,
            G::Slices,
            m![{ G::Keys } % 8, { G::Keys } / 8, { G::Head }],
        > = device
            .main
            .begin(key)
            .fetch::<m![{ G::Keys } % 8, { G::Keys } / 8, { G::Head } / 16], m![{ G::Head } % 16]>()
            .fetch_table_lookup::<bf16>()
            .collect::<m![{ G::Keys } % 8, { G::Keys } / 8, { G::Head } / 16], m![{ G::Head } % 16]>()
            .commit_trim::<m![{ G::Head } % 16]>()
            .commit();
        device
            .sub
            .begin(decoded.view())
            .fetch::<m![{ G::Keys } % 8, { G::Keys } / 8, { G::Head } / 16], m![{ G::Head } % 16]>()
            .collect::<m![{ G::Keys } % 8, { G::Keys } / 8, { G::Head } / 16], m![{ G::Head } % 16]>()
            .to_trf()
    }

    fn transpose_val<G: Partition, Count: M, K: M>(
        device: &mut Device,
        chunk: DmTensorView<'_, Self, Chip<G>, G::Cluster, G::Slices, K>,
    ) -> DmTensor<bf16, Chip<G>, G::Cluster, G::Slices, m![{ Count }, { G::Head }, { G::Keys }]>
    {
        device
            .main
            .begin(chunk)
            .fetch::<m![{ Count }, { G::Head } / 8, { G::Keys }], m![{ G::Head } % 8 # 16]>()
            .fetch_table_lookup::<bf16>()
            .collect::<m![{ Count }, { G::Head } / 8, { G::Keys }], m![{ G::Head } % 8 # 16]>()
            .transpose::<
                m![{ Count }, { G::Head } / 8, { G::Keys } / 4, { G::Head } % 8],
                m![{ G::Keys } % 4 # 16],
            >()
            .commit_trim::<m![{ G::Keys } % 4]>()
            .commit()
    }

    fn transpose_shared_val<G: Partition, K: M>(
        device: &mut Device,
        value: DmTensorView<'_, Self, Chip<G>, G::Cluster, G::Slices, K>,
    ) -> DmTensor<bf16, Chip<G>, G::Cluster, G::Slices, m![{ G::Head }, { G::Keys }]> {
        device
            .main
            .begin(value)
            .fetch::<m![{ G::Head } / 8, { G::Keys }], m![{ G::Head } % 8 # 16]>()
            .fetch_table_lookup::<bf16>()
            .collect::<m![{ G::Head } / 8, { G::Keys }], m![{ G::Head } % 8 # 16]>()
            .transpose::<m![{ G::Head } / 8, { G::Keys } / 4, { G::Head } % 8], m![
                { G::Keys } % 4 # 16
            ]>()
            .commit_trim::<m![{ G::Keys } % 4]>()
            .commit()
    }

    fn decode_shared_single<KvHeads: AxisName, Head: AxisName, Chips: M>(
        device: &mut Device,
        raw: super::SharedSingleDm<KvHeads, Head, Chips, Self>,
    ) -> super::SharedSingleDm<KvHeads, Head, Chips, bf16> {
        use crate::ops::index::table::BlockIndex;
        use crate::tensor::cache::Block;
        use crate::tensor::cache::KeyValue;
        device
            .main
            .begin(raw.view())
            .fetch::<m![KeyValue, BlockIndex % 4, Block, Head / 16], m![Head % 16]>()
            .fetch_table_lookup::<bf16>()
            .collect::<m![KeyValue, BlockIndex % 4, Block, Head / 16], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit()
    }

    fn decode_single_kv<Cluster: M, Slices: M, Head: AxisName, Chips: M>(
        device: &mut Device,
        raw: DmTensor<Self, Chips, Cluster, Slices, m![KeyValue, Cache % 64, Head]>,
    ) -> DmTensor<bf16, Chips, Cluster, Slices, m![KeyValue, Cache % 64, Head]> {
        device
            .main
            .begin(raw.view())
            .fetch::<m![KeyValue, Cache % 64, Head / 16], m![Head % 16]>()
            .fetch_table_lookup::<bf16>()
            .collect::<m![KeyValue, Cache % 64, Head / 16], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit()
    }
}

pub(crate) type QStatTrf<G, R8> = TrfTensor<
    bf16,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![R8],
    m![{ <G as Partition>::Groups }, { <G as Partition>::Head }],
>;

pub(crate) type PartialBf16<G, Count = <G as Partition>::Rows> = DmTensor<
    bf16,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ Count }, { <G as Partition>::Groups }, {
        <G as Partition>::Head
    }],
>;

pub(crate) type QStatOut<G, R8> = DmTensor<
    bf16,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ <G as Partition>::Groups }, R8, { <G as Partition>::Head }],
>;

pub(crate) type QStatStat<G, R8> = DmTensor<
    f32,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ <G as Partition>::Groups }, R8],
>;

pub(crate) type QStatPad<G, R8> = DmTensor<
    f32,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ <G as Partition>::Groups }, R8, 1 # 8],
>;

pub(crate) type SharedValDm<G> = DmTensor<
    bf16,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ <G as Partition>::Head }, { <G as Partition>::Keys }],
>;
/// Geometry and score scaling shared by shard-local attention and its softmax reduction.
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

    fn merge_window_count<Count: M, P: M, L: M>(
        device: &mut Device,
        carry: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, P>,
        running: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, L>,
    ) -> Attended<Self, Count> {
        merge::<
            Self::Key,
            m![1],
            m![{ Count }, { Self::Groups }],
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
            (carry, running),
            const { 1e-6f32 / Self::SHARDS as f32 },
        )
    }

    fn merge_window<P: M, L: M>(
        device: &mut Device,
        carry: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, P>,
        running: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, L>,
    ) -> Attended<Self> {
        Self::merge_window_count::<Self::Rows, P, L>(device, carry, running)
    }

    fn windows(
        device: &mut Device,
        rest: usize,
        mut window: impl FnMut(&mut Device, usize) -> (Partial<Self>, Local<Self>),
    ) -> Attended<Self> {
        let (mut carry, mut running) = window(device, 0);
        for at in 0..rest {
            let (partial, lse) = window(device, at + 1);
            (carry, running) = Self::fold(device, &carry, &running, &partial, &lse);
        }
        // Each of a head's shard slices adds its part of the epsilon, so it is added once.
        Self::merge_window(device, carry.view(), running.view())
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
        Self::attend_kv::<Count, bf16, Q, K, B, P, L>(
            device, query, key, value, bias, partial, lse,
        );
    }

    fn attend_kv<Count: M, Kv: KvScalar, Q: M, K: M, B: M, P: M, L: M>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, Q>,
        key: DmTensorView<'_, Kv, Chip<Self>, Self::Cluster, Self::Slices, K>,
        value: DmTensorView<'_, Kv, Chip<Self>, Self::Cluster, Self::Slices, K>,
        bias: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, B>,
        partial: DmTensorViewMut<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, P>,
        lse: DmTensorViewMut<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, L>,
    ) {
        let logits: Slots<Self, Count> =
            qk_logits::<Self, Count, _, _, _, Kv>(device, query, key, bias)
                .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
                .commit_trim::<m![{ Self::Keys } % 8]>()
                .commit();
        let (weight, total) = softmax_slots::<Self, Count, bf16, L, 16>(device, &logits, lse);
        weighted_sum::<Self, Count, _, _, Kv>(device, &weight, &total, value, partial);
    }

    fn load_shared_key<K: M, Kv: KvScalar>(
        device: &mut Device,
        key: DmTensorView<'_, Kv, Chip<Self>, Self::Cluster, Self::Slices, K>,
    ) -> SharedKeyTrf<Self> {
        Kv::load_shared_key_trf::<Self, K>(device, key)
    }

    fn transpose_shared_val<K: M, Kv: KvScalar>(
        device: &mut Device,
        value: DmTensorView<'_, Kv, Chip<Self>, Self::Cluster, Self::Slices, K>,
    ) -> SharedValDm<Self> {
        Kv::transpose_shared_val::<Self, K>(device, value)
    }

    fn load_shared_val_trf(
        device: &mut Device,
        transposed: &SharedValDm<Self>,
    ) -> SharedValTrf<Self> {
        device
            .sub
            .begin(transposed.view())
            .fetch::<m![{ Self::Head } % 8, { Self::Head } / 8, { Self::Keys } / 16], m![
                { Self::Keys } % 16
            ]>()
            .collect::<m![{ Self::Head } % 8, { Self::Head } / 8, { Self::Keys } / 16], m![
                { Self::Keys } % 16
            ]>()
            .to_trf()
    }

    fn load_shared_val<K: M, Kv: KvScalar>(
        device: &mut Device,
        value: DmTensorView<'_, Kv, Chip<Self>, Self::Cluster, Self::Slices, K>,
    ) -> SharedValTrf<Self> {
        let transposed = Self::transpose_shared_val(device, value);
        Self::load_shared_val_trf(device, &transposed)
    }

    fn qk_softmax_shared_owned<Count: M, Q: M, B: M>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, Q>,
        key_trf: &SharedKeyTrf<Self>,
        bias: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, B>,
    ) -> (Slots<Self, Count>, Local<Self, Count>, Local<Self, Count>) {
        let logits: Slots<Self, Count> =
            qk_logits_with_trf::<Self, Count, _, _>(device, query, key_trf, bias)
                .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
                .commit_trim::<m![{ Self::Keys } % 8]>()
                .commit();
        let mut lse = Local::<Self, Count>::new();
        let (weight, sum) =
            softmax_slots_dm::<Self, Count, bf16, _, 16>(device, &logits, lse.view_mut());
        (weight, sum, lse)
    }

    fn qk_exp_shared<Count: M, Q: M, B: M, W: M>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, Q>,
        key_trf: &SharedKeyTrf<Self>,
        bias: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, B>,
        weight_out: DmTensorViewMut<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, W>,
    ) -> VrfTensor<
        f32,
        Chip<Self>,
        Self::Cluster,
        Self::Slices,
        m![{ Count }, { Self::Groups }, 1 # 8],
    > {
        let logits: Slots<Self, Count> =
            qk_logits_with_trf::<Self, Count, _, _>(device, query, key_trf, bias)
                .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
                .commit_trim::<m![{ Self::Keys } % 8]>()
                .commit();
        let max: Statistics<Self, Count> = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![
                { Self::Keys } % 16
            ]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![
                { Self::Keys } % 8
            ]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_intra_slice_reduce::<Self::Key, m![{ Count }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        device
            .main
            .begin(logits.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![
                { Self::Keys } % 16
            ]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![
                { Self::Keys } % 8
            ]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &max))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![
                { Self::Keys } % 8
            ]>()
            .vector_final()
            .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
            .commit_trim::<m![{ Self::Keys } % 8]>()
            .commit_view(weight_out);
        max
    }

    fn sum_shared<Count: M, W: M, S: M>(
        device: &mut Device,
        weight: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, W>,
        sum_out: DmTensorViewMut<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, S>,
    ) {
        device
            .main
            .begin(weight)
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![
                { Self::Keys } % 16
            ]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![
                { Self::Keys } % 8
            ]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_intra_slice_reduce::<Self::Key, m![{ Count }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, 1e-6f32)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(sum_out);
    }

    fn lse_shared<Count: M, S: M, L: M>(
        device: &mut Device,
        sum: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, S>,
        max: &VrfTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Count }, { Self::Groups }, 1 # 8],
        >,
        lse_out: DmTensorViewMut<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, L>,
    ) {
        device
            .main
            .begin(sum)
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Log)
            .vector_fp_binary(FpBinaryOp::AddF, max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(lse_out);
    }

    fn weighted_sum_shared<Count: M, W: M, S: M, P: M>(
        device: &mut Device,
        weight: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, W>,
        sum: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, S>,
        val_trf: &SharedValTrf<Self>,
        partial: DmTensorViewMut<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, P>,
    ) {
        let total: Statistics<Self, Count> = device
            .sub
            .begin(sum)
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .to_vrf();
        device
            .main
            .begin(weight)
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![
                { Self::Keys } % 16
            ]>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![
                { Self::Keys } % 16
            ]>()
            .contract_outer::<
                m![{ Count }, { Self::Groups }, { Self::Keys } / 16, { Self::Head } / 8],
                m![{ Self::Keys } % 16],
                _,
                _,
                _,
            >(val_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Count }, { Self::Groups }, { Self::Head } / 8]>()
            .contract_lane::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Count }, { Self::Groups }, { Self::Head } / 8, { Self::Head } % 8 / 4],
                m![{ Self::Head } % 4],
            >()
            .vector_fp_div(&total)
            .vector_widen_concat::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit_view(partial);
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
        let logits: Slots<Self, Count, f32> =
            qk_logits::<Self, Count, _, _, _, bf16>(device, query, key, bias)
                .commit_trim::<m![{ Self::Keys } % 8]>()
                .commit();
        let (weight, total) = softmax_slots::<Self, Count, f32, L, 8>(device, &logits, lse);
        // Retain the softmax rounding residual through a second BF16 contraction.
        let high: Slots<Self, Count> = device
            .main
            .begin(weight.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>(
            )
            .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
            .commit_trim::<m![{ Self::Keys } % 8]>()
            .commit();
        let rounded: VrfTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Count }, { Self::Groups }, { Self::Keys }],
        > = device
            .sub
            .begin(high.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![{ Self::Keys } % 16]>(
            )
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>(
            )
            .to_vrf();
        let low: Slots<Self, Count> = device
            .main
            .begin(weight.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .collect::<
                m![{ Count }, { Self::Groups }, { Self::Keys } / 8],
                m![{ Self::Keys } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Count }, { Self::Groups }, { Self::Keys } / 4],
                m![{ Self::Keys } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::SubF, &rounded)
            .vector_widen_concat::<
                m![{ Count }, { Self::Groups }, { Self::Keys } / 8],
                m![{ Self::Keys } % 8],
            >()
            .vector_final()
            .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
            .commit_trim::<m![{ Self::Keys } % 8]>()
            .commit();
        let mut a = Partial::<Self, Count>::new();
        let mut b = Partial::<Self, Count>::new();
        weighted_sum::<Self, Count, _, _, bf16>(device, &high, &total, value.clone(), a.view_mut());
        weighted_sum::<Self, Count, _, _, bf16>(device, &low, &total, value, b.view_mut());
        device
            .main
            .begin_interleaved::<Summand, _, _, _, _, _>(a.view(), b.view())
            .fetch::<
                m![{ Count }, { Self::Groups }, { Self::Head } / 8, Summand],
                m![{ Self::Head } % 8],
            >()
            .collect::<
                m![{ Count }, { Self::Groups }, { Self::Head } / 8, Summand],
                m![{ Self::Head } % 8],
            >()
            .vector_init()
            .vector_zip::<
                Summand,
                m![{ Count }, { Self::Groups }, { Self::Head } / 8],
                m![{ Count }, { Self::Groups }, { Self::Head } / 4],
                m![{ Self::Head } % 4],
            >(FpBinaryOp::AddF)
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit_view(partial);
    }

    fn fold_count<Count: M, C: M, R: M, P: M, L: M, OutC: M, OutR: M>(
        device: &mut Device,
        carry: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, C>,
        running: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, R>,
        partial: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, P>,
        lse: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, L>,
        out_carry: DmTensorViewMut<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, OutC>,
        out_running: DmTensorViewMut<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, OutR>,
    ) {
        fn to_vrf<G: Partition, Count: M, E: M>(
            device: &mut Device,
            stat: DmTensorView<'_, f32, Chip<G>, G::Cluster, G::Slices, E>,
        ) -> Statistics<G, Count> {
            device
                .sub
                .begin(stat)
                .fetch::<m![{ Count }, { G::Groups }], m![1 # 8]>()
                .collect::<m![{ Count }, { G::Groups }], m![1 # 8]>()
                .to_vrf()
        }
        fn shifted<G: Partition, Count: M, E: M>(
            device: &mut Device,
            statistic: DmTensorView<'_, f32, Chip<G>, G::Cluster, G::Slices, E>,
            top: &Statistics<G, Count>,
        ) -> Local<G, Count> {
            device
                .main
                .begin(statistic)
                .fetch::<m![{ Count }, { G::Groups }], m![1 # 8]>()
                .collect::<m![{ Count }, { G::Groups }], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, top))
                .vector_fp_unary(FpUnaryOp::Exp)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit()
        }
        let share = |device: &mut Device,
                     shifted: &Local<Self, Count>,
                     divisor: &Statistics<Self, Count>|
         -> Statistics<Self, Count> {
            device
                .main
                .begin(shifted.view())
                .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
                .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_div(divisor)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .to_vrf(&mut device.sub)
        };
        let held: Statistics<Self, Count> = to_vrf::<Self, Count, _>(device, running.clone());
        let top: Statistics<Self, Count> = device
            .main
            .begin(lse.clone())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, &held)
            .vector_final()
            .to_vrf(&mut device.sub);
        drop(held);
        let old = shifted::<Self, Count, _>(device, running, &top);
        let new = shifted::<Self, Count, _>(device, lse, &top);
        let new_operand: Statistics<Self, Count> = to_vrf::<Self, Count, _>(device, new.view());
        let total: Local<Self, Count> = device
            .main
            .begin(old.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &new_operand)
            .vector_clip(ClipBinaryOpF32::Max, 1e-6f32)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(new_operand);
        let divisor: Statistics<Self, Count> = to_vrf::<Self, Count, _>(device, total.view());
        let mut terms = Terms::<Self, Count>::new();
        {
            let old_share = share(device, &old, &divisor);
            device
                .main
                .begin(carry)
                .fetch::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                    { Self::Head } % 8
                ]>()
                .collect::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                    { Self::Head } % 8
                ]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![
                        { Count },
                        { Self::Groups },
                        { Self::Head } / 8,
                        { Self::Head } % 8 / 4
                    ],
                    m![{ Self::Head } % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &old_share)
                .vector_widen_concat::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                    { Self::Head } % 8
                ]>()
                .vector_final()
                .commit_trim::<m![{ Self::Head } % 8]>()
                .commit_view(terms.view_mut().tile::<m![Summand], 1, m![
                    { Count },
                    { Self::Groups },
                    { Self::Head } / 8,
                    Summand = 1 #{!} 2,
                    { Self::Head } % 8
                ]>(0));
        }
        {
            let new_share = share(device, &new, &divisor);
            device
                .main
                .begin(partial)
                .fetch::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                    { Self::Head } % 8
                ]>()
                .collect::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                    { Self::Head } % 8
                ]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![
                        { Count },
                        { Self::Groups },
                        { Self::Head } / 8,
                        { Self::Head } % 8 / 4
                    ],
                    m![{ Self::Head } % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &new_share)
                .vector_widen_concat::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                    { Self::Head } % 8
                ]>()
                .vector_final()
                .commit_trim::<m![{ Self::Head } % 8]>()
                .commit_view(terms.view_mut().tile::<m![Summand], 1, m![
                    { Count },
                    { Self::Groups },
                    { Self::Head } / 8,
                    Summand = 1 #{!} 2,
                    { Self::Head } % 8
                ]>(1));
        }
        drop(divisor);
        device
            .main
            .begin(terms.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Head } / 8, Summand], m![
                { Self::Head } % 8
            ]>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Head } / 8, Summand], m![
                { Self::Head } % 8
            ]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![
                    { Count },
                    { Self::Groups },
                    { Self::Head } / 8,
                    Summand,
                    { Self::Head } % 8 / 4
                ],
                m![{ Self::Head } % 4],
            >()
            .vector_intra_slice_reduce::<
                Summand,
                m![{ Count }, { Self::Groups }, { Self::Head } / 8, { Self::Head } % 8 / 4],
                m![{ Self::Head } % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit_view(out_carry);
        device
            .main
            .begin(total.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Log)
            .vector_fp_binary(FpBinaryOp::AddF, &top)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(out_running);
    }

    fn fold(
        device: &mut Device,
        carry: &Partial<Self>,
        running: &Local<Self>,
        partial: &Partial<Self>,
        lse: &Local<Self>,
    ) -> (Partial<Self>, Local<Self>) {
        let shifted =
            |device: &mut Device, statistic: &Local<Self>, top: &Statistics<Self>| -> Local<Self> {
                device
                    .main
                    .begin(statistic.view())
                    .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
                    .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, top))
                    .vector_fp_unary(FpUnaryOp::Exp)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit()
            };
        let share = |device: &mut Device,
                     shifted: &Local<Self>,
                     divisor: &Statistics<Self>|
         -> Statistics<Self> {
            device
                .main
                .begin(shifted.view())
                .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
                .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_div(divisor)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .to_vrf(&mut device.sub)
        };
        let scaled = |device: &mut Device,
                      term: &Partial<Self>,
                      share: &Statistics<Self>,
                      terms: &mut Terms<Self>,
                      at: usize| {
            device
                    .main
                    .begin(term.view())
                    .fetch::<
                        m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                        m![{ Self::Head } % 8],
                    >()
                    .collect::<
                        m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                        m![{ Self::Head } % 8],
                    >()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![
                            { Self::Rows },
                            { Self::Groups },
                            { Self::Head } / 8,
                            { Self::Head } % 8 / 4
                        ],
                        m![{ Self::Head } % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), share)
                    .vector_widen_concat::<
                        m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                        m![{ Self::Head } % 8],
                    >()
                    .vector_final()
                    .commit_trim::<m![{ Self::Head } % 8]>()
                    .commit_view(terms.view_mut().tile::<m![Summand], 1, m![
                        { Self::Rows },
                        { Self::Groups },
                        { Self::Head } / 8,
                        Summand = 1 #{!} 2,
                        { Self::Head } % 8
                    ]>(at));
        };
        let held: Statistics<Self> = operand::<Self, _>(device, running);
        let top: Statistics<Self> = device
            .main
            .begin(lse.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, &held)
            .vector_final()
            .to_vrf(&mut device.sub);
        let old = shifted(device, running, &top);
        let new = shifted(device, lse, &top);
        let new_operand: Statistics<Self> = operand::<Self, _>(device, &new);
        let total: Local<Self> = device
            .main
            .begin(old.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &new_operand)
            .vector_clip(ClipBinaryOpF32::Max, 1e-6f32)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let divisor: Statistics<Self> = operand::<Self, _>(device, &total);
        let mut terms = Terms::<Self>::new();
        let old_share = share(device, &old, &divisor);
        scaled(device, carry, &old_share, &mut terms, 0);
        let new_share = share(device, &new, &divisor);
        scaled(device, partial, &new_share, &mut terms, 1);
        let folded: Partial<Self> = device
            .main
            .begin(terms.view())
            .fetch::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8, Summand],
                m![{ Self::Head } % 8],
            >()
            .collect::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8, Summand],
                m![{ Self::Head } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![
                    { Self::Rows },
                    { Self::Groups },
                    { Self::Head } / 8,
                    Summand,
                    { Self::Head } % 8 / 4
                ],
                m![{ Self::Head } % 4],
            >()
            .vector_intra_slice_reduce::<
                Summand,
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8, { Self::Head } % 8 / 4],
                m![{ Self::Head } % 4],
            >(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                m![{ Self::Head } % 8],
            >()
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit();
        let statistic: Local<Self> = device
            .main
            .begin(total.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Log)
            .vector_fp_binary(FpBinaryOp::AddF, &top)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        (folded, statistic)
    }

    fn attend_online_first<Count: M, Q: M, K: M, B: M>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, Q>,
        key: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, K>,
        value: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, K>,
        bias: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, B>,
    ) -> (Partial<Self, Count>, Local<Self, Count>, Local<Self, Count>) {
        let logits: Slots<Self, Count> = if const { matches!(<Self::Groups as M>::SIZE, 1 | 2 | 4 | 8) }
        {
            qk_logits_fast::<Self, Count, _, _, _>(device, query, key, bias)
        } else {
            qk_logits::<Self, Count, _, _, _, bf16>(device, query, key, bias)
                .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
                .commit_trim::<m![{ Self::Keys } % 8]>()
                .commit()
        };
        let m: Local<Self, Count> = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_intra_slice_reduce::<Self::Key, m![{ Count }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let m_vrf = operand::<Self, Count>(device, &m);
        let weight: Slots<Self, Count> = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_vrf))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![
                { Self::Keys } % 8
            ]>()
            .vector_final()
            .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
            .commit_trim::<m![{ Self::Keys } % 8]>()
            .commit();
        drop(logits);
        drop(m_vrf);
        let l: Local<Self, Count> = device
            .main
            .begin(weight.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_intra_slice_reduce::<Self::Key, m![{ Count }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let o = if const { matches!(<Self::Groups as M>::SIZE, 1 | 2 | 4 | 8) } {
            pv_unnorm::<Self, Count, _>(device, &weight, value)
        } else {
            pv_unnorm_val_trf::<Self, Count, _>(device, &weight, value)
        };
        (o, m, l)
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_online_next<Count: M, Q: M, K: M, B: M>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, Q>,
        key: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, K>,
        value: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, K>,
        bias: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, B>,
        o_acc: Partial<Self, Count>,
        m_acc: Local<Self, Count>,
        l_acc: Local<Self, Count>,
    ) -> (Partial<Self, Count>, Local<Self, Count>, Local<Self, Count>) {
        let logits: Slots<Self, Count> = if const { matches!(<Self::Groups as M>::SIZE, 1 | 2 | 4 | 8) }
        {
            qk_logits_fast::<Self, Count, _, _, _>(device, query, key, bias)
        } else {
            qk_logits::<Self, Count, _, _, _, bf16>(device, query, key, bias)
                .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
                .commit_trim::<m![{ Self::Keys } % 8]>()
                .commit()
        };
        let m_old_vrf = operand::<Self, Count>(device, &m_acc);
        let m_new: Local<Self, Count> = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_intra_slice_reduce::<Self::Key, m![{ Count }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, &m_old_vrf)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(m_old_vrf);
        let m_new_vrf = operand::<Self, Count>(device, &m_new);
        let alpha_vrf: Statistics<Self, Count> = device
            .main
            .begin(m_acc.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_new_vrf))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        drop(m_acc);
        let o_scaled: Partial<Self, Count> = device
            .main
            .begin(o_acc.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![{ Self::Head } % 8]>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![{ Self::Head } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Count }, { Self::Groups }, { Self::Head } / 8, { Self::Head } % 8 / 4],
                m![{ Self::Head } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
            .vector_widen_concat::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit();
        drop(o_acc);
        let l_scaled_vrf: Statistics<Self, Count> = device
            .main
            .begin(l_acc.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        drop(l_acc);
        drop(alpha_vrf);
        let weight: Slots<Self, Count> = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_new_vrf))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![
                { Self::Keys } % 8
            ]>()
            .vector_final()
            .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
            .commit_trim::<m![{ Self::Keys } % 8]>()
            .commit();
        drop(logits);
        drop(m_new_vrf);
        let l_next: Local<Self, Count> = device
            .main
            .begin(weight.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_intra_slice_reduce::<Self::Key, m![{ Count }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &l_scaled_vrf)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(l_scaled_vrf);
        let pv = if const { matches!(<Self::Groups as M>::SIZE, 1 | 2 | 4 | 8) } {
            pv_unnorm::<Self, Count, _>(device, &weight, value)
        } else {
            pv_unnorm_val_trf::<Self, Count, _>(device, &weight, value)
        };
        drop(weight);
        let o_next: Partial<Self, Count> = device
            .main
            .begin_interleaved::<Summand, _, _, _, _, _>(o_scaled.view(), pv.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Head } / 8, Summand], m![
                { Self::Head } % 8
            ]>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Head } / 8, Summand], m![
                { Self::Head } % 8
            ]>()
            .vector_init()
            .vector_zip::<
                Summand,
                m![{ Count }, { Self::Groups }, { Self::Head } / 8],
                m![{ Count }, { Self::Groups }, { Self::Head } / 4],
                m![{ Self::Head } % 4],
            >(FpBinaryOp::AddF)
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit();
        drop(o_scaled);
        drop(pv);
        (o_next, m_new, l_next)
    }

    fn fold_online(
        device: &mut Device,
        (o0, m0, l0): (Partial<Self>, Local<Self>, Local<Self>),
        (o1, m1, l1): (Partial<Self>, Local<Self>, Local<Self>),
    ) -> (Partial<Self>, Local<Self>, Local<Self>) {
        let m0_vrf = operand::<Self, Self::Rows>(device, &m0);
        let m_new: Local<Self> = device
            .main
            .begin(m1.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, &m0_vrf)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(m0_vrf);
        let m_new_vrf = operand::<Self, Self::Rows>(device, &m_new);
        let a0: Statistics<Self> = device
            .main
            .begin(m0.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_new_vrf))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        drop(m0);
        let a1: Statistics<Self> = device
            .main
            .begin(m1.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_new_vrf))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        drop(m1);
        drop(m_new_vrf);
        let l0_s: Local<Self> = device
            .main
            .begin(l0.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &a0)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(l0);
        let l1_vrf: Statistics<Self> = device
            .main
            .begin(l1.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &a1)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        drop(l1);
        let l_new: Local<Self> = device
            .main
            .begin(l0_s.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &l1_vrf)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(l0_s);
        drop(l1_vrf);
        let o0_s: Partial<Self> = device
            .main
            .begin(o0.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8, { Self::Head } % 8 / 4],
                m![{ Self::Head } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &a0)
            .vector_widen_concat::<m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit();
        drop(o0);
        drop(a0);
        let o1_s: Partial<Self> = device
            .main
            .begin(o1.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8, { Self::Head } % 8 / 4],
                m![{ Self::Head } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &a1)
            .vector_widen_concat::<m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit();
        drop(o1);
        drop(a1);
        let o_new: Partial<Self> = device
            .main
            .begin_interleaved::<Summand, _, _, _, _, _>(o0_s.view(), o1_s.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8, Summand], m![
                { Self::Head } % 8
            ]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8, Summand], m![
                { Self::Head } % 8
            ]>()
            .vector_init()
            .vector_zip::<
                Summand,
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 4],
                m![{ Self::Head } % 4],
            >(FpBinaryOp::AddF)
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit();
        (o_new, m_new, l_new)
    }

    fn merge_online(
        device: &mut Device,
        o: Partial<Self>,
        m: Local<Self>,
        l: Local<Self>,
    ) -> Attended<Self> {
        Self::merge_online_count::<Self::Rows>(device, o, m, l)
    }

    fn merge_online_count<Count: M>(
        device: &mut Device,
        o: Partial<Self, Count>,
        m: Local<Self, Count>,
        l: Local<Self, Count>,
    ) -> Attended<Self, Count> {
        let m_global_raw: DmTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Agreed,
            m![{ Count }, { Self::Groups }, 1 # 8],
        > = device
            .main
            .begin(m.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<Self::Agreed, m![{ Count }, { Self::Groups }]>(
                InterSliceReduceOpF32::Max,
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: inter-slice reduce writes identical group maximum to every shard slice.
        let m_global: Local<Self, Count> = unsafe { m_global_raw.reshape() };
        let m_global_vrf = operand::<Self, Count>(device, &m_global);
        drop(m_global);
        let beta_dm: Local<Self, Count> = device
            .main
            .begin(m.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_global_vrf))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(m);
        drop(m_global_vrf);
        let beta_vrf = operand::<Self, Count>(device, &beta_dm);
        let l_global_raw: DmTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Agreed,
            m![{ Count }, { Self::Groups }, 1 # 8],
        > = device
            .main
            .begin(l.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &beta_vrf)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(
                ClipBinaryOpF32::Add,
                const { 1e-6f32 / Self::SHARDS as f32 },
            )
            .vector_inter_slice_reduce::<Self::Agreed, m![{ Count }, { Self::Groups }]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(l);
        drop(beta_vrf);
        // SAFETY: inter-slice reduce writes identical group denominator to every shard slice.
        let l_global: Local<Self, Count> = unsafe { l_global_raw.reshape() };
        let l_global_vrf = operand::<Self, Count>(device, &l_global);
        drop(l_global);
        let share_vrf: Statistics<Self, Count> = device
            .main
            .begin(beta_dm.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_div(&l_global_vrf)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        drop(beta_dm);
        drop(l_global_vrf);
        let merged_raw: DmTensor<
            bf16,
            Chip<Self>,
            Self::Cluster,
            Self::Agreed,
            m![{ Count }, { Self::Groups }, { Self::Head }],
        > = device
            .main
            .begin(o.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Count }, { Self::Groups }, { Self::Head } / 8, { Self::Head } % 8 / 4],
                m![{ Self::Head } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &share_vrf)
            .vector_widen_concat::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .vector_inter_slice_reduce::<
                Self::Agreed,
                m![{ Count }, { Self::Groups }, { Self::Head } / 8],
            >(InterSliceReduceOpF32::Add)
            .vector_final()
            .cast::<bf16, m![{ Self::Head } % 8 # 16]>()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit();
        // SAFETY: every shard slice holds the merged output; `Merged` selects shard 0 (`1 # SHARDS`).
        unsafe { merged_raw.reshape() }
    }

    fn merge_online_bf16<Count: M>(
        device: &mut Device,
        o: PartialBf16<Self, Count>,
        m: Local<Self, Count>,
        l: Local<Self, Count>,
    ) -> Attended<Self, Count> {
        let m_global_raw: DmTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Agreed,
            m![{ Count }, { Self::Groups }, 1 # 8],
        > = device
            .main
            .begin(m.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<Self::Agreed, m![{ Count }, { Self::Groups }]>(
                InterSliceReduceOpF32::Max,
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: inter-slice reduce writes identical group maximum to every shard slice.
        let m_global: Local<Self, Count> = unsafe { m_global_raw.reshape() };
        let m_global_vrf = operand::<Self, Count>(device, &m_global);
        drop(m_global);
        let beta_dm: Local<Self, Count> = device
            .main
            .begin(m.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_global_vrf))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(m);
        drop(m_global_vrf);
        let beta_vrf = operand::<Self, Count>(device, &beta_dm);
        let l_global_raw: DmTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Agreed,
            m![{ Count }, { Self::Groups }, 1 # 8],
        > = device
            .main
            .begin(l.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &beta_vrf)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(
                ClipBinaryOpF32::Add,
                const { 1e-6f32 / Self::SHARDS as f32 },
            )
            .vector_inter_slice_reduce::<Self::Agreed, m![{ Count }, { Self::Groups }]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(l);
        drop(beta_vrf);
        // SAFETY: inter-slice reduce writes identical group denominator to every shard slice.
        let l_global: Local<Self, Count> = unsafe { l_global_raw.reshape() };
        let l_global_vrf = operand::<Self, Count>(device, &l_global);
        drop(l_global);
        let share_vrf: Statistics<Self, Count> = device
            .main
            .begin(beta_dm.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_div(&l_global_vrf)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        drop(beta_dm);
        drop(l_global_vrf);
        let merged_raw: DmTensor<
            bf16,
            Chip<Self>,
            Self::Cluster,
            Self::Agreed,
            m![{ Count }, { Self::Groups }, { Self::Head }],
        > = device
            .main
            .begin(o.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Head } / 16], m![
                { Self::Head } % 16
            ]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Count }, { Self::Groups }, { Self::Head } / 8, { Self::Head } % 8 / 4],
                m![{ Self::Head } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &share_vrf)
            .vector_widen_concat::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .vector_inter_slice_reduce::<
                Self::Agreed,
                m![{ Count }, { Self::Groups }, { Self::Head } / 8],
            >(InterSliceReduceOpF32::Add)
            .vector_final()
            .cast::<bf16, m![{ Self::Head } % 8 # 16]>()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit();
        // SAFETY: every shard slice holds the merged output; `Merged` selects shard 0 (`1 # SHARDS`).
        unsafe { merged_raw.reshape() }
    }

    fn shared_online_first<Count: M, Q: M, B: M>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, Q>,
        key_trf: SharedKeyTrf<Self>,
        val_t: SharedValDm<Self>,
        bias: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, B>,
    ) -> (Partial<Self, Count>, Local<Self, Count>, Local<Self, Count>) {
        let logits = qk_shared_fast::<Self, Count, _, _>(device, query, &key_trf, bias);
        drop(key_trf);
        let val_trf = Self::load_shared_val_trf(device, &val_t);
        drop(val_t);
        let m: Local<Self, Count> = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_intra_slice_reduce::<Self::Key, m![{ Count }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let m_vrf = operand::<Self, Count>(device, &m);
        let weight: Slots<Self, Count> = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_vrf))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![
                { Self::Keys } % 8
            ]>()
            .vector_final()
            .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
            .commit_trim::<m![{ Self::Keys } % 8]>()
            .commit();
        drop(logits);
        drop(m_vrf);
        let l: Local<Self, Count> = device
            .main
            .begin(weight.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_intra_slice_reduce::<Self::Key, m![{ Count }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let o = pv_shared_unnorm::<Self, Count>(device, &weight, &val_trf);
        drop(val_trf);
        drop(weight);
        (o, m, l)
    }

    #[allow(clippy::too_many_arguments)]
    fn shared_online_next<Count: M, Q: M, B: M>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, Q>,
        key_trf: SharedKeyTrf<Self>,
        val_t: SharedValDm<Self>,
        bias: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, B>,
        o_acc: &mut Partial<Self, Count>,
        m_acc: &mut Local<Self, Count>,
        l_acc: &mut Local<Self, Count>,
    ) {
        let logits = qk_shared_fast::<Self, Count, _, _>(device, query, &key_trf, bias);
        drop(key_trf);
        let val_trf = Self::load_shared_val_trf(device, &val_t);
        drop(val_t);
        let m_win: Local<Self, Count> = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_intra_slice_reduce::<Self::Key, m![{ Count }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let m_old_vrf = operand::<Self, Count>(device, m_acc);
        let m_new: Local<Self, Count> = device
            .main
            .begin(m_win.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, &m_old_vrf)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(m_old_vrf);
        drop(m_win);
        let m_new_vrf = operand::<Self, Count>(device, &m_new);
        let alpha_vrf: Statistics<Self, Count> = device
            .main
            .begin(m_acc.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_new_vrf))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        let o_scaled: Partial<Self, Count> = device
            .main
            .begin(o_acc.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![{ Self::Head } % 8]>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![{ Self::Head } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Count }, { Self::Groups }, { Self::Head } / 8, { Self::Head } % 8 / 4],
                m![{ Self::Head } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
            .vector_widen_concat::<m![{ Count }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit();
        let l_scaled: Local<Self, Count> = device
            .main
            .begin(l_acc.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(alpha_vrf);
        let weight: Slots<Self, Count> = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_new_vrf))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![
                { Self::Keys } % 8
            ]>()
            .vector_final()
            .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
            .commit_trim::<m![{ Self::Keys } % 8]>()
            .commit();
        drop(logits);
        drop(m_new_vrf);
        let l_win_vrf: Statistics<Self, Count> = device
            .main
            .begin(weight.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Count }, { Self::Groups }, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_intra_slice_reduce::<Self::Key, m![{ Count }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        let pv = pv_shared_unnorm::<Self, Count>(device, &weight, &val_trf);
        drop(val_trf);
        drop(weight);
        let l_next: Local<Self, Count> = device
            .main
            .begin(l_scaled.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &l_win_vrf)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(l_scaled);
        drop(l_win_vrf);
        let o_next: Partial<Self, Count> = device
            .main
            .begin_interleaved::<Summand, _, _, _, _, _>(o_scaled.view(), pv.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Head } / 8, Summand], m![
                { Self::Head } % 8
            ]>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Head } / 8, Summand], m![
                { Self::Head } % 8
            ]>()
            .vector_init()
            .vector_zip::<
                Summand,
                m![{ Count }, { Self::Groups }, { Self::Head } / 8],
                m![{ Count }, { Self::Groups }, { Self::Head } / 4],
                m![{ Self::Head } % 4],
            >(FpBinaryOp::AddF)
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit();
        drop(o_scaled);
        drop(pv);
        *o_acc = o_next;
        *m_acc = m_new;
        *l_acc = l_next;
    }

    #[allow(clippy::too_many_arguments)]
    fn shared_qstat_first<R8: AxisName, SingleSl: M, K: M, V: M, B: M>(
        device: &mut Device,
        q_trf: &QStatTrf<Self, R8>,
        key_single: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, SingleSl, K>,
        val_single: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, SingleSl, V>,
        bias: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, B>,
        ring_size: usize,
    ) -> (QStatOut<Self, R8>, QStatStat<Self, R8>, QStatPad<Self, R8>) {
        let bias_t: DmTensor<f32, Chip<Self>, Self::Cluster, Self::Slices, m![{ Self::Keys }, R8]> =
            device
                .main
                .begin(bias)
                .fetch::<m![{ Self::Keys } / 8, R8], m![{ Self::Keys } % 8]>()
                .collect::<m![{ Self::Keys } / 8, R8], m![{ Self::Keys } % 8]>()
                .transpose::<m![{ Self::Keys } / 8, R8 / 2, { Self::Keys } % 8], m![R8 % 2 # 8]>()
                .commit_trim::<m![R8 % 2]>()
                .commit();
        let bias_vrf: VrfTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Keys }, R8],
        > = device
            .sub
            .begin(bias_t.view())
            .fetch::<m![{ Self::Keys }], m![R8]>()
            .collect::<m![{ Self::Keys }], m![R8]>()
            .to_vrf();
        drop(bias_t);
        let logits: DmTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Keys }, { Self::Groups }, R8],
        > = device
            .main
            .begin(key_single)
            .fetch::<m![{ Self::Keys }, { Self::Head } / 16], m![{ Self::Head } % 16]>()
            .switch::<Self::Slices, m![{ Self::Keys }, { Self::Head } / 16]>(
                SwitchConfig::CustomBroadcast { ring_size },
            )
            .collect::<m![{ Self::Keys }, { Self::Head } / 16], m![{ Self::Head } % 16]>()
            .contract_outer::<
                m![{ Self::Keys }, { Self::Head } / 32, { Self::Groups }],
                m![{ Self::Head } % 32],
                _,
                _,
                _,
            >(q_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Self::Keys }, { Self::Groups }]>()
            .contract_lane::<m![{ Self::Keys }, { Self::Groups }], m![R8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_scale(const { 1.0f32 / Self::DIVISOR })
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
            .vector_final()
            .commit_trim::<m![R8]>()
            .commit();
        drop(bias_vrf);
        let m: QStatStat<Self, R8> = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Self::Groups }, { Self::Keys }], m![R8]>()
            .collect::<m![{ Self::Groups }, { Self::Keys }], m![R8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Self::Groups }, { Self::Keys }, R8 / 4], m![R8 % 4]>()
            .vector_intra_slice_reduce::<Self::Key, m![{ Self::Groups }, R8 / 4], m![R8 % 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_concat::<m![{ Self::Groups }], m![R8]>()
            .vector_final()
            .commit_trim::<m![R8]>()
            .commit();
        let m_vrf: VrfTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Groups }, R8],
        > = device
            .sub
            .begin(m.view())
            .fetch::<m![{ Self::Groups }], m![R8]>()
            .collect::<m![{ Self::Groups }], m![R8]>()
            .to_vrf();
        let v_bcast: DmTensor<
            bf16,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Keys }, { Self::Head }],
        > = device
            .sub
            .begin(val_single)
            .fetch::<m![{ Self::Keys }, { Self::Head } / 16], m![{ Self::Head } % 16]>()
            .switch::<Self::Slices, m![{ Self::Keys }, { Self::Head } / 16]>(
                SwitchConfig::CustomBroadcast { ring_size },
            )
            .collect::<m![{ Self::Keys }, { Self::Head } / 16], m![{ Self::Head } % 16]>()
            .commit_trim::<m![{ Self::Head } % 16]>()
            .commit();
        let weight_raw: DmTensor<
            bf16,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Keys }, { Self::Groups }, R8],
        > = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Self::Keys }, { Self::Groups }], m![R8]>()
            .collect::<m![{ Self::Keys }, { Self::Groups }], m![R8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_split::<m![{ Self::Keys }, { Self::Groups }, R8 / 4], m![R8 % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_vrf))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![{ Self::Keys }, { Self::Groups }], m![R8]>()
            .vector_final()
            .cast::<bf16, m![R8 # 16]>()
            .commit_trim::<m![R8]>()
            .commit();
        drop(logits);
        drop(m_vrf);
        let weight_t: DmTensor<
            bf16,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Groups }, R8, { Self::Keys }],
        > = device
            .main
            .begin(weight_raw.view())
            .fetch::<m![{ Self::Groups }, { Self::Keys }], m![R8 # 16]>()
            .collect::<m![{ Self::Groups }, { Self::Keys }], m![R8 # 16]>()
            .transpose::<m![{ Self::Groups }, { Self::Keys } / 4, R8], m![
                { Self::Keys } % 4 # 16
            ]>()
            .commit_trim::<m![{ Self::Keys } % 4]>()
            .commit();
        drop(weight_raw);
        let w_trf0: TrfTensor<
            bf16,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![R8],
            m![{ Self::Groups } / 2, { Self::Keys }],
        > = device
            .sub
            .begin(weight_t.view().tile::<m![{ Self::Groups } % 2], 1, m![
                { Self::Groups } / 2,
                { Self::Groups } % 2 = 1 # 2,
                R8,
                { Self::Keys }
            ]>(0))
            .fetch::<m![R8, { Self::Groups } / 2, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .collect::<m![R8, { Self::Groups } / 2, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .to_trf();
        let l: QStatPad<Self, R8> = device
            .main
            .begin(weight_t.view())
            .fetch::<m![{ Self::Groups }, R8, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Self::Groups }, R8, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Self::Groups }, R8, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_intra_slice_reduce::<Self::Key, m![{ Self::Groups }, R8], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let mut o: QStatOut<Self, R8> = DmTensor::new();
        device
            .main
            .begin(v_bcast.view())
            .fetch::<m![{ Self::Head } / 32, { Self::Keys }, { Self::Head } % 32 / 16], m![
                { Self::Head } % 16
            ]>()
            .collect::<m![{ Self::Head } / 32, { Self::Keys }, { Self::Head } % 32 / 16], m![
                { Self::Head } % 16
            ]>()
            .contract_outer::<
                m![{ Self::Head } / 32, { Self::Keys }, { Self::Groups } / 2],
                m![{ Self::Head } % 32],
                _,
                _,
                _,
            >(&w_trf0)
            .contract_packet::<m![{ Self::Head } % 32]>()
            .contract_time::<m![{ Self::Head } / 32, { Self::Groups } / 2]>()
            .contract_lane::<
                m![{ Self::Head } / 32, { Self::Groups } / 2, R8, { Self::Head } % 32 / 8],
                m![{ Self::Head } % 8],
            >(LaneMode::Sequential)
            .cast::<bf16, m![{ Self::Head } % 8 # 16]>()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit_view(o.view_mut().tile::<m![{ Self::Groups } % 2], 1, m![
                { Self::Groups } / 2,
                { Self::Groups } % 2 = 1 #{!} 2,
                R8,
                { Self::Head }
            ]>(0));
        drop(w_trf0);
        let w_trf1: TrfTensor<
            bf16,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![R8],
            m![{ Self::Groups } / 2, { Self::Keys }],
        > = device
            .sub
            .begin(weight_t.view().tile::<m![{ Self::Groups } % 2], 1, m![
                { Self::Groups } / 2,
                { Self::Groups } % 2 = 1 # 2,
                R8,
                { Self::Keys }
            ]>(1))
            .fetch::<m![R8, { Self::Groups } / 2, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .collect::<m![R8, { Self::Groups } / 2, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .to_trf();
        drop(weight_t);
        device
            .main
            .begin(v_bcast.view())
            .fetch::<m![{ Self::Head } / 32, { Self::Keys }, { Self::Head } % 32 / 16], m![
                { Self::Head } % 16
            ]>()
            .collect::<m![{ Self::Head } / 32, { Self::Keys }, { Self::Head } % 32 / 16], m![
                { Self::Head } % 16
            ]>()
            .contract_outer::<
                m![{ Self::Head } / 32, { Self::Keys }, { Self::Groups } / 2],
                m![{ Self::Head } % 32],
                _,
                _,
                _,
            >(&w_trf1)
            .contract_packet::<m![{ Self::Head } % 32]>()
            .contract_time::<m![{ Self::Head } / 32, { Self::Groups } / 2]>()
            .contract_lane::<
                m![{ Self::Head } / 32, { Self::Groups } / 2, R8, { Self::Head } % 32 / 8],
                m![{ Self::Head } % 8],
            >(LaneMode::Sequential)
            .cast::<bf16, m![{ Self::Head } % 8 # 16]>()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit_view(o.view_mut().tile::<m![{ Self::Groups } % 2], 1, m![
                { Self::Groups } / 2,
                { Self::Groups } % 2 = 1 #{!} 2,
                R8,
                { Self::Head }
            ]>(1));
        drop(w_trf1);
        drop(v_bcast);
        (o, m, l)
    }

    #[allow(clippy::too_many_arguments)]
    fn shared_qstat_next<R8: AxisName, SingleSl: M, K: M, V: M, B: M>(
        device: &mut Device,
        q_trf: &QStatTrf<Self, R8>,
        key_single: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, SingleSl, K>,
        val_single: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, SingleSl, V>,
        bias: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, B>,
        ring_size: usize,
        o_acc: &mut QStatOut<Self, R8>,
        m_acc: &mut QStatStat<Self, R8>,
        l_acc: &mut QStatPad<Self, R8>,
    ) where
        Self::Groups: Count,
    {
        let bias_t: DmTensor<f32, Chip<Self>, Self::Cluster, Self::Slices, m![{ Self::Keys }, R8]> =
            device
                .main
                .begin(bias)
                .fetch::<m![{ Self::Keys } / 8, R8], m![{ Self::Keys } % 8]>()
                .collect::<m![{ Self::Keys } / 8, R8], m![{ Self::Keys } % 8]>()
                .transpose::<m![{ Self::Keys } / 8, R8 / 2, { Self::Keys } % 8], m![R8 % 2 # 8]>()
                .commit_trim::<m![R8 % 2]>()
                .commit();
        let bias_vrf: VrfTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Keys }, R8],
        > = device
            .sub
            .begin(bias_t.view())
            .fetch::<m![{ Self::Keys }], m![R8]>()
            .collect::<m![{ Self::Keys }], m![R8]>()
            .to_vrf();
        drop(bias_t);
        let logits: DmTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Keys }, { Self::Groups }, R8],
        > = device
            .main
            .begin(key_single)
            .fetch::<m![{ Self::Keys }, { Self::Head } / 16], m![{ Self::Head } % 16]>()
            .switch::<Self::Slices, m![{ Self::Keys }, { Self::Head } / 16]>(
                SwitchConfig::CustomBroadcast { ring_size },
            )
            .collect::<m![{ Self::Keys }, { Self::Head } / 16], m![{ Self::Head } % 16]>()
            .contract_outer::<
                m![{ Self::Keys }, { Self::Head } / 32, { Self::Groups }],
                m![{ Self::Head } % 32],
                _,
                _,
                _,
            >(q_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Self::Keys }, { Self::Groups }]>()
            .contract_lane::<m![{ Self::Keys }, { Self::Groups }], m![R8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_scale(const { 1.0f32 / Self::DIVISOR })
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
            .vector_final()
            .commit_trim::<m![R8]>()
            .commit();
        drop(bias_vrf);
        let m_old_vrf: VrfTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Groups }, R8],
        > = device
            .sub
            .begin(m_acc.view())
            .fetch::<m![{ Self::Groups }], m![R8]>()
            .collect::<m![{ Self::Groups }], m![R8]>()
            .to_vrf();
        let m_new: QStatStat<Self, R8> = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Self::Groups }, { Self::Keys }], m![R8]>()
            .collect::<m![{ Self::Groups }, { Self::Keys }], m![R8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Self::Groups }, { Self::Keys }, R8 / 4], m![R8 % 4]>()
            .vector_intra_slice_reduce::<Self::Key, m![{ Self::Groups }, R8 / 4], m![R8 % 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_concat::<m![{ Self::Groups }], m![R8]>()
            .vector_clip(ClipBinaryOpF32::Max, &m_old_vrf)
            .vector_final()
            .commit_trim::<m![R8]>()
            .commit();
        drop(m_old_vrf);
        let m_new_vrf: VrfTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Groups }, R8],
        > = device
            .sub
            .begin(m_new.view())
            .fetch::<m![{ Self::Groups }], m![R8]>()
            .collect::<m![{ Self::Groups }], m![R8]>()
            .to_vrf();
        let alpha_dm: QStatPad<Self, R8> = device
            .main
            .begin(m_acc.view())
            .fetch::<m![{ Self::Groups }], m![R8]>()
            .collect::<m![{ Self::Groups }], m![R8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_split::<m![{ Self::Groups }, R8 / 4], m![R8 % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_new_vrf))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![{ Self::Groups }, 1], m![R8]>()
            .vector_final()
            .transpose::<m![{ Self::Groups }, R8], m![1 # 8]>()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let weight_raw: DmTensor<
            bf16,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Keys }, { Self::Groups }, R8],
        > = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Self::Keys }, { Self::Groups }], m![R8]>()
            .collect::<m![{ Self::Keys }, { Self::Groups }], m![R8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_split::<m![{ Self::Keys }, { Self::Groups }, R8 / 4], m![R8 % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &m_new_vrf))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![{ Self::Keys }, { Self::Groups }], m![R8]>()
            .vector_final()
            .cast::<bf16, m![R8 # 16]>()
            .commit_trim::<m![R8]>()
            .commit();
        drop(logits);
        drop(m_new_vrf);
        let alpha_vrf: VrfTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Groups }, R8, 1 # 8],
        > = device
            .sub
            .begin(alpha_dm.view())
            .fetch::<m![{ Self::Groups }, R8], m![1 # 8]>()
            .collect::<m![{ Self::Groups }, R8], m![1 # 8]>()
            .to_vrf();
        drop(alpha_dm);
        let v_bcast: DmTensor<
            bf16,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Keys }, { Self::Head }],
        > = device
            .sub
            .begin(val_single)
            .fetch::<m![{ Self::Keys }, { Self::Head } / 16], m![{ Self::Head } % 16]>()
            .switch::<Self::Slices, m![{ Self::Keys }, { Self::Head } / 16]>(
                SwitchConfig::CustomBroadcast { ring_size },
            )
            .collect::<m![{ Self::Keys }, { Self::Head } / 16], m![{ Self::Head } % 16]>()
            .commit_trim::<m![{ Self::Head } % 16]>()
            .commit();
        let weight_t: DmTensor<
            bf16,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Groups }, R8, { Self::Keys }],
        > = device
            .main
            .begin(weight_raw.view())
            .fetch::<m![{ Self::Groups }, { Self::Keys }], m![R8 # 16]>()
            .collect::<m![{ Self::Groups }, { Self::Keys }], m![R8 # 16]>()
            .transpose::<m![{ Self::Groups }, { Self::Keys } / 4, R8], m![
                { Self::Keys } % 4 # 16
            ]>()
            .commit_trim::<m![{ Self::Keys } % 4]>()
            .commit();
        drop(weight_raw);
        let l_win: QStatPad<Self, R8> = device
            .main
            .begin(weight_t.view())
            .fetch::<m![{ Self::Groups }, R8, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Self::Groups }, R8, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Self::Groups }, R8, { Self::Keys } / 4], m![
                { Self::Keys } % 4
            ]>()
            .vector_intra_slice_reduce::<Self::Key, m![{ Self::Groups }, R8], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let w_trf0: TrfTensor<
            bf16,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![R8],
            m![{ Self::Groups } / 2, { Self::Keys }],
        > = device
            .sub
            .begin(weight_t.view().tile::<m![{ Self::Groups } % 2], 1, m![
                { Self::Groups } / 2,
                { Self::Groups } % 2 = 1 # 2,
                R8,
                { Self::Keys }
            ]>(0))
            .fetch::<m![R8, { Self::Groups } / 2, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .collect::<m![R8, { Self::Groups } / 2, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .to_trf();
        let o_scaled: QStatOut<Self, R8> = device
            .main
            .begin(o_acc.view())
            .fetch::<m![{ Self::Groups }, R8, { Self::Head } / 16], m![{ Self::Head } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Self::Groups }, R8, { Self::Head } / 8], m![{ Self::Head } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Self::Groups }, R8, { Self::Head } / 8, { Self::Head } % 8 / 4],
                m![{ Self::Head } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
            .vector_widen_concat::<m![{ Self::Groups }, R8, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>()
            .vector_final()
            .cast::<bf16, m![{ Self::Head } % 8 # 16]>()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit();
        let l_scaled: QStatPad<Self, R8> = device
            .main
            .begin(l_acc.view())
            .fetch::<m![{ Self::Groups }, R8], m![1 # 8]>()
            .collect::<m![{ Self::Groups }, R8], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(alpha_vrf);
        let mut pv: QStatOut<Self, R8> = DmTensor::new();
        device
            .main
            .begin(v_bcast.view())
            .fetch::<m![{ Self::Head } / 32, { Self::Keys }, { Self::Head } % 32 / 16], m![
                { Self::Head } % 16
            ]>()
            .collect::<m![{ Self::Head } / 32, { Self::Keys }, { Self::Head } % 32 / 16], m![
                { Self::Head } % 16
            ]>()
            .contract_outer::<
                m![{ Self::Head } / 32, { Self::Keys }, { Self::Groups } / 2],
                m![{ Self::Head } % 32],
                _,
                _,
                _,
            >(&w_trf0)
            .contract_packet::<m![{ Self::Head } % 32]>()
            .contract_time::<m![{ Self::Head } / 32, { Self::Groups } / 2]>()
            .contract_lane::<
                m![{ Self::Head } / 32, { Self::Groups } / 2, R8, { Self::Head } % 32 / 8],
                m![{ Self::Head } % 8],
            >(LaneMode::Sequential)
            .cast::<bf16, m![{ Self::Head } % 8 # 16]>()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit_view(pv.view_mut().tile::<m![{ Self::Groups } % 2], 1, m![
                { Self::Groups } / 2,
                { Self::Groups } % 2 = 1 #{!} 2,
                R8,
                { Self::Head }
            ]>(0));
        drop(w_trf0);
        let w_trf1: TrfTensor<
            bf16,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![R8],
            m![{ Self::Groups } / 2, { Self::Keys }],
        > = device
            .sub
            .begin(weight_t.view().tile::<m![{ Self::Groups } % 2], 1, m![
                { Self::Groups } / 2,
                { Self::Groups } % 2 = 1 # 2,
                R8,
                { Self::Keys }
            ]>(1))
            .fetch::<m![R8, { Self::Groups } / 2, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .collect::<m![R8, { Self::Groups } / 2, { Self::Keys } / 16], m![{ Self::Keys } % 16]>()
            .to_trf();
        drop(weight_t);
        device
            .main
            .begin(v_bcast.view())
            .fetch::<m![{ Self::Head } / 32, { Self::Keys }, { Self::Head } % 32 / 16], m![
                { Self::Head } % 16
            ]>()
            .collect::<m![{ Self::Head } / 32, { Self::Keys }, { Self::Head } % 32 / 16], m![
                { Self::Head } % 16
            ]>()
            .contract_outer::<
                m![{ Self::Head } / 32, { Self::Keys }, { Self::Groups } / 2],
                m![{ Self::Head } % 32],
                _,
                _,
                _,
            >(&w_trf1)
            .contract_packet::<m![{ Self::Head } % 32]>()
            .contract_time::<m![{ Self::Head } / 32, { Self::Groups } / 2]>()
            .contract_lane::<
                m![{ Self::Head } / 32, { Self::Groups } / 2, R8, { Self::Head } % 32 / 8],
                m![{ Self::Head } % 8],
            >(LaneMode::Sequential)
            .cast::<bf16, m![{ Self::Head } % 8 # 16]>()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit_view(pv.view_mut().tile::<m![{ Self::Groups } % 2], 1, m![
                { Self::Groups } / 2,
                { Self::Groups } % 2 = 1 #{!} 2,
                R8,
                { Self::Head }
            ]>(1));
        drop(w_trf1);
        drop(v_bcast);
        let l_win_vrf: VrfTensor<
            f32,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Groups }, R8, 1 # 8],
        > = device
            .sub
            .begin(l_win.view())
            .fetch::<m![{ Self::Groups }, R8], m![1 # 8]>()
            .collect::<m![{ Self::Groups }, R8], m![1 # 8]>()
            .to_vrf();
        drop(l_win);
        device
            .main
            .begin(l_scaled.view())
            .fetch::<m![{ Self::Groups }, R8], m![1 # 8]>()
            .collect::<m![{ Self::Groups }, R8], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &l_win_vrf)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(l_acc.view_mut());
        drop(l_scaled);
        drop(l_win_vrf);
        device
            .main
            .begin_interleaved::<Summand, _, _, _, _, _>(o_scaled.view(), pv.view())
            .fetch::<m![
                { Self::Groups },
                R8,
                { Self::Head } / 64,
                Summand,
                { Self::Head } % 64 / 16
            ], m![{ Self::Head } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![
                { Self::Groups },
                R8,
                { Self::Head } / 64,
                Summand,
                { Self::Head } % 64 / 8
            ], m![{ Self::Head } % 8]>()
            .vector_init()
            .vector_zip::<
                Summand,
                m![{ Self::Groups }, R8, { Self::Head } / 8],
                m![{ Self::Groups }, R8, { Self::Head } / 4],
                m![{ Self::Head } % 4],
            >(FpBinaryOp::AddF)
            .vector_final()
            .cast::<bf16, m![{ Self::Head } % 8 # 16]>()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit_view(o_acc.view_mut());
        drop(o_scaled);
        drop(pv);
        *m_acc = m_new;
    }

    fn weighted_sum_fold_shared<W: M>(
        device: &mut Device,
        weight: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, W>,
        sum: &Local<Self>,
        lse: &Local<Self>,
        val_trf: &SharedValTrf<Self>,
        carry: &Partial<Self>,
        running: &Local<Self>,
    ) -> (Partial<Self>, Local<Self>) {
        let shifted =
            |device: &mut Device, statistic: &Local<Self>, top: &Statistics<Self>| -> Local<Self> {
                device
                    .main
                    .begin(statistic.view())
                    .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
                    .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, top))
                    .vector_fp_unary(FpUnaryOp::Exp)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit()
            };
        let share = |device: &mut Device,
                     shifted: &Local<Self>,
                     divisor: &Statistics<Self>|
         -> Statistics<Self> {
            device
                .main
                .begin(shifted.view())
                .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
                .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_div(divisor)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .to_vrf(&mut device.sub)
        };
        let held: Statistics<Self> = operand::<Self, _>(device, running);
        let top: Statistics<Self> = device
            .main
            .begin(lse.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, &held)
            .vector_final()
            .to_vrf(&mut device.sub);
        let old = shifted(device, running, &top);
        let new = shifted(device, lse, &top);
        let new_operand: Statistics<Self> = operand::<Self, _>(device, &new);
        let total: Local<Self> = device
            .main
            .begin(old.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &new_operand)
            .vector_clip(ClipBinaryOpF32::Max, 1e-6f32)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let divisor: Statistics<Self> = operand::<Self, _>(device, &total);
        let statistic: Local<Self> = device
            .main
            .begin(total.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Log)
            .vector_fp_binary(FpBinaryOp::AddF, &top)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(top);
        let mut terms = Terms::<Self>::new();
        let old_share = share(device, &old, &divisor);
        let sum_vrf: Statistics<Self> = operand::<Self, _>(device, sum);
        device
            .main
            .begin(carry.view())
            .fetch::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                m![{ Self::Head } % 8],
            >()
            .collect::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                m![{ Self::Head } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![
                    { Self::Rows },
                    { Self::Groups },
                    { Self::Head } / 8,
                    { Self::Head } % 8 / 4
                ],
                m![{ Self::Head } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &old_share)
            .vector_widen_concat::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                m![{ Self::Head } % 8],
            >()
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit_view(terms.view_mut().tile::<m![Summand], 1, m![
                { Self::Rows },
                { Self::Groups },
                { Self::Head } / 8,
                Summand = 1 #{!} 2,
                { Self::Head } % 8
            ]>(0));
        let new_share = share(device, &new, &divisor);
        device
            .main
            .begin(weight)
            .fetch::<m![{ Self::Rows }, { Self::Groups }, { Self::Keys } / 16], m![
                { Self::Keys } % 16
            ]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }, { Self::Keys } / 16], m![
                { Self::Keys } % 16
            ]>()
            .contract_outer::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Keys } / 16, { Self::Head } / 8],
                m![{ Self::Keys } % 16],
                _,
                _,
                _,
            >(val_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8]>()
            .contract_lane::<m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![
                    { Self::Rows },
                    { Self::Groups },
                    { Self::Head } / 8,
                    { Self::Head } % 8 / 4
                ],
                m![{ Self::Head } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &new_share)
            .vector_fp_div(&sum_vrf)
            .vector_widen_concat::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                m![{ Self::Head } % 8],
            >()
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit_view(terms.view_mut().tile::<m![Summand], 1, m![
                { Self::Rows },
                { Self::Groups },
                { Self::Head } / 8,
                Summand = 1 #{!} 2,
                { Self::Head } % 8
            ]>(1));
        let folded: Partial<Self> = device
            .main
            .begin(terms.view())
            .fetch::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8, Summand],
                m![{ Self::Head } % 8],
            >()
            .collect::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8, Summand],
                m![{ Self::Head } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![
                    { Self::Rows },
                    { Self::Groups },
                    { Self::Head } / 8,
                    Summand,
                    { Self::Head } % 8 / 4
                ],
                m![{ Self::Head } % 4],
            >()
            .vector_intra_slice_reduce::<
                Summand,
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8, { Self::Head } % 8 / 4],
                m![{ Self::Head } % 4],
            >(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                m![{ Self::Head } % 8],
            >()
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit();
        (folded, statistic)
    }

    fn attend_fold<Q: M, K: M, B: M, Kv: KvScalar>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, Q>,
        key: DmTensorView<'_, Kv, Chip<Self>, Self::Cluster, Self::Slices, K>,
        value: DmTensorView<'_, Kv, Chip<Self>, Self::Cluster, Self::Slices, K>,
        bias: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, B>,
        carry: &Partial<Self>,
        running: &Local<Self>,
    ) -> (Partial<Self>, Local<Self>) {
        let logits: Slots<Self, Self::Rows> =
            qk_logits::<Self, Self::Rows, _, _, _, Kv>(device, query, key, bias)
                .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
                .commit_trim::<m![{ Self::Keys } % 8]>()
                .commit();
        let mut lse = Local::<Self>::new();
        let weight = softmax_weights_and_lse::<Self, Self::Rows, bf16, _, 16>(
            device,
            &logits,
            lse.view_mut(),
        );
        let val_t = Kv::transpose_val::<Self, Self::Rows, K>(device, value);
        let val_trf: TrfTensor<
            bf16,
            Chip<Self>,
            Self::Cluster,
            Self::Slices,
            m![{ Self::Head } % 8],
            m![{ Self::Rows }, { Self::Head } / 8, { Self::Keys }],
        > = device
            .sub
            .begin(val_t.view())
            .fetch::<m![
                { Self::Head } % 8,
                { Self::Rows },
                { Self::Head } / 8,
                { Self::Keys } / 16
            ], m![{ Self::Keys } % 16]>()
            .collect::<m![
                { Self::Head } % 8,
                { Self::Rows },
                { Self::Head } / 8,
                { Self::Keys } / 16
            ], m![{ Self::Keys } % 16]>()
            .to_trf();
        drop(val_t);
        let shifted =
            |device: &mut Device, statistic: &Local<Self>, top: &Statistics<Self>| -> Local<Self> {
                device
                    .main
                    .begin(statistic.view())
                    .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
                    .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, top))
                    .vector_fp_unary(FpUnaryOp::Exp)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit()
            };
        let share = |device: &mut Device,
                     shifted: &Local<Self>,
                     divisor: &Statistics<Self>|
         -> Statistics<Self> {
            device
                .main
                .begin(shifted.view())
                .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
                .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_div(divisor)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .to_vrf(&mut device.sub)
        };
        let held: Statistics<Self> = operand::<Self, _>(device, running);
        let top: Statistics<Self> = device
            .main
            .begin(lse.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, &held)
            .vector_final()
            .to_vrf(&mut device.sub);
        let old = shifted(device, running, &top);
        let new = shifted(device, &lse, &top);
        let new_operand: Statistics<Self> = operand::<Self, _>(device, &new);
        let total: Local<Self> = device
            .main
            .begin(old.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, &new_operand)
            .vector_clip(ClipBinaryOpF32::Max, 1e-6f32)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let divisor: Statistics<Self> = operand::<Self, _>(device, &total);
        let statistic: Local<Self> = device
            .main
            .begin(total.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Log)
            .vector_fp_binary(FpBinaryOp::AddF, &top)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(top);
        let mut terms = Terms::<Self>::new();
        let old_share = share(device, &old, &divisor);
        device
            .main
            .begin(carry.view())
            .fetch::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                m![{ Self::Head } % 8],
            >()
            .collect::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                m![{ Self::Head } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![
                    { Self::Rows },
                    { Self::Groups },
                    { Self::Head } / 8,
                    { Self::Head } % 8 / 4
                ],
                m![{ Self::Head } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &old_share)
            .vector_widen_concat::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                m![{ Self::Head } % 8],
            >()
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit_view(terms.view_mut().tile::<m![Summand], 1, m![
                { Self::Rows },
                { Self::Groups },
                { Self::Head } / 8,
                Summand = 1 #{!} 2,
                { Self::Head } % 8
            ]>(0));
        drop(old_share);
        let sum_vrf: Statistics<Self> = device
            .main
            .begin(weight.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }, { Self::Keys } / 16], m![
                { Self::Keys } % 16
            ]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Self::Rows }, { Self::Groups }, { Self::Keys } / 8], m![
                { Self::Keys } % 8
            ]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Keys } / 4],
                m![{ Self::Keys } % 4],
            >()
            .vector_intra_slice_reduce::<Self::Key, m![{ Self::Rows }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, 1e-6f32)
            .vector_final()
            .to_vrf(&mut device.sub);
        let new_share = share(device, &new, &divisor);
        device
            .main
            .begin(weight.view())
            .fetch::<m![{ Self::Rows }, { Self::Groups }, { Self::Keys } / 16], m![
                { Self::Keys } % 16
            ]>()
            .collect::<m![{ Self::Rows }, { Self::Groups }, { Self::Keys } / 16], m![
                { Self::Keys } % 16
            ]>()
            .contract_outer::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Keys } / 16, { Self::Head } / 8],
                m![{ Self::Keys } % 16],
                _,
                _,
                _,
            >(&val_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8]>()
            .contract_lane::<m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8], m![
                { Self::Head } % 8
            ]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![
                    { Self::Rows },
                    { Self::Groups },
                    { Self::Head } / 8,
                    { Self::Head } % 8 / 4
                ],
                m![{ Self::Head } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &new_share)
            .vector_fp_div(&sum_vrf)
            .vector_widen_concat::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                m![{ Self::Head } % 8],
            >()
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit_view(terms.view_mut().tile::<m![Summand], 1, m![
                { Self::Rows },
                { Self::Groups },
                { Self::Head } / 8,
                Summand = 1 #{!} 2,
                { Self::Head } % 8
            ]>(1));
        let folded: Partial<Self> = device
            .main
            .begin(terms.view())
            .fetch::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8, Summand],
                m![{ Self::Head } % 8],
            >()
            .collect::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8, Summand],
                m![{ Self::Head } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![
                    { Self::Rows },
                    { Self::Groups },
                    { Self::Head } / 8,
                    Summand,
                    { Self::Head } % 8 / 4
                ],
                m![{ Self::Head } % 4],
            >()
            .vector_intra_slice_reduce::<
                Summand,
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8, { Self::Head } % 8 / 4],
                m![{ Self::Head } % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<
                m![{ Self::Rows }, { Self::Groups }, { Self::Head } / 8],
                m![{ Self::Head } % 8],
            >()
            .vector_final()
            .commit_trim::<m![{ Self::Head } % 8]>()
            .commit();
        (folded, statistic)
    }
}

trait SlotScalar: MaterializableScalar + FetchCast<f32> {
    fn commit_weights<G: Partition, Count: M>(
        vector: VectorFinalTensor<
            '_,
            { Tu::Main },
            f32,
            Chip<G>,
            G::Cluster,
            G::Slices,
            m![{ Count }, { G::Groups }, { G::Keys } / 8],
            m![{ G::Keys } % 8],
        >,
    ) -> Slots<G, Count, Self>;
}

impl SlotScalar for bf16 {
    fn commit_weights<G: Partition, Count: M>(
        vector: VectorFinalTensor<
            '_,
            { Tu::Main },
            f32,
            Chip<G>,
            G::Cluster,
            G::Slices,
            m![{ Count }, { G::Groups }, { G::Keys } / 8],
            m![{ G::Keys } % 8],
        >,
    ) -> Slots<G, Count, Self> {
        vector
            .cast::<bf16, m![{ G::Keys } % 8 # 16]>()
            .commit_trim::<m![{ G::Keys } % 8]>()
            .commit()
    }
}

impl SlotScalar for f32 {
    fn commit_weights<G: Partition, Count: M>(
        vector: VectorFinalTensor<
            '_,
            { Tu::Main },
            f32,
            Chip<G>,
            G::Cluster,
            G::Slices,
            m![{ Count }, { G::Groups }, { G::Keys } / 8],
            m![{ G::Keys } % 8],
        >,
    ) -> Slots<G, Count, Self> {
        vector.commit_trim::<m![{ G::Keys } % 8]>().commit()
    }
}

const PRESENT: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

fn qk_logits<'a, G: Partition, Count: M, Q: M, K: M, B: M, Kv: KvScalar>(
    device: &'a mut Device,
    query: DmTensorView<'a, bf16, Chip<G>, G::Cluster, G::Slices, Q>,
    chunk: DmTensorView<'_, Kv, Chip<G>, G::Cluster, G::Slices, K>,
    bias: DmTensorView<'_, f32, Chip<G>, G::Cluster, G::Slices, B>,
) -> VectorFinalTensor<
    'a,
    { Tu::Main },
    f32,
    Chip<G>,
    G::Cluster,
    G::Slices,
    m![{ Count }, { G::Groups }, { G::Keys } / 8],
    m![{ G::Keys } % 8],
> {
    let mask: Mask<G, Count> = device
        .main
        .begin(bias.clone())
        .fetch::<m![{ Count }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .collect::<m![{ Count }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0.0f32),
            Cmp::Equal(0.0f32),
            Cmp::Equal(0.0f32),
            Cmp::Equal(0.0f32),
        ]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0.0f32)
        .vector_logic(
            LogicBinaryOpF32::BitOr,
            Branched::imm(
                TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]),
                f32::from_bits(u32::MAX),
            ),
        )
        .vector_final()
        .to_vrf(&mut device.sub);
    let bias: Mask<G, Count> = device
        .main
        .begin(bias.clone())
        .fetch::<m![{ Count }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .collect::<m![{ Count }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0.0f32); 4]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0.0f32)
        .vector_logic(
            LogicBinaryOpF32::BitOr,
            Branched::imm(
                TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]),
                f32::NEG_INFINITY,
            ),
        )
        .vector_final()
        .to_vrf(&mut device.sub);
    let key = Kv::load_key_trf::<G, Count, K>(device, chunk);
    device
        .main
        .begin(query)
        .fetch::<m![{ Count }, { G::Groups }, { G::Head } / 16], m![{ G::Head } % 16]>()
        .collect::<m![{ Count }, { G::Groups }, { G::Head } / 16], m![{ G::Head } % 16]>()
        .contract_outer::<
            m![{ Count }, { G::Groups }, { G::Head } / 32, { G::Keys } / 8],
            m![{ G::Head } % 32],
            _,
            _,
            _,
        >(
            &key,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![{ Count }, { G::Groups }, { G::Keys } / 8]>()
        .contract_lane::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, &mask)
        .vector_narrow_split::<
            m![{ Count }, { G::Groups }, { G::Keys } / 8, { G::Keys } % 8 / 4],
            m![{ G::Keys } % 4],
        >(
        )
        .vector_fp_div(G::DIVISOR)
        .vector_widen_concat::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, &bias)
        .vector_final()
}

fn weighted_sum<G: Partition, Count: M, K: M, P: M, Kv: KvScalar>(
    device: &mut Device,
    weight: &Slots<G, Count>,
    total: &Statistics<G, Count>,
    chunk: DmTensorView<'_, Kv, Chip<G>, G::Cluster, G::Slices, K>,
    output: DmTensorViewMut<'_, f32, Chip<G>, G::Cluster, G::Slices, P>,
) {
    let value = Kv::transpose_val::<G, Count, K>(device, chunk);
    let value: TrfTensor<
        bf16,
        Chip<G>,
        G::Cluster,
        G::Slices,
        m![{ G::Head } % 8],
        m![{ Count }, { G::Head } / 8, { G::Keys }],
    > = device
        .sub
        .begin(value.view())
        .fetch::<m![
            { G::Head } % 8,
            { Count },
            { G::Head } / 8,
            { G::Keys } / 16
        ], m![{ G::Keys } % 16]>()
        .collect::<m![
            { G::Head } % 8,
            { Count },
            { G::Head } / 8,
            { G::Keys } / 16
        ], m![{ G::Keys } % 16]>()
        .to_trf();
    device
        .main
        .begin(weight.view())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / 16], m![{ G::Keys } % 16]>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 16], m![{ G::Keys } % 16]>()
        .contract_outer::<
            m![{ Count }, { G::Groups }, { G::Keys } / 16, { G::Head } / 8],
            m![{ G::Keys } % 16],
            _,
            _,
            _,
        >(
            &value,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![{ Count }, { G::Groups }, { G::Head } / 8]>()
        .contract_lane::<m![{ Count }, { G::Groups }, { G::Head } / 8], m![{ G::Head } % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Count }, { G::Groups }, { G::Head } / 8, { G::Head } % 8 / 4],
            m![{ G::Head } % 4],
        >()
        .vector_fp_div(total)
        .vector_widen_concat::<m![{ Count }, { G::Groups }, { G::Head } / 8], m![{ G::Head } % 8]>()
        .vector_final()
        .commit_trim::<m![{ G::Head } % 8]>()
        .commit_view(output);
}

fn softmax_slots<G: Partition, Count: M, D: SlotScalar, L: M, const PACK: usize>(
    device: &mut Device,
    logits: &Slots<G, Count, D>,
    lse: DmTensorViewMut<'_, f32, Chip<G>, G::Cluster, G::Slices, L>,
) -> (Slots<G, Count, D>, Statistics<G, Count>) {
    let max: Statistics<G, Count> = device
        .main
        .begin(logits.view())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / { PACK }], m![{ G::Keys } % { PACK }]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Count }, { G::Groups }, { G::Keys } / 4], m![{ G::Keys } % 4]>()
        .vector_intra_slice_reduce::<G::Key, m![{ Count }, { G::Groups }], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    let weight = D::commit_weights::<G, Count>(
        device
            .main
            .begin(logits.view())
            .fetch::<
                m![{ Count }, { G::Groups }, { G::Keys } / { PACK }],
                m![{ G::Keys } % { PACK }],
            >()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_split::<
                m![{ Count }, { G::Groups }, { G::Keys } / 4],
                m![{ G::Keys } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &max))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<
                m![{ Count }, { G::Groups }, { G::Keys } / 8],
                m![{ G::Keys } % 8],
            >()
            .vector_final(),
    );
    let sum: Local<G, Count> = device
        .main
        .begin(weight.view())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / { PACK }], m![{ G::Keys } % { PACK }]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Count }, { G::Groups }, { G::Keys } / 4], m![{ G::Keys } % 4]>()
        .vector_intra_slice_reduce::<G::Key, m![{ Count }, { G::Groups }], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 1e-6f32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let total = operand::<G, Count>(device, &sum);
    device
        .main
        .begin(sum.view())
        .fetch::<m![{ Count }, { G::Groups }], m![1 # 8]>()
        .collect::<m![{ Count }, { G::Groups }], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Log)
        .vector_fp_binary(FpBinaryOp::AddF, &max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit_view(lse);
    (weight, total)
}

fn qk_logits_with_trf<'a, G: Partition, Count: M, Q: M, B: M>(
    device: &'a mut Device,
    query: DmTensorView<'a, bf16, Chip<G>, G::Cluster, G::Slices, Q>,
    key: &SharedKeyTrf<G>,
    bias: DmTensorView<'_, f32, Chip<G>, G::Cluster, G::Slices, B>,
) -> VectorFinalTensor<
    'a,
    { Tu::Main },
    f32,
    Chip<G>,
    G::Cluster,
    G::Slices,
    m![{ Count }, { G::Groups }, { G::Keys } / 8],
    m![{ G::Keys } % 8],
> {
    let mask: Mask<G, Count> = device
        .main
        .begin(bias.clone())
        .fetch::<m![{ Count }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .collect::<m![{ Count }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0.0f32),
            Cmp::Equal(0.0f32),
            Cmp::Equal(0.0f32),
            Cmp::Equal(0.0f32),
        ]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0.0f32)
        .vector_logic(
            LogicBinaryOpF32::BitOr,
            Branched::imm(
                TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]),
                f32::from_bits(u32::MAX),
            ),
        )
        .vector_final()
        .to_vrf(&mut device.sub);
    let bias: Mask<G, Count> = device
        .main
        .begin(bias.clone())
        .fetch::<m![{ Count }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .collect::<m![{ Count }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0.0f32); 4]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0.0f32)
        .vector_logic(
            LogicBinaryOpF32::BitOr,
            Branched::imm(
                TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]),
                f32::NEG_INFINITY,
            ),
        )
        .vector_final()
        .to_vrf(&mut device.sub);
    device
        .main
        .begin(query)
        .fetch::<m![{ Count }, { G::Groups }, { G::Head } / 16], m![{ G::Head } % 16]>()
        .collect::<m![{ Count }, { G::Groups }, { G::Head } / 16], m![{ G::Head } % 16]>()
        .contract_outer::<
            m![{ Count }, { G::Groups }, { G::Head } / 32, { G::Keys } / 8],
            m![{ G::Head } % 32],
            _,
            _,
            _,
        >(key)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ Count }, { G::Groups }, { G::Keys } / 8]>()
        .contract_lane::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, &mask)
        .vector_narrow_split::<
            m![{ Count }, { G::Groups }, { G::Keys } / 8, { G::Keys } % 8 / 4],
            m![{ G::Keys } % 4],
        >()
        .vector_fp_div(G::DIVISOR)
        .vector_widen_concat::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, &bias)
        .vector_final()
}

fn weighted_sum_direct<G: Partition, Count: M, K: M, P: M>(
    device: &mut Device,
    weight: &Slots<G, Count>,
    chunk: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, K>,
    output: DmTensorViewMut<'_, f32, Chip<G>, G::Cluster, G::Slices, P>,
) {
    let value: DmTensor<
        bf16,
        Chip<G>,
        G::Cluster,
        G::Slices,
        m![{ Count }, { G::Head }, { G::Keys }],
    > =
        device
            .main
            .begin(chunk)
            .fetch::<m![{ Count }, { G::Head } / 8, { G::Keys }], m![{ G::Head } % 8 # 16]>()
            .collect::<m![{ Count }, { G::Head } / 8, { G::Keys }], m![{ G::Head } % 8 # 16]>()
            .transpose::<
                m![{ Count }, { G::Head } / 8, { G::Keys } / 4, { G::Head } % 8],
                m![{ G::Keys } % 4 # 16],
            >()
            .commit_trim::<m![{ G::Keys } % 4]>()
            .commit();
    let value: TrfTensor<
        bf16,
        Chip<G>,
        G::Cluster,
        G::Slices,
        m![{ G::Head } % 8],
        m![{ Count }, { G::Head } / 8, { G::Keys }],
    > = device
        .sub
        .begin(value.view())
        .fetch::<m![
            { G::Head } % 8,
            { Count },
            { G::Head } / 8,
            { G::Keys } / 16
        ], m![{ G::Keys } % 16]>()
        .collect::<m![
            { G::Head } % 8,
            { Count },
            { G::Head } / 8,
            { G::Keys } / 16
        ], m![{ G::Keys } % 16]>()
        .to_trf();
    // Compute total on Main->VRF right before its consuming contraction so Sub::StoVrf never stalls.
    let total: Statistics<G, Count> = device
        .main
        .begin(weight.view())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / 16], m![{ G::Keys } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Count }, { G::Groups }, { G::Keys } / 4], m![{ G::Keys } % 4]>()
        .vector_intra_slice_reduce::<G::Key, m![{ Count }, { G::Groups }], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 1e-6f32)
        .vector_final()
        .to_vrf(&mut device.sub);
    device
        .main
        .begin(weight.view())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / 16], m![{ G::Keys } % 16]>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 16], m![{ G::Keys } % 16]>()
        .contract_outer::<
            m![{ Count }, { G::Groups }, { G::Keys } / 16, { G::Head } / 8],
            m![{ G::Keys } % 16],
            _,
            _,
            _,
        >(
            &value,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![{ Count }, { G::Groups }, { G::Head } / 8]>()
        .contract_lane::<m![{ Count }, { G::Groups }, { G::Head } / 8], m![{ G::Head } % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Count }, { G::Groups }, { G::Head } / 8, { G::Head } % 8 / 4],
            m![{ G::Head } % 4],
        >()
        .vector_fp_div(&total)
        .vector_widen_concat::<m![{ Count }, { G::Groups }, { G::Head } / 8], m![{ G::Head } % 8]>()
        .vector_final()
        .commit_trim::<m![{ G::Head } % 8]>()
        .commit_view(output);
}

fn softmax_slots_dm<G: Partition, Count: M, D: SlotScalar, L: M, const PACK: usize>(
    device: &mut Device,
    logits: &Slots<G, Count, D>,
    lse: DmTensorViewMut<'_, f32, Chip<G>, G::Cluster, G::Slices, L>,
) -> (Slots<G, Count, D>, Local<G, Count>) {
    let max: Statistics<G, Count> = device
        .main
        .begin(logits.view())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / { PACK }], m![{ G::Keys } % { PACK }]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Count }, { G::Groups }, { G::Keys } / 4], m![{ G::Keys } % 4]>()
        .vector_intra_slice_reduce::<G::Key, m![{ Count }, { G::Groups }], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    let weight = D::commit_weights::<G, Count>(
        device
            .main
            .begin(logits.view())
            .fetch::<
                m![{ Count }, { G::Groups }, { G::Keys } / { PACK }],
                m![{ G::Keys } % { PACK }],
            >()
            .fetch_cast::<f32>()
            .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_split::<
                m![{ Count }, { G::Groups }, { G::Keys } / 4],
                m![{ G::Keys } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &max))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<
                m![{ Count }, { G::Groups }, { G::Keys } / 8],
                m![{ G::Keys } % 8],
            >()
            .vector_final(),
    );
    let sum: Local<G, Count> = device
        .main
        .begin(weight.view())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / { PACK }], m![{ G::Keys } % { PACK }]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Count }, { G::Groups }, { G::Keys } / 4], m![{ G::Keys } % 4]>()
        .vector_intra_slice_reduce::<G::Key, m![{ Count }, { G::Groups }], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 1e-6f32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    device
        .main
        .begin(sum.view())
        .fetch::<m![{ Count }, { G::Groups }], m![1 # 8]>()
        .collect::<m![{ Count }, { G::Groups }], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Log)
        .vector_fp_binary(FpBinaryOp::AddF, &max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit_view(lse);
    (weight, sum)
}

fn softmax_weights_and_lse<G: Partition, Count: M, D: SlotScalar, L: M, const PACK: usize>(
    device: &mut Device,
    logits: &Slots<G, Count, D>,
    lse: DmTensorViewMut<'_, f32, Chip<G>, G::Cluster, G::Slices, L>,
) -> Slots<G, Count, D> {
    softmax_slots_dm::<G, Count, D, L, PACK>(device, logits, lse).0
}

fn qk_logits_fast<G: Partition, Count: M, Q: M, K: M, B: M>(
    device: &mut Device,
    query: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, Q>,
    chunk: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, K>,
    bias: DmTensorView<'_, f32, Chip<G>, G::Cluster, G::Slices, B>,
) -> Slots<G, Count> {
    let q_trf: TrfTensor<
        bf16,
        Chip<G>,
        G::Cluster,
        G::Slices,
        G::Groups,
        m![{ Count }, { G::Head }],
    > = device
        .sub
        .begin(query)
        .fetch::<m![{ G::Groups }, { Count }, { G::Head } / 16], m![{ G::Head } % 16]>()
        .collect::<m![{ G::Groups }, { Count }, { G::Head } / 16], m![{ G::Head } % 16]>()
        .to_trf();
    let raw: DmTensor<
        f32,
        Chip<G>,
        G::Cluster,
        G::Slices,
        m![{ Count }, { G::Keys } / 8, { G::Groups }, { G::Keys } % 8],
    > = device
        .main
        .begin(chunk)
        .fetch::<m![
            { Count },
            { G::Keys } / 8,
            { G::Keys } % 8,
            { G::Head } / 16
        ], m![{ G::Head } % 16]>()
        .collect::<m![
            { Count },
            { G::Keys } / 8,
            { G::Keys } % 8,
            { G::Head } / 16
        ], m![{ G::Head } % 16]>()
        .contract_outer::<m![
            { Count },
            { G::Keys } / 8,
            { G::Keys } % 8,
            { G::Head } / 32
        ], m![{ G::Head } % 32], _, _, _>(&q_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ Count }, { G::Keys } / 8, { G::Keys } % 8]>()
        .contract_lane::<m![{ Count }, { G::Keys } / 8, { G::Keys } % 8], m![{ G::Groups } # 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_scale(const { 1.0f32 / G::DIVISOR })
        .vector_final()
        .transpose::<m![{ Count }, { G::Keys } / 8, { G::Keys } % 8 / 2, {
            G::Groups
        }], m![{ G::Keys } % 2 # 8]>()
        .commit_trim::<m![{ G::Keys } % 2]>()
        .commit();
    drop(q_trf);
    let bias_vrf: Mask<G, Count> = device
        .sub
        .begin(bias)
        .fetch::<m![{ Count }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .collect::<m![{ Count }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .to_vrf();
    device
        .main
        .begin(raw.view())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
        .vector_final()
        .cast::<bf16, m![{ G::Keys } % 8 # 16]>()
        .commit_trim::<m![{ G::Keys } % 8]>()
        .commit()
}

fn pv_unnorm<G: Partition, Count: M, K: M>(
    device: &mut Device,
    weight: &Slots<G, Count>,
    chunk: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, K>,
) -> Partial<G, Count> {
    let v_bank: DmTensor<
        bf16,
        Chip<G>,
        G::Cluster,
        G::Slices,
        m![{ Count }, { G::Head } / 32, { G::Keys }, { G::Head } % 32],
    > = device
        .main
        .begin(chunk)
        .fetch::<m![{ Count }, { G::Keys }, { G::Head } / 16], m![{ G::Head } % 16]>()
        .collect::<m![{ Count }, { G::Keys }, { G::Head } / 16], m![{ G::Head } % 16]>()
        .commit_trim::<m![{ G::Head } % 16]>()
        .commit();
    let w_trf: TrfTensor<
        bf16,
        Chip<G>,
        G::Cluster,
        G::Slices,
        G::Groups,
        m![{ Count }, { G::Keys }],
    > = device
        .sub
        .begin(weight.view())
        .fetch::<m![{ G::Groups }, { Count }, { G::Keys } / 16], m![{ G::Keys } % 16]>()
        .collect::<m![{ G::Groups }, { Count }, { G::Keys } / 16], m![{ G::Keys } % 16]>()
        .to_trf();
    device
        .main
        .begin(v_bank.view())
        .fetch::<m![{ Count }, { G::Head } / 32, { G::Keys }], m![{ G::Head } % 32]>()
        .collect::<
            m![{ Count }, { G::Head } / 32, { G::Keys }, { G::Head } % 32 / 16],
            m![{ G::Head } % 16],
        >()
        .contract_outer::<
            m![{ Count }, { G::Head } / 32, { G::Keys }],
            m![{ G::Head } % 32],
            _,
            _,
            _,
        >(&w_trf)
        .contract_packet::<m![{ G::Head } % 32]>()
        .contract_time::<m![{ Count }, { G::Head } / 32]>()
        .contract_lane::<
            m![{ Count }, { G::Head } / 32, { G::Groups }, { G::Head } % 32 / 8],
            m![{ G::Head } % 8],
        >(LaneMode::Sequential)
        .commit_trim::<m![{ G::Head } % 8]>()
        .commit()
}

fn pv_unnorm_val_trf<G: Partition, Count: M, K: M>(
    device: &mut Device,
    weight: &Slots<G, Count>,
    chunk: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, K>,
) -> Partial<G, Count> {
    let value: DmTensor<
        bf16,
        Chip<G>,
        G::Cluster,
        G::Slices,
        m![{ Count }, { G::Head }, { G::Keys }],
    > = device
        .main
        .begin(chunk)
        .fetch::<m![{ Count }, { G::Head } / 8, { G::Keys }], m![{ G::Head } % 8 # 16]>()
        .collect::<m![{ Count }, { G::Head } / 8, { G::Keys }], m![{ G::Head } % 8 # 16]>()
        .transpose::<
            m![{ Count }, { G::Head } / 8, { G::Keys } / 4, { G::Head } % 8],
            m![{ G::Keys } % 4 # 16],
        >()
        .commit_trim::<m![{ G::Keys } % 4]>()
        .commit();
    let value: TrfTensor<
        bf16,
        Chip<G>,
        G::Cluster,
        G::Slices,
        m![{ G::Head } % 8],
        m![{ Count }, { G::Head } / 8, { G::Keys }],
    > = device
        .sub
        .begin(value.view())
        .fetch::<m![
            { G::Head } % 8,
            { Count },
            { G::Head } / 8,
            { G::Keys } / 16
        ], m![{ G::Keys } % 16]>()
        .collect::<m![
            { G::Head } % 8,
            { Count },
            { G::Head } / 8,
            { G::Keys } / 16
        ], m![{ G::Keys } % 16]>()
        .to_trf();
    device
        .main
        .begin(weight.view())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / 16], m![{ G::Keys } % 16]>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 16], m![{ G::Keys } % 16]>()
        .contract_outer::<
            m![{ Count }, { G::Groups }, { G::Keys } / 16, { G::Head } / 8],
            m![{ G::Keys } % 16],
            _,
            _,
            _,
        >(&value)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ Count }, { G::Groups }, { G::Head } / 8]>()
        .contract_lane::<m![{ Count }, { G::Groups }, { G::Head } / 8], m![{ G::Head } % 8]>(
            LaneMode::Interleaved,
        )
        .commit_trim::<m![{ G::Head } % 8]>()
        .commit()
}

fn qk_shared_fast<G: Partition, Count: M, Q: M, B: M>(
    device: &mut Device,
    query: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, Q>,
    key: &SharedKeyTrf<G>,
    bias: DmTensorView<'_, f32, Chip<G>, G::Cluster, G::Slices, B>,
) -> Slots<G, Count> {
    let bias_vrf: VrfTensor<f32, Chip<G>, G::Cluster, G::Slices, m![{ Count }, { G::Keys }]> =
        device
            .sub
            .begin(bias)
            .fetch::<m![{ Count }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
            .collect::<m![{ Count }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
            .to_vrf();
    device
        .main
        .begin(query)
        .fetch::<m![{ Count }, { G::Groups }, { G::Head } / 16], m![{ G::Head } % 16]>()
        .collect::<m![{ Count }, { G::Groups }, { G::Head } / 16], m![{ G::Head } % 16]>()
        .contract_outer::<
            m![{ Count }, { G::Groups }, { G::Head } / 32, { G::Keys } / 8],
            m![{ G::Head } % 32],
            _,
            _,
            _,
        >(key)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ Count }, { G::Groups }, { G::Keys } / 8]>()
        .contract_lane::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_scale(const { 1.0f32 / G::DIVISOR })
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &bias_vrf)
        .vector_final()
        .cast::<bf16, m![{ G::Keys } % 8 # 16]>()
        .commit_trim::<m![{ G::Keys } % 8]>()
        .commit()
}

fn pv_shared_unnorm<G: Partition, Count: M>(
    device: &mut Device,
    weight: &Slots<G, Count>,
    val_trf: &SharedValTrf<G>,
) -> Partial<G, Count> {
    device
        .main
        .begin(weight.view())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / 16], m![{ G::Keys } % 16]>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 16], m![{ G::Keys } % 16]>()
        .contract_outer::<
            m![{ Count }, { G::Groups }, { G::Keys } / 32, { G::Head } / 8],
            m![{ G::Keys } % 32],
            _,
            _,
            _,
        >(val_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ Count }, { G::Groups }, { G::Head } / 8]>()
        .contract_lane::<m![{ Count }, { G::Groups }, { G::Head } / 8], m![{ G::Head } % 8]>(
            LaneMode::Interleaved,
        )
        .commit_trim::<m![{ G::Head } % 8]>()
        .commit()
}

fn operand<G: Partition, Count: M>(
    device: &mut Device,
    scalar: &Local<G, Count>,
) -> Statistics<G, Count> {
    device
        .sub
        .begin(scalar.view())
        .fetch::<m![{ Count }, { G::Groups }], m![1 # 8]>()
        .collect::<m![{ Count }, { G::Groups }], m![1 # 8]>()
        .to_vrf()
}
