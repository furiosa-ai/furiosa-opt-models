use crate::ops::attention::softmax::merge::merge;
use crate::ops::vector::Zip;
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

const STANDARD_HEAD_TILE: usize = 128;
const WIDE_HEAD_TILE: usize = 32;

/// Keep standard heads whole and split wider heads into 32-channel pieces for Gemma.
#[derive(Clone, Debug)]
struct HeadTile<Axis>(std::marker::PhantomData<Axis>);

impl<Axis: AxisName> AxisName for HeadTile<Axis> {
    const NAME: Ident = Ident::new("HeadTile");
    const SIZE: usize = {
        assert!(Axis::SIZE > 0);
        if Axis::SIZE <= STANDARD_HEAD_TILE {
            Axis::SIZE
        } else {
            assert!(Axis::SIZE % WIDE_HEAD_TILE == 0);
            WIDE_HEAD_TILE
        }
    };
}

type HeadFeature<Axis> = m![Axis % ({ Symbol<HeadTile<Axis>> })];
type HeadTileGroups<Axis> = m![Axis / ({ Symbol<HeadTile<Axis>> })];
type TiledHead<Count, Outer, Axis> = m![
    { Count },
    { Outer },
    { HeadTileGroups<Axis> } = 1 # ({ Symbol<HeadTiles<Axis>> }),
    { HeadFeature<Axis> }
];
type TiledKeyHead<Count, Keys, Axis> = m![
    { Count },
    { Keys } # ({ Symbol<KeyTileSourceBacking<Keys>> }),
    { HeadFeature<Axis> } # ({ Symbol<HeadTileBacking<Axis>> })
];
type HeadOutputMap<Axis> = m![Axis % ({ Symbol<HeadTile<Axis>> }) #{!} Axis];
type TiledOutput<Count, Outer, Axis> = m![
    { Count },
    { Outer },
    { HeadOutputMap<Axis> }
];

#[derive(Clone, Debug)]
struct HeadTiles<Axis>(std::marker::PhantomData<Axis>);

impl<Axis: AxisName> AxisName for HeadTiles<Axis> {
    const NAME: Ident = Ident::new("HeadTiles");
    const SIZE: usize = {
        assert!(Axis::SIZE % HeadTile::<Axis>::SIZE == 0);
        Axis::SIZE / HeadTile::<Axis>::SIZE
    };
}

#[derive(Clone, Debug)]
struct HeadTileBacking<Axis>(std::marker::PhantomData<Axis>);

impl<Axis: AxisName> AxisName for HeadTileBacking<Axis> {
    const NAME: Ident = Ident::new("HeadTileBacking");
    const SIZE: usize = Axis::SIZE;
}

#[derive(Clone, Debug)]
struct KeyTileSourceBacking<Keys>(std::marker::PhantomData<Keys>);

impl<Keys: M + 'static> AxisName for KeyTileSourceBacking<Keys> {
    const NAME: Ident = Ident::new("KeyTileSourceBacking");
    const SIZE: usize = 2 * Keys::SIZE;
}

pub(crate) type Attended<G> = DmTensor<
    bf16,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Merged,
    m![{ <G as Partition>::Rows }, { <G as Partition>::Groups }, {
        <G as Partition>::Head
    }],
>;

/// Geometry and score scaling shared by shard-local attention and its softmax reduction.
pub(crate) trait Partition: Sized {
    type Chip: M;
    type Cluster: M;
    type Slices: M + 'static;
    type Agreed: M;
    type Merged: M;
    type Rows: M;
    type Groups: M;
    type Head: M + 'static;
    type HeadAxis: AxisName;
    type Keys: M + 'static;
    type Key: AxisName;

    const SHARDS: usize;
    /// The immediate the logits are divided by; its reciprocal is exactly the score scale.
    const DIVISOR: f32;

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

    fn attend<Count: M + 'static, Q: M, K: M, B: M>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, Q>,
        key: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, K>,
        value: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, K>,
        bias: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, B>,
        partial: &mut Partial<Self, Count>,
        lse: &mut Local<Self, Count>,
    ) {
        let logits = qk_logits::<Self, Self::HeadAxis, Count, _, _, _>(device, query, key, bias);
        let logits: Slots<Self, Count> = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .collect::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>(
            )
            .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
            .commit_trim::<m![{ Self::Keys } % 8]>()
            .commit();
        // Shard-local softmax avoids broadcasting scores and three inter-slice reductions.
        // Its sum returns as a register operand for normalizing the shard's weighted values.
        let max: Statistics<Self, Count> = device
            .main
            .begin(logits.view())
            .fetch::<
                m![{ Count }, { Self::Groups }, { Self::Keys } / 16],
                m![{ Self::Keys } % 16],
            >()
            .fetch_cast::<f32>()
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
            .vector_intra_slice_reduce::<Self::Key, m![{ Count }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        let weight: Slots<Self, Count> = device
            .main
            .begin(logits.view())
            .fetch::<
                m![{ Count }, { Self::Groups }, { Self::Keys } / 16],
                m![{ Self::Keys } % 16],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![{ Count }, { Self::Groups }, { Self::Keys } / 8],
                m![{ Self::Keys } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_split::<
                m![{ Count }, { Self::Groups }, { Self::Keys } / 4],
                m![{ Self::Keys } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &max))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<
                m![{ Count }, { Self::Groups }, { Self::Keys } / 8],
                m![{ Self::Keys } % 8],
            >()
            .vector_final()
            .cast::<bf16, m![{ Self::Keys } % 8 # 16]>()
            .commit_trim::<m![{ Self::Keys } % 8]>()
            .commit();
        // Empty shards need a finite divisor before their mass is marked absent.
        let sum: Local<Self, Count> = device
            .main
            .begin(weight.view())
            .fetch::<
                m![{ Count }, { Self::Groups }, { Self::Keys } / 16],
                m![{ Self::Keys } % 16],
            >()
            .fetch_cast::<f32>()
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
            .vector_intra_slice_reduce::<Self::Key, m![{ Count }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, 1e-6f32)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let total = operand::<Self, Count>(device, &sum);
        device
            .main
            .begin(sum.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Log)
            .vector_fp_binary(FpBinaryOp::AddF, &max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(lse.view_mut());
        weighted_sum_tiled::<Self, Self::HeadAxis, Count, _>(
            device, &weight, &total, value, partial,
        );
    }

    fn attend_precise<Count: M + 'static, Q: M, K: M, B: M>(
        device: &mut Device,
        query: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, Q>,
        key: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, K>,
        value: DmTensorView<'_, bf16, Chip<Self>, Self::Cluster, Self::Slices, K>,
        bias: DmTensorView<'_, f32, Chip<Self>, Self::Cluster, Self::Slices, B>,
        partial: &mut Partial<Self, Count>,
        lse: &mut Local<Self, Count>,
    ) {
        let logits = qk_logits::<Self, Self::HeadAxis, Count, _, _, _>(device, query, key, bias);
        let max: Statistics<Self, Count> = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .fetch_cast::<f32>()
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
            .vector_intra_slice_reduce::<Self::Key, m![{ Count }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);
        let weight: Slots<Self, Count, f32> = device
            .main
            .begin(logits.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .fetch_cast::<f32>()
            .collect::<
                m![{ Count }, { Self::Groups }, { Self::Keys } / 8],
                m![{ Self::Keys } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(f32::NEG_INFINITY); 4]))
            .vector_narrow_split::<
                m![{ Count }, { Self::Groups }, { Self::Keys } / 4],
                m![{ Self::Keys } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::SubF, Branched::rf(PRESENT, &max))
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<
                m![{ Count }, { Self::Groups }, { Self::Keys } / 8],
                m![{ Self::Keys } % 8],
            >()
            .vector_final()
            .commit_trim::<m![{ Self::Keys } % 8]>()
            .commit();
        // Empty shards need a finite divisor before their mass is marked absent.
        let sum: Local<Self, Count> = device
            .main
            .begin(weight.view())
            .fetch::<m![{ Count }, { Self::Groups }, { Self::Keys } / 8], m![{ Self::Keys } % 8]>()
            .fetch_cast::<f32>()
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
            .vector_intra_slice_reduce::<Self::Key, m![{ Count }, { Self::Groups }], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, 1e-6f32)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let total = operand::<Self, Count>(device, &sum);
        device
            .main
            .begin(sum.view())
            .fetch::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .collect::<m![{ Count }, { Self::Groups }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Log)
            .vector_fp_binary(FpBinaryOp::AddF, &max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(lse.view_mut());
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
        let rounded: Mask<Self, Count> = device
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
        weighted_sum_tiled::<Self, Self::HeadAxis, Count, _>(
            device,
            &high,
            &total,
            value.clone(),
            &mut a,
        );
        weighted_sum_tiled::<Self, Self::HeadAxis, Count, _>(device, &low, &total, value, &mut b);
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
            .commit_view(partial.view_mut());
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
}

type HeadTileBuffer<G, Count, Outer, HeadAxis> = DmTensor<
    bf16,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ Count }, { Outer }, { HeadFeature<HeadAxis> }],
>;

type HeadOutputBuffer<G, Count, HeadAxis> = DmTensor<
    f32,
    Chip<G>,
    <G as Partition>::Cluster,
    <G as Partition>::Slices,
    m![{ Count }, { <G as Partition>::Groups }, { HeadFeature<HeadAxis> }],
>;

const PRESENT: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

fn qk_logits<
    G: Partition<HeadAxis = HeadAxis>,
    HeadAxis: AxisName,
    Count: M + 'static,
    Q: M,
    K: M,
    B: M,
>(
    device: &mut Device,
    query: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, Q>,
    chunk: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, K>,
    bias: DmTensorView<'_, f32, Chip<G>, G::Cluster, G::Slices, B>,
) -> Slots<G, Count, f32> {
    let mask: Mask<G, Count> = device
        .main
        .begin(bias.clone())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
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
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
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
    // Stage each selected key tile into the compact DM mapping before the TRF fetch.
    let logits = if const { HeadTiles::<HeadAxis>::SIZE == 1 } {
        qk_partial::<G, Count, _, _, HeadFeature<HeadAxis>>(device, query.clone(), chunk.clone())
    } else {
        let mut query_tile = HeadTileBuffer::<G, Count, G::Groups, HeadAxis>::new();
        let mut key_tile = HeadTileBuffer::<G, Count, G::Keys, HeadAxis>::new();
        stage_head_tile::<G, HeadAxis, Count, G::Groups, _>(device, &query, 0, &mut query_tile);
        stage_key_head_tile::<G, HeadAxis, Count, _>(device, &chunk, 0, &mut key_tile);
        let mut logits = qk_partial::<G, Count, _, _, HeadFeature<HeadAxis>>(
            device,
            query_tile.view(),
            key_tile.view(),
        );
        #[unroll]
        for tile in 1..HeadTiles::<HeadAxis>::SIZE {
            stage_head_tile::<G, HeadAxis, Count, G::Groups, _>(
                device,
                &query,
                tile,
                &mut query_tile,
            );
            stage_key_head_tile::<G, HeadAxis, Count, _>(device, &chunk, tile, &mut key_tile);
            let partial = qk_partial::<G, Count, _, _, HeadFeature<HeadAxis>>(
                device,
                query_tile.view(),
                key_tile.view(),
            );
            logits = add_logits::<G, Count>(device, &logits, &partial);
        }
        logits
    };

    device
        .main
        .begin(logits.view())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, &mask)
        .vector_narrow_split::<m![
            { Count },
            { G::Groups },
            { G::Keys } / 8,
            { G::Keys } % 8 / 4
        ], m![{ G::Keys } % 4]>()
        .vector_fp_div(G::DIVISOR)
        .vector_widen_concat::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, &bias)
        .vector_final()
        .commit_trim::<m![{ G::Keys } % 8]>()
        .commit()
}

/// Copies one feature tile into the contiguous DM layout used by the attention kernels.
fn stage_head_tile<G: Partition, HeadAxis: AxisName, Count: M, Outer: M, Input: M>(
    device: &mut Device,
    input: &DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, Input>,
    tile: usize,
    staged: &mut HeadTileBuffer<G, Count, Outer, HeadAxis>,
) {
    input
        .clone()
        .tile::<HeadTileGroups<HeadAxis>, 1, TiledHead<Count, Outer, HeadAxis>>(tile)
        .to_dm_view(&mut device.tdma, staged.view_mut());
}

/// Copies one selected, unpadded key tile into the compact DM map consumed by the attention kernel.
fn stage_key_head_tile<G: Partition, HeadAxis: AxisName, Count: M + 'static, Input: M>(
    device: &mut Device,
    input: &DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, Input>,
    tile: usize,
    staged: &mut HeadTileBuffer<G, Count, G::Keys, HeadAxis>,
) {
    input
        .clone()
        .tile::<HeadTileGroups<HeadAxis>, 1, TiledKeyHead<Count, G::Keys, HeadAxis>>(tile)
        // Keep the source's inner padding: dropping it would change every key row's address.
        .to_dm_view(&mut device.tdma, staged.view_mut());
}

fn qk_partial<G: Partition, Count: M, Q: M, K: M, Head: M>(
    device: &mut Device,
    query: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, Q>,
    chunk: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, K>,
) -> Slots<G, Count, f32> {
    let key: TrfTensor<
        bf16,
        Chip<G>,
        G::Cluster,
        G::Slices,
        m![{ G::Keys } % 8],
        m![{ Count }, { G::Keys } / 8, { Head }],
    > = device
        .sub
        .begin(chunk)
        .fetch::<m![
            { G::Keys } % 8,
            { Count },
            { G::Keys } / 8,
            { Head } / 16
        ], m![{ Head } % 16]>()
        .collect::<m![
            { G::Keys } % 8,
            { Count },
            { G::Keys } / 8,
            { Head } / 16
        ], m![{ Head } % 16]>()
        .to_trf();
    device
        .main
        .begin(query)
        .fetch::<m![{ Count }, { G::Groups }, { Head } / 16], m![{ Head } % 16]>()
        .collect::<m![{ Count }, { G::Groups }, { Head } / 16], m![{ Head } % 16]>()
        .contract_outer::<
            m![{ Count }, { G::Groups }, { Head } / 32, { G::Keys } / 8],
            m![{ Head } % 32],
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
        .vector_narrow_split::<
            m![{ Count }, { G::Groups }, { G::Keys } / 8, { G::Keys } % 8 / 4],
            m![{ G::Keys } % 4],
        >()
        .vector_widen_concat::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_final()
        .commit_trim::<m![{ G::Keys } % 8]>()
        .commit()
}

fn add_logits<G: Partition, Count: M>(
    device: &mut Device,
    accumulated: &Slots<G, Count, f32>,
    partial: &Slots<G, Count, f32>,
) -> Slots<G, Count, f32> {
    let held: Mask<G, Count> = device
        .sub
        .begin(accumulated.view())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .to_vrf();
    device
        .main
        .begin(partial.view())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![
            { Count },
            { G::Groups },
            { G::Keys } / 8,
            { G::Keys } % 8 / 4
        ], m![{ G::Keys } % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &held)
        .vector_widen_concat::<m![{ Count }, { G::Groups }, { G::Keys } / 8], m![{ G::Keys } % 8]>()
        .vector_final()
        .commit_trim::<m![{ G::Keys } % 8]>()
        .commit()
}

fn weighted_sum_tiled<
    G: Partition<HeadAxis = HeadAxis>,
    HeadAxis: AxisName,
    Count: M + 'static,
    K: M,
>(
    device: &mut Device,
    weight: &Slots<G, Count>,
    total: &Statistics<G, Count>,
    chunk: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, K>,
    output: &mut Partial<G, Count>,
) {
    if const { HeadTiles::<HeadAxis>::SIZE == 1 } {
        weighted_sum::<G, Count, HeadFeature<HeadAxis>, _, _>(
            device,
            weight,
            total,
            chunk,
            output.view_mut(),
        );
        return;
    }
    // Reuse a compact key tile buffer across all head tiles.
    let mut chunk_tile = HeadTileBuffer::<G, Count, G::Keys, HeadAxis>::new();
    let mut output_tile_buffer = HeadOutputBuffer::<G, Count, HeadAxis>::new();
    #[unroll]
    for tile in 0..HeadTiles::<HeadAxis>::SIZE {
        stage_key_head_tile::<G, HeadAxis, Count, _>(device, &chunk, tile, &mut chunk_tile);
        let output_tile = output
            .view_mut()
            .tile::<HeadTileGroups<HeadAxis>, 1, TiledOutput<Count, G::Groups, HeadAxis>>(tile);
        weighted_sum::<G, Count, HeadFeature<HeadAxis>, _, _>(
            device,
            weight,
            total,
            chunk_tile.view(),
            output_tile_buffer.view_mut(),
        );
        // The selected output mapping has padded lanes, so compute into the dense tile first.
        output_tile_buffer
            .view()
            .to_dm_view(&mut device.tdma, output_tile);
    }
}

fn weighted_sum<G: Partition, Count: M, Head: M, K: M, P: M>(
    device: &mut Device,
    weight: &Slots<G, Count>,
    total: &Statistics<G, Count>,
    chunk: DmTensorView<'_, bf16, Chip<G>, G::Cluster, G::Slices, K>,
    output: DmTensorViewMut<'_, f32, Chip<G>, G::Cluster, G::Slices, P>,
) {
    let value: DmTensor<
        bf16,
        Chip<G>,
        G::Cluster,
        G::Slices,
        m![{ Count }, { Head }, { G::Keys }],
    > =
        device
            .main
            .begin(chunk)
            .fetch::<m![{ Count }, { Head } / 8, { G::Keys }], m![{ Head } % 8 # 16]>()
            .collect::<m![{ Count }, { Head } / 8, { G::Keys }], m![{ Head } % 8 # 16]>()
            .transpose::<
                m![{ Count }, { Head } / 8, { G::Keys } / 4, { Head } % 8],
                m![{ G::Keys } % 4 # 16],
            >()
            .commit_trim::<m![{ G::Keys } % 4]>()
            .commit();
    let value: TrfTensor<
        bf16,
        Chip<G>,
        G::Cluster,
        G::Slices,
        m![{ Head } % 8],
        m![{ Count }, { Head } / 8, { G::Keys }],
    > = device
        .sub
        .begin(value.view())
        .fetch::<m![
            { Head } % 8,
            { Count },
            { Head } / 8,
            { G::Keys } / 16
        ], m![{ G::Keys } % 16]>()
        .collect::<m![
            { Head } % 8,
            { Count },
            { Head } / 8,
            { G::Keys } / 16
        ], m![{ G::Keys } % 16]>()
        .to_trf();
    device
        .main
        .begin(weight.view())
        .fetch::<m![{ Count }, { G::Groups }, { G::Keys } / 16], m![{ G::Keys } % 16]>()
        .collect::<m![{ Count }, { G::Groups }, { G::Keys } / 16], m![{ G::Keys } % 16]>()
        .contract_outer::<
            m![{ Count }, { G::Groups }, { G::Keys } / 16, { Head } / 8],
            m![{ G::Keys } % 16],
            _,
            _,
            _,
        >(
            &value,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![{ Count }, { G::Groups }, { Head } / 8]>()
        .contract_lane::<m![{ Count }, { G::Groups }, { Head } / 8], m![{ Head } % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Count }, { G::Groups }, { Head } / 8, { Head } % 8 / 4],
            m![{ Head } % 4],
        >()
        .vector_fp_div(total)
        .vector_widen_concat::<m![{ Count }, { G::Groups }, { Head } / 8], m![{ Head } % 8]>()
        .vector_final()
        .commit_trim::<m![{ Head } % 8]>()
        .commit_view(output);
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

#[cfg(test)]
mod head_tile_tests {
    use super::{HeadFeature, HeadTile, HeadTileGroups, HeadTiles, TiledKeyHead};
    use crate::tensor::axis::Rows;
    use furiosa_opt_std::prelude::*;

    type GemmaHead = Rows<512>;
    type StandardHead = Rows<128>;

    axes![TileRows = 4, TileKeys = 32];

    /// Selected key tiles retain the full head stride and the gap to the other K/V half,
    /// for both one-row decode and multi-row prompt attention.
    #[test]
    fn selected_key_tiles_preserve_key_and_row_addresses() {
        fn check<Count: M>() {
            type Keys = m![TileKeys];
            for row in 0..Count::SIZE {
                for key in 0..Keys::SIZE {
                    for feature in 0..HeadTile::<GemmaHead>::SIZE {
                        let source = (row * 2 * Keys::SIZE + key) * GemmaHead::SIZE + feature;
                        let expected = Count::map(row)
                            .combine(Keys::map(key))
                            .combine(HeadFeature::<GemmaHead>::map(feature));
                        assert_eq!(
                            TiledKeyHead::<Count, Keys, GemmaHead>::map(source),
                            expected,
                            "row {row}, key {key}, feature {feature}"
                        );
                    }
                }
            }
        }
        check::<m![1]>();
        check::<m![TileRows]>();
    }

    #[test]
    fn feature_tiles_partition_gemma_head_into_trf_sized_chunks() {
        assert_eq!(HeadTile::<GemmaHead>::SIZE, 32);
        assert_eq!(HeadTiles::<GemmaHead>::SIZE, 16);
        assert_eq!(HeadFeature::<GemmaHead>::SIZE, 32);

        let query_key_bytes = 4 * (32 / 8) * HeadFeature::<GemmaHead>::SIZE * 2 * 8;
        let weighted_value_bytes = 4 * (HeadFeature::<GemmaHead>::SIZE / 8) * 64 * 2 * 8;
        assert_eq!(query_key_bytes, 8_192);
        assert_eq!(weighted_value_bytes, 16_384);
    }

    #[test]
    fn split_groups_match_feature_tile_count() {
        assert_eq!(HeadTileGroups::<Rows<256>>::SIZE, 8);
        assert_eq!(HeadTileGroups::<GemmaHead>::SIZE, 16);
    }

    #[test]
    fn staging_buffers_contain_only_the_selected_feature_tile() {
        type QueryTile = m![{ Symbol<Rows<4>> }, { Symbol<Rows<8>> }, { HeadFeature<GemmaHead> }];
        type KvTile = m![{ Symbol<Rows<4>> }, { Symbol<Rows<64>> }, { HeadFeature<GemmaHead> }];

        assert_eq!(QueryTile::SIZE * size_of::<bf16>(), 2 * 1024);
        assert_eq!(KvTile::SIZE * size_of::<bf16>(), 16 * 1024);
    }

    #[test]
    fn heads_that_fit_remain_one_feature_tile() {
        assert_eq!(HeadTile::<StandardHead>::SIZE, 128);
        assert_eq!(HeadTiles::<StandardHead>::SIZE, 1);
    }

    #[test]
    fn wide_heads_split_into_smaller_feature_tiles() {
        assert_eq!(HeadTile::<Rows<256>>::SIZE, 32);
        assert_eq!(HeadTiles::<Rows<256>>::SIZE, 8);
        assert_eq!(HeadTile::<GemmaHead>::SIZE, 32);
        assert_eq!(HeadTiles::<GemmaHead>::SIZE, 16);
    }
}
