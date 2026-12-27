//! The two passes of a norm: each row's mean square, then the row over its root times the gain.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{Standalone, VeOrder::IntraFirst, Way::Way4};
use furiosa_opt_std::prelude::*;

/// FP32 rows in four lanes at stage `Stage` of a vector pass in unit `U`.
type Stream<'l, const U: Tu, Stage, X, C, S, T, P> =
    VectorTensor<'l, U, Stage, f32, X, C, S, T, P, Fresh, { IntraFirst }, Standalone, { Way4 }>;

/// Each row's mean square at stage `Stage` of its root pass, one value in four lanes.
type Row<'l, const U: Tu, Stage, X, C, S, Rows> = Stream<'l, U, Stage, X, C, S, Rows, m![1 # 4]>;

/// How a norm's passes move rows: `FetchTime` packets of `FetchPacket` from DM, FP32 `Time` packets
/// of `Packet`, four-lane `Narrow` packets of `Half` for arithmetic, `Stored` values back to DM.
pub(crate) struct Lanes<
    Time,
    Packet,
    Narrow,
    Half,
    FetchTime = Time,
    FetchPacket = Packet,
    Stored = Packet,
>(PhantomData<(Time, Packet, Narrow, Half, FetchTime, FetchPacket, Stored)>);

/// `mean(x²) + EPSILON` of each of the `Rows` rows over `Reduce`, the rows moved in `Lanes`;
/// `EPSILON` holds epsilon's FP32 bits, split over the `Parts` slices a caller's reduction adds.
pub(crate) struct Squares<Lanes, Reduce, Rows, Parts, const EPSILON: usize>(
    PhantomData<(Lanes, Reduce, Rows, Parts)>,
);

impl<
    Time: M,
    Packet: M,
    Narrow: M,
    Half: M,
    FetchTime: M,
    FetchPacket: M,
    Stored: M,
    Reduce: AxisName,
    Rows: M,
    Parts: M,
    const EPSILON: usize,
>
    Squares<
        Lanes<Time, Packet, Narrow, Half, FetchTime, FetchPacket, Stored>,
        Reduce,
        Rows,
        Parts,
        EPSILON,
    >
{
    /// The mean squares of `input`'s rows, as the stream a caller reduces over slices and commits.
    pub(crate) fn of<
        'l,
        const T: Tu,
        D: MaterializableScalar + FetchCast<f32>,
        X: M,
        C: M,
        S: M,
        E: M,
    >(
        tu: &'l mut TuContext<T>,
        input: DmTensorView<'l, D, X, C, S, E>,
    ) -> VectorClipTensor<'l, T, f32, X, C, S, Rows, m![1 # 8], Spent, { IntraFirst }> {
        let rows = tu
            .begin(input)
            .fetch::<FetchTime, FetchPacket>()
            .fetch_cast::<f32>()
            .collect::<Time, Packet>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero);
        if const { Narrow::SIZE == Time::SIZE } {
            rows.vector_narrow_trim::<Half>()
                .vector_mean_square::<Reduce, Rows, Parts, EPSILON>()
        } else {
            rows.vector_narrow_split::<Narrow, Half>()
                .vector_mean_square::<Reduce, Rows, Parts, EPSILON>()
        }
    }
}

/// The statistic an RMS norm takes the square root of, from a stream narrowed to four lanes.
trait MeanSquare<'l, const T: Tu, Chip: M, Cluster: M, Slice: M> {
    /// `mean(x²) + epsilon` over `Reduce` into `Rows`, dividing by `Reduce::SIZE`; `EPSILON` holds
    /// epsilon's FP32 bits, shared over `Slices` whose sums a later inter-slice reduction adds.
    fn vector_mean_square<Reduce: AxisName, Rows: M, Slices: M, const EPSILON: usize>(
        self,
    ) -> VectorTensor<
        'l,
        T,
        stage::Clip,
        f32,
        Chip,
        Cluster,
        Slice,
        Rows,
        m![1 # 8],
        Spent,
        { stage::VeOrder::IntraFirst },
    >;
}

impl<'l, const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M>
    MeanSquare<'l, T, Chip, Cluster, Slice>
    for VectorTensor<
        'l,
        T,
        stage::Narrow,
        f32,
        Chip,
        Cluster,
        Slice,
        Time,
        Packet,
        Fresh,
        { stage::VeOrder::IntraFirst },
        stage::Standalone,
        { stage::Way::Way4 },
    >
{
    fn vector_mean_square<Reduce: AxisName, Rows: M, Slices: M, const EPSILON: usize>(
        self,
    ) -> VectorTensor<
        'l,
        T,
        stage::Clip,
        f32,
        Chip,
        Cluster,
        Slice,
        Rows,
        m![1 # 8],
        Spent,
        { stage::VeOrder::IntraFirst },
    > {
        self.vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            .vector_intra_slice_reduce::<Reduce, Rows, m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div(const { Reduce::SIZE as f32 })
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(
                ClipBinaryOpF32::Add,
                const { f32::from_bits(EPSILON as u32) / Slices::SIZE as f32 },
            )
    }
}

/// The inverse root of each of the `Rows` mean squares, read in `Fetched` packets.
pub(crate) struct Root<Rows, Fetched>(PhantomData<(Rows, Fetched)>);

impl<Rows: M, Fetched: M> Root<Rows, Fetched> {
    /// `1 / sqrt(square + epsilon)` of each mean square in `statistic`, in the eight lanes a scale
    /// pass reads; `epsilon` adds a loaded epsilon, or passes on a square that already holds it.
    pub(crate) fn of<'l, const U: Tu, X: M, C: M, S: M, E: M, Added>(
        tu: &'l mut TuContext<U>,
        statistic: DmTensorView<'l, f32, X, C, S, E>,
        epsilon: impl FnOnce(
            Row<'l, U, stage::Narrow, X, C, S, Rows>,
        ) -> Row<'l, U, Added, X, C, S, Rows>,
    ) -> VectorFinalTensor<'l, U, f32, X, C, S, Rows, m![1 # 8]>
    where
        Added: stage::Stage + stage::CanTransitionTo<stage::Fp>,
    {
        let square = tu
            .begin(statistic)
            .fetch::<Rows, Fetched>()
            .fetch_cast::<f32>()
            .collect::<Rows, m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>();
        epsilon(square)
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
    }
}

/// Rows moved in `Lanes`, times their inverse root mean square and the gain, rounded once to BF16.
pub(crate) struct Scale<Lanes>(PhantomData<Lanes>);

impl<Time: M, Packet: M, Narrow: M, Half: M, FetchTime: M, FetchPacket: M, Stored: M>
    Scale<Lanes<Time, Packet, Narrow, Half, FetchTime, FetchPacket, Stored>>
{
    /// Each row of `input` times its `inverse` and the `gain`, as the stream its caller commits.
    pub(crate) fn of<'l, const T: Tu, D, X: M, C: M, S: M, E: M, R: M, G>(
        tu: &'l mut TuContext<T>,
        input: DmTensorView<'l, D, X, C, S, E>,
        inverse: &VrfTensor<f32, X, C, S, R>,
        gain: G,
    ) -> CommitTrimTensor<'l, T, bf16, X, C, S, Time, Stored>
    where
        D: MaterializableScalar + FetchCast<f32>,
        G: IntoBranchedOperand<f32, VeTensorShape<X, C, S, Time, Half>>
            + IntoBranchedOperand<f32, VeTensorShape<X, C, S, Narrow, Half>>
            + StashTransition<Fresh, f32, { Way4 }, Next = Fresh>,
    {
        let rows = tu
            .begin(input)
            .fetch::<FetchTime, FetchPacket>()
            .fetch_cast::<f32>()
            .collect::<Time, Packet>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero);
        let scaled = if const { Narrow::SIZE == Time::SIZE } {
            rows.vector_narrow_trim::<Half>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inverse)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
                .vector_widen_pad::<Packet>()
        } else {
            rows.vector_narrow_split::<Narrow, Half>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inverse)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
                .vector_widen_concat::<Time, Packet>()
        };
        scaled
            .vector_final()
            .cast::<bf16, m![{ Stored } # 16]>()
            .commit_trim::<Stored>()
    }
}
