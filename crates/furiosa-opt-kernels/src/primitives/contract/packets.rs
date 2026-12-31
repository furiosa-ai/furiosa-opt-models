//! A [`Contract`] whose packets the caller names, and a stage function of its sums.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::VeOrder;
use furiosa_opt_std::prelude::{stage, *};

use super::Contract;
use crate::primitives::hardware::engine::{Prefix, Transport};
use crate::primitives::hardware::ve::{self, Lays, Packets, Sink};

/// The packets of a [`Contract`], each an order of its packets in time and of one packet's values:
///
/// - `Stream`, as the contraction takes the streamed tensor, and as it is fetched;
/// - `Steps`, a packet of products for every lane;
/// - `Added`, what a step's packet and then the steps leave of `Steps`;
/// - `Sums`, as the lanes leave, and how the destination lays them.
///
/// `Contract::<Dst, { Transport::Direct(Tu::Main) }, Nest<..>>::then(LaneMode::Interleaved, |x| x.scale(0.5))`
pub struct Nest<Stream, Steps, Added, Sums>(PhantomData<fn() -> (Stream, Steps, Added, Sums)>);

/// How the sums of a [`Nest`] leave: the place of the lanes, and what `F` makes of the sums. Of the
/// steps along `Depth`, all are added or the first, a number known at run time.
#[derive(Clone, Copy, Debug)]
pub struct Epilogue<F, Depth = m![1]> {
    f: F,
    lanes: LaneMode,
    steps: Option<Prefix<Depth>>,
}

/// The sums as they leave the lanes.
pub(super) type Summed<'l, X, C, S, Time, Packet> =
    ContractTensor<'l, { Tu::Main }, f32, X, C, S, Time, Packet>;

impl<Dst, const BY: Transport, Stream, Steps, Added, Time: M, Packet: M, Kept, Wide, Fetch>
    Contract<Dst, BY, Nest<Stream, Steps, Added, Packets<Time, Packet, Kept, Wide, Fetch>>>
{
    /// The sums as they are.
    pub const fn new<X: M, C: M, S: M>(
        lanes: LaneMode,
    ) -> Contract<
        Dst,
        BY,
        Nest<Stream, Steps, Added, Packets<Time, Packet, Kept, Wide, Fetch>>,
        Epilogue<
            impl for<'l> Fn(Summed<'l, X, C, S, Time, Packet>) -> Summed<'l, X, C, S, Time, Packet>,
        >,
    > {
        Contract(
            Epilogue {
                f: ending(|sums| sums),
                lanes,
                steps: None,
            },
            PhantomData,
        )
    }

    /// `f` of the sums, which may combine them over an axis or over slices first.
    pub const fn then<
        X: M,
        C: M,
        S: M,
        To: M,
        F,
        Rows: M,
        D: VeScalar,
        Stage,
        Stashed,
        const ORDER: VeOrder,
    >(
        lanes: LaneMode,
        f: F,
    ) -> Contract<
        Dst,
        BY,
        Nest<Stream, Steps, Added, Packets<Time, Packet, Kept, Wide, Fetch>>,
        Epilogue<
            impl for<'l> Fn(
                Summed<'l, X, C, S, Time, Packet>,
            )
                -> VectorFinalTensor<'l, { Tu::Main }, D, X, C, To, Rows, Packet>,
        >,
    >
    where
        F: for<'l> Fn(
            VectorInitTensor<'l, { Tu::Main }, f32, X, C, S, Time, Packet>,
        ) -> ve::Eight<
            'l,
            { Tu::Main },
            Stage,
            X,
            C,
            To,
            Rows,
            Packet,
            D,
            Stashed,
            stage::Standalone,
            ORDER,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Contract(
            Epilogue {
                f: ending(move |sums| f(sums.vector_init()).vector_final()),
                lanes,
                steps: None,
            },
            PhantomData,
        )
    }
}

impl<Dst, const BY: Transport, Nest, F> Contract<Dst, BY, Nest, Epilogue<F>> {
    /// Adds the products of the first `steps` alone.
    pub fn first<Depth>(self, steps: Prefix<Depth>) -> Contract<Dst, BY, Nest, Epilogue<F, Depth>> {
        let Epilogue { f, lanes, .. } = self.0;
        let steps = Some(steps);
        Contract(Epilogue { f, lanes, steps }, PhantomData)
    }
}

impl<
    Dst,
    const BY: Transport,
    Stream,
    Step: M,
    StepPacket: M,
    Added: M,
    AddedPacket: M,
    Sum: M,
    SumPacket: M,
    Kept,
    Wide,
    Fetch,
    F,
    Depth: M,
>
    Contract<
        Dst,
        BY,
        Nest<
            Stream,
            Packets<Step, StepPacket>,
            Packets<Added, AddedPacket>,
            Packets<Sum, SumPacket, Kept, Wide, Fetch>,
        >,
        Epilogue<F, Depth>,
    >
{
    /// The products of `stream` and the registers `held`, added and laid in `sink`.
    pub(super) fn finish<
        D,
        Held,
        Out,
        X,
        C,
        S,
        To,
        Lane,
        Register,
        Elem,
        Time,
        Packet,
        P,
        Rows,
        K,
    >(
        self,
        stream: CollectTensor<'_, { Tu::Main }, D, X, C, S, Time, Packet>,
        held: &TrfTensor<Held, X, C, S, Lane, Register>,
        sink: K,
    ) -> K::Output
    where
        D: ContractionCast<Output = f32> + Cast<f32> + Scalar,
        Held: Scalar + ContractionWeight<D> + Cast<f32>,
        Out: CommitScalar,
        X: M,
        C: M,
        S: M,
        To: M,
        Lane: M,
        Register: M,
        Elem: M,
        Time: M,
        Packet: M,
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        Rows: M,
        Kept: Lays<Out, SumPacket>,
        F: for<'l> Fn(
            Summed<'l, X, C, S, Sum, SumPacket>,
        )
            -> TuTensor<'l, { Tu::Main }, P, Out::Lane, X, C, To, Rows, SumPacket>,
        K: Sink<Out, X, C, To, Elem>,
    {
        let Epilogue { f, lanes, steps } = self.0;
        let packets = stream
            .contract_outer::<Step, StepPacket, _, _, _>(held)
            .contract_packet::<AddedPacket>();
        let added = match steps {
            Some(steps) => packets.contract_time_prefix::<Added, Depth>(steps.0),
            None => packets.contract_time::<Added>(),
        };
        let ended = f(added.contract_lane::<Sum, SumPacket>(lanes));
        Kept::lay::<_, _, _, _, _, _, Elem, _>(ended, sink)
    }
}

/// `f`, whose argument the compiler then takes to have any lifetime.
const fn ending<
    X: M,
    C: M,
    S: M,
    To: M,
    Time: M,
    Packet: M,
    Rows: M,
    P: CanApplyCast,
    D: VeScalar,
    F,
>(
    f: F,
) -> F
where
    F: for<'l> Fn(
        Summed<'l, X, C, S, Time, Packet>,
    ) -> TuTensor<'l, { Tu::Main }, P, D, X, C, To, Rows, Packet>,
{
    f
}
