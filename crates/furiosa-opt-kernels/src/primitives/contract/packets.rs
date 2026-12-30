//! A [`Contract`] whose packets the caller names, and a stage function of its sums.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::VeOrder;
use furiosa_opt_std::prelude::{stage, *};

use super::Contract;
use super::streams::Streams;
use crate::primitives::Command;
use crate::primitives::hardware::engine::{Prefix, Transport};
use crate::primitives::hardware::ve::{Fetched, Lays, Packets, Past8, VeOutput};

/// The packets of a [`Contract`], each an order of its packets in time and of one packet's values:
///
/// - `Stream`, as the contraction takes the streamed tensor, and as it is fetched;
/// - `Steps`, a packet of products for every lane;
/// - `Added`, what a step's packet and then the steps leave of `Steps`;
/// - `Sums`, as the lanes leave, and how the destination lays them.
///
/// `Contract::<Dst, { Transport::Direct(Tu::Main) }, Nest<..>>::then(LaneMode::Interleaved, |x| x.scale(0.5))`
pub struct Nest<Stream, Steps, Added, Sums>(PhantomData<fn() -> (Stream, Steps, Added, Sums)>);

/// How the sums of a [`Nest`] leave: the place of the lanes, and the stages `F` of the sums. Of the
/// steps along `Depth`, all are added or the first, a number known at run time.
#[derive(Clone, Copy, Debug)]
pub struct Epilogue<F = (), Depth = m![1]> {
    f: F,
    lanes: LaneMode,
    steps: Option<Prefix<Depth>>,
}

impl<Dst, const BY: Transport, Stream, Steps, Added, Time: M, Packet: M, Kept, Wide, Fetch>
    Contract<Dst, BY, Nest<Stream, Steps, Added, Packets<Time, Packet, Kept, Wide, Fetch>>>
{
    /// The sums as they are.
    pub const fn new(
        lanes: LaneMode,
    ) -> Contract<
        Dst,
        BY,
        Nest<Stream, Steps, Added, Packets<Time, Packet, Kept, Wide, Fetch>>,
        Epilogue,
    > {
        Contract(
            Epilogue {
                f: (),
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
        Epilogue<F>,
    >
    where
        F: for<'l> Fn(
            Fetched<'l, { Tu::Main }, X, C, S, Time, Packet>,
        )
            -> Past8<'l, { Tu::Main }, Stage, X, C, To, Rows, Packet, D, Stashed, ORDER>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Contract(
            Epilogue {
                f,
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

/// The streamed operand, the registers, and where the sums go: `()` for a tensor of their own.
impl<
    'a,
    'b,
    Input,
    D,
    K,
    R,
    Out,
    X,
    C,
    S,
    Lane,
    Register,
    Elem,
    const BY: Transport,
    Stream,
    Step,
    StepPacket,
    Added,
    AddedPacket,
    Sum,
    SumPacket,
    Kept,
    Wide,
    Fetch,
    Depth,
> Command<(Input, &'b TrfTensor<D, X, C, S, Lane, Register>, K)>
    for Contract<
        DmTensor<Out, X, C, S, Elem>,
        BY,
        Nest<
            Stream,
            Packets<Step, StepPacket>,
            Packets<Added, AddedPacket>,
            Packets<Sum, SumPacket, Kept, Wide, Fetch>,
        >,
        Epilogue<(), Depth>,
    >
where
    Input: Streams<'a, BY, Stream, X, C, S>,
    D: Scalar + ContractionWeight<Input::Element> + Cast<f32>,
    K: VeOutput<Elem> + CommitTarget<Out, X, C, S, <K as VeOutput<Elem>>::Element, Output = R>,
    Out: CommitScalar<Lane = f32>,
    X: M,
    C: M,
    S: M,
    Lane: M,
    Register: M,
    Elem: M,
    Step: M,
    StepPacket: M,
    Added: M,
    AddedPacket: M,
    Sum: M,
    SumPacket: M,
    Kept: Lays<Out, SumPacket>,
    Depth: M,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (input, held, sink): (Input, &'b TrfTensor<D, X, C, S, Lane, Register>, K),
    ) -> R {
        let Epilogue { lanes, steps, .. } = self.0;
        let stream = input.stream(&mut device.main);
        let sums = sums::<
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            Step,
            StepPacket,
            Added,
            AddedPacket,
            Sum,
            SumPacket,
            Depth,
        >(stream, held, lanes, steps);
        Kept::lay::<_, _, _, _, _, _, Elem, _>(sums, sink)
    }
}

/// The sums past the stages of the epilogue, which may combine slices to `To`.
impl<
    'a,
    'b,
    Input,
    D,
    K,
    R,
    Out,
    X,
    C,
    S,
    To,
    Lane,
    Register,
    Elem,
    const BY: Transport,
    Stream,
    Step,
    StepPacket,
    Added,
    AddedPacket,
    Sum,
    SumPacket,
    Kept,
    Wide,
    Fetch,
    Depth,
    Rows,
    F,
    Stage,
    Stashed,
    const ORDER: VeOrder,
> Command<(Input, &'b TrfTensor<D, X, C, S, Lane, Register>, K)>
    for Contract<
        DmTensor<Out, X, C, To, Elem>,
        BY,
        Nest<
            Stream,
            Packets<Step, StepPacket>,
            Packets<Added, AddedPacket>,
            Packets<Sum, SumPacket, Kept, Wide, Fetch>,
        >,
        Epilogue<F, Depth>,
    >
where
    Input: Streams<'a, BY, Stream, X, C, S>,
    D: Scalar + ContractionWeight<Input::Element> + Cast<f32>,
    K: VeOutput<Elem> + CommitTarget<Out, X, C, To, <K as VeOutput<Elem>>::Element, Output = R>,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    To: M,
    Lane: M,
    Register: M,
    Elem: M,
    Step: M,
    StepPacket: M,
    Added: M,
    AddedPacket: M,
    Sum: M,
    SumPacket: M,
    Kept: Lays<Out, SumPacket>,
    Depth: M,
    Rows: M,
    F: for<'l> Fn(
        Fetched<'l, { Tu::Main }, X, C, S, Sum, SumPacket>,
    ) -> Past8<
        'l,
        { Tu::Main },
        Stage,
        X,
        C,
        To,
        Rows,
        SumPacket,
        Out::Lane,
        Stashed,
        ORDER,
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (input, held, sink): (Input, &'b TrfTensor<D, X, C, S, Lane, Register>, K),
    ) -> R {
        let Epilogue { f, lanes, steps } = self.0;
        let stream = input.stream(&mut device.main);
        let sums = sums::<
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            Step,
            StepPacket,
            Added,
            AddedPacket,
            Sum,
            SumPacket,
            Depth,
        >(stream, held, lanes, steps);
        let ended = f(sums.vector_init()).vector_final();
        Kept::lay::<_, _, _, _, _, _, Elem, _>(ended, sink)
    }
}

/// The sums of `stream` against `held`: of a step's packet, then of the steps.
fn sums<
    'l,
    D,
    Held,
    X: M,
    C: M,
    S: M,
    Lane: M,
    Register: M,
    Time: M,
    Packet: M,
    Step,
    StepPacket,
    Added,
    AddedPacket,
    Sum,
    SumPacket,
    Depth,
>(
    stream: CollectTensor<'l, { Tu::Main }, D, X, C, S, Time, Packet>,
    held: &TrfTensor<Held, X, C, S, Lane, Register>,
    lanes: LaneMode,
    steps: Option<Prefix<Depth>>,
) -> ContractTensor<'l, { Tu::Main }, f32, X, C, S, Sum, SumPacket>
where
    D: ContractionCast<Output = f32> + Cast<f32> + Scalar,
    Held: Scalar + ContractionWeight<D> + Cast<f32>,
    Step: M,
    StepPacket: M,
    Added: M,
    AddedPacket: M,
    Sum: M,
    SumPacket: M,
    Depth: M,
{
    let packets = stream
        .contract_outer::<Step, StepPacket, _, _, _>(held)
        .contract_packet::<AddedPacket>();
    let added = match steps {
        Some(steps) => packets.contract_time_prefix::<Added, Depth>(steps.0),
        None => packets.contract_time::<Added>(),
    };
    added.contract_lane::<Sum, SumPacket>(lanes)
}
