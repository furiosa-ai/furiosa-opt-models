//! Maps of codes that a table lookup reads.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::Tag;
use furiosa_opt_std::prelude::*;

use super::{Converted, Map};
use crate::primitives::Command;
use crate::primitives::hardware::ve::{
    Alone, Call, Eight, Eights, Looked, Order, Packets, Stages, VeOutput,
};

impl<Dst, Code, Time: M, Packet: M, Kept, FetchTime, Fetch>
    Map<Dst, Looked<Code, Packets<Time, Packet, Kept, FetchTime, Fetch>>>
{
    /// `f` of an FP32 stream of the codes' values.
    pub(crate) const fn looked<X: M, C: M, S: M, F, Stage, Stashed>(
        f: F,
    ) -> Map<
        Dst,
        Looked<Code, Packets<Time, Packet, Kept, FetchTime, Fetch>>,
        { Tu::Main },
        Eights<F, Alone, f32>,
    >
    where
        F: for<'l> Fn(
            Eight<'l, { Tu::Main }, Tag, X, C, S, Time, Packet, f32>,
        )
            -> Eight<'l, { Tu::Main }, Stage, X, C, S, Time, Packet, f32, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Eights::new(None, f), PhantomData)
    }

    /// The codes' values as the table holds them.
    pub(crate) const fn codes() -> Map<
        Dst,
        Converted<Looked<Code, Packets<Time, Packet, Kept, FetchTime, Fetch>>>,
        { Tu::Main },
    > {
        Map((), PhantomData)
    }
}

impl<'a, In, Code, X, C, S, Source, Elem, O> Command<DmTensorView<'a, In, X, C, S, Source>>
    for Map<DmTensor<Code, X, C, S, Elem>, Converted<Looked<Code, O>>>
where
    In: MaterializableScalar + TableLookupCast<Code>,
    Code: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    O: Order<In, Kept: M>,
{
    type Output = DmTensor<Code, X, C, S, Elem>;

    fn execute(
        self,
        device: &mut Device,
        input: DmTensorView<'a, In, X, C, S, Source>,
    ) -> Self::Output {
        device
            .main
            .begin(input)
            .fetch::<O::FetchTime, O::Fetch>()
            .fetch_table_lookup::<Code>()
            .collect::<O::Time, O::Packet>()
            .commit_trim::<O::Kept>()
            .commit()
    }
}

impl<'a, Args, K, R, In, Code, Out, X, C, S, Source, Elem, O, F> Command<Args>
    for Map<DmTensor<Out, X, C, S, Elem>, Looked<Code, O>, { Tu::Main }, F>
where
    Args: Call<Alone, Inputs = DmTensorView<'a, In, X, C, S, Source>, Sink = K>,
    K: VeOutput<Elem> + CommitTarget<Out, X, C, S, <K as VeOutput<Elem>>::Element, Output = R>,
    In: MaterializableScalar + TableLookupCast<Code>,
    Code: MaterializableScalar + FetchCast<F::As>,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    O: Order<In, Kept: M>,
    F: Stages<{ Tu::Main }, X, C, S, O::Time, O::Packet, S, O::Time, O::Packet, Out::Lane, ()>,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let (input, sink) = args.split();
        let stream = device
            .main
            .begin(input)
            .fetch::<O::FetchTime, O::Fetch>()
            .fetch_table_lookup::<Code>()
            .fetch_cast::<F::As>()
            .collect::<O::Time, O::Packet>()
            .vector_init();
        self.0
            .run(stream, ())
            .trim_as::<Out, O::Kept>()
            .commit_to(sink)
    }
}
