//! Maps of codes that a table lookup reads.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::Tag;
use furiosa_opt_std::prelude::*;

use super::Map;
use crate::primitives::Command;
use crate::primitives::hardware::ve::{Eight, Function, Looked, Order, Packets, Sink};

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
        Function<F, (), TagMode<f32>>,
    >
    where
        F: for<'l> Fn(
            Eight<'l, { Tu::Main }, Tag, X, C, S, Time, Packet, f32>,
        )
            -> Eight<'l, { Tu::Main }, Stage, X, C, S, Time, Packet, f32, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Function::new(TagMode::Zero, f), PhantomData)
    }

    /// The codes' values as the table holds them.
    pub(crate) const fn codes() -> Map<
        Dst,
        Looked<Code, Packets<Time, Packet, Kept, FetchTime, Fetch>>,
        { Tu::Main },
        PhantomData<Code>,
    > {
        Map(PhantomData, PhantomData)
    }
}

impl<'a, K, R, In, Code, X, C, S, Source, Elem, O>
    Command<(DmTensorView<'a, In, X, C, S, Source>, K)>
    for Map<DmTensor<Code, X, C, S, Elem>, Looked<Code, O>, { Tu::Main }, PhantomData<Code>>
where
    K: Sink<Code, X, C, S, Elem, Output = R>,
    In: MaterializableScalar + TableLookupCast<Code>,
    Code: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    O: Order<In, Kept: M>,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, sink): (DmTensorView<'a, In, X, C, S, Source>, K),
    ) -> R {
        let codes = device
            .main
            .begin(source)
            .fetch::<O::FetchTime, O::Fetch>()
            .fetch_table_lookup::<Code>()
            .collect::<O::Time, O::Packet>();
        sink.commit(codes.commit_trim::<O::Kept>())
    }
}
