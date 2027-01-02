//! Maps of codes that a table lookup reads.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::Tag;
use furiosa_opt_std::prelude::*;

use super::Map;
use crate::primitives::hardware::ve::{Eight, Function, Looked, Packets};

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
}
