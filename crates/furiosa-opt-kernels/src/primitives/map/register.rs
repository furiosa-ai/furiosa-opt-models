//! Maps that end in registers, by `Sub` or by `Main` beside it, and the tags of values there.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Map;
use crate::primitives::Command;
use crate::primitives::hardware::ve::{Function, Order, Packets, Stages};

impl<X: M, C: M, S: M, Elem: M> Map<VrfTensor<i4, X, C, S, Elem>> {
    /// The tags of every value under four `comparisons`, for a stream
    /// [`tagged`](VectorInitTensor::tagged) by them.
    pub const fn tags<D: VeScalar>(
        comparisons: [Cmp<D>; 4],
    ) -> Map<VrfTensor<i4, X, C, S, Elem>, (), { Tu::Main }, [Cmp<D>; 4]> {
        Map(comparisons, PhantomData)
    }
}

impl<'a, As, In, D, X, C, S, Source, Elem, O, F, Opening>
    Command<DmTensorView<'a, In, X, C, S, Source>>
    for Map<VrfTensor<D, X, C, S, Elem>, O, { Tu::Sub }, Function<F, (), Opening>>
where
    As: VeScalar,
    In: MaterializableScalar,
    D: VeScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    O: Order<In, (), { Tu::Sub }, Element: FetchCast<As>, Position: CanApplyFetchCast>,
    Function<F, (), Opening>:
        Stages<{ Tu::Sub }, X, C, S, O::Time, O::Packet, S, O::Time, O::Packet, D, (), As = As>,
{
    type Output = VrfTensor<D, X, C, S, Elem>;

    fn execute(
        self,
        device: &mut Device,
        source: DmTensorView<'a, In, X, C, S, Source>,
    ) -> Self::Output {
        self.0.apply(O::read(device.sub.begin(source)), ()).to_vrf()
    }
}

/// `Main` hands its result to the registers through `Sub`.
impl<'a, As, In, D, X, C, S, Source, Elem, O, F, Opening>
    Command<DmTensorView<'a, In, X, C, S, Source>>
    for Map<VrfTensor<D, X, C, S, Elem>, O, { Tu::Main }, Function<F, (), Opening>>
where
    As: VeScalar,
    In: MaterializableScalar,
    D: VeScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    O: Order<In, Element: FetchCast<As>, Position: CanApplyFetchCast>,
    Function<F, (), Opening>:
        Stages<{ Tu::Main }, X, C, S, O::Time, O::Packet, S, O::Time, O::Packet, D, (), As = As>,
{
    type Output = VrfTensor<D, X, C, S, Elem>;

    fn execute(
        self,
        device: &mut Device,
        source: DmTensorView<'a, In, X, C, S, Source>,
    ) -> Self::Output {
        let stream = O::read(device.main.begin(source));
        self.0.apply(stream, ()).to_vrf(&mut device.sub)
    }
}

impl<'a, In, D, X, C, S, Source, Elem> Command<DmTensorView<'a, In, X, C, S, Source>>
    for Map<VrfTensor<i4, X, C, S, Elem>, (), { Tu::Main }, [Cmp<D>; 4]>
where
    In: MaterializableScalar + FetchCast<D>,
    D: VeScalar + Copy,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
{
    type Output = VrfTensor<i4, X, C, S, Elem>;

    fn execute(
        self,
        device: &mut Device,
        input: DmTensorView<'a, In, X, C, S, Source>,
    ) -> Self::Output {
        <Packets<m![{ Elem } / 8], m![{ Elem } % 8]> as Order<In>>::read(device.main.begin(input))
            .vector_intra_slice_tag(TagMode::Comparison(self.0))
            .vector_log(&mut device.sub)
    }
}
