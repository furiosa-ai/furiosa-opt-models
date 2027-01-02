//! [`Contramap`]: a tensor moved without computing, over any five-level mapping.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

pub(crate) use collective::{AllGather, AllToAll};
pub(crate) use dma::LocalFirst;
pub(crate) use exchange::{ClusterSwap, Permute};
pub use fill::Fill;
pub use furiosa_opt_std::prelude::SwitchConfig;
pub(crate) use route::switch_config;
pub use transpose::Columns;
pub use upload::upload;

use super::Command;
use super::hardware::engine::Transport;
use crate::tensor::quantization::{Quantization, Scaled};
use crate::tensor::{layout::Packet, memory::Depth};

mod collective;
mod direct;
mod dma;
mod exchange;
mod fill;
pub(crate) mod moves;
mod route;
mod transpose;
mod upload;

pub(super) type PktTime<D, E> = m![{ E } / ({ Symbol<Packet<D>> })];
pub(super) type PktElem<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];

/// The values of `D` that a fetch takes of a row at once: a packet, or half of one where they are a
/// byte each.
#[derive(Clone, Debug)]
pub struct HalfPacket<D>(PhantomData<D>);

impl<D: Scalar> AxisName for HalfPacket<D> {
    const NAME: Ident = Ident::new("HalfPacket");
    const SIZE: usize = if D::BITS == 8 { 16 } else { Packet::<D>::SIZE };
}

/// The transfer of [`contramap`].
pub struct Contramap<Dst, const BY: Transport, Order = ()>(PhantomData<fn() -> (Dst, Order)>);

impl<Dst, const BY: Transport, Order> Contramap<Dst, BY, Order> {
    const fn new() -> Self {
        Self(PhantomData)
    }
}

/// A batch: `N` transfers issued one after the other.
impl<Source, Dst, Order, const BY: Transport, const N: usize> Command<[Source; N]>
    for Contramap<[Dst; N], BY, Order>
where
    Contramap<Dst, BY, Order>: Command<Source, Output = Dst>,
{
    type Output = [Dst; N];

    fn execute(self, device: &mut Device, sources: [Source; N]) -> Self::Output {
        sources.map(|source| contramap::<Dst, BY, Order, _>(device, source))
    }
}

impl<D, S, Chips: M, C: M, CodeS: M, CodeE: M, ScaleS: M, ScaleE: M, const Q: Quantization>
    Scaled<DmTensor<D, Chips, C, CodeS, CodeE>, DmTensor<S, Chips, C, ScaleS, ScaleE>, Q>
where
    D: MaterializableScalar,
    S: MaterializableScalar,
{
    /// Storage whose contents a later transfer writes, or no one reads.
    #[inline]
    pub(crate) fn unwritten() -> Self {
        Self {
            codes: DmTensor::new(),
            scales: DmTensor::new(),
            extra: (),
        }
    }
}

/// Transfers one `Scaled` layer selected by runtime `index` from stacked codes and scales.
impl<'a, D, S, Chips, CE, SE, const N: usize, DstC, DstS, const Q: Quantization, Extra>
    Command<(
        &'a Scaled<
            HbmTensor<D, Chips, m![{ Symbol<Depth<N>> }, { CE }]>,
            HbmTensor<S, Chips, m![{ Symbol<Depth<N>> }, { SE }]>,
            Q,
            Extra,
        >,
        usize,
    )> for Contramap<Scaled<DstC, DstS, Q>, { Transport::Tdma }>
where
    D: MaterializableScalar,
    S: MaterializableScalar,
    Chips: M + 'static,
    CE: M + 'static,
    SE: M + 'static,
    Contramap<DstC, { Transport::Tdma }>:
        for<'b> Command<&'b HbmTensor<D, Chips, CE>, Output = DstC>,
    Contramap<DstS, { Transport::Tdma }>:
        for<'b> Command<&'b HbmTensor<S, Chips, SE>, Output = DstS>,
{
    type Output = Scaled<DstC, DstS, Q>;

    fn execute(
        self,
        device: &mut Device,
        (input, index): (
            &'a Scaled<
                HbmTensor<D, Chips, m![{ Symbol<Depth<N>> }, { CE }]>,
                HbmTensor<S, Chips, m![{ Symbol<Depth<N>> }, { SE }]>,
                Q,
                Extra,
            >,
            usize,
        ),
    ) -> Self::Output {
        let codes = contramap::<DstC, { Transport::Tdma }, (), _>(
            device,
            &Depth::layer(&input.codes, index),
        );
        let scales = contramap::<DstS, { Transport::Tdma }, (), _>(
            device,
            &Depth::layer(&input.scales, index),
        );
        Scaled {
            codes,
            scales,
            extra: (),
        }
    }
}

/// A source alone makes a tensor of its own.
impl<'a, D, Dst: Scalar, X: M, C: M, S: M, Source: M, To: M, E: M, Order, const BY: Transport>
    Command<DmTensorView<'a, D, X, C, S, Source>>
    for Contramap<DmTensor<Dst, X, C, To, E>, BY, Order>
where
    Self: Command<(DmTensorView<'a, D, X, C, S, Source>, ())>,
    D: Scalar,
{
    type Output = <Self as Command<(DmTensorView<'a, D, X, C, S, Source>, ())>>::Output;

    fn execute(
        self,
        device: &mut Device,
        source: DmTensorView<'a, D, X, C, S, Source>,
    ) -> Self::Output {
        self.execute(device, (source, ()))
    }
}

impl<'a, D, Dst: Scalar, X: M, C: M, S: M, Source: M, To: M, E: M, Order, const BY: Transport>
    Command<(DmTensorView<'a, D, X, C, S, Source>, SwitchConfig)>
    for Contramap<DmTensor<Dst, X, C, To, E>, BY, Order>
where
    Self: Command<(DmTensorView<'a, D, X, C, S, Source>, SwitchConfig, ())>,
    D: Scalar,
{
    type Output =
        <Self as Command<(DmTensorView<'a, D, X, C, S, Source>, SwitchConfig, ())>>::Output;

    fn execute(
        self,
        device: &mut Device,
        (source, route): (DmTensorView<'a, D, X, C, S, Source>, SwitchConfig),
    ) -> Self::Output {
        self.execute(device, (source, route, ()))
    }
}

/// The values of a tensor at the places of `Dst`, moved by `BY`. It computes nothing: the
/// destination's mapping names where every value comes from.
///
/// `contramap::<Dst, { Transport::Tdma }, (), _>(device, &source)`
///
/// `Order` is what the mappings do not say, and `()` where they say all:
///
/// - the [`Packets`](super::order::Packets) of a pass of a Tensor Unit, where they are not
///   those of `Dst`, and for [`Transport::Te`] how it turns them, as [`Columns`];
/// - which chip or cluster a DMA reads, which no mapping names. The round of an unrolled loop picks
///   the chips in `args` instead.
///
/// `args` is the source, then its place in a tensor, a [`Prefix`](super::Prefix) of its rows or the
/// route of its switch. A [`Fill`] stands where a source does, for one value in every place.
pub fn contramap<Dst, const BY: Transport, Order, Args>(
    device: &mut Device,
    args: Args,
) -> <Contramap<Dst, BY, Order> as Command<Args>>::Output
where
    Contramap<Dst, BY, Order>: Command<Args>,
{
    Contramap::new().execute(device, args)
}
