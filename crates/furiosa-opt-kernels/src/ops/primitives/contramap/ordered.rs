//! [`Contramap`] through a Tensor Unit in the [`Packets`](crate::ops::primitives::Packets) that the
//! caller names. Values can widen on their way, as they do into registers.

use furiosa_opt_std::prelude::*;

use super::{Contramap, Prefix};
use crate::Module;
use crate::ops::primitives::fold::dot::products::Turned;
use crate::ops::primitives::method::{Main, Sub, TensorUnit};
use crate::ops::primitives::pass::{
    Alone, Beside, Call, Fetching, Interleaved, Looked, Order, Ordered, Routed, Sink, Switched,
};
use crate::tensor::mapping::Packet;

impl<'a, const T: Tu, Args, S, D, V, Chip: M, Cluster: M, Slice: M, Source: M, Elem: M, O, Unit>
    Module<Args> for Contramap<DmTensor<V, Chip, Cluster, Slice, Elem>, Ordered<O, Unit>>
where
    Args: Call<Alone, Inputs = DmTensorView<'a, D, Chip, Cluster, Slice, Source>, Sink = S>,
    S: Sink<T, V, Chip, Cluster, Slice, Elem>,
    D: MaterializableScalar + FetchCast<V>,
    V: MaterializableScalar,
    O: Order + Fetching<D>,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (source, sink) = args.split();
        sink.store(
            Unit::context(device)
                .begin(source)
                .fetch::<O::FetchTime, O::Fetch>()
                .fetch_cast::<V>()
                .collect::<O::Time, O::Packet>()
                .commit_trim::<O::Kept>(),
        )
    }
}

impl<'a, D, V: VeScalar, Chip: M, Cluster: M, Slice: M, Source: M, Elem: M, O>
    Module<DmTensorView<'a, D, Chip, Cluster, Slice, Source>>
    for Contramap<VrfTensor<V, Chip, Cluster, Slice, Elem>, Ordered<O, Sub>>
where
    D: MaterializableScalar + FetchCast<V>,
    O: Fetching<D>,
{
    type Output = VrfTensor<V, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<O::FetchTime, O::Fetch>()
            .fetch_cast::<V>()
            .collect::<O::Time, O::Packet>()
            .to_vrf()
    }
}

impl<
    'a,
    const T: Tu,
    D: MaterializableScalar,
    Lane: M,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    O,
    Unit,
> Module<DmTensorView<'a, D, Chip, Cluster, Slice, Source>>
    for Contramap<TrfTensor<D, Chip, Cluster, Slice, Lane, Elem>, Ordered<O, Unit>>
where
    O: Fetching<D>,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = TrfTensor<D, Chip, Cluster, Slice, Lane, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        Unit::context(device)
            .begin(source)
            .fetch::<O::FetchTime, O::Fetch>()
            .collect::<O::Time, O::Packet>()
            .to_trf()
    }
}

impl<
    'a,
    'b,
    const T: Tu,
    D: MaterializableScalar,
    Lane: M,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    O,
    Unit,
>
    Module<(
        DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
        DmTensorView<'b, D, Chip, Cluster, Slice, Source>,
    )>
    for Contramap<
        TrfTensor<D, Chip, Cluster, Slice, Lane, Elem>,
        Ordered<Interleaved<Axis, O>, Unit>,
    >
where
    O: Fetching<D>,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = TrfTensor<D, Chip, Cluster, Slice, Lane, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (
            DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
            DmTensorView<'b, D, Chip, Cluster, Slice, Source>,
        ),
    ) -> Self::Output {
        Unit::context(device)
            .begin_interleaved::<Axis, _, _, _, _, _>(left, right)
            .fetch::<O::FetchTime, O::Fetch>()
            .collect::<O::Time, O::Packet>()
            .to_trf()
    }
}

impl<
    'a,
    const T: Tu,
    Args,
    S,
    D: MaterializableScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    O,
    Time: M,
    Kept: M,
    Unit,
> Module<Args>
    for Contramap<DmTensor<D, Chip, Cluster, Slice, Elem>, Ordered<Turned<O, Time, Kept>, Unit>>
where
    Args: Call<Alone, Inputs = DmTensorView<'a, D, Chip, Cluster, Slice, Source>, Sink = S>,
    S: Sink<T, D, Chip, Cluster, Slice, Elem>,
    O: Fetching<D>,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (source, sink) = args.split();
        sink.store(
            Unit::context(device)
                .begin(source)
                .fetch::<O::FetchTime, O::Fetch>()
                .collect::<O::Time, O::Packet>()
                .transpose::<Time, m![{ Kept } # ({ Symbol<Packet<D>> })]>()
                .commit_trim::<Kept>(),
        )
    }
}

/// Fills the first `Row`s of contraction registers, a number known at run time.
impl<
    'a,
    const T: Tu,
    D: MaterializableScalar,
    Lane: M,
    Row: M,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    O,
    Unit,
>
    Module<(
        DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
        Prefix<Row>,
    )> for Contramap<TrfTensor<D, Chip, Cluster, Slice, Lane, Elem>, Ordered<O, Unit>>
where
    O: Fetching<D>,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = TrfTensor<D, Chip, Cluster, Slice, Lane, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (source, rows): (
            DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
            Prefix<Row>,
        ),
    ) -> Self::Output {
        Unit::context(device)
            .begin(source)
            .fetch::<O::FetchTime, O::Fetch>()
            .collect::<O::Time, O::Packet>()
            .to_trf_prefix::<Row, _, _>(rows.0)
    }
}

impl<
    'a,
    const T: Tu,
    Args,
    S,
    D: MaterializableScalar,
    To: M,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    O,
    Unit,
    Route,
> Module<Args> for Contramap<DmTensor<D, Chip, Cluster, To, Elem>, Routed<O, Unit>>
where
    Args:
        Call<Beside, Inputs = (DmTensorView<'a, D, Chip, Cluster, Slice, Source>, Route), Sink = S>,
    S: Sink<T, D, Chip, Cluster, To, Elem>,
    O: Fetching<D>,
    Route: Switched<O>,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let ((source, route), sink) = args.split();
        sink.store(
            Unit::context(device)
                .begin(source)
                .fetch::<O::FetchTime, O::Fetch>()
                .switch::<To, Route::Time>(route.config())
                .collect::<O::Time, O::Packet>()
                .commit_trim::<O::Kept>(),
        )
    }
}

impl<
    'a,
    D: MaterializableScalar,
    To: M,
    Lane: M,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    O,
    Route,
> Module<(DmTensorView<'a, D, Chip, Cluster, Slice, Source>, Route)>
    for Contramap<TrfTensor<D, Chip, Cluster, To, Lane, Elem>, Routed<O, Sub>>
where
    O: Fetching<D>,
    Route: Switched<O>,
{
    type Output = TrfTensor<D, Chip, Cluster, To, Lane, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (source, route): (DmTensorView<'a, D, Chip, Cluster, Slice, Source>, Route),
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<O::FetchTime, O::Fetch>()
            .switch::<To, Route::Time>(route.config())
            .collect::<O::Time, O::Packet>()
            .to_trf()
    }
}

impl<'a, D, V, Chip: M, Cluster: M, Slice: M, Source: M, Elem: M, O>
    Module<DmTensorView<'a, D, Chip, Cluster, Slice, Source>>
    for Contramap<DmTensor<V, Chip, Cluster, Slice, Elem>, Ordered<Looked<V, O>, Main>>
where
    D: MaterializableScalar + TableLookupCast<V>,
    V: MaterializableScalar,
    O: Fetching<D>,
{
    type Output = DmTensor<V, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        device
            .main
            .begin(source)
            .fetch::<O::FetchTime, O::Fetch>()
            .fetch_table_lookup::<V>()
            .collect::<O::Time, O::Packet>()
            .commit_trim::<O::Kept>()
            .commit()
    }
}

impl<'a, D, V: VeScalar, To: M, Chip: M, Cluster: M, Slice: M, Source: M, Elem: M, O, Route>
    Module<(DmTensorView<'a, D, Chip, Cluster, Slice, Source>, Route)>
    for Contramap<VrfTensor<V, Chip, Cluster, To, Elem>, Routed<O, Sub>>
where
    D: MaterializableScalar + FetchCast<V>,
    O: Fetching<D>,
    Route: Switched<O>,
{
    type Output = VrfTensor<V, Chip, Cluster, To, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (source, route): (DmTensorView<'a, D, Chip, Cluster, Slice, Source>, Route),
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<O::FetchTime, O::Fetch>()
            .fetch_cast::<V>()
            .switch::<To, Route::Time>(route.config())
            .collect::<O::Time, O::Packet>()
            .to_vrf()
    }
}
