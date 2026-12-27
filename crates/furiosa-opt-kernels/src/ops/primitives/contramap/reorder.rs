//! Values that a pass of a Tensor Unit moves: reordered within a slice, copied around a ring of
//! slices, or turned from rows to columns.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Contramap, Prefix};
use crate::Module;
use crate::ops::primitives::method::{self, Direct, Main, Sub, TensorUnit, TransferMethod};
use crate::tensor::mapping::Packet;

/// Reorders the values of every slice on `Main`, read in the order of `E`.
impl<'a, D: MaterializableScalar, X: M, C: M, S: M, Source: M, E: M>
    Module<DmTensorView<'a, D, X, C, S, Source>>
    for Contramap<DmTensor<D, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, X, C, S, Source>,
    ) -> Self::Output {
        device
            .main
            .begin(source)
            .fetch::<m![{ E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .collect::<m![{ E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .commit_trim::<m![{ E } % ({ Symbol<Packet<D>> })]>()
            .commit()
    }
}

/// Into a part of a tensor, whose elements `Place` are those of `E`.
impl<'a, 'b, D: MaterializableScalar, X: M, C: M, S: M, Source: M, E: M, Place: M>
    Module<(
        DmTensorView<'a, D, X, C, S, Source>,
        DmTensorViewMut<'b, D, X, C, S, Place>,
    )> for Contramap<DmTensor<D, X, C, S, E>, Direct<Main>>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (source, place): (
            DmTensorView<'a, D, X, C, S, Source>,
            DmTensorViewMut<'b, D, X, C, S, Place>,
        ),
    ) {
        device
            .main
            .begin(source)
            .fetch::<m![{ E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .collect::<m![{ E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .commit_trim::<m![{ E } % ({ Symbol<Packet<D>> })]>()
            .commit_view(place);
    }
}

/// Fills contraction registers with the first rows of `Row`, a number known at run time. The rest
/// keep what they held.
impl<'a, D: MaterializableScalar, X: M, C: M, S: M, Source: M, Lane: M, E: M, Row: M>
    Module<(DmTensorView<'a, D, X, C, S, Source>, Prefix<Row>)>
    for Contramap<TrfTensor<D, X, C, S, Lane, E>, Direct<Sub>>
{
    type Output = TrfTensor<D, X, C, S, Lane, E>;

    fn forward(
        &self,
        device: &mut Device,
        (source, count): (DmTensorView<'a, D, X, C, S, Source>, Prefix<Row>),
    ) -> Self::Output {
        device
            .sub
            .begin(source)
            .fetch::<m![{ Lane }, { E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .collect::<m![{ Lane }, { E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .to_trf_prefix::<Row, _, _>(count.0)
    }
}

/// A route of `Unit` by which every slice of a ring of `N` takes the packets that one of them holds.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Ring<const N: usize, Unit: TensorUnit>(PhantomData<Unit>);

impl<const N: usize, Unit: TensorUnit> method::sealed::Sealed for Ring<N, Unit> {}
impl<const N: usize, Unit: TensorUnit> TransferMethod for Ring<N, Unit> {}

impl<'a, const N: usize, const T: Tu, Unit, D, X: M, C: M, S: M, Held: M, Source: M, E: M>
    Module<DmTensorView<'a, D, X, C, Held, Source>>
    for Contramap<DmTensor<D, X, C, S, E>, Ring<N, Unit>>
where
    D: MaterializableScalar,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, X, C, Held, Source>,
    ) -> Self::Output {
        Unit::context(device)
            .begin(source)
            .fetch::<m![{ E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .switch::<S, m![{ E } / ({ Symbol<Packet<D>> })]>(SwitchConfig::CustomBroadcast {
                ring_size: N,
            })
            .collect::<m![{ E } / ({ Symbol<Packet<D>> })], m![{ E } % ({ Symbol<Packet<D>> })]>()
            .commit_trim::<m![{ E } % ({ Symbol<Packet<D>> })]>()
            .commit()
    }
}

/// The pass of `Unit` that turns `[Outer, Row, Column]`, read row by row, into its columns: a packet
/// of `Row` leaves as one value of each of its rows. A source without `Row` or `Column` repeats.
pub struct Turn<Outer, Row, Column, Unit: TensorUnit>(
    PhantomData<fn() -> (Outer, Row, Column, Unit)>,
);

impl<Outer, Row, Column, Unit: TensorUnit> Clone for Turn<Outer, Row, Column, Unit> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Outer, Row, Column, Unit: TensorUnit> Copy for Turn<Outer, Row, Column, Unit> {}

impl<Outer, Row, Column, Unit: TensorUnit> Default for Turn<Outer, Row, Column, Unit> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<Outer, Row, Column, Unit: TensorUnit> method::sealed::Sealed
    for Turn<Outer, Row, Column, Unit>
{
}

impl<Outer: 'static, Row: 'static, Column: 'static, Unit: TensorUnit> TransferMethod
    for Turn<Outer, Row, Column, Unit>
{
}

/// Values of `D` a turn reads a packet.
#[derive(Clone, Debug)]
struct Wide<D>(PhantomData<D>);

impl<D: Scalar> AxisName for Wide<D> {
    const NAME: Ident = Ident::new("TurnWide");
    const SIZE: usize = if D::BITS == 32 { 8 } else { 16 };
}

/// Values of `D` it writes a packet: eight bytes.
#[derive(Clone, Debug)]
struct Tall<D>(PhantomData<D>);

impl<D: Scalar> AxisName for Tall<D> {
    const NAME: Ident = Ident::new("TurnTall");
    const SIZE: usize = 64 / D::BITS;
}

type Read<Outer, Row, Column, D> = m![{ Outer }, { Row } / ({ Symbol<Wide<D>> }), { Column }];
type Written<Outer, Row, Column, D> = m![
    { Outer },
    { Row } / ({ Symbol<Wide<D>> }),
    { Column } / ({ Symbol<Tall<D>> }),
    { Row } % ({ Symbol<Wide<D>> })
];

impl<'a, const T: Tu, D, X: M, C: M, S: M, Source: M, E: M, Outer: M, Row: M, Column: M, Unit>
    Module<DmTensorView<'a, D, X, C, S, Source>>
    for Contramap<DmTensor<D, X, C, S, E>, Turn<Outer, Row, Column, Unit>>
where
    D: MaterializableScalar,
    Unit: TensorUnit<Context = TuContext<T>>,
    Turn<Outer, Row, Column, Unit>: TransferMethod,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        source: DmTensorView<'a, D, X, C, S, Source>,
    ) -> Self::Output {
        turn::<T, D, X, C, S, Source, Outer, Row, Column>(Unit::context(device), source).commit()
    }
}

/// Into a part of a tensor, whose elements `Place` are those of `E`.
impl<
    'a,
    'b,
    const T: Tu,
    D,
    X: M,
    C: M,
    S: M,
    Source: M,
    E: M,
    Outer: M,
    Row: M,
    Column: M,
    Unit,
    Place: M,
>
    Module<(
        DmTensorView<'a, D, X, C, S, Source>,
        DmTensorViewMut<'b, D, X, C, S, Place>,
    )> for Contramap<DmTensor<D, X, C, S, E>, Turn<Outer, Row, Column, Unit>>
where
    D: MaterializableScalar,
    Unit: TensorUnit<Context = TuContext<T>>,
    Turn<Outer, Row, Column, Unit>: TransferMethod,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (source, place): (
            DmTensorView<'a, D, X, C, S, Source>,
            DmTensorViewMut<'b, D, X, C, S, Place>,
        ),
    ) {
        turn::<T, D, X, C, S, Source, Outer, Row, Column>(Unit::context(device), source)
            .commit_view(place);
    }
}

#[allow(clippy::type_complexity)]
fn turn<
    'l,
    const T: Tu,
    D: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Outer: M,
    Row: M,
    Column: M,
>(
    unit: &'l mut TuContext<T>,
    source: DmTensorView<'l, D, X, C, S, Source>,
) -> CommitTrimTensor<
    'l,
    T,
    D,
    X,
    C,
    S,
    Written<Outer, Row, Column, D>,
    m![{ Column } % ({ Symbol<Tall<D>> })],
> {
    unit.begin(source)
        .fetch::<Read<Outer, Row, Column, D>, m![{ Row } % ({ Symbol<Wide<D>> })]>()
        .collect::<Read<Outer, Row, Column, D>, m![{ Row } % ({ Symbol<Wide<D>> }) # ({ Symbol<Packet<D>> })]>()
        .transpose::<Written<Outer, Row, Column, D>, m![{ Column } % ({ Symbol<Tall<D>> }) # ({ Symbol<Packet<D>> })]>()
        .commit_trim::<m![{ Column } % ({ Symbol<Tall<D>> })]>()
}
