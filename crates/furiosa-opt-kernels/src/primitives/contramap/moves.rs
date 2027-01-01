//! Moves whose destination is the type of what they are bound to: `let rows: Rows = dma(device,
//! &table)`.

use furiosa_opt_std::prelude::*;

use super::{Contramap, Fill};
use crate::primitives::Command;
use crate::primitives::hardware::engine::{Prefix, Transport};

/// A transfer between memories by the tensor DMA.
#[inline]
pub(crate) fn dma<Dst, Source>(device: &mut Device, source: Source) -> Dst
where
    Contramap<Dst, { Transport::Tdma }>: Command<Source, Output = Dst>,
{
    Contramap::new().execute(device, source)
}

/// A tensor, or a part of one, into a part of a tensor of data memory; the rest keeps its values.
#[inline]
pub(crate) fn fill<D: MaterializableScalar, X: M, C: M, S: M, E: M, Source>(
    device: &mut Device,
    source: Source,
    into: DmTensorViewMut<'_, D, X, C, S, E>,
) where
    Contramap<DmTensor<D, X, C, S, E>, { Transport::Tdma }>:
        for<'a> Command<(Source, DmTensorViewMut<'a, D, X, C, S, E>), Output = ()>,
{
    Contramap::<DmTensor<D, X, C, S, E>, { Transport::Tdma }>::new()
        .execute(device, (source, into));
}

/// A tensor of data memory into the registers of its own slices, by `Sub`.
#[inline]
pub(crate) fn hold<Dst, Source>(device: &mut Device, source: Source) -> Dst
where
    Contramap<Dst, { Transport::Direct(Tu::Sub) }>: Command<Source, Output = Dst>,
{
    Contramap::new().execute(device, source)
}

/// The first `count` of the rows `Row` in data memory. What lies past them is not written.
#[inline]
pub(crate) fn load_first<D: MaterializableScalar, X: M, C: M, S: M, E: M, Row: M>(
    device: &mut Device,
    source: HbmTensorView<'_, D, X, impl M>,
    count: usize,
) -> DmTensor<D, X, C, S, E> {
    let mut out = DmTensor::new();
    fill_first::<_, _, _, _, _, Row>(device, source, count, out.view_mut());
    out
}

/// [`load_first`] into a part of data memory.
#[inline]
pub(crate) fn fill_first<D: MaterializableScalar, X: M, C: M, S: M, E: M, Row: M>(
    device: &mut Device,
    source: HbmTensorView<'_, D, X, impl M>,
    count: usize,
    into: DmTensorViewMut<'_, D, X, C, S, E>,
) {
    let rows = Prefix::<Row>::new(count);
    Contramap::<DmTensor<D, X, C, S, E>, { Transport::Tdma }>::new()
        .execute(device, (source, rows, into));
}

/// A part of a tensor into a part of one of HBM; the rest keeps its values.
#[inline]
pub(crate) fn put<D: MaterializableScalar, X: M, E: M, Source>(
    device: &mut Device,
    source: Source,
    into: HbmTensorViewMut<'_, D, X, E>,
) where
    Contramap<HbmTensor<D, X, E>, { Transport::Tdma }>:
        for<'a> Command<(Source, HbmTensorViewMut<'a, D, X, E>), Output = ()>,
{
    Contramap::<HbmTensor<D, X, E>, { Transport::Tdma }>::new().execute(device, (source, into));
}

/// One constant value in every place of a part of data memory, by `Sub`.
#[inline]
pub(crate) fn set<const BITS: u32, D: MaterializableScalar, X: M, C: M, S: M, E: M>(
    device: &mut Device,
    value: Fill<BITS>,
    into: DmTensorViewMut<'_, D, X, C, S, E>,
) {
    Contramap::<DmTensor<D, X, C, S, E>, { Transport::Direct(Tu::Sub) }>::new()
        .execute(device, (value, into));
}

/// One I32 word in every place of a part of data memory, by `Sub`.
#[inline]
pub(crate) fn set_word<X: M, C: M, S: M, E: M>(
    device: &mut Device,
    value: i32,
    mut into: DmTensorViewMut<'_, i32, X, C, S, E>,
) {
    into.memset(value, &mut device.sub);
}

/// The first `count` of the rows `Row` in HBM. What lies past them is not written.
#[inline]
pub(crate) fn store_first<E: M, Row: M, D: MaterializableScalar, X: M>(
    device: &mut Device,
    source: DmTensorView<'_, D, X, impl M, impl M, impl M>,
    count: usize,
) -> HbmTensor<D, X, E> {
    let mut out = HbmTensor::new();
    let rows = Prefix::<Row>::new(count);
    Contramap::<HbmTensor<D, X, E>, { Transport::Tdma }>::new()
        .execute(device, (source, rows, out.view_mut()));
    out
}

/// A tensor of data memory into the registers of the slices that its destination names, by `Sub`.
#[inline]
pub(crate) fn switch_hold<Dst, Source>(device: &mut Device, source: Source) -> Dst
where
    Contramap<Dst, { Transport::Switch(Tu::Sub) }>: Command<Source, Output = Dst>,
{
    Contramap::new().execute(device, source)
}

/// A part of a tensor of data memory as a tensor of HBM.
#[inline]
pub(crate) fn to_hbm<E: M, D: MaterializableScalar, X: M>(
    device: &mut Device,
    source: DmTensorView<'_, D, X, impl M, impl M, impl M>,
) -> HbmTensor<D, X, E> {
    let mut out = HbmTensor::new();
    put(device, source, out.view_mut());
    out
}

/// Part `wave` of a table.
#[inline]
pub(crate) fn wave_of<D: MaterializableScalar, X: M, W: AxisName, E: M>(
    table: &HbmTensor<D, X, Pair<Symbol<W>, E>>,
    wave: usize,
) -> HbmTensorView<'_, D, X, m![W = 1 # W, { E }]> {
    table.view().tile::<m![W], 1, m![W = 1 # W, { E }]>(wave)
}
