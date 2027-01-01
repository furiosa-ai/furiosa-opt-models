//! [`Transport::Tdma`] and [`Transport::Pdma`]: tensors and parts of them copied between memories.
//!
//! A view names a part by its mapping. A tile of a whole tensor is named by its index alone, and the
//! `tile` module resolves how many rows it holds.

use furiosa_opt_std::prelude::*;

use super::Contramap;
use crate::primitives::Command;
use crate::primitives::hardware::engine::{Prefix, SLICES, Transport};

mod tile;

impl<D: MaterializableScalar, SrcX: M, SrcE: M, X: M, E: M, const BY: Transport>
    Command<&HbmTensor<D, SrcX, SrcE>> for Contramap<HbmTensor<D, X, E>, BY>
{
    type Output = HbmTensor<D, X, E>;

    fn execute(self, device: &mut Device, input: &HbmTensor<D, SrcX, SrcE>) -> Self::Output {
        let mut dst = HbmTensor::new();
        Self::copy(device, input.view(), dst.view_mut());
        dst
    }
}

impl<'a, 'b, D: MaterializableScalar, SrcX: M, SrcE: M, From, X: M, E: M, To, const BY: Transport>
    Command<(
        HbmTensorView<'a, D, SrcX, SrcE, CurrentBackend, From>,
        HbmTensorViewMut<'b, D, X, E, CurrentBackend, To>,
    )> for Contramap<HbmTensor<D, X, E>, BY>
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (source, into): (
            HbmTensorView<'a, D, SrcX, SrcE, CurrentBackend, From>,
            HbmTensorViewMut<'b, D, X, E, CurrentBackend, To>,
        ),
    ) {
        Self::copy(device, source, into);
    }
}

/// Copies the first `Row`s, a number known at run time, into a tensor whose other rows keep their
/// values.
impl<'a, 'b, D, SrcX: M, SrcE: M, From, X: M, E: M, To, Row: M, const BY: Transport>
    Command<(
        HbmTensorView<'a, D, SrcX, SrcE, CurrentBackend, From>,
        Prefix<Row>,
        HbmTensorViewMut<'b, D, X, E, CurrentBackend, To>,
    )> for Contramap<HbmTensor<D, X, E>, BY>
where
    D: MaterializableScalar,
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (source, count, into): (
            HbmTensorView<'a, D, SrcX, SrcE, CurrentBackend, From>,
            Prefix<Row>,
            HbmTensorViewMut<'b, D, X, E, CurrentBackend, To>,
        ),
    ) {
        if const { Self::by_pcie() } {
            source.to_hbm_prefix::<Row, { Dma::Pcie }, _, _, _>(&mut device.pdma, into, count.0);
        } else {
            source.to_hbm_prefix::<Row, { Dma::Tensor }, _, _, _>(&mut device.tdma, into, count.0);
        }
    }
}

impl<D: MaterializableScalar, X: M, Source: M, C: M, S: M, E: M> Command<&HbmTensor<D, X, Source>>
    for Contramap<DmTensor<D, X, C, S, E>, { Transport::Tdma }>
{
    type Output = DmTensor<D, X, C, S, E>;

    fn execute(self, device: &mut Device, input: &HbmTensor<D, X, Source>) -> Self::Output {
        self.execute(device, input.view())
    }
}

impl<'a, D: MaterializableScalar, X: M, Source: M, C: M, S: M, E: M>
    Command<HbmTensorView<'a, D, X, Source>>
    for Contramap<DmTensor<D, X, C, S, E>, { Transport::Tdma }>
{
    type Output = DmTensor<D, X, C, S, E>;

    fn execute(self, device: &mut Device, source: HbmTensorView<'a, D, X, Source>) -> Self::Output {
        Self::check_bounds();
        source.to_dm(&mut device.tdma)
    }
}

impl<'a, 'b, D: MaterializableScalar, SrcX: M, Source: M, From, X: M, C: M, S: M, E: M>
    Command<(
        HbmTensorView<'a, D, SrcX, Source, CurrentBackend, From>,
        DmTensorViewMut<'b, D, X, C, S, E>,
    )> for Contramap<DmTensor<D, X, C, S, E>, { Transport::Tdma }>
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (source, into): (
            HbmTensorView<'a, D, SrcX, Source, CurrentBackend, From>,
            DmTensorViewMut<'b, D, X, C, S, E>,
        ),
    ) {
        source.to_dm_view(&mut device.tdma, into);
    }
}

/// The one value of a view, to decide by what the chip runs next.
impl<'a, X: M, E: M> Command<HbmTensorView<'a, i32, X, E>> for Contramap<i32, { Transport::Tdma }> {
    type Output = i32;

    fn execute(self, device: &mut Device, source: HbmTensorView<'a, i32, X, E>) -> i32 {
        source.to_spm(&mut device.tdma)
    }
}

impl<D: MaterializableScalar, X: M, C: M, S: M, Source: M, E: M>
    Command<&DmTensor<D, X, C, S, Source>> for Contramap<HbmTensor<D, X, E>, { Transport::Tdma }>
{
    type Output = HbmTensor<D, X, E>;

    fn execute(self, device: &mut Device, input: &DmTensor<D, X, C, S, Source>) -> Self::Output {
        input.to_hbm(&mut device.tdma)
    }
}

impl<'a, 'b, D: MaterializableScalar, SrcX: M, C: M, S: M, Source: M, X: M, E: M, To>
    Command<(
        DmTensorView<'a, D, SrcX, C, S, Source>,
        HbmTensorViewMut<'b, D, X, E, CurrentBackend, To>,
    )> for Contramap<HbmTensor<D, X, E>, { Transport::Tdma }>
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (source, into): (
            DmTensorView<'a, D, SrcX, C, S, Source>,
            HbmTensorViewMut<'b, D, X, E, CurrentBackend, To>,
        ),
    ) {
        source.to_hbm_view(&mut device.tdma, into);
    }
}

/// Stores the first rows into a tensor whose other rows keep their values.
impl<'a, 'b, D: MaterializableScalar, X: M, C: M, S: M, Source: M, E: M, To, Row: M>
    Command<(
        DmTensorView<'a, D, X, C, S, Source>,
        Prefix<Row>,
        HbmTensorViewMut<'b, D, X, E, CurrentBackend, To>,
    )> for Contramap<HbmTensor<D, X, E>, { Transport::Tdma }>
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (source, count, into): (
            DmTensorView<'a, D, X, C, S, Source>,
            Prefix<Row>,
            HbmTensorViewMut<'b, D, X, E, CurrentBackend, To>,
        ),
    ) {
        source.to_hbm_prefix::<Row, _, _, _>(&mut device.tdma, into, count.0);
    }
}

impl<D, SrcX, SrcC, SrcS, SrcE, X, C, S, E> Command<&DmTensor<D, SrcX, SrcC, SrcS, SrcE>>
    for Contramap<DmTensor<D, X, C, S, E>, { Transport::Tdma }>
where
    D: MaterializableScalar,
    SrcX: M,
    SrcC: M,
    SrcS: M,
    SrcE: M,
    X: M,
    C: M,
    S: M,
    E: M,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn execute(
        self,
        device: &mut Device,
        input: &DmTensor<D, SrcX, SrcC, SrcS, SrcE>,
    ) -> Self::Output {
        self.execute(device, input.view())
    }
}

impl<'a, D, SrcX, SrcC, SrcS, SrcE, X, C, S, E> Command<DmTensorView<'a, D, SrcX, SrcC, SrcS, SrcE>>
    for Contramap<DmTensor<D, X, C, S, E>, { Transport::Tdma }>
where
    D: MaterializableScalar,
    SrcX: M,
    SrcC: M,
    SrcS: M,
    SrcE: M,
    X: M,
    C: M,
    S: M,
    E: M,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn execute(
        self,
        device: &mut Device,
        source: DmTensorView<'a, D, SrcX, SrcC, SrcS, SrcE>,
    ) -> Self::Output {
        Self::check_bounds();
        let mut dst = DmTensor::new();
        source.to_dm_view(&mut device.tdma, dst.view_mut());
        dst
    }
}

impl<'a, 'b, D, SrcX, SrcC, SrcS, SrcE, X, C, S, E>
    Command<(
        DmTensorView<'a, D, SrcX, SrcC, SrcS, SrcE>,
        DmTensorViewMut<'b, D, X, C, S, E>,
    )> for Contramap<DmTensor<D, X, C, S, E>, { Transport::Tdma }>
where
    D: MaterializableScalar,
    SrcX: M,
    SrcC: M,
    SrcS: M,
    SrcE: M,
    X: M,
    C: M,
    S: M,
    E: M,
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (source, into): (
            DmTensorView<'a, D, SrcX, SrcC, SrcS, SrcE>,
            DmTensorViewMut<'b, D, X, C, S, E>,
        ),
    ) {
        source.to_dm_view(&mut device.tdma, into);
    }
}

impl<D: MaterializableScalar, X: M, E: M, Order, const BY: Transport>
    Contramap<HbmTensor<D, X, E>, BY, Order>
{
    /// Between the HBM of one chip or of several, `into` a view of the destination under any names.
    pub(super) fn copy<SX: M, SE: M, From, IX: M, IE: M, To>(
        device: &mut Device,
        source: HbmTensorView<'_, D, SX, SE, CurrentBackend, From>,
        into: HbmTensorViewMut<'_, D, IX, IE, CurrentBackend, To>,
    ) {
        if const { Self::by_pcie() } {
            source.to_hbm_view(&mut device.pdma, into);
        } else {
            source.to_hbm_view(&mut device.tdma, into);
        }
    }

    /// Which of the two engines that copy between HBM buffers `BY` is.
    const fn by_pcie() -> bool {
        match BY {
            Transport::Pdma => true,
            Transport::Tdma => false,
            _ => panic!("a DMA copies between HBM buffers"),
        }
    }
}

impl<D: Scalar, X: M, C: M, S: M, E: M, Order, const BY: Transport>
    Contramap<DmTensor<D, X, C, S, E>, BY, Order>
{
    /// Refuses a destination of more clusters or slices than a chip has.
    pub(super) fn check_bounds() {
        const {
            assert!(
                C::SIZE <= 2 && S::SIZE <= SLICES,
                "DM destination exceeds cluster/slice hardware bounds"
            );
        }
    }
}
