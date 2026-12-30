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
        copy::<BY, _, _, _, _, _, _, _>(device, input.view(), dst.view_mut());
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
        copy::<BY, _, _, _, _, _, _, _>(device, source, into);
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
        check_dm_bounds::<C, S>();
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
        check_dm_bounds::<C, S>();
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

/// Between the HBM of one chip or of several.
pub(super) fn copy<
    const BY: Transport,
    D: MaterializableScalar,
    SX: M,
    SE: M,
    From,
    X: M,
    E: M,
    To,
>(
    device: &mut Device,
    source: HbmTensorView<'_, D, SX, SE, CurrentBackend, From>,
    into: HbmTensorViewMut<'_, D, X, E, CurrentBackend, To>,
) {
    const {
        assert!(
            matches!(BY, Transport::Tdma | Transport::Pdma),
            "a DMA copies between HBM buffers"
        );
    }
    if const { matches!(BY, Transport::Pdma) } {
        source.to_hbm_view(&mut device.pdma, into);
    } else {
        source.to_hbm_view(&mut device.tdma, into);
    }
}

pub(super) fn check_dm_bounds<Cluster: M, Slice: M>() {
    const {
        assert!(
            Cluster::SIZE <= 2 && Slice::SIZE <= SLICES,
            "DM destination exceeds cluster/slice hardware bounds"
        );
    }
}
