//! Tiles moved by `Tdma` into tensors the caller keeps, one command a tile.

use furiosa_opt_std::prelude::*;

use crate::Module;

/// Copies tile `.1` of a DM tensor's leading element axis to a tensor of its own in HBM.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct StageTile;

impl<D: MaterializableScalar, Chips: M, C: M, S: M, Cap: AxisName, I: M, E: M>
    Module<(
        &DmTensor<D, Chips, C, S, Pair<Symbol<Cap>, I>>,
        usize,
        &mut HbmTensor<D, Chips, E>,
    )> for StageTile
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (from, at, to): (
            &DmTensor<D, Chips, C, S, Pair<Symbol<Cap>, I>>,
            usize,
            &mut HbmTensor<D, Chips, E>,
        ),
    ) -> Self::Output {
        from.view()
            .tile::<m![Cap], 1, m![Cap = 1 # Cap, { I }]>(at)
            .to_hbm_view(&mut device.tdma, to.view_mut());
    }
}

/// Writes a DM tensor as tile `.2` of an HBM tensor's leading axis.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct StoreTile;

impl<D: MaterializableScalar, Chips: M, C: M, S: M, E: M, Cap: AxisName, I: M>
    Module<(
        &DmTensor<D, Chips, C, S, E>,
        &mut HbmTensor<D, Chips, Pair<Symbol<Cap>, I>>,
        usize,
    )> for StoreTile
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (from, to, at): (
            &DmTensor<D, Chips, C, S, E>,
            &mut HbmTensor<D, Chips, Pair<Symbol<Cap>, I>>,
            usize,
        ),
    ) -> Self::Output {
        from.view().to_hbm_view(
            &mut device.tdma,
            to.view_mut()
                .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { I }]>(at),
        );
    }
}

/// Reads tile `.2` of an HBM tensor's leading axis into the same tile of a DM tensor.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LoadTile;

impl<D: MaterializableScalar, Chips: M, C: M, S: M, Cap: AxisName, I: M, J: M>
    Module<(
        &HbmTensor<D, Chips, Pair<Symbol<Cap>, I>>,
        &mut DmTensor<D, Chips, C, S, Pair<Symbol<Cap>, J>>,
        usize,
    )> for LoadTile
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (from, to, at): (
            &HbmTensor<D, Chips, Pair<Symbol<Cap>, I>>,
            &mut DmTensor<D, Chips, C, S, Pair<Symbol<Cap>, J>>,
            usize,
        ),
    ) -> Self::Output {
        from.view()
            .tile::<m![Cap], 1, m![Cap = 1 # Cap, { I }]>(at)
            .to_dm_view(
                &mut device.tdma,
                to.view_mut()
                    .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { J }]>(at),
            );
    }
}

/// Reads an HBM tensor into tile `.2` of a DM tensor's leading element axis.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LandTile;

impl<D: MaterializableScalar, Chips: M, C: M, S: M, Cap: AxisName, E: M, J: M>
    Module<(
        &HbmTensor<D, Chips, E>,
        &mut DmTensor<D, Chips, C, S, Pair<Symbol<Cap>, J>>,
        usize,
    )> for LandTile
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (from, to, at): (
            &HbmTensor<D, Chips, E>,
            &mut DmTensor<D, Chips, C, S, Pair<Symbol<Cap>, J>>,
            usize,
        ),
    ) -> Self::Output {
        from.view().to_dm_view(
            &mut device.tdma,
            to.view_mut()
                .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { J }]>(at),
        );
    }
}
