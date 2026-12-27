//! Features split between two chips: each half is sent once and landed beside the other.

use furiosa_opt_std::prelude::*;

use super::{Peer, Swap2};
use crate::Module;
use crate::ops::primitives::method::Pdma;

type From<Two> = m![{ Two } = 1 # 2];
type Into<Two> = m![{ Two } = 1 #{!} 2];

/// A tensor of this chip in HBM, and the other chip's.
#[derive(DeviceSend)]
pub struct Halves<D: Scalar, Chips: M, E: M> {
    pub own: HbmTensor<D, Chips, E>,
    pub peer: HbmTensor<D, Chips, E>,
}

/// Keeps `.0` and receives what the other chip sent: its `.1`, or its `.0` when there is none.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct SendHalves;

impl<D: MaterializableScalar, Chips: M, E: M>
    Module<(HbmTensor<D, Chips, E>, Option<HbmTensor<D, Chips, E>>)> for SendHalves
{
    type Output = Halves<D, Chips, E>;

    fn forward(
        &self,
        device: &mut Device,
        (own, away): (HbmTensor<D, Chips, E>, Option<HbmTensor<D, Chips, E>>),
    ) -> Self::Output {
        let swap = Peer::<Swap2, HbmTensor<D, Chips, E>, Pdma>::new();
        let peer = match away {
            Some(away) => swap.forward(device, &away),
            None => swap.forward(device, &own),
        };
        Halves { own, peer }
    }
}

/// Lands both chips' halves of the features in every slice group that multiplies them.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LandHalves;

impl<D: MaterializableScalar, Chips: M, C: M, B: M, Two: M, Part: M, T: AxisName, I: M>
    Module<(
        &Halves<D, Chips, m![{ Part }, T, { I }]>,
        &mut DmTensor<D, Chips, C, m![{ B }, { Two }, { Part }], m![T, { I }]>,
    )> for LandHalves
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (from, to): (
            &Halves<D, Chips, m![{ Part }, T, { I }]>,
            &mut DmTensor<D, Chips, C, m![{ B }, { Two }, { Part }], m![T, { I }]>,
        ),
    ) -> Self::Output {
        #[unroll]
        for chip in 0..2 {
            #[unroll]
            for other in 0..2 {
                let half = if other == 0 { &from.own } else { &from.peer };
                half.view()
                    .chip_tile::<Chips, 1, From<Chips>>(chip)
                    .to_dm_view(
                        &mut device.tdma,
                        to.view_mut()
                            .chip_tile::<Chips, 1, Into<Chips>>(chip)
                            .slice_tile::<Two, 1, m![{ B }, { Two } = 1 #{!} 2, { Part }]>(
                                (chip + other) % 2,
                            ),
                    );
            }
        }
    }
}

/// Writes the cluster that holds this chip's half to `.1`, and the other cluster to `.2`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct SplitHalves;

impl<D: MaterializableScalar, Chips: M, C: M, S: M, SrcE: M, E: M>
    Module<(
        &DmTensor<D, Chips, C, S, SrcE>,
        &mut HbmTensor<D, Chips, E>,
        &mut HbmTensor<D, Chips, E>,
    )> for SplitHalves
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (from, own, away): (
            &DmTensor<D, Chips, C, S, SrcE>,
            &mut HbmTensor<D, Chips, E>,
            &mut HbmTensor<D, Chips, E>,
        ),
    ) -> Self::Output {
        #[unroll]
        for chip in 0..2 {
            #[unroll]
            for kept in 0..2 {
                let to = if kept == 0 { &mut *away } else { &mut *own };
                from.view()
                    .chip_tile::<Chips, 1, From<Chips>>(chip)
                    .cluster_tile::<C, 1, From<C>>((chip + kept + 1) % 2)
                    .to_hbm_view(
                        &mut device.tdma,
                        to.view_mut().chip_tile::<Chips, 1, Into<Chips>>(chip),
                    );
            }
        }
    }
}
