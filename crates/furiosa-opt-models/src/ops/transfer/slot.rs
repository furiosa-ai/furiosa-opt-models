//! Outer-axis DM slot read/write, `Scaled` code extraction, and `StagedCount` TDMA staging ports.

use furiosa_opt_std::prelude::*;

use super::{Transfer, check_dm_bounds};
use crate::Op;
use crate::ops::method::{Direct, Main, Tdma};
use crate::ops::scaled::{ScaleFormat, Scaled};
use crate::schedule::position::{DeviceScalarCount, StagedCount};
use crate::tensor::mapping::Packet;

pub fn check_slot(index: usize, cap: usize) {
    assert!(
        index < cap,
        "DM slot index {index} out of bounds for capacity {cap}"
    );
}

/// Writes one flit-aligned inner payload into slot `index` along outer axis `Cap` of an owned DM
/// tensor, returning the updated tensor (`alias [0, 0]`).
impl<'a, D, X, C, S, Cap, Inner>
    Op<(
        DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a DmTensor<D, X, C, S, Inner>,
    )> for Transfer<DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>, Direct<Main>>
where
    D: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    Cap: AxisName,
    Inner: M,
{
    type Output = DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, index, src): (
            DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>,
            usize,
            &'a DmTensor<D, X, C, S, Inner>,
        ),
    ) -> Self::Output {
        check_dm_bounds::<C, S>();
        const {
            assert!(Cap::SIZE > 0, "DM slot axis must be non-empty");
            assert!(
                Inner::SIZE > 0 && Inner::SIZE.is_multiple_of(Packet::<D>::SIZE),
                "DM slot write requires a flit-aligned inner payload"
            );
        }
        type Time<D, I> = m![{ I } / ({ Symbol<Packet<D>> })];
        type Pkt<D, I> = m![{ I } % ({ Symbol<Packet<D>> })];
        let view = dst
            .view_mut()
            .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { Inner }]>(index);
        device
            .main
            .begin(src.view())
            .fetch::<Time<D, Inner>, Pkt<D, Inner>>()
            .collect::<Time<D, Inner>, Pkt<D, Inner>>()
            .commit_trim::<Pkt<D, Inner>>()
            .commit_view(view);
        dst
    }
}

/// Reads slot `index` along outer axis `Cap` from a borrowed DM tensor on `Main`.
impl<'a, D, X, C, S, Cap, Inner> Op<(&'a DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>, usize)>
    for Transfer<DmTensor<D, X, C, S, Inner>, Direct<Main>>
where
    D: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    Cap: AxisName,
    Inner: M,
{
    type Output = DmTensor<D, X, C, S, Inner>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (&'a DmTensor<D, X, C, S, Pair<Symbol<Cap>, Inner>>, usize),
    ) -> Self::Output {
        check_dm_bounds::<C, S>();
        const {
            assert!(Cap::SIZE > 0, "DM slot axis must be non-empty");
            assert!(
                Inner::SIZE > 0 && Inner::SIZE.is_multiple_of(Packet::<D>::SIZE),
                "DM slot read requires a flit-aligned inner payload"
            );
        }
        type Time<D, I> = m![{ I } / ({ Symbol<Packet<D>> })];
        type Pkt<D, I> = m![{ I } % ({ Symbol<Packet<D>> })];
        let view = src
            .view()
            .tile::<m![Cap], 1, m![Cap = 1 # Cap, { Inner }]>(index)
            .unpad::<m![Cap = 1, { Inner }]>();
        device
            .main
            .begin(view)
            .fetch::<Time<D, Inner>, Pkt<D, Inner>>()
            .collect::<Time<D, Inner>, Pkt<D, Inner>>()
            .commit_trim::<Pkt<D, Inner>>()
            .commit()
    }
}

/// Extracts and redistributes the codes tensor from a `Scaled` DM pair via TDMA.
impl<'a, D, Sc, X, SrcC, SrcS, SrcE, DstC, DstS, DstE, F>
    Op<&'a Scaled<DmTensor<D, X, SrcC, SrcS, SrcE>, Sc, F>>
    for Transfer<DmTensor<D, X, DstC, DstS, DstE>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    SrcC: M,
    SrcS: M,
    SrcE: M,
    DstC: M,
    DstS: M,
    DstE: M,
    F: ScaleFormat,
{
    type Output = DmTensor<D, X, DstC, DstS, DstE>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a Scaled<DmTensor<D, X, SrcC, SrcS, SrcE>, Sc, F>,
    ) -> Self::Output {
        Op::forward(self, device, &input.codes)
    }
}

/// Stages a checked non-negative HBM `i32` count vector into `StagedCount` via TDMA so both
/// `Quote` and `Eval` can bind dynamic loop bounds to the actual SSA count producer.
impl<'a, X, E> Op<&'a HbmTensor<i32, X, Symbol<E>>> for Transfer<StagedCount<Symbol<E>>, Tdma>
where
    X: M,
    E: AxisName,
{
    type Output = StagedCount<Symbol<E>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a HbmTensor<i32, X, Symbol<E>>,
    ) -> Self::Output {
        let mut values = Vec::with_capacity(E::SIZE);
        for i in 0..E::SIZE {
            let cell = input.view().tile::<m![E], 1, m![E = 1 # E]>(i);
            values.push(cell.to_spm(&mut device.tdma));
        }
        StagedCount::new(values)
    }
}

impl<'a, X, E> Op<(&'a HbmTensor<i32, X, Symbol<E>>, usize)> for Transfer<DeviceScalarCount, Tdma>
where
    X: M,
    E: AxisName,
{
    type Output = DeviceScalarCount;

    fn forward(
        &self,
        device: &mut Device,
        (input, index): (&'a HbmTensor<i32, X, Symbol<E>>, usize),
    ) -> Self::Output {
        const {
            assert!(
                E::SIZE > 0,
                "DeviceScalarCount source axis must be non-empty"
            )
        };
        let cell = input.view().tile::<m![E], 1, m![E = 1 # E]>(index);
        DeviceScalarCount::new(cell.to_spm(&mut device.tdma))
    }
}

impl<'a, X, Elem> Op<&'a HbmTensor<i32, X, Elem>> for Transfer<DeviceScalarCount, Tdma>
where
    X: M,
    Elem: M,
{
    type Output = DeviceScalarCount;

    fn forward(&self, device: &mut Device, input: &'a HbmTensor<i32, X, Elem>) -> Self::Output {
        const {
            assert!(
                Elem::SIZE == 1,
                "unindexed DeviceScalarCount transfer requires a 1-element HBM tensor"
            );
        }
        DeviceScalarCount::new(input.view().to_spm(&mut device.tdma))
    }
}

impl<'a> Op<&'a HbmScalar<i32>> for Transfer<DeviceScalarCount, Tdma> {
    type Output = DeviceScalarCount;

    fn forward(&self, device: &mut Device, input: &'a HbmScalar<i32>) -> Self::Output {
        DeviceScalarCount::new(input.to_spm(&mut device.tdma))
    }
}
