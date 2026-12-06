//! Apply a row norm at the projection's panel or head layout.

use super::{Blocked, Chunk, Element, Spread};
use crate::Op;
use crate::ops::index::panels::{Count, FeaturePanels, read};
use crate::ops::rotary::NormalizedHeads;
use crate::tensor::live::BlockPrefix;
use furiosa_opt_std::prelude::*;

type Rows<R, W, C> = HbmTensor<bf16, C, m![R, W]>;
type N<R, T> = Symbol<Count<R, T>>;
type NormPanel<W, T, C> = Spread<W, T, C>;

/// Apply an existing norm on row panels and leave each result in contiguous feature blocks.
pub(crate) fn normalize<R: AxisName, T: AxisName, C: M, W: AxisName>(
    device: &mut Device,
    norm: &impl for<'a> Op<&'a NormPanel<W, T, C>, Output = NormPanel<W, T, C>>,
    input: &Rows<R, W, C>,
    work: &BlockPrefix<(), R, T>,
) -> FeaturePanels<W, Chunk<W>, R, T, C> {
    let mut output = FeaturePanels(HbmTensor::new());
    for panel in 0..work.blocks() {
        let rows = read::<R, T, _, _, _>(input, panel);
        let rows: NormPanel<W, T, C> = rows.to_dm(&mut device.tdma);
        let normalized = norm.forward(device, &rows);
        normalized.view().to_hbm_view(
            &mut device.tdma,
            output.0.view_mut().tile::<m![{ N<R, T> }], 1, m![
                { N<R, T> } = 1 #{!} ({ N<R, T> }), { Blocked<W, T> },
            ]>(panel),
        );
    }
    output
}

/// Projected heads in the feature-block layout read directly by normalization.
pub(crate) type ProjectedHeads<R, Heads, H, T, C> =
    HbmTensor<bf16, C, m![{ N<R, T> }, Heads, { Blocked<H, T> }]>;

/// Normalize a panel whose feature blocks already hold all rows for one head.
pub(crate) fn blocked_heads<R: AxisName, Heads: AxisName, H: AxisName, T: AxisName, C: M>(
    device: &mut Device,
    norm: &impl for<'a> Op<&'a NormPanel<H, T, C>, Output = NormPanel<H, T, C>>,
    input: &ProjectedHeads<R, Heads, H, T, C>,
    panel: usize,
) -> NormalizedHeads<Heads, T, H, C> {
    let input = input
        .view()
        .tile::<m![{ N<R, T> }], 1, m![{ N<R, T> } = 1 # ({ N<R, T> }), Heads, { Blocked<H, T> }]>(
            panel,
        );
    heads(device, norm, |device, head| {
        input
            .clone()
            .tile::<m![Heads], 1, m![
                { N<R, T> } = 1 # ({ N<R, T> }), Heads = 1 # Heads, { Blocked<H, T> },
            ]>(head)
            .to_dm(&mut device.tdma)
    })
}

/// Normalize a panel whose rows hold consecutive whole heads.
pub(crate) fn row_major_heads<
    R: AxisName,
    T: AxisName,
    C: M,
    W: AxisName,
    Heads: AxisName,
    H: AxisName,
>(
    device: &mut Device,
    norm: &impl for<'a> Op<&'a NormPanel<H, T, C>, Output = NormPanel<H, T, C>>,
    input: &Rows<R, W, C>,
    panel: usize,
) -> NormalizedHeads<Heads, T, H, C> {
    const { assert!(W::SIZE == Heads::SIZE * H::SIZE) };
    // SAFETY: every projected row holds consecutive whole heads.
    let input = unsafe { read::<R, T, _, _, _>(input, panel).reshape::<C, m![T, Heads, H]>() };
    heads(device, norm, |device, head| {
        input
            .view()
            .tile::<m![Heads], 1, m![T, Heads = 1 # Heads, H]>(head)
            .to_dm(&mut device.tdma)
    })
}

fn heads<Heads: AxisName, H: AxisName, T: AxisName, C: M>(
    device: &mut Device,
    norm: &impl for<'a> Op<&'a NormPanel<H, T, C>, Output = NormPanel<H, T, C>>,
    mut read: impl FnMut(&mut Device, usize) -> NormPanel<H, T, C>,
) -> NormalizedHeads<Heads, T, H, C> {
    let mut output = NormalizedHeads::<Heads, T, H, C>::new();
    for at in 0..Heads::SIZE {
        let rows = read(device, at);
        let normalized = norm.forward(device, &rows);
        normalized.view().to_dm_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<m![Heads], 1, m![Heads = 1 #{!} Heads, { Element<H, T> }]>(at),
        );
    }
    output
}
