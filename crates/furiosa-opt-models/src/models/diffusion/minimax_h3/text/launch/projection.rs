//! Apply the existing projection tile to a prompt-sized row buffer.

use super::{Chips, Features, KeyPanel, PanelCount, Panels, Work};
use crate::ops::linear::rows::{
    InDm, KeptOutputs, Lines, LiveProjection, PassOutputs, Result, RowBlock, Rows, Sink, Source,
};
use furiosa_opt_std::prelude::*;

type Block = Symbol<RowBlock<KeyPanel>>;
type Read = m![PanelCount = 1 # PanelCount, { Block }];
type Write = m![PanelCount = 1 #{!} PanelCount, { Block }];

type PanelFeatures<I, H> = m![I / ({ Symbol<H> }), KeyPanel, I % ({ Symbol<H> })];
type BlockedPanels<I, H> = HbmTensor<bf16, Chips, m![PanelCount, { PanelFeatures<I, H> }]>;
type BlockedPanel<I, H> = HbmTensor<bf16, Chips, PanelFeatures<I, H>>;

/// Prompt panels with contiguous rows for each feature chunk.
pub(super) struct FeaturePanels<I: AxisName, H: AxisName>(pub(super) BlockedPanels<I, H>);

impl<I: AxisName, O: AxisName, H: AxisName> Source<I, O, KeyPanel, Chips> for FeaturePanels<I, H> {
    type Order = <BlockedPanel<I, H> as Source<I, O, KeyPanel, Chips>>::Order;

    fn to_dm(
        &self,
        device: &mut Device,
        panel: usize,
        landed: &mut InDm<I, O, KeyPanel, Chips, Self::Order>,
    ) {
        // SAFETY: a panel is contiguous in memory and holds whole feature chunks.
        let input: BlockedPanel<I, H> = unsafe {
            self.0
                .view()
                .tile::<Panels, 1, m![PanelCount = 1 # PanelCount, { PanelFeatures<I, H> }]>(panel)
                .alias()
        };
        <BlockedPanel<I, H> as Source<I, O, KeyPanel, Chips>>::to_dm(&input, device, 0, landed);
    }
}

struct Input<'a, I: AxisName>(&'a Features<I>);
struct Output<'a, O: AxisName>(&'a mut Features<O>);

impl<I: AxisName, O: AxisName> Source<I, O, KeyPanel, Chips> for Input<'_, I> {
    type Order = Lines<I, O, KeyPanel>;

    fn to_dm(
        &self,
        device: &mut Device,
        panel: usize,
        landed: &mut InDm<I, O, KeyPanel, Chips, Self::Order>,
    ) {
        // SAFETY: the panel and row axes split contiguous row-major storage.
        let rows = unsafe {
            self.0
                .view()
                .reshape::<Chips, m![PanelCount, { Block }, I]>()
        };
        rows.tile::<Panels, 1, m![{ Read }, I]>(panel)
            .to_dm_view(&mut device.tdma, landed.view_mut());
    }
}

impl<I: AxisName, O: AxisName> Sink<bf16, I, O, KeyPanel, Chips> for Output<'_, O> {
    type Order = Rows<I, O, KeyPanel>;

    fn store(
        &mut self,
        device: &mut Device,
        projected: &Result<bf16, I, O, KeyPanel, Chips, Self::Order>,
        (panel, pass): (usize, usize),
    ) {
        type Pass<I, O> = Symbol<PassOutputs<I, O, KeyPanel>>;
        // SAFETY: the panel and row axes split contiguous row-major storage.
        let rows = unsafe {
            self.0
                .view_mut()
                .reshape::<Chips, m![PanelCount, { Block }, O]>()
        };
        let target = rows
            .tile::<Panels, 1, m![{ Write }, O]>(panel)
            .tile::<m![O / ({ Pass<I, O> })], 1, m![
                { Write },
                O / ({ Pass<I, O> }) = 1 #{!} (O / ({ Pass<I, O> })),
                O % ({ Pass<I, O> })
            ]>(pass);
        projected.view().to_hbm_view(&mut device.tdma, target);
    }
}

/// Store a pass's slice-local feature groups contiguously across the rows.
impl<I: AxisName, O: AxisName, H: AxisName> Sink<bf16, I, O, KeyPanel, Chips>
    for FeaturePanels<O, H>
{
    type Order = Rows<I, O, KeyPanel>;

    fn store(
        &mut self,
        device: &mut Device,
        projected: &Result<bf16, I, O, KeyPanel, Chips, Self::Order>,
        (panel, pass): (usize, usize),
    ) {
        const {
            assert!(KeptOutputs::<I, O, KeyPanel>::SIZE == H::SIZE);
        }
        self.store_features::<I, Self::Order>(device, projected, (panel, pass));
    }
}

impl<O: AxisName, H: AxisName> FeaturePanels<O, H> {
    fn store_features<I: AxisName, E: M>(
        &mut self,
        device: &mut Device,
        projected: &Result<bf16, I, O, KeyPanel, Chips, E>,
        (panel, pass): (usize, usize),
    ) {
        type Pass<I, O> = Symbol<PassOutputs<I, O, KeyPanel>>;
        const {
            assert!(PassOutputs::<I, O, KeyPanel>::SIZE.is_multiple_of(H::SIZE));
        }
        // SAFETY: passes split the feature chunks in order; the per-panel row order is unchanged.
        let rows = unsafe {
            self.0.view_mut().reshape::<Chips, m![
                PanelCount, O / ({ Pass<I, O> }), O % ({ Pass<I, O> }) / ({ Symbol<H> }),
                { Block }, O % ({ Symbol<H> }),
            ]>()
        };
        let target = rows
            .tile::<Panels, 1, m![
                PanelCount = 1 #{!} PanelCount,
                O / ({ Pass<I, O> }), O % ({ Pass<I, O> }) / ({ Symbol<H> }),
                { Block }, O % ({ Symbol<H> }),
            ]>(panel)
            .tile::<m![O / ({ Pass<I, O> })], 1, m![
                PanelCount = 1 #{!} PanelCount,
                O / ({ Pass<I, O> }) = 1 #{!} (O / ({ Pass<I, O> })),
                O % ({ Pass<I, O> }) / ({ Symbol<H> }), { Block }, O % ({ Symbol<H> }),
            ]>(pass);
        projected.view().to_hbm_view(&mut device.tdma, target);
    }
}

struct HeadOutput<'a, O: AxisName, H: AxisName>(&'a mut FeaturePanels<O, H>);

impl<I: AxisName, O: AxisName, H: AxisName> Sink<bf16, I, O, KeyPanel, Chips>
    for HeadOutput<'_, O, H>
{
    type Order = <BlockedPanel<O, H> as Sink<bf16, I, O, KeyPanel, Chips>>::Order;

    fn store(
        &mut self,
        device: &mut Device,
        projected: &Result<bf16, I, O, KeyPanel, Chips, Self::Order>,
        at: (usize, usize),
    ) {
        const {
            assert!(KeptOutputs::<I, O, KeyPanel>::SIZE.is_multiple_of(H::SIZE));
        }
        self.0
            .store_features::<I, Self::Order>(device, projected, at);
    }
}

pub(super) fn project_heads<I, O, H, X>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chips, m![O, I]>,
    input: &X,
    work: &Work,
) -> FeaturePanels<O, H>
where
    I: AxisName,
    O: AxisName,
    H: AxisName,
    X: Source<I, O, KeyPanel, Chips>,
{
    let mut output = FeaturePanels(HbmTensor::new());
    project(device, weight, input, work, &mut HeadOutput(&mut output));
    output
}

pub(super) fn linear<I: AxisName, O: AxisName>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chips, m![O, I]>,
    input: &Features<I>,
    work: &Work,
) -> Features<O> {
    linear_from(device, weight, &Input(input), work)
}

pub(super) fn linear_from<I: AxisName, O: AxisName, X: Source<I, O, KeyPanel, Chips>>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chips, m![O, I]>,
    input: &X,
    work: &Work,
) -> Features<O> {
    let mut output = Features::<O>::new();
    project(device, weight, input, work, &mut Output(&mut output));
    output
}

fn project<I, O, X, Y>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chips, m![O, I]>,
    input: &X,
    work: &Work,
    output: &mut Y,
) where
    I: AxisName,
    O: AxisName,
    X: Source<I, O, KeyPanel, Chips>,
    Y: Sink<bf16, I, O, KeyPanel, Chips>,
{
    LiveProjection::<I, O, KeyPanel, Chips, ()>::new(weight, &()).prefix::<bf16, _, _, _, _, _>(
        device,
        input,
        work.with(()),
        output,
    );
}

pub(super) fn swiglu<I: AxisName, O: AxisName, X: Source<I, O, KeyPanel, Chips>>(
    device: &mut Device,
    gate: &HbmTensor<bf16, Chips, m![O, I]>,
    up: &HbmTensor<bf16, Chips, m![O, I]>,
    input: &X,
    work: &Work,
) -> FeaturePanels<O, KeptOutputs<I, O, KeyPanel>> {
    let mut output = FeaturePanels(HbmTensor::new());
    LiveProjection::<I, O, KeyPanel, Chips, ()>::new(gate, &()).swiglu_prefix(
        device,
        up,
        input,
        work,
        &mut output,
    );
    output
}
