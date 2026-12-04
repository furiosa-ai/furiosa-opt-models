//! Apply the existing projection tile to a prompt-sized row buffer.

use super::{Chips, Features, KeyPanel, PanelCount, Panels, Work};
use crate::ops::linear::rows::{
    InDm, Lines, LiveProjection, PassOutputs, Result, RowBlock, Rows, Sink, Source,
};
use furiosa_opt_std::prelude::*;

type Block = Symbol<RowBlock<KeyPanel>>;
type Read = m![PanelCount = 1 # PanelCount, { Block }];
type Write = m![PanelCount = 1 #{!} PanelCount, { Block }];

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

pub(super) fn linear<I: AxisName, O: AxisName>(
    device: &mut Device,
    weight: &HbmTensor<bf16, Chips, m![O, I]>,
    input: &Features<I>,
    work: &Work,
) -> Features<O> {
    let mut output = Features::<O>::new();
    LiveProjection::<I, O, KeyPanel, Chips, ()>::new(weight, &()).prefix::<bf16, _, _, _, _, _>(
        device,
        &Input(input),
        work.with(()),
        &mut Output(&mut output),
    );
    output
}

pub(super) fn swiglu<I: AxisName, O: AxisName>(
    device: &mut Device,
    gate: &HbmTensor<bf16, Chips, m![O, I]>,
    up: &HbmTensor<bf16, Chips, m![O, I]>,
    input: &Features<I>,
    work: &Work,
) -> Features<O> {
    let mut output = Features::<O>::new();
    LiveProjection::<I, O, KeyPanel, Chips, ()>::new(gate, &()).swiglu_prefix(
        device,
        up,
        &Input(input),
        work,
        &mut Output(&mut output),
    );
    output
}
