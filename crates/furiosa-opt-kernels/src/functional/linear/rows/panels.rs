//! Apply the existing projection tile to a prompt-sized row buffer.

use super::{InDm, KeptOutputs, LiveProjection, PassOutputs, Result, RowBlock, Rows, Sink, Source};
use crate::functional::linear::panels::{Count, FeatureBlock, FeaturePanels, read};
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Store projected panel rows in contiguous feature blocks of width `Block`.
pub(crate) type Block<T> = Symbol<RowBlock<T>>;
type N<R, T> = Symbol<Count<R, T>>;
type Write<R, T> = m![{ N<R, T> } = 1 #{!} ({ N<R, T> }), { Block<T> }];
type BlockedPanel<W, H, T, C> = HbmTensor<bf16, C, FeatureBlock<W, H, T>>;
pub(crate) type PromptRows<R, W, C> = HbmTensor<bf16, C, m![R, W]>;
type RowPanel<T, W, C> = HbmTensor<bf16, C, m![T, W]>;

impl<I: AxisName, O: AxisName, H: AxisName, R: AxisName, T: AxisName, C: M> Source<I, O, T, C>
    for FeaturePanels<I, H, R, T, C>
{
    type Envelope = R;
    type Order = <BlockedPanel<I, H, T, C> as Source<I, O, T, C>>::Order;

    fn to_dm(&self, device: &mut Device, panel: usize, landed: &mut InDm<I, O, T, C, Self::Order>) {
        const { assert!(RowBlock::<T>::SIZE == T::SIZE) };
        // SAFETY: a panel is contiguous in memory and holds whole feature chunks.
        let input: BlockedPanel<I, H, T, C> = unsafe {
            self.view()
                .tile::<m![{ N<R, T> }], 1, m![{ N<R, T> } = 1 # ({ N<R, T> }), { FeatureBlock<I, H, T> }]>(panel)
                .alias()
        };
        <BlockedPanel<I, H, T, C> as Source<I, O, T, C>>::to_dm(&input, device, 0, landed);
    }
}

struct Input<'a, R: AxisName, I: AxisName, T: AxisName, C: M>(
    &'a PromptRows<R, I, C>,
    core::marker::PhantomData<T>,
);
pub(crate) struct Output<'a, R: AxisName, O: AxisName, T: AxisName, C: M>(
    &'a mut PromptRows<R, O, C>,
    core::marker::PhantomData<T>,
);

impl<I: AxisName, O: AxisName, R: AxisName, T: AxisName, C: M> Source<I, O, T, C>
    for Input<'_, R, I, T, C>
{
    type Envelope = R;
    type Order = <RowPanel<T, I, C> as Source<I, O, T, C>>::Order;

    fn to_dm(&self, device: &mut Device, panel: usize, landed: &mut InDm<I, O, T, C, Self::Order>) {
        const { assert!(RowBlock::<T>::SIZE == T::SIZE) };
        <RowPanel<T, I, C> as Source<I, O, T, C>>::to_dm(
            &read::<R, T, _, _, _>(self.0, panel),
            device,
            0,
            landed,
        );
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, T: AxisName, C: M> Sink<bf16, I, O, T, C>
    for Output<'_, R, O, T, C>
{
    type Envelope = R;
    type Order = Rows<I, O, T>;

    fn store(
        &mut self,
        device: &mut Device,
        projected: &Result<bf16, I, O, T, C, Self::Order>,
        (panel, pass): (usize, usize),
    ) {
        type Pass<I, O, T> = Symbol<PassOutputs<I, O, T>>;
        const { assert!(RowBlock::<T>::SIZE == T::SIZE) };
        // SAFETY: the panel and row axes split contiguous row-major storage.
        let rows = unsafe {
            self.0
                .view_mut()
                .reshape::<C, m![{ N<R, T> }, { Block<T> }, O]>()
        };
        let target = rows
            .tile::<m![{ N<R, T> }], 1, m![{ Write<R, T> }, O]>(panel)
            .tile::<m![O / ({ Pass<I, O, T> })], 1, m![
                { Write<R, T> },
                O / ({ Pass<I, O, T> }) = 1 #{!} (O / ({ Pass<I, O, T> })),
                O % ({ Pass<I, O, T> })
            ]>(pass);
        contramap::<_, { Transport::Tdma }, (), _>(device, (projected.view(), target));
    }
}

/// Store a pass's slice-local feature groups contiguously across the rows.
impl<I: AxisName, O: AxisName, H: AxisName, R: AxisName, T: AxisName, C: M> Sink<bf16, I, O, T, C>
    for FeaturePanels<O, H, R, T, C>
{
    type Envelope = R;
    type Order = Rows<I, O, T>;

    fn store(
        &mut self,
        device: &mut Device,
        projected: &Result<bf16, I, O, T, C, Self::Order>,
        (panel, pass): (usize, usize),
    ) {
        const {
            assert!(RowBlock::<T>::SIZE == T::SIZE);
            assert!(KeptOutputs::<I, O, T>::SIZE == H::SIZE);
        }
        self.store_features::<I, Self::Order>(device, projected, (panel, pass));
    }
}

impl<O: AxisName, H: AxisName, R: AxisName, T: AxisName, C: M> FeaturePanels<O, H, R, T, C> {
    fn store_features<I: AxisName, E: M>(
        &mut self,
        device: &mut Device,
        projected: &Result<bf16, I, O, T, C, E>,
        (panel, pass): (usize, usize),
    ) {
        type Pass<I, O, T> = Symbol<PassOutputs<I, O, T>>;
        const {
            assert!(RowBlock::<T>::SIZE == T::SIZE);
            assert!(PassOutputs::<I, O, T>::SIZE.is_multiple_of(H::SIZE));
        }
        // SAFETY: passes split the feature chunks in order; the per-panel row order is unchanged.
        let rows = unsafe {
            self.view_mut().reshape::<C, m![
                { N<R, T> }, O / ({ Pass<I, O, T> }), O % ({ Pass<I, O, T> }) / ({ Symbol<H> }),
                { Block<T> }, O % ({ Symbol<H> }),
            ]>()
        };
        let target = rows
            .tile::<m![{ N<R, T> }], 1, m![
                { N<R, T> } = 1 #{!} ({ N<R, T> }),
                O / ({ Pass<I, O, T> }), O % ({ Pass<I, O, T> }) / ({ Symbol<H> }),
                { Block<T> }, O % ({ Symbol<H> }),
            ]>(panel)
            .tile::<m![O / ({ Pass<I, O, T> })], 1, m![
                { N<R, T> } = 1 #{!} ({ N<R, T> }),
                O / ({ Pass<I, O, T> }) = 1 #{!} (O / ({ Pass<I, O, T> })),
                O % ({ Pass<I, O, T> }) / ({ Symbol<H> }), { Block<T> }, O % ({ Symbol<H> }),
            ]>(pass);
        contramap::<_, { Transport::Tdma }, (), _>(device, (projected.view(), target));
    }
}

struct HeadOutput<'a, O: AxisName, H: AxisName, R: AxisName, T: AxisName, C: M>(
    &'a mut FeaturePanels<O, H, R, T, C>,
);

impl<I: AxisName, O: AxisName, H: AxisName, R: AxisName, T: AxisName, C: M> Sink<bf16, I, O, T, C>
    for HeadOutput<'_, O, H, R, T, C>
{
    type Envelope = R;
    type Order = <BlockedPanel<O, H, T, C> as Sink<bf16, I, O, T, C>>::Order;

    fn store(
        &mut self,
        device: &mut Device,
        projected: &Result<bf16, I, O, T, C, Self::Order>,
        at: (usize, usize),
    ) {
        const {
            assert!(RowBlock::<T>::SIZE == T::SIZE);
            assert!(KeptOutputs::<I, O, T>::SIZE.is_multiple_of(H::SIZE));
        }
        self.0
            .store_features::<I, Self::Order>(device, projected, at);
    }
}

/// The live rows, each its heads in order, through `weight`.
pub(crate) fn project_heads<I, O, Heads, Head, R, T, C>(
    device: &mut Device,
    input: &Live<HbmTensor<bf16, C, m![R, Heads, Head]>, R, T>,
    weight: &HbmTensor<bf16, C, m![O, I]>,
) -> Live<PromptRows<R, O, C>, R, T>
where
    I: AxisName,
    O: AxisName,
    Heads: AxisName,
    Head: AxisName,
    R: AxisName,
    T: AxisName,
    C: M + 'static,
{
    const { assert!(I::SIZE == Heads::SIZE * Head::SIZE) };
    // SAFETY: I == Heads * Head flattens each row's contiguous heads into columns.
    let flat: PromptRows<R, I, C> =
        unsafe { input.value().view().relabel::<C, m![R, I]>().alias() };
    input.with(linear_from::<I, O, R, T, C, _>(
        device,
        weight,
        &Input(&flat, PhantomData::<T>),
        &input.with(()),
    ))
}

pub(crate) fn blocked<I, O, H, R, T, C, X>(
    device: &mut Device,
    weight: &HbmTensor<bf16, C, m![O, I]>,
    input: &X,
    work: &Live<(), R, T>,
) -> FeaturePanels<O, H, R, T, C>
where
    I: AxisName,
    O: AxisName,
    H: AxisName,
    R: AxisName,
    T: AxisName,
    C: M,
    X: Source<I, O, T, C, Envelope = R>,
{
    let mut output = FeaturePanels::<O, H, R, T, C>::new();
    project(device, weight, input, work, &mut HeadOutput(&mut output));
    output
}

pub(crate) fn linear_from<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    T: AxisName,
    C: M,
    X: Source<I, O, T, C, Envelope = R>,
>(
    device: &mut Device,
    weight: &HbmTensor<bf16, C, m![O, I]>,
    input: &X,
    work: &Live<(), R, T>,
) -> PromptRows<R, O, C> {
    let mut output = PromptRows::<R, O, C>::new();
    project(
        device,
        weight,
        input,
        work,
        &mut Output(&mut output, core::marker::PhantomData::<T>),
    );
    output
}

fn project<I, O, R, T, C, X, Y>(
    device: &mut Device,
    weight: &HbmTensor<bf16, C, m![O, I]>,
    input: &X,
    work: &Live<(), R, T>,
    output: &mut Y,
) where
    I: AxisName,
    O: AxisName,
    R: AxisName,
    T: AxisName,
    C: M,
    X: Source<I, O, T, C, Envelope = R>,
    Y: Sink<bf16, I, O, T, C, Envelope = R>,
{
    LiveProjection::<I, O, T, C, ()>::new(weight, &()).prefix::<bf16, _, _, _, _, _>(
        device,
        input,
        work.with(()),
        output,
    );
}

pub(crate) fn swiglu<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    T: AxisName,
    C: M,
    X: Source<I, O, T, C, Envelope = R>,
>(
    device: &mut Device,
    gate: &HbmTensor<bf16, C, m![O, I]>,
    up: &HbmTensor<bf16, C, m![O, I]>,
    input: &X,
    work: &Live<(), R, T>,
) -> FeaturePanels<O, KeptOutputs<I, O, T>, R, T, C> {
    let mut output = FeaturePanels::new();
    LiveProjection::<I, O, T, C, ()>::new(gate, &()).swiglu_prefix(
        device,
        up,
        input,
        work,
        &mut output,
    );
    output
}
