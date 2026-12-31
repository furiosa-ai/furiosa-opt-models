//! Apply the existing projection tile to a prompt-sized row buffer.

use super::{InDm, KeptOutputs, Load, PassOutputs, Projection, Result, RowBlock, Rows, Store};
use crate::functional::activation::Swiglu;
use crate::functional::linear::Linear;
use crate::functional::linear::panels::{Count, FeatureBlock, FeaturePanels};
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

impl<I: AxisName, O: AxisName, H: AxisName, R: AxisName, T: AxisName, C: M> Load<I, O, T, C>
    for FeaturePanels<I, H, R, T, C>
{
    type Envelope = R;
    type Order = <BlockedPanel<I, H, T, C> as Load<I, O, T, C>>::Order;

    fn stage(&self, device: &mut Device, panel: usize, landed: &mut InDm<I, O, T, C, Self::Order>) {
        const { assert!(RowBlock::<T>::SIZE == T::SIZE) };
        // SAFETY: a panel is contiguous in memory and holds whole feature chunks.
        let input: BlockedPanel<I, H, T, C> = unsafe {
            self.view()
                .tile::<m![{ N<R, T> }], 1, m![{ N<R, T> } = 1 # ({ N<R, T> }), { FeatureBlock<I, H, T> }]>(panel)
                .alias()
        };
        <BlockedPanel<I, H, T, C> as Load<I, O, T, C>>::stage(&input, device, 0, landed);
    }
}

struct Input<'a, R: AxisName, I: AxisName, T: AxisName, C: M>(
    &'a PromptRows<R, I, C>,
    core::marker::PhantomData<T>,
);
pub(crate) struct PanelOut<'a, R: AxisName, O: AxisName, T: AxisName, C: M>(
    &'a mut PromptRows<R, O, C>,
    core::marker::PhantomData<T>,
);

impl<I: AxisName, O: AxisName, R: AxisName, T: AxisName, C: M> Load<I, O, T, C>
    for Input<'_, R, I, T, C>
{
    type Envelope = R;
    type Order = <RowPanel<T, I, C> as Load<I, O, T, C>>::Order;

    fn stage(&self, device: &mut Device, panel: usize, landed: &mut InDm<I, O, T, C, Self::Order>) {
        const { assert!(RowBlock::<T>::SIZE == T::SIZE) };
        <RowPanel<T, I, C> as Load<I, O, T, C>>::stage(
            &Count::<R, T>::read(self.0, panel),
            device,
            0,
            landed,
        );
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, T: AxisName, C: M> Store<bf16, I, O, T, C>
    for PanelOut<'_, R, O, T, C>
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
        let rows = self
            .0
            .view_mut()
            .relabel::<C, m![{ N<R, T> }, { Block<T> }, O]>();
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
impl<I: AxisName, O: AxisName, H: AxisName, R: AxisName, T: AxisName, C: M> Store<bf16, I, O, T, C>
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
        let rows = self.view_mut().relabel::<C, m![
            { N<R, T> }, O / ({ Pass<I, O, T> }), O % ({ Pass<I, O, T> }) / ({ Symbol<H> }),
            { Block<T> }, O % ({ Symbol<H> }),
        ]>();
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

impl<I: AxisName, O: AxisName, H: AxisName, R: AxisName, T: AxisName, C: M> Store<bf16, I, O, T, C>
    for HeadOutput<'_, O, H, R, T, C>
{
    type Envelope = R;
    type Order = <BlockedPanel<O, H, T, C> as Store<bf16, I, O, T, C>>::Order;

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

impl<I: AxisName, O: AxisName, R: AxisName, T: AxisName, C: M, X: Load<I, O, T, C, Envelope = R>>
    Swiglu
    for (
        &HbmTensor<bf16, C, m![O, I]>,
        &HbmTensor<bf16, C, m![O, I]>,
        &X,
        &Live<(), R, T>,
    )
{
    type Output = FeaturePanels<O, KeptOutputs<I, O, T>, R, T, C>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (gate, up, input, work) = self;
        let mut output = FeaturePanels::new();
        Projection::<I, O, T, C, ()>::new(gate, &()).gate(device, up, input, work, &mut output);
        output
    }
}

/// The live rows, each its heads in order.
impl<I, O, Heads, Head, R, T, C> Linear
    for (
        &Live<HbmTensor<bf16, C, m![R, Heads, Head]>, R, T>,
        &HbmTensor<bf16, C, m![O, I]>,
        &(),
    )
where
    I: AxisName,
    O: AxisName,
    Heads: AxisName,
    Head: AxisName,
    R: AxisName,
    T: AxisName,
    C: M + 'static,
{
    type Output = Live<PromptRows<R, O, C>, R, T>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, weight, bias) = self;
        const { assert!(I::SIZE == Heads::SIZE * Head::SIZE) };
        // SAFETY: I == Heads * Head flattens each row's contiguous heads into columns.
        let flat: PromptRows<R, I, C> =
            unsafe { input.value().view().relabel::<C, m![R, I]>().alias() };
        let mut output = PromptRows::<R, O, C>::new();
        Projection::<I, O, T, C, ()>::new(weight, bias).prefix::<bf16, _, _, _, _, _>(
            device,
            &Input(&flat, PhantomData::<T>),
            input.with(()),
            &mut PanelOut(&mut output, PhantomData::<T>),
        );
        input.with(output)
    }
}

/// The live rows of `input`'s panels, into panels of `H` features a block.
impl<I, O, Kept, H, R, T, C> Linear
    for (
        &Live<FeaturePanels<I, Kept, R, T, C>, R, T>,
        &HbmTensor<bf16, C, m![O, I]>,
        &(),
        &mut FeaturePanels<O, H, R, T, C>,
    )
where
    I: AxisName,
    O: AxisName,
    Kept: AxisName,
    H: AxisName,
    R: AxisName,
    T: AxisName,
    C: M,
{
    type Output = ();

    #[inline(always)]
    fn execute(self, device: &mut Device) {
        let (input, weight, bias, output) = self;
        Projection::<I, O, T, C, ()>::new(weight, bias).prefix::<bf16, _, _, _, _, _>(
            device,
            input.value(),
            input.with(()),
            &mut HeadOutput(output),
        );
    }
}

/// The live rows of `input`'s panels, into rows.
impl<I: AxisName, O: AxisName, H: AxisName, R: AxisName, T: AxisName, C: M> Linear
    for (
        &Live<FeaturePanels<I, H, R, T, C>, R, T>,
        &HbmTensor<bf16, C, m![O, I]>,
        &(),
    )
{
    type Output = Live<PromptRows<R, O, C>, R, T>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, weight, bias) = self;
        let mut output = PromptRows::<R, O, C>::new();
        Projection::<I, O, T, C, ()>::new(weight, bias).prefix::<bf16, _, _, _, _, _>(
            device,
            input.value(),
            input.with(()),
            &mut PanelOut(&mut output, PhantomData::<T>),
        );
        input.with(output)
    }
}
