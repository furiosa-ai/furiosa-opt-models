//! Apply the existing projection tile to a prompt-sized row buffer.

use super::{InDm, KeptOutputs, Load, PassOutputs, Projection, Result, RowBlock, Rows, Store};
use crate::functional::activation::Swiglu;
use crate::functional::linear::panels::{Count, FeatureBlock, FeaturePanels};
use crate::functional::linear::{Linear, linear};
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

    fn to_dm(&self, device: &mut Device, panel: usize, landed: &mut InDm<I, O, T, C, Self::Order>) {
        const { assert!(RowBlock::<T>::SIZE == T::SIZE) };
        // SAFETY: a panel is contiguous in memory and holds whole feature chunks.
        let input: BlockedPanel<I, H, T, C> = unsafe {
            self.view()
                .tile::<m![{ N<R, T> }], 1, m![{ N<R, T> } = 1 # ({ N<R, T> }), { FeatureBlock<I, H, T> }]>(panel)
                .alias()
        };
        <BlockedPanel<I, H, T, C> as Load<I, O, T, C>>::to_dm(&input, device, 0, landed);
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

impl<I: AxisName, O: AxisName, R: AxisName, T: AxisName, C: M> Load<I, O, T, C>
    for Input<'_, R, I, T, C>
{
    type Envelope = R;
    type Order = <RowPanel<T, I, C> as Load<I, O, T, C>>::Order;

    fn to_dm(&self, device: &mut Device, panel: usize, landed: &mut InDm<I, O, T, C, Self::Order>) {
        const { assert!(RowBlock::<T>::SIZE == T::SIZE) };
        <RowPanel<T, I, C> as Load<I, O, T, C>>::to_dm(
            &Count::<R, T>::read(self.0, panel),
            device,
            0,
            landed,
        );
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, T: AxisName, C: M> Store<bf16, I, O, T, C>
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
        Projection::<I, O, T, C, ()>::new(gate, &()).swiglu_prefix(
            device,
            up,
            input,
            work,
            &mut output,
        );
        output
    }
}

/// The live rows, each its heads in order, through `weight`.
impl<I, O, Heads, Head, R, T, C> Linear<Live<PromptRows<R, O, C>, R, T>>
    for (
        &Live<HbmTensor<bf16, C, m![R, Heads, Head]>, R, T>,
        &HbmTensor<bf16, C, m![O, I]>,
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
    #[inline(always)]
    fn execute(self, device: &mut Device) -> Live<PromptRows<R, O, C>, R, T> {
        let (input, weight) = self;
        const { assert!(I::SIZE == Heads::SIZE * Head::SIZE) };
        // SAFETY: I == Heads * Head flattens each row's contiguous heads into columns.
        let flat: PromptRows<R, I, C> =
            unsafe { input.value().view().relabel::<C, m![R, I]>().alias() };
        input.with(linear::<PromptRows<R, O, C>, _>(
            device,
            (&Input(&flat, PhantomData::<T>), &input.with(()), weight),
        ))
    }
}

impl<I, O, H, R, T, C, X> Linear<FeaturePanels<O, H, R, T, C>>
    for (&X, &Live<(), R, T>, &HbmTensor<bf16, C, m![O, I]>)
where
    I: AxisName,
    O: AxisName,
    H: AxisName,
    R: AxisName,
    T: AxisName,
    C: M,
    X: Load<I, O, T, C, Envelope = R>,
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> FeaturePanels<O, H, R, T, C> {
        let (input, work, weight) = self;
        let mut output = FeaturePanels::<O, H, R, T, C>::new();
        project(device, weight, input, work, &mut HeadOutput(&mut output));
        output
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, T: AxisName, C: M, X: Load<I, O, T, C, Envelope = R>>
    Linear<PromptRows<R, O, C>> for (&X, &Live<(), R, T>, &HbmTensor<bf16, C, m![O, I]>)
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> PromptRows<R, O, C> {
        let (input, work, weight) = self;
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
    X: Load<I, O, T, C, Envelope = R>,
    Y: Store<bf16, I, O, T, C, Envelope = R>,
{
    Projection::<I, O, T, C, ()>::new(weight, &()).prefix::<bf16, _, _, _, _, _>(
        device,
        input,
        work.with(()),
        output,
    );
}
