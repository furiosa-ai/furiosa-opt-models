//! Concatenation and selection of contiguous token rows and feature columns.
use crate::Module;
use crate::tensor::memory::Rows;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

#[derive(Clone, Debug)]
pub struct Sum<A, B>(PhantomData<(A, B)>);

impl<A: AxisName, B: AxisName> AxisName for Sum<A, B> {
    const NAME: Ident = Ident::new("Sum");
    const SIZE: usize = A::SIZE + B::SIZE;
}

#[derive(Clone, Copy, DeviceSend)]
pub struct Concat;

impl<W: AxisName, A: AxisName, B: AxisName> Module<(&Rows<f32, A, W>, &Rows<f32, B, W>)>
    for Concat
{
    type Output = Rows<f32, Sum<A, B>, W>;

    fn forward(&self, _: &mut Device, _: (&Rows<f32, A, W>, &Rows<f32, B, W>)) -> Self::Output {
        todo!("NPU concatenation of contiguous token rows, first input before second")
    }
}

#[derive(DeviceSend)]
pub struct Split<A, B>(pub PhantomData<(A, B)>);

impl<A, B> Clone for Split<A, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<A, B> Copy for Split<A, B> {}

impl<A, B> Default for Split<A, B> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<W: AxisName, A: AxisName, B: AxisName> Module<&Rows<f32, Sum<A, B>, W>> for Split<A, B> {
    type Output = (Rows<f32, A, W>, Rows<f32, B, W>);

    fn forward(&self, _: &mut Device, _: &Rows<f32, Sum<A, B>, W>) -> Self::Output {
        todo!("NPU split of contiguous token rows at the first sequence length")
    }
}

#[derive(DeviceSend)]
pub struct Suffix<A, B>(pub PhantomData<(A, B)>);

impl<A, B> Clone for Suffix<A, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<A, B> Copy for Suffix<A, B> {}

impl<A, B> Default for Suffix<A, B> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<W: AxisName, A: AxisName, B: AxisName> Module<(&Rows<f32, Sum<A, B>, W>, ())>
    for Suffix<A, B>
{
    type Output = Rows<f32, B, W>;

    fn forward(&self, _: &mut Device, _: (&Rows<f32, Sum<A, B>, W>, ())) -> Self::Output {
        todo!("NPU selection of the rows following a statically sized prefix")
    }
}

#[derive(DeviceSend)]
pub struct Columns<Output>(pub PhantomData<Output>);

impl<Output> Clone for Columns<Output> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Output> Copy for Columns<Output> {}

impl<Output> Default for Columns<Output> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<A: AxisName, B: AxisName, R: AxisName, Output: AxisName>
    Module<(&Rows<f32, R, A>, &Rows<f32, R, B>)> for Columns<Output>
{
    type Output = Rows<f32, R, Output>;

    fn forward(&self, _: &mut Device, _: (&Rows<f32, R, A>, &Rows<f32, R, B>)) -> Self::Output {
        const { assert!(Output::SIZE == A::SIZE + B::SIZE) };
        todo!("NPU feature concatenation, first input columns before second")
    }
}
