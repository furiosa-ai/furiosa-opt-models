//! Token sequences and feature columns joined and split.

use crate::Module;
use crate::functional::shape::Sum;
use crate::tensor::memory::Rows;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Token rows of two sequences in one, the first before the second.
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

/// A joined sequence as its two parts.
#[derive(DeviceSend)]
pub struct SplitRows<A, B>(pub PhantomData<(A, B)>);

impl<A, B> Clone for SplitRows<A, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<A, B> Copy for SplitRows<A, B> {}

impl<A, B> Default for SplitRows<A, B> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<W: AxisName, A: AxisName, B: AxisName> Module<&Rows<f32, Sum<A, B>, W>> for SplitRows<A, B> {
    type Output = (Rows<f32, A, W>, Rows<f32, B, W>);

    fn forward(&self, _: &mut Device, _: &Rows<f32, Sum<A, B>, W>) -> Self::Output {
        todo!("NPU split of contiguous token rows at the first sequence length")
    }
}

/// The rows of a joined sequence after its first part.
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

/// Feature columns of two inputs in one row, the first's before the second's.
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
