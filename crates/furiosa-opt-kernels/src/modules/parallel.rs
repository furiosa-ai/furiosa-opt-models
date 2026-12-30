//! Tensor-parallel linear layers: row split followed by an all-reduce. A column split needs no
//! layer of its own: its weight's mapping holds each chip's columns.

use crate::Module;
use crate::functional::linear::collective::AllReduce;
use crate::tensor::memory::Transfer;
use crate::tensor::parallel::{Parallel, Parallelism};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Sums chip-local partial products of the input columns into a replicated output.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct RowParallel<L, P: Parallelism = Parallel<1>> {
    pub operation: L,
    pub placement: PhantomData<P>,
}

impl<L, P: Parallelism> RowParallel<L, P> {
    pub const fn new(operation: L) -> Self {
        Self {
            operation,
            placement: PhantomData,
        }
    }
}

impl<I, O, Y, L, P: Parallelism> Module<I> for RowParallel<L, P>
where
    L: Module<I, Output = O>,
    AllReduce<P>: Module<O, Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, input: I) -> Self::Output {
        let partial = self.operation.forward(&mut *device, input);
        AllReduce::<P>::default().forward(device, partial)
    }
}
