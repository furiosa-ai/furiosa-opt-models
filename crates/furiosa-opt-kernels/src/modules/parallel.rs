//! Tensor-parallel linear layers: row split followed by an all-reduce, or rows split over the
//! chips gathered before, or exchanged for column parts after, the layer. A column split needs no
//! layer of its own: its weight's mapping holds each chip's columns.

use crate::Module;
use crate::ops::collective::{AllGather, AllReduce, Exchange, InTiles, Whole};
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

/// Gathers every chip's part of the input rows onto every chip, then computes chip-local output
/// columns of all the rows.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Gathered<L, P: Parallelism, Strategy = Whole> {
    pub operation: L,
    pub placement: PhantomData<(P, Strategy)>,
}

impl<L, P: Parallelism, Strategy> Gathered<L, P, Strategy> {
    pub const fn new(operation: L) -> Self {
        Self {
            operation,
            placement: PhantomData,
        }
    }
}

impl<'x, X, Y, O, L, const N: usize> Module<&'x X> for Gathered<L, Parallel<N>>
where
    Parallel<N>: Parallelism,
    AllGather<Parallel<N>>: for<'a> Module<&'a X, Output = Y>,
    L: for<'a> Module<&'a Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &'x X) -> Self::Output {
        let gathered = AllGather::<Parallel<N>>::default().forward(&mut *device, input);
        self.operation.forward(device, &gathered)
    }
}

impl<'x, X, Y, O, L, const N: usize, const T: usize, const K: usize, const HEAD: usize>
    Module<&'x X> for Gathered<L, Parallel<N>, InTiles<T, K, HEAD>>
where
    Parallel<N>: Parallelism,
    AllGather<Parallel<N>, InTiles<T, K, HEAD>>: for<'a> Module<&'a X, Output = Y>,
    L: for<'a> Module<&'a Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &'x X) -> Self::Output {
        let gathered =
            AllGather::<Parallel<N>, InTiles<T, K, HEAD>>::default().forward(&mut *device, input);
        self.operation.forward(device, &gathered)
    }
}

/// Exchanges each chip's columns of all the rows for all the columns of the chip's part of the
/// rows, then computes the part's output rows.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Exchanged<L, P: Parallelism> {
    pub operation: L,
    pub placement: PhantomData<P>,
}

impl<L, P: Parallelism> Exchanged<L, P> {
    pub const fn new(operation: L) -> Self {
        Self {
            operation,
            placement: PhantomData,
        }
    }
}

impl<'x, X, Y, O, L, const N: usize> Module<&'x X> for Exchanged<L, Parallel<N>>
where
    Parallel<N>: Parallelism,
    Exchange<Parallel<N>>: for<'a> Module<&'a X, Output = Y>,
    L: for<'a> Module<&'a Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &'x X) -> Self::Output {
        let exchanged = Exchange::<Parallel<N>>::default().forward(&mut *device, input);
        self.operation.forward(device, &exchanged)
    }
}
