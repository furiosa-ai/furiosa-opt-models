//! Tensor-parallel linear layers: row split followed by an all-reduce, or rows split over the
//! chips gathered before, or exchanged for column parts after, the layer. A column split needs no
//! layer of its own: its weight's mapping holds each chip's columns.

use crate::Module;
use crate::ops::functional::collective::{AllGather, AllReduce, Exchange, InTiles, Whole};
use crate::tensor::parallel::{Parallel, Parallelism as Placement, Replicated};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Sums chip-local partial products of the input columns into a replicated output.
#[derive(DeviceSend)]
pub struct RowParallel<L, P: Placement = Parallel<1>> {
    pub operation: L,
    pub placement: PhantomData<P>,
}

impl<L, P: Placement> RowParallel<L, P> {
    pub const fn new(operation: L) -> Self {
        Self {
            operation,
            placement: PhantomData,
        }
    }
}

impl<I, O, Y, L, P: Placement> Module<I> for RowParallel<L, P>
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
#[derive(DeviceSend)]
pub struct Gathered<L, P: Placement, Strategy = Whole> {
    pub operation: L,
    pub placement: PhantomData<(P, Strategy)>,
}

impl<L, P: Placement, Strategy> Gathered<L, P, Strategy> {
    pub const fn new(operation: L) -> Self {
        Self {
            operation,
            placement: PhantomData,
        }
    }
}

/// Every chip already holds every row.
impl<'x, X, L, const N: usize, Strategy> Module<&'x X> for Gathered<L, Replicated<N>, Strategy>
where
    L: Module<&'x X>,
{
    type Output = L::Output;

    fn forward(&self, device: &mut Device, input: &'x X) -> Self::Output {
        self.operation.forward(device, input)
    }
}

impl<'x, X, Y, O, L, const N: usize> Module<&'x X> for Gathered<L, Parallel<N>>
where
    Parallel<N>: Placement,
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
    Parallel<N>: Placement,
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
#[derive(DeviceSend)]
pub struct Exchanged<L, P: Placement> {
    pub operation: L,
    pub placement: PhantomData<P>,
}

impl<L, P: Placement> Exchanged<L, P> {
    pub const fn new(operation: L) -> Self {
        Self {
            operation,
            placement: PhantomData,
        }
    }
}

/// Every chip already holds every head of every row.
impl<'x, X, L, const N: usize> Module<&'x X> for Exchanged<L, Replicated<N>>
where
    L: Module<&'x X>,
{
    type Output = L::Output;

    fn forward(&self, device: &mut Device, input: &'x X) -> Self::Output {
        self.operation.forward(device, input)
    }
}

impl<'x, X, Y, O, L, const N: usize> Module<&'x X> for Exchanged<L, Parallel<N>>
where
    Parallel<N>: Placement,
    Exchange<Parallel<N>>: for<'a> Module<&'a X, Output = Y>,
    L: for<'a> Module<&'a Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &'x X) -> Self::Output {
        let exchanged = Exchange::<Parallel<N>>::default().forward(&mut *device, input);
        self.operation.forward(device, &exchanged)
    }
}
