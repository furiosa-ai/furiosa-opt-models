//! Row contractions over checked contiguous prefixes or runtime intervals of a tiled gather.

use super::{Bs, Chunked, InDm, Load, Offset, Passes, Register, Result, RowBlock, Store, Weight};
use crate::functional::linear::Matrix;
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Row-tile projection with layout-specific coefficient storage for Live and grouped paths.
pub(crate) struct Projection<
    'a,
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    Bias,
    Out = bf16,
    W = HbmTensor<bf16, Chips, m![O, I]>,
> {
    pub(super) weight: &'a W,
    pub(super) bias: &'a Bias,
    rows: PhantomData<(I, O, R, Chips, Out)>,
}

impl<'a, I: AxisName, O: AxisName, R: AxisName, Chips: M, Bias, Out, W>
    Projection<'a, I, O, R, Chips, Bias, Out, W>
{
    pub(crate) const fn new(weight: &'a W, bias: &'a Bias) -> Self {
        Self {
            weight,
            bias,
            rows: PhantomData,
        }
    }
}

/// The storage layout determines how a row projection lands one weight slab.
pub(crate) trait Slab<I: AxisName, O: AxisName, R: AxisName, Chips: M> {
    fn slab(&self, device: &mut Device, pass: usize) -> Weight<I, O, R, Chips>;
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Slab<I, O, R, Chips>
    for HbmTensor<bf16, Chips, m![O, I]>
{
    fn slab(&self, device: &mut Device, pass: usize) -> Weight<I, O, R, Chips> {
        self.tile::<Chunked<I, O, R>>(device, pass)
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, Bias: Offset<I, O, R, Chips>, Out, W>
    Projection<'_, I, O, R, Chips, Bias, Out, W>
where
    W: Slab<I, O, R, Chips>,
{
    /// Every row of `rows`, block by block, into `output`.
    pub(crate) fn whole<D, LE, RE, X, Y>(&self, device: &mut Device, rows: &X, output: &mut Y)
    where
        D: CommitScalar<Lane = f32> + FetchCast<f32>,
        LE: M,
        RE: M,
        X: Load<I, O, R, Chips, Order = LE>,
        Y: Store<D, I, O, R, Chips, Order = RE>,
    {
        for pass in 0..<Passes<I, O, R> as AxisName>::SIZE {
            self.pass(
                device,
                rows,
                pass,
                |device: &mut Device, kept: &Result<D, I, O, R, Chips, RE>, block| {
                    output.store(device, kept, (block, pass))
                },
            );
        }
    }

    /// Weight pass `pass` over every block of `rows`, each block's result through `store`.
    pub(super) fn pass<D, LE, RE, X>(
        &self,
        device: &mut Device,
        rows: &X,
        pass: usize,
        mut store: impl FnMut(&mut Device, &Result<D, I, O, R, Chips, RE>, usize),
    ) where
        D: CommitScalar<Lane = f32> + FetchCast<f32>,
        LE: M,
        RE: M,
        X: Load<I, O, R, Chips, Order = LE>,
    {
        let fill = |device: &mut Device, in_dm: &InDm<I, O, R, Chips, LE>| {
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                in_dm.view(),
            )
        };
        let blocks = <Bs<R> as M>::SIZE;
        let mut first: InDm<I, O, R, Chips, LE> = DmTensor::new();
        let mut second: InDm<I, O, R, Chips, LE> = DmTensor::new();
        // Two results, so that a block contracts while the block before it is stored.
        let mut kept: Result<D, I, O, R, Chips, RE> = DmTensor::new();
        let mut held: Result<D, I, O, R, Chips, RE> = DmTensor::new();
        // The first rows are written ahead of the weight, which the first contraction waits for
        // anyway.
        rows.to_dm(device, 0, &mut first);
        if const { <Bs<R> as M>::SIZE > 1 } {
            rows.to_dm(device, 1, &mut second);
        }
        let slab: Weight<I, O, R, Chips> = self.weight.slab(device, pass);
        let offsets = self.bias.pass(device, pass);
        // Block b contracts while block b + 1 fills and block b + 2 arrives.
        for pair in 0..blocks / 2 {
            let block = 2 * pair;
            let register = fill(device, &first);
            Bias::contract::<D, RE>(device, (&slab, &offsets), &register, &mut kept);
            let next = fill(device, &second);
            rows.to_dm(device, (block + 2).min(blocks - 1), &mut first);
            store(device, &kept, block);
            Bias::contract::<D, RE>(device, (&slab, &offsets), &next, &mut held);
            rows.to_dm(device, (block + 3).min(blocks - 1), &mut second);
            store(device, &held, block + 1);
        }
        if const { <Bs<R> as M>::SIZE % 2 == 1 } {
            let register = fill(device, &first);
            Bias::contract::<D, RE>(device, (&slab, &offsets), &register, &mut kept);
            store(device, &kept, blocks - 1);
        }
    }

    /// Contract only a checked prefix, keeping the allocation's row geometry and coefficient
    /// layout. Fixed alternating buffers preserve the static contraction pipeline with a runtime
    /// block count; an empty prefix touches neither source nor destination.
    pub(crate) fn prefix<D, LE, RE, X, Y, U>(
        &self,
        device: &mut Device,
        rows: &X,
        work: Live<(), X::Envelope, U>,
        output: &mut Y,
    ) where
        D: CommitScalar<Lane = f32> + FetchCast<f32>,
        LE: M,
        RE: M,
        X: Load<I, O, R, Chips, Order = LE>,
        Y: Store<D, I, O, R, Chips, Envelope = X::Envelope, Order = RE>,
        U: AxisName,
    {
        self.run_prefix(
            device,
            rows,
            work,
            output,
            |device, pass| self.weight.slab(device, pass),
            |device, slab, offsets, register, result| {
                Bias::contract(device, (slab, offsets), register, result);
            },
        );
    }

    pub(super) fn run_prefix<D, LE, RE, X, Y, U, State>(
        &self,
        device: &mut Device,
        rows: &X,
        work: Live<(), X::Envelope, U>,
        output: &mut Y,
        mut prepare: impl FnMut(&mut Device, usize) -> State,
        mut block: impl FnMut(
            &mut Device,
            &mut State,
            &Bias::Pass,
            &Register<I, O, R, Chips>,
            &mut Result<D, I, O, R, Chips, RE>,
        ),
    ) where
        D: CommitScalar<Lane = f32> + FetchCast<f32>,
        LE: M,
        RE: M,
        X: Load<I, O, R, Chips, Order = LE>,
        Y: Store<D, I, O, R, Chips, Envelope = X::Envelope, Order = RE>,
        U: AxisName,
    {
        const {
            assert!(U::SIZE == RowBlock::<R>::SIZE);
        }
        let blocks = work.blocks();
        if blocks == 0 {
            return;
        }
        #[unroll]
        for pass in 0..<Passes<I, O, R> as AxisName>::SIZE {
            let mut first: InDm<I, O, R, Chips, LE> = DmTensor::new();
            let mut second: InDm<I, O, R, Chips, LE> = DmTensor::new();
            rows.to_dm(device, 0, &mut first);
            let mut state = prepare(device, pass);
            if blocks > 1 {
                rows.to_dm(device, 1, &mut second);
            }
            let offsets = self.bias.pass(device, pass);
            let mut kept: Result<D, I, O, R, Chips, RE> = DmTensor::new();
            let mut held: Result<D, I, O, R, Chips, RE> = DmTensor::new();
            let fill = |device: &mut Device, landed: &InDm<I, O, R, Chips, LE>| {
                contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    landed.view(),
                )
            };
            let last = blocks - 1;
            let register = fill(device, &first);
            block(device, &mut state, &offsets, &register, &mut kept);
            rows.to_dm(device, 2.min(last), &mut first);
            // Keep each buffer's role fixed through the loop, as in the static pipelined
            // contraction. Runtime parity chooses only the final store, not a destination
            // inside every iteration. The next contraction overlaps the previous store.
            for pair in 0..last / 2 {
                let at = 2 * pair + 1;
                let register = fill(device, &second);
                block(device, &mut state, &offsets, &register, &mut held);
                rows.to_dm(device, (at + 2).min(last), &mut second);
                output.store(device, &kept, (at - 1, pass));
                let register = fill(device, &first);
                block(device, &mut state, &offsets, &register, &mut kept);
                rows.to_dm(device, (at + 3).min(last), &mut first);
                output.store(device, &held, (at, pass));
            }
            if blocks % 2 == 0 {
                let register = fill(device, &second);
                block(device, &mut state, &offsets, &register, &mut held);
                output.store(device, &kept, (last - 1, pass));
                output.store(device, &held, (last, pass));
            } else {
                output.store(device, &kept, (last, pass));
            }
        }
    }
}
