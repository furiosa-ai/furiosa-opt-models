//! Row contractions over checked contiguous prefixes or runtime intervals of a tiled gather.

use super::{
    Bs, Chunked, InDm, Lines, Matrix, Offset, Passes, Register, Result, Rounding, RowBlock, Sink,
    Source, Weight,
};
use crate::Module;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Sub};
use crate::tensor::live::{BlockPrefix, Live};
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
    /// Contract only a checked prefix, keeping the allocation's row geometry and coefficient
    /// layout. Fixed alternating buffers preserve the static contraction pipeline with a runtime
    /// block count; an empty prefix touches neither source nor destination.
    pub(crate) fn prefix<D, LE, RE, X, Y, U>(
        &self,
        device: &mut Device,
        rows: &X,
        work: BlockPrefix<(), X::Envelope, U>,
        output: &mut Y,
    ) where
        D: Rounding,
        LE: M,
        RE: M,
        X: Source<I, O, R, Chips, Order = LE>,
        Y: Sink<D, I, O, R, Chips, Envelope = X::Envelope, Order = RE>,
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
        work: BlockPrefix<(), X::Envelope, U>,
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
        D: Rounding,
        LE: M,
        RE: M,
        X: Source<I, O, R, Chips, Order = LE>,
        Y: Sink<D, I, O, R, Chips, Envelope = X::Envelope, Order = RE>,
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
                Contramap::<TrfTensor<_, _, _, _, _, _>, Direct<Sub>>::new()
                    .forward(device, landed.view())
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
