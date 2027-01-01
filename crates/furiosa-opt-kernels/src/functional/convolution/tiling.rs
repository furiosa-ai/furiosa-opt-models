//! How a dense convolution's work splits over a cluster's slices: input channels a packet, output
//! channels a slice, rows a slice and output slabs in turn, each the choice the slice's register
//! file and device memory allow.

use core::marker::PhantomData;
use core::mem;

use crate::primitives::hardware::engine::{SLICES, TRF};
use crate::tensor::prelude::*;

/// BF16 weights a slice's tensor register file holds.
const REGISTER: usize = TRF / mem::size_of::<bf16>();

/// Bytes of device memory a slice's columns, weights and results may take.
const MEMORY: usize = 384 * 1024;

/// Input channels a slice reduces: all of them up to sixteen.
#[derive(Clone, Debug)]
pub(crate) struct Narrow<In>(PhantomData<In>);

impl<In: AxisName> AxisName for Narrow<In> {
    const NAME: Ident = Ident::new("Narrow");
    const SIZE: usize = {
        assert!(In::SIZE == 8 || In::SIZE.is_multiple_of(16));
        if In::SIZE < 16 { In::SIZE } else { 16 }
    };
}

/// Output channels a slice computes: the most, in eights dividing `Out`, whose weights for one
/// part of the input channels fit the tensor register file.
#[derive(Clone, Debug)]
pub(crate) struct Outputs<Out, Tap>(PhantomData<(Out, Tap)>);

impl<Out: AxisName, Tap: AxisName> AxisName for Outputs<Out, Tap> {
    const NAME: Ident = Ident::new("Outputs");
    const SIZE: usize = {
        assert!(Out::SIZE.is_multiple_of(8));
        let mut block = Out::SIZE;
        while block * Tap::SIZE * 16 > REGISTER || Out::SIZE % block != 0 {
            block -= 8;
        }
        block
    };
}

/// Rows a slice computes: the fewest dividing the span that the slices left by the output blocks
/// and input parts cover.
#[derive(Clone, Debug)]
pub(crate) struct Group<In, Out, Tap, S>(PhantomData<(In, Out, Tap, S)>);

impl<In: AxisName, Out: AxisName, Tap: AxisName, S: AxisName> AxisName for Group<In, Out, Tap, S> {
    const NAME: Ident = Ident::new("Group");
    const SIZE: usize = {
        let others = Out::SIZE / Outputs::<Out, Tap>::SIZE * (In::SIZE / Narrow::<In>::SIZE);
        assert!(
            others <= SLICES,
            "the output blocks and input parts take more than a cluster"
        );
        let mut groups = SLICES / others;
        while S::SIZE % groups != 0 {
            groups -= 1;
        }
        S::SIZE / groups
    };
}

/// Output slabs a slice computes one after another: the fewest whose results and weights fit the
/// slice's device memory beside the columns, which every slab reads.
#[derive(Clone, Debug)]
pub(crate) struct Slabs<D, In, Out, Tap, S>(PhantomData<(D, In, Out, Tap, S)>);

impl<D: Scalar, In: AxisName, Out: AxisName, Tap: AxisName, S: AxisName> AxisName
    for Slabs<D, In, Out, Tap, S>
{
    const NAME: Ident = Ident::new("Slabs");
    const SIZE: usize = {
        let (part, block, rows) = (
            Narrow::<In>::SIZE,
            Outputs::<Out, Tap>::SIZE,
            Group::<In, Out, Tap, S>::SIZE,
        );
        let columns = rows * Tap::SIZE * part * mem::size_of::<D>();
        let per = rows * 4 + Tap::SIZE * part * 2;
        let mut slabs = 1;
        while columns + per * (block / slabs) > MEMORY {
            slabs *= 2;
            assert!(
                block % (8 * slabs) == 0,
                "a slice's rows do not fit its device memory"
            );
        }
        slabs
    };
}
