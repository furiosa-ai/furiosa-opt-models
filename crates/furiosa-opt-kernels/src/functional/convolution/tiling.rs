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
pub(crate) struct Narrow<I>(PhantomData<I>);

impl<I: AxisName> AxisName for Narrow<I> {
    const NAME: Ident = Ident::new("Narrow");
    const SIZE: usize = {
        assert!(I::SIZE == 8 || I::SIZE.is_multiple_of(16));
        if I::SIZE < 16 { I::SIZE } else { 16 }
    };
}

/// Output channels a slice computes: the most, in eights dividing `O`, whose weights for one
/// part of the input channels fit the tensor register file.
#[derive(Clone, Debug)]
pub(crate) struct Outputs<O, Tap>(PhantomData<(O, Tap)>);

impl<O: AxisName, Tap: AxisName> AxisName for Outputs<O, Tap> {
    const NAME: Ident = Ident::new("Outputs");
    const SIZE: usize = {
        assert!(O::SIZE.is_multiple_of(8));
        let mut block = O::SIZE;
        while block * Tap::SIZE * 16 > REGISTER || O::SIZE % block != 0 {
            block -= 8;
        }
        block
    };
}

/// Rows a slice computes: the fewest dividing the span that the slices left by the output blocks
/// and input parts cover.
#[derive(Clone, Debug)]
pub(crate) struct Group<I, O, Tap, S>(PhantomData<(I, O, Tap, S)>);

impl<I: AxisName, O: AxisName, Tap: AxisName, S: AxisName> AxisName for Group<I, O, Tap, S> {
    const NAME: Ident = Ident::new("Group");
    const SIZE: usize = {
        let others = O::SIZE / Outputs::<O, Tap>::SIZE * (I::SIZE / Narrow::<I>::SIZE);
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
pub(crate) struct Slabs<D, I, O, Tap, S>(PhantomData<(D, I, O, Tap, S)>);

impl<D: Scalar, I: AxisName, O: AxisName, Tap: AxisName, S: AxisName> AxisName
    for Slabs<D, I, O, Tap, S>
{
    const NAME: Ident = Ident::new("Slabs");
    const SIZE: usize = {
        let (part, block, rows) = (
            Narrow::<I>::SIZE,
            Outputs::<O, Tap>::SIZE,
            Group::<I, O, Tap, S>::SIZE,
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
