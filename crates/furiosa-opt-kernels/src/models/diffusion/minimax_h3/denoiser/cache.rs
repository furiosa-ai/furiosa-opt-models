//! TeaCache statistics and residual compositions over checked H3 rows; the first block's probe is
//! [`h3_v2_probe`](super::super::joint_v2::h3_v2_probe).
//!
//! Row operations use only the checked initialized prefix, retaining every rounding boundary.
//! Callers own destinations, operands and metadata through completion of their readers.

use super::super::request;
pub use super::launch::Hidden;
use crate::Module;
use crate::models::diffusion::minimax_h3::embeddings::Chips;
use crate::ops::functional::activation::elementwise::abs::Abs;
use crate::ops::functional::activation::elementwise::add::Add as AddRows;
use crate::ops::functional::activation::elementwise::subtract::Subtract as SubtractRows;
use crate::ops::functional::activation::elementwise::sum::Sum;
use crate::ops::functional::embedding::scatter::Store;
use furiosa_opt_std::prelude::*;

/// Each chip's rounded-difference L1 distance and the right operand's L1 norm.
/// The caller must bind both operands to this request's initialized prefix before launching.
#[derive(Debug, DeviceSend)]
pub struct L1;

#[derive(DeviceSend)]
struct AbsDiff;

impl<I> Module<I> for AbsDiff
where
    SubtractRows: Module<I>,
    Abs: for<'y> Module<
            &'y <SubtractRows as Module<I>>::Output,
            Output = <SubtractRows as Module<I>>::Output,
        >,
{
    type Output = <SubtractRows as Module<I>>::Output;

    fn forward(&self, device: &mut Device, input: I) -> Self::Output {
        let difference = SubtractRows.forward(&mut *device, input);
        Abs.forward(device, &difference)
    }
}

/// Only lane zero of each FP32 eight-lane total is defined, independently on each chip.
pub type Totals = (
    crate::ops::functional::activation::elementwise::sum::Total<Chips>,
    crate::ops::functional::activation::elementwise::sum::Total<Chips>,
);
pub type Operands<'a, R> = (&'a Hidden<R>, &'a Hidden<R>);

impl<'i, 'e, R: AxisName, K: AxisName, T, A, V>
    Module<(Operands<'i, R>, &'e request::Inputs<R, K, T, A, V>)> for L1
{
    type Output = Totals;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        ((left, right), inputs): (Operands<'i, R>, &'e request::Inputs<R, K, T, A, V>),
    ) -> Self::Output {
        let call = inputs.blocks.read();
        // Both sums receive exactly the same checked BlockPrefix. Allocation suffixes are
        // unread, and the BF16 Subtract -> Abs boundary stays inside the existing Sum child.
        let distance = call.prefix().with((left, right));
        let norm_rows = call.prefix().with(right);
        let distance = Sum(AbsDiff).forward(&mut *device, &distance);
        (distance, Sum(Abs).forward(device, &norm_rows))
    }
}

/// Add a retained residual to the current rows without reading allocation suffixes.
#[derive(Debug, DeviceSend)]
pub struct Add;

impl<'i, 'e, R: AxisName, K: AxisName, T, A, V>
    Module<(Operands<'i, R>, &'e request::Inputs<R, K, T, A, V>)> for Add
{
    type Output = Hidden<R>;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        (source, inputs): (Operands<'i, R>, &'e request::Inputs<R, K, T, A, V>),
    ) -> Self::Output {
        let call = inputs.blocks.read();
        let operands = call.prefix().with(source);
        AddRows.forward(device, &operands).into_value()
    }
}

/// Subtract the original embedded rows from a computed result to form its retained residual.
#[derive(Debug, DeviceSend)]
pub struct Subtract;

impl<'i, 'e, R: AxisName, K: AxisName, T, A, V>
    Module<(Operands<'i, R>, &'e request::Inputs<R, K, T, A, V>)> for Subtract
{
    type Output = Hidden<R>;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        (source, inputs): (Operands<'i, R>, &'e request::Inputs<R, K, T, A, V>),
    ) -> Self::Output {
        let call = inputs.blocks.read();
        let operands = call.prefix().with(source);
        SubtractRows.forward(device, &operands).into_value()
    }
}

/// Retain initialized probe or residual rows in the writable storage supplied by the caller.
#[derive(Debug, DeviceSend)]
pub struct Copy;

impl<'i, 'e, R: AxisName, K: AxisName, T, A, V>
    Module<(
        &'i Hidden<R>,
        &'e request::Inputs<R, K, T, A, V>,
        &mut Hidden<R>,
    )> for Copy
{
    type Output = ();

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        (source, inputs, output): (
            &'i Hidden<R>,
            &'e request::Inputs<R, K, T, A, V>,
            &mut Hidden<R>,
        ),
    ) {
        let call = inputs.blocks.read();
        let source = call.prefix().with(source);
        Store.forward(device, (&source, output));
    }
}
