//! TeaCache probe, statistics and residual compositions over checked H3 rows.
//!
//! Modulation copies its six BF16 tables into caller-owned local storage. Norm and row
//! operations use only the checked initialized prefix, retaining every rounding boundary.
//! Callers own destinations, operands and metadata through completion of their readers.

use super::super::{request, transformer};
use super::launch::EmbeddedTime;
use crate::Module;
use crate::models::diffusion::minimax_h3::embeddings::{Chips, Time, Width};
use crate::ops::{
    index::{packed::Table, scatter::Store},
    pointwise::{abs::Abs, add::Add as AddRows, subtract::Subtract as SubtractRows, sum::Sum},
};
use crate::tensor::memory::Hbm;
use furiosa_opt_std::prelude::*;
use std::fmt;

pub use super::launch::Hidden;

/// The first block's existing modulation projection, borrowed without loading another tree.
/// Obtain `model` from `first.0.modulation.0` of the admitted `denoiser::Block<&Hbm>`.
#[derive(Debug, DeviceSend)]
pub struct LocalTables<'a, M> {
    /// Borrowed first-block modulation weights.
    pub model: &'a M,
}

pub type Modulation<'a, 'w> = LocalTables<'a, transformer::Modulation<Time, Width, &'w Hbm>>;

/// A branch's `(shift, scale)` tables, stored at the modulation projection's BF16 precision.
pub type NormTables = (Table<Width, Chips>, Table<Width, Chips>);
/// A branch's `((shift, scale), gate)` tables.
type BranchTables = (NormTables, Table<Width, Chips>);
/// Attention then feed-forward tables, matching the modulation projection's output order.
pub type Modulations = (BranchTables, BranchTables);

impl<'i, M> Module<(&'i EmbeddedTime, &mut Modulations)> for LocalTables<'_, M>
where
    M: Module<&'i EmbeddedTime, Output = Modulations>,
{
    type Output = ();

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(&self, device: &mut Device, (time, output): (&'i EmbeddedTime, &mut Modulations)) {
        let (((shift, scale), gate), ((shift_ff, scale_ff), gate_ff)): Modulations =
            self.model.forward(&mut *device, time);
        let (((shift_out, scale_out), gate_out), ((shift_ff_out, scale_ff_out), gate_ff_out)) =
            output;
        // The projection assembles broadcast tables using all four chips. Store preserves
        // their BF16 values while copying each chip's complete table into its local destination.
        Store.forward(&mut *device, (&shift, shift_out));
        Store.forward(&mut *device, (&scale, scale_out));
        Store.forward(&mut *device, (&gate, gate_out));
        Store.forward(&mut *device, (&shift_ff, shift_ff_out));
        Store.forward(&mut *device, (&scale_ff, scale_ff_out));
        Store.forward(device, (&gate_ff, gate_ff_out));
    }
}

/// The same first block's attention norm, borrowed separately from its projection.
/// Obtain `model` from `first.0.norm.0` of the same admitted block used for modulation.
#[derive(DeviceSend)]
pub struct Norm<'a, 'w: 'a> {
    /// Borrowed first-block adaptive normalization weights.
    pub model: &'a transformer::AdaptiveNorm<Width, &'w Hbm>,
}

impl fmt::Debug for Norm<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Norm").finish_non_exhaustive()
    }
}

pub type NormInput<'a, R> = (&'a Hidden<R>, &'a NormTables);

impl<'i, 'e, R: AxisName, K: AxisName, T, A, V>
    Module<(
        NormInput<'i, R>,
        &'e request::Inputs<R, K, T, A, V>,
        &mut Hidden<R>,
    )> for Norm<'_, '_>
{
    type Output = ();

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        ((hidden, modulation), inputs, output): (
            NormInput<'i, R>,
            &'e request::Inputs<R, K, T, A, V>,
            &mut Hidden<R>,
        ),
    ) {
        let call = inputs.blocks.read();
        self.model
            .forward(device, (hidden, output, modulation, call.spans()));
    }
}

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
    crate::ops::pointwise::sum::Total<Chips>,
    crate::ops::pointwise::sum::Total<Chips>,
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
