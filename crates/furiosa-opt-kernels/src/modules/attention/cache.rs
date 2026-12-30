//! The key/value cache stage, which writes this call's keys and values and reads the history
//! back, and the cached attention built on it.
//!
//! - Sequentially, the stage writes every row of the call, then reads the history.
//! - In phases over a paged cache, it retains a launch's rows, stores the rows attended as items
//!   before attention and the other rows once attention no longer reads them; a family's schedule
//!   calls the phases in that order.

use super::{Attention, Context, History, Paged, Positioned};
use crate::Module;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

/// Writes this call's keys and values to the cache and returns the history attention reads.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct KeyValue<Write, Read> {
    pub write: Write,
    pub read: Read,
}

/// Writes this call's keys and values and materializes the history through `Read`.
impl<'s, 'b, Q, K, V, C, WriteOperand, ReadOperand, AttendOperand, HK, HV, Write, Read>
    Module<(
        ((Q, K, V), (WriteOperand, ReadOperand, AttendOperand)),
        &'s mut &'b mut C,
    )> for KeyValue<Write, Read>
where
    Write: for<'w, 'k> Module<(&'w mut C, WriteOperand, (&'k K, &'k V)), Output = ()>,
    Read: for<'c> Module<(&'c C, ReadOperand), Output = (HK, HV)>,
{
    type Output = (Q, History<HK, HV, AttendOperand>);

    fn forward(
        &self,
        device: &mut Device,
        (((query, keys, values), (write, read, mask)), cache): (
            ((Q, K, V), (WriteOperand, ReadOperand, AttendOperand)),
            &'s mut &'b mut C,
        ),
    ) -> Self::Output {
        self.write
            .forward(&mut *device, (&mut **cache, write, (&keys, &values)));
        let (keys, values) = self.read.forward(device, (&**cache, read));
        (query, History(keys, values, mask))
    }
}

/// Writes this call's keys and values and lends the cache directly for paged attention.
impl<'s, 'b, Q, K, V, C, WriteOperand, ReadOperand, Write>
    Module<(((Q, K, V), (WriteOperand, ReadOperand)), &'s mut &'b mut C)> for KeyValue<Write, ()>
where
    Write: for<'w, 'k> Module<(&'w mut C, WriteOperand, (&'k K, &'k V)), Output = ()>,
{
    type Output = (Q, Paged<&'s C, ReadOperand>);

    fn forward(
        &self,
        device: &mut Device,
        (((query, keys, values), (write, read)), cache): (
            ((Q, K, V), (WriteOperand, ReadOperand)),
            &'s mut &'b mut C,
        ),
    ) -> Self::Output {
        self.write
            .forward(&mut *device, (&mut **cache, write, (&keys, &values)));
        (query, Paged(&**cache, read))
    }
}

/// Per-layer operands with a materializing history reader.
impl<'s, 'b, 'c, 'e, Q, K, V, C, WriteOperand, ReadOperand, A, Write, Read, Out>
    Module<(
        ((Q, K, V), &'e A),
        &'s mut (&'b mut C, &'c WriteOperand, &'c ReadOperand),
    )> for KeyValue<Write, Read>
where
    Self: Module<
            (
                ((Q, K, V), (&'c WriteOperand, &'c ReadOperand, &'e A)),
                &'s mut &'b mut C,
            ),
            Output = Out,
        >,
{
    type Output = Out;

    fn forward(
        &self,
        device: &mut Device,
        ((projected, mask), (cache, write, read)): (
            ((Q, K, V), &'e A),
            &'s mut (&'b mut C, &'c WriteOperand, &'c ReadOperand),
        ),
    ) -> Out {
        self.forward(device, ((projected, (*write, *read, mask)), cache))
    }
}

/// Per-layer operands with paged attention (`Read = ()`).
impl<'s, 'b, 'c, Q, K, V, C, WriteOperand, ReadOperand, Write, Out>
    Module<(
        ((Q, K, V), ()),
        &'s mut (&'b mut C, &'c WriteOperand, &'c ReadOperand),
    )> for KeyValue<Write, ()>
where
    Self: Module<
            (
                ((Q, K, V), (&'c WriteOperand, &'c ReadOperand)),
                &'s mut &'b mut C,
            ),
            Output = Out,
        >,
{
    type Output = Out;

    fn forward(
        &self,
        device: &mut Device,
        ((projected, ()), (cache, write, read)): (
            ((Q, K, V), ()),
            &'s mut (&'b mut C, &'c WriteOperand, &'c ReadOperand),
        ),
    ) -> Out {
        self.forward(device, ((projected, (*write, *read)), cache))
    }
}

/// Attention over this call's positioned keys and values together with the cached history.
pub type Cached<Q, P, W, R, A, O> = Attention<Positioned<Q, P>, KeyValue<W, R>, A, O>;

/// A cached attention reads its call's context and the mask its history read applies from the env.
impl<
    'x,
    'e,
    's,
    'b,
    X,
    PositionOperand,
    WriteOperand,
    ReadOperand,
    AttendOperand,
    C,
    Qkv,
    Write,
    Read,
    Attend,
    Project,
    Out,
>
    Module<(
        &'x X,
        (
            &'e Context<PositionOperand, WriteOperand, ReadOperand>,
            &'e AttendOperand,
        ),
        &'s mut &'b mut C,
    )> for Attention<Qkv, KeyValue<Write, Read>, Attend, Project>
where
    Self: Module<
            (
                (
                    (
                        (&'x X, &'e PositionOperand),
                        (&'e WriteOperand, &'e ReadOperand, &'e AttendOperand),
                    ),
                    (),
                ),
                &'s mut &'b mut C,
            ),
            Output = Out,
        >,
{
    type Output = Out;

    fn forward(
        &self,
        device: &mut Device,
        (input, (context, mask), state): (
            &'x X,
            (
                &'e Context<PositionOperand, WriteOperand, ReadOperand>,
                &'e AttendOperand,
            ),
            &'s mut &'b mut C,
        ),
    ) -> Self::Output {
        let operands = (&context.write, &context.read, mask);
        self.forward(
            device,
            ((((input, &context.positions), operands), ()), state),
        )
    }
}

/// A cached attention whose layer holds its own write and read operands.
impl<
    'x,
    'e,
    's,
    'b,
    'c,
    X,
    P,
    A,
    C,
    WriteOperand,
    ReadOperand,
    Qkv,
    Write,
    Read,
    Attend,
    Project,
    Out,
>
    Module<(
        &'x X,
        (&'e P, A),
        &'s mut (&'b mut C, &'c WriteOperand, &'c ReadOperand),
    )> for Attention<Qkv, KeyValue<Write, Read>, Attend, Project>
where
    Self: Module<
            (
                (((&'x X, &'e P), A), ()),
                &'s mut (&'b mut C, &'c WriteOperand, &'c ReadOperand),
            ),
            Output = Out,
        >,
{
    type Output = Out;

    fn forward(
        &self,
        device: &mut Device,
        (input, (positions, mask), state): (
            &'x X,
            (&'e P, A),
            &'s mut (&'b mut C, &'c WriteOperand, &'c ReadOperand),
        ),
    ) -> Self::Output {
        self.forward(device, ((((input, positions), mask), ()), state))
    }
}

// Paged attention reads the layer's cache in bounded windows; no read module materializes K/V.
impl<'x, 'e, X, PositionOperand, WriteOperand, ReadOperand, S, Qkv, Write, Attend, Project, Out>
    Module<(
        &'x X,
        &'e Context<PositionOperand, WriteOperand, ReadOperand>,
        S,
    )> for Attention<Qkv, KeyValue<Write, ()>, Attend, Project>
where
    Self: Module<
            (
                (
                    (
                        (&'x X, &'e PositionOperand),
                        (&'e WriteOperand, &'e ReadOperand),
                    ),
                    (),
                ),
                S,
            ),
            Output = Out,
        >,
{
    type Output = Out;

    fn forward(
        &self,
        device: &mut Device,
        (input, context, state): (
            &'x X,
            &'e Context<PositionOperand, WriteOperand, ReadOperand>,
            S,
        ),
    ) -> Self::Output {
        let operands = (&context.write, &context.read);
        self.forward(
            device,
            ((((input, &context.positions), operands), ()), state),
        )
    }
}
