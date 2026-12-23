//! The key/value cache stage, which writes this call's keys and values and reads the history
//! back, and the cached attention built on it.
//!
//! - Sequentially, the stage writes every row of the call, then reads the history.
//! - In phases over a paged cache, it retains a launch's rows, stores the rows attended as items
//!   before attention and the other rows once attention no longer reads them; a family's schedule
//!   calls the phases in that order.

use super::{Attention, Context, History, Paged, Positioned};
use crate::tensor::memory::residency::Residency;

use crate::Module;
use crate::load::Load;
use crate::ops::attention::full::paged;
use crate::ops::index::scatter;
use crate::tensor::cache::{Blocks, Layer};
use crate::tensor::live::{Live, Spill};
use crate::tensor::parallel::Chip;
use core::ops::Deref;
use furiosa_opt_std::prelude::*;

/// Writes this call's keys and values to the cache and returns the history attention reads.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Write, Read))]
pub struct KeyValue<Write, Read> {
    #[load(rename = "")]
    pub write: Write,
    #[load(rename = "")]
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

/// The call's keys and values, each row's `KvHeads` heads of `Head` features, as the stage
/// retains them until it stores them.
type Retention<Reach, KvHeads, Head> = (
    HbmTensor<bf16, Chip, m![Reach, KvHeads, Head]>,
    HbmTensor<bf16, Chip, m![Reach, KvHeads, Head]>,
);

/// The rows a stage stores once attention no longer reads them as retained rows.
pub struct Deferred<R>(Live<(), R>);

/// A projected tile's queries, keys and values retained at its rows.
impl<'p, 's, 'b, QP, KV, Q, K, V, L: AxisName, C, W, R>
    Module<(
        ((&'p mut QP, &'p mut KV), Live<(Q, K, V), L>),
        &'s mut &'b mut C,
    )> for KeyValue<W, R>
where
    QP: for<'r> Spill<Device, &'r Q, usize>,
    KV: for<'r> Spill<Device, (&'r K, &'r V), usize>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (((queries, retained), tile), _): (
            ((&'p mut QP, &'p mut KV), Live<(Q, K, V), L>),
            &'s mut &'b mut C,
        ),
    ) {
        let start = tile.start();
        let (query, key, value) = tile.into_value();
        queries.spill(&mut *device, &query, start);
        retained.spill(device, (&key, &value), start);
    }
}

/// The rows attended as items, the rows from row 0 of the call's `live` rows that attention reads
/// from the pool, stored before attention; the others are deferred.
impl<
    'p,
    'w,
    'e,
    's,
    'b,
    Reach: AxisName,
    Sequences: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Windows: AxisName,
    L: AxisName,
    WI: Deref<Target = HbmTensor<i32, Chip, m![Reach]>>,
    W,
    R,
>
    Module<(
        (
            &'p Retention<Reach, KvHeads, Head>,
            (
                &'w WI,
                &'w paged::Context<'e, Sequences, KvHeads, Groups, Head, Waves, Windows, L>,
            ),
            Live<(), L>,
        ),
        &'s mut Layer<&'b mut Blocks<KvHeads, Head>>,
    )> for KeyValue<W, R>
where
    W: for<'r> Module<scatter::Rows<'r, Reach, KvHeads, Head, L>, Output = ()>,
{
    type Output = Deferred<L>;

    fn forward(
        &self,
        device: &mut Device,
        (((key, value), (slot, work), live), pool): (
            (
                &'p Retention<Reach, KvHeads, Head>,
                (
                    &'w WI,
                    &'w paged::Context<'e, Sequences, KvHeads, Groups, Head, Waves, Windows, L>,
                ),
                Live<(), L>,
            ),
            &'s mut Layer<&'b mut Blocks<KvHeads, Head>>,
        ),
    ) -> Deferred<L> {
        let items = work.items();
        self.write.forward(
            device,
            scatter::Rows {
                pair: (key, value),
                slot: &**slot,
                rows: items,
                pool: Layer {
                    blocks: &mut *pool.blocks,
                    entry: pool.entry,
                },
            },
        );
        Deferred(live.subrange(items.rows(), live.rows()))
    }
}

/// The deferred rows stored, once attention no longer reads them as retained rows.
impl<'p, 'w, 's, 'b, Reach, KvHeads, Head, L, WI, W, R>
    Module<(
        (Deferred<L>, &'p Retention<Reach, KvHeads, Head>, &'w WI),
        &'s mut Layer<&'b mut Blocks<KvHeads, Head>>,
    )> for KeyValue<W, R>
where
    Reach: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    L: AxisName,
    WI: Deref<Target = HbmTensor<i32, Chip, m![Reach]>>,
    W: for<'r> Module<scatter::Rows<'r, Reach, KvHeads, Head, L>, Output = ()>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        ((Deferred(rows), (key, value), slot), pool): (
            (Deferred<L>, &'p Retention<Reach, KvHeads, Head>, &'w WI),
            &'s mut Layer<&'b mut Blocks<KvHeads, Head>>,
        ),
    ) {
        self.write.forward(
            device,
            scatter::Rows {
                pair: (key, value),
                slot: &**slot,
                rows,
                pool: Layer {
                    blocks: &mut *pool.blocks,
                    entry: pool.entry,
                },
            },
        );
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

/// A cached attention whose layer holds its own write and read operands with a materializing reader.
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
        (&'e P, &'e A),
        &'s mut (&'b mut C, &'c WriteOperand, &'c ReadOperand),
    )> for Attention<Qkv, KeyValue<Write, Read>, Attend, Project>
where
    Self: Module<
            (
                (((&'x X, &'e P), &'e A), ()),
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
            (&'e P, &'e A),
            &'s mut (&'b mut C, &'c WriteOperand, &'c ReadOperand),
        ),
    ) -> Self::Output {
        self.forward(device, ((((input, positions), mask), ()), state))
    }
}

/// A cached paged attention whose layer holds its own write and read operands.
impl<'x, 'e, 's, 'b, 'c, X, P, C, WriteOperand, ReadOperand, Qkv, Write, Attend, Project, Out>
    Module<(
        &'x X,
        (&'e P, ()),
        &'s mut (&'b mut C, &'c WriteOperand, &'c ReadOperand),
    )> for Attention<Qkv, KeyValue<Write, ()>, Attend, Project>
where
    Self: Module<
            (
                (((&'x X, &'e P), ()), ()),
                &'s mut (&'b mut C, &'c WriteOperand, &'c ReadOperand),
            ),
            Output = Out,
        >,
{
    type Output = Out;

    fn forward(
        &self,
        device: &mut Device,
        (input, (positions, ()), state): (
            &'x X,
            (&'e P, ()),
            &'s mut (&'b mut C, &'c WriteOperand, &'c ReadOperand),
        ),
    ) -> Self::Output {
        self.forward(device, ((((input, positions), ()), ()), state))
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
