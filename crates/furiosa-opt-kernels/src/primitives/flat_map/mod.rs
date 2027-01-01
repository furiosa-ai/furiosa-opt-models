//! [`flat_map`]: the rows that indices name at run time, read or written, and the values that a guard
//! lets pass.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{CanTransitionTo, Filter, Tag};
use furiosa_opt_std::prelude::*;

use super::Command;
use super::hardware::engine::Prefix;
use super::hardware::ve::{Eight, Lays, Order, Sink, tag::Guard};
use crate::tensor::cache::{Blocks, KeyValue, Layer};

mod gather;
mod scatter;
mod stack;

/// Tables of one layout, each its own allocation.
type Stack<D, Chip, Table> = Slice<HbmTensor<D, Chip, Table>>;

/// The transfer of [`flat_map`].
pub struct FlatMap<Dst, Order>(PhantomData<fn() -> (Dst, Order)>);

/// The part `Row` of a table's mapping that an offset picks, and the `Width` it moves for each.
pub struct Keyed<Row, Width>(PhantomData<fn() -> (Row, Width)>);

/// One entry of the KV cache, borrowed to read rows from it on, or mutably to write them. No kernel
/// checks an offset looked up in it: whoever [made the cache](Blocks::from_buffers) answers for all.
pub struct Entry<S> {
    stack: S,
    at: usize,
}

impl Entry<()> {
    /// The first entry of a layer of the KV cache.
    #[inline(always)]
    pub fn from_layer<Heads: AxisName, Head: AxisName, Block: AxisName, D: Scalar, Chip: M>(
        layer: Layer<&Blocks<Heads, Head, Block, D, Chip>>,
    ) -> Entry<&Stack<D, Chip, m![Block, KeyValue, Heads, Head]>> {
        Entry {
            stack: &layer.blocks.tokens,
            at: layer.entry,
        }
    }

    /// [`from_layer`](Self::from_layer), to write.
    #[inline(always)]
    pub fn from_layer_mut<Heads: AxisName, Head: AxisName, Block: AxisName, D: Scalar, Chip: M>(
        layer: Layer<&mut Blocks<Heads, Head, Block, D, Chip>>,
    ) -> Entry<&mut Stack<D, Chip, m![Block, KeyValue, Heads, Head]>> {
        Entry {
            stack: &mut layer.blocks.tokens,
            at: layer.entry,
        }
    }
}

/// How many of the `Row`s of each batch are read: its own of `counts`, less the `skip` before them.
///
/// With `OVERFETCH` a batch is read as far as the longest, and holds anything past its own count.
pub struct Lengths<'a, Row, Counts, const OVERFETCH: bool = false> {
    counts: &'a Counts,
    skip: i32,
    row: PhantomData<fn() -> Row>,
}

impl<'a, Row, Counts, const OVERFETCH: bool> Lengths<'a, Row, Counts, OVERFETCH> {
    pub const fn new(counts: &'a Counts, skip: i32) -> Self {
        Self {
            counts,
            skip,
            row: PhantomData,
        }
    }
}

/// Every value of an I32 stream itself or nothing: those whose tags under four comparisons match a
/// guard lie one after another at the front of the destination, in `Rows` packets of `Kept`. A pass
/// of `UNIT` reads the source in `Order`.
///
/// - `Rows` and `Kept` are of one axis, the places of the list, which the source does not have.
/// - A place that takes the result keeps its values past the packet that holds the last of them.
/// - Where more pass than the destination holds, later ones overwrite the first.
pub struct Passing<Order, Rows, Kept, const UNIT: Tu = { Tu::Main }>(
    PhantomData<(Order, Rows, Kept)>,
);

/// The stage function of every value before the guard, which still sees the tags of the source.
#[derive(Clone, Copy, Debug)]
pub struct Pass<F>(F);

impl<F> Pass<F> {
    pub const fn mapped<const T: Tu, X, C, S, Time, Packet, D, Stage, Stashed>(f: F) -> Self
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Packet, i32>,
        ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, D, Stashed>,
        X: M,
        C: M,
        S: M,
        Time: M,
        Packet: M,
        D: VeScalar,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Self(f)
    }
}

/// What lies beside the source of a [`Passing`]: the comparisons, the guard and perhaps a [`Pass`].
trait Compacts<const T: Tu, X: M, C: M, S: M, Time: M, Packet: M, D: VeScalar> {
    fn compact<'l, Rows: M, Flit: M>(
        self,
        stream: VectorInitTensor<'l, T, i32, X, C, S, Time, Packet>,
    ) -> VectorFinalTensor<'l, T, D, X, C, S, Rows, Flit>;
}

impl<const T: Tu, X: M, C: M, S: M, Time: M, Packet: M> Compacts<T, X, C, S, Time, Packet, i32>
    for ([Cmp<i32>; 4], Guard)
{
    fn compact<'l, Rows: M, Flit: M>(
        self,
        stream: VectorInitTensor<'l, T, i32, X, C, S, Time, Packet>,
    ) -> VectorFinalTensor<'l, T, i32, X, C, S, Rows, Flit> {
        stream
            .vector_intra_slice_tag(TagMode::Comparison(self.0))
            .vector_compact::<Rows, Flit>(self.1.into())
            .vector_final()
    }
}

impl<const T: Tu, X: M, C: M, S: M, Time: M, Packet: M, D, F, Stage, Stashed>
    Compacts<T, X, C, S, Time, Packet, D> for ([Cmp<i32>; 4], Guard, Pass<F>)
where
    D: VeScalar,
    F: for<'l> Fn(
        Eight<'l, T, Tag, X, C, S, Time, Packet, i32>,
    ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, D, Stashed>,
    Stage: stage::Stage + CanTransitionTo<Filter>,
    Stashed: StashState,
{
    fn compact<'l, Rows: M, Flit: M>(
        self,
        stream: VectorInitTensor<'l, T, i32, X, C, S, Time, Packet>,
    ) -> VectorFinalTensor<'l, T, D, X, C, S, Rows, Flit> {
        (self.2.0)(stream.vector_intra_slice_tag(TagMode::Comparison(self.0)))
            .vector_compact::<Rows, Flit>(self.1.into())
            .vector_final()
    }
}

/// The source and what compacts it alone make a list of its own.
impl<'a, const T: Tu, Out, X, C, S, Source, Elem, O, Rows, Kept, Held>
    Command<(DmTensorView<'a, i32, X, C, S, Source>, Held)>
    for FlatMap<DmTensor<Out, X, C, S, Elem>, Passing<O, Rows, Kept, T>>
where
    Self: Command<(DmTensorView<'a, i32, X, C, S, Source>, Held, ())>,
    Out: Scalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
{
    type Output = <Self as Command<(DmTensorView<'a, i32, X, C, S, Source>, Held, ())>>::Output;

    fn execute(
        self,
        device: &mut Device,
        (source, held): (DmTensorView<'a, i32, X, C, S, Source>, Held),
    ) -> Self::Output {
        self.execute(device, (source, held, ()))
    }
}

impl<'a, const T: Tu, K, R, Out, X, C, S, Source, Elem, O, Rows, Kept, Held>
    Command<(DmTensorView<'a, i32, X, C, S, Source>, Held, K)>
    for FlatMap<DmTensor<Out, X, C, S, Elem>, Passing<O, Rows, Kept, T>>
where
    Device: AsMut<TuContext<T>>,
    K: Sink<Out, X, C, S, Elem, Output = R>,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    O: Order<i32, (), T, Element: FetchCast<i32>, Position: CanApplyFetchCast>,
    Rows: M,
    Kept: M,
    Held: Compacts<T, X, C, S, O::Time, O::Packet, Out::Lane>,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, held, sink): (DmTensorView<'a, i32, X, C, S, Source>, Held, K),
    ) -> R {
        let stream = O::read(device.tu::<T>().begin(source));
        <Kept as Lays<Out, m![{ Kept } # 8]>>::lay::<_, _, _, _, _, _, Elem, _>(
            held.compact::<Rows, m![{ Kept } # 8]>(stream),
            sink,
        )
    }
}

/// The rows of a table that indices name at run time, or the values of a stream that pass a guard. An
/// index is the byte offset of its row.
///
/// - Into data memory it gathers `(table, offsets)`: `Dst` holds the named rows one after another.
///   With a [`Prefix`] it gathers those of the first offsets alone, and with the part of a tensor to
///   take them, it returns nothing.
/// - Into HBM it scatters `(table, offsets, updates)`: the rows of the updates go where the offsets
///   name, and the rest of the table stays.
/// - A stack of tables, or one [`Entry`] of it, stands where a table does.
/// - [`Lengths`] stands where a [`Prefix`] does, for a number of rows of each batch.
/// - In the order [`Passing`] it takes `(source, (comparisons, guard))`, and the place if it has one.
///   A [`Pass`] after the guard computes a function of every value first.
///
/// An expert's rows gathered before its projection and scattered after it are the two halves of a
/// dispatch.
///
/// `Order` is a [`Keyed`] of a table, whose mapping may hold its rows anywhere. Where a table of a
/// stack is itself what an offset picks, it is `()`.
///
/// `flat_map::<Dst, Keyed<Row, Width>, _>(device, (&table, &offsets))`
pub fn flat_map<Dst, Order, Args>(
    device: &mut Device,
    args: Args,
) -> <FlatMap<Dst, Order> as Command<Args>>::Output
where
    FlatMap<Dst, Order>: Command<Args>,
{
    FlatMap(PhantomData).execute(device, args)
}
