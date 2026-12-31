//! Checked transfers from three source allocations into one row prefix.

use crate::Error;
use crate::functional::shape::packed::Rows;
use crate::functional::shape::{Cat, Run, cat};
use crate::primitives::contramap::{Fill, upload};
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use crate::tensor::scalar::Index;
use core::fmt;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;
use std::ops::Range;

/// Transfers from three input allocations into nonoverlapping, ordered destinations
/// within `R`'s work prefix. Source capacities are types; copy lengths and offsets are rows.
///
/// The constructor checks the caller's declared initialized source intervals. Like [`Live`],
/// this describes initialized storage, rather than inspecting its values. Intentional source
/// padding inside a copied interval is preserved, including its exact BF16 bits. [`cat`] initializes
/// every gap inside the work prefix to positive zero; rows past work remain untouched.
///
/// This is transfer geometry only. A model derives it from its request packing; it carries no
/// modulation rows, valid-token counts, attention layout, or model-specific rounding rules.
pub struct RowLayout<R, First, Second, Third> {
    source: [usize; 3],
    rows: [usize; 3],
    destination: [usize; 3],
    work: usize,
    shape: PhantomData<(R, First, Second, Third)>,
}

impl<R, T, A, V> Copy for RowLayout<R, T, A, V> {}

impl<R, T, A, V> Clone for RowLayout<R, T, A, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<R: AxisName, T: AxisName, A: AxisName, V: AxisName> fmt::Debug for RowLayout<R, T, A, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowLayout")
            .field("copies", &self.copies())
            .field("work_rows", &self.work)
            .field("capacity", &R::SIZE)
            .finish()
    }
}

impl<R: AxisName, T: AxisName, A: AxisName, V: AxisName> RowLayout<R, T, A, V> {
    /// Check initialized intervals and `(source range, destination start)` pairs in source order.
    /// Empty copies, gaps, nonzero source starts and exact endpoints are supported. Device execution
    /// additionally requires transfer layouts supported by the compiler.
    ///
    /// Rejects reversed/out-of-capacity ranges, reads outside initialized sources, overlapping
    /// or out-of-order destinations, overflow, and writes outside the bounded work prefix.
    pub fn try_new(
        initialized: [Range<usize>; 3],
        copies: [(Range<usize>, usize); 3],
        work_rows: usize,
    ) -> Result<Self, Error> {
        if work_rows > R::SIZE {
            return Err(Error::invalid(format!(
                "work_rows: {work_rows} exceeds capacity {}",
                R::SIZE
            )));
        }
        let capacities = [T::SIZE, A::SIZE, V::SIZE];
        let mut previous = 0;
        for index in 0..3 {
            let ready = &initialized[index];
            let (from, at) = &copies[index];
            if ready.start > ready.end || ready.end > capacities[index] {
                return Err(Error::invalid(format!(
                    "initialized[{index}]: {ready:?} exceeds source capacity {}",
                    capacities[index]
                )));
            }
            if from.start > from.end || from.start < ready.start || from.end > ready.end {
                return Err(Error::invalid(format!(
                    "copies[{index}]: {from:?} is outside initialized source {ready:?}"
                )));
            }
            let end = at.checked_add(from.end - from.start).ok_or_else(|| {
                Error::invalid(format!(
                    "copies[{index}]: destination endpoint overflows usize"
                ))
            })?;
            if *at < previous || end > work_rows {
                return Err(Error::invalid(format!(
                    "copies[{index}]: destination {at}..{end} overlaps preceding rows or exceeds work {work_rows}"
                )));
            }
            previous = end;
        }
        Ok(Self {
            source: std::array::from_fn(|i| copies[i].0.start),
            rows: std::array::from_fn(|i| copies[i].0.end - copies[i].0.start),
            destination: copies.map(|(_, at)| at),
            work: work_rows,
            shape: PhantomData,
        })
    }

    /// The checked source ranges and their destination starts, in source order.
    pub fn copies(&self) -> [(Range<usize>, usize); 3] {
        std::array::from_fn(|i| {
            (
                self.source[i]..self.source[i] + self.rows[i],
                self.destination[i],
            )
        })
    }

    /// All initialized destination rows, including gaps cleared by [`cat`].
    pub fn work(&self) -> Live<(), R> {
        Live::all().subrange(0, self.work)
    }

    /// The four gaps surrounding the three copies, including empty gaps.
    pub fn gaps(&self) -> [Live<(), R>; 4] {
        let text_end = self.destination[0] + self.rows[0];
        let audio_end = self.destination[1] + self.rows[1];
        let video_end = self.destination[2] + self.rows[2];
        [
            Live::all().subrange(0, self.destination[0]),
            Live::all().subrange(text_end, self.destination[1] - text_end),
            Live::all().subrange(audio_end, self.destination[2] - audio_end),
            Live::all().subrange(video_end, self.work - video_end),
        ]
    }

    fn counts(&self) -> Result<[i32; 10], Error> {
        let mut result = [0; 10];
        for (index, count) in self
            .source
            .into_iter()
            .chain(self.rows)
            .chain(self.destination)
            .chain([self.work])
            .enumerate()
        {
            result[index] = i32::try_from(count).map_err(|_| {
                Error::invalid(format!("row_counts[{index}]: {count} does not fit I32"))
            })?;
        }
        Ok(result)
    }

    // Transport is immutable and only created from checked layouts. Bound even malformed counts
    // to physical source/destination allocations; a valid encoding is preserved exactly.
    fn bounded(source: [usize; 3], rows: [usize; 3], destination: [usize; 3], work: usize) -> Self {
        let work = work.min(R::SIZE);
        let first = Self::clip(source[0], rows[0], destination[0], T::SIZE, work, 0);
        let second = Self::clip(
            source[1],
            rows[1],
            destination[1],
            A::SIZE,
            work,
            first.1 + first.2,
        );
        let third = Self::clip(
            source[2],
            rows[2],
            destination[2],
            V::SIZE,
            work,
            second.1 + second.2,
        );
        Self {
            source: [first.0, second.0, third.0],
            destination: [first.1, second.1, third.1],
            rows: [first.2, second.2, third.2],
            work,
            shape: PhantomData,
        }
    }
}

/// Request-owned transport for one checked transfer layout. Decode once at a device entry and
/// pass that local layout to the join or extraction. Counts are rows.
#[derive(DeviceSend)]
pub struct RowInputs<R, First, Second, Third, Chips: M = m![1]> {
    counts: [Index<Chips>; 10],
    shape: PhantomData<(R, First, Second, Third)>,
}

impl<R, T, A, V, C: M> fmt::Debug for RowInputs<R, T, A, V, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowInputs")
            .field("counts", &self.counts)
            .finish_non_exhaustive()
    }
}

impl<R: AxisName, T: AxisName, A: AxisName, V: AxisName, C: M> RowInputs<R, T, A, V, C> {
    /// Validate transport sizes before any transfer. Retain the result until its launches finish.
    pub async fn upload(
        device: &mut Device,
        layout: &RowLayout<R, T, A, V>,
    ) -> Result<Self, Error> {
        let counts = layout.counts()?;
        let mut values = Vec::with_capacity(10);
        for count in counts {
            values.push(upload(device, &HostTensor::<i32, m![1]>::from_vec([count])).await?);
        }
        let counts = values
            .try_into()
            .unwrap_or_else(|_| unreachable!("ten row counts were uploaded"));
        Ok(Self {
            counts,
            shape: PhantomData,
        })
    }

    /// Read each count once, with bounds supplied by the typed allocations. No source tensor is
    /// read here and no work is re-rounded. A local layout can be shared by all transfer consumers.
    pub fn read(&self) -> RowLayout<R, T, A, V> {
        RowLayout::bounded(
            [
                self.counts[0].extent::<m![T]>(),
                self.counts[1].extent::<m![A]>(),
                self.counts[2].extent::<m![V]>(),
            ],
            [
                self.counts[3].extent::<m![T]>(),
                self.counts[4].extent::<m![A]>(),
                self.counts[5].extent::<m![V]>(),
            ],
            [
                self.counts[6].extent::<m![R]>(),
                self.counts[7].extent::<m![R]>(),
                self.counts[8].extent::<m![R]>(),
            ],
            self.counts[9].extent::<m![R]>(),
        )
    }
}

impl<R: AxisName, A: AxisName, B: AxisName, D: AxisName> RowLayout<R, A, B, D> {
    /// Invert one checked copy, producing a fully initialized destination.
    /// The slot and its output axis are chosen by the caller.
    pub(crate) fn extract_into<const SLOT: usize, O: AxisName, W: AxisName, C: M>(
        &self,
        device: &mut Device,
        packed: &Rows<R, W, C>,
        output: &mut Rows<O, W, C>,
    ) {
        const {
            assert!([A::SIZE, B::SIZE, D::SIZE][SLOT] == O::SIZE);
        }
        let at = self.source[SLOT];
        let count = self.rows[SLOT];
        Self::copy(device, packed, output, self.destination[SLOT], at, count);
        Self::clear(device, output, 0, at);
        Self::clear(device, output, at + count, O::SIZE - (at + count));
    }
}

/// Packs three sources into `output` as `layout` places them, the gaps between them zero.
impl<R: AxisName, A: AxisName, B: AxisName, D: AxisName, W: AxisName, C: M> Cat
    for (
        (&Rows<A, W, C>, &Rows<B, W, C>, &Rows<D, W, C>),
        &mut Rows<R, W, C>,
        &RowLayout<R, A, B, D>,
    )
{
    type Output = ();

    #[inline(always)]
    fn execute(self, device: &mut Device) {
        let ((first, second, third), output, layout) = self;
        RowLayout::<R, A, B, D>::copy(
            device,
            first,
            output,
            layout.source[0],
            layout.destination[0],
            layout.rows[0],
        );
        RowLayout::<R, A, B, D>::copy(
            device,
            second,
            output,
            layout.source[1],
            layout.destination[1],
            layout.rows[1],
        );
        RowLayout::<R, A, B, D>::copy(
            device,
            third,
            output,
            layout.source[2],
            layout.destination[2],
            layout.rows[2],
        );
        let [a, b, c, d] = layout.gaps();
        RowLayout::<R, A, B, D>::clear(device, output, a.start(), a.rows());
        RowLayout::<R, A, B, D>::clear(device, output, b.start(), b.rows());
        RowLayout::<R, A, B, D>::clear(device, output, c.start(), c.rows());
        RowLayout::<R, A, B, D>::clear(device, output, d.start(), d.rows());
    }
}

/// The same into new rows, which are written up to the layout's work.
impl<R: AxisName, A: AxisName, B: AxisName, D: AxisName, W: AxisName, C: M> Cat
    for (
        (&Rows<A, W, C>, &Rows<B, W, C>, &Rows<D, W, C>),
        &RowLayout<R, A, B, D>,
    )
{
    type Output = Live<Rows<R, W, C>, R>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (sources, layout) = self;
        let mut output = HbmTensor::new();
        cat(device, (sources, &mut output, layout));
        layout.work().with(output)
    }
}

impl<R: AxisName, A: AxisName, B: AxisName, D: AxisName> RowLayout<R, A, B, D> {
    /// The interval `(source, destination, rows)` within `capacity`, `work` and the rows before it.
    #[inline(always)]
    fn clip(
        source: usize,
        rows: usize,
        destination: usize,
        capacity: usize,
        work: usize,
        previous: usize,
    ) -> (usize, usize, usize) {
        let source = source.min(capacity);
        let destination = destination.min(work).max(previous);
        let rows = rows.min(capacity - source).min(work - destination);
        (source, destination, rows)
    }

    /// Copies `count` rows of `source` from row `from` to row `at` of `output`, long strips first, in
    /// fixed-size strips that retain the span-copy layouts; none reaches outside the checked interval.
    #[inline(always)]
    fn copy<S: AxisName, O: AxisName, W: AxisName, C: M>(
        device: &mut Device,
        source: &Rows<S, W, C>,
        output: &mut Rows<O, W, C>,
        from: usize,
        at: usize,
        count: usize,
    ) {
        if const { S::SIZE >= 8192 && O::SIZE >= 8192 } {
            for index in 0..count / 8192 {
                Self::piece::<S, O, W, C, 8192>(
                    device,
                    source,
                    output,
                    from + index * 8192,
                    at + index * 8192,
                );
            }
        }
        // Each smaller strip divides the preceding one. Derive offsets directly from count,
        // rather than feeding an accumulated runtime cursor into every later address expression.
        macro_rules! strips {
            ($rows:literal, $preceding:literal) => {
                if const { S::SIZE >= $rows && O::SIZE >= $rows } {
                    let first = count / $preceding * $preceding;
                    let pieces = count % $preceding / $rows;
                    for index in 0..pieces {
                        Self::piece::<S, O, W, C, $rows>(
                            device,
                            source,
                            output,
                            from + first + index * $rows,
                            at + first + index * $rows,
                        );
                    }
                }
            };
        }
        strips!(1024, 8192);
        strips!(256, 1024);
        strips!(64, 256);
        strips!(16, 64);
        if const { S::SIZE > 0 && O::SIZE > 0 } {
            let first = count / 16 * 16;
            for index in 0..count % 16 {
                Self::piece::<S, O, W, C, 1>(
                    device,
                    source,
                    output,
                    from + first + index,
                    at + first + index,
                );
            }
        }
    }

    /// Copies the strip of `N` rows from row `from` to row `at`.
    #[inline(always)]
    fn piece<S: AxisName, O: AxisName, W: AxisName, C: M, const N: usize>(
        device: &mut Device,
        source: &Rows<S, W, C>,
        output: &mut Rows<O, W, C>,
        from: usize,
        at: usize,
    ) {
        type Strip<const N: usize> = Symbol<Run<N>>;
        let source = source
            .view()
            .tile::<m![S], N, m![S = ({ Strip<N> }) # S, W]>(from);
        let target = output
            .view_mut()
            .tile::<m![O], N, m![O = ({ Strip<N> }) #{!} O, W]>(at);
        // SAFETY: both checked intervals contain N rows; only their row axes are renamed.
        let source = unsafe { source.reshape::<C, m![{ Strip<N> } # S, W]>() };
        // SAFETY: as above; the destination retains its original allocation stride.
        let target = unsafe { target.reshape::<C, m![{ Strip<N> } #{!} O, W]>() };
        contramap::<_, { Transport::Tdma }, (), _>(device, (source, target));
    }

    /// Overwrite exactly these rows without reading any old destination value, reusing one zero
    /// strip for whole strips and individual rows at exact, non-strip capacities and endpoints.
    #[inline(always)]
    fn clear<O: AxisName, W: AxisName, C: M>(
        device: &mut Device,
        output: &mut Rows<O, W, C>,
        first: usize,
        count: usize,
    ) {
        if count > 0 {
            type Row<W, C> = DmTensor<bf16, C, m![1 # 2], m![1 # 256], m![{ Symbol<Run<1>> }, W]>;
            let zero = contramap::<Row<W, C>, { Transport::Direct(Tu::Sub) }, (), _>(
                &mut *device,
                Fill::<0>,
            );
            for row in 0..count {
                let target = output
                    .view_mut()
                    .tile::<m![O], 1, m![O = 1 #{!} O, W]>(first + row);
                // Retain the single row and its allocation padding as a row axis.
                // Flattening that padding into W would change the requested feature view.
                let target = target.relabel::<C, m![{ Symbol<Run<1>> } #{!} O, W]>();
                contramap::<_, { Transport::Tdma }, (), _>(device, (zero.view(), target));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::live;

    type Layout = RowLayout<live::Rows<1024>, live::Rows<1024>, live::Rows<64>, live::Rows<128>>;

    /// Copies that read uninitialized rows, overlap or pass the work are each refused by name.
    #[test]
    fn refuses_uninitialized_sources_and_invalid_destination_geometry() {
        let base = [(0..16, 0), (0..16, 16), (0..16, 32)];
        for (ready, copies, work, reason) in [
            ([0..16, 0..16, 0..16], base.clone(), 1025, "work_rows"),
            ([0..1025, 0..16, 0..16], base.clone(), 64, "initialized[0]"),
            ([0..16, 0..65, 0..16], base.clone(), 64, "initialized[1]"),
            ([0..16, 0..16, 0..129], base.clone(), 64, "initialized[2]"),
            (
                [1..16, 0..16, 0..16],
                base.clone(),
                64,
                "outside initialized",
            ),
            (
                [0..15, 0..16, 0..16],
                base.clone(),
                64,
                "outside initialized",
            ),
            (
                [0..16, 0..16, 0..16],
                [(Range { start: 1, end: 0 }, 0), (0..16, 16), (0..16, 32)],
                64,
                "outside initialized",
            ),
            (
                [0..16, 0..16, 0..16],
                [(0..16, 0), (0..16, 15), (0..16, 32)],
                64,
                "overlaps",
            ),
            (
                [0..16, 0..16, 0..16],
                [(0..16, 0), (0..16, 32), (0..16, 16)],
                64,
                "overlaps",
            ),
            ([0..16, 0..16, 0..16], base.clone(), 47, "exceeds work"),
            (
                [0..16, 0..16, 0..16],
                [(0..16, usize::MAX), (0..16, 16), (0..16, 32)],
                64,
                "overflows",
            ),
        ] {
            let error = Layout::try_new(ready, copies, work).unwrap_err();
            assert!(matches!(error, Error::Invalid(_)), "{error}");
            assert!(error.to_string().contains(reason), "{error}");
        }
        let reversed = Range { start: 16, end: 0 };
        assert!(Layout::try_new([reversed, 0..16, 0..16], base, 64).is_err());
    }
}
