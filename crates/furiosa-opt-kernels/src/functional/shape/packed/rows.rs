//! Transfers between three source allocations and one row prefix.

use crate::functional::shape::packed::Rows;
use crate::functional::shape::{Cat, Run, cat};
use crate::primitives::contramap::Fill;
use crate::primitives::{Transport, contramap};
use crate::tensor::{hbm, live::Live, prelude::*, scalar::Index, view};
use core::fmt;
use core::marker::PhantomData;

/// Transfers from three input allocations into nonoverlapping, ordered destinations
/// within `R`'s work prefix. Source capacities are types; copy lengths and offsets are rows.
///
/// [`RowInputs::read`] bounds every copy by its allocations. Source padding inside a copied
/// interval is preserved, including its exact BF16 bits. [`cat`] initializes every gap inside the
/// work prefix to positive zero; rows past work remain untouched.
pub struct RowLayout<R, First, Second, Third> {
    source: [usize; 3],
    rows: [usize; 3],
    destination: [usize; 3],
    work: usize,
    shape: PhantomData<(R, First, Second, Third)>,
}

impl<R: AxisName, T: AxisName, A: AxisName, V: AxisName> RowLayout<R, T, A, V> {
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

    /// Bounds the counts to the source and destination allocations; copies that lie within them, in
    /// order, are preserved exactly.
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

/// One layout's counts of rows as a request holds them. Decode once at a device entry and pass that
/// local layout to the join or extraction.
#[derive(DeviceSend)]
pub struct RowInputs<R, First, Second, Third, Chips: M = m![1]> {
    /// The first row each source's copy reads, the rows it copies and where they land, three each in
    /// source order; then the rows of the work prefix.
    pub counts: [Index<Chips>; 10],
    pub shape: PhantomData<(R, First, Second, Third)>,
}

impl<R, T, A, V, C: M> fmt::Debug for RowInputs<R, T, A, V, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowInputs")
            .field("counts", &self.counts)
            .finish_non_exhaustive()
    }
}

impl<R: AxisName, T: AxisName, A: AxisName, V: AxisName, C: M> RowInputs<R, T, A, V, C> {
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
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "no model splits its rows through it")
    )]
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
        let mut output = hbm();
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
        let source = view::tile::<m![S], N, m![S = ({ Strip<N> }) # S, W], _>(source.view(), from);
        let target =
            view::tile::<m![O], N, m![O = ({ Strip<N> }) #{!} O, W], _>(output.view_mut(), at);
        let source = view::relabel::<HbmTensorView<_, C, m![{ Strip<N> } # S, W]>, _>(source);
        let target = view::relabel::<HbmTensorViewMut<_, C, m![{ Strip<N> } #{!} O, W]>, _>(target);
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
                let target =
                    view::tile::<m![O], 1, m![O = 1 #{!} O, W], _>(output.view_mut(), first + row);
                // Retain the single row and its allocation padding as a row axis.
                // Flattening that padding into W would change the requested feature view.
                let target = view::relabel::<
                    HbmTensorViewMut<_, C, m![{ Symbol<Run<1>> } #{!} O, W]>,
                    _,
                >(target);
                contramap::<_, { Transport::Tdma }, (), _>(device, (zero.view(), target));
            }
        }
    }
}
