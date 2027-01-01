//! Transfers between three source allocations and one row prefix.

use crate::functional::shape::packed::Rows;
use crate::functional::shape::{Cat, Run, cat};
use crate::primitives::contramap::Fill;
use crate::primitives::{Transport, contramap};
use crate::tensor::{hbm, live::Live, prelude::*, view};

/// The first row that each of three sources' copies reads, the rows it copies and where they land,
/// each in source order.
pub type Copies = [[usize; 3]; 3];

/// Packs three sources into the leading rows `work` of `output`, bit for bit, positive zero between
/// them; rows past work remain untouched. Every copy is bounded by its allocations, the work and the
/// copies before it: those that lie within them, in order, are preserved exactly.
impl<R: AxisName, A: AxisName, B: AxisName, D: AxisName, W: AxisName, C: M> Cat
    for (
        (&Rows<A, W, C>, &Rows<B, W, C>, &Rows<D, W, C>),
        &mut Rows<R, W, C>,
        Copies,
        Live<(), R>,
    )
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        let ((first, second, third), output, [source, rows, target], work) = self;
        let work = work.rows();
        let bound = |[source, rows, target]: [usize; 3], capacity: usize, before: usize| {
            let source = source.min(capacity);
            let target = target.min(work).max(before);
            (
                source,
                target,
                rows.min(capacity - source).min(work - target),
            )
        };
        let a = bound([source[0], rows[0], target[0]], A::SIZE, 0);
        let b = bound([source[1], rows[1], target[1]], B::SIZE, a.1 + a.2);
        let c = bound([source[2], rows[2], target[2]], D::SIZE, b.1 + b.2);
        Run::<1>::copy(device, first, output, a.0, a.1, a.2);
        Run::<1>::copy(device, second, output, b.0, b.1, b.2);
        Run::<1>::copy(device, third, output, c.0, c.1, c.2);
        Run::<1>::clear(device, output, 0, a.1);
        Run::<1>::clear(device, output, a.1 + a.2, b.1 - (a.1 + a.2));
        Run::<1>::clear(device, output, b.1 + b.2, c.1 - (b.1 + b.2));
        Run::<1>::clear(device, output, c.1 + c.2, work - (c.1 + c.2));
    }
}

/// The same into new rows, which are written up to the work.
impl<R: AxisName, A: AxisName, B: AxisName, D: AxisName, W: AxisName, C: M> Cat
    for (
        (&Rows<A, W, C>, &Rows<B, W, C>, &Rows<D, W, C>),
        Copies,
        Live<(), R>,
    )
{
    type Output = Live<Rows<R, W, C>, R>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (sources, copies, work) = self;
        let mut output = hbm();
        cat(device, (sources, &mut output, copies, work));
        work.with(output)
    }
}

impl Run<1> {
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
                Run::<8192>::piece(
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
                        Run::<$rows>::piece(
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
                Self::piece(
                    device,
                    source,
                    output,
                    from + first + index,
                    at + first + index,
                );
            }
        }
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

impl<const N: usize> Run<N> {
    /// Copies the strip of `N` rows from row `from` to row `at`.
    #[inline(always)]
    fn piece<S: AxisName, O: AxisName, W: AxisName, C: M>(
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
}
