//! Checked valid-row transfers into head-major attention keys and values.
//!
//! Model geometry supplies runs in destination order. Each run copies only its valid source
//! rows; checked destination offsets are transported explicitly. The same request plan is
//! reused for K and V.

use super::{Copy as CopyRows, KeyRows, flash};
use crate::Op;
use crate::load::Load;
use crate::schedule::algebra::Mapping;
use crate::tensor::live::Live;
use crate::tensor::memory::residency::Residency;
use crate::tensor::scalar::Value;
use core::{fmt, marker::PhantomData};
use flash::{Duo, Head, Span};
use furiosa_opt_std::prelude::*;
use std::{io, ops::Range};

type Rows<R, W, C> = HbmTensor<bf16, C, m![R, W]>;
type Source<'a, R, W, C> = Live<&'a Rows<R, W, C>, R>;
type ZeroAllSpans<W, C> =
    DmTensor<bf16, C, m![Duo], m![Span / 8], m![{ Symbol<flash::HeadPairs<W>> }, Span % 8, Head]>;
type ZeroTail<W, C> = DmTensor<
    bf16,
    C,
    m![Duo],
    m![{ Symbol<super::Run<256>> }],
    m![{ Symbol<flash::HeadPairs<W>> }, Head],
>;

#[derive(Clone, Copy, Default)]
struct Placement {
    source: usize,
    destination: usize,
    rows: usize,
}

/// A valid-only gather from initialized rows of `R` into the prefix of `Spans` key spans.
///
/// Construct on the host, upload once, then decode before numerical work. All counts and
/// offsets use individual rows, never projection blocks or modality strips. Source reads may
/// overlap; destination runs must cover a contiguous prefix exactly once. No modality or model
/// constants are owned here. Unused destination rows are initialized by [`PackKeys`].
pub struct PackPlan<R, Spans, const N: usize> {
    start: usize,
    rows: usize,
    count: usize,
    keys: usize,
    runs: [Placement; N],
    shape: PhantomData<(R, Spans)>,
}

impl<R, S, const N: usize> Copy for PackPlan<R, S, N> {}
impl<R, S, const N: usize> Clone for PackPlan<R, S, N> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<R: AxisName, S: AxisName, const N: usize> fmt::Debug for PackPlan<R, S, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackPlan")
            .field("source", &(self.start..self.start + self.rows))
            .field("runs", &self.count)
            .field("keys", &self.keys)
            .field("source_capacity", &R::SIZE)
            .field("key_capacity", &S::SIZE.checked_mul(flash::Span::SIZE))
            .finish()
    }
}

impl<R: AxisName, S: AxisName, const N: usize> PackPlan<R, S, N> {
    /// Check every range, its transport representation, and complete destination coverage
    /// before uploading anything. Empty run lists are allowed; individual runs must be nonempty.
    pub fn try_from_runs(
        source: Range<usize>,
        runs: impl IntoIterator<Item = (Range<usize>, Range<usize>)>,
    ) -> io::Result<Self> {
        if source.start > source.end || source.end > R::SIZE {
            return Err(invalid(
                "initialized source interval is outside the allocation",
            ));
        }
        let capacity = S::SIZE
            .checked_mul(flash::Span::SIZE)
            .filter(|&capacity| capacity > 0)
            .ok_or_else(|| invalid("key span capacity must be positive and fit usize"))?;
        let mut plan = Self {
            start: source.start,
            rows: source.end - source.start,
            count: 0,
            keys: 0,
            runs: [Placement::default(); N],
            shape: PhantomData,
        };
        encoded(plan.start)?;
        encoded(plan.rows)?;
        for (from, to) in runs {
            if plan.count == N {
                return Err(invalid("too many valid runs"));
            }
            if from.start >= from.end || from.start < source.start || from.end > source.end {
                return Err(invalid(
                    "run must be nonempty and contained in initialized source rows",
                ));
            }
            let length = from.end - from.start;
            if to.start != plan.keys || to.end < to.start || to.end - to.start != length {
                return Err(invalid(
                    "destination runs must cover the key prefix contiguously at equal lengths",
                ));
            }
            if to.end > capacity {
                return Err(invalid("valid keys exceed the key allocation"));
            }
            encoded(from.start)?;
            encoded(to.start)?;
            encoded(length)?;
            encoded(to.end)?;
            plan.runs[plan.count] = Placement {
                source: from.start,
                destination: to.start,
                rows: length,
            };
            plan.count += 1;
            plan.keys = to.end;
        }
        encoded(plan.count)?;
        Ok(plan)
    }

    pub fn source_work(&self) -> Live<(), R> {
        Live::all().subrange(self.start, self.rows)
    }
    pub fn key_count(&self) -> usize {
        self.keys
    }

    pub(crate) fn placements(&self) -> [(usize, usize, usize); N] {
        self.runs.map(|run| (run.source, run.destination, run.rows))
    }
    /// Host inspection of the exact source/destination runs in their transfer order.
    pub fn runs(&self) -> impl Iterator<Item = (Range<usize>, Range<usize>)> + '_ {
        self.runs.iter().take(self.count).map(|run| {
            (
                run.source..run.source + run.rows,
                run.destination..run.destination + run.rows,
            )
        })
    }

    /// `[source_start, source_rows, run_count, key_count]` and `[source_start, valid_rows]` per slot.
    /// Construction checked I32 representability. Unused slots are exactly zero.
    /// This inspection format is unchanged; the private upload also carries each checked
    /// destination start so device address expressions do not accumulate across runs.
    pub fn row_counts(&self) -> ([i32; 4], [[i32; 2]; N]) {
        (
            [
                self.start as i32,
                self.rows as i32,
                self.count as i32,
                self.keys as i32,
            ],
            self.runs.map(|run| [run.source as i32, run.rows as i32]),
        )
    }
}

#[derive(Clone, Debug)]
struct Slots<const N: usize>;
impl<const N: usize> AxisName for Slots<N> {
    const NAME: Ident = Ident::new("PackSlots");
    const SIZE: usize = N;
}

#[derive(DeviceSend)]
struct RunInput<C: M> {
    source: Value<C>,
    destination: Value<C>,
    rows: Value<C>,
}

/// Immutable request transport; fields are private and only a checked [`PackPlan`] can upload it.
/// Retain it until all launches borrowing it finish. Decode once at entry and share the local
/// plan between K and V; reading counts between transfers can wait for previous DMA work.
#[derive(DeviceSend)]
pub struct PackInputs<R, S, C: M, const N: usize, const MIN_KEYS: usize = 0> {
    start: Value<C>,
    rows: Value<C>,
    count: Value<C>,
    keys: flash::KeyCount<S, C, MIN_KEYS>,
    runs: [RunInput<C>; N],
    shape: PhantomData<(R, S)>,
}

impl<R: AxisName, S: AxisName, C: M, const N: usize, const MIN_KEYS: usize>
    PackInputs<R, S, C, N, MIN_KEYS>
{
    pub async fn upload(device: &mut Device, plan: &PackPlan<R, S, N>) -> io::Result<Self> {
        let (header, _) = plan.row_counts();
        let upload = async |device: &mut Device, value| {
            HostTensor::<i32, m![1]>::from_vec([value])
                .to_hbm::<C, m![1]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)
        };
        let start = upload(device, header[0]).await?;
        let rows = upload(device, header[1]).await?;
        let count = upload(device, header[2]).await?;
        let keys = flash::KeyCount::upload(device, plan.key_count()).await?;
        let mut runs = Vec::with_capacity(N);
        for run in plan.runs {
            runs.push(RunInput {
                source: upload(device, run.source as i32).await?,
                destination: upload(device, run.destination as i32).await?,
                rows: upload(device, run.rows as i32).await?,
            });
        }
        Ok(Self {
            start,
            rows,
            count,
            keys,
            runs: runs
                .try_into()
                .unwrap_or_else(|_| unreachable!("one transport per checked slot")),
            shape: PhantomData,
        })
    }

    /// The same immutable row-count tensor may supply attention's visible-key limit.
    pub fn key_count(&self) -> &Value<C> {
        self.keys.as_value()
    }

    /// Decode before numerical work. The opaque payload comes only from host validation;
    /// source-prefix containment and contiguous destination coverage are checked there.
    /// Individual fields are bounded here, and the leaf bounds each source/destination
    /// transfer to its allocation. Keeping direct scalar fields avoids recursively expanded
    /// address expressions on the retained compiler.
    pub fn read(&self) -> PackPlan<R, S, N> {
        const {
            assert!(N.checked_mul(R::SIZE).is_some());
        }
        let start = self.start.extent::<m![R]>();
        let rows = self.rows.extent::<m![R]>();
        let count = self.count.extent::<m![{ Symbol<Slots<N>> }]>();
        let keys = self.key_count().extent::<m![{ Symbol<KeyRows<S>> }]>();
        let mut index = 0;
        let runs = [(); N].map(|_| {
            let source = self.runs[index].source.extent::<m![R]>();
            let destination = self.runs[index]
                .destination
                .extent::<m![{ Symbol<KeyRows<S>> }]>();
            let rows = self.runs[index].rows.extent::<m![R]>();
            index += 1;
            Placement {
                source,
                destination,
                rows,
            }
        });
        PackPlan {
            start,
            rows,
            count,
            keys,
            runs,
            shape: PhantomData,
        }
    }
}

impl<R, S, C: M, const N: usize> PackInputs<R, S, C, N, { flash::MULTI_SPAN_MIN_KEYS }> {
    /// The same uploaded extent, checked for the SinglePass sweep.
    pub(crate) fn flash_key_count(&self) -> &flash::KeyCount<S, C> {
        &self.keys
    }
}

/// Five-level HBM hardware placement of head-major packed attention key/value spans.
pub struct PackKeysMap<Spans, Width, Chips = m![1]>(PhantomData<(Spans, Width, Chips)>);

impl<Spans: AxisName, Width: AxisName, Chips: M> Mapping for PackKeysMap<Spans, Width, Chips> {
    type Sequence = m![Spans];
    type Chip = Chips;
    type Cluster = m![1];
    type Slice = m![1];
    type InSlice = m![{ Symbol<flash::HeadPairs<Width>> }, Duo, Span, Head];
}

/// Valid rows copied without arithmetic into head-major K/V, with a finite zero suffix.
/// Use the same decoded plan for rotated K and unrotated V. Feature pairing belongs to their
/// producers; this operation changes row/head layout only.
#[derive(DeviceSend, Load, Residency)]
pub struct PackKeys<S>(PhantomData<S>);
impl<S> Default for PackKeys<S> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<S: AxisName> PackKeys<S> {
    /// Clears trailing key spans from `plan.keys / Span::SIZE` to `S::SIZE` with finite zeros.
    pub(crate) fn clear_trailing<R: AxisName, W: AxisName, C: M, const N: usize>(
        &self,
        device: &mut Device,
        plan: &PackPlan<R, S, N>,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
    ) {
        self.clear::<W, C>(device, output, plan.keys / flash::Span::SIZE);
    }

    /// Clears the final 256-row scratch slot of `output` with finite zeros after direct writes.
    pub(crate) fn clear_scratch_tail<W: AxisName, C: M>(
        &self,
        device: &mut Device,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
    ) {
        type P<W> = Symbol<flash::HeadPairs<W>>;
        type K<S> = Symbol<KeyRows<S>>;
        type L = Symbol<super::Run<256>>;
        const {
            assert!(KeyRows::<S>::SIZE >= 256);
        }
        let mut zero: ZeroTail<W, C> = DmTensor::new();
        zero.view_mut()
            .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
        // SAFETY: a head's keys across all spans are its keys in order.
        let target = unsafe {
            output
                .view_mut()
                .reshape::<C, m![{ P<W> }, Duo, { K<S> }, Head]>()
        }
        .tile::<m![{ K<S> }], 256, m![
            { P<W> },
            Duo,
            { K<S> } = ({ L }) #{!} ({ K<S> }),
            Head
        ]>(const { KeyRows::<S>::SIZE - 256 });
        // SAFETY: renaming the tiled 256-row axis to `L` preserves every coordinate.
        let target =
            unsafe { target.reshape::<C, m![{ P<W> }, Duo, { L } #{!} ({ K<S> }), Head]>() };
        zero.view().to_hbm_view(&mut device.tdma, target);
    }

    /// Writes a head-major DM rotary strip (`Columns`) directly into `output` at `dest_row`.
    pub(crate) fn store_dm_strip<W: AxisName, C: M>(
        &self,
        device: &mut Device,
        tile: &super::heads::tiles::Tile<bf16, W, Head, C, super::heads::tiles::Columns<W, Head>>,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
        dest_row: usize,
    ) {
        use super::heads::tiles;
        type P<W> = Symbol<flash::HeadPairs<W>>;
        type K<S> = Symbol<KeyRows<S>>;
        const {
            assert!(tiles::Kept::<W, Head>::SIZE == Duo::SIZE);
            assert!(tiles::Strip::<W, Head>::SIZE == 256);
            assert!(KeyRows::<S>::SIZE >= 256);
        }
        let to = dest_row.min(KeyRows::<S>::SIZE - 256);
        // SAFETY: `Kept == Duo`, so splitting `H` by `Kept` matches `(HeadPairs, Duo)` bit for bit.
        let source = unsafe {
            tile.view().reshape::<C, tiles::Half<W, Head>, m![
                { P<W> } # ({ tiles::P<W, Head> }),
                { tiles::T<W, Head> } % ({ tiles::G<W, Head> }) / ({ tiles::D<W, Head> })
            ], m![Duo, { tiles::T<W, Head> } % ({ tiles::D<W, Head> }), Head]>(
            )
        };
        type L = Symbol<super::Run<256>>;
        // SAFETY: a head's keys across all spans are its keys in order.
        let target = unsafe {
            output
                .view_mut()
                .reshape::<C, m![{ P<W> }, Duo, { K<S> }, Head]>()
        }
        .tile::<m![{ K<S> }], 256, m![
            { P<W> },
            Duo,
            { K<S> } = ({ L }) #{!} ({ K<S> }),
            Head
        ]>(to);
        // SAFETY: `Strip::SIZE == 256`, so renaming `L` to `T` preserves every coordinate.
        let target = unsafe {
            target.reshape::<C, m![
                { P<W> },
                Duo,
                { tiles::T<W, Head> } #{!} ({ K<S> }),
                Head
            ]>()
        };
        source.to_hbm_view(&mut device.tdma, target);
    }

    /// Writes a 1,024-row head-major DM macro-tile directly into `output` at `dest_row`.
    pub(crate) fn store_dm_macro<W: AxisName, C: M, Sub: AxisName>(
        &self,
        device: &mut Device,
        tile: &super::heads::tiles::Tile<
            bf16,
            W,
            Head,
            C,
            m![
                { super::heads::H<W, Head> } % ({ super::heads::tiles::K<W, Head> }),
                Sub,
                { super::heads::tiles::T<W, Head> } % ({ super::heads::tiles::D<W, Head> })
            ],
        >,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
        dest_row: usize,
    ) {
        use super::heads::tiles;
        type P<W> = Symbol<flash::HeadPairs<W>>;
        type K<S> = Symbol<KeyRows<S>>;
        type L = Symbol<super::Run<1024>>;
        const {
            assert!(Sub::SIZE == 4);
            assert!(tiles::Kept::<W, Head>::SIZE == Duo::SIZE);
            assert!(tiles::Strip::<W, Head>::SIZE == 256);
            assert!(KeyRows::<S>::SIZE >= 1024);
        }
        let to = dest_row.min(KeyRows::<S>::SIZE - 1024);
        // SAFETY: `2 * 32 * 4 * 4 == 1024` preserves monotonic row order into `L = Run<1024>`.
        let source = unsafe {
            tile.view().reshape::<
                C,
                m![{ L } / 512],
                m![{ P<W> } # ({ tiles::P<W, Head> }), { L } % 512 / 16],
                m![Duo, { L } % 16, Head],
            >()
        };
        // SAFETY: a head's keys across all spans are its keys in order.
        let target = unsafe {
            output
                .view_mut()
                .reshape::<C, m![{ P<W> }, Duo, { K<S> }, Head]>()
        }
        .tile::<m![{ K<S> }], 1024, m![
            { P<W> },
            Duo,
            { K<S> } = ({ L }) #{!} ({ K<S> }),
            Head
        ]>(to);
        // SAFETY: renaming the tiled 1024-row axis to `L` preserves every coordinate.
        let target =
            unsafe { target.reshape::<C, m![{ P<W> }, Duo, { L } #{!} ({ K<S> }), Head]>() };
        source.to_hbm_view(&mut device.tdma, target);
    }

    /// Copies only each run's non-strip-aligned prefix and suffix rows (`< strip`) from `input`
    /// into `output`, assuming interior `strip`-aligned strips were written directly from DM.
    pub(crate) fn write_boundaries<R: AxisName, W: AxisName, C: M, const N: usize>(
        &self,
        device: &mut Device,
        input: Source<'_, R, W, C>,
        plan: &PackPlan<R, S, N>,
        strip: usize,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
    ) {
        const {
            assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(flash::Duo::SIZE * flash::Head::SIZE));
            assert!(flash::Span::SIZE == 2048);
        }
        let mut idx = 0usize;
        let _ = plan.runs.map(|run| {
            let start = run.source.min(R::SIZE);
            let end = (start + run.rows).min(R::SIZE);
            if idx < 4 {
                let first_full = (start.div_ceil(strip) * strip).min(end);
                let last_full = (end / strip * strip).max(first_full);
                if first_full > start {
                    self.copy_short_run(
                        device,
                        input.value(),
                        output,
                        start,
                        run.destination,
                        first_full - start,
                    );
                }
                if end > last_full {
                    self.copy_short_run(
                        device,
                        input.value(),
                        output,
                        last_full,
                        run.destination + (last_full - start),
                        end - last_full,
                    );
                }
            } else if end > start {
                self.copy_run(
                    device,
                    input.value(),
                    output,
                    start,
                    run.destination,
                    end - start,
                );
            }
            idx += 1;
        });
    }

    fn placements_of<R: AxisName, const N: usize>(
        &self,
        plan: &PackPlan<R, S, N>,
    ) -> [(usize, usize, usize); N] {
        plan.placements()
    }

    fn copy_short_run<R: AxisName, W: AxisName, C: M>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, C, m![R, W]>,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
        from: usize,
        to: usize,
        rows: usize,
    ) {
        let from = from.min(R::SIZE);
        let to = to.min(KeyRows::<S>::SIZE);
        let rows = rows.min(R::SIZE - from).min(KeyRows::<S>::SIZE - to);
        if rows >= 128 {
            if const { R::SIZE >= 128 && KeyRows::<S>::SIZE >= 128 } {
                CopyRows::<S, 128>(PhantomData)
                    .forward(device, ((input, from), (&mut *output, to)));
                let shift = rows - 128;
                if shift > 0 {
                    CopyRows::<S, 128>(PhantomData)
                        .forward(device, ((input, from + shift), (&mut *output, to + shift)));
                }
            }
        } else if rows >= 64 {
            if const { R::SIZE >= 64 && KeyRows::<S>::SIZE >= 64 } {
                CopyRows::<S, 64>(PhantomData).forward(device, ((input, from), (&mut *output, to)));
                let shift = rows - 64;
                if shift > 0 {
                    CopyRows::<S, 64>(PhantomData)
                        .forward(device, ((input, from + shift), (&mut *output, to + shift)));
                }
            }
        } else {
            self.copy_tail::<R, W, C, 32>(device, input, output, (from, to, rows));
            self.copy_tail::<R, W, C, 16>(device, input, output, (from, to, rows));
            self.copy_tail::<R, W, C, 8>(device, input, output, (from, to, rows));
            self.copy_tail::<R, W, C, 4>(device, input, output, (from, to, rows));
            self.copy_tail::<R, W, C, 2>(device, input, output, (from, to, rows));
            self.copy_tail::<R, W, C, 1>(device, input, output, (from, to, rows));
        }
    }

    fn copy_tail<R: AxisName, W: AxisName, C: M, const LEN: usize>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, C, m![R, W]>,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
        (from, to, rows): (usize, usize, usize),
    ) {
        if const { R::SIZE >= LEN && KeyRows::<S>::SIZE >= LEN } {
            let first = rows / (2 * LEN) * (2 * LEN);
            for _ in 0..rows % (2 * LEN) / LEN {
                CopyRows::<S, LEN>(PhantomData)
                    .forward(device, ((input, from + first), (&mut *output, to + first)));
            }
        }
    }

    /// Writes a DM-resident key/value tile directly into head-major `output` at destination `span`.
    pub fn write_dm_tile<W: AxisName, C: M, Cluster: M, Slice: M, InSlice: M>(
        &self,
        device: &mut Device,
        tile: &DmTensor<bf16, C, Cluster, Slice, InSlice>,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
        span: usize,
    ) {
        tile.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<m![S], 1, m![
                { Symbol<flash::HeadPairs<W>> },
                Duo,
                S = 1 #{!} S,
                Span,
                Head
            ]>(span),
        );
    }

    /// Initialize all destination keys. `input` must initialize the plan's source interval;
    /// its Live metadata must contain that interval. Each valid run must contain finite values.
    /// Rows outside valid runs may be NaN, including modality guards and the allocation tail.
    /// Complete trailing spans are cleared BEFORE copies, so the valid portion of a partial
    /// span is restored before return. No valid source run is rounded up or over-read.
    pub fn write<R: AxisName, W: AxisName, C: M, const N: usize>(
        &self,
        device: &mut Device,
        input: Source<'_, R, W, C>,
        plan: &PackPlan<R, S, N>,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
    ) {
        const {
            assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(flash::Duo::SIZE * flash::Head::SIZE));
            assert!(flash::Span::SIZE == 2048);
        }
        self.clear::<W, C>(device, output, plan.keys / flash::Span::SIZE);
        // Aggregate iteration avoids a runtime select across the decoded scalar records.
        let _ = plan.runs.map(|run| {
            if run.rows > 0 {
                self.copy_run(
                    device,
                    input.value(),
                    output,
                    run.source,
                    run.destination,
                    run.rows,
                );
            }
        });
    }

    // Fixed-length views retain the source and destination capacity strides. This is the same
    // mapping as static Keys, with whole spans and exact binary tails instead of padded runs.
    fn copy_run<R: AxisName, W: AxisName, C: M>(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, C, m![R, W]>,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
        from: usize,
        to: usize,
        rows: usize,
    ) {
        let from = from.min(R::SIZE);
        let to = to.min(KeyRows::<S>::SIZE);
        let rows = rows.min(R::SIZE - from).min(KeyRows::<S>::SIZE - to);
        if const { R::SIZE >= 2048 && KeyRows::<S>::SIZE >= 2048 } {
            for piece in 0..rows / 2048 {
                CopyRows::<S, 2048>(PhantomData).forward(
                    device,
                    (
                        (input, from + piece * 2048),
                        (&mut *output, to + piece * 2048),
                    ),
                );
            }
        }
        // Higher bits give the offset, and this bit says whether its exact piece exists.
        // Derive each directly from `rows`; accumulating cursors recursively duplicates the
        // runtime address expressions in every subsequent fixed-length view.
        self.copy_tail::<R, W, C, 1024>(device, input, output, (from, to, rows));
        self.copy_tail::<R, W, C, 512>(device, input, output, (from, to, rows));
        self.copy_tail::<R, W, C, 256>(device, input, output, (from, to, rows));
        self.copy_tail::<R, W, C, 128>(device, input, output, (from, to, rows));
        self.copy_tail::<R, W, C, 64>(device, input, output, (from, to, rows));
        self.copy_tail::<R, W, C, 32>(device, input, output, (from, to, rows));
        self.copy_tail::<R, W, C, 16>(device, input, output, (from, to, rows));
        self.copy_tail::<R, W, C, 8>(device, input, output, (from, to, rows));
        self.copy_tail::<R, W, C, 4>(device, input, output, (from, to, rows));
        self.copy_tail::<R, W, C, 2>(device, input, output, (from, to, rows));
        self.copy_tail::<R, W, C, 1>(device, input, output, (from, to, rows));
    }

    fn clear<W: AxisName, C: M>(
        &self,
        device: &mut Device,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
        first: usize,
    ) {
        type P<W> = Symbol<flash::HeadPairs<W>>;
        if first < S::SIZE {
            let mut zero: ZeroAllSpans<W, C> = DmTensor::new();
            zero.view_mut()
                .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
            for offset in 0..S::SIZE - first {
                let span = first + offset;
                let target = output
                    .view_mut()
                    .tile::<m![S], 1, m![{ P<W> }, Duo, S = 1 #{!} S, Span, Head]>(span);
                zero.view().to_hbm_view(&mut device.tdma, target);
            }
        }
    }
}

impl<'a, R: AxisName, W: AxisName, S: AxisName, C: M, const N: usize>
    Op<(
        Live<&'a HbmTensor<bf16, C, m![R, W]>, R>,
        &PackPlan<R, S, N>,
    )> for PackKeys<S>
{
    type Output = flash::Tokens<S, flash::HeadPairs<W>, C>;
    fn forward(
        &self,
        device: &mut Device,
        (input, plan): (
            Live<&'a HbmTensor<bf16, C, m![R, W]>, R>,
            &PackPlan<R, S, N>,
        ),
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        self.write(device, input, plan, &mut output);
        output
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
fn encoded(value: usize) -> io::Result<i32> {
    i32::try_from(value).map_err(|_| invalid("row transport exceeds I32"))
}

#[cfg(test)]
pub(crate) mod tests {
    //! Checked valid-run plans and transport through the production K/V transpose and finite padding.

    use crate::ops::attention::flash::{Duo, Head, HeadPairs, Span, Tokens};
    use crate::ops::attention::full::{PackInputs, PackKeys, PackPlan};
    use crate::tensor::axis::Rows;
    use crate::tensor::parallel::Shard;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::{HbmBuffer, launch};

    type Chips = m![{ Symbol<Shard<4>> }];
    type Source<R, W> = HbmTensor<bf16, Chips, m![R, W]>;
    type Output<S, W> = Tokens<S, HeadPairs<W>, Chips>;
    type Outputs<S, W> = (Output<S, W>, Output<S, W>);
    type Request<R, S> = PackInputs<R, S, Chips, 12>;
    type Checked<R, S> = PackPlan<R, S, 12>;
    axes![ToyWidth = 256, Three = 3];
    const POISON: u16 = 0x7fc1;

    #[test]
    fn host_plan_rejects_invalid_prefixes_ranges_counts_and_overflow() {
        type P = PackPlan<Rows<4096>, Three, 2>;
        for runs in [
            vec![(12..13, 1..2)],                                 // destination gap
            vec![(12..14, 0..2), (20..21, 1..2)],                 // overlap
            vec![(12..14, 0..3)],                                 // unequal lengths
            vec![(11..13, 0..2)],                                 // before source initialization
            vec![(100..102, 0..2)],                               // after source initialization
            vec![(12..12, 0..0)],                                 // individual empty run
            vec![(12..13, 0..1), (13..14, 1..2), (14..15, 2..3)], // slots exhausted
        ] {
            assert_eq!(
                P::try_from_runs(12..101, runs).unwrap_err().kind(),
                std::io::ErrorKind::InvalidInput
            );
        }
        assert!(P::try_from_runs(0..4097, []).is_err());
        assert!(P::try_from_runs(std::ops::Range { start: 40, end: 30 }, []).is_err());
        type Small = PackPlan<Rows<8192>, Rows<1>, 1>;
        assert!(Small::try_from_runs(0..8192, [(0..2049, 0..2049)]).is_err());
        type Huge = Rows<{ usize::MAX }>;
        assert!(PackPlan::<Huge, Three, 1>::try_from_runs(0..i32::MAX as usize + 1, []).is_err());
        assert!(PackPlan::<Rows<1>, Huge, 1>::try_from_runs(0..1, []).is_err());
    }

    #[test]
    fn transport_uses_rows_preserves_repeated_sources_and_zeroes_unused_slots() {
        let plan = PackPlan::<Rows<8192>, Three, 4>::try_from_runs(
            37..8001,
            [(53..2123, 0..2070), (64..67, 2070..2073)],
        )
        .unwrap();
        let (header, runs) = plan.row_counts();
        assert_eq!(header, [37, 7964, 2, 2073]);
        assert_eq!(runs, [[53, 2070], [64, 3], [0, 0], [0, 0]]);
        assert_eq!(
            plan.runs().collect::<Vec<_>>(),
            [(53..2123, 0..2070), (64..67, 2070..2073)]
        );
        let empty = PackPlan::<Rows<8192>, Three, 4>::try_from_runs(8192..8192, []).unwrap();
        assert_eq!(empty.row_counts(), ([8192, 0, 0, 0], [[0, 0]; 4]));
        assert_eq!(empty.key_count(), 0);
    }

    // Exact finite BF16 payload, sensitive to chip, source row, head, feature and K/V plane.
    fn value(plane: usize, chip: usize, row: usize, column: usize) -> bf16 {
        let mut hash = (row as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)
            ^ (column as u64 + 1).wrapping_mul(0xbf58476d1ce4e5b9)
            ^ (chip as u64 + 1).wrapping_mul(0x94d049bb133111eb)
            ^ (plane as u64 + 1).wrapping_mul(0x2545f4914f6cdd1d);
        hash ^= hash >> 31;
        bf16::from_bits((0x2000 + (hash % 0x3f00) as u16) | ((hash >> 32) as u16 & 0x8000))
    }

    #[device(chip = 4)]
    fn pack_kv<R: AxisName, S: AxisName, W: AxisName>(
        device: &mut Device,
        request: &Request<R, S>,
        input: (&Source<R, W>, &Source<R, W>),
        output: &mut Outputs<S, W>,
    ) {
        let plan = request.read();
        let interval = plan.source_work();
        let op = PackKeys::<S>::default();
        op.write(device, interval.with(input.0), &plan, &mut output.0);
        op.write(device, interval.with(input.1), &plan, &mut output.1);
    }

    async fn input<R: AxisName, W: AxisName>(
        device: &mut Device,
        plane: usize,
        runs: &[(std::ops::Range<usize>, std::ops::Range<usize>)],
    ) -> Source<R, W> {
        let mut data = vec![bf16::from_bits(POISON); 4 * R::SIZE * W::SIZE];
        for chip in 0..4 {
            for (source, _) in runs {
                for row in source.clone() {
                    for column in 0..W::SIZE {
                        data[(chip * R::SIZE + row) * W::SIZE + column] =
                            value(plane, chip, row, column);
                    }
                }
            }
        }
        HostTensor::<bf16, m![{ Chips }, R, W]>::from_vec(data)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
    }

    async fn output<S: AxisName, W: AxisName>(device: &mut Device) -> Output<S, W> {
        let buffer = HbmBuffer::alloc_shared(device, S::SIZE * Span::SIZE * W::SIZE * 2).unwrap();
        let mut output = buffer.try_into().unwrap();
        // A nonzero finite pattern makes incomplete clearing distinguishable from NaN propagation.
        HostTensor::<bf16, m![{ Chips },{ Symbol<HeadPairs<W>> },Duo,S,Span,Head]>::from_vec(
            vec![bf16::from_bits(0x42a5); 4 * S::SIZE * Span::SIZE * W::SIZE],
        )
        .to_hbm(&mut device.pdma)
        .output(&mut output)
        .await
        .unwrap();
        output
    }

    async fn check<S: AxisName, W: AxisName>(
        device: &mut Device,
        buffer: HbmBuffer,
        plane: usize,
        sources: &[usize],
    ) {
        let capacity = S::SIZE * Span::SIZE;
        let row_bytes = Head::SIZE * 2;
        let mut checked = 0;
        // Read one head at a time in bounded chunks, independently of the device's run tiling.
        for head in 0..W::SIZE / Head::SIZE {
            for first in (0..capacity).step_by(512) {
                let rows = (capacity - first).min(512);
                let at = (head * capacity + first) * row_bytes;
                let data = buffer
                    .slice(.., at..at + rows * row_bytes)
                    .unwrap()
                    .to_host(&mut device.pdma)
                    .await
                    .unwrap();
                for chip in 0..4 {
                    for row in 0..rows {
                        for dim in 0..Head::SIZE {
                            let key = first + row;
                            let at = ((chip * rows + row) * Head::SIZE + dim) * 2;
                            let got = u16::from_le_bytes([data[at], data[at + 1]]);
                            let want = if key < sources.len() {
                                value(plane, chip, sources[key], head * Head::SIZE + dim).to_bits()
                            } else {
                                0
                            };
                            assert_eq!(
                                got, want,
                                "plane {plane}, chip {chip}, head {head}, key {key}, dim {dim}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
        eprintln!(
            "K/V plane {plane}: {checked} exact BF16 values, valid {} and zero suffix {}",
            sources.len(),
            capacity - sources.len()
        );
    }

    pub(crate) async fn run<R: AxisName, S: AxisName, W: AxisName>(
        device: &mut Device,
        plans: impl IntoIterator<Item = (PackPlan<R, S, 12>, Vec<usize>)>,
    ) {
        let mut outputs: Outputs<S, W> = (output(device).await, output(device).await);
        for (plan, sources) in plans {
            let runs: Vec<_> = plan.runs().collect();
            let query = input::<R, W>(device, 0, &runs).await;
            let value = input::<R, W>(device, 1, &runs).await;
            let request = Request::upload(device, &plan).await.unwrap();
            launch(
                pack_kv,
                (&mut *device, &request, (&query, &value), &mut outputs),
            )
            .await
            .unwrap();
            // Retain the allocations across changing requests, so stale valid keys must be cleared.
            let (key, value) = outputs;
            let key = key.into_buffer();
            let value = value.into_buffer();
            check::<S, W>(device, key.alias(..).unwrap(), 0, &sources).await;
            check::<S, W>(device, value.alias(..).unwrap(), 1, &sources).await;
            outputs = (key.try_into().unwrap(), value.try_into().unwrap());
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn unaligned_runs_cross_spans_and_empty_plan_clears_every_key() {
        let _lease = crate::tests::DEVICE.lock().await;
        type R = Rows<8192>;
        let lengths = [1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 2051];
        let mut next = 0;
        let runs: Vec<_> = lengths
            .into_iter()
            .enumerate()
            .map(|(i, n)| {
                let destination = next..next + n;
                next += n;
                (13 + 17 * i..13 + 17 * i + n, destination)
            })
            .collect();
        let plan = Checked::<R, Three>::try_from_runs(13..8180, runs).unwrap();
        let mut device = crate::tests::open(Topology { chips: 4, pes: 8 });
        let plans = [plan, Checked::try_from_runs(8192..8192, []).unwrap()].map(|plan| {
            let sources = plan.runs().flat_map(|(source, _)| source).collect();
            (plan, sources)
        });
        run::<R, Three, ToyWidth>(&mut device, plans).await;
    }
}
