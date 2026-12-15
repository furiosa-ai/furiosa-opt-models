//! Checked valid-row transfers into head-major attention keys and values.
//!
//! Model geometry supplies runs in destination order. Each run copies only its valid source
//! rows; checked destination offsets are transported explicitly. The same request plan is
//! reused for K and V.

use super::{Copy as CopyRows, KeyRows, flash};
use crate::Op;
use crate::load::Load;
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
type MacroHeadTile<W, C, Sub> = super::heads::tiles::Tile<
    bf16,
    W,
    Head,
    C,
    m![
        { super::heads::H<W, Head> } % ({ super::heads::tiles::K<W, Head> }),
        Sub,
        { super::heads::tiles::T<W, Head> } % ({ super::heads::tiles::D<W, Head> })
    ],
>;

/// Rows reserved at the tail of a key allocation for branchless direct-pack scratch writes.
pub const SCRATCH_TAIL: usize = 256;
const DIRECT_STRIP: usize = 256;

/// One interior strip interval direct-packed from DM without touching boundary staging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DirectRun {
    pub start: usize,
    pub end: usize,
    pub dest: usize,
}

/// Monotonic, source-disjoint direct-pack strip ranges for up to four runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DirectPlan {
    runs: [DirectRun; 4],
}

impl DirectPlan {
    pub(crate) const fn runs(&self) -> [DirectRun; 4] {
        self.runs
    }
}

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
/// overlap; destination runs must cover a contiguous prefix exactly once. `SCRATCH` reserves
/// that many trailing rows after the valid keys. Unused destination rows are initialized by
/// [`PackKeys`].
pub struct PackPlan<R, Spans, const N: usize, const SCRATCH: usize = 0> {
    start: usize,
    rows: usize,
    direct_mask: usize,
    keys: usize,
    runs: [Placement; N],
    shape: PhantomData<(R, Spans)>,
}

impl<R, S, const N: usize, const SCRATCH: usize> Copy for PackPlan<R, S, N, SCRATCH> {}
impl<R, S, const N: usize, const SCRATCH: usize> Clone for PackPlan<R, S, N, SCRATCH> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<R: AxisName, S: AxisName, const N: usize, const SCRATCH: usize> fmt::Debug
    for PackPlan<R, S, N, SCRATCH>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackPlan")
            .field("source", &(self.start..self.start + self.rows))
            .field("runs", &self.run_count())
            .field("keys", &self.keys)
            .field("scratch", &SCRATCH)
            .field("source_capacity", &R::SIZE)
            .field("key_capacity", &S::SIZE.checked_mul(flash::Span::SIZE))
            .finish()
    }
}

impl<R: AxisName, S: AxisName, const N: usize, const SCRATCH: usize> PackPlan<R, S, N, SCRATCH> {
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
            direct_mask: 0,
            keys: 0,
            runs: [Placement::default(); N],
            shape: PhantomData,
        };
        encoded(plan.start)?;
        encoded(plan.rows)?;
        for (count, (from, to)) in runs.into_iter().enumerate() {
            if count == N {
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
            plan.runs[count] = Placement {
                source: from.start,
                destination: to.start,
                rows: length,
            };
            plan.keys = to.end;
        }
        let required = plan
            .keys
            .checked_add(SCRATCH)
            .ok_or_else(|| invalid("key count plus scratch tail overflows usize"))?;
        if required > capacity {
            return Err(invalid(
                "key spans must leave room for the trailing scratch block",
            ));
        }
        plan.direct_mask = plan.compute_direct_mask();
        Ok(plan)
    }

    pub fn source_work(&self) -> Live<(), R> {
        Live::all().subrange(self.start, self.rows)
    }
    pub fn key_count(&self) -> usize {
        self.keys
    }

    /// Monotonic, source-disjoint 256-row interior strip ranges gated by the host-checked mask.
    /// Disabled slots are `(0, 0, 0)` so each run is independent without chained expressions.
    #[cfg(test)]
    pub(crate) fn direct_plan(&self) -> DirectPlan {
        DirectPlan {
            runs: [
                self.direct_slot::<0>(),
                self.direct_slot::<1>(),
                self.direct_slot::<2>(),
                self.direct_slot::<3>(),
            ],
        }
    }

    #[cfg(test)]
    fn direct_slot<const IDX: usize>(&self) -> DirectRun {
        if const { IDX < N } && (self.direct_mask / (1 << IDX)) % 2 == 1 {
            let run = self.runs[IDX];
            let a = run.source.div_ceil(DIRECT_STRIP);
            let b = (run.source + run.rows) / DIRECT_STRIP;
            DirectRun {
                start: a,
                end: b,
                dest: run.destination + a * DIRECT_STRIP - run.source,
            }
        } else {
            DirectRun {
                start: 0,
                end: 0,
                dest: 0,
            }
        }
    }

    fn run_count(&self) -> usize {
        self.runs.iter().take_while(|run| run.rows > 0).count()
    }

    fn compute_direct_mask(&self) -> usize {
        let count = self.run_count();
        let first_tile = self.start / DIRECT_STRIP;
        let end_tile = (self.start + self.rows)
            .div_ceil(DIRECT_STRIP)
            .max(first_tile);
        let mut cursor = first_tile;
        let mut mask = 0usize;
        for idx in 0..4.min(N).min(count) {
            let run = self.runs[idx];
            let start = run.source.min(R::SIZE);
            let end = (start + run.rows).min(R::SIZE);
            let a = start.div_ceil(DIRECT_STRIP).max(first_tile).min(end_tile);
            let b = (end / DIRECT_STRIP).min(end_tile).max(a);
            let a_row = a * DIRECT_STRIP;
            let b_row = b * DIRECT_STRIP;
            let disjoint = b > a
                && a >= cursor
                && (0..count).all(|other_idx| {
                    if other_idx == idx {
                        return true;
                    }
                    let other = self.runs[other_idx];
                    let os = other.source.min(R::SIZE);
                    let oe = (os + other.rows).min(R::SIZE);
                    !(oe > a_row && os < b_row)
                });
            if disjoint {
                cursor = b;
                mask |= 1 << idx;
            }
        }
        mask
    }
    /// Host inspection of the exact source/destination runs in their transfer order.
    pub fn runs(&self) -> impl Iterator<Item = (Range<usize>, Range<usize>)> + '_ {
        self.runs.iter().take(self.run_count()).map(|run| {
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
                self.run_count() as i32,
                self.keys as i32,
            ],
            self.runs.map(|run| [run.source as i32, run.rows as i32]),
        )
    }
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
pub struct PackInputs<
    R,
    S,
    C: M,
    const N: usize,
    const MIN_KEYS: usize = 0,
    const SCRATCH: usize = 0,
> {
    start: Value<C>,
    rows: Value<C>,
    direct_mask: Value<C>,
    keys: flash::KeyCount<S, C, MIN_KEYS>,
    runs: [RunInput<C>; N],
    shape: PhantomData<(R, S)>,
}

impl<R: AxisName, S: AxisName, C: M, const N: usize, const MIN_KEYS: usize, const SCRATCH: usize>
    PackInputs<R, S, C, N, MIN_KEYS, SCRATCH>
{
    pub async fn upload(
        device: &mut Device,
        plan: &PackPlan<R, S, N, SCRATCH>,
    ) -> io::Result<Self> {
        let upload = async |device: &mut Device, value| {
            HostTensor::<i32, m![1]>::from_vec([value])
                .to_hbm::<C, m![1]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)
        };
        let start = upload(device, plan.start as i32).await?;
        let rows = upload(device, plan.rows as i32).await?;
        let direct_mask = upload(device, plan.direct_mask as i32).await?;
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
            direct_mask,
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

    /// Decode only the packed key count without loading any run descriptors into SPM.
    pub(crate) fn read_key_count(&self) -> usize {
        self.key_count().extent::<m![{ Symbol<KeyRows<S>> }]>()
    }

    /// Decode only the host-checked direct-pack runs (at most four) to keep SPM pressure low.
    pub(crate) fn read_direct(&self) -> DirectPlan {
        let mask = self.direct_mask.extent::<m![16]>();
        DirectPlan {
            runs: [
                self.direct_input_slot::<0>(mask),
                self.direct_input_slot::<1>(mask),
                self.direct_input_slot::<2>(mask),
                self.direct_input_slot::<3>(mask),
            ],
        }
    }

    fn direct_input_slot<const IDX: usize>(&self, mask: usize) -> DirectRun {
        if const { IDX < N } && (mask / (1 << IDX)) % 2 == 1 {
            let source = self.runs[IDX].source.extent::<m![R]>();
            let rows = self.runs[IDX].rows.extent::<m![R]>();
            let destination = self.runs[IDX]
                .destination
                .extent::<m![{ Symbol<KeyRows<S>> }]>();
            let a = source.div_ceil(DIRECT_STRIP);
            let b = (source + rows) / DIRECT_STRIP;
            DirectRun {
                start: a,
                end: b,
                dest: destination + a * DIRECT_STRIP - source,
            }
        } else {
            DirectRun {
                start: 0,
                end: 0,
                dest: 0,
            }
        }
    }

    /// Decode before numerical work. The opaque payload comes only from host validation;
    /// source-prefix containment and contiguous destination coverage are checked there.
    /// Individual fields are bounded here, and the leaf bounds each source/destination
    /// transfer to its allocation. Keeping direct scalar fields avoids recursively expanded
    /// address expressions on the retained compiler.
    pub fn read(&self) -> PackPlan<R, S, N, SCRATCH> {
        const {
            assert!(N.checked_mul(R::SIZE).is_some());
        }
        let start = self.start.extent::<m![R]>();
        let rows = self.rows.extent::<m![R]>();
        let direct_mask = self.direct_mask.extent::<m![16]>();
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
            direct_mask,
            keys,
            runs,
            shape: PhantomData,
        }
    }
}

impl<R, S, C: M, const N: usize, const SCRATCH: usize>
    PackInputs<R, S, C, N, { flash::MULTI_SPAN_MIN_KEYS }, SCRATCH>
{
    /// The same uploaded extent, checked for the SinglePass sweep.
    pub(crate) fn flash_key_count(&self) -> &flash::KeyCount<S, C> {
        &self.keys
    }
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
    /// Clear trailing key spans from `keys / Span::SIZE` to `S::SIZE` with finite zeros.
    pub(crate) fn clear_trailing<W: AxisName, C: M>(
        &self,
        device: &mut Device,
        keys: usize,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
    ) {
        self.clear::<W, C>(device, output, keys / flash::Span::SIZE);
    }

    /// Clear the final 256-row scratch slot of `output` with finite zeros after direct writes.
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

    /// Write a head-major DM rotary strip (`Columns`) directly into `output` at `dest_row`.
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
        if const {
            tiles::Kept::<W, Head>::SIZE == Duo::SIZE
                && tiles::Strip::<W, Head>::SIZE == 256
                && KeyRows::<S>::SIZE >= 256
        } {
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
    }

    /// Write a 1,024-row head-major DM macro-tile directly into `output` at `dest_row`.
    pub(crate) fn store_dm_macro<W: AxisName, C: M, Sub: AxisName>(
        &self,
        device: &mut Device,
        tile: &MacroHeadTile<W, C, Sub>,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
        dest_row: usize,
    ) {
        use super::heads::tiles;
        type P<W> = Symbol<flash::HeadPairs<W>>;
        type K<S> = Symbol<KeyRows<S>>;
        type L = Symbol<super::Run<1024>>;
        if const {
            Sub::SIZE == 4
                && tiles::Kept::<W, Head>::SIZE == Duo::SIZE
                && tiles::Strip::<W, Head>::SIZE == 256
                && KeyRows::<S>::SIZE >= 1024
        } {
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
    }

    /// Copy each run's rows outside direct-packed strips, streaming one run at a time from HBM.
    pub(crate) fn write_boundaries<
        R: AxisName,
        W: AxisName,
        C: M,
        const N: usize,
        const MIN_KEYS: usize,
        const SCRATCH: usize,
    >(
        &self,
        device: &mut Device,
        input: Source<'_, R, W, C>,
        inputs: &PackInputs<R, S, C, N, MIN_KEYS, SCRATCH>,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
    ) {
        const {
            assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(flash::Duo::SIZE * flash::Head::SIZE));
            assert!(flash::Span::SIZE == 2048);
        }
        let mask = inputs.direct_mask.extent::<m![16]>();
        let mut idx = 0usize;
        let _ = [(); N].map(|_| {
            let rows = inputs.runs[idx].rows.extent::<m![R]>();
            if rows > 0 {
                let start = inputs.runs[idx].source.extent::<m![R]>();
                let destination = inputs.runs[idx]
                    .destination
                    .extent::<m![{ Symbol<KeyRows<S>> }]>();
                let end = start + rows;
                let direct_eligible = match idx {
                    0 => mask % 2 == 1,
                    1 => (mask / 2) % 2 == 1,
                    2 => (mask / 4) % 2 == 1,
                    3 => (mask / 8) % 2 == 1,
                    _ => false,
                };
                if direct_eligible {
                    let first_full = start.div_ceil(DIRECT_STRIP) * DIRECT_STRIP;
                    let last_full = (end / DIRECT_STRIP) * DIRECT_STRIP;
                    if first_full > start {
                        self.copy_short_run(
                            device,
                            input.value(),
                            output,
                            start,
                            destination,
                            first_full - start,
                        );
                    }
                    if end > last_full {
                        self.copy_short_run(
                            device,
                            input.value(),
                            output,
                            last_full,
                            destination + (last_full - start),
                            end - last_full,
                        );
                    }
                } else {
                    self.copy_run(device, input.value(), output, start, destination, rows);
                }
            }
            idx += 1;
        });
    }

    /// Copy every valid run from HBM one descriptor at a time without pinning all runs in SPM.
    pub(crate) fn write_from_inputs<
        R: AxisName,
        W: AxisName,
        C: M,
        const N: usize,
        const MIN_KEYS: usize,
        const SCRATCH: usize,
    >(
        &self,
        device: &mut Device,
        input: Source<'_, R, W, C>,
        inputs: &PackInputs<R, S, C, N, MIN_KEYS, SCRATCH>,
        output: &mut flash::Tokens<S, flash::HeadPairs<W>, C>,
    ) {
        const {
            assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(flash::Duo::SIZE * flash::Head::SIZE));
            assert!(flash::Span::SIZE == 2048);
        }
        self.clear_trailing(device, inputs.read_key_count(), output);
        let mut idx = 0usize;
        let _ = [(); N].map(|_| {
            let rows = inputs.runs[idx].rows.extent::<m![R]>();
            if rows > 0 {
                let start = inputs.runs[idx].source.extent::<m![R]>();
                let destination = inputs.runs[idx]
                    .destination
                    .extent::<m![{ Symbol<KeyRows<S>> }]>();
                self.copy_run(device, input.value(), output, start, destination, rows);
            }
            idx += 1;
        });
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
        if rows > 256 {
            self.copy_run(device, input, output, from, to, rows);
            return;
        }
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
            macro_rules! tail {
                ($length:literal) => {
                    if const { R::SIZE >= $length && KeyRows::<S>::SIZE >= $length } {
                        let first = rows / (2 * $length) * (2 * $length);
                        for _ in 0..rows % (2 * $length) / $length {
                            CopyRows::<S, $length>(PhantomData).forward(
                                device,
                                ((input, from + first), (&mut *output, to + first)),
                            );
                        }
                    }
                };
            }
            tail!(32);
            tail!(16);
            tail!(8);
            tail!(4);
            tail!(2);
            tail!(1);
        }
    }

    /// Initialize all destination keys. `input` must initialize the plan's source interval;
    /// its Live metadata must contain that interval. Each valid run must contain finite values.
    /// Rows outside valid runs may be NaN, including modality guards and the allocation tail.
    /// Complete trailing spans are cleared BEFORE copies, so the valid portion of a partial
    /// span is restored before return. No valid source run is rounded up or over-read.
    pub fn write<R: AxisName, W: AxisName, C: M, const N: usize, const SCRATCH: usize>(
        &self,
        device: &mut Device,
        input: Source<'_, R, W, C>,
        plan: &PackPlan<R, S, N, SCRATCH>,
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
        macro_rules! tail {
            ($length:literal) => {
                if const { R::SIZE >= $length && KeyRows::<S>::SIZE >= $length } {
                    let first = rows / (2 * $length) * (2 * $length);
                    for _ in 0..rows % (2 * $length) / $length {
                        CopyRows::<S, $length>(PhantomData)
                            .forward(device, ((input, from + first), (&mut *output, to + first)));
                    }
                }
            };
        }
        tail!(1024);
        tail!(512);
        tail!(256);
        tail!(128);
        tail!(64);
        tail!(32);
        tail!(16);
        tail!(8);
        tail!(4);
        tail!(2);
        tail!(1);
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

impl<'a, R: AxisName, W: AxisName, S: AxisName, C: M, const N: usize, const SCRATCH: usize>
    Op<(
        Live<&'a HbmTensor<bf16, C, m![R, W]>, R>,
        &PackPlan<R, S, N, SCRATCH>,
    )> for PackKeys<S>
{
    type Output = flash::Tokens<S, flash::HeadPairs<W>, C>;
    fn forward(
        &self,
        device: &mut Device,
        (input, plan): (
            Live<&'a HbmTensor<bf16, C, m![R, W]>, R>,
            &PackPlan<R, S, N, SCRATCH>,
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

    /// Host construction enforces the reserved trailing scratch block when `SCRATCH > 0`.
    #[test]
    fn scratch_plan_enforces_trailing_slot_at_host_boundary() {
        use super::SCRATCH_TAIL;
        type OneSpan = PackPlan<Rows<4096>, Rows<1>, 2, { SCRATCH_TAIL }>;
        let max_keys = Span::SIZE - SCRATCH_TAIL;
        let ok = OneSpan::try_from_runs(0..4096, [(0..max_keys, 0..max_keys)]).unwrap();
        assert_eq!(ok.key_count(), max_keys);
        assert_eq!(
            OneSpan::try_from_runs(0..4096, [(0..max_keys + 1, 0..max_keys + 1)])
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::InvalidInput
        );
        type OversizedScratch = PackPlan<Rows<4096>, Rows<1>, 1, { Span::SIZE + 1 }>;
        assert_eq!(
            OversizedScratch::try_from_runs(0..0, [])
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::InvalidInput
        );
    }

    /// `direct_plan` stays monotonic and source-disjoint across `< 4`, unsorted, and overlapping runs.
    #[test]
    fn direct_plan_is_monotonic_for_few_unsorted_and_overlapping_runs() {
        use super::DirectRun;

        let check_monotonic = |first: usize, end: usize, runs: [DirectRun; 4]| {
            let mut cursor = first;
            for r in runs {
                if r.end > r.start {
                    assert!(r.start >= cursor, "non-monotonic start: {runs:?}");
                    assert!(r.end <= end, "past end_tile: {runs:?}");
                    cursor = r.end;
                } else {
                    assert_eq!(
                        r,
                        DirectRun {
                            start: 0,
                            end: 0,
                            dest: 0
                        }
                    );
                }
            }
        };

        let one_of_two =
            PackPlan::<Rows<4096>, Three, 2>::try_from_runs(0..4096, [(100..900, 0..800)]).unwrap();
        let d = one_of_two.direct_plan().runs();
        check_monotonic(0, 16, d);
        assert_eq!(
            d[0],
            DirectRun {
                start: 1,
                end: 3,
                dest: 156
            }
        );
        for run in &d[1..4] {
            assert_eq!(
                *run,
                DirectRun {
                    start: 0,
                    end: 0,
                    dest: 0
                }
            );
        }

        let two_of_six = PackPlan::<Rows<4096>, Three, 6>::try_from_runs(
            0..4096,
            [(0..512, 0..512), (1024..1536, 512..1024)],
        )
        .unwrap();
        let d = two_of_six.direct_plan().runs();
        check_monotonic(0, 16, d);
        assert_eq!(
            d[0],
            DirectRun {
                start: 0,
                end: 2,
                dest: 0
            }
        );
        assert_eq!(
            d[1],
            DirectRun {
                start: 4,
                end: 6,
                dest: 512
            }
        );
        assert_eq!(
            d[2],
            DirectRun {
                start: 0,
                end: 0,
                dest: 0
            }
        );
        assert_eq!(
            d[3],
            DirectRun {
                start: 0,
                end: 0,
                dest: 0
            }
        );

        let unsorted = PackPlan::<Rows<4096>, Three, 4>::try_from_runs(
            0..4096,
            [(1024..1536, 0..512), (0..512, 512..1024)],
        )
        .unwrap();
        let d = unsorted.direct_plan().runs();
        check_monotonic(0, 16, d);
        assert_eq!(
            d[0],
            DirectRun {
                start: 4,
                end: 6,
                dest: 0
            }
        );
        assert_eq!(
            d[1],
            DirectRun {
                start: 0,
                end: 0,
                dest: 0
            }
        );

        let overlapping = PackPlan::<Rows<4096>, Three, 4>::try_from_runs(
            0..4096,
            [(0..512, 0..512), (256..768, 512..1024)],
        )
        .unwrap();
        let d = overlapping.direct_plan().runs();
        check_monotonic(0, 16, d);
        for r in d {
            assert_eq!(r.start, r.end);
        }

        let tail_overlap = PackPlan::<Rows<4096>, Three, 6>::try_from_runs(
            0..4096,
            [
                (0..1024, 0..1024),
                (1024..1536, 1024..1536),
                (1536..2048, 1536..2048),
                (2048..2560, 2048..2560),
                (256..300, 2560..2604),
            ],
        )
        .unwrap();
        let d = tail_overlap.direct_plan().runs();
        check_monotonic(0, 16, d);
        assert_eq!(
            d[0],
            DirectRun {
                start: 0,
                end: 0,
                dest: 0
            }
        );
        assert_eq!(
            d[1],
            DirectRun {
                start: 4,
                end: 6,
                dest: 1024
            }
        );
        assert_eq!(
            d[2],
            DirectRun {
                start: 6,
                end: 8,
                dest: 1536
            }
        );
        assert_eq!(
            d[3],
            DirectRun {
                start: 8,
                end: 10,
                dest: 2048
            }
        );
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
