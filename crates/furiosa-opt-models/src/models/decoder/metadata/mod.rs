//! The metadata of a decoder call: sequence splitting, host-packed device arrays, and batch
//! execution.
//!
//! - [`split`] validates `sequences` against [`Limits`] and `caches` and partitions them into
//!   conflict-free sub-calls within row, prompt-slot, wave, and adapter budgets.
//! - [`paged`] and [`windowed`] pack each sub-call into [`Batch`]es and launch them through
//!   [`Metadata::run`], returning kept rows in sequence order. A decoder of a partitioned cache lays
//!   each sub-call out as a [`Plan`] and launches it itself.

pub(crate) mod paged;
pub(crate) mod windowed;

use super::adapters::{Adapter, SLOTS};
use super::cache::{Role, Spec, Table, Window};
use super::deepseek_v4::Plan;
use super::{Cache, Input, Keep, Limits, Mask, Position, Sequence};
use crate::Error;
use crate::models::arrays::{Array, Arrays, Place, ToDevice};
use crate::tensor::{Dtype, Memory, Rows, Running, Tensor, accepted, block_on, device, host};
use furiosa_opt_kernels::tensor::cache::Block;
use furiosa_opt_std::prelude::{self, *};
use furiosa_opt_std::runtime::Prepared;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashSet;
use std::mem;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

/// Rotary positions are F32 values, exact below this.
const POSITIONS: usize = 1 << 24;

/// Columns per wide attention wave.
const WIDE_COLUMNS: usize = 16;

/// The metadata of one call in memory `X`: what its rows are, which its batches read beside their
/// token IDs.
#[derive(Clone, Debug)]
pub struct Metadata<X: Memory = device::Dram> {
    arrays: Arrays<X>,
    /// The batches, in the order they run.
    pub(super) batches: Arc<[Batch]>,
    /// Each sequence's rows of the flat input.
    pub(super) sequences: Arc<[Range<usize>]>,
    /// Entries of each cache the call was packed on.
    pub(super) counts: Arc<[usize]>,
}

/// One batch of a call.
#[derive(Debug)]
pub(crate) struct Batch {
    /// The number of arrays it reads, the first of them its rows' token IDs.
    pub(super) arrays: usize,
    /// Runs of the flat input's rows and the batch's rows they fill.
    pub(super) rows: Vec<(Range<usize>, Range<usize>)>,
    /// The rows it returns, each by its place in the batch's output and among the call's kept rows.
    pub(super) kept: Vec<(usize, usize)>,
    /// The adapter of each slot it uses.
    pub(super) adapters: Vec<Adapter>,
    /// What a decoder of a partitioned cache runs in place of the above.
    pub(super) plan: Option<Arc<Plan>>,
}

impl Metadata<host::Dram> {
    /// Validates `sequences`, splits them into legal parts, and packs every batch into one host
    /// transfer.
    pub(super) fn pack(
        sequences: &[Sequence],
        limits: &Limits,
        caches: &[&Cache],
        pack: impl Fn(&[Sequence], usize, usize) -> Result<Vec<(Vec<Array>, Batch)>, Error>,
    ) -> Result<Self, Error> {
        let (mut arrays, mut batches) = (Vec::new(), Vec::new());
        let (mut input, mut returned) = (0, 0);
        for part in split(sequences, limits, caches)? {
            let part_rows: usize = part.iter().map(|seq| seq.len.get()).sum();
            let part_kept: usize = part
                .iter()
                .map(|seq| kept_range(&seq.keep, seq.len.get()).len())
                .sum();
            for (own, batch) in pack(&part, input, returned)? {
                arrays.extend(own);
                batches.push(batch);
            }
            input += part_rows;
            returned += part_kept;
        }
        if arrays.iter().any(|(values, words)| values.len() > *words) {
            return Err(Error::invalid(
                "a launch operand exceeds the compiled envelope",
            ));
        }
        let mut end = 0;
        let spans = (sequences.iter())
            .map(|sequence| {
                let start = end;
                end += sequence.len.get();
                start..end
            })
            .collect();
        Ok(Self {
            arrays: Arrays::pack(&arrays)?,
            batches: batches.into(),
            sequences: spans,
            counts: caches.iter().map(|cache| cache.count()).collect(),
        })
    }

    /// Prepares a copy to every chip of `device` in one transfer: `.await` runs it, `.submit()`
    /// only starts it, and [`Prepared::output`] writes it into metadata placed before, which no
    /// clone may share.
    pub fn to_device<'a>(&'a self, device: &'a mut Device) -> Prepared<ToDevice<'a, Self>> {
        Place::to_device(self, device)
    }

    fn with(&self, arrays: Arrays) -> Metadata {
        Metadata {
            arrays,
            batches: Arc::clone(&self.batches),
            sequences: Arc::clone(&self.sequences),
            counts: Arc::clone(&self.counts),
        }
    }
}

impl Place for Metadata<host::Dram> {
    type Placed = Metadata;

    fn empty(device: &Device, host: &Self) -> Result<Metadata, Error> {
        Ok(host.with(Place::empty(device, &host.arrays)?))
    }

    fn fill(
        &self,
        device: &mut Device,
        placed: &mut Metadata,
    ) -> Result<Running<()>, prelude::Error> {
        let copy = self.arrays.fill(device, &mut placed.arrays)?;
        *placed = self.with(placed.arrays.clone());
        Ok(copy)
    }
}

impl Metadata {
    /// Uninitialized memory of `device` with room for what `host` packs, which a call refuses before
    /// a copy fills it.
    pub fn empty(device: &Device, host: &Metadata<host::Dram>) -> Result<Self, Error> {
        Place::empty(device, host)
    }

    /// Runs the batches in turn on the call's token IDs and returns the kept rows, each a `Row` of
    /// `T`. `submit` launches one over its token IDs, its adapters, and the views of its other
    /// arrays, returning its output buffer.
    pub(super) fn run<T: Scalar, Row: M>(
        &self,
        device: &mut Device,
        ids: &HbmBuffer,
        mut submit: impl FnMut(
            &mut Device,
            &HbmBuffer,
            &[Adapter],
            &mut dyn Iterator<Item = HbmBuffer>,
        ) -> Result<HbmBuffer, Error>,
    ) -> Result<Tensor, Error> {
        let tokens = self.tokens(device, ids)?;
        let mut views = self.arrays.unpack()?.into_iter();
        let written = (self.batches.iter().zip(&tokens))
            .map(|(batch, tokens)| {
                Arrays::next(&mut views)?;
                let mut own = views.by_ref().take(batch.arrays - 1);
                submit(&mut *device, tokens, &batch.adapters, &mut own)
            })
            .collect::<Result<_, Error>>()?;
        Batch::gather::<T, Row>(&self.batches, device, written)
    }

    /// The token IDs of each batch's rows, out of `ids`, which holds those of the call's sequences
    /// in turn; rows past a batch's hold token 0.
    fn tokens(&self, device: &mut Device, ids: &HbmBuffer) -> Result<Vec<HbmBuffer>, Error> {
        let row = Rows::<i32, m![1]>::bytes();
        let bytes = |rows: &Range<usize>| rows.start * row..rows.end * row;
        let views = self.arrays.unpack()?;
        let mut first = 0;
        let (mut tokens, mut sources, mut targets) = (Vec::new(), Vec::new(), Vec::new());
        for batch in self.batches.iter() {
            let own = &views[first];
            first += batch.arrays;
            // A lone run of the envelope's rows is read in place, sparing a copy.
            if let [(read, _)] = &batch.rows[..]
                && read.start == 0
                && read.len() * row == own.size()
            {
                tokens.push(ids.alias(bytes(read))?);
                continue;
            }
            for (read, filled) in &batch.rows {
                sources.push(ids.alias(bytes(read))?);
                targets.push(own.alias(bytes(filled))?);
            }
            tokens.push(own.alias(..)?);
        }
        if !sources.is_empty() {
            let copy = device.pdma.copy(sources.iter().zip(&mut targets)).submit();
            drop(accepted(Box::pin(copy))?);
        }
        Ok(tokens)
    }
}

impl Batch {
    /// The rows a call of `batches` keeps, each a `Row` of `T`, out of what each batch wrote.
    fn gather<T: Scalar, Row: M>(
        batches: &[Self],
        device: &mut Device,
        written: Vec<HbmBuffer>,
    ) -> Result<Tensor, Error> {
        // No output names the cache writes of a last batch that returns no row, so wait for them.
        if let Some((batch, last)) = batches.iter().zip(&written).last()
            && batch.kept.is_empty()
        {
            block_on(last.ready())?;
        }
        let kept: usize = batches.iter().map(|batch| batch.kept.len()).sum();
        if kept == 0 {
            drop(written);
            // The runtime allocates whole words of eight bytes, also for a call that keeps no row.
            let empty = HbmBuffer::alloc(&*device, size_of::<u64>())?;
            return Rows::<T, Row>::new(&empty, 0..0)?.into_tensor::<m![1]>();
        }
        let returning =
            || (batches.iter().zip(&written)).filter(|(batch, _)| !batch.kept.is_empty());
        // A lone batch that leads with the kept rows returns them in place, sparing a copy.
        if returning().count() == 1
            && let Some((batch, rows)) = returning().next()
            && batch.kept.iter().all(|(from, to)| from == to)
        {
            return Rows::<T, Row>::new(rows, 0..kept)?.into_tensor::<m![1]>();
        }
        let row = Rows::<T, Row>::bytes();
        let output = HbmBuffer::alloc(&*device, (kept * row).next_multiple_of(size_of::<u64>()))?;
        let (mut sources, mut targets) = (Vec::new(), Vec::new());
        for (batch, rows) in returning() {
            for run in (batch.kept).chunk_by(|a, b| (a.0 + 1, a.1 + 1) == *b) {
                let ((from, to), len) = (run[0], run.len());
                sources.push(rows.alias(from * row..(from + len) * row)?);
                targets.push(output.alias(to * row..(to + len) * row)?);
            }
        }
        if !sources.is_empty() {
            let copy = device.pdma.copy(sources.iter().zip(&mut targets)).submit();
            drop(accepted(Box::pin(copy))?);
        }
        Rows::<T, Row>::new(&output, 0..kept)?.into_tensor::<m![1]>()
    }
}

/// Validates `sequences` against `limits` and `caches`, then splits them into conflict-free parts
/// that each fit within row, prompt-slot, wave, and adapter limits.
pub(crate) fn split<'s>(
    sequences: &'s [Sequence],
    limits: &Limits,
    caches: &[&Cache],
) -> Result<Vec<Cow<'s, [Sequence]>>, Error> {
    check(sequences)?;
    let unsupported = |reason: &str| Error::Unsupported {
        name: "sequences".into(),
        reason: reason.into(),
    };
    Cache::check_all(&limits.cache, caches)?;
    let slots = limits.adapters.map_or(0, |held| held.slots.min(SLOTS));
    for sequence in sequences {
        sequence.admit(limits, slots)?;
    }
    if limits.rows == 0 {
        return Err(Error::invalid("decoder row limit must be positive"));
    }
    if let [
        Spec::Partitioned {
            blocks,
            chips,
            roles,
            ..
        },
    ] = limits.cache.as_slice()
    {
        return partition(sequences, limits.rows / chips, (*blocks, *chips), roles);
    }
    // A windowed cache's table is indexed by position as a whole one is; the read drops the
    // blocks below a row's window, so the host checks every cache alike.
    let blocks: Vec<(usize, Window)> = (limits.cache.iter())
        .map(|spec| match spec {
            Spec::Paged {
                block_size, window, ..
            } => Ok((*block_size, *window)),
            Spec::Recurrent { .. } | Spec::Partitioned { .. } => {
                Err(unsupported("a call takes paged caches"))
            }
        })
        .collect::<Result<_, Error>>()?;
    if blocks.is_empty() {
        return Err(unsupported("a call takes paged caches"));
    }
    let mut tables: Vec<Vec<&[u32]>> = Vec::with_capacity(sequences.len());
    for sequence in sequences {
        if sequence.cache.len() != blocks.len() {
            return Err(Error::invalid("request holds a table for each cache"));
        }
        let own = (sequence.cache.iter())
            .map(|table| match table {
                Table::Paged(ids) => Ok(ids.as_slice()),
                Table::Recurrent { .. } | Table::Partitioned(_) => {
                    Err(unsupported("only paged cache tables are served"))
                }
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let end = sequence.past + sequence.len.get();
        for ((&ids, &(block, window)), cache) in own.iter().zip(&blocks).zip(caches) {
            let used = end.div_ceil(block);
            if used > ids.len() {
                return Err(Error::invalid(
                    "request has fewer blocks than its positions need",
                ));
            }
            if !ids[..used].iter().all(|&id| (id as usize) < cache.count()) {
                return Err(Error::invalid("block ID is outside the cache"));
            }
            let mut written = HashSet::with_capacity(sequence.len.get());
            if !(sequence.past..end)
                .all(|p| written.insert(ids[p / block] as usize * block + p % block))
            {
                return Err(Error::invalid("two appended positions share a cache slot"));
            }
            // The cached positions that the first appended row attends to; later rows see no older.
            let past = sequence.past;
            let first = match window {
                Window::Full => 0,
                Window::Sliding(width) => (past + 1).saturating_sub(width),
                Window::Chunked(width) => past - past % width,
            };
            // The slots of the block at `at` that hold positions from `start` to `end`.
            let slots = |at: usize, start: usize, end: usize| {
                start.saturating_sub(at * block)..(end - at * block).min(block)
            };
            let overwritten = (past / block..used).any(|own| {
                let write = slots(own, past, end);
                (first / block..past.div_ceil(block))
                    .filter(|&held| ids[held] == ids[own])
                    .map(|held| slots(held, first, past))
                    .any(|read| read.start < write.end && write.start < read.end)
            });
            if overwritten {
                return Err(Error::invalid(
                    "an appended position overwrites a cached one of its sequence",
                ));
            }
        }
        tables.push(own);
    }

    let fixed = limits.prompt_slots.is_none();
    let (mut parts, mut read, mut written) = (Vec::new(), HashSet::new(), HashSet::new());
    let (mut at, mut start) = (0, 0);
    while at < sequences.len() {
        read.clear();
        written.clear();
        let (mut part, mut adapters) = (Vec::new(), Vec::new());
        let (mut count, mut prompts) = (0, 0);
        let (mut item_keys, mut item_cols) = (Vec::new(), 0usize);
        while let Some(sequence) = sequences.get(at)
            && count < limits.rows
        {
            let mut len = (sequence.len.get() - start).min(limits.rows - count);
            if len > 1 && limits.prompt_slots == Some(prompts) {
                if count > 0 {
                    break;
                }
                // A decoder of no prompt slot runs a prompt a row at a time.
                len = 1;
            }
            let past = sequence.past + start;
            let itemized = len == 1 || fixed;
            if let Some(waves) = limits.waves
                && itemized
            {
                let fits = |take: usize| -> bool {
                    let cols: usize = (past + 1..=past + take).map(wide_columns).sum();
                    if item_cols + cols > waves * WIDE_COLUMNS {
                        return false;
                    }
                    let mut keys = Vec::with_capacity(item_keys.len() + take);
                    keys.extend_from_slice(&item_keys);
                    keys.extend(past + 1..=past + take);
                    paged::fits_items(&keys, waves, fixed)
                };
                if !fits(len) {
                    if len == 1 {
                        if count > 0 {
                            break;
                        }
                        return Err(Error::invalid(
                            "a launch operand exceeds the compiled envelope",
                        ));
                    }
                    let (mut lo, mut hi) = (0usize, len);
                    while lo + 1 < hi {
                        let mid = lo + (hi - lo) / 2;
                        if fits(mid) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    if lo == 0 {
                        if count > 0 {
                            break;
                        }
                        return Err(Error::invalid(
                            "a launch operand exceeds the compiled envelope",
                        ));
                    }
                    len = lo;
                }
            }
            let conflicts =
                (tables[at].iter().zip(&blocks).enumerate()).any(|(cache, (&ids, &(block, _)))| {
                    let reads = ids[..past.div_ceil(block)].iter();
                    let writes = ids[past / block..(past + len).div_ceil(block)].iter();
                    reads.clone().any(|&id| written.contains(&(cache, id)))
                        || writes.clone().any(|&id| {
                            read.contains(&(cache, id)) || written.contains(&(cache, id))
                        })
                });
            let adapter = (sequence.adapter.as_ref()).filter(|own| !adapters.contains(own));
            if count > 0 && (conflicts || (adapter.is_some() && adapters.len() == slots)) {
                break;
            }
            for (cache, (&ids, &(block, _))) in tables[at].iter().zip(&blocks).enumerate() {
                read.extend(ids[..past.div_ceil(block)].iter().map(|&id| (cache, id)));
                written.extend(
                    ids[past / block..(past + len).div_ceil(block)]
                        .iter()
                        .map(|&id| (cache, id)),
                );
            }
            adapters.extend(adapter);
            if limits.waves.is_some() && itemized {
                item_keys.extend(past + 1..=past + len);
                item_cols += (past + 1..=past + len).map(wide_columns).sum::<usize>();
            }
            let cache = (tables[at].iter().zip(&blocks))
                .map(|(&ids, &(block, _))| {
                    Table::Paged(ids[..(past + len).div_ceil(block)].to_vec())
                })
                .collect();
            part.push(sequence.piece(start..start + len, cache));
            count += len;
            prompts += usize::from(len > 1);
            start += len;
            if start == sequence.len.get() {
                (at, start) = (at + 1, 0);
            } else {
                break;
            }
        }
        parts.push(part.into());
    }
    Ok(parts)
}

/// The parts of a call on a cache whose `chips` hold `blocks` block IDs each. A chip runs at most
/// `share` rows of a part, those of the sequences whose blocks it holds, and no sequence of a part
/// writes a block that another reads or writes.
pub(super) fn partition<'s>(
    sequences: &'s [Sequence],
    share: usize,
    (blocks, chips): (usize, usize),
    roles: &[Role],
) -> Result<Vec<Cow<'s, [Sequence]>>, Error> {
    if share == 0 {
        return Err(Error::invalid("decoder row limit must hold a row a chip"));
    }
    let (tables, homes): (Vec<&[Vec<u32>]>, Vec<usize>) = (sequences.iter())
        .map(|sequence| {
            let [Table::Partitioned(tables)] = sequence.cache.as_slice() else {
                return Err(Error::invalid(
                    "request holds one table of a partitioned cache",
                ));
            };
            let rows = sequence.past..sequence.past + sequence.len.get();
            let block = (reached(roles, tables, rows).flatten().flatten())
                .rfind(|&&block| block != 0)
                .ok_or_else(|| Error::invalid("request reaches no block"))?;
            match *block as usize / blocks {
                chip if chip < chips => Ok((&**tables, chip)),
                _ => Err(Error::invalid("block ID is outside the cache")),
            }
        })
        .collect::<Result<_, _>>()?;
    let writers = shared_writers(sequences, &tables, blocks * chips, roles);
    let mut rows = vec![0; chips];
    for (sequence, &chip) in sequences.iter().zip(&homes) {
        rows[chip] += sequence.len.get();
    }
    if writers.is_none() && rows.iter().all(|&rows| rows <= share) {
        return Ok(vec![sequences.into()]);
    }

    let (mut parts, mut read, mut written) = (Vec::new(), HashSet::new(), HashSet::new());
    let (mut at, mut start) = (0, 0);
    while at < sequences.len() {
        read.clear();
        written.clear();
        let (mut part, mut taken) = (Vec::new(), vec![0; chips]);
        while let Some(sequence) = sequences.get(at) {
            let (tables, chip) = (tables[at], homes[at]);
            let len = (sequence.len.get() - start).min(share - taken[chip]);
            let past = sequence.past + start;
            // The blocks it reaches that any sequence writes, each with whether this one does.
            let own = (writers.iter()).flat_map(|writers| {
                (reached(roles, tables, past..past + len))
                    .flat_map(|reached| reached.into_iter().zip([false, true]))
                    .flat_map(|(blocks, writes)| blocks.iter().map(move |block| (block, writes)))
                    .filter(|&(&block, _)| {
                        (writers.get(block as usize)).is_some_and(|&writer| writer != UNWRITTEN)
                    })
            });
            let conflicts = (own.clone())
                .any(|(block, writes)| written.contains(block) || writes && read.contains(block));
            if len == 0 || conflicts {
                break;
            }
            for (block, writes) in own {
                if writes { &mut written } else { &mut read }.insert(block);
            }
            part.push(sequence.piece(start..start + len, sequence.cache.clone()));
            taken[chip] += len;
            start += len;
            if start < sequence.len.get() {
                break;
            }
            (at, start) = (at + 1, 0);
        }
        parts.push(part.into());
    }
    Ok(parts)
}

/// The blocks of each role that `rows` of a sequence only read, and those that they write.
fn reached<'t>(
    roles: &'t [Role],
    tables: &'t [Vec<u32>],
    rows: Range<usize>,
) -> impl DoubleEndedIterator<Item = [&'t [u32]; 2]> + Clone {
    (roles.iter().zip(tables)).map(move |(role, table)| {
        let first = match role.window {
            Window::Full => 0,
            Window::Sliding(width) => rows.start.saturating_sub(width - 1),
            Window::Chunked(width) => rows.start / width * width,
        };
        let end = rows.end.div_ceil(role.block_size).min(table.len());
        let [first, written] = [first, rows.start].map(|row| (row / role.block_size).min(end));
        [&table[first..written], &table[written..end]]
    })
}

/// No sequence writes the block.
const UNWRITTEN: u32 = u32::MAX;

/// A sequence that writes each of `blocks`, if one writes a block that another reads or writes; one
/// sequence may name a block under several roles. The plan of a part refuses IDs past `blocks`.
///
/// Few calls hold two such sequences, and only those need a set of what each part reads. Where
/// histories are long, filling it takes longer than the plan.
fn shared_writers(
    sequences: &[Sequence],
    tables: &[&[Vec<u32>]],
    blocks: usize,
    roles: &[Role],
) -> Option<Vec<u32>> {
    /// Sequences that one task reads: with fewer, it ends before another thread wakes.
    const SHARE: usize = 256;
    let reached = |at: u32| {
        let sequence = &sequences[at as usize];
        let rows = sequence.past..sequence.past + sequence.len.get();
        reached(roles, tables[at as usize], rows)
    };
    let others = |writer: u32, at: u32| writer != UNWRITTEN && writer != at;
    let calls = 0..sequences.len() as u32;
    let mut writers = vec![UNWRITTEN; blocks];
    let mut shared = false;
    for at in calls.clone() {
        for &block in reached(at).flat_map(|[_, written]| written) {
            if let Some(writer) = writers.get_mut(block as usize).filter(|_| block != 0) {
                shared |= others(mem::replace(writer, at), at);
            }
        }
    }
    let shared = shared
        || (calls.into_par_iter().with_min_len(SHARE)).any(|at| {
            (reached(at).flat_map(|[read, _]| read))
                .filter_map(|&block| writers.get(block as usize))
                .any(|&writer| others(writer, at))
        });
    shared.then_some(writers)
}

/// Wide-wave columns (16 per wave) reserved by one itemized row of `keys` keys.
fn wide_columns(keys: usize) -> usize {
    const COLUMN_KEYS: usize = 64 * Block::SIZE;
    const WAVE_KEYS: usize = WIDE_COLUMNS * COLUMN_KEYS;
    if keys <= WAVE_KEYS {
        keys.div_ceil(COLUMN_KEYS).max(1).next_power_of_two()
    } else {
        keys.div_ceil(WAVE_KEYS) * WIDE_COLUMNS
    }
}

/// Refuses an empty call, and a range or tensor that does not fit its sequence's length.
fn check(sequences: &[Sequence]) -> Result<(), Error> {
    if sequences.is_empty() {
        return Err(Error::invalid("call has no requests"));
    }
    let mut tokens = 0usize;
    for sequence in sequences {
        let len = sequence.len.get();
        tokens = (tokens.checked_add(len))
            .ok_or_else(|| Error::invalid("call token count overflows usize"))?;
        let within = |rows: &Range<usize>| rows.start <= rows.end && rows.end <= len;
        if matches!(&sequence.keep, Keep::Range(rows) if !within(rows)) {
            return Err(Error::invalid("kept rows lie outside the appended rows"));
        }
        let unfit = |table: &Table| match table {
            Table::Paged(_) | Table::Partitioned(_) => false,
            Table::Recurrent { write, .. } => ![1, len].contains(&write.len()),
        };
        if sequence.cache.iter().any(unfit) {
            return Err(Error::invalid(
                "a recurrent table writes one state, or one for each appended token",
            ));
        }
        match &sequence.mask {
            Mask::Causal | Mask::Full => {}
            Mask::Spans(visible) => {
                if !visible.iter().all(within) {
                    return Err(Error::invalid("mask spans lie outside the appended rows"));
                }
            }
            Mask::Custom(mask) => {
                if !matches!(mask.dtype(), Dtype::U8 | Dtype::Bool) {
                    return Err(Error::invalid("custom mask must have BOOL or U8 dtype"));
                }
                if mask.shape() != [len, len] {
                    return Err(Error::invalid(
                        "custom mask shape must match sequence length",
                    ));
                }
            }
        }
        if let Position::Explicit(positions) = &sequence.position {
            if positions.dtype() != Dtype::I32 {
                return Err(Error::invalid("explicit positions must have I32 dtype"));
            }
            match positions.shape() {
                &[count] if count == len => {}
                &[sections, count] if sections > 0 && count == len => {}
                [_] | [_, _] => {
                    return Err(Error::invalid(
                        "explicit position count does not match sequence length",
                    ));
                }
                _ => {
                    return Err(Error::invalid(
                        "explicit positions must have shape [n] or [R, n]",
                    ));
                }
            }
        }
    }
    Ok(())
}

impl Sequence {
    /// Refuses what a decoder of `limits`, whose calls run `slots` adapters, does not serve.
    fn admit(&self, limits: &Limits, slots: usize) -> Result<(), Error> {
        let reason = match (&self.mask, &self.position) {
            _ if slots == 0 && self.adapter.is_some() => "adapters are not served",
            _ if !limits.samples && self.sampling.is_some() => "sampled tokens are not served",
            (Mask::Full, _) => "full visibility masks are not served",
            (Mask::Spans(_), _) => "span visibility masks are not served",
            (Mask::Custom(_), _) => "visibility masks are not served",
            (Mask::Causal, Position::Explicit(_)) => "explicit positions are not served",
            (Mask::Causal, Position::Sequential) => {
                let end = (self.past.checked_add(self.len.get()))
                    .filter(|end| *end <= limits.window)
                    .ok_or_else(|| Error::invalid("request extends past the context window"))?;
                return match end > POSITIONS {
                    true => Err(Error::invalid("position is not below 2^24")),
                    false => Ok(()),
                };
            }
        };
        Err(Error::Unsupported {
            name: "sequences".into(),
            reason: reason.into(),
        })
    }

    /// The appended `rows` of this sequence as one of their own, which reads and writes `cache`.
    fn piece(&self, rows: Range<usize>, cache: Vec<Table>) -> Self {
        let keep = kept_range(&self.keep, self.len.get());
        let (from, to) = (keep.start.max(rows.start), keep.end.min(rows.end));
        Self {
            len: NonZeroUsize::new(rows.len()).expect("split piece has positive length"),
            past: self.past + rows.start,
            cache,
            position: Position::Sequential,
            mask: Mask::Causal,
            keep: match from < to {
                true => Keep::Range(from - rows.start..to - rows.start),
                false => Keep::None,
            },
            adapter: self.adapter.clone(),
            sampling: self.sampling,
        }
    }
}

/// The appended row range of a sequence that `keep` returns.
pub(super) fn kept_range(keep: &Keep, len: usize) -> Range<usize> {
    match keep {
        Keep::None => len..len,
        Keep::Last => len - 1..len,
        Keep::All => 0..len,
        Keep::Range(rows) => rows.clone(),
    }
}

/// The validated paged block IDs of `sequence` for `cache`.
pub(super) fn paged_table(sequence: &Sequence, cache: usize) -> &[u32] {
    match &sequence.cache[cache] {
        Table::Paged(ids) => ids,
        Table::Recurrent { .. } | Table::Partitioned(_) => {
            unreachable!("split validates paged cache tables")
        }
    }
}

/// Merges adjacent contiguous `(input, batch)` row runs.
pub(super) fn merge_runs(
    runs: impl IntoIterator<Item = (Range<usize>, Range<usize>)>,
) -> Vec<(Range<usize>, Range<usize>)> {
    let mut merged: Vec<(Range<usize>, Range<usize>)> = Vec::new();
    for (read, filled) in runs {
        match merged.last_mut() {
            Some(last) if last.0.end == read.start && last.1.end == filled.start => {
                last.0.end = read.end;
                last.1.end = filled.end;
            }
            _ => merged.push((read, filled)),
        }
    }
    merged
}

impl Input {
    /// The token IDs of a call whose sequences take the rows `spans` in turn; refuses an operand
    /// that does not fit them, and an input no decoder serves.
    pub(super) fn ids(&self, spans: &[Range<usize>]) -> Result<&Tensor, Error> {
        let tokens = spans.last().map_or(0, |span| span.end);
        let unsupported = |reason: &str| Error::Unsupported {
            name: "input".into(),
            reason: reason.into(),
        };
        let embedded = |rows: &Tensor| {
            if rows.dtype() != Dtype::Bf16 {
                return Err(Error::invalid("embeddings must have BF16 dtype"));
            }
            match rows.shape() {
                &[count, width] if count > 0 && width > 0 => Ok(count),
                [_, _] => Err(Error::invalid("embeddings must be non-empty")),
                _ => Err(Error::invalid("embeddings must be two-dimensional")),
            }
        };
        let (ids, overrides) = match self {
            Self::Ids(ids) => (ids, &[][..]),
            Self::Mixed { ids, overrides } => (ids, &overrides[..]),
            Self::Embeddings(rows) => {
                if embedded(rows)? != tokens {
                    return Err(Error::invalid(
                        "sequence lengths do not match embedding count",
                    ));
                }
                return Err(unsupported("embedding inputs are not served"));
            }
        };
        if ids.dtype() != Dtype::I32 {
            return Err(Error::invalid("token IDs must have I32 dtype"));
        }
        match ids.shape() {
            &[count] if count == tokens => {}
            [_] => return Err(Error::invalid("sequence lengths do not match token count")),
            _ => return Err(Error::invalid("token IDs must be one-dimensional")),
        }
        let mut covered = Vec::with_capacity(overrides.len());
        for &(offset, ref embeddings) in overrides {
            let end = (offset.checked_add(embedded(embeddings)?))
                .ok_or_else(|| Error::invalid("override range overflows usize"))?;
            let span = (spans.get(spans.partition_point(|span| span.end <= offset)))
                .ok_or_else(|| Error::invalid("override lies outside the call's tokens"))?;
            if end > span.end {
                return Err(Error::invalid("override crosses sequence boundary"));
            }
            covered.push(offset..end);
        }
        covered.sort_unstable_by_key(|rows| rows.start);
        if covered.windows(2).any(|pair| pair[1].start < pair[0].end) {
            return Err(Error::invalid("two overrides cover one row"));
        }
        if !overrides.is_empty() {
            return Err(unsupported("embedding overrides are not served"));
        }
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::super::adapters::tests::MockTree;
    use super::super::{AdapterLimits, Sampling};
    use super::*;
    use furiosa_opt_kernels::models::decoder::llama;
    use furiosa_opt_kernels::models::decoder::qwen3::{QWEN3_0_6B, QWEN3_4B, QWEN3_8B};
    use furiosa_opt_kernels::models::decoder::{self, Capacity};

    fn paged_spec(block_size: usize) -> Spec {
        Spec::Paged {
            layers: vec![0],
            block_size,
            block_bytes: 64,
            window: Window::Full,
        }
    }

    fn plain_limits(block: usize) -> Limits {
        Limits {
            window: 64,
            rows: 8,
            prompt_slots: None,
            waves: None,
            cache: vec![paged_spec(block)],
            adapters: None,
            samples: false,
        }
    }

    fn device() -> Result<Device, Error> {
        Ok(furiosa_opt_kernels::tests::open(Topology {
            chips: 1,
            pes: 8,
        }))
    }

    fn sequence(blocks: &[u32], cached: usize, count: usize) -> Sequence {
        Sequence {
            len: NonZeroUsize::new(count).unwrap(),
            past: cached,
            cache: vec![Table::Paged(blocks.to_vec())],
            position: Position::Sequential,
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter: None,
            sampling: None,
        }
    }

    fn part_ranges(parts: &[Cow<[Sequence]>]) -> Vec<Range<usize>> {
        let mut cursor = 0;
        parts
            .iter()
            .map(|part| {
                let start = cursor;
                cursor += part.iter().map(|s| s.len.get()).sum::<usize>();
                start..cursor
            })
            .collect()
    }

    fn part_kept_rows(part: &[Sequence]) -> Vec<usize> {
        let mut order: Vec<usize> = (0..part.len()).collect();
        order.sort_by_key(|&i| part[i].len.get() != 1);
        let mut launch_start = vec![0; part.len()];
        let mut cursor = 0;
        for &i in &order {
            launch_start[i] = cursor;
            cursor += part[i].len.get();
        }
        (0..part.len())
            .flat_map(|i| {
                let base = launch_start[i];
                kept_range(&part[i].keep, part[i].len.get()).map(move |r| base + r)
            })
            .collect()
    }

    /// A block ID past those a request uses is not checked, as a framework pads its table.
    #[test]
    fn accepts_any_block_past_the_used_ones() -> Result<(), Error> {
        let mut device = device()?;
        let limits = plain_limits(4);
        let cache = Cache::new(&mut device, &limits.cache[0], 8)?;
        let call = [sequence(&[7, 5, 99], 3, 2)];
        let parts = split(&call, &limits, &[&cache])?;
        assert_eq!(paged_table(&parts[0][0], 0), &[7, 5]);
        Ok(())
    }

    /// A call takes every cache of the model in order, and each keeps its trimmed table.
    #[test]
    fn packs_every_cache() -> Result<(), Error> {
        let mut device = device()?;
        let mut limits = plain_limits(4);
        limits.cache.push(Spec::Paged {
            layers: vec![1],
            block_size: 4,
            block_bytes: 32,
            window: Window::Sliding(8),
        });
        let caches = (limits.cache.iter())
            .map(|spec| Cache::new(&mut device, spec, 8))
            .collect::<Result<Vec<_>, _>>()?;
        let caches = [&caches[0], &caches[1]];
        let mut seq = sequence(&[7, 5], 3, 2);
        let error = split(&[seq.clone()], &limits, &caches).err();
        assert!(matches!(error, Some(Error::InvalidInput(_))));
        seq.cache.push(Table::Paged(vec![1, 6]));
        let call = [seq];
        for (caches, message) in [
            (&caches[..1], "call holds a cache for each cache spec"),
            (
                &[caches[1], caches[0]][..],
                "cache was allocated for another model",
            ),
        ] {
            let error = split(&call, &limits, caches).expect_err(message);
            assert!(matches!(&error, Error::InvalidInput(reason) if reason == message));
        }
        let parts = split(&call, &limits, &caches)?;
        assert_eq!(parts.len(), 1);
        assert_eq!(paged_table(&parts[0][0], 0), &[7, 5]);
        assert_eq!(paged_table(&parts[0][0], 1), &[1, 6]);
        Ok(())
    }

    /// A call returns the rows each `Keep` names, those of earlier requests first.
    #[test]
    fn keeps_selected_rows_in_request_order() -> Result<(), Error> {
        let mut device = device()?;
        let limits = plain_limits(16);
        let cache = Cache::new(&mut device, &limits.cache[0], 8)?;
        let keeping = |blocks: &[u32], cached, count, keep| Sequence {
            keep,
            ..sequence(blocks, cached, count)
        };
        let call = [
            keeping(&[7], 5, 1, Keep::Last),
            keeping(&[2], 0, 2, Keep::None),
            keeping(&[5], 0, 2, Keep::All),
            keeping(&[6], 0, 3, Keep::Range(1..3)),
        ];
        assert_eq!(
            part_kept_rows(&split(&call, &limits, &[&cache])?[0]),
            [0, 3, 4, 6, 7]
        );
        Ok(())
    }

    /// Each rule refuses a call that breaks only it, with its own message.
    #[test]
    fn refuses_invalid_requests() -> Result<(), Error> {
        let mut device = device()?;
        let limits = plain_limits(16);
        let cache = Cache::new(&mut device, &limits.cache[0], 64)?;
        let other = Cache::new(&mut device, &paged_spec(4), 64)?;
        let short = Limits {
            window: 4,
            ..limits.clone()
        };
        let zero_rows = Limits {
            rows: 0,
            ..limits.clone()
        };
        let wide = Limits {
            window: (1 << 24) + 1,
            cache: vec![paged_spec(1 << 20)],
            ..limits.clone()
        };
        let wide_cache = Cache::new(&mut device, &wide.cache[0], 64)?;
        let mut two = sequence(&[7], 0, 1);
        two.cache.push(Table::Paged(vec![8]));
        let cases = [
            (
                vec![sequence(&[7], 0, 1)],
                &limits,
                &other,
                "cache was allocated for another model",
            ),
            (
                vec![sequence(&[7], 0, 1)],
                &zero_rows,
                &cache,
                "decoder row limit must be positive",
            ),
            (
                vec![two],
                &limits,
                &cache,
                "request holds a table for each cache",
            ),
            (
                vec![sequence(&[7], 2, 3)],
                &short,
                &cache,
                "request extends past the context window",
            ),
            (
                vec![sequence(&(0..17).collect::<Vec<_>>(), 1 << 24, 1)],
                &wide,
                &wide_cache,
                "position is not below 2^24",
            ),
            (
                vec![sequence(&[7], 15, 2)],
                &limits,
                &cache,
                "request has fewer blocks than its positions need",
            ),
            (
                vec![sequence(&[64], 0, 1)],
                &limits,
                &cache,
                "block ID is outside the cache",
            ),
            (
                vec![sequence(&[7, 7], 0, 17)],
                &limits,
                &cache,
                "two appended positions share a cache slot",
            ),
        ];
        for (call, limits, cache, message) in cases {
            let error = split(&call, limits, &[cache]).expect_err(message);
            assert!(
                matches!(&error, Error::InvalidInput(reason) if reason == message),
                "{message}: {error}"
            );
        }
        let empty = Sequence {
            keep: Keep::Range(1..1),
            ..sequence(&[7], 0, 1)
        };
        assert!(part_kept_rows(&split(&[empty], &limits, &[&cache])?[0]).is_empty());
        Ok(())
    }

    /// Blocks of 4 rows under two roles that read whole histories, and one that reads none.
    const ROLES: [Role; 3] = {
        const fn role(window: Window) -> Role {
            Role {
                block_size: 4,
                window,
                halves: false,
            }
        }
        [
            role(Window::Full),
            role(Window::Full),
            role(Window::Sliding(1)),
        ]
    };

    /// A sequence of `len` rows after `past` that keeps the records of both histories in `blocks`.
    fn partitioned(blocks: &[u32], own: u32, past: usize, len: usize) -> Sequence {
        let mut last = vec![0; blocks.len()];
        last[past / 4..].fill(own);
        let tables = vec![blocks.to_vec(), blocks.to_vec(), last];
        Sequence {
            cache: vec![Table::Partitioned(tables.into())],
            ..sequence(&[], past, len)
        }
    }

    /// The parts of a call on two chips of 32 blocks and 4 rows, as the past and the length of each
    /// sequence, and whether the call was searched for blocks that its sequences share.
    fn partitions(call: &[Sequence]) -> (Vec<Vec<(usize, usize)>>, bool) {
        let tables: Vec<&[Vec<u32>]> = (call.iter())
            .map(|sequence| match &sequence.cache[..] {
                [Table::Partitioned(tables)] => &**tables,
                other => panic!("{other:?}"),
            })
            .collect();
        let parts = partition(call, 4, (32, 2), &ROLES).unwrap();
        let rows =
            |part: &Cow<[Sequence]>| part.iter().map(|own| (own.past, own.len.get())).collect();
        (
            parts.iter().map(rows).collect(),
            shared_writers(call, &tables, 64, &ROLES).is_some(),
        )
    }

    /// A sequence that names one block under several roles shares it with no other, nor do
    /// sequences that only read a block, so the call stays whole and no history is kept.
    #[test]
    fn keeps_a_block_of_several_roles_whole() {
        let call = [
            partitioned(&[1, 2], 11, 4, 1),
            partitioned(&[1, 3], 12, 5, 1),
            partitioned(&[33, 34], 43, 7, 1),
        ];
        assert_eq!(
            partitions(&call),
            (vec![vec![(4, 1), (5, 1), (7, 1)]], false)
        );
    }

    /// Two sequences run in different parts where one writes a block that the other reads, in
    /// either order, or both write; a sequence that meets neither joins the part that is open.
    #[test]
    fn parts_sequences_at_a_block_one_writes() {
        let writer = || partitioned(&[1, 2], 11, 4, 1);
        let other = || partitioned(&[33, 34], 43, 6, 1);
        for (meeting, past) in [
            (partitioned(&[1, 2, 3], 12, 8, 1), 8),
            (partitioned(&[1, 2], 12, 5, 1), 5),
            (partitioned(&[1, 4], 11, 7, 1), 7),
        ] {
            let call = [writer(), other(), meeting.clone()];
            let parts = vec![vec![(4, 1), (6, 1)], vec![(past, 1)]];
            assert_eq!(partitions(&call), (parts, true), "{meeting:?}");
            let call = [meeting, writer(), other()];
            let parts = vec![vec![(past, 1)], vec![(4, 1), (6, 1)]];
            assert_eq!(partitions(&call), (parts, true));
        }
    }

    /// A chip runs its share of the rows in a part, and the rest of a prompt in the next.
    #[test]
    fn parts_a_call_at_the_rows_of_a_chip() {
        let call = [
            partitioned(&[1, 2], 11, 0, 6),
            partitioned(&[33], 43, 0, 3),
            partitioned(&[3], 12, 0, 2),
        ];
        let parts = vec![vec![(0, 4)], vec![(4, 2), (0, 3), (0, 2)]];
        assert_eq!(partitions(&call), (parts, false));
    }

    /// An appended row may take a free slot of a cached block, but none that the sequence still
    /// reads; a block below the window of every appended row is free.
    #[test]
    fn refuses_overwriting_its_own_prefix() -> Result<(), Error> {
        let mut device = device()?;
        let windowed = |window| Limits {
            cache: vec![Spec::Paged {
                layers: vec![0],
                block_size: 4,
                block_bytes: 64,
                window,
            }],
            ..plain_limits(4)
        };
        let (full, sliding) = (windowed(Window::Full), windowed(Window::Sliding(4)));
        let straddling = windowed(Window::Sliding(6));
        let chunked = windowed(Window::Chunked(8));
        for (limits, blocks, past, count, accepted) in [
            (&full, &[5, 6][..], 5, 1, true),
            (&full, &[5, 6], 5, 3, true),
            (&full, &[5, 5], 4, 1, false),
            (&full, &[5, 6, 5], 7, 2, false),
            (&full, &[5, 6, 6], 5, 4, false),
            (&sliding, &[5, 6, 5], 8, 1, true),
            (&sliding, &[5, 6, 6], 8, 1, true),
            (&sliding, &[5, 6, 6], 8, 2, false),
            (&straddling, &[5, 6, 5], 8, 3, true),
            (&straddling, &[5, 6, 5], 8, 4, false),
            (&chunked, &[5, 6, 5], 8, 1, true),
            (&chunked, &[5, 5], 4, 1, false),
        ] {
            let cache = Cache::new(&mut device, &limits.cache[0], 8)?;
            let call = [sequence(blocks, past, count)];
            match split(&call, limits, &[&cache]) {
                Ok(_) => assert!(accepted, "{blocks:?} past {past}"),
                Err(error) => {
                    assert!(!accepted, "{blocks:?} past {past}: {error}");
                    let reason = "an appended position overwrites a cached one of its sequence";
                    assert!(matches!(&error, Error::InvalidInput(found) if found == reason));
                }
            }
        }
        let limits = plain_limits(4);
        let cache = Cache::new(&mut device, &limits.cache[0], 8)?;
        let shared = [sequence(&[0, 1], 4, 1), sequence(&[0, 2], 4, 1)];
        assert_eq!(split(&shared, &limits, &[&cache])?.len(), 1);
        Ok(())
    }

    /// A feature the decoder does not serve is refused as unsupported, with its own message.
    #[test]
    fn refuses_unserved_requests() -> Result<(), Error> {
        let mut device = device()?;
        let limits = plain_limits(16);
        let cache = Cache::new(&mut device, &limits.cache[0], 8)?;
        let plain = || sequence(&[7], 0, 1);
        let make = |shape, dtype| Tensor::<device::Dram>::empty(&device, shape, dtype);
        let masked = |mask| Sequence { mask, ..plain() };
        let cases = [
            (
                Sequence {
                    adapter: Some(Adapter::new(MockTree(0))),
                    ..plain()
                },
                "adapters are not served",
            ),
            (
                Sequence {
                    position: Position::Explicit(make(vec![1], Dtype::I32)?),
                    ..plain()
                },
                "explicit positions are not served",
            ),
            (
                Sequence {
                    cache: vec![Table::Recurrent {
                        read: Some(0),
                        write: vec![0],
                    }],
                    ..plain()
                },
                "only paged cache tables are served",
            ),
            (
                Sequence {
                    sampling: Some(Sampling {
                        temperature: 1.0,
                        top_k: 0,
                        top_p: 1.0,
                        uniform: 0.5,
                    }),
                    ..plain()
                },
                "sampled tokens are not served",
            ),
            (masked(Mask::Full), "full visibility masks are not served"),
            (
                masked(Mask::Spans(vec![Range { start: 0, end: 1 }])),
                "span visibility masks are not served",
            ),
            (
                masked(Mask::Custom(make(vec![1, 1], Dtype::U8)?)),
                "visibility masks are not served",
            ),
        ];
        for (sequence, message) in cases {
            let error = split(&[sequence], &limits, &[&cache]).expect_err(message);
            assert!(
                matches!(&error, Error::Unsupported { reason, .. } if reason == message),
                "{message}: {error}"
            );
        }
        let recurrent = Spec::Recurrent {
            layers: vec![0],
            state_bytes: 64,
        };
        for specs in [vec![recurrent], vec![]] {
            let layered = Limits {
                cache: specs,
                ..limits.clone()
            };
            let caches = (layered.cache.iter())
                .map(|spec| Cache::new(&mut device, spec, 8))
                .collect::<Result<Vec<_>, _>>()?;
            let caches: Vec<&Cache> = caches.iter().collect();
            let error = split(&[plain()], &layered, &caches).expect_err("a spec");
            assert!(
                matches!(&error, Error::Unsupported { reason, .. } if reason == "a call takes paged caches"),
                "{layered:?}: {error}"
            );
        }
        Ok(())
    }

    /// Requests share the slot of one adapter within a batch and split across batches when
    /// distinct adapters exceed the compiled slot limit.
    #[test]
    fn deduplicates_and_partitions_adapters() -> Result<(), Error> {
        let mut device = device()?;
        let limits = Limits {
            adapters: Some(AdapterLimits { slots: 2, rank: 8 }),
            ..plain_limits(16)
        };
        let cache = Cache::new(&mut device, &limits.cache[0], 8)?;
        let [one, two, three] = [1, 2, 3].map(|id| Adapter::new(MockTree(id)));
        let with = |block: u32, adapter: &Adapter| Sequence {
            adapter: Some(adapter.clone()),
            ..sequence(&[block], 0, 1)
        };

        let shared = [
            with(0, &one),
            sequence(&[1], 0, 1),
            with(2, &two),
            with(3, &one),
        ];
        let parts = split(&shared, &limits, &[&cache])?;
        assert_eq!(parts.len(), 1);
        let distinct = |part: &[Sequence]| -> Vec<Adapter> {
            let mut out = Vec::new();
            for seq in part {
                if let Some(a) = &seq.adapter
                    && !out.contains(a)
                {
                    out.push(a.clone());
                }
            }
            out
        };
        assert_eq!(distinct(&parts[0]), [one.clone(), two.clone()]);

        let excess = [with(0, &one), with(1, &two), with(2, &three)];
        let divided = split(&excess, &limits, &[&cache])?;
        assert_eq!(divided.len(), 2);
        assert_eq!(distinct(&divided[0]), [one, two]);
        assert_eq!(distinct(&divided[1]), [three]);
        Ok(())
    }

    /// Splitting enforces row, prompt-slot and physical cache block R/W·W/W conflict limits,
    /// keeps committed read-only shared prefixes batched, and slices `Keep` across split batches.
    #[test]
    fn partitions_steps_across_budgets_conflicts_and_keep_variants() -> Result<(), Error> {
        let mut device = device()?;

        let row_limits = Limits {
            rows: 4,
            prompt_slots: None,
            ..plain_limits(4)
        };
        let cache4 = Cache::new(&mut device, &row_limits.cache[0], 32)?;
        let seqs = [sequence(&[0, 1], 2, 5), sequence(&[2], 0, 2)];
        assert_eq!(
            part_ranges(&split(&seqs, &row_limits, &[&cache4])?),
            [0..4, 4..7]
        );

        let zero_prompts = Limits {
            prompt_slots: Some(0),
            ..row_limits.clone()
        };
        assert_eq!(
            part_ranges(&split(&seqs, &zero_prompts, &[&cache4])?),
            [0..1, 1..2, 2..3, 3..4, 4..5, 5..6, 6..7]
        );

        let mixed_limits = Limits {
            window: 256,
            rows: 144,
            prompt_slots: Some(8),
            ..plain_limits(16)
        };
        let cache16 = Cache::new(&mut device, &mixed_limits.cache[0], 64)?;
        let mut mixed = vec![sequence(&[0], 7, 1)];
        mixed.extend((1..=15u32).map(|b| sequence(&[b], 0, 16)));
        assert_eq!(
            part_ranges(&split(&mixed, &mixed_limits, &[&cache16])?),
            [0..129, 129..241]
        );

        let fresh = [sequence(&[0], 0, 4), sequence(&[0, 1], 4, 1)];
        let wide4 = Limits {
            rows: 8,
            ..row_limits.clone()
        };
        assert_eq!(
            part_ranges(&split(&fresh, &wide4, &[&cache4])?),
            [0..4, 4..5]
        );
        let reversed = [fresh[1].clone(), fresh[0].clone()];
        assert_eq!(
            part_ranges(&split(&reversed, &wide4, &[&cache4])?),
            [0..1, 1..5]
        );

        let committed = [sequence(&[0, 1], 4, 1), sequence(&[0, 2], 4, 1)];
        assert_eq!(
            part_ranges(&split(&committed, &wide4, &[&cache4])?),
            std::slice::from_ref(&(0..2))
        );

        let partial = [sequence(&[0], 1, 1), sequence(&[0], 2, 1)];
        assert_eq!(
            part_ranges(&split(&partial, &wide4, &[&cache4])?),
            [0..1, 1..2]
        );

        let mut two_group_limits = wide4.clone();
        two_group_limits.cache.push(paged_spec(4));
        let group_a = Cache::new(&mut device, &two_group_limits.cache[0], 8)?;
        let group_b = Cache::new(&mut device, &two_group_limits.cache[1], 8)?;
        let groups = [
            Sequence {
                cache: vec![Table::Paged(vec![0]), Table::Paged(vec![2])],
                ..sequence(&[0], 0, 1)
            },
            Sequence {
                cache: vec![Table::Paged(vec![1]), Table::Paged(vec![2])],
                ..sequence(&[1], 0, 1)
            },
        ];
        assert_eq!(
            part_ranges(&split(&groups, &two_group_limits, &[&group_a, &group_b])?),
            [0..1, 1..2]
        );

        for (keep, expected) in [
            (Keep::None, vec![vec![], vec![]]),
            (Keep::Last, vec![vec![], vec![0]]),
            (Keep::All, vec![vec![0, 1, 2, 3], vec![0]]),
            (Keep::Range(2..5), vec![vec![2, 3], vec![0]]),
            (Keep::Range(1..3), vec![vec![1, 2], vec![]]),
        ] {
            let split_seq = [Sequence {
                keep,
                ..sequence(&[0, 1], 0, 5)
            }];
            let divided = split(&split_seq, &row_limits, &[&cache4])?;
            let got: Vec<_> = divided.iter().map(|part| part_kept_rows(part)).collect();
            assert_eq!(got, expected);
        }

        let multi = [
            Sequence {
                keep: Keep::All,
                ..sequence(&[0], 0, 3)
            },
            Sequence {
                keep: Keep::Last,
                ..sequence(&[0, 1], 3, 2)
            },
        ];
        let packed = Metadata::pack(&multi, &wide4, &[&cache4], |part, input, returned| {
            let mut in_cursor = input;
            let mut kept_cursor = returned;
            let mut seq_in = Vec::with_capacity(part.len());
            let mut seq_kept = Vec::with_capacity(part.len());
            for seq in part {
                seq_in.push(in_cursor);
                seq_kept.push(kept_cursor);
                in_cursor += seq.len.get();
                kept_cursor += kept_range(&seq.keep, seq.len.get()).len();
            }
            let flat: Vec<_> = (part.iter().enumerate())
                .flat_map(|(at, seq)| (0..seq.len.get()).map(move |r| (at, r)))
                .collect();
            Ok(flat
                .chunks(2)
                .map(|chunk| {
                    let rows = merge_runs(chunk.iter().enumerate().map(|(slot, &(at, r))| {
                        (seq_in[at] + r..seq_in[at] + r + 1, slot..slot + 1)
                    }));
                    let kept = (chunk.iter().enumerate())
                        .filter_map(|(slot, &(at, r))| {
                            let kr = kept_range(&part[at].keep, part[at].len.get());
                            kr.contains(&r).then(|| (slot, seq_kept[at] + r - kr.start))
                        })
                        .collect();
                    (
                        vec![(vec![0; 2], 2)],
                        Batch {
                            arrays: 1,
                            rows,
                            kept,
                            adapters: Vec::new(),
                            plan: None,
                        },
                    )
                })
                .collect())
        })?;
        let batches = &packed.batches;
        assert_eq!(batches.len(), 3);
        assert_eq!(batches[0].rows, vec![(0..2, 0..2)]);
        assert_eq!(batches[0].kept, vec![(0, 0), (1, 1)]);
        assert_eq!(batches[1].rows, vec![(2..3, 0..1)]);
        assert_eq!(batches[1].kept, vec![(0, 2)]);
        assert_eq!(batches[2].rows, vec![(3..5, 0..2)]);
        assert_eq!(batches[2].kept, vec![(1, 3)]);
        Ok(())
    }

    /// Wide-wave budgets split 17 full-context decode rows on 128-wave models and 65 on 192-wave
    /// models across batches without panicking, while keeping a 1024-row prefill in one batch.
    #[test]
    fn splits_wide_wave_decode_batches_and_keeps_full_prefill_single_batch() -> Result<(), Error> {
        let mut device = device()?;
        let decode_at = |past: usize, count: usize| -> Vec<Sequence> {
            let used = (past + 1).div_ceil(Block::SIZE);
            (0..count)
                .map(|i| {
                    let mut blocks = vec![0u32; used];
                    blocks[used - 1] = (1 + i) as u32;
                    sequence(&blocks, past, 1)
                })
                .collect()
        };

        // Qwen3-0.6B / Qwen3-4B (windows = 256, Waves = 128): 17 rows at past = 131_071 split [16, 1].
        for limits in [
            paged::limits::<QWEN3_0_6B, 28, 0>(false),
            paged::limits::<QWEN3_4B, 36, 0>(false),
        ] {
            let cache = Cache::new(&mut device, &limits.cache[0], 32)?;
            let seqs = decode_at(131_071, 17);
            let parts = split(&seqs, &limits, &[&cache])?;
            assert_eq!(part_ranges(&parts), [0..16, 16..17]);
            let packed = Metadata::pack(&seqs, &limits, &[&cache], |part, input, returned| {
                paged::pack::<QWEN3_4B>(part, input, returned, false)
            })?;
            assert_eq!(packed.batches.len(), 2);

            let prefill = [sequence(&(0..64u32).collect::<Vec<_>>(), 0, 1024)];
            let prefill_cache = Cache::new(&mut device, &limits.cache[0], 64)?;
            assert_eq!(
                part_ranges(&split(&prefill, &limits, &[&prefill_cache])?),
                std::slice::from_ref(&(0..1024))
            );
        }

        // Qwen3-8B / Llama-8B (windows = 80, Waves = 192): 65 rows at past = 40_959 split [64, 1].
        for limits in [
            paged::limits::<QWEN3_8B, 36, 0>(false),
            paged::limits::<{ llama::CONFIG }, { llama::DEPTH }, 0>(false),
        ] {
            let cache = Cache::new(&mut device, &limits.cache[0], 256)?;
            let seqs = decode_at(40_959, 65);
            let parts = split(&seqs, &limits, &[&cache])?;
            assert_eq!(part_ranges(&parts), [0..64, 64..65]);
            let packed = Metadata::pack(&seqs, &limits, &[&cache], |part, input, returned| {
                paged::pack::<QWEN3_8B>(part, input, returned, false)
            })?;
            assert_eq!(packed.batches.len(), 2);

            // 193 rows at past = 16_383 split [192, 1].
            let medium = decode_at(16_383, 193);
            let medium_parts = split(&medium, &limits, &[&cache])?;
            assert_eq!(part_ranges(&medium_parts), [0..192, 192..193]);

            // 1024-row prefill stays in one batch.
            let prefill = [sequence(&(0..64u32).collect::<Vec<_>>(), 0, 1024)];
            assert_eq!(
                part_ranges(&split(&prefill, &limits, &[&cache])?),
                std::slice::from_ref(&(0..1024))
            );
        }

        // Mixed long + short wide rows that would overflow launch-wide depth also split cleanly.
        let limits = paged::limits::<QWEN3_4B, 36, 0>(false);
        let cache = Cache::new(&mut device, &limits.cache[0], 200)?;
        let mut adversarial = decode_at(131_071, 15);
        for i in 0..100 {
            let mut blocks = vec![0u32; 64];
            blocks[63] = (20 + i) as u32;
            adversarial.push(sequence(&blocks, 1023, 1));
        }
        let packed = Metadata::pack(&adversarial, &limits, &[&cache], |part, input, returned| {
            paged::pack::<QWEN3_4B>(part, input, returned, false)
        })?;
        assert!(packed.batches.len() >= 2);
        Ok(())
    }

    /// Each operand fits its sequence or is refused with its own message.
    #[test]
    fn checks_operands_against_their_sequence() -> Result<(), Error> {
        let device = device()?;
        let make =
            |shape: &[usize], dtype| Tensor::<device::Dram>::empty(&device, shape.to_vec(), dtype);
        let plain = || sequence(&[7], 0, 7);
        let writing = |write: Vec<u32>| Sequence {
            cache: vec![Table::Recurrent { read: None, write }],
            ..plain()
        };
        let keeping = |rows| Sequence {
            keep: Keep::Range(rows),
            ..plain()
        };
        let masking = |mask| Sequence { mask, ..plain() };
        let placing = |shape: &[usize], dtype| {
            Ok::<_, Error>(Sequence {
                position: Position::Explicit(make(shape, dtype)?),
                ..plain()
            })
        };
        check(&[
            writing(vec![0]),
            writing((0..7).collect()),
            keeping(0..7),
            masking(Mask::Spans(vec![0..0, 1..7])),
            placing(&[7], Dtype::I32)?,
            placing(&[3, 7], Dtype::I32)?,
        ])?;
        let kept = "kept rows lie outside the appended rows";
        let masked = "mask spans lie outside the appended rows";
        let written = "a recurrent table writes one state, or one for each appended token";
        for (sequence, message) in [
            (writing(vec![]), written),
            (writing(vec![0, 1]), written),
            (keeping(0..8), kept),
            (keeping(Range { start: 3, end: 2 }), kept),
            (masking(Mask::Spans(vec![0..2, 6..8])), masked),
            (
                masking(Mask::Spans(vec![Range { start: 3, end: 2 }])),
                masked,
            ),
            (
                masking(Mask::Custom(make(&[7, 7], Dtype::F32)?)),
                "custom mask must have BOOL or U8 dtype",
            ),
            (
                masking(Mask::Custom(make(&[7, 6], Dtype::U8)?)),
                "custom mask shape must match sequence length",
            ),
            (
                placing(&[7], Dtype::F32)?,
                "explicit positions must have I32 dtype",
            ),
            (
                placing(&[3, 6], Dtype::I32)?,
                "explicit position count does not match sequence length",
            ),
            (
                placing(&[1, 1, 7], Dtype::I32)?,
                "explicit positions must have shape [n] or [R, n]",
            ),
        ] {
            let error = check(&[sequence]).expect_err(message);
            assert!(matches!(&error, Error::InvalidInput(reason) if reason == message));
        }
        let error = check(&[]).expect_err("an empty call");
        assert_eq!(error.to_string(), "call has no requests");
        Ok(())
    }

    /// An input fits the call's sequences or is refused with its own message.
    #[test]
    fn reads_token_ids_of_the_calls_sequences() -> Result<(), Error> {
        let device = device()?;
        let make =
            |shape: &[usize], dtype| Tensor::<device::Dram>::empty(&device, shape.to_vec(), dtype);
        let ids = |shape: &[usize], dtype| Ok::<_, Error>(Input::Ids(make(shape, dtype)?));
        let embeddings =
            |shape: &[usize], dtype| Ok::<_, Error>(Input::Embeddings(make(shape, dtype)?));
        let mixed = |overrides: &[(usize, &[usize], Dtype)]| {
            let overrides =
                (overrides.iter()).map(|&(offset, shape, dtype)| Ok((offset, make(shape, dtype)?)));
            Ok::<_, Error>(Input::Mixed {
                ids: make(&[7], Dtype::I32)?,
                overrides: overrides.collect::<Result<_, Error>>()?,
            })
        };
        let spans = [0..3, 3..7];
        assert_eq!(ids(&[7], Dtype::I32)?.ids(&spans)?.shape(), [7]);
        assert_eq!(mixed(&[])?.ids(&spans)?.shape(), [7]);
        let bf16 = Dtype::Bf16;
        for (input, message) in [
            (
                ids(&[6], Dtype::I32)?,
                "sequence lengths do not match token count",
            ),
            (
                ids(&[1, 7], Dtype::I32)?,
                "token IDs must be one-dimensional",
            ),
            (ids(&[7], Dtype::F32)?, "token IDs must have I32 dtype"),
            (
                embeddings(&[6, 16], bf16)?,
                "sequence lengths do not match embedding count",
            ),
            (
                embeddings(&[7], bf16)?,
                "embeddings must be two-dimensional",
            ),
            (
                mixed(&[(0, &[2], Dtype::I32)])?,
                "embeddings must have BF16 dtype",
            ),
            (
                mixed(&[(0, &[0, 16], bf16)])?,
                "embeddings must be non-empty",
            ),
            (
                mixed(&[(usize::MAX, &[2, 16], bf16)])?,
                "override range overflows usize",
            ),
            (
                mixed(&[(7, &[1, 16], bf16)])?,
                "override lies outside the call's tokens",
            ),
            (
                mixed(&[(2, &[2, 16], bf16)])?,
                "override crosses sequence boundary",
            ),
            (
                mixed(&[(5, &[1, 16], bf16), (3, &[3, 16], bf16)])?,
                "two overrides cover one row",
            ),
        ] {
            let error = input.ids(&spans).expect_err(message);
            assert!(
                matches!(&error, Error::InvalidInput(reason) if reason == message),
                "{message}: {error}"
            );
        }
        for (input, message) in [
            (
                embeddings(&[7, 16], bf16)?,
                "embedding inputs are not served",
            ),
            (
                mixed(&[(3, &[2, 16], bf16), (1, &[2, 16], bf16)])?,
                "embedding overrides are not served",
            ),
        ] {
            let error = input.ids(&spans).expect_err(message);
            assert!(matches!(&error, Error::Unsupported { reason, .. } if reason == message));
        }
        Ok(())
    }

    fn returning(kept: &[&[(usize, usize)]]) -> Vec<Batch> {
        (kept.iter())
            .map(|rows| Batch {
                arrays: 0,
                rows: Vec::new(),
                kept: rows.to_vec(),
                adapters: Vec::new(),
                plan: None,
            })
            .collect()
    }

    /// Keeping no row releases the batch envelope even while its empty result stays alive;
    /// useful rows share the envelope until dropped, and multiple or reordered batches copy in
    /// step order.
    #[tokio::test]
    async fn assembles_empty_single_and_multi_batch_outputs() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let bytes = 65536 * size_of::<i32>();

        let available = device.memory().usage().available;
        let place = HbmBuffer::alloc(&device, bytes)?;
        let useful =
            Batch::gather::<i32, m![1]>(&returning(&[&[(0, 0)]]), &mut device, vec![place])?;
        assert_eq!(useful.shape(), [1]);
        assert!(available - device.memory().usage().available >= bytes);
        drop(useful);

        let available = device.memory().usage().available;
        let place = HbmBuffer::alloc(&device, bytes)?;
        let empty = Batch::gather::<i32, m![1]>(&returning(&[&[]]), &mut device, vec![place])?;
        assert_eq!(empty.shape(), [0]);
        assert!(available - device.memory().usage().available < bytes);

        async fn upload(device: &mut Device, values: &[i32]) -> Result<HbmBuffer, Error> {
            let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let host = Tensor::<host::Dram>::from_bytes(&raw, vec![values.len()], Dtype::I32)?;
            Ok(host.to_device(device).await?.into_buffer())
        }
        let a = upload(&mut device, &[10, 20, 99]).await?;
        let b = upload(&mut device, &[88]).await?;
        let c = upload(&mut device, &[30, 40, 50]).await?;
        let joined = Batch::gather::<i32, m![1]>(
            &returning(&[&[(0, 0), (1, 1)], &[], &[(0, 2), (1, 3), (2, 4)]]),
            &mut device,
            vec![a, b, c],
        )?;
        assert_eq!(joined.shape(), [5]);
        let host = joined.to_host(&mut device).await?;
        let values: Vec<i32> = host
            .bytes()?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| i32::from_le_bytes(w))
            .collect();
        assert_eq!(values, [10, 20, 30, 40, 50]);

        let reordered = upload(&mut device, &[70, 60, 80]).await?;
        let scattered = Batch::gather::<i32, m![1]>(
            &returning(&[&[(1, 0), (0, 1), (2, 2)]]),
            &mut device,
            vec![reordered],
        )?;
        let host = scattered.to_host(&mut device).await?;
        let values: Vec<i32> = host
            .bytes()?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| i32::from_le_bytes(w))
            .collect();
        assert_eq!(values, [60, 70, 80]);
        Ok(())
    }

    /// A call runs on metadata a copy filled, and on none that only has room for it.
    #[tokio::test]
    async fn refuses_to_run_unfilled_metadata() -> Result<(), Error> {
        let mut device = device()?;
        let limits = paged::limits::<QWEN3_4B, 36, 0>(false);
        let cache = Cache::new(&mut device, &limits.cache[0], 4)?;
        let call = [sequence(&[0], 0, 1)];
        let packed = Metadata::pack(&call, &limits, &[&cache], |part, input, returned| {
            paged::pack::<QWEN3_4B>(part, input, returned, false)
        })?;
        let ids = HbmBuffer::alloc(&device, size_of::<u64>())?;
        let run = |device: &mut Device, metadata: &Metadata| {
            let output = HbmBuffer::alloc(&*device, size_of::<u64>())?;
            let output =
                metadata.run::<i32, m![1]>(device, &ids, |_, _, _, _| Ok(output.alias(..)?));
            output.map(drop)
        };
        let mut metadata = Metadata::empty(&device, &packed)?;
        assert!(matches!(
            run(&mut device, &metadata),
            Err(Error::InvalidInput(_))
        ));
        packed.to_device(&mut device).output(&mut metadata).await?;
        run(&mut device, &metadata)
    }

    /// Token IDs fill the rows their metadata gives them, for every input of its shape.
    #[tokio::test]
    async fn fills_the_batch_rows_with_token_ids() -> Result<(), Error> {
        let mut device = device()?;
        let limits = paged::limits::<QWEN3_4B, 36, 0>(false);
        let cache = Cache::new(&mut device, &limits.cache[0], 4)?;
        let sequences = [sequence(&[0], 0, 3), sequence(&[1], 0, 1)];
        let packed = Metadata::pack(&sequences, &limits, &[&cache], |part, input, returned| {
            paged::pack::<QWEN3_4B>(part, input, returned, false)
        })?;
        let metadata = packed.to_device(&mut device).await?;
        for ids in [[11i32, 12, 13, 21], [5, 6, 7, 8]] {
            let bytes = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            let stored = Tensor::<host::Storage>::from_bytes(bytes, vec![4], Dtype::I32)?;
            let input = stored.to_device(&mut device).await?;
            let [tokens] = &metadata.tokens(&mut device, input.buffer())?[..] else {
                panic!("one batch");
            };
            let rows = Rows::<i32, m![1]>::new(tokens, 0..Capacity::SIZE)?;
            let held = (rows.into_tensor::<m![1]>()?.to_host(&mut device).await?)
                .bytes()?
                .to_vec();
            let held: Vec<i32> = (held.as_chunks::<4>().0.iter())
                .map(|&word| i32::from_le_bytes(word))
                .collect();
            assert_eq!(held[..4], [ids[3], ids[0], ids[1], ids[2]]);
            assert!(held[4..].iter().all(|&id| id == 0));
        }
        Ok(())
    }

    /// A prompt that keeps its last row returns that row alone, as the first of the call.
    #[test]
    fn keeps_the_last_row_of_a_prompt() -> Result<(), Error> {
        let mut device = device()?;
        let prompt = [sequence(&[0], 0, 5)];
        for batch_invariant in [false, true] {
            let limits = paged::limits::<QWEN3_4B, 36, 0>(batch_invariant);
            let cache = Cache::new(&mut device, &limits.cache[0], 4)?;
            let packed = Metadata::pack(&prompt, &limits, &[&cache], |part, input, returned| {
                paged::pack::<QWEN3_4B>(part, input, returned, batch_invariant)
            })?;
            let kept = packed.batches.iter().flat_map(|batch| &batch.kept);
            assert!(kept.map(|&(_, to)| to).eq([0]), "{batch_invariant}");
        }
        Ok(())
    }

    /// A batch packs calls up to the last position of the context it is compiled for.
    #[test]
    fn packs_the_compiled_context() -> Result<(), Error> {
        let mut device = device()?;
        let ending = |rows: usize, end: usize, first: usize| -> Sequence {
            let cached = end - rows;
            let blocks: Vec<_> = (0..end.div_ceil(Block::SIZE))
                .map(|at| (at.checked_sub(cached / Block::SIZE)).map_or(0, |own| first + own))
                .map(|block| block as u32)
                .collect();
            sequence(&blocks, cached, rows)
        };
        for batch_invariant in [false, true] {
            let limits = paged::limits::<QWEN3_4B, 36, 0>(batch_invariant);
            let context = limits.window;
            assert!(context > 40960, "{batch_invariant}: {context} positions");
            let rows = limits
                .rows
                .min(decoder::rows::<decoder::Windows<QWEN3_4B>>());
            let cache = Cache::new(&mut device, &limits.cache[0], 2 + rows)?;
            // Every prefix lies in block 0, which no row writes.
            let mut sequences = vec![ending(rows / 2, context, 1)];
            let first = 1 + (rows / 2).div_ceil(Block::SIZE);
            for row in 0..rows / 2 {
                sequences.push(ending(1, context, first + row));
            }
            Metadata::pack(&sequences, &limits, &[&cache], |part, input, returned| {
                paged::pack::<QWEN3_4B>(part, input, returned, batch_invariant)
            })?;
        }
        Ok(())
    }
}
