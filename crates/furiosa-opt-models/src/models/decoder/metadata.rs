//! The metadata of a call: each row's position and cache slot, its attention work and the rows the
//! call returns, packed on the host in its launch's units.
//!
//! - Packing reads no token ID: a call's input says them, and the framework keeps each one in the
//!   vocabulary.
//! - The call's rows are the appended rows of its one-row requests, then of the others, each in
//!   request order. A call returns its kept rows in request order.
//! - A one-row request is a work item over its history in the pool; any other request is a prompt
//!   chunk over its cached history and its own rows, or in a batch-invariant call each of its rows
//!   a work item of its own, so a row's values do not depend on how its prompt splits across calls.
//! - Slots and chunk tables are pool byte offsets, selected rows blocked hidden-row byte offsets.

use super::adapters::{self, Adapter, SLOTS};
use super::cache::{Spec, Table};
use super::{Cache, Input, Keep, Limits, Mask, Position, Sequence};
use crate::Error;
use crate::models;
use crate::tensor::{Dtype, Rows, Tensor, copy_buffers, device, host};
use furiosa_opt_kernels::kernels::attention::full::paged::{self, chunks};
use furiosa_opt_kernels::models::decoder::{self, Config, FIELDS, Head, KvHeads, Rank, Tiling};
use furiosa_opt_kernels::tensor::cache::{Block, Blocks};
use furiosa_opt_std::prelude::*;
use std::{collections::HashSet, ops::Range};

/// The metadata of one call in memory `X`: what its rows are, which its launch reads beside their
/// token IDs.
pub type Metadata<X = device::Dram> = models::Metadata<Layout, X>;

/// The rows a call's launch reads its input into and returns, opaque to callers.
#[derive(Debug)]
pub struct Layout {
    /// The launches, in the order they run.
    pub(super) launches: Vec<Launch>,
    /// Each sequence's rows of the flat input.
    spans: Vec<Range<usize>>,
    /// Rows the call returns.
    pub(super) kept: usize,
    /// Entries of each cache the call was packed on.
    pub(super) counts: Vec<usize>,
    /// The adapter of each slot the call uses.
    pub(super) adapters: Vec<Adapter>,
}

/// One launch of a call.
#[derive(Debug)]
pub(super) struct Launch {
    /// Its arrays among the metadata's, the first of them its rows' token IDs.
    pub(super) arrays: Range<usize>,
    /// Runs of the flat input's rows and the launch's rows they fill.
    pub(super) rows: Vec<(Range<usize>, Range<usize>)>,
    /// The rows it returns, each by its place in the launch's output and among the call's kept rows;
    /// empty for a call's lone launch that writes them in order.
    pub(super) kept: Vec<(usize, usize)>,
}

/// An array's values, and the words its launch may read.
pub(super) type Array = (Vec<i32>, usize);

/// What the host makes of one launch of several.
pub(crate) struct Plan {
    /// The rows it runs, as requests of the call and ranges of each one's rows.
    pub(super) rows: Vec<(usize, Range<usize>)>,
    /// Rows of its token array.
    pub(super) capacity: usize,
    /// The arrays it reads after its token IDs.
    pub(super) arrays: Vec<Array>,
    /// [`Launch::kept`].
    pub(super) kept: Vec<(usize, usize)>,
}

impl Metadata {
    /// The token IDs of each launch's rows, which `input` holds on `device` in the order of the
    /// call's sequences; rows past a launch's hold token 0.
    pub(super) fn tokens(
        &self,
        device: &mut Device,
        input: &Input,
    ) -> Result<Vec<HbmBuffer>, Error> {
        let launches = &self.layout().launches;
        let ids = input.ids(&self.layout().spans)?.buffer();
        let row = Rows::<i32, m![1]>::bytes();
        let bytes = |rows: &Range<usize>| rows.start * row..rows.end * row;
        let views = self.views()?;
        let (mut tokens, mut sources, mut targets) = (Vec::new(), Vec::new(), Vec::new());
        for launch in launches {
            let own = &views[launch.arrays.start];
            // A lone run of the envelope's rows is read in place, sparing a copy.
            if let [(read, _)] = &launch.rows[..]
                && read.start == 0
                && read.len() * row == own.size()
            {
                tokens.push(ids.alias(bytes(read))?);
                continue;
            }
            for (read, filled) in &launch.rows {
                sources.push(ids.alias(bytes(read))?);
                targets.push(own.alias(bytes(filled))?);
            }
            tokens.push(own.alias(..)?);
        }
        if !sources.is_empty() {
            copy_buffers(device, sources.iter().zip(&mut targets)).map(drop)?;
        }
        Ok(tokens)
    }
}

/// Rotary positions are F32 values, exact below this.
const POSITIONS: usize = 1 << 24;

/// Bytes between two rows of the blocked hidden state, which interleaves 16 features of each row.
const ROW_BYTES: usize = 16 * size_of::<bf16>();

/// Block IDs a work item reads in one run: an item row's request's table is padded to whole runs.
const RUN: usize = 16;

/// One request of a call on one cache: its call rows, the positions cached before them and the
/// blocks its positions use.
pub(super) struct Request<'a> {
    pub(super) rows: Range<usize>,
    pub(super) cached: usize,
    pub(super) blocks: &'a [u32],
}

impl Request<'_> {
    /// Each call row and its position.
    fn positions(&self) -> impl Iterator<Item = (usize, usize)> {
        self.rows.clone().zip(self.cached..)
    }

    /// Whether each of the request's rows is a work item, not all of them one prompt chunk.
    fn itemized(&self, batch_invariant: bool) -> bool {
        self.rows.len() == 1 || batch_invariant
    }
}

/// One call laid out: every request's appended rows, in request order.
pub(crate) struct Packed<'a> {
    /// Each cache's requests in call row order, in spec order.
    requests: Vec<Vec<Request<'a>>>,
    /// Each request's rows of the flat input and the call rows they fill.
    rows: Vec<(Range<usize>, Range<usize>)>,
    /// The call rows the call returns, in order.
    kept: Vec<usize>,
    /// Entries of each cache.
    counts: Vec<usize>,
    /// The distinct adapters the requests run with.
    adapters: Vec<&'a Adapter>,
    /// The one of `adapters` each call row runs with.
    slots: Vec<Option<usize>>,
}

impl<'a> Packed<'a> {
    /// Lays out `sequences` on `caches`, one for each spec of `limits` in order; refuses a call the
    /// decoder does not serve or that breaks a limit.
    pub(super) fn new(
        sequences: &'a [Sequence],
        limits: &Limits,
        caches: &[&Cache],
    ) -> Result<Self, Error> {
        check(sequences)?;
        let unsupported = |reason: &str| Error::Unsupported {
            name: "sequences".into(),
            reason: reason.into(),
        };
        fit(&limits.cache, caches)?;
        // A windowed cache's table is indexed by position as a whole one is; the read drops the
        // blocks below a row's window, so the host checks every cache alike.
        let blocks: Vec<usize> = (limits.cache.iter())
            .map(|spec| match spec {
                Spec::Paged { block_size, .. } => Ok(*block_size),
                Spec::Recurrent { .. } => Err(unsupported("a call takes paged caches")),
            })
            .collect::<Result<_, Error>>()?;
        if blocks.is_empty() {
            return Err(unsupported("a call takes paged caches"));
        }
        if limits.adapters.is_none() && sequences.iter().any(|s| s.adapter.is_some()) {
            return Err(unsupported("adapters are not served"));
        }
        let max_adapters = limits
            .adapters
            .map_or(0, |adapters| adapters.slots.min(SLOTS));
        let mut distinct: Vec<&'a Adapter> = Vec::new();
        let mut seq_adapters: Vec<Option<usize>> = Vec::with_capacity(sequences.len());
        let mut seq_blocks: Vec<Vec<&'a [u32]>> = Vec::with_capacity(sequences.len());
        for sequence in sequences {
            let slot = match &sequence.adapter {
                None => None,
                Some(adapter) => {
                    if let Some(index) = distinct.iter().position(|&held| held == adapter) {
                        Some(index)
                    } else if distinct.len() < max_adapters {
                        distinct.push(adapter);
                        Some(distinct.len() - 1)
                    } else {
                        return Err(Error::invalid("call holds more adapters than compiled"));
                    }
                }
            };
            seq_adapters.push(slot);

            match &sequence.mask {
                Mask::Causal => {}
                Mask::Full => return Err(unsupported("full visibility masks are not served")),
                Mask::Spans(_) => return Err(unsupported("span visibility masks are not served")),
                Mask::Custom(_) => return Err(unsupported("visibility masks are not served")),
            }

            if let Position::Explicit(_) = sequence.position {
                return Err(unsupported("explicit positions are not served"));
            }

            if sequence.cache.len() != blocks.len() {
                return Err(Error::invalid("request holds a table for each cache"));
            }
            let tables = (sequence.cache.iter())
                .map(|table| match table {
                    Table::Paged(ids) => Ok(ids.as_slice()),
                    Table::Recurrent { .. } => {
                        Err(unsupported("only paged cache tables are served"))
                    }
                })
                .collect::<Result<Vec<_>, Error>>()?;
            let end = sequence.past.saturating_add(sequence.len.get());
            if end > limits.window {
                return Err(Error::invalid("request extends past the context window"));
            }
            if end > POSITIONS {
                return Err(Error::invalid("position is not below 2^24"));
            }
            for ((&ids, &block), cache) in tables.iter().zip(&blocks).zip(caches) {
                let used = end.div_ceil(block);
                if used > ids.len() {
                    return Err(Error::invalid(
                        "request has fewer blocks than its positions need",
                    ));
                }
                if !ids[..used].iter().all(|&id| (id as usize) < cache.count()) {
                    return Err(Error::invalid("block ID is outside the cache"));
                }
            }
            seq_blocks.push(tables);
        }

        let spans = layout(sequences.iter().map(|sequence| sequence.len.get()));
        let count = spans.iter().map(|span| span.end).max().unwrap_or(0);
        if count > limits.rows {
            return Err(Error::invalid("call has more rows than compiled"));
        }
        let distinct_slots = blocks.iter().enumerate().all(|(at, &block)| {
            let mut written = HashSet::new();
            sequences.iter().zip(&seq_blocks).all(|(sequence, tables)| {
                let ids = tables[at];
                let cached = sequence.past;
                (cached..cached + sequence.len.get())
                    .all(|p| written.insert(ids[p / block] as usize * block + p % block))
            })
        });
        if !distinct_slots {
            return Err(Error::invalid("two appended positions share a cache slot"));
        }

        let kept: Vec<usize> = (sequences.iter().zip(&spans))
            .flat_map(|(sequence, span)| match &sequence.keep {
                Keep::None => span.end..span.end,
                Keep::Last => span.end - 1..span.end,
                Keep::All => span.clone(),
                Keep::Range(rows) => span.start + rows.start..span.start + rows.end,
            })
            .collect();
        let mut slots = vec![None; count];
        for (adapter, span) in seq_adapters.into_iter().zip(&spans) {
            slots[span.clone()].fill(adapter);
        }

        let requests = (blocks.iter().enumerate())
            .map(|(at, &block)| {
                let mut requests: Vec<Request<'a>> = (sequences.iter())
                    .zip(&seq_blocks)
                    .zip(&spans)
                    .map(|((sequence, tables), rows)| {
                        let ids: &'a [u32] = tables[at];
                        Request {
                            rows: rows.clone(),
                            cached: sequence.past,
                            blocks: &ids[..(sequence.past + rows.len()).div_ceil(block)],
                        }
                    })
                    .collect();
                requests.sort_by_key(|request| request.rows.start);
                requests
            })
            .collect();

        let mut start = 0;
        let rows = (sequences.iter().zip(spans))
            .map(|(sequence, span)| {
                let read = start..start + sequence.len.get();
                start = read.end;
                (read, span)
            })
            .collect();

        Ok(Self {
            requests,
            rows,
            kept,
            counts: caches.iter().map(|cache| cache.count()).collect(),
            adapters: distinct,
            slots,
        })
    }

    /// The distinct adapters the call runs, in slot order.
    pub(super) fn adapters(&self) -> &[&'a Adapter] {
        &self.adapters
    }

    /// The call's metadata for a launch over dimensions `C`: the launch's token rows, which the
    /// call's input fills, its live rows, its operands on the one cache it holds, and the rows of
    /// each adapter slot. It refuses a call the launch cannot hold.
    pub(super) fn finish<const C: Config>(
        &self,
        batch_invariant: bool,
    ) -> Result<Metadata<host::Dram>, Error> {
        let live = self.rows.iter().map(|(_, filled)| filled.end).max();
        let live = int(live.unwrap_or(0))?;
        let tokens = (vec![0; decoder::Capacity::SIZE], decoder::Capacity::SIZE);
        let mut arrays = vec![tokens, (vec![live], 1)];
        arrays.extend(self.operands::<
            decoder::Capacity,
            decoder::Reach,
            decoder::Sequences,
            KvHeads,
            decoder::Groups<C>,
            Head,
            decoder::Waves<C>,
            decoder::Windows<C>,
        >(0, batch_invariant)?);
        if !self.adapters.is_empty() {
            arrays.extend(adapters::selections::<decoder::Capacity, Rank<1>>(
                &self.slots,
            ));
            arrays.extend(adapters::selections::<decoder::Capacity, Rank<2>>(
                &self.slots,
            ));
        }
        let launch = Launch {
            arrays: 0..arrays.len(),
            rows: self.rows.clone(),
            kept: Vec::new(),
        };
        Metadata::pack(&arrays, self.layout(vec![launch]))
    }

    /// The call's metadata over the launches `staged`.
    pub(super) fn launches(&self, staged: Vec<Plan>) -> Result<Metadata<host::Dram>, Error> {
        // Where the flat input holds the rows that start at a call row.
        let read = |start: usize| {
            let found = self.rows.iter().find(|(_, filled)| filled.start == start);
            found.map_or_else(|| unreachable!("a request's rows"), |(read, _)| read.start)
        };
        let (mut arrays, mut launches) = (Vec::new(), Vec::new());
        for staged in staged {
            let first = arrays.len();
            let mut filled = 0;
            let rows = (staged.rows.into_iter())
                .map(|(request, own)| {
                    let from = read(self.requests[0][request].rows.start);
                    let start = filled;
                    filled += own.len();
                    (from + own.start..from + own.end, start..filled)
                })
                .collect();
            arrays.push((vec![0; staged.capacity], staged.capacity));
            arrays.extend(staged.arrays);
            launches.push(Launch {
                arrays: first..arrays.len(),
                rows,
                kept: staged.kept,
            });
        }
        if arrays.iter().any(|(values, words)| values.len() > *words) {
            return Err(Error::invalid(
                "a launch operand exceeds the compiled envelope",
            ));
        }
        Metadata::pack(&arrays, self.layout(launches))
    }

    fn layout(&self, launches: Vec<Launch>) -> Layout {
        Layout {
            launches,
            spans: self.rows.iter().map(|(read, _)| read.clone()).collect(),
            kept: self.kept.len(),
            counts: self.counts.clone(),
            adapters: (self.adapters.iter())
                .map(|&adapter| adapter.clone())
                .collect(),
        }
    }

    /// The requests on cache `cache`, in call row order.
    pub(super) fn requests(&self, cache: usize) -> &[Request<'a>] {
        &self.requests[cache]
    }

    /// The rows the call returns among a launch's `rows`, each a call row,
    /// by its place in the launch and among the kept ones.
    pub(super) fn kept(&self, rows: impl Iterator<Item = usize>) -> Vec<(usize, usize)> {
        (rows.enumerate())
            .flat_map(|(at, row)| {
                (self.kept.iter().enumerate())
                    .filter(move |&(_, &kept)| kept == row)
                    .map(move |(index, _)| (at, index))
            })
            .collect()
    }

    /// Cache `cache`'s arrays in the order a launch's operands bind them, each as the values it
    /// uses and all its words; refuses a call the launch cannot hold.
    fn operands<
        Capacity: AxisName,
        Reach: AxisName,
        Sequences: AxisName,
        KvHeads: AxisName,
        G: AxisName,
        Head: AxisName,
        Waves: AxisName,
        W: AxisName,
    >(
        &self,
        cache: usize,
        batch_invariant: bool,
    ) -> Result<Vec<(Vec<i32>, usize)>, Error> {
        let [positions, slots] = self.writes::<Capacity, Reach, KvHeads, Head>(cache)?;
        let (segments, history) = self.items(cache, batch_invariant)?;
        let chunks = self.chunks::<Sequences, KvHeads, Head, W>(cache, batch_invariant)?;
        let tiling = match batch_invariant {
            true => Tiling::Fixed,
            false => Tiling::Adaptive,
        };
        let items =
            paged::Packing::new::<KvHeads, G, Head, Waves, Reach>(&segments, &history, tiling);
        let items = (items.reads()).map(|(values, words)| (values.to_vec(), words));
        let mut selected = self.selected()?;
        let count = int(selected.len())?;
        selected.resize(Capacity::SIZE, 0);
        let arrays: Vec<_> = [(positions, Capacity::SIZE), (slots, Reach::SIZE)]
            .into_iter()
            .chain(items)
            .chain(chunks.reads()?)
            .chain([(vec![count], 1), (selected, Capacity::SIZE)])
            .collect();
        if arrays.iter().any(|(values, words)| values.len() > *words) {
            return Err(Error::invalid(
                "a launch operand exceeds the compiled envelope",
            ));
        }
        Ok(arrays)
    }

    /// Each row's position, a padding row's its index, and the pool byte offset each live row's
    /// keys and values are written to, for blocks of `KvHeads` heads of `Head` features.
    fn writes<Capacity: AxisName, Reach: AxisName, KvHeads: AxisName, Head: AxisName>(
        &self,
        cache: usize,
    ) -> Result<[Vec<i32>; 2], Error> {
        let requests = &self.requests[cache];
        if requests.last().map_or(0, |request| request.rows.end) > Capacity::SIZE {
            return Err(Error::invalid("live rows exceed the compiled envelope"));
        }
        let stride = Blocks::<KvHeads, Head>::ROW_BYTES;
        let mut positions = (0..Capacity::SIZE)
            .map(int)
            .collect::<Result<Vec<_>, Error>>()?;
        let mut slots = vec![0; Reach::SIZE];
        for request in requests {
            for (row, position) in request.positions() {
                let block = request.blocks[position / Block::SIZE] as usize;
                positions[row] = int(position)?;
                slots[row] = int((block * Block::SIZE + position % Block::SIZE) * stride)?;
            }
        }
        Ok([positions, slots])
    }

    /// Each work item's row, one row, cached positions, first block ID's index and block count; then
    /// their requests' block IDs, each request's padded to whole runs with its last.
    fn items(
        &self,
        cache: usize,
        batch_invariant: bool,
    ) -> Result<(Vec<[i32; FIELDS]>, Vec<i32>), Error> {
        let (mut segments, mut history) = (Vec::new(), Vec::new());
        for request in
            (self.requests[cache].iter()).filter(|request| request.itemized(batch_invariant))
        {
            let start = history.len();
            for (row, position) in request.positions() {
                segments.push([
                    int(row)?,
                    1,
                    int(position)?,
                    int(start)?,
                    int((position + 1).div_ceil(Block::SIZE))?,
                ]);
            }
            for &id in request.blocks {
                history.push(int(id as usize)?);
            }
            let last = history[history.len() - 1];
            history.resize(start + request.blocks.len().next_multiple_of(RUN), last);
        }
        Ok((segments, history))
    }

    /// The prompt chunks, each over at most `W` windows of history in blocks of `KvHeads` heads of
    /// `Head` features; refuses more of them than `Sequences`.
    fn chunks<Sequences: AxisName, KvHeads: AxisName, Head: AxisName, W: AxisName>(
        &self,
        cache: usize,
        batch_invariant: bool,
    ) -> Result<chunks::Packing<W>, Error> {
        let stride = Blocks::<KvHeads, Head>::BLOCK_BYTES;
        let mut plan = chunks::Packing::new::<Sequences>();
        let (tile, entries) = (
            plan.lanes.len() / Sequences::SIZE,
            plan.tables.len() / Sequences::SIZE,
        );
        for request in
            (self.requests[cache].iter()).filter(|request| !request.itemized(batch_invariant))
        {
            let at = plan.count;
            if at == Sequences::SIZE {
                return Err(Error::Unsupported {
                    name: "sequences".into(),
                    reason: "call has more prompt requests than compiled".into(),
                });
            }
            if request.blocks.len() > entries {
                return Err(Error::invalid(
                    "a prompt request's blocks exceed a chunk's table",
                ));
            }
            plan.q[at] = int(request.rows.len())?;
            plan.h[at] = int(request.cached)?;
            plan.start[at] = int(request.rows.start)?;
            plan.lanes[at * tile..(at + 1) * tile].fill(int(request.cached)?);
            for (entry, &id) in (plan.tables[at * entries..].iter_mut()).zip(request.blocks) {
                *entry = int(id as usize * stride)?;
            }
            plan.count += 1;
        }
        Ok(plan)
    }

    /// The blocked hidden-row byte offset of each row the call returns, in order.
    fn selected(&self) -> Result<Vec<i32>, Error> {
        self.kept.iter().map(|&row| int(row * ROW_BYTES)).collect()
    }
}

/// `value` as the I32 word a launch reads.
fn int(value: usize) -> Result<i32, Error> {
    i32::try_from(value).map_err(|_| Error::invalid("an operand exceeds I32"))
}

/// BF16 values as the words that hold them, two a word.
pub(super) fn words(values: &[bf16]) -> Vec<i32> {
    (values.as_chunks::<2>().0.iter())
        .map(|[low, high]| (u32::from(low.to_bits()) | u32::from(high.to_bits()) << 16) as i32)
        .collect()
}

/// The call rows of requests of `lens` appended rows: the one-row requests' from row 0, then the
/// others', each in request order, since a launch attends its one-row requests first.
fn layout(lens: impl Iterator<Item = usize> + Clone) -> Vec<Range<usize>> {
    let order = (lens.clone().enumerate().filter(|&(_, len)| len == 1))
        .chain(lens.clone().enumerate().filter(|&(_, len)| len != 1));
    let mut spans = vec![0..0; lens.count()];
    let mut start = 0;
    for (request, len) in order {
        spans[request] = start..start + len;
        start += len;
    }
    spans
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
            Table::Paged(_) => false,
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

/// Refuses `caches` unless they hold one for each of `specs`, in order.
pub(super) fn fit(specs: &[Spec], caches: &[&Cache]) -> Result<(), Error> {
    if caches.len() != specs.len() {
        return Err(Error::invalid("call holds a cache for each cache spec"));
    }
    if (caches.iter().zip(specs)).any(|(cache, spec)| cache.spec() != spec) {
        return Err(Error::invalid("cache was allocated for another model"));
    }
    Ok(())
}

impl Input {
    /// The token IDs of a call whose sequences take the rows `spans` in turn; refuses an operand
    /// that does not fit them, and an input no decoder serves.
    fn ids(&self, spans: &[Range<usize>]) -> Result<&Tensor, Error> {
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
    use super::super::AdapterLimits;
    use super::super::adapters::tests::MockTree;
    use super::super::cache::Window;
    use super::super::launches::limits;
    use super::*;
    use furiosa_opt_kernels::models::decoder::qwen3::QWEN3_4B;
    use std::num::NonZeroUsize;

    axes![
        Capacity = 64,
        Reach = 128,
        Sequences = 2,
        KvHeads = 8,
        Head = 128,
        Windows = 80
    ];

    const SLOT: i32 = Blocks::<KvHeads, Head>::ROW_BYTES as i32;
    const BYTES: i32 = Blocks::<KvHeads, Head>::BLOCK_BYTES as i32;
    const ROW: i32 = ROW_BYTES as i32;

    /// One paged cache of one layer whose blocks hold `block_size` tokens.
    fn paged(block_size: usize) -> Spec {
        Spec::Paged {
            layers: vec![0],
            block_size,
            block_bytes: 64,
            window: Window::Full,
        }
    }

    /// One paged cache of `block`-token blocks, and no adapter.
    fn plain_limits(block: usize) -> Limits {
        Limits {
            window: 64,
            rows: 8,
            prompt_slots: None,
            cache: vec![paged(block)],
            adapters: None,
        }
    }

    fn device() -> Result<Device, Error> {
        Ok(furiosa_opt_kernels::tests::open(Topology {
            chips: 1,
            pes: 8,
        }))
    }

    /// One sequence appending `count` tokens after `cached` positions in `blocks`, keeping the last.
    fn sequence(blocks: &[u32], cached: usize, count: usize) -> Sequence {
        Sequence {
            len: NonZeroUsize::new(count).unwrap(),
            past: cached,
            cache: vec![Table::Paged(blocks.to_vec())],
            position: Position::Sequential,
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter: None,
        }
    }

    /// A block ID past those a request uses is not checked, as a framework pads its table.
    #[test]
    fn accepts_any_block_past_the_used_ones() -> Result<(), Error> {
        let device = device()?;
        let limits = plain_limits(4);
        let cache = Cache::new(&device, &limits.cache[0], 8)?;
        Packed::new(&[sequence(&[7, 5, 99], 3, 2)], &limits, &[&cache])?;
        Ok(())
    }

    /// A call takes every cache of the model in order, and each packs its own table.
    #[test]
    fn packs_every_cache() -> Result<(), Error> {
        let device = device()?;
        let mut limits = plain_limits(4);
        limits.cache.push(Spec::Paged {
            layers: vec![1],
            block_size: 4,
            block_bytes: 32,
            window: Window::Sliding(8),
        });
        let caches = (limits.cache.iter())
            .map(|spec| Cache::new(&device, spec, 8))
            .collect::<Result<Vec<_>, _>>()?;
        let caches = [&caches[0], &caches[1]];
        let mut seq = sequence(&[7, 5], 3, 2);
        let error = Packed::new(&[seq.clone()], &limits, &caches).err();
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
            let error = Packed::new(&call, &limits, caches).err().expect(message);
            assert!(matches!(&error, Error::InvalidInput(reason) if reason == message));
        }
        let packed = Packed::new(&call, &limits, &caches)?;
        for (requests, ids) in packed.requests.iter().zip([[7, 5], [1, 6]]) {
            assert_eq!(requests[0].blocks, ids);
        }
        Ok(())
    }

    /// A call returns the rows each `Keep` names, those of earlier requests first.
    #[test]
    fn keeps_selected_rows_in_request_order() -> Result<(), Error> {
        let device = device()?;
        let limits = plain_limits(16);
        let cache = Cache::new(&device, &limits.cache[0], 8)?;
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
        let kept = [0, 3, 4, 6, 7];
        assert_eq!(Packed::new(&call, &limits, &[&cache])?.kept, kept);
        Ok(())
    }

    /// Each rule refuses a call that breaks only it, with its own message.
    #[test]
    fn refuses_invalid_requests() -> Result<(), Error> {
        let device = device()?;
        let limits = plain_limits(16);
        let cache = Cache::new(&device, &limits.cache[0], 64)?;
        let other = Cache::new(&device, &paged(4), 64)?;
        let short = Limits {
            window: 4,
            ..limits.clone()
        };
        let wide = Limits {
            window: (1 << 24) + 1,
            cache: vec![paged(1 << 20)],
            ..limits.clone()
        };
        let wide_cache = Cache::new(&device, &wide.cache[0], 64)?;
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
                vec![sequence(&[7], 0, 9)],
                &limits,
                &cache,
                "call has more rows than compiled",
            ),
            (
                vec![sequence(&[7], 0, 1), sequence(&[7], 0, 1)],
                &limits,
                &cache,
                "two appended positions share a cache slot",
            ),
        ];
        for (call, limits, cache, message) in cases {
            let error = Packed::new(&call, limits, &[cache]).err().expect(message);
            assert!(
                matches!(&error, Error::InvalidInput(reason) if reason == message),
                "{message}: {error}"
            );
        }
        let empty = Sequence {
            keep: Keep::Range(1..1),
            ..sequence(&[7], 0, 1)
        };
        assert!(Packed::new(&[empty], &limits, &[&cache])?.kept.is_empty());
        Ok(())
    }

    /// A feature the decoder does not serve is refused as unsupported, with its own message.
    #[test]
    fn refuses_unserved_requests() -> Result<(), Error> {
        let device = device()?;
        let limits = plain_limits(16);
        let cache = Cache::new(&device, &limits.cache[0], 8)?;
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
            let error = (Packed::new(&[sequence], &limits, &[&cache]).err()).expect(message);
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
                .map(|spec| Cache::new(&device, spec, 8))
                .collect::<Result<Vec<_>, _>>()?;
            let caches: Vec<&Cache> = caches.iter().collect();
            let error = Packed::new(&[plain()], &layered, &caches)
                .err()
                .expect("a spec");
            assert!(
                matches!(&error, Error::Unsupported { reason, .. } if reason == "a call takes paged caches"),
                "{layered:?}: {error}"
            );
        }
        Ok(())
    }

    /// Requests share the slot of one adapter, and more adapters than compiled are refused.
    #[test]
    fn deduplicates_adapters() -> Result<(), Error> {
        let device = device()?;
        let limits = Limits {
            adapters: Some(AdapterLimits { slots: 2, rank: 8 }),
            ..plain_limits(16)
        };
        let cache = Cache::new(&device, &limits.cache[0], 8)?;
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
        let packed = Packed::new(&shared, &limits, &[&cache])?;
        assert_eq!(packed.adapters(), [&one, &two]);
        assert_eq!(packed.slots, [Some(0), None, Some(1), Some(0)]);

        let excess = [with(0, &one), with(1, &two), with(2, &three)];
        let error = Packed::new(&excess, &limits, &[&cache])
            .err()
            .expect("more adapters than compiled");
        assert!(matches!(error, Error::InvalidInput(_)));
        assert_eq!(error.to_string(), "call holds more adapters than compiled");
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

    /// Token IDs fill the rows their metadata gives them, for every input of its shape.
    #[tokio::test]
    async fn fills_the_launch_rows_with_token_ids() -> Result<(), Error> {
        let mut device = device()?;
        let limits = limits::<QWEN3_4B, 36, 0>(false);
        let cache = Cache::new(&device, &limits.cache[0], 4)?;
        let sequences = [sequence(&[0], 0, 3), sequence(&[1], 0, 1)];
        let packed = Packed::new(&sequences, &limits, &[&cache])?.finish::<QWEN3_4B>(false)?;
        let metadata = packed.to_device(&mut device).await?;
        for ids in [[11i32, 12, 13, 21], [5, 6, 7, 8]] {
            let bytes = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            let stored = Tensor::<host::Storage>::from_bytes(bytes, vec![4], Dtype::I32)?;
            let input = Input::Ids(stored.to_device(&mut device).await?);
            let [tokens] = &metadata.tokens(&mut device, &input)?[..] else {
                panic!("one launch");
            };
            let rows = Rows::<i32, m![1]>::new(tokens, 0..decoder::Capacity::SIZE)?;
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

    /// A launch packs calls up to the last position of the context it is compiled for.
    #[test]
    fn launches_pack_the_compiled_context() -> Result<(), Error> {
        let device = device()?;
        // A sequence of `rows` rows ending at position `end`: its history reads block 0, and its
        // rows write their own blocks from `first`.
        let ending = |rows: usize, end: usize, first: usize| -> Sequence {
            let cached = end - rows;
            let blocks: Vec<_> = (0..end.div_ceil(Block::SIZE))
                .map(|at| (at.checked_sub(cached / Block::SIZE)).map_or(0, |own| first + own))
                .map(|block| block as u32)
                .collect();
            sequence(&blocks, cached, rows)
        };
        for batch_invariant in [false, true] {
            let limits = limits::<QWEN3_4B, 36, 0>(batch_invariant);
            let context = limits.window;
            assert!(context > 40960, "{batch_invariant}: {context} positions");
            // The rows every row of which the items hold over the whole context.
            let rows = limits
                .rows
                .min(decoder::rows::<decoder::Windows<QWEN3_4B>>());
            let cache = Cache::new(&device, &limits.cache[0], 2 + rows)?;
            let mut sequences = vec![ending(rows / 2, context, 0)];
            for row in 0..rows / 2 {
                sequences.push(ending(1, context, 2 + row));
            }
            Packed::new(&sequences, &limits, &[&cache])?.finish::<QWEN3_4B>(batch_invariant)?;
        }
        Ok(())
    }

    /// A call of requests `(rows, cached, blocks)` in call row order, keeping `kept`.
    fn call<'a>(requests: &[(Range<usize>, usize, &'a [u32])], kept: &[usize]) -> Packed<'a> {
        let requests = (requests.iter())
            .map(|&(ref rows, cached, blocks)| Request {
                rows: rows.clone(),
                cached,
                blocks,
            })
            .collect();
        Packed {
            requests: vec![requests],
            rows: Vec::new(),
            kept: kept.to_vec(),
            counts: Vec::new(),
            adapters: Vec::new(),
            slots: Vec::new(),
        }
    }

    /// The kernel reads one-row requests as items, and a longer one as a chunk after them.
    #[test]
    fn packs_items_then_chunks() -> Result<(), Error> {
        let call = call(
            &[
                (0..1, 30, &[4, 5]),
                (1..2, 5, &[9]),
                (2..22, 40, &[1, 2, 3, 4]),
            ],
            &[0, 1, 21],
        );
        let [positions, slots] = call.writes::<Capacity, Reach, KvHeads, Head>(0)?;
        assert_eq!(positions[..4], [30, 5, 40, 41]);
        assert_eq!(positions[22], 22);
        assert_eq!(slots[..2], [(5 * 16 + 14) * SLOT, (9 * 16 + 5) * SLOT]);
        assert_eq!(slots[2], (3 * 16 + 8) * SLOT);
        let (segments, history) = call.items(0, false)?;
        assert_eq!(segments, [[0, 1, 30, 0, 2], [1, 1, 5, 16, 1]]);
        let padded = |ids: &[i32]| {
            let mut table = ids.to_vec();
            table.resize(RUN, ids[ids.len() - 1]);
            table
        };
        assert_eq!(history, [padded(&[4, 5]), padded(&[9])].concat());
        let chunks = call.chunks::<Sequences, KvHeads, Head, Windows>(0, false)?;
        assert_eq!(chunks.count, 1);
        assert_eq!((chunks.q[0], chunks.h[0], chunks.start[0]), (20, 40, 2));
        assert_eq!(
            chunks.tables[..5],
            [BYTES, 2 * BYTES, 3 * BYTES, 4 * BYTES, 0]
        );
        assert!(
            chunks.lanes[..chunks.lanes.len() / 2]
                .iter()
                .all(|&h| h == 40)
        );
        assert_eq!(call.selected()?, [0, ROW, 21 * ROW]);
        Ok(())
    }

    /// The kernel reads every row of a batch-invariant call as an item.
    #[test]
    fn packs_every_row_an_item_when_batch_invariant() -> Result<(), Error> {
        let call = call(&[(0..1, 30, &[4, 5]), (1..4, 15, &[1, 2])], &[0, 3]);
        let rows = [
            [0, 1, 30, 0, 2],
            [1, 1, 15, 16, 1],
            [2, 1, 16, 16, 2],
            [3, 1, 17, 16, 2],
        ];
        assert_eq!(call.items(0, true)?.0, rows);
        let chunks = call.chunks::<Sequences, KvHeads, Head, Windows>(0, true)?;
        assert_eq!(chunks.count, 0);
        let [positions, _] = call.writes::<Capacity, Reach, KvHeads, Head>(0)?;
        assert_eq!(positions[..4], [30, 15, 16, 17]);
        Ok(())
    }

    /// A call past the launch's rows or chunks is refused with the bound's own message.
    #[test]
    fn refuses_what_a_launch_cannot_hold() {
        let long = call(&[(0..65, 0, &[1, 2, 3, 4, 5])], &[]);
        let rows = long
            .writes::<Capacity, Reach, KvHeads, Head>(0)
            .unwrap_err();
        assert!(matches!(rows, Error::InvalidInput(_)));
        assert_eq!(rows.to_string(), "live rows exceed the compiled envelope");
        let three = call(&[(0..2, 0, &[1]), (2..4, 0, &[2]), (4..6, 0, &[3])], &[]);
        let chunks = three
            .chunks::<Sequences, KvHeads, Head, Windows>(0, false)
            .unwrap_err();
        assert!(matches!(chunks, Error::Unsupported { .. }));
        assert_eq!(
            chunks.to_string(),
            "sequences: unsupported, call has more prompt requests than compiled"
        );
    }
}
