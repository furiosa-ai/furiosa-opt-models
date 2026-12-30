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
use furiosa_opt_kernels::models::decoder::{self, Config, FIELDS, Head, KvHeads, Rank, Tiling};
use furiosa_opt_kernels::ops::attention::full::paged::{self, chunks};
use furiosa_opt_kernels::tensor::cache::{Block, Blocks};
use furiosa_opt_std::prelude::*;
use std::{collections::HashSet, ops::Range};

/// The metadata of one call in memory `X`: what its rows are, which its launch reads beside their
/// token IDs.
pub type Metadata<X = device::Dram> = models::Metadata<Layout, X>;

/// The rows a call's launches read from its input and return, opaque to callers.
#[derive(Debug)]
pub struct Layout {
    /// Each sequence's rows of the flat input, in step order.
    pub(super) sequences: Vec<Range<usize>>,
    /// Entries of each cache the step was packed on.
    pub(super) counts: Vec<usize>,
    /// Sequential launches that execute the step in order.
    pub(super) launches: Vec<LaunchLayout>,
}

/// One launch's input spans, kept row count and bound adapters within a [`Layout`].
#[derive(Debug)]
pub(super) struct LaunchLayout {
    /// Each piece's rows of the flat step input and the launch's rows they fill.
    pub(super) rows: Vec<(Range<usize>, Range<usize>)>,
    /// Rows this launch returns.
    pub(super) kept: usize,
    /// The adapter of each slot this launch uses.
    pub(super) adapters: Vec<Adapter>,
}

impl Metadata {
    /// The flat token IDs of the whole step's sequences, validated against `input`.
    pub(super) fn input_ids(&self, input: &Input) -> Result<HbmBuffer, Error> {
        Ok(input.ids(&self.layout().sequences)?.buffer().alias(..)?)
    }
}

/// The token ID of each row of `launch`, filled from the step's flat `ids` on `device`; rows past
/// the launch's live ones hold token 0.
pub(super) fn launch_tokens(
    device: &mut Device,
    ids: &HbmBuffer,
    launch: &LaunchLayout,
    target: HbmBuffer,
) -> Result<HbmBuffer, Error> {
    let row = Rows::<i32, m![1]>::bytes();
    let bytes = |rows: &Range<usize>| rows.start * row..rows.end * row;
    // A lone piece filling the entire envelope is read in place, sparing a copy.
    if let [(read, filled)] = launch.rows.as_slice()
        && *filled == (0..decoder::Capacity::SIZE)
    {
        return Ok(ids.alias(bytes(read))?);
    }
    let sources = (launch.rows.iter())
        .map(|(read, _)| ids.alias(bytes(read)))
        .collect::<Result<Vec<_>, _>>()?;
    let mut targets = (launch.rows.iter())
        .map(|(_, filled)| target.alias(bytes(filled)))
        .collect::<Result<Vec<_>, _>>()?;
    copy_buffers(device, sources.iter().zip(&mut targets)).map(drop)?;
    Ok(target)
}

/// Rotary positions are F32 values, exact below this.
const POSITIONS: usize = 1 << 24;

/// Bytes between two rows of the blocked hidden state, which interleaves 16 features of each row.
const ROW_BYTES: usize = 16 * size_of::<bf16>();

/// Block IDs a work item reads in one run: an item row's request's table is padded to whole runs.
const RUN: usize = 16;

/// One request of a call on one cache: its call rows, the positions cached before them and the
/// blocks its positions use.
struct Request<'a> {
    rows: Range<usize>,
    cached: usize,
    blocks: &'a [u32],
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

/// Physical cache blocks read and written by a launch across all cache groups.
#[derive(Default)]
struct Accesses {
    read: HashSet<(usize, u32)>,
    written: HashSet<(usize, u32)>,
}

impl Accesses {
    fn conflicts(&self, other: &Self) -> bool {
        !self.read.is_disjoint(&other.written)
            || !self.written.is_disjoint(&other.read)
            || !self.written.is_disjoint(&other.written)
    }

    fn extend(&mut self, other: Self) {
        self.read.extend(other.read);
        self.written.extend(other.written);
    }
}

/// One contiguous slice of an input sequence assigned to a single launch.
struct Piece<'a, 'b> {
    input: Range<usize>,
    past: usize,
    blocks: &'b [&'a [u32]],
    keep: Range<usize>,
    adapter: Option<&'a Adapter>,
}

/// A whole step partitioned into sequential launches obeying every compiled limit and cache hazard.
pub(super) struct Step<'a> {
    sequences: Vec<Range<usize>>,
    counts: Vec<usize>,
    launches: Vec<Packed<'a>>,
}

impl<'a> Step<'a> {
    /// Validates `sequences` on `caches` and partitions them in order into launches within
    /// `limits`, separating physical cache block R/W and W/W conflicts across all cache groups.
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
        if limits.rows == 0 {
            return Err(invalid("decoder row limit must be positive"));
        }
        if limits.adapters.is_none() && sequences.iter().any(|s| s.adapter.is_some()) {
            return Err(unsupported("adapters are not served"));
        }
        let max_adapters = limits
            .adapters
            .map_or(0, |adapters| adapters.slots.min(SLOTS));
        let mut seq_blocks: Vec<Vec<&'a [u32]>> = Vec::with_capacity(sequences.len());
        let mut seq_spans: Vec<Range<usize>> = Vec::with_capacity(sequences.len());
        let mut total_rows = 0usize;
        for sequence in sequences {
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
                return Err(invalid("request holds a table for each cache"));
            }
            let tables = (sequence.cache.iter())
                .map(|table| match table {
                    Table::Paged(ids) => Ok(ids.as_slice()),
                    Table::Recurrent { .. } => {
                        Err(unsupported("only paged cache tables are served"))
                    }
                })
                .collect::<Result<Vec<_>, Error>>()?;
            let len = sequence.len.get();
            let end = sequence
                .past
                .checked_add(len)
                .ok_or_else(|| invalid("request extends past the context window"))?;
            if end > limits.window {
                return Err(invalid("request extends past the context window"));
            }
            if end > POSITIONS {
                return Err(invalid("position is not below 2^24"));
            }
            for ((&ids, &block), cache) in tables.iter().zip(&blocks).zip(caches) {
                let used = end.div_ceil(block);
                if used > ids.len() {
                    return Err(invalid("request has fewer blocks than its positions need"));
                }
                if !ids[..used].iter().all(|&id| (id as usize) < cache.count()) {
                    return Err(invalid("block ID is outside the cache"));
                }
                let mut written = HashSet::with_capacity(len);
                if !(sequence.past..end)
                    .all(|p| written.insert(ids[p / block] as usize * block + p % block))
                {
                    return Err(invalid("two appended positions share a cache slot"));
                }
            }
            seq_spans.push(total_rows..total_rows + len);
            total_rows += len;
            seq_blocks.push(tables);
        }

        let accesses = |tables: &[&[u32]], past: usize, len: usize| {
            let mut access = Accesses::default();
            let end = past + len;
            for (group, (&ids, &block)) in tables.iter().zip(&blocks).enumerate() {
                access
                    .read
                    .extend(ids[..past.div_ceil(block)].iter().map(|&id| (group, id)));
                access.written.extend(
                    ids[past / block..end.div_ceil(block)]
                        .iter()
                        .map(|&id| (group, id)),
                );
            }
            access
        };

        let counts: Vec<usize> = caches.iter().map(|cache| cache.count()).collect();
        let mut launches = Vec::new();
        let (mut seq_idx, mut offset, mut input_pos) = (0usize, 0usize, 0usize);
        while seq_idx < sequences.len() {
            let mut pieces = Vec::new();
            let mut launch_adapters: Vec<&'a Adapter> = Vec::new();
            let mut access = Accesses::default();
            let (mut used_rows, mut prompts) = (0usize, 0usize);
            while used_rows < limits.rows && seq_idx < sequences.len() {
                let sequence = &sequences[seq_idx];
                let seq_len = sequence.len.get();
                let mut len = (seq_len - offset).min(limits.rows - used_rows);
                if len > 1 && limits.prompt_slots.is_some_and(|slots| prompts == slots) {
                    if used_rows > 0 {
                        break;
                    }
                    // A zero prompt budget still runs one-row work items.
                    len = 1;
                }
                if let Some(adapter) = sequence.adapter.as_ref()
                    && !launch_adapters.contains(&adapter)
                    && launch_adapters.len() == max_adapters
                {
                    break;
                }
                let past = sequence.past + offset;
                let added = accesses(&seq_blocks[seq_idx], past, len);
                if used_rows > 0 && access.conflicts(&added) {
                    break;
                }
                if let Some(adapter) = sequence.adapter.as_ref()
                    && !launch_adapters.contains(&adapter)
                {
                    launch_adapters.push(adapter);
                }
                access.extend(added);
                prompts += usize::from(len > 1);
                pieces.push(Piece {
                    input: input_pos..input_pos + len,
                    past,
                    blocks: &seq_blocks[seq_idx],
                    keep: kept_slice(&sequence.keep, seq_len, offset..offset + len),
                    adapter: sequence.adapter.as_ref(),
                });
                used_rows += len;
                input_pos += len;
                offset += len;
                if offset == seq_len {
                    seq_idx += 1;
                    offset = 0;
                } else {
                    break;
                }
            }
            launches.push(Packed::from_pieces(&pieces, &blocks, launch_adapters));
        }

        Ok(Self {
            sequences: seq_spans,
            counts,
            launches,
        })
    }

    /// Every distinct adapter bound across the step's launches.
    pub(super) fn adapters(&self) -> impl Iterator<Item = &'a Adapter> {
        self.launches
            .iter()
            .flat_map(|launch| launch.adapters.iter().copied())
    }

    /// Packs all sequential launches of the step into one host metadata transfer.
    pub(super) fn finish<const C: Config>(
        &self,
        batch_invariant: bool,
    ) -> Result<Metadata<host::Dram>, Error> {
        let mut arrays = Vec::new();
        let mut layouts = Vec::with_capacity(self.launches.len());
        for launch in &self.launches {
            let (launch_arrays, layout) = launch.pack::<C>(batch_invariant)?;
            arrays.extend(launch_arrays);
            layouts.push(layout);
        }
        Metadata::pack(
            &arrays,
            Layout {
                sequences: self.sequences.clone(),
                counts: self.counts.clone(),
                launches: layouts,
            },
        )
    }
}

/// The rows of `piece` (`offset..offset+len` within a `total`-token sequence) kept by `keep`,
/// rebased to `0..piece.len()`.
fn kept_slice(keep: &Keep, total: usize, piece: Range<usize>) -> Range<usize> {
    let abs = match keep {
        Keep::None => total..total,
        Keep::Last => total - 1..total,
        Keep::All => 0..total,
        Keep::Range(rows) => rows.clone(),
    };
    let start = abs.start.max(piece.start);
    let end = abs.end.min(piece.end);
    if start >= end {
        0..0
    } else {
        start - piece.start..end - piece.start
    }
}

type PackedArrays = Vec<(Vec<i32>, usize)>;

/// One launch laid out: every piece's appended rows, in launch row order.
pub(super) struct Packed<'a> {
    /// Each cache's requests in launch row order, in spec order.
    requests: Vec<Vec<Request<'a>>>,
    /// Each piece's rows of the flat step input and the launch rows they fill.
    rows: Vec<(Range<usize>, Range<usize>)>,
    /// The launch rows this launch returns, in order.
    kept: Vec<usize>,
    /// The distinct adapters the pieces run with.
    adapters: Vec<&'a Adapter>,
    /// The one of `adapters` each launch row runs with.
    slots: Vec<Option<usize>>,
}

impl<'a> Packed<'a> {
    fn from_pieces(pieces: &[Piece<'a, '_>], blocks: &[usize], adapters: Vec<&'a Adapter>) -> Self {
        let spans = layout(pieces.iter().map(|piece| piece.input.len()));
        let count = spans.iter().map(|span| span.end).max().unwrap_or(0);
        let kept = (pieces.iter().zip(&spans))
            .flat_map(|(piece, span)| span.start + piece.keep.start..span.start + piece.keep.end)
            .collect();
        let mut slots = vec![None; count];
        for (piece, span) in pieces.iter().zip(&spans) {
            let slot = piece
                .adapter
                .map(|adapter| adapters.iter().position(|&held| held == adapter).unwrap());
            slots[span.clone()].fill(slot);
        }
        let requests = (blocks.iter().enumerate())
            .map(|(at, &block)| {
                let mut requests: Vec<Request<'a>> = (pieces.iter().zip(&spans))
                    .map(|(piece, rows)| {
                        let ids = piece.blocks[at];
                        Request {
                            rows: rows.clone(),
                            cached: piece.past,
                            blocks: &ids[..(piece.past + rows.len()).div_ceil(block)],
                        }
                    })
                    .collect();
                requests.sort_by_key(|request| request.rows.start);
                requests
            })
            .collect();
        let rows = (pieces.iter().zip(spans))
            .map(|(piece, span)| (piece.input.clone(), span))
            .collect();
        Self {
            requests,
            rows,
            kept,
            adapters,
            slots,
        }
    }

    /// This launch's operand arrays and layout over dimensions `C`.
    fn pack<const C: Config>(
        &self,
        batch_invariant: bool,
    ) -> Result<(PackedArrays, LaunchLayout), Error> {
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
        let layout = LaunchLayout {
            rows: self.rows.clone(),
            kept: self.kept.len(),
            adapters: self
                .adapters
                .iter()
                .map(|&adapter| adapter.clone())
                .collect(),
        };
        Ok((arrays, layout))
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
        let items = paged::Plan::new::<KvHeads, G, Head, Waves, Reach>(&segments, &history, tiling);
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
            return Err(invalid("a launch operand exceeds the compiled envelope"));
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
            return Err(invalid("live rows exceed the compiled envelope"));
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
    ) -> Result<chunks::Plan<W>, Error> {
        let stride = Blocks::<KvHeads, Head>::BLOCK_BYTES;
        let mut plan = chunks::Plan::new::<Sequences>();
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
                return Err(invalid("a prompt request's blocks exceed a chunk's table"));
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
    i32::try_from(value).map_err(|_| invalid("an operand exceeds I32"))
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
        return Err(invalid("call has no requests"));
    }
    let mut tokens = 0usize;
    for sequence in sequences {
        let len = sequence.len.get();
        tokens =
            (tokens.checked_add(len)).ok_or_else(|| invalid("call token count overflows usize"))?;
        let within = |rows: &Range<usize>| rows.start <= rows.end && rows.end <= len;
        if matches!(&sequence.keep, Keep::Range(rows) if !within(rows)) {
            return Err(invalid("kept rows lie outside the appended rows"));
        }
        let unfit = |table: &Table| match table {
            Table::Paged(_) => false,
            Table::Recurrent { write, .. } => ![1, len].contains(&write.len()),
        };
        if sequence.cache.iter().any(unfit) {
            return Err(invalid(
                "a recurrent table writes one state, or one for each appended token",
            ));
        }
        match &sequence.mask {
            Mask::Causal | Mask::Full => {}
            Mask::Spans(visible) => {
                if !visible.iter().all(within) {
                    return Err(invalid("mask spans lie outside the appended rows"));
                }
            }
            Mask::Custom(mask) => {
                if !matches!(mask.dtype(), Dtype::U8 | Dtype::Bool) {
                    return Err(invalid("custom mask must have BOOL or U8 dtype"));
                }
                if mask.shape() != [len, len] {
                    return Err(invalid("custom mask shape must match sequence length"));
                }
            }
        }
        if let Position::Explicit(positions) = &sequence.position {
            if positions.dtype() != Dtype::I32 {
                return Err(invalid("explicit positions must have I32 dtype"));
            }
            match positions.shape() {
                &[count] if count == len => {}
                &[sections, count] if sections > 0 && count == len => {}
                [_] | [_, _] => {
                    return Err(invalid(
                        "explicit position count does not match sequence length",
                    ));
                }
                _ => return Err(invalid("explicit positions must have shape [n] or [R, n]")),
            }
        }
    }
    Ok(())
}

/// Refuses `caches` unless they hold one for each of `specs`, in order.
pub(super) fn fit(specs: &[Spec], caches: &[&Cache]) -> Result<(), Error> {
    if caches.len() != specs.len() {
        return Err(invalid("call holds a cache for each cache spec"));
    }
    if (caches.iter().zip(specs)).any(|(cache, spec)| cache.spec() != spec) {
        return Err(invalid("cache was allocated for another model"));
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
                return Err(invalid("embeddings must have BF16 dtype"));
            }
            match rows.shape() {
                &[count, width] if count > 0 && width > 0 => Ok(count),
                [_, _] => Err(invalid("embeddings must be non-empty")),
                _ => Err(invalid("embeddings must be two-dimensional")),
            }
        };
        let (ids, overrides) = match self {
            Self::Ids(ids) => (ids, &[][..]),
            Self::Mixed { ids, overrides } => (ids, &overrides[..]),
            Self::Embeddings(rows) => {
                if embedded(rows)? != tokens {
                    return Err(invalid("sequence lengths do not match embedding count"));
                }
                return Err(unsupported("embedding inputs are not served"));
            }
        };
        if ids.dtype() != Dtype::I32 {
            return Err(invalid("token IDs must have I32 dtype"));
        }
        match ids.shape() {
            &[count] if count == tokens => {}
            [_] => return Err(invalid("sequence lengths do not match token count")),
            _ => return Err(invalid("token IDs must be one-dimensional")),
        }
        let mut covered = Vec::with_capacity(overrides.len());
        for &(offset, ref embeddings) in overrides {
            let end = (offset.checked_add(embedded(embeddings)?))
                .ok_or_else(|| invalid("override range overflows usize"))?;
            let span = (spans.get(spans.partition_point(|span| span.end <= offset)))
                .ok_or_else(|| invalid("override lies outside the call's tokens"))?;
            if end > span.end {
                return Err(invalid("override crosses sequence boundary"));
            }
            covered.push(offset..end);
        }
        covered.sort_unstable_by_key(|rows| rows.start);
        if covered.windows(2).any(|pair| pair[1].start < pair[0].end) {
            return Err(invalid("two overrides cover one row"));
        }
        if !overrides.is_empty() {
            return Err(unsupported("embedding overrides are not served"));
        }
        Ok(ids)
    }
}

fn invalid(message: &str) -> Error {
    Error::InvalidInput(message.into())
}

#[cfg(test)]
mod tests {
    use super::super::AdapterLimits;
    use super::super::adapters::tests::MockTree;
    use super::super::cache::Window;
    use super::super::launch::limits;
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
        Step::new(&[sequence(&[7, 5, 99], 3, 2)], &limits, &[&cache])?;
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
        let error = Step::new(&[seq.clone()], &limits, &caches).err();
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
            let error = Step::new(&call, &limits, caches).err().expect(message);
            assert!(matches!(&error, Error::InvalidInput(reason) if reason == message));
        }
        let step = Step::new(&call, &limits, &caches)?;
        assert_eq!(step.launches.len(), 1);
        for (requests, ids) in step.launches[0].requests.iter().zip([[7, 5], [1, 6]]) {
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
        assert_eq!(Step::new(&call, &limits, &[&cache])?.launches[0].kept, kept);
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
        let zero_rows = Limits {
            rows: 0,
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
            let error = Step::new(&call, limits, &[cache]).err().expect(message);
            assert!(
                matches!(&error, Error::InvalidInput(reason) if reason == message),
                "{message}: {error}"
            );
        }
        let empty = Sequence {
            keep: Keep::Range(1..1),
            ..sequence(&[7], 0, 1)
        };
        assert!(
            Step::new(&[empty], &limits, &[&cache])?.launches[0]
                .kept
                .is_empty()
        );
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
                masked(Mask::Spans(vec![0..1])),
                "span visibility masks are not served",
            ),
            (
                masked(Mask::Custom(make(vec![1, 1], Dtype::U8)?)),
                "visibility masks are not served",
            ),
        ];
        for (sequence, message) in cases {
            let error = (Step::new(&[sequence], &limits, &[&cache]).err()).expect(message);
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
            let error = Step::new(&[plain()], &layered, &caches)
                .err()
                .expect("a spec");
            assert!(
                matches!(&error, Error::Unsupported { reason, .. } if reason == "a call takes paged caches"),
                "{layered:?}: {error}"
            );
        }
        Ok(())
    }

    /// Requests share the slot of one adapter within a launch and split across launches when
    /// distinct adapters exceed the compiled slot limit.
    #[test]
    fn deduplicates_and_partitions_adapters() -> Result<(), Error> {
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
        let step = Step::new(&shared, &limits, &[&cache])?;
        assert_eq!(step.launches.len(), 1);
        assert_eq!(step.launches[0].adapters, [&one, &two]);
        assert_eq!(step.launches[0].slots, [Some(0), None, Some(1), Some(0)]);

        let excess = [with(0, &one), with(1, &two), with(2, &three)];
        let split = Step::new(&excess, &limits, &[&cache])?;
        assert_eq!(split.launches.len(), 2);
        assert_eq!(split.launches[0].adapters, [&one, &two]);
        assert_eq!(split.launches[1].adapters, [&three]);
        Ok(())
    }

    /// Partitioning enforces row, prompt-slot and physical cache block R/W·W/W conflict limits,
    /// keeps committed read-only shared prefixes batched, and slices `Keep` across split launches.
    #[test]
    fn partitions_steps_across_budgets_conflicts_and_keep_variants() -> Result<(), Error> {
        let device = device()?;
        let ranges = |step: &Step<'_>| -> Vec<Range<usize>> {
            step.launches
                .iter()
                .map(|launch| {
                    let start = launch.rows.iter().map(|(r, _)| r.start).min().unwrap();
                    let end = launch.rows.iter().map(|(r, _)| r.end).max().unwrap();
                    start..end
                })
                .collect()
        };

        let row_limits = Limits {
            rows: 4,
            prompt_slots: None,
            ..plain_limits(4)
        };
        let cache4 = Cache::new(&device, &row_limits.cache[0], 32)?;
        let seqs = [sequence(&[0, 1], 2, 5), sequence(&[2], 0, 2)];
        assert_eq!(
            ranges(&Step::new(&seqs, &row_limits, &[&cache4])?),
            [0..4, 4..7]
        );

        let zero_prompts = Limits {
            prompt_slots: Some(0),
            ..row_limits.clone()
        };
        assert_eq!(
            ranges(&Step::new(&seqs, &zero_prompts, &[&cache4])?),
            [0..1, 1..2, 2..3, 3..4, 4..5, 5..6, 6..7]
        );

        let mixed_limits = Limits {
            window: 256,
            rows: 144,
            prompt_slots: Some(8),
            ..plain_limits(16)
        };
        let cache16 = Cache::new(&device, &mixed_limits.cache[0], 64)?;
        let mut mixed = vec![sequence(&[0], 7, 1)];
        mixed.extend((1..=15u32).map(|b| sequence(&[b], 0, 16)));
        assert_eq!(
            ranges(&Step::new(&mixed, &mixed_limits, &[&cache16])?),
            [0..129, 129..241]
        );

        let fresh = [sequence(&[0], 0, 4), sequence(&[0, 1], 4, 1)];
        let wide4 = Limits {
            rows: 8,
            ..row_limits.clone()
        };
        assert_eq!(
            ranges(&Step::new(&fresh, &wide4, &[&cache4])?),
            [0..4, 4..5]
        );
        let reversed = [fresh[1].clone(), fresh[0].clone()];
        assert_eq!(
            ranges(&Step::new(&reversed, &wide4, &[&cache4])?),
            [0..1, 1..5]
        );

        let committed = [sequence(&[0, 1], 4, 1), sequence(&[0, 2], 4, 1)];
        assert_eq!(ranges(&Step::new(&committed, &wide4, &[&cache4])?), [0..2]);

        let partial = [sequence(&[0], 1, 1), sequence(&[0], 2, 1)];
        assert_eq!(
            ranges(&Step::new(&partial, &wide4, &[&cache4])?),
            [0..1, 1..2]
        );

        let mut two_group_limits = wide4.clone();
        two_group_limits.cache.push(paged(4));
        let group_a = Cache::new(&device, &two_group_limits.cache[0], 8)?;
        let group_b = Cache::new(&device, &two_group_limits.cache[1], 8)?;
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
            ranges(&Step::new(
                &groups,
                &two_group_limits,
                &[&group_a, &group_b]
            )?),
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
            let split = Step::new(&split_seq, &row_limits, &[&cache4])?;
            let got: Vec<_> = split.launches.iter().map(|l| l.kept.clone()).collect();
            assert_eq!(got, expected);
        }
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
            (keeping(3..2), kept),
            (masking(Mask::Spans(vec![0..2, 6..8])), masked),
            (masking(Mask::Spans(vec![3..2])), masked),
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
        let packed = Step::new(&sequences, &limits, &[&cache])?.finish::<QWEN3_4B>(false)?;
        let metadata = packed.to_device(&mut device).await?;
        for ids in [[11i32, 12, 13, 21], [5, 6, 7, 8]] {
            let bytes = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            let stored = Tensor::<host::Storage>::from_bytes(bytes, vec![4], Dtype::I32)?;
            let input = Input::Ids(stored.to_device(&mut device).await?);
            let flat = metadata.input_ids(&input)?;
            let target = models::viewed(&mut metadata.views()?.into_iter())?;
            let tokens = launch_tokens(&mut device, &flat, &metadata.layout().launches[0], target)?;
            let rows = Rows::<i32, m![1]>::new(&tokens, 0..decoder::Capacity::SIZE)?;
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
            Step::new(&sequences, &limits, &[&cache])?.finish::<QWEN3_4B>(batch_invariant)?;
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
