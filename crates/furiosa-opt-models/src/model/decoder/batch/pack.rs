//! A call packed on the host in its launch's units: each row's position and cache slot, its
//! attention work and the rows the call returns.
//!
//! - Packing reads no token ID: the IDs stay on the device, and the framework keeps each one in the
//!   vocabulary.
//! - The call's rows are the appended rows of its one-row requests, then of the others, each in
//!   request order. A call returns its kept rows in request order.
//! - A one-row request is a work item over its history in the pool; any other request is a prompt
//!   chunk over its cached history and its own rows, or under a fixed tiling each of its rows a
//!   work item of its own, so a row's values do not depend on how its prompt splits across calls.
//! - Slots and chunk tables are pool byte offsets, selected rows blocked hidden-row byte offsets.

use super::super::{
    Adapter, Batch, Cache, Input, Keep, Limits, Mask, Position,
    adapters::{Binding, SLOTS},
    cache::{Spec, Table},
};
use crate::Error;
use crate::tensor::Rows;
use furiosa_opt_kernels::models::decoder::{FIELDS, Tiling};
use furiosa_opt_kernels::ops::attention::full::paged::{self, chunks};
use furiosa_opt_kernels::tensor::cache::{Block, Blocks};
use furiosa_opt_std::prelude::*;
use std::{collections::HashSet, ops::Range};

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
    fn itemized(&self, tiling: Tiling) -> bool {
        self.rows.len() == 1 || tiling == Tiling::Fixed
    }
}

/// One packed call: every request's appended rows, in request order, and the adapters `A`
/// they run with.
pub(crate) struct Packed<'a, A> {
    /// Each cache's requests in call row order, in spec order.
    requests: Vec<Vec<Request<'a>>>,
    /// Each request's token IDs and the call rows they fill.
    tokens: Vec<(Rows<i32, m![1]>, Range<usize>)>,
    /// The call rows the call returns, in order.
    kept: Vec<usize>,
    /// The call's adapters bound to its slots and rows; none when no row runs with one.
    adapters: Option<Binding<'a, A>>,
}

impl<'a, A> Packed<'a, A> {
    /// Pack `batch` on `caches`, one for each spec of `limits` in order, on the host alone; refuses
    /// a call the decoder does not serve or that breaks a limit.
    pub(crate) fn new(batch: &'a Batch, limits: &Limits, caches: &[&Cache]) -> Result<Self, Error>
    where
        A: 'static,
    {
        let invalid = |message: &str| Error::InvalidInput(message.into());
        let unsupported = |reason: &str| Error::Unsupported {
            name: "batch".into(),
            reason: reason.into(),
        };
        if caches.len() != limits.cache.len() {
            return Err(invalid("call holds a cache for each cache spec"));
        }
        if (caches.iter().zip(&limits.cache)).any(|(cache, spec)| cache.spec() != spec) {
            return Err(invalid("cache was allocated for another model"));
        }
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
        let ids = match batch.input() {
            Input::Ids(ids) => ids,
            Input::Mixed { ids, overrides } if overrides.is_empty() => ids,
            Input::Mixed { .. } => return Err(unsupported("embedding overrides are not served")),
            Input::Embeddings(_) => return Err(unsupported("embedding inputs are not served")),
        };
        if let Position::Explicit(_) = batch.position() {
            return Err(unsupported("explicit positions are not served"));
        }

        let adapted = batch.sequences.iter().any(|s| s.adapter.is_some());
        if adapted && limits.adapters.is_none() {
            return Err(unsupported("adapters are not served"));
        }
        let max_adapters = limits
            .adapters
            .map_or(0, |adapters| adapters.slots.min(SLOTS));
        let mut distinct: Vec<&'a Adapter> = Vec::new();
        let mut resolved: Vec<Option<&'a A>> = Vec::new();
        let mut seq_adapters: Vec<Option<usize>> = Vec::with_capacity(batch.sequences.len());
        let mut seq_blocks: Vec<Vec<&'a [u32]>> = Vec::with_capacity(batch.sequences.len());
        for sequence in &batch.sequences {
            let slot = match &sequence.adapter {
                None => None,
                Some(adapter) => {
                    if let Some(index) = distinct.iter().position(|&held| held == adapter) {
                        Some(index)
                    } else if distinct.len() < max_adapters {
                        let typed = adapter.of::<A>()?;
                        let index = distinct.len();
                        distinct.push(adapter);
                        resolved.push(Some(typed));
                        Some(index)
                    } else {
                        return Err(invalid("call holds more adapters than compiled"));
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
            let end = sequence.past.saturating_add(sequence.len.get());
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
            }
            seq_blocks.push(tables);
        }

        let spans = layout(batch.sequences.iter().map(|sequence| sequence.len.get()));
        let count = spans.iter().map(|span| span.end).max().unwrap_or(0);
        if count > limits.rows {
            return Err(invalid("call has more rows than compiled"));
        }
        let distinct_slots = blocks.iter().enumerate().all(|(at, &block)| {
            let mut written = HashSet::new();
            batch
                .sequences
                .iter()
                .zip(&seq_blocks)
                .all(|(sequence, tables)| {
                    let ids = tables[at];
                    let cached = sequence.past;
                    (cached..cached + sequence.len.get())
                        .all(|p| written.insert(ids[p / block] as usize * block + p % block))
                })
        });
        if !distinct_slots {
            return Err(invalid("two appended positions share a cache slot"));
        }

        let kept: Vec<usize> = (batch.sequences.iter().zip(&spans))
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
                let mut requests: Vec<Request<'a>> = (batch.sequences.iter())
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
        let tokens = (batch.sequences.iter().zip(spans))
            .map(|(sequence, span)| {
                let end = start + sequence.len.get();
                let rows = Rows::new(ids.buffer(), start..end)?;
                start = end;
                Ok((rows, span))
            })
            .collect::<Result<Vec<_>, Error>>()?;

        Ok(Self {
            requests,
            tokens,
            kept,
            adapters: Binding::new(&resolved, slots),
        })
    }

    /// The call rows the call returns, in order.
    pub(crate) fn kept(&self) -> &[usize] {
        &self.kept
    }

    /// The adapters the call runs, bound to its slots and rows; none when no row runs with one.
    pub(crate) fn adapters(&self) -> Option<&Binding<'a, A>> {
        self.adapters.as_ref()
    }

    /// Each request's token IDs and the call rows they fill, in request order.
    pub(super) fn tokens(&self) -> &[(Rows<i32, m![1]>, Range<usize>)] {
        &self.tokens
    }

    /// The arrays a launch's attention front reads, in the order its operands bind them: positions,
    /// write slots, the work items of `KvHeads` heads grouped `G` of `Head` features in `Waves`,
    /// the prompt chunks over at most `W` windows, the count of selected rows and the selected rows
    /// of cache `cache`; each as the values the launch uses and all its words. Its rows
    /// attend tiled as `tiling` says. Refuses a call the launch cannot hold before anything moves.
    pub(crate) fn operands<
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
        tiling: Tiling,
    ) -> Result<Vec<(Vec<i32>, usize)>, Error> {
        let [positions, slots] = self.writes::<Capacity, Reach, KvHeads, Head>(cache)?;
        let (segments, history) = self.items(cache, tiling)?;
        let chunks = self.chunks::<Sequences, KvHeads, Head, W>(cache, tiling)?;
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
            return Err(Error::InvalidInput(
                "a launch operand exceeds the compiled envelope".into(),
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
            return Err(Error::InvalidInput(
                "live rows exceed the compiled envelope".into(),
            ));
        }
        let stride = Blocks::<KvHeads, Head>::ROW_STRIDE as usize;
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
    fn items(&self, cache: usize, tiling: Tiling) -> Result<(Vec<[i32; FIELDS]>, Vec<i32>), Error> {
        let (mut segments, mut history) = (Vec::new(), Vec::new());
        for request in (self.requests[cache].iter()).filter(|request| request.itemized(tiling)) {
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
        tiling: Tiling,
    ) -> Result<chunks::Plan<W>, Error> {
        let stride = Blocks::<KvHeads, Head>::BLOCK_STRIDE as usize;
        let mut plan = chunks::Plan::new::<Sequences>();
        let (tile, entries) = (
            plan.lanes.len() / Sequences::SIZE,
            plan.tables.len() / Sequences::SIZE,
        );
        for request in (self.requests[cache].iter()).filter(|request| !request.itemized(tiling)) {
            let at = plan.count;
            if at == Sequences::SIZE {
                return Err(Error::Unsupported {
                    name: "batch".into(),
                    reason: "call has more prompt requests than compiled".into(),
                });
            }
            if request.blocks.len() > entries {
                return Err(Error::InvalidInput(
                    "a prompt request's blocks exceed a chunk's table".into(),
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
    i32::try_from(value).map_err(|_| Error::InvalidInput("an operand exceeds I32".into()))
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

#[cfg(test)]
mod tests {
    use super::super::super::adapters::tests::MockTree;
    use super::super::super::cache::Window;
    use super::super::super::{AdapterLimits, Sequence};
    use super::*;
    use crate::{Dtype, Tensor, device};
    use std::num::NonZeroUsize;

    axes![
        Capacity = 64,
        Reach = 128,
        Sequences = 2,
        KvHeads = 8,
        Head = 128,
        Windows = 80
    ];

    const SLOT: i32 = Blocks::<KvHeads, Head>::ROW_STRIDE;
    const BYTES: i32 = Blocks::<KvHeads, Head>::BLOCK_STRIDE;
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
    fn limits(block: usize) -> Limits {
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

    /// `count` token IDs on the device; packing reads none of them.
    fn ids(device: &Device, count: usize) -> Result<Tensor, Error> {
        Tensor::<device::Dram>::empty(device, vec![count], Dtype::I32)
    }

    /// One sequence appending `count` tokens after `cached` positions in `blocks`, keeping the last.
    fn sequence(blocks: &[u32], cached: usize, count: usize) -> Sequence {
        Sequence {
            len: NonZeroUsize::new(count).unwrap(),
            past: cached,
            cache: vec![Table::Paged(blocks.to_vec())],
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter: None,
        }
    }

    /// A flat batch covering `sequences` with matching sequential I32 token storage on `device`.
    fn batch(device: &Device, sequences: Vec<Sequence>) -> Result<Batch, Error> {
        let total = sequences.iter().map(|s| s.len.get()).sum();
        let input = Input::Ids(ids(device, total)?);
        Batch::new(input, Position::Sequential, sequences)
    }

    /// A packed call of unit-typed adapters.
    fn pack<'a>(
        batch: &'a Batch,
        limits: &Limits,
        caches: &[&Cache],
    ) -> Result<Packed<'a, ()>, Error> {
        Packed::new(batch, limits, caches)
    }

    /// A request's blocks past those its positions use are not checked: a block ID outside the
    /// cache there, as a framework pads its block table, is accepted.
    #[test]
    fn accepts_any_block_past_the_used_ones() -> Result<(), Error> {
        let device = device()?;
        let limits = limits(4);
        let cache = Cache::new(&device, &limits.cache[0], 8)?;
        let call = batch(&device, vec![sequence(&[7, 5, 99], 3, 2)])?;
        pack(&call, &limits, &[&cache])?;
        Ok(())
    }

    /// A call over a whole-history cache and a sliding-window cache packs each cache's history from
    /// its own table; a call must hold both caches, and a request a table for each.
    #[test]
    fn packs_every_cache() -> Result<(), Error> {
        let device = device()?;
        let mut limits = limits(4);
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
        let missing = batch(&device, vec![seq.clone()])?;
        let error = pack(&missing, &limits, &caches).err();
        assert!(matches!(error, Some(Error::InvalidInput(_))));
        seq.cache.push(Table::Paged(vec![1, 6]));
        let call = batch(&device, vec![seq])?;
        for (caches, message) in [
            (&caches[..1], "call holds a cache for each cache spec"),
            (
                &[caches[1], caches[0]][..],
                "cache was allocated for another model",
            ),
        ] {
            let error = pack(&call, &limits, caches).err().expect(message);
            assert!(matches!(&error, Error::InvalidInput(reason) if reason == message));
        }
        let packed = pack(&call, &limits, &caches)?;
        for (requests, ids) in packed.requests.iter().zip([[7, 5], [1, 6]]) {
            assert_eq!(requests[0].blocks, ids);
        }
        Ok(())
    }

    /// `Last` returns the row of a request's last position, `All` its rows in position order,
    /// `Range` the ones it names and `None` none, with the rows of earlier requests first.
    #[test]
    fn keeps_selected_rows_in_request_order() -> Result<(), Error> {
        let device = device()?;
        let limits = limits(16);
        let cache = Cache::new(&device, &limits.cache[0], 8)?;
        let keeping = |blocks: &[u32], cached, count, keep| Sequence {
            keep,
            ..sequence(blocks, cached, count)
        };
        let call = batch(
            &device,
            vec![
                keeping(&[7], 5, 1, Keep::Last),
                keeping(&[2], 0, 2, Keep::None),
                keeping(&[5], 0, 2, Keep::All),
                keeping(&[6], 0, 3, Keep::Range(1..3)),
            ],
        )?;
        let kept = [0, 3, 4, 6, 7];
        assert_eq!(pack(&call, &limits, &[&cache])?.kept(), kept);
        Ok(())
    }

    /// One-row requests take the call's first rows and the others follow, each in request order.
    #[test]
    fn lays_out_one_row_requests_first() {
        let spans = layout([3, 1, 2, 1].into_iter());
        assert_eq!(spans, [2..5, 0..1, 5..7, 1..2]);
    }

    /// Each rule refuses a call that breaks only it, as invalid input with its own message; a kept
    /// range may be empty.
    #[test]
    fn refuses_invalid_requests() -> Result<(), Error> {
        let device = device()?;
        let limits = limits(16);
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
                batch(&device, vec![sequence(&[7], 0, 1)])?,
                &limits,
                &other,
                "cache was allocated for another model",
            ),
            (
                batch(&device, vec![two])?,
                &limits,
                &cache,
                "request holds a table for each cache",
            ),
            (
                batch(&device, vec![sequence(&[7], 2, 3)])?,
                &short,
                &cache,
                "request extends past the context window",
            ),
            (
                batch(
                    &device,
                    vec![sequence(&(0..17).collect::<Vec<_>>(), 1 << 24, 1)],
                )?,
                &wide,
                &wide_cache,
                "position is not below 2^24",
            ),
            (
                batch(&device, vec![sequence(&[7], 15, 2)])?,
                &limits,
                &cache,
                "request has fewer blocks than its positions need",
            ),
            (
                batch(&device, vec![sequence(&[64], 0, 1)])?,
                &limits,
                &cache,
                "block ID is outside the cache",
            ),
            (
                batch(&device, vec![sequence(&[7], 0, 9)])?,
                &limits,
                &cache,
                "call has more rows than compiled",
            ),
            (
                batch(&device, vec![sequence(&[7], 0, 1), sequence(&[7], 0, 1)])?,
                &limits,
                &cache,
                "two appended positions share a cache slot",
            ),
        ];
        for (call, limits, cache, message) in cases {
            let error = pack(&call, limits, &[cache]).err().expect(message);
            assert!(
                matches!(&error, Error::InvalidInput(reason) if reason == message),
                "{message}: {error}"
            );
        }
        let empty = Sequence {
            keep: Keep::Range(1..1),
            ..sequence(&[7], 0, 1)
        };
        let empty_call = batch(&device, vec![empty])?;
        assert!(pack(&empty_call, &limits, &[&cache])?.kept().is_empty());
        Ok(())
    }

    /// A request that needs what the call does not serve is refused as unsupported, with the
    /// feature's own message, and so is a model of recurrent caches or of none.
    #[test]
    fn refuses_unserved_requests() -> Result<(), Error> {
        let device = device()?;
        let limits = limits(16);
        let cache = Cache::new(&device, &limits.cache[0], 8)?;
        let plain = || sequence(&[7], 0, 1);
        let hbm = |shape, dtype| Tensor::<device::Dram>::empty(&device, shape, dtype);
        let adapted = batch(
            &device,
            vec![Sequence {
                adapter: Some(Adapter::new(MockTree(0))),
                ..plain()
            }],
        )?;
        let explicit_pos = Batch::new(
            Input::Ids(ids(&device, 1)?),
            Position::Explicit(hbm(vec![1], Dtype::I32)?),
            vec![plain()],
        )?;
        let custom_mask = batch(
            &device,
            vec![Sequence {
                mask: Mask::Custom(hbm(vec![1, 1], Dtype::U8)?),
                ..plain()
            }],
        )?;
        let embedding_override = Batch::new(
            Input::Mixed {
                ids: ids(&device, 1)?,
                overrides: vec![(0, hbm(vec![1, 16], Dtype::Bf16)?)],
            },
            Position::Sequential,
            vec![plain()],
        )?;
        let cases = [
            (adapted, "adapters are not served"),
            (explicit_pos, "explicit positions are not served"),
            (custom_mask, "visibility masks are not served"),
            (embedding_override, "embedding overrides are not served"),
        ];
        for (call, message) in cases {
            let error = pack(&call, &limits, &[&cache]).err().expect(message);
            assert!(
                matches!(&error, Error::Unsupported { reason, .. } if reason == message),
                "{message}: {error}"
            );
        }
        let recurrent = Spec::Recurrent {
            layers: vec![0],
            state_bytes: 64,
        };
        let plain_call = batch(&device, vec![plain()])?;
        for specs in [vec![recurrent], vec![]] {
            let layered = Limits {
                cache: specs,
                ..limits.clone()
            };
            let caches = (layered.cache.iter())
                .map(|spec| Cache::new(&device, spec, 8))
                .collect::<Result<Vec<_>, _>>()?;
            let caches: Vec<&Cache> = caches.iter().collect();
            let error = pack(&plain_call, &layered, &caches).err().expect("a spec");
            assert!(matches!(error, Error::Unsupported { .. }), "{layered:?}");
            assert_eq!(
                error.to_string(),
                "batch: unsupported, a call takes paged caches",
                "{layered:?}"
            );
        }
        Ok(())
    }

    /// A call deduplicates shared adapters into slots, refuses more distinct adapters than
    /// compiled, and refuses an adapter loaded for another model type.
    #[test]
    fn refuses_excess_and_mismatched_adapters() -> Result<(), Error> {
        let device = device()?;
        let limits = Limits {
            adapters: Some(AdapterLimits { slots: 2, rank: 8 }),
            ..limits(16)
        };
        let cache = Cache::new(&device, &limits.cache[0], 8)?;
        let a1 = Adapter::new(MockTree(1));
        let a2 = Adapter::new(MockTree(2));
        let a3 = Adapter::new(MockTree(3));
        let with = |block: u32, adapter: Adapter| Sequence {
            adapter: Some(adapter),
            ..sequence(&[block], 0, 1)
        };

        let shared = batch(
            &device,
            vec![
                with(0, a1.clone()),
                with(1, a2.clone()),
                with(2, a1.clone()),
            ],
        )?;
        let packed = Packed::<MockTree>::new(&shared, &limits, &[&cache])?;
        assert_eq!(
            packed.adapters().unwrap().held(),
            [&MockTree(1), &MockTree(2)]
        );

        let too_many = batch(&device, vec![with(0, a1.clone()), with(1, a2), with(2, a3)])?;
        let error = Packed::<MockTree>::new(&too_many, &limits, &[&cache])
            .err()
            .expect("more adapters than compiled");
        assert!(matches!(error, Error::InvalidInput(_)));
        assert_eq!(error.to_string(), "call holds more adapters than compiled");

        let mismatched = batch(&device, vec![with(0, a1)])?;
        let error = Packed::<()>::new(&mismatched, &limits, &[&cache])
            .err()
            .expect("adapter for another model");
        assert!(matches!(error, Error::InvalidInput(_)));
        assert_eq!(error.to_string(), "an adapter was loaded for another model");
        Ok(())
    }

    /// A call of requests `(rows, cached, blocks)` in call row order, keeping `kept`.
    fn call<'a>(requests: &[(Range<usize>, usize, &'a [u32])], kept: &[usize]) -> Packed<'a, ()> {
        let requests = (requests.iter())
            .map(|&(ref rows, cached, blocks)| Request {
                rows: rows.clone(),
                cached,
                blocks,
            })
            .collect();
        Packed {
            requests: vec![requests],
            tokens: Vec::new(),
            kept: kept.to_vec(),
            adapters: None,
        }
    }

    /// One-row requests attend as items from row 0, each writing its next slot; a prompt request
    /// is a chunk after them, with its history, first row and a table entry per block.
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
        let (segments, history) = call.items(0, Tiling::Adaptive)?;
        assert_eq!(segments, [[0, 1, 30, 0, 2], [1, 1, 5, 16, 1]]);
        let padded = |ids: &[i32]| {
            let mut table = ids.to_vec();
            table.resize(RUN, ids[ids.len() - 1]);
            table
        };
        assert_eq!(history, [padded(&[4, 5]), padded(&[9])].concat());
        let chunks = call.chunks::<Sequences, KvHeads, Head, Windows>(0, Tiling::Adaptive)?;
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

    /// Under a fixed tiling every row of every request is an item over its request's blocks, in
    /// call row order, and no prompt chunk is packed.
    #[test]
    fn packs_every_row_an_item_under_a_fixed_tiling() -> Result<(), Error> {
        let call = call(&[(0..1, 30, &[4, 5]), (1..4, 15, &[1, 2])], &[0, 3]);
        let rows = [
            [0, 1, 30, 0, 2],
            [1, 1, 15, 16, 1],
            [2, 1, 16, 16, 2],
            [3, 1, 17, 16, 2],
        ];
        assert_eq!(call.items(0, Tiling::Fixed)?.0, rows);
        let chunks = call.chunks::<Sequences, KvHeads, Head, Windows>(0, Tiling::Fixed)?;
        assert_eq!(chunks.count, 0);
        let [positions, _] = call.writes::<Capacity, Reach, KvHeads, Head>(0)?;
        assert_eq!(positions[..4], [30, 15, 16, 17]);
        Ok(())
    }

    /// The selected rows follow the kept order, not the call rows' order.
    #[test]
    fn selects_rows_in_kept_order() -> Result<(), Error> {
        let call = call(&[(0..1, 3, &[7]), (1..4, 0, &[2])], &[3, 0]);
        assert_eq!(call.selected()?, [3 * ROW, 0]);
        Ok(())
    }

    /// A call that keeps no row selects none and still packs its rows.
    #[test]
    fn packs_an_empty_selection() -> Result<(), Error> {
        let call = call(&[(0..3, 0, &[2])], &[]);
        assert!(call.selected()?.is_empty());
        let chunks = call.chunks::<Sequences, KvHeads, Head, Windows>(0, Tiling::Adaptive)?;
        assert_eq!(chunks.count, 1);
        let [positions, _] = call.writes::<Capacity, Reach, KvHeads, Head>(0)?;
        assert_eq!(positions[..3], [0, 1, 2]);
        Ok(())
    }

    /// A call past the launch's rows or prompt chunks is refused with the bound's own message.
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
            .chunks::<Sequences, KvHeads, Head, Windows>(0, Tiling::Adaptive)
            .unwrap_err();
        assert!(matches!(chunks, Error::Unsupported { .. }));
        assert_eq!(
            chunks.to_string(),
            "batch: unsupported, call has more prompt requests than compiled"
        );
    }
}
