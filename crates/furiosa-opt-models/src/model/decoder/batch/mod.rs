//! One call of a decoder: its requests validated and planned on the host, then its operands
//! staged on the device.
//!
//! - `Batch::new` refuses operands that do not fit their sequences, and `Plan::new` a call its
//!   decoder or cache does not serve. Neither reads a token ID: the IDs stay on the device, and the
//!   framework keeps each one in the vocabulary.
//! - The call's rows are the appended rows of its one-row requests, then of the others, each in
//!   request order; its compact history names each request's rows, its cached positions and the
//!   blocks they use. A call returns its kept rows in request order.

mod compact;
mod flat;
mod operands;
mod staging;

use super::{
    Adapter, Batch, Binding, Cache, Group, Input, Keep, Kind, Limits, Mask, Position, SLOTS,
    cache::Slot,
};
use crate::Error;
use crate::tensor::share;
use furiosa_opt_std::prelude::*;
use std::{collections::HashSet, marker::PhantomData, ops::Range};

/// Rotary positions are F32 values, exact below this.
const POSITIONS: usize = 1 << 24;

/// Device rows of `Row`-mapped `D` elements stored one after another, as many as run time gives:
/// a request's tokens, or the rows a call returns.
pub(crate) struct Rows<D, Row> {
    /// Exactly the rows' bytes.
    buffer: HbmBuffer,
    row: PhantomData<fn() -> (D, Row)>,
}

impl<D, Row> Clone for Rows<D, Row> {
    fn clone(&self) -> Self {
        Self {
            buffer: share(&self.buffer),
            row: PhantomData,
        }
    }
}

impl<D: Scalar, Row: M> Rows<D, Row> {
    /// Bytes of one row.
    pub(crate) fn bytes() -> usize {
        D::size_in_bytes_from_length(Row::SIZE)
    }

    /// Rows `rows` of the rows stored from the start of `buffer`, sharing storage; a reversed
    /// range, or one past the buffer, is invalid input.
    pub(crate) fn new(buffer: &HbmBuffer, rows: Range<usize>) -> Result<Self, Error> {
        let invalid = |message: &str| Error::InvalidInput(message.into());
        if rows.start > rows.end {
            return Err(invalid("rows end before they start"));
        }
        let end = (rows.end.checked_mul(Self::bytes()))
            .filter(|&end| end <= buffer.size())
            .ok_or_else(|| invalid("rows exceed device storage"))?;
        Ok(Self {
            buffer: buffer
                .alias(rows.start * Self::bytes()..end)
                .map_err(Error::device("batch"))?,
            row: PhantomData,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.buffer.size() / Self::bytes()
    }

    pub(crate) fn buffer(&self) -> &HbmBuffer {
        &self.buffer
    }

    pub(crate) fn into_buffer(self) -> HbmBuffer {
        self.buffer
    }
}

/// The plan of one call: every request's appended rows, in request order, and the adapters `A`
/// they run with.
pub(crate) struct Plan<'a, A> {
    /// Each cache group's compact history, in spec order.
    compact: Vec<compact::Descriptor>,
    /// Each request's token IDs and the call rows they fill.
    tokens: Vec<(Rows<i32, m![1]>, Range<usize>)>,
    /// Each cache group's appended rows of every request in call row order: what a launch's
    /// attention front plans.
    appended: Vec<Vec<operands::Appended>>,
    /// The call rows the call returns, in order.
    kept: Vec<usize>,
    /// The call's adapters bound to its slots and rows; none when no row runs with one.
    adapters: Option<Binding<'a, A>>,
}

impl<'a, A> Plan<'a, A> {
    /// Plan `batch` on `cache` within `limits` on the host alone, refusing a call the decoder does
    /// not serve or that breaks a limit.
    pub(crate) fn new(batch: &'a Batch, limits: &Limits, cache: &Cache) -> Result<Self, Error>
    where
        A: 'static,
    {
        let invalid = |message: &str| Error::InvalidInput(message.into());
        let unsupported = |reason: &str| Error::Unsupported {
            name: "batch".into(),
            reason: reason.into(),
        };
        if cache.spec() != &limits.cache {
            return Err(invalid("cache was allocated for another model"));
        }
        // A windowed group's table is indexed by position as a whole one is; the read drops the
        // blocks below a row's window, so the host checks every group alike.
        let blocks: Vec<usize> = (limits.cache.groups.iter())
            .map(|group| match group {
                Group {
                    pool,
                    kind: Kind::Paged,
                    ..
                } => Ok(limits.cache.pools[*pool].block),
                _ => Err(unsupported("a call plans paged cache groups")),
            })
            .collect::<Result<_, Error>>()?;
        if blocks.is_empty() {
            return Err(unsupported("a call plans paged cache groups"));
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
        if adapted && limits.adapters == 0 {
            return Err(unsupported("adapters are not served"));
        }
        let max_adapters = limits.adapters.min(SLOTS);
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

            if sequence.history.groups.len() != blocks.len() {
                return Err(invalid("request holds a block list for each cache group"));
            }
            let mut groups = Vec::with_capacity(blocks.len());
            for group_slot in &sequence.history.groups {
                let ids = match group_slot {
                    Slot::Paged(ids) => ids.as_slice(),
                    Slot::Mirrored { .. } | Slot::Recurrent { .. } | Slot::Cross { .. } => {
                        return Err(unsupported("only paged cache slots are served"));
                    }
                };
                groups.push(ids);
            }
            let end = sequence.history.tokens.saturating_add(sequence.len.get());
            if end > limits.window {
                return Err(invalid("request extends past the context window"));
            }
            if end > POSITIONS {
                return Err(invalid("position is not below 2^24"));
            }
            for (&ids, &block) in groups.iter().zip(&blocks) {
                let used = end.div_ceil(block);
                if used > ids.len() {
                    return Err(invalid("request has fewer blocks than its positions need"));
                }
                if !ids[..used].iter().all(|&id| (id as usize) < cache.blocks()) {
                    return Err(invalid("block ID is outside the cache"));
                }
            }
            seq_blocks.push(groups);
        }

        let spans = layout(batch.sequences.iter().map(|sequence| sequence.len.get()));
        let count = spans.iter().map(|span| span.end).max().unwrap_or(0);
        if count > limits.rows {
            return Err(invalid("call has more rows than compiled"));
        }
        let distinct_slots = blocks.iter().enumerate().all(|(group, &block)| {
            let mut written = HashSet::new();
            batch
                .sequences
                .iter()
                .zip(&seq_blocks)
                .all(|(sequence, groups)| {
                    let ids = groups[group];
                    let cached = sequence.history.tokens;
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
        let mut ascending = kept.clone();
        ascending.sort_unstable();
        let mut slots = vec![None; count];
        for (adapter, span) in seq_adapters.into_iter().zip(&spans) {
            slots[span.clone()].fill(adapter);
        }

        let groups = blocks.iter().enumerate().map(|(group, &block)| {
            let mut segments: Vec<compact::Segment<'_>> = (batch.sequences.iter())
                .zip(&seq_blocks)
                .zip(&spans)
                .map(|((sequence, groups), rows)| {
                    let cached = sequence.history.tokens;
                    compact::Segment {
                        blocks: &groups[group][..(cached + rows.len()).div_ceil(block)],
                        cached,
                        rows: rows.clone(),
                    }
                })
                .collect();
            segments.sort_by_key(|segment| segment.rows.start);
            let appended = (segments.iter())
                .map(|segment| operands::Appended {
                    rows: segment.rows.clone(),
                    cached: segment.cached,
                    blocks: segment.blocks.to_vec(),
                })
                .collect();
            Ok((
                compact::Descriptor::encode(&segments, &ascending)?,
                appended,
            ))
        });
        let (compact, appended) = groups
            .collect::<Result<Vec<_>, Error>>()?
            .into_iter()
            .unzip();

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
            compact,
            appended,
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
    use super::super::cache::Window;
    use super::super::{EmbeddingOverride, History, Pool, Sequence, Spec};
    use super::*;
    use crate::{Dtype, Tensor};
    use std::num::NonZeroUsize;

    /// One paged group of one layer whose blocks hold `block` tokens, and no adapter.
    fn limits(block: usize) -> Limits {
        Limits {
            window: 64,
            rows: 8,
            prompt_slots: None,
            cache: Spec {
                pools: vec![Pool { block, bytes: 64 }],
                groups: vec![Group {
                    pool: 0,
                    layers: 0..1,
                    kind: Kind::Paged,
                    window: Window::Full,
                }],
            },
            adapters: 0,
        }
    }

    fn device() -> Result<Device, Error> {
        Ok(furiosa_opt_kernels::tests::open(Topology {
            chips: 1,
            pes: 8,
        }))
    }

    /// `count` token IDs on the device; a plan reads none of them.
    fn ids(device: &Device, count: usize) -> Result<Tensor<HbmBuffer>, Error> {
        let bytes = count * size_of::<i32>();
        let buffer = HbmBuffer::alloc(device, bytes).map_err(Error::device("batch"))?;
        Tensor::<HbmBuffer>::new(buffer, vec![count], Dtype::I32)
    }

    /// One sequence appending `count` tokens after `cached` positions in `blocks`, keeping the last.
    fn sequence(blocks: &[u32], cached: usize, count: usize) -> Sequence {
        Sequence {
            len: NonZeroUsize::new(count).unwrap(),
            history: History {
                tokens: cached,
                groups: vec![Slot::Paged(blocks.to_vec())],
            },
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

    /// A plan of unit-typed adapters.
    fn plan<'a>(batch: &'a Batch, limits: &Limits, cache: &Cache) -> Result<Plan<'a, ()>, Error> {
        Plan::new(batch, limits, cache)
    }

    /// Rows view the storage they lie in: a range ending at its end is accepted; one past it, one
    /// whose bytes overflow and a reversed one are refused as invalid input.
    #[test]
    fn refuses_rows_past_their_storage() -> Result<(), Error> {
        let device = device()?;
        let bytes = 4 * Rows::<i32, m![1]>::bytes();
        let buffer = HbmBuffer::alloc(&device, bytes).map_err(Error::device("batch"))?;
        assert_eq!(Rows::<i32, m![1]>::new(&buffer, 1..4)?.len(), 3);
        for (rows, reason) in [
            (2..5, "rows exceed device storage"),
            (0..usize::MAX, "rows exceed device storage"),
            (3..2, "rows end before they start"),
        ] {
            let error = Rows::<i32, m![1]>::new(&buffer, rows.clone())
                .err()
                .unwrap();
            assert!(
                matches!(&error, Error::InvalidInput(found) if found == reason),
                "{rows:?}: {error}"
            );
        }
        Ok(())
    }

    /// A request's blocks past those its positions use are not checked: a block ID outside the
    /// cache there, as a framework pads its block table, is accepted.
    #[test]
    fn accepts_any_block_past_the_used_ones() -> Result<(), Error> {
        let device = device()?;
        let limits = limits(4);
        let cache = Cache::new(&device, &limits.cache, 8)?;
        let call = batch(&device, vec![sequence(&[7, 5, 99], 3, 2)])?;
        plan(&call, &limits, &cache)?;
        Ok(())
    }

    /// A call over a whole-history group and a sliding-window group plans each group's history
    /// from its own blocks; a request must name blocks for every group.
    #[test]
    fn plans_every_cache_group() -> Result<(), Error> {
        let device = device()?;
        let mut limits = limits(4);
        limits.cache.groups.push(Group {
            pool: 0,
            layers: 1..2,
            kind: Kind::Paged,
            window: Window::Sliding(8),
        });
        let cache = Cache::new(&device, &limits.cache, 8)?;
        let mut seq = sequence(&[7, 5], 3, 2);
        let missing = batch(&device, vec![seq.clone()])?;
        let error = plan(&missing, &limits, &cache).err();
        assert!(matches!(error, Some(Error::InvalidInput(_))));
        seq.history.groups.push(Slot::Paged(vec![1, 6]));
        let call = batch(&device, vec![seq])?;
        let planned = plan(&call, &limits, &cache)?;
        axes![Segments = 1, Blocks = 64, Kept = 1];
        for (group, ids) in [(0, [7, 5]), (1, [1, 6])] {
            let [_, blocks, _, _] = planned.compact[group].arrays::<Segments, Blocks, Kept>()?;
            assert_eq!(blocks[..2], ids);
        }
        Ok(())
    }

    /// `Last` returns the row of a request's last position, `All` its rows in position order,
    /// `Range` the ones it names and `None` none, with the rows of earlier requests first.
    #[test]
    fn keeps_selected_rows_in_request_order() -> Result<(), Error> {
        let device = device()?;
        let limits = limits(16);
        let cache = Cache::new(&device, &limits.cache, 8)?;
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
        assert_eq!(plan(&call, &limits, &cache)?.kept(), kept);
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
        let cache = Cache::new(&device, &limits.cache, 64)?;
        let other = Cache::new(&device, &self::limits(4).cache, 64)?;
        let short = Limits {
            window: 4,
            ..limits.clone()
        };
        let wide = Limits {
            window: (1 << 24) + 1,
            cache: Spec {
                pools: vec![Pool {
                    block: 1 << 20,
                    bytes: 64,
                }],
                ..limits.cache.clone()
            },
            ..limits.clone()
        };
        let wide_cache = Cache::new(&device, &wide.cache, 64)?;
        let mut two = sequence(&[7], 0, 1);
        two.history.groups.push(Slot::Paged(vec![8]));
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
                "request holds a block list for each cache group",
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
            let error = plan(&call, limits, cache).err().expect(message);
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
        assert!(plan(&empty_call, &limits, &cache)?.kept().is_empty());
        Ok(())
    }

    /// A request that needs what the call does not serve is refused as unsupported, with the
    /// feature's own message, and so is a cache without paged groups or with another kind of group.
    #[test]
    fn refuses_unserved_requests() -> Result<(), Error> {
        let device = device()?;
        let limits = limits(16);
        let cache = Cache::new(&device, &limits.cache, 8)?;
        let plain = || sequence(&[7], 0, 1);
        let hbm = |device: &Device,
                   bytes: usize,
                   shape: Vec<usize>,
                   dtype: Dtype|
         -> Result<Tensor<HbmBuffer>, Error> {
            Tensor::<HbmBuffer>::new(
                HbmBuffer::alloc(device, bytes).map_err(Error::device("batch"))?,
                shape,
                dtype,
            )
        };
        let adapted = batch(
            &device,
            vec![Sequence {
                adapter: Some(Adapter::new(())),
                ..plain()
            }],
        )?;
        let explicit_pos = Batch::new(
            Input::Ids(ids(&device, 1)?),
            Position::Explicit(hbm(&device, 4, vec![1], Dtype::I32)?),
            vec![plain()],
        )?;
        let custom_mask = batch(
            &device,
            vec![Sequence {
                mask: Mask::Custom(hbm(&device, 1, vec![1, 1], Dtype::U8)?),
                ..plain()
            }],
        )?;
        let embedding_override = Batch::new(
            Input::Mixed {
                ids: ids(&device, 1)?,
                overrides: vec![EmbeddingOverride {
                    offset: 0,
                    embeddings: hbm(&device, 32, vec![1, 16], Dtype::Bf16)?,
                }],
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
            let error = plan(&call, &limits, &cache).err().expect(message);
            assert!(
                matches!(&error, Error::Unsupported { reason, .. } if reason == message),
                "{message}: {error}"
            );
        }
        let plain_call = batch(&device, vec![plain()])?;
        for (edit, case) in [
            (
                &(|groups: &mut Vec<Group>| groups[0].kind = Kind::Recurrent)
                    as &dyn Fn(&mut Vec<Group>),
                "a recurrent state",
            ),
            (
                &|groups: &mut Vec<Group>| groups[0].kind = Kind::Cross { length: 4 },
                "an encoder",
            ),
            (&|groups: &mut Vec<Group>| groups.clear(), "no group"),
        ] {
            let mut layered = limits.clone();
            edit(&mut layered.cache.groups);
            let cache = Cache::new(&device, &layered.cache, 8)?;
            let error = plan(&plain_call, &layered, &cache).err().expect("a group");
            assert!(matches!(error, Error::Unsupported { .. }), "{case}");
            assert_eq!(
                error.to_string(),
                "batch: unsupported, a call plans paged cache groups",
                "{case}"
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
            adapters: 2,
            ..limits(16)
        };
        let cache = Cache::new(&device, &limits.cache, 8)?;
        let a1 = Adapter::new(1u32);
        let a2 = Adapter::new(2u32);
        let a3 = Adapter::new(3u32);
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
        let planned = Plan::<u32>::new(&shared, &limits, &cache)?;
        assert_eq!(planned.adapters().unwrap().held(), [&1u32, &2u32]);

        let too_many = batch(&device, vec![with(0, a1.clone()), with(1, a2), with(2, a3)])?;
        let error = Plan::<u32>::new(&too_many, &limits, &cache)
            .err()
            .expect("more adapters than compiled");
        assert!(matches!(error, Error::InvalidInput(_)));
        assert_eq!(error.to_string(), "call holds more adapters than compiled");

        let mismatched = batch(&device, vec![with(0, a1)])?;
        let error = Plan::<()>::new(&mismatched, &limits, &cache)
            .err()
            .expect("adapter for another model");
        assert!(matches!(error, Error::InvalidInput(_)));
        assert_eq!(error.to_string(), "an adapter was loaded for another model");
        Ok(())
    }
}
