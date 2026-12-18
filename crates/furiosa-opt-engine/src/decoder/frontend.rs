//! Frontend-neutral framing and row planning shared by decoder adapters.

use super::{CacheSpec, HbmTensor, Keep, Request, Rows};
use furiosa_opt_models::tensor::memory::Dtype;
use std::collections::HashSet;
use std::io;
use std::ops::Range;

/// Invalid frontend batch framing or token IDs supplied to a decoder adapter.
#[derive(Debug, thiserror::Error)]
pub enum PlanningError {
    #[error("frontend token batch has invalid framing")]
    Framing {
        token_count: usize,
        scheduled: i64,
        lengths: Vec<i64>,
        totals: Vec<i64>,
    },
    #[error("token ID {token_id} cannot be checked because the model vocabulary is unavailable")]
    MissingVocabulary { token_id: i64 },
    #[error("token ID {token_id} lies outside the vocabulary of {vocabulary} tokens")]
    Vocabulary { token_id: i64, vocabulary: usize },
    #[error("token ID {token_id} does not fit the decoder's I32 operand")]
    TokenIdOverflow { token_id: i64 },
    #[error("decoder row limit must be positive")]
    ZeroRowLimit,
    #[error("scheduled rows are invalid: {0}")]
    ScheduledRows(&'static str),
}

/// Which rows a frontend adapter needs from each scheduled sequence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowSelection {
    /// Keep the final scheduled row of each sequence chunk.
    ChunkFinal,
    /// Keep every scheduled row, as required for pooling or prompt scores.
    All,
}

/// One scheduled token row's sequence position and address in shared token-source buffers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScheduledRow {
    pub sequence_index: usize,
    pub position: usize,
    pub last_in_sequence_chunk: bool,
    pub source_index: usize,
    pub source_row: usize,
}

/// One contiguous decoder request planned from a sequence's scheduled input rows.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlannedRequest {
    pub sequence_index: usize,
    pub cached: usize,
    pub source_index: usize,
    pub source_rows: Range<usize>,
    pub keep: Keep,
}

/// One call's grouped requests and selected input-row indexes.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ScheduledCall {
    pub requests: Vec<PlannedRequest>,
    pub kept_rows: Vec<usize>,
}

/// One model-limited slice and its local request plan.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScheduledChunk {
    pub input_rows: Range<usize>,
    pub call: ScheduledCall,
}

/// One scheduled sequence's physical cache blocks and adapter slot.
pub struct ScheduledSequence {
    pub cache_blocks: Vec<Vec<u32>>,
    pub adapter_index: Option<usize>,
}

#[derive(Default)]
struct CacheAccesses {
    read: HashSet<(usize, u32)>,
    written: HashSet<(usize, u32)>,
}

#[derive(Clone, Copy)]
struct CacheLayout<'a> {
    sequences: &'a [&'a [Vec<u32>]],
    block_sizes: &'a [usize],
}

impl CacheLayout<'_> {
    fn accesses(&self, rows: &[ScheduledRow]) -> Result<CacheAccesses, PlanningError> {
        let blocks =
            self.sequences
                .get(rows[0].sequence_index)
                .ok_or(PlanningError::ScheduledRows(
                    "sequence cache table is missing",
                ))?;
        if blocks.len() != self.block_sizes.len() {
            return Err(PlanningError::ScheduledRows(
                "cache group geometry is invalid",
            ));
        }
        let cached = rows[0].position;
        let end = rows
            .last()
            .unwrap()
            .position
            .checked_add(1)
            .ok_or(PlanningError::ScheduledRows("sequence position overflows"))?;
        let mut access = CacheAccesses::default();
        for (group, (ids, &block)) in blocks.iter().zip(self.block_sizes).enumerate() {
            if ids.len() < end.div_ceil(block) {
                return Err(PlanningError::ScheduledRows(
                    "sequence cache table is too short",
                ));
            }
            access
                .read
                .extend(ids[..cached.div_ceil(block)].iter().map(|&id| (group, id)));
            access.written.extend(
                ids[cached / block..end.div_ceil(block)]
                    .iter()
                    .map(|&id| (group, id)),
            );
        }
        Ok(access)
    }
}

impl CacheAccesses {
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

/// Validate a frontend's flat token count and sequence framing before execution.
pub fn validate_framing(
    token_count: usize,
    lengths: &[i64],
    totals: &[i64],
) -> Result<(), PlanningError> {
    let scheduled = lengths
        .iter()
        .fold(0_i64, |sum, &length| sum.saturating_add(length));
    let invalid = || PlanningError::Framing {
        token_count,
        scheduled,
        lengths: lengths.to_vec(),
        totals: totals.to_vec(),
    };
    if lengths.len() != totals.len()
        || lengths.iter().any(|&length| length < 1)
        || totals
            .iter()
            .zip(lengths)
            .any(|(&total, &length)| total < length)
    {
        return Err(invalid());
    }
    let scheduled = lengths.iter().try_fold(0_usize, |sum, &length| {
        sum.checked_add(usize::try_from(length).ok()?)
    });
    if scheduled != Some(token_count)
        || totals
            .iter()
            .zip(lengths)
            .any(|(&total, &length)| usize::try_from(total - length).is_err())
    {
        return Err(invalid());
    }
    Ok(())
}

impl ScheduledCall {
    /// Check device token sources and turn a planned call into decoder requests.
    pub fn materialize(
        &self,
        sequences: &[ScheduledSequence],
        sources: &[Option<HbmTensor>],
    ) -> io::Result<Vec<Request>> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        self.requests
            .iter()
            .map(|planned| {
                let sequence = sequences
                    .get(planned.sequence_index)
                    .ok_or_else(|| invalid("scheduled sequence index is out of range"))?;
                let source = sources
                    .get(planned.source_index)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| invalid("request token source index is out of range"))?;
                if source.dtype != Dtype::I32 || source.shape.len() != 1 {
                    return Err(invalid("token sources are one-dimensional I32 IDs"));
                }
                if planned.source_rows.start > planned.source_rows.end
                    || planned.source_rows.end > source.shape[0]
                {
                    return Err(invalid("request token range is out of bounds"));
                }
                Ok(Request {
                    rows: sequence.cache_blocks.clone(),
                    cached: planned.cached,
                    tokens: Rows::new(&source.buffer, planned.source_rows.clone())?,
                    keep: planned.keep,
                    adapter: sequence.adapter_index,
                    positions: None,
                    mask: None,
                    overrides: Vec::new(),
                })
            })
            .collect()
    }

    /// Group adjacent source rows by sequence and apply the selected output-row policy.
    fn plan(rows: &[ScheduledRow], selection: RowSelection) -> Self {
        let mut requests = Vec::new();
        let mut start = 0;
        while start < rows.len() {
            let sequence_index = rows[start].sequence_index;
            let mut sequence_end = start + 1;
            while sequence_end < rows.len() && rows[sequence_end].sequence_index == sequence_index {
                sequence_end += 1;
            }
            let last_in_sequence_chunk = rows[sequence_end - 1].last_in_sequence_chunk;
            let mut segment_start = start;
            while segment_start < sequence_end {
                let source_index = rows[segment_start].source_index;
                let source_row = rows[segment_start].source_row;
                let mut segment_end = segment_start + 1;
                while segment_end < sequence_end
                    && rows[segment_end].source_index == source_index
                    && rows[segment_end].source_row == source_row + (segment_end - segment_start)
                {
                    segment_end += 1;
                }
                let source_end = source_row + (segment_end - segment_start);
                let keep = match selection {
                    RowSelection::All => Keep::All,
                    RowSelection::ChunkFinal
                        if last_in_sequence_chunk && segment_end == sequence_end =>
                    {
                        Keep::Last
                    }
                    RowSelection::ChunkFinal => Keep::None,
                };
                requests.push(PlannedRequest {
                    sequence_index,
                    cached: rows[segment_start].position,
                    source_index,
                    source_rows: source_row..source_end,
                    keep,
                });
                segment_start = segment_end;
            }
            start = sequence_end;
        }
        let kept_rows = rows
            .iter()
            .enumerate()
            .filter_map(|(index, row)| {
                (selection == RowSelection::All || row.last_in_sequence_chunk).then_some(index)
            })
            .collect();
        Self {
            requests,
            kept_rows,
        }
    }

    /// Partition a frontend batch by decoder rows and prompt slots, then plan each slice.
    pub fn partition(
        rows: &[ScheduledRow],
        selection: RowSelection,
        row_limit: usize,
        prompt_slots: Option<usize>,
    ) -> Result<Vec<ScheduledChunk>, PlanningError> {
        Self::partition_on(rows, selection, row_limit, prompt_slots, None)
    }

    /// Partition scheduled cache-backed rows without treating another request's fresh blocks as
    /// committed history in the same launch. Preserve request order across dependent calls.
    ///
    /// `sequences` holds each sequence's physical block lists, one per cache group. The cache
    /// specification supplies each group's block size. Shared blocks are conservatively separated
    /// whenever one request writes a block another reads or writes, including partial blocks.
    pub fn partition_cached(
        rows: &[ScheduledRow],
        selection: RowSelection,
        row_limit: usize,
        prompt_slots: Option<usize>,
        sequences: &[&[Vec<u32>]],
        cache: &CacheSpec,
    ) -> Result<Vec<ScheduledChunk>, PlanningError> {
        let block_sizes = cache
            .groups
            .iter()
            .map(|group| {
                cache
                    .pools
                    .get(group.pool)
                    .map(|pool| pool.block)
                    .filter(|&block| block > 0)
                    .ok_or(PlanningError::ScheduledRows(
                        "cache group geometry is invalid",
                    ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::partition_on(
            rows,
            selection,
            row_limit,
            prompt_slots,
            Some(CacheLayout {
                sequences,
                block_sizes: &block_sizes,
            }),
        )
    }

    fn partition_on(
        rows: &[ScheduledRow],
        selection: RowSelection,
        row_limit: usize,
        prompt_slots: Option<usize>,
        cache: Option<CacheLayout<'_>>,
    ) -> Result<Vec<ScheduledChunk>, PlanningError> {
        validate_scheduled_rows(rows)?;
        if row_limit == 0 {
            return if rows.is_empty() {
                Ok(Vec::new())
            } else {
                Err(PlanningError::ZeroRowLimit)
            };
        }
        let mut chunks = Vec::new();
        let mut start = 0;
        while start < rows.len() {
            let limit = start.saturating_add(row_limit).min(rows.len());
            let mut end = start;
            let mut used_slots = 0;
            let mut access = CacheAccesses::default();
            while end < limit {
                let sequence_index = rows[end].sequence_index;
                let run_end = rows[end..limit]
                    .iter()
                    .position(|row| row.sequence_index != sequence_index)
                    .map_or(limit, |offset| end + offset);
                let run_len = run_end - end;
                if run_len > 1 && prompt_slots.is_some_and(|slots| used_slots == slots) {
                    if end == start {
                        // A zero prompt-slot budget still has to consume one row to make progress.
                        end += 1;
                    }
                    break;
                }
                let added = cache
                    .map(|cache| cache.accesses(&rows[end..run_end]))
                    .transpose()?;
                if let Some(added) = added {
                    if end > start && access.conflicts(&added) {
                        break;
                    }
                    access.extend(added);
                }
                if run_len > 1 {
                    used_slots += 1;
                }
                end = run_end;
            }
            let range = start..end;
            chunks.push(ScheduledChunk {
                call: Self::plan(&rows[range.clone()], selection),
                input_rows: range,
            });
            start = end;
        }
        Ok(chunks)
    }
}

/// Validate frontend row descriptors before the planner partitions them into device calls.
fn validate_scheduled_rows(rows: &[ScheduledRow]) -> Result<(), PlanningError> {
    let mut sequences = HashSet::new();
    let mut start = 0;
    while start < rows.len() {
        let sequence_index = rows[start].sequence_index;
        if !sequences.insert(sequence_index) {
            return Err(PlanningError::ScheduledRows(
                "a sequence must occupy one contiguous row run",
            ));
        }
        let mut end = start + 1;
        while end < rows.len() && rows[end].sequence_index == sequence_index {
            if rows[end - 1].last_in_sequence_chunk {
                return Err(PlanningError::ScheduledRows(
                    "only the final row in a sequence chunk may set this marker",
                ));
            }
            if rows[end - 1].source_row.checked_add(1).is_none() {
                return Err(PlanningError::ScheduledRows(
                    "token-source row range overflows the address space",
                ));
            }
            let expected =
                rows[end - 1]
                    .position
                    .checked_add(1)
                    .ok_or(PlanningError::ScheduledRows(
                        "sequence positions overflow the address space",
                    ))?;
            if rows[end].position != expected {
                return Err(PlanningError::ScheduledRows(
                    "positions must be contiguous within a sequence",
                ));
            }
            end += 1;
        }
        if rows[end - 1].source_row.checked_add(1).is_none() {
            return Err(PlanningError::ScheduledRows(
                "token-source row range overflows the address space",
            ));
        }
        start = end;
    }
    Ok(())
}

/// Refuse token IDs outside the selected vocabulary before adapters cast them to I32.
pub fn admit_token_ids(ids: &[i64], vocabulary: Option<usize>) -> Result<(), PlanningError> {
    let Some(vocabulary) = vocabulary else {
        return ids.first().map_or(Ok(()), |&token_id| {
            Err(PlanningError::MissingVocabulary { token_id })
        });
    };
    if let Some(&token_id) = ids.iter().find(|&&token_id| {
        token_id < 0 || usize::try_from(token_id).map_or(true, |id| id >= vocabulary)
    }) {
        return Err(PlanningError::Vocabulary {
            token_id,
            vocabulary,
        });
    }
    if let Some(&token_id) = ids
        .iter()
        .find(|&&token_id| i32::try_from(token_id).is_err())
    {
        return Err(PlanningError::TokenIdOverflow { token_id });
    }
    Ok(())
}

/// Validate token IDs and produce the decoder's signed-I32 host operand.
pub fn token_operand(ids: &[i64], vocabulary: Option<usize>) -> Result<Vec<i32>, PlanningError> {
    admit_token_ids(ids, vocabulary)?;
    ids.iter()
        .map(|&token_id| {
            i32::try_from(token_id).map_err(|_| PlanningError::TokenIdOverflow { token_id })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_cache_group(block: usize) -> CacheSpec {
        CacheSpec {
            pools: vec![super::super::Pool {
                block,
                bytes: block * 2,
            }],
            groups: vec![super::super::Group {
                pool: 0,
                layers: 0..1,
                kind: super::super::Kind::Paged { window: None },
            }],
        }
    }

    fn row(
        sequence: usize,
        position: usize,
        last: bool,
        source: usize,
        offset: usize,
    ) -> ScheduledRow {
        ScheduledRow {
            sequence_index: sequence,
            position,
            last_in_sequence_chunk: last,
            source_index: source,
            source_row: offset,
        }
    }

    #[test]
    fn validates_sequence_framing() {
        assert!(validate_framing(0, &[], &[]).is_ok());
        assert!(validate_framing(3, &[2, 1], &[7, 1]).is_ok());
        for (count, lengths, totals) in [
            (1, vec![], vec![]),
            (1, vec![2], vec![2]),
            (1, vec![0], vec![0]),
            (1, vec![1], vec![0]),
            (1, vec![1, 1], vec![1]),
        ] {
            assert!(validate_framing(count, &lengths, &totals).is_err());
        }
    }

    #[test]
    fn groups_sequence_rows_and_preserves_output_mapping() {
        let rows = [
            row(0, 5, false, 0, 5),
            row(0, 6, true, 0, 6),
            row(1, 0, false, 0, 0),
        ];
        let chunks = ScheduledCall::partition(&rows, RowSelection::ChunkFinal, 8, None).unwrap();
        let call = &chunks[0].call;
        assert_eq!(call.requests.len(), 2);
        assert_eq!(call.requests[0].source_rows, 5..7);
        assert_eq!(call.requests[0].cached, 5);
        assert_eq!(call.requests[0].keep, Keep::Last);
        assert_eq!(call.requests[1].keep, Keep::None);
        assert_eq!(call.kept_rows, [1]);
        let all = ScheduledCall::partition(&rows, RowSelection::All, 8, None).unwrap();
        assert_eq!(all[0].call.kept_rows, [0, 1, 2]);
        assert!(
            all[0]
                .call
                .requests
                .iter()
                .all(|request| request.keep == Keep::All)
        );
    }

    #[test]
    fn preserves_source_boundaries_within_one_sequence() {
        let rows = [row(0, 4, false, 2, 11), row(0, 5, true, 4, 3)];
        let chunks = ScheduledCall::partition(&rows, RowSelection::ChunkFinal, 8, None).unwrap();
        let call = &chunks[0].call;
        assert_eq!(chunks[0].input_rows, 0..2);
        assert_eq!(call.requests.len(), 2);
        assert_eq!(call.requests[0].source_index, 2);
        assert_eq!(call.requests[0].source_rows, 11..12);
        assert_eq!(call.requests[1].source_index, 4);
        assert_eq!(call.requests[1].source_rows, 3..4);
        assert_eq!(call.kept_rows, [1]);
    }

    #[test]
    fn separates_fresh_shared_prefixes_and_keeps_committed_readers_batched() {
        // Reset/cleared-cache scoring: one full prompt writes the prefix the other three reuse.
        let spans = [(0, 128), (112, 16), (112, 18), (112, 17)];
        let rows = spans
            .iter()
            .enumerate()
            .flat_map(|(sequence, &(cached, count))| {
                (0..count).map(move |offset| {
                    row(sequence, cached + offset, offset + 1 == count, 0, offset)
                })
            })
            .collect::<Vec<_>>();
        let shared = (142..149).collect::<Vec<_>>();
        let tables = [
            vec![(142..150).collect()],
            vec![[shared.clone(), vec![150]].concat()],
            vec![[shared.clone(), vec![151, 152]].concat()],
            vec![[shared, vec![153, 154]].concat()],
        ];
        let sequences = tables.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let partition = |rows: &[ScheduledRow]| {
            ScheduledCall::partition_cached(
                rows,
                RowSelection::ChunkFinal,
                512,
                Some(4),
                &sequences,
                &one_cache_group(16),
            )
            .unwrap()
        };
        let chunks = partition(&rows);
        assert_eq!(
            chunks
                .iter()
                .map(|chunk| chunk.input_rows.clone())
                .collect::<Vec<_>>(),
            [0..128, 128..179]
        );
        assert_eq!(
            chunks
                .iter()
                .flat_map(|chunk| chunk
                    .call
                    .kept_rows
                    .iter()
                    .map(|row| chunk.input_rows.start + *row))
                .collect::<Vec<_>>(),
            [127, 143, 161, 178]
        );
        assert_eq!(
            chunks[1]
                .call
                .requests
                .iter()
                .map(|request| request.cached)
                .collect::<Vec<_>>(),
            [112, 112, 112]
        );
        let readers = partition(&rows[128..]);
        assert_eq!(readers.len(), 1);

        // A reader must also finish before a later request overwrites its committed prefix.
        let reversed = rows[128..144]
            .iter()
            .chain(&rows[..128])
            .copied()
            .collect::<Vec<_>>();
        let reversed = partition(&reversed);
        assert_eq!(
            reversed
                .iter()
                .map(|chunk| chunk.input_rows.clone())
                .collect::<Vec<_>>(),
            [0..16, 16..144]
        );
    }

    #[test]
    fn separates_shared_writers_but_batches_distinct_blocks() {
        let rows = [row(0, 0, true, 0, 0), row(1, 0, true, 0, 1)];
        let shared = [vec![vec![7]], vec![vec![7]]];
        let distinct = [vec![vec![7]], vec![vec![8]]];
        for (tables, expected) in [(&shared, vec![0..1, 1..2]), (&distinct, vec![0..2])] {
            let sequences = tables.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let chunks = ScheduledCall::partition_cached(
                &rows,
                RowSelection::ChunkFinal,
                8,
                None,
                &sequences,
                &one_cache_group(16),
            )
            .unwrap();
            assert_eq!(
                chunks
                    .iter()
                    .map(|chunk| chunk.input_rows.clone())
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn refuses_invalid_cache_group_geometry_before_planning() {
        for cache in [
            CacheSpec {
                groups: vec![super::super::Group {
                    pool: 1,
                    layers: 0..1,
                    kind: super::super::Kind::Paged { window: None },
                }],
                ..one_cache_group(16)
            },
            one_cache_group(0),
        ] {
            assert!(matches!(
                ScheduledCall::partition_cached(&[], RowSelection::All, 8, None, &[], &cache),
                Err(PlanningError::ScheduledRows(
                    "cache group geometry is invalid"
                ))
            ));
        }
    }

    #[test]
    fn refuses_invalid_scheduled_rows() {
        for rows in [
            vec![row(0, 0, false, 0, 0), row(0, 2, false, 0, 2)],
            vec![row(0, usize::MAX, false, 0, 0), row(0, 0, false, 0, 0)],
            vec![
                row(0, 0, false, 0, 0),
                row(1, 0, false, 0, 0),
                row(0, 1, false, 0, 1),
            ],
            vec![row(0, 0, true, 0, 0), row(0, 1, false, 0, 1)],
        ] {
            assert!(matches!(
                ScheduledCall::partition(&rows, RowSelection::ChunkFinal, 8, None),
                Err(PlanningError::ScheduledRows(_))
            ));
        }
    }

    #[test]
    fn partitions_by_row_and_prompt_limits() {
        let rows: Vec<_> = (0..3)
            .flat_map(|sequence| [row(sequence, 0, false, 0, 0), row(sequence, 1, true, 0, 1)])
            .collect();
        let prompts =
            ScheduledCall::partition(&rows, RowSelection::ChunkFinal, 8, Some(1)).unwrap();
        assert_eq!(
            prompts
                .iter()
                .map(|chunk| chunk.input_rows.clone())
                .collect::<Vec<_>>(),
            [0..2, 2..4, 4..6]
        );
        assert!(prompts.iter().all(|chunk| chunk.call.kept_rows == [1]));
        let chunks = ScheduledCall::partition(&rows, RowSelection::ChunkFinal, 3, None).unwrap();
        assert_eq!(
            chunks
                .iter()
                .map(|chunk| chunk.input_rows.clone())
                .collect::<Vec<_>>(),
            [0..3, 3..6]
        );
        assert_eq!(chunks[0].call.kept_rows, [1]);
        assert_eq!(chunks[1].call.kept_rows, [0, 2]);
        // The split sequence resumes its position and source offset in the next call.
        assert_eq!(chunks[1].call.requests[0].cached, 1);
        assert_eq!(chunks[1].call.requests[0].source_rows, 1..2);
    }

    #[test]
    fn zero_prompt_slots_makes_forward_progress() {
        let rows = [
            row(0, 0, false, 0, 0),
            row(0, 1, false, 0, 1),
            row(0, 2, true, 0, 2),
        ];
        let chunks = ScheduledCall::partition(&rows, RowSelection::ChunkFinal, 8, Some(0)).unwrap();
        assert_eq!(
            chunks
                .iter()
                .map(|chunk| chunk.input_rows.clone())
                .collect::<Vec<_>>(),
            [0..1, 1..2, 2..3]
        );
    }

    #[test]
    fn validates_vocabulary_and_i32_bounds() {
        assert_eq!(token_operand(&[0, 31], Some(32)).unwrap(), [0, 31]);
        for token_id in [-1, 32] {
            assert!(matches!(
                admit_token_ids(&[token_id], Some(32)),
                Err(PlanningError::Vocabulary { .. })
            ));
        }
        assert!(matches!(
            admit_token_ids(&[0], None),
            Err(PlanningError::MissingVocabulary { .. })
        ));
        let overflowing = i64::from(i32::MAX) + 1;
        assert!(matches!(
            token_operand(
                &[overflowing],
                usize::try_from(overflowing).ok().map(|id| id + 1)
            ),
            Err(PlanningError::TokenIdOverflow { .. })
        ));
    }
}
