//! Framework-neutral framing and row planning shared by decoder adapters.

use super::Keep;
use std::collections::HashSet;
use std::ops::Range;

/// Invalid framework batch framing or token IDs supplied to a decoder adapter.
#[derive(Debug, thiserror::Error)]
pub enum PlanningError {
    #[error("framework token batch has invalid framing")]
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

/// Which rows a framework adapter needs from each scheduled sequence.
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

/// Validate a framework's flat token count and sequence framing before execution.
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

    /// Partition a framework batch by decoder rows and prompt slots, then plan each slice.
    pub fn partition(
        rows: &[ScheduledRow],
        selection: RowSelection,
        row_limit: usize,
        prompt_slots: Option<usize>,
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

/// Validate framework row descriptors before the planner partitions them into device calls.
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
