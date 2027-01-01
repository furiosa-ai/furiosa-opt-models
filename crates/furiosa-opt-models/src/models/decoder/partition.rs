//! Partition the ordered sequences in a decoder step into call ranges.

use super::{Sequence, Spec, cache};
use crate::Error;
use std::collections::HashSet;
use std::ops::Range;

#[derive(Clone, Copy, Hash, Eq, PartialEq)]
struct CacheBlock {
    group: usize,
    id: u32,
}

#[derive(Default)]
struct Accesses {
    read: HashSet<CacheBlock>,
    written: HashSet<CacheBlock>,
}

impl Spec {
    /// Partition the sequences in this step into flat row ranges within this model's row and
    /// prompt-slot limits, using its cache geometry.
    ///
    /// A call separates sequences whenever one reads or writes a physical cache block another
    /// writes, including partially cached blocks. Shared committed prefixes remain in one call.
    /// The ranges preserve framework order; this method separates physical accesses but does not
    /// reorder requests to infer scheduling dependencies. In these step-level inputs, `past` is
    /// the prefix already committed before the step, so readers depend only on that cache data.
    ///
    /// For a block size of four, two sequences at `past=4` with tables `[0, 1]` and `[0, 2]` can
    /// share a call: they both read committed block zero and write different blocks.
    pub fn partition(&self, sequences: &[Sequence]) -> Result<Vec<Range<usize>>, Error> {
        let (rows, prompt_slots, cache) = (self.rows, self.prompt_slots, &self.cache);
        if sequences.is_empty() {
            return Ok(Vec::new());
        }
        if rows == 0 {
            return Err(invalid("decoder row limit must be positive"));
        }
        let blocks = cache
            .iter()
            .map(|spec| match spec {
                cache::Spec::Paged { block_size, .. } if *block_size > 0 => Ok(*block_size),
                _ => Err(invalid(
                    "call partitioning requires nonempty paged cache blocks",
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut count = 0_usize;
        for (sequence_index, sequence) in sequences.iter().enumerate() {
            count = count
                .checked_add(sequence.len.get())
                .ok_or_else(|| invalid("step row count overflows usize"))?;
            let end = sequence
                .past
                .checked_add(sequence.len.get())
                .ok_or_else(|| invalid("sequence position overflows usize"))?;
            if sequence.cache.len() != blocks.len() {
                return Err(invalid(format!(
                    "sequence {sequence_index} has {} cache tables; expected {}",
                    sequence.cache.len(),
                    blocks.len()
                )));
            }
            for (group, (table, &block)) in sequence.cache.iter().zip(&blocks).enumerate() {
                let needed = end.div_ceil(block);
                match table {
                    cache::Table::Paged(ids) if ids.len() >= needed => {}
                    cache::Table::Paged(ids) => {
                        return Err(invalid(format!(
                            "sequence {sequence_index} cache {group} has {} blocks; needs {needed}",
                            ids.len()
                        )));
                    }
                    _ => {
                        return Err(invalid(format!(
                            "sequence {sequence_index} cache {group} is not paged"
                        )));
                    }
                }
            }
        }
        let accesses = |sequence: &Sequence, offset: usize, len: usize| {
            let mut access = Accesses::default();
            let past = sequence.past + offset;
            let end = past + len;
            for (group, (table, &block)) in sequence.cache.iter().zip(&blocks).enumerate() {
                let cache::Table::Paged(ids) = table else {
                    unreachable!("sequence cache tables were checked above")
                };
                access.read.extend(
                    ids[..past.div_ceil(block)]
                        .iter()
                        .map(|&id| CacheBlock { group, id }),
                );
                access.written.extend(
                    ids[past / block..end.div_ceil(block)]
                        .iter()
                        .map(|&id| CacheBlock { group, id }),
                );
            }
            access
        };
        let mut calls = Vec::new();
        let mut sequence_index = 0;
        let mut offset = 0;
        let mut start = 0;
        while start < count {
            let mut end = start;
            let mut prompts = 0;
            let mut access = Accesses::default();
            while end - start < rows && sequence_index < sequences.len() {
                let sequence = &sequences[sequence_index];
                let mut len = (sequence.len.get() - offset).min(rows - (end - start));
                if len > 1 && prompt_slots.is_some_and(|slots| prompts == slots) {
                    if end > start {
                        break;
                    }
                    // A zero prompt budget still permits one-row work items.
                    len = 1;
                }
                // Calls containing only this sequence cannot conflict. Avoid rebuilding its full
                // committed-prefix read set when it fills the call or continues in the next call.
                let only_sequence = end == start
                    && (len == rows
                        || offset + len < sequence.len.get()
                        || sequence_index + 1 == sequences.len());
                let added = if only_sequence {
                    Accesses::default()
                } else {
                    accesses(sequence, offset, len)
                };
                if end > start && access.conflicts(&added) {
                    break;
                }
                access.extend(added);
                prompts += usize::from(len > 1);
                end += len;
                offset += len;
                if offset == sequence.len.get() {
                    sequence_index += 1;
                    offset = 0;
                } else {
                    break;
                }
            }
            calls.push(start..end);
            start = end;
        }
        Ok(calls)
    }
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

fn invalid(reason: impl Into<String>) -> Error {
    Error::InvalidInput(reason.into())
}

#[cfg(test)]
mod tests {
    use super::super::{Keep, Mask, Position};
    use super::*;
    use std::num::NonZeroUsize;

    fn spec(rows: usize, prompt_slots: Option<usize>, cache: &[cache::Spec]) -> Spec {
        Spec {
            architecture: "",
            size: "",
            precision: crate::Dtype::Bf16,
            kv_cache: crate::Dtype::Bf16,
            chips: 1,
            window: 64,
            rows,
            prompt_slots,
            cache: cache.to_vec(),
            adapters: None,
            num_labels: None,
        }
    }

    fn sequence(len: usize, past: usize, tables: &[&[u32]]) -> Sequence {
        Sequence {
            len: NonZeroUsize::new(len).unwrap(),
            past,
            cache: tables
                .iter()
                .map(|ids| cache::Table::Paged(ids.to_vec()))
                .collect(),
            position: Position::Sequential,
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter: None,
        }
    }

    fn paged(block_size: usize) -> cache::Spec {
        cache::Spec::Paged {
            layers: vec![0],
            block_size,
            block_bytes: 64,
            window: cache::Window::Full,
        }
    }

    #[test]
    fn respects_rows_and_prompt_slots() {
        let sequences = [sequence(5, 2, &[]), sequence(2, 0, &[])];
        assert_eq!(
            spec(4, None, &[]).partition(&sequences).unwrap(),
            [0..4, 4..7]
        );
        let long = [sequence(9, 0, &[&[0, 1, 2]])];
        assert_eq!(
            spec(4, None, &[paged(4)]).partition(&long).unwrap(),
            [0..4, 4..8, 8..9]
        );
        assert_eq!(
            spec(4, Some(0), &[]).partition(&sequences).unwrap(),
            [0..1, 1..2, 2..3, 3..4, 4..5, 5..6, 6..7]
        );
        let prompts = [sequence(2, 0, &[]), sequence(2, 0, &[])];
        assert_eq!(
            spec(8, Some(1), &[]).partition(&prompts).unwrap(),
            [0..2, 2..4]
        );
        assert!(matches!(
            spec(0, None, &[]).partition(&prompts),
            Err(Error::InvalidInput(_))
        ));
        assert!(spec(0, None, &[]).partition(&[]).unwrap().is_empty());
    }

    #[test]
    fn splits_a_long_prefill_from_a_conflicting_peer() {
        let sequences = [sequence(9, 0, &[&[0, 1, 2]]), sequence(1, 0, &[&[2]])];
        assert_eq!(
            spec(4, None, &[paged(4)]).partition(&sequences).unwrap(),
            [0..4, 4..8, 8..9, 9..10]
        );
    }

    #[test]
    fn refuses_overflowing_row_counts_and_positions() {
        let rows = [sequence(usize::MAX, 0, &[]), sequence(1, 0, &[])];
        assert!(matches!(
            spec(1, None, &[]).partition(&rows),
            Err(Error::InvalidInput(_))
        ));
        let positions = [sequence(1, usize::MAX, &[])];
        assert!(matches!(
            spec(1, None, &[]).partition(&positions),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn separates_conflicting_page_accesses_and_keeps_committed_prefixes() {
        // Raw alias case: a write and a read of the same page cannot share a launch. The
        // partitioner serializes the rows in the order the framework supplied them.
        let alias = [sequence(4, 0, &[&[0]]), sequence(1, 4, &[&[0, 1]])];
        assert_eq!(
            spec(8, None, &[paged(4)]).partition(&alias).unwrap(),
            [0..4, 4..5]
        );
        let reversed = [alias[1].clone(), alias[0].clone()];
        assert_eq!(
            spec(8, None, &[paged(4)]).partition(&reversed).unwrap(),
            [0..1, 1..5]
        );
        // Real shared-prefix state: both requests have block zero committed and write distinct
        // pages, so they need neither serialization nor reordering.
        let committed = [sequence(1, 4, &[&[0, 1]]), sequence(1, 4, &[&[0, 2]])];
        assert_eq!(
            spec(8, None, &[paged(4)]).partition(&committed).unwrap(),
            [0..2]
        );
    }

    #[test]
    fn mixes_decode_rows_with_the_available_prompt_slots() {
        let mut sequences = vec![sequence(1, 7, &[])];
        sequences.extend((0..15).map(|_| sequence(16, 0, &[])));
        assert_eq!(
            spec(144, Some(8), &[]).partition(&sequences).unwrap(),
            [0..129, 129..241]
        );
    }

    #[test]
    fn separates_partial_and_later_cache_group_conflicts() {
        let partial = [sequence(1, 1, &[&[0]]), sequence(1, 2, &[&[0]])];
        assert_eq!(
            spec(8, None, &[paged(4)]).partition(&partial).unwrap(),
            [0..1, 1..2]
        );
        let groups = [sequence(1, 0, &[&[0], &[2]]), sequence(1, 0, &[&[1], &[2]])];
        assert_eq!(
            spec(8, None, &[paged(4), paged(4)])
                .partition(&groups)
                .unwrap(),
            [0..1, 1..2]
        );
        assert!(matches!(
            spec(8, None, &[paged(4)]).partition(&groups),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            spec(8, None, &[paged(1)]).partition(&partial),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn identifies_the_short_cache_table() {
        let sequences = [
            sequence(1, 0, &[&[0], &[0]]),
            sequence(1, 0, &[&[1], &[]]),
        ];
        assert!(matches!(
            spec(8, None, &[paged(4), paged(4)]).partition(&sequences),
            Err(Error::InvalidInput(reason))
                if reason == "sequence 1 cache 1 has 0 blocks; needs 1"
        ));
    }
}
