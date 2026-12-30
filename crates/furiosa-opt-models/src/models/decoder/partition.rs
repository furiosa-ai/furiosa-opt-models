//! Partition the ordered sequences in a decoder step into call ranges.

use super::{Sequence, Spec, cache};
use crate::Error;
use std::collections::HashSet;
use std::ops::Range;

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

fn invalid(reason: &str) -> Error {
    Error::InvalidInput(reason.into())
}

impl Spec {
    /// Partition the sequences in this step into flat row ranges within this model's row and
    /// prompt-slot limits, using its cache geometry.
    ///
    /// A call separates sequences whenever one reads or writes a physical cache block another
    /// writes, including partially cached blocks. Shared committed prefixes remain in one call.
    /// The ranges preserve input order; callers build each call's sequences from their rows.
    /// The framework must order a prefix writer before a reader that needs its new history.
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
        for sequence in sequences {
            count = count
                .checked_add(sequence.len.get())
                .ok_or_else(|| invalid("step row count overflows usize"))?;
            let end = sequence
                .past
                .checked_add(sequence.len.get())
                .ok_or_else(|| invalid("sequence position overflows usize"))?;
            if sequence.cache.len() != blocks.len() {
                return Err(invalid("sequence holds a table for each cache spec"));
            }
            for (table, &block) in sequence.cache.iter().zip(&blocks) {
                match table {
                    cache::Table::Paged(ids) if ids.len() >= end.div_ceil(block) => {}
                    _ => {
                        return Err(invalid(
                            "sequence has fewer paged blocks than its positions need",
                        ));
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
                let added = accesses(sequence, offset, len);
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
        assert_eq!(
            spec(4, Some(0), &[]).partition(&sequences).unwrap(),
            [0..1, 1..2, 2..3, 3..4, 4..5, 5..6, 6..7]
        );
        let prompts = [sequence(2, 0, &[]), sequence(2, 0, &[])];
        assert_eq!(
            spec(8, Some(1), &[]).partition(&prompts).unwrap(),
            [0..2, 2..4]
        );
        assert!(spec(0, None, &[]).partition(&prompts).is_err());
        assert!(spec(0, None, &[]).partition(&[]).unwrap().is_empty());
    }

    #[test]
    fn separates_fresh_shared_prefixes_but_keeps_committed_ones() {
        let fresh = [sequence(4, 0, &[&[0]]), sequence(1, 4, &[&[0, 1]])];
        assert_eq!(
            spec(8, None, &[paged(4)]).partition(&fresh).unwrap(),
            [0..4, 4..5]
        );
        let reversed = [fresh[1].clone(), fresh[0].clone()];
        assert_eq!(
            spec(8, None, &[paged(4)]).partition(&reversed).unwrap(),
            [0..1, 1..5]
        );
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
        assert!(spec(8, None, &[paged(4)]).partition(&groups).is_err());
        assert!(spec(8, None, &[paged(1)]).partition(&partial).is_err());
    }
}
