//! Flat batches: the rules a call's operands keep whatever decoder runs them, checked once where a
//! batch is built.

use super::super::{Batch, Input, Keep, Mask, Position, Sequence, cache::Table};
use crate::Error;
use crate::tensor::{Dtype, Tensor};
use furiosa_opt_std::prelude::*;
use std::ops::Range;

impl Batch {
    /// Pairs `input` and `position` with the `sequences` whose appended tokens they hold in turn;
    /// refuses an empty call, and an operand or range that does not fit the sequences' lengths.
    pub fn new(input: Input, position: Position, sequences: Vec<Sequence>) -> Result<Self, Error> {
        if sequences.is_empty() {
            return Err(invalid("call has no requests"));
        }
        let mut tokens = 0usize;
        let mut spans = Vec::with_capacity(sequences.len());
        for sequence in &sequences {
            let len = sequence.len.get();
            let end = tokens
                .checked_add(len)
                .ok_or_else(|| invalid("batch token count overflows usize"))?;
            spans.push(tokens..end);
            tokens = end;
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
        }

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
        match &input {
            Input::Ids(ids) | Input::Mixed { ids, .. } => {
                if ids.dtype() != Dtype::I32 {
                    return Err(invalid("token IDs must have I32 dtype"));
                }
                match ids.shape() {
                    &[count] if count == tokens => {}
                    [_] => return Err(invalid("sequence lengths do not match token count")),
                    _ => return Err(invalid("token IDs must be one-dimensional")),
                }
            }
            Input::Embeddings(rows) => {
                if embedded(rows)? != tokens {
                    return Err(invalid("sequence lengths do not match embedding count"));
                }
            }
        }
        if let Input::Mixed { overrides, .. } = &input {
            let mut covered = Vec::with_capacity(overrides.len());
            for item in overrides {
                let end = item
                    .offset
                    .checked_add(embedded(&item.embeddings)?)
                    .ok_or_else(|| invalid("override range overflows usize"))?;
                let span = spans
                    .get(spans.partition_point(|span| span.end <= item.offset))
                    .ok_or_else(|| invalid("override lies outside batch tokens"))?;
                if end > span.end {
                    return Err(invalid("override crosses sequence boundary"));
                }
                covered.push(item.offset..end);
            }
            covered.sort_unstable_by_key(|rows| rows.start);
            if covered.windows(2).any(|pair| pair[1].start < pair[0].end) {
                return Err(invalid("two overrides cover one row"));
            }
        }

        if let Position::Explicit(positions) = &position {
            if positions.dtype() != Dtype::I32 {
                return Err(invalid("explicit positions must have I32 dtype"));
            }
            match positions.shape() {
                &[count] if count == tokens => {}
                &[sections, count] if sections > 0 && count == tokens => {}
                [_] | [_, _] => {
                    return Err(invalid(
                        "explicit position count does not match token count",
                    ));
                }
                _ => return Err(invalid("explicit positions must have shape [n] or [R, n]")),
            }
        }
        Ok(Self {
            input,
            position,
            sequences,
        })
    }

    pub fn input(&self) -> &Input {
        &self.input
    }

    pub fn position(&self) -> &Position {
        &self.position
    }

    pub fn sequences(&self) -> &[Sequence] {
        &self.sequences
    }

    /// Tokens the call appends, across its sequences.
    pub fn tokens(&self) -> usize {
        self.sequences
            .iter()
            .map(|sequence| sequence.len.get())
            .sum()
    }
}

fn invalid(message: &str) -> Error {
    Error::InvalidInput(message.into())
}

#[cfg(test)]
mod tests {
    use super::super::super::EmbeddingOverride;
    use super::*;
    use crate::device;
    use std::num::NonZeroUsize;

    fn device() -> Device {
        furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 })
    }

    fn hbm(device: &Device, shape: &[usize], dtype: Dtype) -> Result<Tensor, Error> {
        let bytes = shape.iter().product::<usize>() * dtype.size();
        let buffer = HbmBuffer::alloc(device, bytes.max(1))
            .and_then(|buffer| buffer.alias(..bytes))
            .map_err(Error::device("batch"))?;
        Tensor::<device::Dram>::new(buffer, shape.to_vec(), dtype)
    }

    fn sequence(len: usize) -> Sequence {
        Sequence {
            len: NonZeroUsize::new(len).unwrap(),
            past: 0,
            cache: vec![Table::Paged(vec![0])],
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter: None,
        }
    }

    /// Operands that fit their sequences build a batch, which reads them back: overrides that touch
    /// but do not overlap, sectioned positions, ranges that end at the last row, and a state
    /// written after the last token or after each.
    #[test]
    fn pairs_operands_with_their_sequences() -> Result<(), Error> {
        let device = device();
        let rows = |offset: usize| -> Result<EmbeddingOverride, Error> {
            Ok(EmbeddingOverride {
                offset,
                embeddings: hbm(&device, &[2, 16], Dtype::Bf16)?,
            })
        };
        let ranged = Sequence {
            keep: Keep::Range(0..3),
            mask: Mask::Spans(vec![0..0, 1..3]),
            cache: vec![
                Table::Recurrent {
                    read: None,
                    write: vec![0],
                },
                Table::Recurrent {
                    read: Some(3),
                    write: vec![0, 1, 2],
                },
            ],
            ..sequence(3)
        };
        let batch = Batch::new(
            Input::Mixed {
                ids: hbm(&device, &[7], Dtype::I32)?,
                overrides: vec![rows(3)?, rows(1)?],
            },
            Position::Explicit(hbm(&device, &[3, 7], Dtype::I32)?),
            vec![ranged, sequence(4)],
        )?;
        assert_eq!(batch.tokens(), 7);
        assert_eq!(batch.sequences().len(), 2);
        assert!(matches!(batch.input(), Input::Mixed { overrides, .. } if overrides.len() == 2));
        assert!(matches!(batch.position(), Position::Explicit(rows) if rows.shape() == [3, 7]));

        let embeddings = Input::Embeddings(hbm(&device, &[4, 16], Dtype::Bf16)?);
        assert_eq!(
            Batch::new(embeddings, Position::Sequential, vec![sequence(4)])?.tokens(),
            4
        );
        Ok(())
    }

    /// Each rule refuses operands that break only it, as invalid input with its own message.
    #[test]
    fn refuses_operands_that_do_not_fit() -> Result<(), Error> {
        let device = device();
        let ids = |shape: &[usize], dtype| Ok::<_, Error>(Input::Ids(hbm(&device, shape, dtype)?));
        let mixed = |overrides: &[(usize, &[usize], Dtype)]| {
            let overrides = overrides.iter().map(|&(offset, shape, dtype)| {
                let embeddings = hbm(&device, shape, dtype)?;
                Ok(EmbeddingOverride { offset, embeddings })
            });
            Ok::<_, Error>(Input::Mixed {
                ids: hbm(&device, &[7], Dtype::I32)?,
                overrides: overrides.collect::<Result<_, Error>>()?,
            })
        };
        let embeddings =
            |shape: &[usize]| Ok::<_, Error>(Input::Embeddings(hbm(&device, shape, Dtype::Bf16)?));
        let bf16 = Dtype::Bf16;
        let inputs = [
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
                embeddings(&[6, 16])?,
                "sequence lengths do not match embedding count",
            ),
            (embeddings(&[7])?, "embeddings must be two-dimensional"),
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
                "override lies outside batch tokens",
            ),
            (
                mixed(&[(2, &[2, 16], bf16)])?,
                "override crosses sequence boundary",
            ),
            (
                mixed(&[(5, &[1, 16], bf16), (3, &[3, 16], bf16)])?,
                "two overrides cover one row",
            ),
        ];
        let refuses = |input, position, sequences, message: &str| {
            let error = Batch::new(input, position, sequences).expect_err(message);
            assert!(
                matches!(&error, Error::InvalidInput(reason) if reason == message),
                "{message}: {error}"
            );
        };
        for (input, message) in inputs {
            let sequences = vec![sequence(3), sequence(4)];
            refuses(input, Position::Sequential, sequences, message);
        }
        for (shape, dtype, message) in [
            (
                &[7][..],
                Dtype::F32,
                "explicit positions must have I32 dtype",
            ),
            (
                &[3, 6][..],
                Dtype::I32,
                "explicit position count does not match token count",
            ),
            (
                &[1, 1, 7][..],
                Dtype::I32,
                "explicit positions must have shape [n] or [R, n]",
            ),
        ] {
            let position = Position::Explicit(hbm(&device, shape, dtype)?);
            refuses(ids(&[7], Dtype::I32)?, position, vec![sequence(7)], message);
        }
        let kept = "kept rows lie outside the appended rows";
        let masked = "mask spans lie outside the appended rows";
        let keeping = |rows: Range<usize>| Sequence {
            keep: Keep::Range(rows),
            ..sequence(7)
        };
        let masking = |mask| Sequence {
            mask,
            ..sequence(7)
        };
        let writing = |write: Vec<u32>| Sequence {
            cache: vec![Table::Recurrent { read: None, write }],
            ..sequence(7)
        };
        let written = "a recurrent table writes one state, or one for each appended token";
        for (sequence, message) in [
            (writing(vec![]), written),
            (writing(vec![0, 1]), written),
            (keeping(0..8), kept),
            (keeping(3..2), kept),
            (masking(Mask::Spans(vec![0..2, 6..8])), masked),
            (masking(Mask::Spans(vec![3..2])), masked),
            (
                masking(Mask::Custom(hbm(&device, &[7, 7], Dtype::F32)?)),
                "custom mask must have BOOL or U8 dtype",
            ),
            (
                masking(Mask::Custom(hbm(&device, &[7, 6], Dtype::U8)?)),
                "custom mask shape must match sequence length",
            ),
        ] {
            let input = ids(&[7], Dtype::I32)?;
            refuses(input, Position::Sequential, vec![sequence], message);
        }
        let input = ids(&[7], Dtype::I32)?;
        refuses(input, Position::Sequential, vec![], "call has no requests");
        Ok(())
    }
}
