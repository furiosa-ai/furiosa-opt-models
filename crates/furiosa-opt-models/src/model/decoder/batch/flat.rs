//! Flat batches: the rules a call's operands keep whatever decoder runs them, checked once where a
//! batch is built, and token IDs the device already holds spliced into an input.

use super::super::{Batch, Input, Keep, Mask, Position, Sequence};
use crate::Error;
use crate::tensor::{Dtype, Tensor};
use furiosa_opt_kernels::ops::index::copy;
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

        let embedded = |rows: &Tensor<HbmBuffer>| {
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

impl Input {
    /// This input with `runs`, one-dimensional I32 token IDs and the row each starts at, copied
    /// over its token IDs in turn on `device`; the tensors it was built from keep their values.
    pub fn splice(
        self,
        device: &mut Device,
        runs: &[(usize, Tensor<HbmBuffer>)],
    ) -> Result<Self, Error> {
        if runs.is_empty() {
            return Ok(self);
        }
        let ids = match &self {
            Self::Ids(ids) | Self::Mixed { ids, .. } => ids,
            Self::Embeddings(_) => return Err(invalid("embeddings hold no token IDs")),
        };
        let counted = |ids: &Tensor<HbmBuffer>| match (ids.dtype(), ids.shape()) {
            (Dtype::I32, &[count]) if count > 0 => Ok(count),
            _ => Err(invalid(
                "spliced token IDs must be one-dimensional, non-empty and I32",
            )),
        };
        let rows = counted(ids)?;
        let mut spans: Vec<Range<usize>> = Vec::with_capacity(runs.len());
        for (offset, run) in runs {
            let end = offset
                .checked_add(counted(run)?)
                .filter(|&end| end <= rows)
                .ok_or_else(|| invalid("spliced token IDs lie outside batch tokens"))?;
            spans.push(*offset..end);
        }
        if device.topology().chips != 1 {
            return Err(Error::Unsupported {
                name: "batch".into(),
                reason: "token IDs are spliced on one chip".into(),
            });
        }

        let mut buffer =
            HbmBuffer::alloc(device, ids.buffer().size()).map_err(Error::device("batch"))?;
        copy(device, [(ids.buffer(), &mut buffer)])?;
        let word = size_of::<i32>();
        let mut targets = spans
            .iter()
            .map(|span| {
                buffer
                    .alias(span.start * word..span.end * word)
                    .map_err(Error::device("batch"))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let mut pairs = runs.iter().map(|(_, run)| run.buffer()).zip(&mut targets);
        spans.sort_unstable_by_key(|span| span.start);
        if spans.windows(2).any(|pair| pair[1].start < pair[0].end) {
            // One launch orders its copies by length, so overlapping runs take a launch each.
            pairs.try_for_each(|pair| copy(device, [pair]))?;
        } else {
            copy(device, pairs)?;
        }
        let ids = Tensor::<HbmBuffer>::new(buffer, vec![rows], Dtype::I32)?;
        Ok(match self {
            Self::Mixed { overrides, .. } => Self::Mixed { ids, overrides },
            Self::Ids(_) | Self::Embeddings(_) => Self::Ids(ids),
        })
    }
}

fn invalid(message: &str) -> Error {
    Error::InvalidInput(message.into())
}

#[cfg(test)]
mod tests {
    use super::super::super::{EmbeddingOverride, History, cache::Slot};
    use super::*;
    use std::num::NonZeroUsize;

    fn device() -> Device {
        furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 })
    }

    fn hbm(device: &Device, shape: &[usize], dtype: Dtype) -> Result<Tensor<HbmBuffer>, Error> {
        let bytes = shape.iter().product::<usize>() * dtype.size();
        let buffer = HbmBuffer::alloc(device, bytes.max(1))
            .and_then(|buffer| buffer.alias(..bytes))
            .map_err(Error::device("batch"))?;
        Tensor::<HbmBuffer>::new(buffer, shape.to_vec(), dtype)
    }

    fn sequence(len: usize) -> Sequence {
        Sequence {
            len: NonZeroUsize::new(len).unwrap(),
            history: History {
                tokens: 0,
                groups: vec![Slot::Paged(vec![0])],
            },
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter: None,
        }
    }

    /// Operands that fit their sequences build a batch, which reads them back: overrides that touch
    /// but do not overlap, sectioned positions, and ranges that end at the last row.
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
        for (sequence, message) in [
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

    /// Spliced runs replace the token IDs they cover, a later run over an earlier one, and leave
    /// the source IDs unchanged; a run that is no token IDs or passes the last row is refused.
    #[test]
    fn splices_token_ids_on_the_device() -> Result<(), Error> {
        async fn upload(device: &mut Device, ids: &[i32]) -> Result<Tensor<HbmBuffer>, Error> {
            let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            let buffer = HostBuffer::from(bytes)
                .to_hbm(&mut device.pdma)
                .await
                .map_err(Error::device("batch"))?;
            Tensor::<HbmBuffer>::new(buffer, vec![ids.len()], Dtype::I32)
        }
        async fn read(device: &mut Device, ids: &Tensor<HbmBuffer>) -> Result<Vec<i32>, Error> {
            let mut host = vec![0; ids.buffer().size()];
            ids.buffer()
                .to_host(&mut device.pdma)
                .output(&mut host[..])
                .await
                .map_err(Error::device("batch"))?;
            let words = host.as_chunks::<4>().0.iter();
            Ok(words.map(|&word| i32::from_le_bytes(word)).collect())
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let mut device = device();
            let source = upload(&mut device, &[10, 20, 30, 40, 50, 60]).await?;
            let long = upload(&mut device, &[91, 92, 93]).await?;
            let short = upload(&mut device, &[77]).await?;
            for (runs, expected) in [
                (
                    vec![(2, long.clone()), (0, short.clone())],
                    [77, 20, 91, 92, 93, 60],
                ),
                (
                    vec![(2, long.clone()), (3, short.clone())],
                    [10, 20, 91, 77, 93, 60],
                ),
            ] {
                let spliced = Input::Ids(source.clone()).splice(&mut device, &runs)?;
                let Input::Ids(ids) = &spliced else {
                    panic!("spliced token IDs stay token IDs: {spliced:?}");
                };
                assert_eq!(read(&mut device, ids).await?, expected);
                assert_eq!(read(&mut device, &source).await?, [10, 20, 30, 40, 50, 60]);
            }

            for (offset, run) in [
                (4, long),
                (0, hbm(&device, &[2, 2], Dtype::I32)?),
                (0, hbm(&device, &[0], Dtype::I32)?),
                (0, hbm(&device, &[2], Dtype::F32)?),
            ] {
                let refused = Input::Ids(source.clone()).splice(&mut device, &[(offset, run)]);
                assert!(
                    matches!(refused, Err(Error::InvalidInput(_))),
                    "{refused:?}"
                );
            }
            let rows = Input::Embeddings(hbm(&device, &[6, 16], Dtype::Bf16)?);
            assert!(matches!(
                rows.splice(&mut device, &[(0, short)]),
                Err(Error::InvalidInput(_))
            ));
            Ok(())
        })
    }
}
