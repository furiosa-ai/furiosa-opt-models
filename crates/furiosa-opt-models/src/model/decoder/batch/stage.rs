//! A call's operands in device buffers of its own: its live row count and the arrays its launch
//! reads in one buffer and one transfer, and its token rows at the compiled envelope.

use super::Packed;
use crate::Error;
use crate::tensor::{Rows, alias, copy_buffers};
use furiosa_opt_kernels::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;

/// Bytes every array of a call's staging buffer starts at: a transfer from an array starting
/// mid-burst runs several times slower than one from an aligned start.
const ALIGNMENT: usize = 256;

/// A call's staged operands, a copy on each chip of `Chips`.
pub(crate) struct Staged<Chips: M> {
    /// The call's live rows.
    pub(crate) count: Value<Chips>,
    /// One I32 token ID for each row of the compiled envelope, which the call's entry reads; rows
    /// past the live ones hold token 0.
    pub(crate) tokens: HbmBuffer,
}

impl<A> Packed<'_, A> {
    /// Stages the call for at most `R` rows, a copy on every chip of `Chips`, and `reads` (values
    /// and capacities in words) in one transfer, with a view of each.
    pub(crate) async fn stage<R: AxisName, Chips: M>(
        &self,
        device: &mut Device,
        reads: &[(Vec<i32>, usize)],
    ) -> Result<(Staged<Chips>, Vec<HbmBuffer>), Error> {
        let tokens = self.tokens();
        let live = tokens.iter().map(|(_, rows)| rows.end).max().unwrap_or(0);
        if live > R::SIZE {
            return Err(Error::InvalidInput(
                "live rows exceed the compiled envelope".into(),
            ));
        }
        let live = [i32::try_from(live).map_err(|error| Error::InvalidInput(error.to_string()))?];

        // Each array starts past the values of the one before it: a launch reads an array only
        // within its values, so the capacity left past them may overlap the arrays after it.
        let mut host = Vec::<u8>::new();
        let mut ranges = Vec::with_capacity(1 + reads.len());
        let mut bytes = 0_usize;
        let reads = reads.iter().map(|(values, words)| (&values[..], *words));
        for (values, words) in std::iter::once((&live[..], live.len())).chain(reads) {
            assert!(values.len() <= words, "an array's values fit its capacity");
            let capacity = words * size_of::<i32>();
            host.resize(host.len().next_multiple_of(ALIGNMENT), 0);
            ranges.push(host.len()..host.len() + capacity);
            host.extend(values.iter().flat_map(|value| value.to_le_bytes()));
            bytes = bytes.next_multiple_of(ALIGNMENT) + capacity;
        }
        let buffer = HbmBuffer::alloc(device, bytes.next_multiple_of(ALIGNMENT))?;
        let mut filled = buffer.alias(..host.len())?;

        let row = Rows::<i32, m![1]>::bytes();
        // A lone request of the envelope's rows is read in place, sparing a copy.
        let lone = match tokens {
            [(ids, _)] if ids.buffer().size() == R::SIZE * row => Some(ids.buffer().alias(..)?),
            _ => None,
        };
        let mut target = match lone {
            Some(_) => None,
            None => Some(HbmBuffer::alloc(device, R::SIZE * row)?),
        };

        // A transfer to every chip of a buffer reads one copy of the bytes for each chip in turn.
        if Chips::SIZE > 1 {
            host = host.repeat(Chips::SIZE);
        }
        // A row past the call's reads token 0: the lookup gathers every row's embedding.
        let zeros = vec![0; target.as_ref().map_or(0, |to| to.size() * Chips::SIZE)];
        let mut transfers = vec![(HostBufferSlice::from(&host[..]), filled.slice_mut(.., ..)?)];
        if let Some(target) = &mut target {
            transfers.push((HostBufferSlice::from(&zeros[..]), target.slice_mut(.., ..)?));
        }
        device.pdma.to_hbm(transfers).await?;

        let count = alias(&buffer, ranges[0].clone())?;
        let views = (ranges[1..].iter())
            .map(|range| buffer.alias(range.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        let tokens = match target {
            Some(target) => {
                let mut targets = (tokens.iter())
                    .map(|(_, rows)| target.alias(rows.start * row..rows.end * row))
                    .collect::<Result<Vec<_>, _>>()?;
                let sources = tokens.iter().map(|(ids, _)| ids.buffer());
                copy_buffers(device, sources.zip(&mut targets)).map(drop)?;
                target
            }
            None => {
                lone.unwrap_or_else(|| unreachable!("a call without a copy target reads in place"))
            }
        };
        Ok((Staged { count, tokens }, views))
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::cache::{Spec, Table, Window};
    use super::super::super::{Batch, Cache, Input, Keep, Limits, Mask, Position, Sequence};
    use super::*;
    use crate::tensor::{Dtype, Tensor, host};
    use furiosa_opt_kernels::tensor::parallel::{Chip, Parallel, Parallelism};
    use std::num::NonZeroUsize;

    axes![Envelope = 8];

    /// Each chip's I32 words of `buffer`, read back once the writes submitted before it completed.
    async fn words(device: &mut Device, buffer: &HbmBuffer) -> Result<Vec<Vec<i32>>, Error> {
        let mut host = vec![0; buffer.size() * usize::from(device.topology().chips)];
        (buffer.to_host(&mut device.pdma))
            .output(&mut host[..])
            .await?;
        Ok((host.chunks(buffer.size()))
            .map(|chip| {
                (chip.as_chunks::<4>().0.iter())
                    .map(|&word| i32::from_le_bytes(word))
                    .collect()
            })
            .collect())
    }

    /// On every chip, each request's token IDs fill its call rows of the staged tokens, the rows past
    /// them hold token 0, the live count is the call's rows, and a read array's view leads with its
    /// values.
    #[tokio::test]
    async fn stages_each_request_at_its_rows() -> Result<(), Error> {
        async fn stage<Chips: M>(chips: u8) -> Result<(), Error> {
            let mut device = furiosa_opt_kernels::tests::open(Topology { chips, pes: 8 });
            let limits = Limits {
                window: 64,
                rows: Envelope::SIZE,
                prompt_slots: None,
                cache: vec![Spec::Paged {
                    layers: vec![0],
                    block_size: 16,
                    block_bytes: 64,
                    window: Window::Full,
                }],
                adapters: None,
            };
            let cache = Cache::new(&device, &limits.cache[0], 4)?;
            let ids = [11i32, 12, 13, 21, 22];
            let bytes = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            let stored = Tensor::<host::Storage>::from_bytes(bytes, vec![ids.len()], Dtype::I32)?;
            let tokens = stored.to_device(&mut device).await?;
            let batch = Batch::new(
                Input::Ids(tokens),
                Position::Sequential,
                vec![
                    Sequence {
                        len: NonZeroUsize::new(3).unwrap(),
                        past: 0,
                        cache: vec![Table::Paged(vec![0])],
                        mask: Mask::Causal,
                        keep: Keep::Last,
                        adapter: None,
                    },
                    Sequence {
                        len: NonZeroUsize::new(2).unwrap(),
                        past: 0,
                        cache: vec![Table::Paged(vec![1])],
                        mask: Mask::Causal,
                        keep: Keep::Last,
                        adapter: None,
                    },
                ],
            )?;
            let packed = Packed::<()>::new(&batch, &limits, &[&cache])?;
            let read = vec![5, 6, 7];
            let (staged, views) = packed
                .stage::<Envelope, Chips>(&mut device, &[(read.clone(), 70)])
                .await?;
            let tokens = words(&mut device, &staged.tokens).await?;
            assert_eq!(tokens, vec![[11, 12, 13, 21, 22, 0, 0, 0]; Chips::SIZE]);
            let count = words(&mut device, &staged.count.into_buffer()).await?;
            assert_eq!(count, vec![[5]; Chips::SIZE]);
            let view = words(&mut device, &views[0]).await?;
            assert!(view.iter().all(|chip| chip.starts_with(&read)), "{view:?}");
            Ok(())
        }
        stage::<Chip>(1).await?;
        stage::<<Parallel<2> as Parallelism>::Chip>(2).await
    }
}
