//! A call's operands in device buffers of its own: its compact history, live row count and
//! extra read arrays in one buffer and one transfer, and its token rows at the compiled envelope.

use super::{Batch, EmbeddingOverride, Rows, compact::Table};
use furiosa_opt_models::modules::attention::key_value::History;
use furiosa_opt_models::modules::language::MAX_EMBEDDING_OVERRIDES;
use furiosa_opt_models::ops::index::{copy, table::FIELDS};
use furiosa_opt_models::tensor::{memory::alias, scalar::Value};
use furiosa_opt_std::prelude::*;
use std::{borrow::Cow, io, ops::Range};

/// A call's staged operands for at most `R` rows, a copy on each chip of `Chips`: its history of
/// block tables of `B` words, its live row count and its token rows.
pub struct Staged<R: AxisName, B: AxisName, Chips: M> {
    pub history: History<R, B, R, Chips>,
    pub count: Value<Chips>,
    /// One I32 token ID for each of the `R` rows, which the call's entry reads; rows past the
    /// live ones hold token 0.
    pub tokens: HbmBuffer,
    /// Embedding replacement rows already resident on this device, in call-row order.
    pub overrides: Vec<EmbeddingOverride>,
}

/// A paired-attention call's two histories staged with its live count and tokens in one transfer.
pub(crate) struct StagedPair<R: AxisName, A: AxisName, B: AxisName, Chips: M> {
    pub(crate) histories: (History<R, A, R, Chips>, History<R, B, R, Chips>),
    pub(crate) count: Value<Chips>,
    pub(crate) tokens: HbmBuffer,
    /// One payload buffer shared by every replacement; text-only calls reuse token storage.
    pub(crate) override_payload: HbmBuffer,
    /// `[total rows, span count, (target row, source row start)*]`, included in the history
    /// staging transfer. Active source starts are contiguous; each span's stop is the next start
    /// or the total row count for the last span.
    pub(crate) override_descriptors: HbmBuffer,
    pub(crate) overrides: Vec<EmbeddingOverride>,
}

/// The exclusive token staging routes: reuse in place only when one request already fills the
/// compiled envelope; otherwise gather request token rows into that envelope.
enum TokenBuffers {
    /// The call is one request whose token rows already fill the compiled envelope.
    InPlace(HbmBuffer),
    /// The call gathers one or more requests into the compiled token-row envelope.
    Gather(HbmBuffer),
}

struct HistoryCapacity {
    segments: usize,
    blocks: usize,
    selected: usize,
    extents: usize,
}

const LIVE_COUNT_WORDS: usize = 1;
const OVERRIDE_DESCRIPTOR_WORDS: usize = 2 + 2 * MAX_EMBEDDING_OVERRIDES;
const HISTORY_EXTENT_WORDS: usize = 3;

/// Encode packed spans as `[total rows, span count, (target row, source start)*]`.
fn encode_override_descriptors(spans: &[(usize, usize)]) -> io::Result<Vec<i32>> {
    if spans.len() > MAX_EMBEDDING_OVERRIDES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "call has more media spans than its compiled row envelope",
        ));
    }
    let total_rows = spans.iter().try_fold(0_usize, |total, &(_, rows)| {
        total
            .checked_add(rows)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "row count overflows"))
    })?;
    if total_rows > MAX_EMBEDDING_OVERRIDES
        || spans.iter().any(|&(target, rows)| {
            rows == 0
                || target
                    .checked_add(rows)
                    .is_none_or(|end| end > MAX_EMBEDDING_OVERRIDES)
        })
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "media spans exceed the compiled row envelope",
        ));
    }
    let mut descriptors = vec![0; OVERRIDE_DESCRIPTOR_WORDS];
    let total_rows = i32::try_from(total_rows).map_err(io::Error::other)?;
    descriptors[0] = total_rows;
    descriptors[1] = i32::try_from(spans.len()).map_err(io::Error::other)?;
    let mut source_start = 0;
    for (index, &(target, rows)) in spans.iter().enumerate() {
        descriptors[2 + 2 * index] = i32::try_from(target).map_err(io::Error::other)?;
        descriptors[3 + 2 * index] = i32::try_from(source_start).map_err(io::Error::other)?;
        source_start += rows;
    }
    Ok(descriptors)
}

#[cfg(test)]
mod override_descriptor_tests {
    use super::*;

    #[test]
    fn spans_use_contiguous_sources_and_independent_targets() {
        let empty = encode_override_descriptors(&[]).unwrap();
        assert_eq!(&empty[..2], &[0, 0]);
        assert!(empty[2..].iter().all(|&word| word == 0));

        let spans = encode_override_descriptors(&[(12, 2), (2, 9)]).unwrap();
        assert_eq!(&spans[..6], &[11, 2, 12, 0, 2, 2]);
        assert!(spans[6..].iter().all(|&word| word == 0));

        let full = encode_override_descriptors(
            &(0..MAX_EMBEDDING_OVERRIDES)
                .map(|row| (row, 1))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(full[0], MAX_EMBEDDING_OVERRIDES as i32);
        assert_eq!(full[1], MAX_EMBEDDING_OVERRIDES as i32);
        assert_eq!(&full[2 + 2 * (MAX_EMBEDDING_OVERRIDES - 1)..], &[63, 63]);
        assert!(encode_override_descriptors(&[(63, 2)]).is_err());
        assert!(encode_override_descriptors(&[(1, 0)]).is_err());
    }
}

impl<A> Batch<'_, A> {
    /// Stages the call for at most `R` rows, a copy on every chip of `Chips`, and `reads` (values
    /// and capacities in words) in one transfer, with a view of each; `table` forms the history of
    /// cache group `group`.
    pub async fn stage<R: AxisName, B: AxisName, Chips: M>(
        &self,
        device: &mut Device,
        reads: &[(Vec<i32>, usize)],
        (group, table): (usize, Table),
    ) -> io::Result<(Staged<R, B, Chips>, Vec<HbmBuffer>)> {
        let compact = &self.compact[group];
        let history = compact.arrays::<R, B, R>(table)?;
        if compact.rows() > R::SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "live rows exceed the compiled envelope",
            ));
        }
        let live = [i32::try_from(compact.rows()).map_err(io::Error::other)?];
        let staging = Staging::new(
            (history.iter().map(Vec::as_slice).chain([&live[..]]))
                .zip(Staged::<R, B, Chips>::capacities()),
            reads.iter().map(|(values, words)| (&values[..], *words)),
        );
        let mut token_buffers = self.token_buffers::<R, Chips>(device)?;
        // A row past the call's reads token 0: the lookup gathers every row's embedding.
        let target = match &mut token_buffers {
            TokenBuffers::InPlace(_) => None,
            TokenBuffers::Gather(target) => Some(target),
        };
        let buffer = staging.to_hbm::<Chips>(device, target).await?;
        let mut ranges = staging.ranges.into_iter();
        let [segments, blocks, selected, extents, count] =
            <[_; 5]>::try_from(ranges.by_ref().take(5).collect::<Vec<_>>())
                .unwrap_or_else(|_| unreachable!("the history stages five arrays"));
        let history = History {
            segments: alias(&buffer, segments)?,
            blocks: alias(&buffer, blocks)?,
            selected: alias(&buffer, selected)?,
            extents: alias(&buffer, extents)?,
        };
        let count = alias(&buffer, count)?;
        let views = ranges
            .map(|range| buffer.alias(range).map_err(io::Error::other))
            .collect::<io::Result<_>>()?;
        let tokens = self.finish_tokens(device, token_buffers)?;
        let staged = Staged {
            history,
            count,
            tokens,
            overrides: self.overrides()?,
        };
        Ok((staged, views))
    }

    /// Stages the first two cache groups in spec order, the live count and token rows in one
    /// transfer; `reads` holds the first group's arrays followed by the second group's arrays,
    /// with `first_table` and `second_table` selecting their table layouts.
    pub(crate) async fn stage_pair<R: AxisName, First: AxisName, Second: AxisName, Chips: M>(
        &self,
        device: &mut Device,
        reads: &[(Vec<i32>, usize)],
        first_table: Table,
        second_table: Table,
    ) -> io::Result<(StagedPair<R, First, Second, Chips>, Vec<HbmBuffer>)> {
        let first_compact = self.compact.first().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "first cache group is missing")
        })?;
        let second_compact = self.compact.get(1).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "second cache group is missing")
        })?;
        let (first_rows, second_rows) = (first_compact.rows(), second_compact.rows());
        if first_rows != second_rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "paired cache histories have different live row counts",
            ));
        }
        if first_rows > R::SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "live rows exceed the compiled envelope",
            ));
        }
        let live = [i32::try_from(first_rows).map_err(io::Error::other)?];
        let (override_payload, override_descriptors) = self.override_payload(device)?;
        let first_arrays = first_compact.arrays::<R, First, R>(first_table)?;
        let second_arrays = second_compact.arrays::<R, Second, R>(second_table)?;
        let written = first_arrays
            .iter()
            .map(Vec::as_slice)
            .chain(second_arrays.iter().map(Vec::as_slice))
            .chain([&live[..], &override_descriptors[..]]);
        let staging = Staging::new(
            written.zip(StagedPair::<R, First, Second, Chips>::capacities()),
            reads.iter().map(|(values, words)| (&values[..], *words)),
        );
        let mut token_buffers = self.token_buffers::<R, Chips>(device)?;
        let target = match &mut token_buffers {
            TokenBuffers::InPlace(_) => None,
            TokenBuffers::Gather(target) => Some(target),
        };
        let buffer = staging.to_hbm::<Chips>(device, target).await?;
        let mut ranges = staging.ranges.into_iter();
        let first_ranges = take_history(&mut ranges);
        let second_ranges = take_history(&mut ranges);
        let count_range = ranges
            .next()
            .unwrap_or_else(|| unreachable!("the live count is staged"));
        let override_descriptors_range = ranges
            .next()
            .unwrap_or_else(|| unreachable!("the override descriptors are staged"));
        let histories = (
            history(&buffer, first_ranges)?,
            history(&buffer, second_ranges)?,
        );
        let count = alias(&buffer, count_range)?;
        let override_descriptors = buffer
            .alias(override_descriptors_range)
            .map_err(io::Error::other)?;
        let views = ranges
            .map(|range| buffer.alias(range).map_err(io::Error::other))
            .collect::<io::Result<_>>()?;
        let tokens = self.finish_tokens(device, token_buffers)?;
        let override_payload = match override_payload {
            Some(payload) => payload,
            None => tokens.alias(..).map_err(io::Error::other)?,
        };
        let staged = StagedPair {
            histories,
            count,
            tokens,
            override_payload,
            override_descriptors,
            overrides: self.overrides()?,
        };
        Ok((staged, views))
    }
}

impl HistoryCapacity {
    const fn for_rows<R: AxisName, B: AxisName>() -> Self {
        Self {
            segments: R::SIZE * FIELDS,
            blocks: B::SIZE,
            selected: R::SIZE,
            extents: HISTORY_EXTENT_WORDS,
        }
    }

    const fn words(self) -> [usize; 4] {
        [self.segments, self.blocks, self.selected, self.extents]
    }
}

impl<R: AxisName, B: AxisName, Chips: M> Staged<R, B, Chips> {
    /// Words of the history's segments, blocks, selected rows and extents at their compiled
    /// capacities, then of the live count, in the one buffer a call stages.
    const fn capacities() -> [usize; 5] {
        let [segments, blocks, selected, extents] = HistoryCapacity::for_rows::<R, B>().words();
        [segments, blocks, selected, extents, LIVE_COUNT_WORDS]
    }
}

impl<R: AxisName, A: AxisName, B: AxisName, Chips: M> StagedPair<R, A, B, Chips> {
    /// Both histories, live row count and fixed replacement table in the paired transfer.
    const fn capacities() -> [usize; 10] {
        let [first_segments, first_blocks, first_selected, first_extents] =
            HistoryCapacity::for_rows::<R, A>().words();
        let [
            second_segments,
            second_blocks,
            second_selected,
            second_extents,
        ] = HistoryCapacity::for_rows::<R, B>().words();
        [
            first_segments,
            first_blocks,
            first_selected,
            first_extents,
            second_segments,
            second_blocks,
            second_selected,
            second_extents,
            LIVE_COUNT_WORDS,
            OVERRIDE_DESCRIPTOR_WORDS,
        ]
    }
}

impl<A> Batch<'_, A> {
    /// A single source payload and its fixed target/source-start table. Shared framework uploads
    /// use the original packed buffer; direct heterogeneous callers take one bounded device copy.
    fn override_payload(&self, device: &mut Device) -> io::Result<(Option<HbmBuffer>, Vec<i32>)> {
        let count = self.overrides.len();
        if count > MAX_EMBEDDING_OVERRIDES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "call has more media spans than its compiled row envelope",
            ));
        }
        let mut span_lengths = Vec::with_capacity(count);
        let mut shared = count > 0;
        let mut expected_source = 0;
        let mut row_bytes = None;
        for replacement in &self.overrides {
            let bytes_per_row = replacement
                .width()
                .checked_mul(size_of::<bf16>())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "row size overflows"))?;
            if row_bytes.is_some_and(|expected| expected != bytes_per_row) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "media replacement widths differ",
                ));
            }
            row_bytes = Some(bytes_per_row);
            if replacement.rows().size() % bytes_per_row != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "media replacement bytes do not contain whole rows",
                ));
            }
            let rows = replacement.rows().size() / bytes_per_row;
            span_lengths.push((replacement.offset(), rows));
            shared &= replacement.source_start() == expected_source;
            expected_source = expected_source.checked_add(rows).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "row count overflows")
            })?;
        }
        let descriptors = encode_override_descriptors(&span_lengths)?;
        if count == 0 {
            return Ok((None, descriptors));
        }

        let first_backing = self.overrides[0].backing();
        let shared = shared
            && self.overrides.iter().all(|replacement| {
                replacement.backing().addr() == first_backing.addr()
                    && replacement.backing().size() == first_backing.size()
            });
        let payload = if shared {
            first_backing.alias(..).map_err(io::Error::other)?
        } else {
            let bytes = self
                .overrides
                .iter()
                .try_fold(0_usize, |total, replacement| {
                    total.checked_add(replacement.rows().size()).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "packed row size overflows")
                    })
                })?;
            let packed = HbmBuffer::alloc(device, bytes).map_err(io::Error::other)?;
            let mut sources = Vec::with_capacity(count);
            let mut targets = Vec::with_capacity(count);
            let mut at = 0;
            for replacement in &self.overrides {
                let size = replacement.rows().size();
                sources.push(replacement.rows().alias(..).map_err(io::Error::other)?);
                targets.push(packed.alias(at..at + size).map_err(io::Error::other)?);
                at += size;
            }
            copy(device, sources.iter().zip(targets.iter_mut()))?;
            packed
        };

        Ok((Some(payload), descriptors))
    }

    fn token_buffers<R: AxisName, Chips: M>(
        &self,
        device: &mut Device,
    ) -> io::Result<TokenBuffers> {
        let bytes = R::SIZE * Rows::<i32, m![1]>::bytes();
        if let [(tokens, _)] = &self.tokens[..]
            && tokens.buffer().size() == bytes
        {
            return Ok(TokenBuffers::InPlace(
                tokens.buffer().alias(..).map_err(io::Error::other)?,
            ));
        }
        if Chips::SIZE > 1 {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "a call on several chips reads one request of the compiled rows in place",
            ));
        }
        Ok(TokenBuffers::Gather(
            HbmBuffer::alloc(device, bytes).map_err(io::Error::other)?,
        ))
    }

    fn finish_tokens(&self, device: &mut Device, buffers: TokenBuffers) -> io::Result<HbmBuffer> {
        match buffers {
            TokenBuffers::Gather(target) => {
                let bytes = Rows::<i32, m![1]>::bytes();
                let mut targets = (self.tokens.iter())
                    .map(|(_, rows)| target.alias(rows.start * bytes..rows.end * bytes))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(io::Error::other)?;
                let sources = self.tokens.iter().map(|(tokens, _)| tokens.buffer());
                copy(&mut *device, sources.zip(&mut targets))?;
                Ok(target)
            }
            TokenBuffers::InPlace(buffer) => Ok(buffer),
        }
    }

    fn overrides(&self) -> io::Result<Vec<EmbeddingOverride>> {
        self.overrides
            .iter()
            .map(|replacement| Ok(replacement.with_offset(replacement.offset())))
            .collect()
    }
}

fn take_history(ranges: &mut impl Iterator<Item = Range<usize>>) -> [Range<usize>; 4] {
    std::array::from_fn(|_| {
        ranges
            .next()
            .unwrap_or_else(|| unreachable!("a history stages four arrays"))
    })
}

fn history<R: AxisName, B: AxisName, Chips: M>(
    buffer: &HbmBuffer,
    [segments, blocks, selected, extents]: [Range<usize>; 4],
) -> io::Result<History<R, B, R, Chips>> {
    Ok(History {
        segments: alias(buffer, segments)?,
        blocks: alias(buffer, blocks)?,
        selected: alias(buffer, selected)?,
        extents: alias(buffer, extents)?,
    })
}

/// Bytes every array of a call's staging buffer starts at: a transfer from an array starting
/// mid-burst runs several times slower than one from an aligned start.
const ALIGNMENT: usize = 256;

/// Arrays of words a call stages in its own device buffer: an array the launch writes holds its
/// capacity alone, and each array it only reads starts past the previous one's values.
struct Staging {
    /// Each array's bytes in the buffer, the written arrays' first. A read array's capacity past
    /// its values overlaps the read arrays after it, which a launch reads only within their values.
    ranges: Vec<Range<usize>>,
    bytes: usize,
    /// The bytes the arrays' values fill, joined where only alignment parts them; `host` holds
    /// them in turn.
    filled: Vec<Range<usize>>,
    host: Vec<u8>,
}

impl Staging {
    /// The arrays a launch writes, then those it only reads, as values and capacities in words; no
    /// transfer writes the bytes past an array's values.
    fn new<'a>(
        written: impl IntoIterator<Item = (&'a [i32], usize)>,
        read: impl IntoIterator<Item = (&'a [i32], usize)>,
    ) -> Self {
        let arrays: Vec<_> = (written.into_iter().map(|array| (array, true)))
            .chain(read.into_iter().map(|array| (array, false)))
            .collect();
        let bytes = Self::extent(arrays.iter().map(|&((_, capacity), _)| capacity));
        let mut ranges = Vec::with_capacity(arrays.len());
        let mut filled: Vec<Range<usize>> = Vec::new();
        let mut host = Vec::new();
        let mut next = 0_usize;
        for ((values, capacity), alone) in arrays {
            assert!(
                values.len() <= capacity,
                "an array's values fit its capacity"
            );
            let start = next.next_multiple_of(ALIGNMENT);
            let range = start..start + capacity * size_of::<i32>();
            let end = range.start + size_of_val(values);
            next = if alone { range.end } else { end };
            ranges.push(range.clone());
            match filled.last_mut() {
                _ if values.is_empty() => continue,
                Some(last) if range.start - last.end < ALIGNMENT => {
                    host.resize(host.len() + range.start - last.end, 0);
                    last.end = end;
                }
                _ => filled.push(range.start..end),
            }
            let start = host.len();
            host.resize(start + size_of_val(values), 0);
            for (word, value) in host[start..].chunks_exact_mut(size_of::<i32>()).zip(values) {
                word.copy_from_slice(&value.to_le_bytes());
            }
        }
        Self {
            ranges,
            bytes,
            filled,
            host,
        }
    }

    /// Copies the values into a buffer of their own, a copy on each chip of `Chips`, with zeros
    /// over `zeroed` in the same transfer, which ends before the future does.
    async fn to_hbm<Chips: M>(
        &self,
        device: &mut Device,
        zeroed: Option<&mut HbmBuffer>,
    ) -> io::Result<HbmBuffer> {
        let buffer = HbmBuffer::alloc(device, self.bytes).map_err(io::Error::other)?;
        let mut targets = (self.filled.iter())
            .map(|range| buffer.alias(range.clone()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(io::Error::other)?;
        let zeros = vec![0; zeroed.as_ref().map_or(0, |target| target.size())];
        // A transfer to every chip of a buffer reads one copy of the bytes for each chip in turn.
        let copies: Vec<Cow<'_, [u8]>> = (self.filled.iter())
            .scan(&self.host[..], |host, range| {
                let (bytes, rest) = host.split_at(range.len());
                *host = rest;
                Some(match Chips::SIZE {
                    1 => Cow::Borrowed(bytes),
                    chips => Cow::Owned(bytes.repeat(chips)),
                })
            })
            .collect();
        let mut transfers = Vec::with_capacity(targets.len() + 1);
        for (target, bytes) in targets.iter_mut().zip(&copies) {
            let target = target.slice_mut(.., ..).map_err(io::Error::other)?;
            transfers.push((HostBufferSlice::from(&bytes[..]), target));
        }
        if let Some(target) = zeroed {
            let target = target.slice_mut(.., ..).map_err(io::Error::other)?;
            transfers.push((HostBufferSlice::from(&zeros[..]), target));
        }
        (device.pdma.to_hbm(transfers).await).map_err(io::Error::other)?;
        Ok(buffer)
    }

    /// Bytes of a buffer that holds arrays of `capacities` words, each from an aligned start past
    /// the capacity of the one before: the most any values of theirs take.
    fn extent(capacities: impl IntoIterator<Item = usize>) -> usize {
        (capacities.into_iter())
            .fold(0, |end: usize, capacity| {
                end.next_multiple_of(ALIGNMENT) + capacity * size_of::<i32>()
            })
            .next_multiple_of(ALIGNMENT)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Cache, CacheSpec, Group, Keep, Kind, Limits, Pool, Request};
    use super::*;
    use furiosa_opt_models::tensor::axis;
    use furiosa_opt_models::tensor::parallel::Chip;

    axes![Envelope = 8, Tables = 64];

    /// The I32 words of `buffer`, read back once the writes submitted before it completed.
    async fn words(device: &mut Device, buffer: &HbmBuffer) -> io::Result<Vec<i32>> {
        let mut host = vec![0; buffer.size()];
        (buffer.to_host(&mut device.pdma).output(&mut host[..]).await).map_err(io::Error::other)?;
        Ok((host.as_chunks::<4>().0.iter())
            .map(|&word| i32::from_le_bytes(word))
            .collect())
    }

    /// Token IDs on the device for a request.
    async fn token_rows(device: &mut Device, ids: &[i32]) -> io::Result<Rows<i32, m![1]>> {
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        let buffer = HostBufferSlice::from(&bytes[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        Rows::new(&buffer, 0..ids.len())
    }

    /// Uploads words used as opaque staged BF16 payloads in this oracle.
    async fn word_buffer(device: &mut Device, values: &[i32]) -> io::Result<HbmBuffer> {
        let bytes: Vec<u8> = values.iter().flat_map(|word| word.to_le_bytes()).collect();
        HostBufferSlice::from(&bytes[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)
    }

    /// Each request's token IDs fill its call rows of the staged tokens, the rows past them hold
    /// token 0, the live count is the call's rows, and a read array's view leads with its values.
    #[test]
    fn stages_each_request_at_its_rows() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let mut device =
                Device::new(Topology { chips: 1, pes: 8 }).map_err(io::Error::other)?;
            let limits = Limits {
                window: 64,
                rows: Envelope::SIZE,
                prompt_slots: None,
                cache: CacheSpec {
                    pools: vec![Pool {
                        block: 16,
                        bytes: 64,
                    }],
                    groups: vec![Group {
                        pool: 0,
                        layers: (0..1).into(),
                        kind: Kind::Paged,
                        window: None,
                    }],
                },
                adapters: 0,
            };
            let cache = Cache::new(&device, &limits.cache, 4)?;
            let mut requests = Vec::new();
            for (block, ids) in [[11, 12, 13].as_slice(), &[21, 22]].into_iter().enumerate() {
                let bytes: Vec<u8> = ids.iter().flat_map(|id: &i32| id.to_le_bytes()).collect();
                let tokens = (HostBufferSlice::from(&bytes[..])
                    .to_hbm(&mut device.pdma)
                    .await)
                    .map_err(io::Error::other)?;
                let overrides = match block {
                    0 => vec![EmbeddingOverride::new(
                        1,
                        2,
                        word_buffer(&mut device, &[101]).await?,
                    )],
                    _ => vec![EmbeddingOverride::new(
                        0,
                        2,
                        word_buffer(&mut device, &[201, 202]).await?,
                    )],
                };
                requests.push(Request {
                    rows: vec![vec![u32::try_from(block).unwrap()]],
                    cached: 0,
                    tokens: Rows::new(&tokens, 0..ids.len())?,
                    keep: Keep::Last,
                    adapter: None,
                    positions: None,
                    mask: None,
                    overrides,
                });
            }
            let batch = Batch::<()>::new(&requests, &limits, &cache, &[], Some(2))?;
            let read = vec![5, 6, 7];
            let (staged, views) = batch
                .stage::<Envelope, Tables, Chip>(
                    &mut device,
                    &[(read.clone(), 70)],
                    (0, Table::Capacity),
                )
                .await?;
            let tokens = words(&mut device, &staged.tokens).await?;
            assert_eq!(tokens, [11, 12, 13, 21, 22, 0, 0, 0]);
            let count = words(&mut device, &staged.count.into_buffer()).await?;
            assert_eq!(count, [5]);
            let view = words(&mut device, &views[0]).await?;
            assert_eq!(view[..read.len()], read);
            assert_eq!(
                staged
                    .overrides
                    .iter()
                    .map(|replacement| (replacement.offset(), replacement.rows().size()))
                    .collect::<Vec<_>>(),
                [(1, 4), (3, 8)]
            );
            assert_eq!(words(&mut device, staged.overrides[0].rows()).await?, [101]);
            assert_eq!(
                words(&mut device, staged.overrides[1].rows()).await?,
                [201, 202]
            );
            Ok(())
        })
    }

    /// The paired call stages both attention groups once while keeping each cache history intact.
    #[test]
    fn stages_pair_histories_for_decode_and_prompt_rows() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let mut device =
                Device::new(Topology { chips: 1, pes: 8 }).map_err(io::Error::other)?;
            let limits = Limits {
                window: 64,
                rows: Envelope::SIZE,
                prompt_slots: None,
                cache: CacheSpec {
                    pools: vec![
                        Pool {
                            block: 16,
                            bytes: 64,
                        },
                        Pool {
                            block: 16,
                            bytes: 128,
                        },
                    ],
                    groups: vec![
                        Group {
                            pool: 0,
                            layers: (0..1).into(),
                            kind: Kind::Paged,
                            window: Some(32),
                        },
                        Group {
                            pool: 1,
                            layers: (1..2).into(),
                            kind: Kind::Paged,
                            window: None,
                        },
                    ],
                },
                adapters: 0,
            };
            let cache = Cache::new(&device, &limits.cache, 8)?;
            let requests = vec![
                Request {
                    rows: vec![vec![0], vec![1]],
                    cached: 0,
                    tokens: token_rows(&mut device, &[11]).await?,
                    keep: Keep::Last,
                    adapter: None,
                    positions: None,
                    mask: None,
                    overrides: Vec::new(),
                },
                Request {
                    rows: vec![vec![2, 3], vec![4, 5]],
                    cached: 16,
                    tokens: token_rows(&mut device, &[21, 22]).await?,
                    keep: Keep::All,
                    adapter: None,
                    positions: None,
                    mask: None,
                    overrides: Vec::new(),
                },
            ];
            let batch = Batch::<()>::new(&requests, &limits, &cache, &[], None)?;
            let first_attention = batch.operands::<
                Envelope,
                axis::Rows<16>,
                axis::Rows<32>,
                axis::Rows<1>,
                axis::Rows<1>,
                axis::Rows<1>,
                axis::Rows<1>,
                axis::Rows<4>,
            >(0, furiosa_opt_models::ops::attention::full::paged::Tiling::Adaptive)?;
            let second_attention = batch.operands::<
                Envelope,
                axis::Rows<16>,
                axis::Rows<32>,
                axis::Rows<1>,
                axis::Rows<1>,
                axis::Rows<1>,
                axis::Rows<1>,
                axis::Rows<4>,
            >(1, furiosa_opt_models::ops::attention::full::paged::Tiling::Adaptive)?;
            assert_ne!(first_attention, second_attention);
            let reads = [(vec![71, 72], 4)];
            let (staged, views) = batch
                .stage_pair::<Envelope, Tables, Tables, Chip>(
                    &mut device,
                    &reads,
                    Table::Blocks,
                    Table::Blocks,
                )
                .await?;

            let first_segments = staged.histories.0.segments.into_buffer();
            let first_blocks = staged.histories.0.blocks.into_buffer();
            let second_segments = staged.histories.1.segments.into_buffer();
            let second_blocks = staged.histories.1.blocks.into_buffer();
            assert_eq!(words(&mut device, &staged.tokens).await?[..3], [11, 21, 22]);
            assert_eq!(words(&mut device, &staged.count.into_buffer()).await?, [3]);
            assert_eq!(
                words(&mut device, &first_segments).await?[..10],
                [0, 1, 0, 0, 1, 1, 2, 16, 32, 2]
            );
            assert_eq!(
                words(&mut device, &second_segments).await?[..10],
                [0, 1, 0, 0, 1, 1, 2, 16, 32, 2]
            );
            let first_blocks = words(&mut device, &first_blocks).await?;
            let second_blocks = words(&mut device, &second_blocks).await?;
            assert_eq!(first_blocks[0], 0);
            assert_eq!(first_blocks[32..34], [2, 3]);
            assert_eq!(second_blocks[0], 1);
            assert_eq!(second_blocks[32..34], [4, 5]);
            assert_eq!(words(&mut device, &views[0]).await?[..2], [71, 72]);
            assert_eq!(batch.kept(), [0, 1, 2]);

            let mut missing_second = batch;
            missing_second.compact.truncate(1);
            let error = missing_second
                .stage_pair::<Envelope, Tables, Tables, Chip>(
                    &mut device,
                    &reads,
                    Table::Blocks,
                    Table::Blocks,
                )
                .await
                .err()
                .ok_or_else(|| io::Error::other("a missing paired group unexpectedly staged"))?;
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(error.to_string(), "second cache group is missing");
            Ok(())
        })
    }
}
