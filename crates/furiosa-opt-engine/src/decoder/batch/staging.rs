//! A call's compact histories, live row counts and extra read arrays in one buffer and transfer,
//! and its token rows at the compiled envelope, shared across staged cache groups.

use super::{Batch, Rows, compact::Table};
use furiosa_opt_models::modules::attention::key_value::History;
use furiosa_opt_models::ops::index::{copy, table::FIELDS};
use furiosa_opt_models::tensor::{memory::alias, scalar::Value};
use furiosa_opt_std::prelude::*;
use std::{borrow::Cow, collections::HashSet, io, ops::Range};

/// One cache group's history format and extra launch operands for [`Batch::stage_groups`].
pub struct GroupOperands<'a> {
    /// Index of the cache group in the decoder's spec and each request's block lists.
    pub group: usize,
    /// How much of the compact block table this launch reads.
    pub table: Table,
    /// Extra launch operands as values and capacities in I32 words.
    pub reads: &'a [(Vec<i32>, usize)],
}

/// A call's staged operands for at most `R` rows on chip layout `Chip`: its history of block tables
/// of `B` words, its live row count and its token rows.
pub struct Staged<R: AxisName, B: AxisName, Chip: M> {
    pub history: History<R, B, R, Chip>,
    pub count: Value<Chip>,
    /// One I32 token ID for each of the `R` rows, which the call's entry reads; rows past the
    /// live ones hold token 0.
    pub tokens: HbmBuffer,
}

/// One cache group's staged history, extra operands and its identity within the decoder cache.
pub struct StagedGroup<R: AxisName, B: AxisName, Chip: M> {
    /// Index of this group's history in the decoder's cache spec.
    pub group: usize,
    /// Staged token, live-count and history operands.
    pub staged: Staged<R, B, Chip>,
    /// Extra read views in the order supplied to [`GroupOperands::reads`].
    pub reads: Vec<HbmBuffer>,
}

/// One group's compact history and operand sources, validated before staging starts.
struct GroupPlan<'a> {
    group: usize,
    history: [Vec<i32>; 4],
    reads: &'a [(Vec<i32>, usize)],
}

impl<R: AxisName, B: AxisName, Chip: M> Staged<R, B, Chip> {
    /// Words of the history's segments, blocks, selected rows and extents at their compiled
    /// capacities.
    const fn history_capacities() -> [usize; 4] {
        [R::SIZE * FIELDS, B::SIZE, R::SIZE, 3]
    }
}

impl<A> Batch<'_, A> {
    /// Stages the call for at most `R` rows on chip layout `Chip`, plus `reads` (values and
    /// capacities in words) in one transfer, with a view of each; `table` forms the history of
    /// cache group `group`.
    pub async fn stage<R: AxisName, B: AxisName, Chip: M>(
        &self,
        device: &mut Device,
        reads: &[(Vec<i32>, usize)],
        (group, table): (usize, Table),
    ) -> io::Result<(Staged<R, B, Chip>, Vec<HbmBuffer>)> {
        let mut staged = self
            .stage_groups::<R, B, Chip>(
                device,
                &[GroupOperands {
                    group,
                    table,
                    reads,
                }],
            )
            .await?;
        let group = staged
            .pop()
            .unwrap_or_else(|| unreachable!("one group was staged"));
        Ok((group.staged, group.reads))
    }

    /// Stages several cache groups in one transfer and copies request tokens once. Each group
    /// gets its own history and read views; all staged values share the token buffer.
    pub async fn stage_groups<R: AxisName, B: AxisName, Chip: M>(
        &self,
        device: &mut Device,
        groups: &[GroupOperands<'_>],
    ) -> io::Result<Vec<StagedGroup<R, B, Chip>>> {
        if !matches!(Chip::SIZE, 1 | 2 | 4) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("staging has no compiled entry for {} chips", Chip::SIZE),
            ));
        }
        if Chip::SIZE != usize::from(device.topology().chips) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "staging chip count does not match the device topology",
            ));
        }
        if groups.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "staging has no cache groups",
            ));
        }
        let mut seen = HashSet::with_capacity(groups.len());
        if groups.iter().any(|group| !seen.insert(group.group)) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "staging repeats a cache group",
            ));
        }
        let live_rows = self
            .compact
            .first()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "call has no cache groups"))?
            .rows();
        if live_rows > R::SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "live rows exceed the compiled envelope",
            ));
        }
        let live = [i32::try_from(live_rows).map_err(io::Error::other)?];
        let plans = groups
            .iter()
            .map(|group| {
                let compact = self.compact.get(group.group).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "cache group is outside the call",
                    )
                })?;
                if compact.rows() != live_rows {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "cache groups have different live row counts",
                    ));
                }
                Ok(GroupPlan {
                    group: group.group,
                    history: compact.arrays::<R, B, R>(group.table)?,
                    reads: group.reads,
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let capacities = Staged::<R, B, Chip>::history_capacities();
        let written = plans
            .iter()
            .flat_map(|plan| plan.history.iter().map(Vec::as_slice))
            .chain([&live[..]])
            .zip(
                std::iter::repeat(capacities)
                    .take(groups.len())
                    .flatten()
                    .chain([1]),
            );
        let reads = plans.iter().flat_map(|plan| {
            plan.reads
                .iter()
                .map(|(values, words)| (&values[..], *words))
        });
        let staging = Staging::new(written, reads)?;
        let bytes = R::SIZE * Rows::<i32, m![1]>::bytes();
        // A lone request of the envelope's rows is read in place, sparing a copy launch.
        let lone = match &self.tokens[..] {
            [(tokens, _)] if tokens.buffer().size() == bytes => {
                Some(tokens.buffer().alias(..).map_err(io::Error::other)?)
            }
            _ => None,
        };
        let mut target = match lone {
            Some(_) => None,
            None => Some(HbmBuffer::alloc(device, bytes).map_err(io::Error::other)?),
        };
        // A row past the call's live tokens holds token 0: embedding reads every compiled row.
        let buffer = staging.to_hbm::<Chip>(device, target.as_mut()).await?;
        let mut ranges = staging.ranges.into_iter();
        let histories = (0..plans.len())
            .map(|_| history::<R, B, Chip>(&buffer, &mut ranges))
            .collect::<io::Result<Vec<_>>>()?;
        let count_range = ranges
            .next()
            .unwrap_or_else(|| unreachable!("the call stages one live count"));
        let mut views = Vec::with_capacity(plans.len());
        for plan in &plans {
            views.push(
                plan.reads
                    .iter()
                    .map(|_| {
                        let range = ranges
                            .next()
                            .unwrap_or_else(|| unreachable!("one staged range per read array"));
                        buffer.alias(range).map_err(io::Error::other)
                    })
                    .collect::<io::Result<Vec<_>>>()?,
            );
        }
        let tokens = match target {
            Some(target) => {
                let bytes = Rows::<i32, m![1]>::bytes();
                let mut targets = (self.tokens.iter())
                    .map(|(_, rows)| target.alias(rows.start * bytes..rows.end * bytes))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(io::Error::other)?;
                let sources = self.tokens.iter().map(|(tokens, _)| tokens.buffer());
                copy(&mut *device, sources.zip(&mut targets))?;
                target
            }
            None => {
                lone.unwrap_or_else(|| unreachable!("a call without a copy target reads in place"))
            }
        };
        plans
            .into_iter()
            .zip(histories)
            .zip(views)
            .map(|((plan, history), reads)| {
                Ok(StagedGroup {
                    group: plan.group,
                    staged: Staged {
                        history,
                        count: alias(&buffer, count_range.clone())?,
                        tokens: tokens.alias(..).map_err(io::Error::other)?,
                    },
                    reads,
                })
            })
            .collect()
    }
}

/// Binds one group's four history arrays from their consecutive ranges in the staged buffer.
fn history<Rows: AxisName, Blocks: AxisName, Chip: M>(
    buffer: &HbmBuffer,
    ranges: &mut impl Iterator<Item = Range<usize>>,
) -> io::Result<History<Rows, Blocks, Rows, Chip>> {
    let [segments, blocks, selected, extents] =
        <[_; 4]>::try_from(ranges.take(4).collect::<Vec<_>>())
            .unwrap_or_else(|_| unreachable!("a staged history has four arrays"));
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
    ) -> io::Result<Self> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        let arrays: Vec<_> = (written.into_iter().map(|array| (array, true)))
            .chain(read.into_iter().map(|array| (array, false)))
            .collect();
        if arrays
            .iter()
            .any(|&((values, capacity), _)| values.len() > capacity)
        {
            return Err(invalid("staged read values exceed their declared capacity"));
        }
        let bytes = Self::extent(arrays.iter().map(|&((_, capacity), _)| capacity))?;
        let mut ranges = Vec::with_capacity(arrays.len());
        let mut filled: Vec<Range<usize>> = Vec::new();
        let mut host = Vec::new();
        let mut next = 0_usize;
        for ((values, capacity), alone) in arrays {
            let start = align(next)?;
            let capacity_bytes = capacity
                .checked_mul(size_of::<i32>())
                .ok_or_else(|| invalid("staging array capacity overflows"))?;
            let range_end = start
                .checked_add(capacity_bytes)
                .ok_or_else(|| invalid("staging array extent overflows"))?;
            let range = start..range_end;
            let end = range
                .start
                .checked_add(size_of_val(values))
                .ok_or_else(|| invalid("staging values extent overflows"))?;
            next = if alone { range.end } else { end };
            ranges.push(range.clone());
            match filled.last_mut() {
                _ if values.is_empty() => continue,
                Some(last) if range.start - last.end < ALIGNMENT => {
                    let padding = range.start - last.end;
                    let host_end = host
                        .len()
                        .checked_add(padding)
                        .ok_or_else(|| invalid("staging host extent overflows"))?;
                    host.resize(host_end, 0);
                    last.end = end;
                }
                _ => filled.push(range.start..end),
            }
            let start = host.len();
            let host_end = start
                .checked_add(size_of_val(values))
                .ok_or_else(|| invalid("staging host extent overflows"))?;
            host.resize(host_end, 0);
            for (word, value) in host[start..].chunks_exact_mut(size_of::<i32>()).zip(values) {
                word.copy_from_slice(&value.to_le_bytes());
            }
        }
        Ok(Self {
            ranges,
            bytes,
            filled,
            host,
        })
    }

    /// Copies the values into a buffer of their own, a copy on each chip of `Chip`, with zeros
    /// over `zeroed` in the same transfer, which ends before the future does.
    async fn to_hbm<Chip: M>(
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
                Some(match Chip::SIZE {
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
    fn extent(capacities: impl IntoIterator<Item = usize>) -> io::Result<usize> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        let mut end = 0;
        for capacity in capacities {
            let start = align(end)?;
            let bytes = capacity
                .checked_mul(size_of::<i32>())
                .ok_or_else(|| invalid("staging array capacity overflows"))?;
            end = start
                .checked_add(bytes)
                .ok_or_else(|| invalid("staging array extent overflows"))?;
        }
        align(end)
    }
}

fn align(bytes: usize) -> io::Result<usize> {
    bytes
        .checked_add(ALIGNMENT - 1)
        .map(|bytes| bytes / ALIGNMENT * ALIGNMENT)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "staging extent overflows"))
}

#[cfg(test)]
mod tests {
    use super::super::super::{
        Cache, CacheSpec, Group, Keep, Kind, LayerSet, Limits, Pool, Request,
    };
    use super::*;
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

    /// Each request's token IDs fill its call rows of the staged tokens, the rows past them hold
    /// token 0, the live count is the call's rows, and a read array's view leads with its values.
    #[test]
    fn stages_each_request_at_its_rows() -> io::Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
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
                        layers: LayerSet::contiguous(0..1),
                        kind: Kind::Paged { window: None },
                    }],
                },
                adapters: 0,
                input_override_width: None,
                stage_input_width: None,
            };
            let cache = Cache::new(&device, &limits.cache, 4)?;
            let mut requests = Vec::new();
            for (block, ids) in [[11, 12, 13].as_slice(), &[21, 22]].into_iter().enumerate() {
                let bytes: Vec<u8> = ids.iter().flat_map(|id: &i32| id.to_le_bytes()).collect();
                let tokens = (HostBufferSlice::from(&bytes[..])
                    .to_hbm(&mut device.pdma)
                    .await)
                    .map_err(io::Error::other)?;
                requests.push(Request {
                    rows: vec![vec![u32::try_from(block).unwrap()]],
                    cached: 0,
                    tokens: Rows::new(&tokens, 0..ids.len())?,
                    keep: Keep::Last,
                    adapter: None,
                    positions: None,
                    mask: None,
                    overrides: Vec::new(),
                });
            }
            let batch = Batch::<()>::new(&requests, &limits, &cache, &[])?;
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
            Ok(())
        })
    }
}
