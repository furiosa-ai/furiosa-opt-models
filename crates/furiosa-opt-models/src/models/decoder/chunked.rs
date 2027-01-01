//! Decoders whose launches each attend one prompt chunk, or rows that each attend alone over their
//! history: Mistral-NeMo, on two chips.

use super::metadata::{Launch, Metadata, Packed, Request};
use super::paged_pack::{Bind, Packing, Tiling};
use super::{Cache, Check, Entry, Kind, Limits, Program, cache};
use crate::Error;
use crate::checkpoint::{Load, Transfer};
use crate::models::packed::Array;
use crate::models::{parameters, submit, typed};
use crate::rotary::{PairFrequencies, turns};
use crate::tensor::{Dtype, Tensor, alias, host};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::Input;
use furiosa_opt_kernels::models::decoder::mistral::nemo::{
    AttnBlocks, AttnPages, AttnWindows, Chips, DEPTH, LocalKvHeads, MaxRows, Operands, THETA,
    Tokens, Wide,
};
use furiosa_opt_kernels::models::decoder::mistral::{Groups, Head};
use furiosa_opt_kernels::models::decoder::paged::{ReachRows, Waves, WideTime128};
use furiosa_opt_kernels::tensor::cache::Block;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

/// Positions a prompt chunk reaches at most.
const REACH: usize = AttnWindows::SIZE * 512;

/// Positions a row that attends alone reaches at most: a wave holds one row of as many keys.
const WINDOW: usize = 32768;

/// Block IDs a row reads in one run.
const RUN: usize = 16;

/// One launch's rows.
#[derive(Debug, PartialEq)]
enum Work {
    /// All rows of request `.0`, as one prompt chunk.
    Chunk(usize),
    /// Rows that attend alone: a request and a range of its rows.
    Alone(Vec<(usize, Range<usize>)>),
}

impl Work {
    /// The launches of `requests`, given as their rows and cached positions.
    fn split(requests: impl IntoIterator<Item = (usize, usize)>, tiling: Tiling) -> Vec<Self> {
        let (mut chunks, mut alone) = (Vec::new(), Vec::new());
        let (mut group, mut rows, mut longest) = (Vec::new(), 0, 0);
        for (at, (len, cached)) in requests.into_iter().enumerate() {
            if len > 1 && cached + len <= REACH && tiling == Tiling::Adaptive {
                chunks.push(Self::Chunk(at));
                continue;
            }
            let mut start = 0;
            while start < len {
                longest = longest.max(cached + len);
                let room = Self::most(longest).saturating_sub(rows);
                if room == 0 {
                    alone.push(Self::Alone(std::mem::take(&mut group)));
                    (rows, longest) = (0, 0);
                    continue;
                }
                let end = len.min(start + room);
                group.push((at, start..end));
                rows += end - start;
                start = end;
            }
        }
        if !group.is_empty() {
            alone.push(Self::Alone(group));
        }
        chunks.append(&mut alone);
        chunks
    }

    /// The rows of at most `keys` keys that a launch's 64 waves hold.
    fn most(keys: usize) -> usize {
        Wide::SIZE * REACH / keys.next_power_of_two().max(REACH)
    }

    /// The launch, after the arrays it reads.
    fn stage(self, packed: &Packed<'_>, tiling: Tiling) -> (Vec<Array>, Launch) {
        let requests = packed.requests(0);
        let (rows, chunk) = match self {
            Self::Chunk(at) => (vec![(at, 0..requests[at].rows.len())], Some(&requests[at])),
            Self::Alone(rows) => (rows, None),
        };
        let each = || {
            (rows.iter()).flat_map(|(at, range)| {
                let request: &Request<'_> = &requests[*at];
                range.clone().map(move |row| (request, row))
            })
        };
        let slots = each().map(|(request, row)| {
            let position = request.cached + row;
            let block = request.blocks[position / Block::SIZE] as usize;
            (block * AttnBlocks::BLOCK_BYTES + position % Block::SIZE * AttnBlocks::ROW_BYTES)
                as i32
        });
        let pairs = PairFrequencies::<Head>::rounded(THETA);
        let (low, high): (Vec<_>, Vec<_>) = each()
            .map(|(request, row)| <(_, _)>::from(turns(pairs.pairs(), request.cached + row)))
            .unzip();
        let kept = packed.kept(each().map(|(request, row)| request.rows.start + row));
        // A launch reads one valid work item even when its rows are a chunk.
        let items = match chunk {
            Some(_) => items([(0, &[0][..])], tiling),
            None => items(
                each().map(|(request, row)| (request.cached + row, request.blocks)),
                tiling,
            ),
        };
        let blocks = (chunk.iter())
            .flat_map(|request| request.blocks)
            .map(|&id| (id as usize * AttnBlocks::BLOCK_BYTES) as i32);
        let (causal, history) = chunk.map_or((0, 0), |c| (c.rows.len(), c.cached));
        let turns = MaxRows::SIZE * Head::SIZE / 2;
        let mut picked: Vec<_> = kept.iter().map(|&(at, _)| at as i32).collect();
        picked.resize(MaxRows::SIZE, 0);
        let arrays = [
            (vec![0; MaxRows::SIZE], MaxRows::SIZE),
            (vec![each().count() as i32], 1),
            (vec![kept.len() as i32], 1),
            (picked, MaxRows::SIZE),
            (Metadata::bf16_words(&low.concat()), turns),
            (Metadata::bf16_words(&high.concat()), turns),
            (slots.collect(), MaxRows::SIZE),
            (vec![causal as i32], 1),
            (vec![history as i32], 1),
            (blocks.collect(), REACH / Block::SIZE),
            ((0..REACH as i32).collect(), REACH),
        ]
        .into_iter()
        .chain((items.reads()).map(|(values, capacity)| (values.to_vec(), capacity)))
        .collect();
        // The launch writes the selected rows' tokens one after another.
        let kept = kept.iter().map(|&(_, index)| index).enumerate().collect();
        packed.launch(arrays, rows, kept)
    }
}

/// The work items of `rows`, each a launch row's cached positions and its request's blocks.
fn items<'a>(rows: impl IntoIterator<Item = (usize, &'a [u32])>, tiling: Tiling) -> Packing {
    let (mut segments, mut ids) = (Vec::new(), Vec::<i32>::new());
    for (row, (cached, blocks)) in rows.into_iter().enumerate() {
        let blocks = &blocks[..(cached + 1).div_ceil(Block::SIZE)];
        segments.push([row, 1, cached, ids.len(), blocks.len()].map(|field| field as i32));
        ids.extend(blocks.iter().map(|&id| id as i32));
        ids.resize(ids.len().next_multiple_of(RUN), 0);
    }
    Packing::new::<LocalKvHeads, Groups, Head, Waves<64>, ReachRows<Wide>, WideTime128, f8e4m3>(
        &segments, &ids, tiling,
    )
}

impl Entry {
    /// Mistral-NeMo, launched by the kernel `K`.
    pub(crate) const fn chunked<K>(
        architecture: &'static str,
        size: &'static str,
        check: Check,
    ) -> Self
    where
        K: Transfer<In<Dram> = K> + DeviceSend + Send + Sync + 'static,
        K::In<host::Storage>: Load + 'static,
        K::In<host::Dram>: Send + Sync + 'static,
        for<'i, 'c> K:
            Module<(&'i Input<Operands, MaxRows, Chips>, &'c mut AttnBlocks), Output = Tokens>,
    {
        Self {
            architecture,
            size,
            chips: <K as Module<(&Input<Operands, MaxRows, Chips>, &mut AttnBlocks)>>::TOPOLOGY
                .chips as usize,
            scope: "",
            check,
            quantizes: false,
            program: Program {
                kind: Kind::Tokens,
                kv_cache: Dtype::F8E4M3,
                limits: |_| Limits {
                    window: WINDOW,
                    rows: MaxRows::SIZE,
                    prompt_slots: None,
                    cache: vec![cache::Spec::paged(
                        (0..DEPTH).collect(),
                        AttnBlocks::BLOCK_BYTES,
                        cache::Window::Full,
                    )],
                    adapters: None,
                },
                adapter: None,
                pack: |packed, batch_invariant| {
                    let tiling = match batch_invariant {
                        true => Tiling::Fixed,
                        false => Tiling::Adaptive,
                    };
                    let requests =
                        (packed.requests(0).iter()).map(|own| (own.rows.len(), own.cached));
                    let works = Work::split(requests, tiling).into_iter();
                    Ok(works.map(|work| work.stage(packed, tiling)).collect())
                },
                ops: const { &parameters::Ops::tree::<K, ()>() },
                forward: forward::<K>,
            },
        }
    }
}

fn forward<K>(
    parameters: &dyn Any,
    device: &mut Device,
    ids: &HbmBuffer,
    metadata: &Metadata,
    caches: &mut [&mut Cache],
) -> Result<Tensor, Error>
where
    K: DeviceSend + 'static,
    for<'i, 'c> K:
        Module<(&'i Input<Operands, MaxRows, Chips>, &'c mut AttnBlocks), Output = Tokens>,
{
    let (kernel, _) = typed::<(K, Arc<()>)>(parameters);
    let [cache] = caches else {
        unreachable!("a packed call holds the caches its limits list")
    };
    // SAFETY: the metadata of a call holds no block ID outside its cache.
    let blocks = cache.blocks_mut(|layers| unsafe { AttnBlocks::from_buffers(layers) })?;
    metadata.run::<i32, m![1]>(device, ids, |device, tokens, _, mut views| {
        // A launch's operands, in the order `Work::stage` lists them.
        let views = &mut views;
        let input = Input {
            tokens: alias(tokens, ..)?,
            live: Bind::bind(views)?,
            attention: Operands {
                selected: (Bind::bind(views)?, Bind::bind(views)?),
                rotation: (Bind::bind(views)?, Bind::bind(views)?),
                slots: Bind::bind(views)?,
                pages: AttnPages {
                    rows: Bind::bind(views)?,
                    history: Bind::bind(views)?,
                    blocks: Bind::bind(views)?,
                    positions: Bind::bind(views)?,
                },
                items: Bind::bind(views)?,
            },
        };
        let mut chosen: Tokens = DeviceOutput::alloc(device)?;
        submit(device, kernel, (&input, &mut *blocks), &mut chosen)?;
        Ok(chosen.into_buffer())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every row runs once, a request's rows in order, within what a launch holds.
    #[test]
    fn splits_a_call_into_launches() {
        let alone = |rows: &[(usize, Range<usize>)]| Work::Alone(rows.to_vec());
        let split =
            |requests: &[(usize, usize)]| Work::split(requests.iter().copied(), Tiling::Adaptive);
        assert_eq!(
            split(&[(1, 9), (1, 0), (2, 0)]),
            [Work::Chunk(2), alone(&[(0, 0..1), (1, 0..1)]),]
        );
        // A prompt past a chunk's reach runs its rows alone, fewer a launch as they grow longer.
        assert_eq!(
            split(&[(300, REACH)]),
            [
                alone(&[(0, 0..128)]),
                alone(&[(0, 128..256)]),
                alone(&[(0, 256..300)]),
            ]
        );
        // A long row after short ones starts a launch of its own.
        assert_eq!(
            split(&[(200, REACH - 200 + 1), (1, WINDOW - 1)]),
            [
                alone(&[(0, 0..128)]),
                alone(&[(0, 128..200)]),
                alone(&[(1, 0..1)]),
            ]
        );
    }

    /// The work items of any launch fit the compiled envelope.
    #[test]
    fn holds_the_rows_of_every_launch() {
        let blocks = vec![0; WINDOW / Block::SIZE];
        for keys in [1, 16, 256, 257, 1536, REACH, REACH + 1, 2 * REACH, WINDOW] {
            for rows in [1, 7, 64, Work::most(keys)] {
                let rows = rows.min(Work::most(keys));
                for tiling in [Tiling::Adaptive, Tiling::Fixed] {
                    let packing = items((0..rows).map(|_| (keys - 1, &blocks[..])), tiling);
                    let held = packing.reads().all(|(values, words)| values.len() <= words);
                    assert!(held, "{rows} rows of {keys} keys, {tiling:?}");
                }
            }
        }
    }
}
