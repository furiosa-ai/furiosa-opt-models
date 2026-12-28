//! Mistral-NeMo on two chips: a call's rows in launches of the whole model.
//!
//! - A launch attends one prompt chunk, or rows that each attend alone over their history.
//! - A request's rows run in position order, so a later launch reads the keys and values that an
//!   earlier one wrote.

use super::batch::{Appended, place};
use super::{Cache, Limits, Output, Plan, Root, Rows, Tiling, Tree, cache};
use crate::tensor::{Dtype, alias};
use crate::{Error, model::forward};
use furiosa_opt_kernels::Optimized;
use furiosa_opt_kernels::models::decoder::mistral::nemo::{
    AttnBlocks, AttnPages, AttnWindows, Chips, DEPTH, ForCausalLM, Input, LocalKvHeads, MaxRows,
    THETA, Wide,
};
use furiosa_opt_kernels::models::decoder::mistral::{Groups, Head};
use furiosa_opt_kernels::ops::functional::attention::full::paged::{
    self, Items, ReachRows, Waves, WideTime128,
};
use furiosa_opt_kernels::ops::functional::rotary::Rotation;
use furiosa_opt_kernels::ops::primitives::copy::copy;
use furiosa_opt_kernels::tensor::cache::Block;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::convert::Infallible;
use std::ops::Range;

/// Positions a prompt chunk reaches at most.
const REACH: usize = AttnWindows::SIZE * 512;

/// Positions a row that attends alone reaches at most: a wave holds one row of as many keys.
pub(crate) const WINDOW: usize = 32768;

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
}

type Planned = paged::Plan<f8e4m3>;

/// The work items of `rows`, each a launch row's cached positions and its request's blocks.
fn items<'a>(rows: impl IntoIterator<Item = (usize, &'a [u32])>, tiling: Tiling) -> Planned {
    let (mut segments, mut ids) = (Vec::new(), Vec::<i32>::new());
    for (row, (cached, blocks)) in rows.into_iter().enumerate() {
        let blocks = &blocks[..(cached + 1).div_ceil(Block::SIZE)];
        segments.push([row, 1, cached, ids.len(), blocks.len()].map(|field| field as i32));
        ids.extend(blocks.iter().map(|&id| id as i32));
        ids.resize(ids.len().next_multiple_of(RUN), 0);
    }
    Planned::new_records::<LocalKvHeads, Groups, Head, Waves<64>, ReachRows<Wide>, WideTime128>(
        &segments, &ids, tiling,
    )
}

/// BF16 values as the words that hold them.
fn words(values: &[bf16]) -> Vec<i32> {
    (values.chunks_exact(2))
        .map(|pair| (u32::from(pair[0].to_bits()) | u32::from(pair[1].to_bits()) << 16) as i32)
        .collect()
}

/// The host's values of one launch.
struct Staged {
    /// The launch's rows as a request and a range of its rows, in launch row order.
    rows: Vec<(usize, Range<usize>)>,
    /// The arrays an [`Input`] binds after its tokens, as values and capacities in words.
    arrays: Vec<(Vec<i32>, usize)>,
    /// The indices into the call's kept rows that the launch returns, in its order.
    kept: Vec<usize>,
}

impl Staged {
    fn new(work: Work, requests: &[&Appended], kept: &[usize], tiling: Tiling) -> Self {
        let (rows, chunk) = match work {
            Work::Chunk(at) => (vec![(at, 0..requests[at].rows.len())], Some(requests[at])),
            Work::Alone(rows) => (rows, None),
        };
        let each = || {
            (rows.iter()).flat_map(|(at, range)| {
                let request = requests[*at];
                range.clone().map(move |row| (request, row))
            })
        };
        let slots = each().map(|(request, row)| {
            let position = request.cached + row;
            let block = request.blocks[position / Block::SIZE] as i32;
            block * AttnBlocks::BLOCK_STRIDE
                + (position % Block::SIZE) as i32 * AttnBlocks::ROW_STRIDE
        });
        let (low, high): (Vec<_>, Vec<_>) = each()
            .map(|(request, row)| Rotation::<Head>::coefficients(request.cached + row, THETA))
            .unzip();
        let (selected, kept): (Vec<i32>, Vec<usize>) = (each().enumerate())
            .flat_map(|(at, (request, row))| {
                let row = request.rows.start + row;
                (kept.iter().enumerate())
                    .filter(move |&(_, &kept)| kept == row)
                    .map(move |(index, _)| (at as i32, index))
            })
            .unzip();
        // A launch reads one valid work item even when its rows are a chunk.
        let items = match chunk {
            Some(_) => items([(0, &[0][..])], tiling),
            None => items(
                each().map(|(request, row)| (request.cached + row, &request.blocks[..])),
                tiling,
            ),
        };
        let blocks: Vec<i32> = (chunk.iter())
            .flat_map(|request| &request.blocks)
            .map(|&id| id as i32 * AttnBlocks::BLOCK_STRIDE)
            .collect();
        let (causal, history) = chunk.map_or((0, 0), |c| (c.rows.len(), c.cached));
        let turns = MaxRows::SIZE * Head::SIZE / 2;
        let count = selected.len() as i32;
        let mut picked = selected;
        picked.resize(MaxRows::SIZE, 0);
        let arrays = [
            (vec![each().count() as i32], 1),
            (vec![count], 1),
            (picked, MaxRows::SIZE),
            (words(&low.concat()), turns),
            (words(&high.concat()), turns),
            (slots.collect(), MaxRows::SIZE),
            (vec![causal as i32], 1),
            (vec![history as i32], 1),
            (blocks, REACH / Block::SIZE),
            ((0..REACH as i32).collect(), REACH),
        ]
        .into_iter()
        .chain((items.reads()).map(|(values, capacity)| (values.to_vec(), capacity)))
        .collect();
        Self { rows, arrays, kept }
    }

    /// The launch's operands on the device, its tokens copied from `ids`, each request's.
    async fn bind(&self, device: &mut Device, ids: &[&Rows<i32, m![1]>]) -> Result<Input, Error> {
        const WORD: usize = size_of::<i32>();
        // A row past the live ones reads token 0.
        let zeros = (vec![0; MaxRows::SIZE], MaxRows::SIZE);
        let tokens = place::<Chips>(device, &[zeros]).await?.remove(0);
        let mut start = 0;
        let mut pairs = Vec::with_capacity(self.rows.len());
        for (at, range) in &self.rows {
            let end = start + range.len();
            let part = |buffer: &HbmBuffer, rows: Range<usize>| {
                (buffer.alias(rows.start * WORD..rows.end * WORD)).map_err(Error::device("batch"))
            };
            pairs.push((
                part(ids[*at].buffer(), range.clone())?,
                part(&tokens, start..end)?,
            ));
            start = end;
        }
        copy(
            &mut *device,
            pairs.iter_mut().map(|(from, to)| (&*from, to)),
        )?;
        let mut views = place::<Chips>(device, &self.arrays).await?.into_iter();
        let mut next = || {
            Ok(views
                .next()
                .unwrap_or_else(|| unreachable!("a view an array")))
        };
        Ok(Input {
            tokens: alias(&tokens, ..)?,
            live: alias(&next()?, ..)?,
            selected: (alias(&next()?, ..)?, alias(&next()?, ..)?),
            rotation: (alias(&next()?, ..)?, alias(&next()?, ..)?),
            slots: alias(&next()?, ..)?,
            pages: AttnPages {
                rows: alias(&next()?, ..)?,
                history: alias(&next()?, ..)?,
                blocks: alias(&next()?, ..)?,
                positions: alias(&next()?, ..)?,
            },
            items: Items::bind(next)?,
        })
    }
}

/// Mistral-NeMo writes the selected rows' tokens and caches keys and values in E4M3.
impl Root for ForCausalLM {
    type Size = Self;
    type Scalar = i32;
    type Row = m![1];
    type Selected = m![MaxRows];
    type Adapting = Infallible;
    const OUTPUT: Output = Output::Tokens;
    const CHIPS: usize = Chips::SIZE;
    const CACHE: Dtype = Dtype::F8E4M3;

    fn limits(_: Tiling) -> Limits {
        Limits {
            window: WINDOW,
            rows: MaxRows::SIZE,
            prompt_slots: None,
            cache: vec![cache::Spec::Paged {
                layers: (0..DEPTH).collect(),
                block_size: Block::SIZE,
                block_bytes: AttnBlocks::BLOCK_STRIDE as usize,
                window: cache::Window::Full,
            }],
            adapters: None,
        }
    }

    async fn call(
        &self,
        device: &mut Device,
        caches: &[&Cache],
        batch: Plan<'_, Tree<Self>>,
        tiling: Tiling,
    ) -> Result<Rows<i32, m![1]>, Error> {
        const WORD: usize = size_of::<i32>();
        let &[cache] = caches else {
            unreachable!("a planned call holds the one cache its limits list");
        };
        let mut blocks = cache.lend(|layers| {
            let layers = (layers.iter())
                .map(|layer| layer.alias(..).map_err(cache::device_error))
                .collect::<Result<Vec<_>, _>>()?;
            AttnBlocks::from_buffers(layers).map_err(Error::from)
        })?;
        let (requests, ids): (Vec<_>, Vec<_>) = batch.requests(0).unzip();
        let works = Work::split(requests.iter().map(|r| (r.rows.len(), r.cached)), tiling);
        let returned = batch.kept().len();
        let output =
            HbmBuffer::alloc(device, returned.max(1) * WORD).map_err(Error::device("decoder"))?;
        for work in works {
            let staged = Staged::new(work, &requests, batch.kept(), tiling);
            let input = staged.bind(device, &ids).await?;
            let mut tokens: HbmTensor<i32, Chips, m![MaxRows]> =
                DeviceOutput::alloc(device).map_err(Error::device("decoder"))?;
            launch(
                forward,
                (&mut *device, &Optimized(self), (&input, &mut *blocks)),
            )
            .output(&mut tokens)
            .submit()
            .accepted()
            .map(drop)
            .map_err(Error::device("decoder"))?;
            let tokens = tokens.into_buffer();
            let mut pairs = (staged.kept.iter().enumerate())
                .map(|(from, &to)| {
                    let word = |at: usize| at * WORD..(at + 1) * WORD;
                    Ok((tokens.alias(word(from))?, output.alias(word(to))?))
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(Error::device("decoder"))?;
            copy(
                &mut *device,
                pairs.iter_mut().map(|(from, to)| (&*from, to)),
            )?;
        }
        Rows::new(&output, 0..returned)
    }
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
                    let planned = items((0..rows).map(|_| (keys - 1, &blocks[..])), tiling);
                    let held = planned.reads().all(|(values, words)| values.len() <= words);
                    assert!(held, "{rows} rows of {keys} keys, {tiling:?}");
                }
            }
        }
    }
}
