//! Decoders of a sliding and a full attention group over launches of a few rows.
//!
//! - A call's rows fill launches in call order, so a later launch reads the keys and values that an
//!   earlier one wrote.
//! - Each row brings its own cache slot and history: the blocks of the positions it attends.

use super::batch::{Appended, place};
use super::{Cache, Limits, Output, Plan, Root, Rows, Tiling, Tree, cache};
use crate::tensor::alias;
use crate::{Error, model::forward};
use furiosa_opt_kernels::Optimized;
use furiosa_opt_kernels::models::decoder::BlockIndex;
use furiosa_opt_kernels::models::decoder::muse_glimmer::{
    self, FULL, FullWindows, Head, KvHeads, ORDER, SLIDING, SlidingWindows, THETA, WINDOW,
};
use furiosa_opt_kernels::models::decoder::rows::{Capacity, Reads};
use furiosa_opt_kernels::modules::generic::Branch;
use furiosa_opt_kernels::ops::functional::attention::gqa;
use furiosa_opt_kernels::ops::functional::attention::table::PADDING_BIAS;
use furiosa_opt_kernels::ops::functional::rotary::Rotation;
use furiosa_opt_kernels::ops::primitives::copy::copy;
use furiosa_opt_kernels::tensor::cache::{Block, Blocks};
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::convert::Infallible;
use std::ops::Range;

const WORD: usize = size_of::<i32>();

/// Values and their capacity in words.
type Array = (Vec<i32>, usize);

/// Runs of rows, each a request and a range of its appended rows, in launch row order.
type Runs = Vec<(usize, Range<usize>)>;

/// The launches of requests of `lens` rows.
fn split(lens: impl Iterator<Item = usize>) -> Vec<Runs> {
    let rows: Vec<_> = (lens.enumerate())
        .flat_map(|(at, len)| (0..len).map(move |row| (at, row..row + 1)))
        .collect();
    rows.chunks(Capacity::SIZE).map(<[_]>::to_vec).collect()
}

/// Token IDs of `runs` at the envelope `capacity`, copied from `ids`, each request's; a row past
/// them reads token 0.
pub(super) async fn tokens<Chips: M>(
    device: &mut Device,
    ids: &[&Rows<i32, m![1]>],
    runs: &[(usize, Range<usize>)],
    capacity: usize,
) -> Result<HbmBuffer, Error> {
    let tokens = place::<Chips>(device, &[(vec![0; capacity], capacity)])
        .await?
        .remove(0);
    let part = |buffer: &HbmBuffer, rows: Range<usize>| {
        (buffer.alias(rows.start * WORD..rows.end * WORD)).map_err(Error::device("batch"))
    };
    let mut start = 0;
    let mut pairs = Vec::with_capacity(runs.len());
    for (at, range) in runs {
        let end = start + range.len();
        pairs.push((
            part(ids[*at].buffer(), range.clone())?,
            part(&tokens, start..end)?,
        ));
        start = end;
    }
    copy(device, pairs.iter_mut().map(|(from, to)| (&*from, to)))?;
    Ok(tokens)
}

/// The kept rows among `rows`, a launch's rows as call rows: each one's launch row and its index in
/// the call's `kept` ones.
pub(super) fn selected(
    rows: impl Iterator<Item = usize>,
    kept: &[usize],
) -> (Vec<i32>, Vec<usize>) {
    (rows.enumerate())
        .flat_map(|(at, row)| {
            (kept.iter().enumerate())
                .filter(move |&(_, &kept)| kept == row)
                .map(move |(index, _)| (at as i32, index))
        })
        .unzip()
}

/// Copies tokens of a launch to the call's `output`, `pairs` of a word of each.
pub(super) fn keep(
    device: &mut Device,
    tokens: &HbmBuffer,
    output: &HbmBuffer,
    pairs: impl Iterator<Item = (usize, usize)>,
) -> Result<(), Error> {
    let word = |at: usize| at * WORD..(at + 1) * WORD;
    let mut pairs = pairs
        .map(|(from, to)| Ok((tokens.alias(word(from))?, output.alias(word(to))?)))
        .collect::<Result<Vec<_>, _>>()
        .map_err(Error::device("decoder"))?;
    copy(device, pairs.iter_mut().map(|(from, to)| (&*from, to)))?;
    Ok(())
}

/// BF16 values as the words that hold them.
pub(super) fn words(values: &[bf16]) -> Vec<i32> {
    (values.chunks_exact(2))
        .map(|pair| (u32::from(pair[0].to_bits()) | u32::from(pair[1].to_bits()) << 16) as i32)
        .collect()
}

/// The arrays of [`Reads`] for `rows`, each a position and its request's blocks, whose layers cache
/// `K` heads of `H` features and attend `window` positions, the row's own among them.
fn reads<K: AxisName, H: AxisName, W: AxisName>(
    rows: &[(usize, &[u32])],
    window: usize,
) -> [Array; 5] {
    let (blocks, keys) = (W::SIZE * BlockIndex::SIZE, W::SIZE * gqa::Cache::SIZE);
    let block = |id: u32| id as i32 * Blocks::<K, H>::BLOCK_STRIDE;
    let mut slots = vec![0; Capacity::SIZE];
    let mut table = vec![0; Capacity::SIZE * blocks];
    let mut lengths = vec![0; Capacity::SIZE * W::SIZE];
    let mut bias = vec![PADDING_BIAS.to_bits() as i32; Capacity::SIZE * keys];
    let mut rest = vec![0; Capacity::SIZE];
    for (at, &(position, ids)) in rows.iter().enumerate() {
        let (own, offset) = (position / Block::SIZE, position % Block::SIZE);
        slots[at] = block(ids[own]) + offset as i32 * Blocks::<K, H>::ROW_STRIDE;
        let first = (position + 1).saturating_sub(window);
        let held = &ids[first / Block::SIZE..=own];
        for (entry, &id) in table[at * blocks..].iter_mut().zip(held) {
            *entry = block(id);
        }
        for (length, run) in (lengths[at * W::SIZE..].iter_mut()).zip(held.chunks(BlockIndex::SIZE))
        {
            *length = run.len() as i32;
        }
        let start = first / Block::SIZE * Block::SIZE;
        bias[at * keys..][first - start..=position - start].fill(0);
        rest[at] = ((held.len() - 1) / BlockIndex::SIZE) as i32;
    }
    [slots, table, lengths, bias, rest].map(|values| {
        let words = values.len();
        (values, words)
    })
}

/// The next five of `views` as one group's [`Reads`].
fn bind<W: AxisName>(views: &mut impl Iterator<Item = HbmBuffer>) -> Result<Reads<W>, Error> {
    let mut next = || {
        views
            .next()
            .unwrap_or_else(|| unreachable!("a view an array"))
    };
    Ok(Reads {
        slots: alias(&next(), ..)?,
        blocks: alias(&next(), ..)?,
        lengths: alias(&next(), ..)?,
        bias: alias(&next(), ..)?,
        rest: alias(&next(), ..)?,
    })
}

/// A cache's layers as a view each.
fn layers<K: AxisName, H: AxisName, const N: usize>(
    buffers: &[HbmBuffer],
) -> Result<[Blocks<K, H>; N], Error> {
    let blocks = (buffers.iter())
        .map(|layer| {
            let layer = layer.alias(..).map_err(cache::device_error)?;
            Blocks::from_buffers([layer]).map_err(Error::from)
        })
        .collect::<Result<Vec<_>, Error>>()?;
    Ok((blocks.try_into().ok()).unwrap_or_else(|| unreachable!("the limits list {N} layers")))
}

/// The layers of `branch` in `order`, as one cache of `K` heads of `H` features.
fn spec<K: AxisName, H: AxisName>(
    order: &[Branch],
    branch: Branch,
    window: cache::Window,
) -> cache::Spec {
    cache::Spec::Paged {
        layers: (0..order.len()).filter(|&at| order[at] == branch).collect(),
        block_size: Block::SIZE,
        block_bytes: Blocks::<K, H>::BLOCK_STRIDE as usize,
        window,
    }
}

/// Muse Glimmer writes each row's token; its sliding and full layers cache apart.
impl Root for muse_glimmer::ForCausalLM {
    type Size = Self;
    type Scalar = i32;
    type Row = m![1];
    type Selected = m![Capacity];
    type Adapting = Infallible;
    const OUTPUT: Output = Output::Tokens;
    const CHIPS: usize = 1;

    fn limits(_: Tiling) -> Limits {
        let sliding = cache::Window::Sliding(WINDOW);
        Limits {
            window: FullWindows::SIZE * gqa::Cache::SIZE,
            rows: FullWindows::SIZE * gqa::Cache::SIZE,
            prompt_slots: None,
            cache: vec![
                spec::<KvHeads, Head>(ORDER, Branch::First, sliding),
                spec::<KvHeads, Head>(ORDER, Branch::Second, cache::Window::Full),
            ],
            adapters: None,
        }
    }

    async fn call(
        &self,
        device: &mut Device,
        caches: &[&Cache],
        batch: Plan<'_, Tree<Self>>,
        _: Tiling,
    ) -> Result<Rows<i32, m![1]>, Error> {
        let &[sliding, full] = caches else {
            unreachable!("a planned call holds the two caches its limits list");
        };
        let mut sliding = sliding.lend(layers::<KvHeads, Head, SLIDING>)?;
        let mut full = full.lend(layers::<KvHeads, Head, FULL>)?;
        let (own, ids): (Vec<&Appended>, Vec<_>) = batch.requests(0).unzip();
        let other: Vec<&Appended> = batch.requests(1).map(|(request, _)| request).collect();
        let returned = batch.kept().len();
        let output =
            HbmBuffer::alloc(device, returned.max(1) * WORD).map_err(Error::device("decoder"))?;
        for runs in split(own.iter().map(|request| request.rows.len())) {
            let rows = |requests: &[&'_ Appended]| -> Vec<(usize, Vec<u32>)> {
                (runs.iter())
                    .map(|(at, range)| {
                        let request = requests[*at];
                        (request.cached + range.start, request.blocks.clone())
                    })
                    .collect()
            };
            let (first, second) = (rows(&own), rows(&other));
            fn borrow(rows: &[(usize, Vec<u32>)]) -> Vec<(usize, &[u32])> {
                (rows.iter()).map(|(at, ids)| (*at, &ids[..])).collect()
            }
            let (low, high): (Vec<_>, Vec<_>) = (first.iter())
                .map(|&(position, _)| Rotation::<Head>::coefficients(position, THETA))
                .unzip();
            let turns = Capacity::SIZE * Head::SIZE / 2;
            let arrays: Vec<Array> = [
                (vec![runs.len() as i32], 1),
                (words(&low.concat()), turns),
                (words(&high.concat()), turns),
            ]
            .into_iter()
            .chain(reads::<KvHeads, Head, SlidingWindows>(
                &borrow(&first),
                WINDOW,
            ))
            .chain(reads::<KvHeads, Head, FullWindows>(
                &borrow(&second),
                usize::MAX,
            ))
            .collect();
            let ids = tokens::<Chip>(device, &ids, &runs, Capacity::SIZE).await?;
            let mut views = place::<Chip>(device, &arrays).await?.into_iter();
            let mut next = || {
                views
                    .next()
                    .unwrap_or_else(|| unreachable!("a view an array"))
            };
            let input = muse_glimmer::Input {
                tokens: alias(&ids, ..)?,
                live: alias(&next(), ..)?,
                rotation: Rotation {
                    low: alias(&next(), ..)?,
                    high: alias(&next(), ..)?,
                },
                sliding: bind(&mut views)?,
                full: bind(&mut views)?,
            };
            let mut chosen: muse_glimmer::Tokens =
                DeviceOutput::alloc(device).map_err(Error::device("decoder"))?;
            launch(
                forward,
                (
                    &mut *device,
                    &Optimized(self),
                    (&input, (&mut *sliding, &mut *full)),
                ),
            )
            .output(&mut chosen)
            .submit()
            .accepted()
            .map(drop)
            .map_err(Error::device("decoder"))?;
            let call = (runs.iter()).map(|(at, range)| own[*at].rows.start + range.start);
            let (from, to) = selected(call, batch.kept());
            let pairs = from.into_iter().map(|at| at as usize).zip(to);
            keep(device, &chosen.into_buffer(), &output, pairs)?;
        }
        Rows::new(&output, 0..returned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row reads exactly the positions of its window, through the blocks that hold them.
    #[test]
    fn reads_the_window_that_ends_at_each_row() {
        let ids: Vec<u32> = (0..200).map(|at| 1000 - at).collect();
        let stride = Blocks::<KvHeads, Head>::BLOCK_STRIDE;
        for position in [0, 15, 16, 511, 512, WINDOW - 1, WINDOW, WINDOW + 7, 3000] {
            let rows = [(0, &ids[..]), (position, &ids[..])];
            let [slots, table, lengths, bias, rest] =
                reads::<KvHeads, Head, SlidingWindows>(&rows, WINDOW).map(|(values, _)| values);
            let row = |values: &[i32]| values[values.len() / Capacity::SIZE..].to_vec();
            let (table, lengths, bias) = (row(&table), row(&lengths), row(&bias));
            let seen: Vec<usize> = (0..SlidingWindows::SIZE * gqa::Cache::SIZE)
                .filter(|&key| bias[key] == 0)
                .map(|key| {
                    let (window, block) = (key / gqa::Cache::SIZE, key / Block::SIZE);
                    assert!(window as i32 <= rest[1]);
                    assert!(((block % BlockIndex::SIZE) as i32) < lengths[window]);
                    let id = (table[block] / stride) as usize;
                    (1000 - id) * Block::SIZE + key % Block::SIZE
                })
                .collect();
            let first = (position + 1).saturating_sub(WINDOW);
            assert_eq!(seen, (first..=position).collect::<Vec<_>>());
            let own = ids[position / Block::SIZE] as i32 * stride;
            let offset = (position % Block::SIZE) as i32 * Blocks::<KvHeads, Head>::ROW_STRIDE;
            assert_eq!(slots[1], own + offset);
        }
    }

    /// Every row runs once, in call order, at most eight a launch.
    #[test]
    fn splits_rows_in_order() {
        let launches = split([1, 9, 2].into_iter());
        assert_eq!(launches.iter().map(Vec::len).collect::<Vec<_>>(), [8, 4]);
        let rows: Vec<_> = (launches.concat().into_iter())
            .map(|(at, range)| (at, range.start))
            .collect();
        let expected: Vec<_> = ([1, 9, 2].into_iter().enumerate())
            .flat_map(|(at, len)| (0..len).map(move |row| (at, row)))
            .collect();
        assert_eq!(rows, expected);
    }
}
