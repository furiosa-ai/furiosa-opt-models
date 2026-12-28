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
use furiosa_opt_kernels::models::decoder::gemma4::large;
use furiosa_opt_kernels::models::decoder::rows::{self, Capacity, Reads};
use furiosa_opt_kernels::models::decoder::{Attention, BlockIndex, muse_glimmer};
use furiosa_opt_kernels::modules::generic::Branch;
use furiosa_opt_kernels::ops::functional::attention::gqa;
use furiosa_opt_kernels::ops::functional::attention::table::PADDING_BIAS;
use furiosa_opt_kernels::ops::functional::rotary::{PairFrequencies, Rotation};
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

/// The rotation of a row at `position` by the frequency of each pair, as [`Rotation`] holds a row.
fn turns(pairs: &[f32], position: usize) -> [Vec<bf16>; 2] {
    let row = |low: fn(f32) -> f32, high: fn(f32) -> f32| {
        let half = |table: fn(f32) -> f32| {
            (pairs.iter()).map(move |pair| bf16::from_f32(table(position as f32 * pair)))
        };
        half(low).chain(half(high)).collect()
    };
    [row(f32::cos, f32::sin), row(|angle| -angle.sin(), f32::cos)]
}

/// The next two of `views` as one group's rotation.
fn rotation<R: AxisName>(
    views: &mut impl Iterator<Item = HbmBuffer>,
) -> Result<Rotation<R, Chip, Capacity>, Error> {
    let mut next = || {
        views
            .next()
            .unwrap_or_else(|| unreachable!("a view an array"))
    };
    Ok(Rotation {
        low: alias(&next(), ..)?,
        high: alias(&next(), ..)?,
    })
}

type Tokens = HbmTensor<i32, Chip, m![Capacity]>;
type Own<A> = Blocks<<A as Attention>::Heads, <A as Attention>::Head>;
type Input<T, const S: usize, const F: usize> = rows::Input<
    <T as Grouped<S, F>>::Rotations,
    <<T as Grouped<S, F>>::Sliding as Attention>::Windows,
    <<T as Grouped<S, F>>::Full as Attention>::Windows,
>;

/// A decoder of `S` sliding and `F` full layers, which cache apart.
trait Grouped<const S: usize, const F: usize>: Sync {
    type Sliding: Attention;
    type Full: Attention;
    type Rotations;

    const ORDER: &'static [Branch];
    /// Positions a row of a sliding layer attends.
    const WINDOW: usize;

    /// The pairs' frequencies of each rotation, in the order [`Self::rotations`] binds them.
    fn frequencies() -> Result<Vec<Vec<f32>>, Error>;

    fn rotations(views: &mut impl Iterator<Item = HbmBuffer>) -> Result<Self::Rotations, Error>;

    /// Launches `input` on the sliding layers' caches and the full ones', returning once the
    /// device accepted it.
    fn submit(
        &self,
        device: &mut Device,
        input: &Input<Self, S, F>,
        caches: (&mut [Own<Self::Sliding>; S], &mut [Own<Self::Full>; F]),
    ) -> Result<Tokens, Error>;

    fn limits() -> Limits {
        let window = <Self::Full as Attention>::Windows::SIZE * gqa::Cache::SIZE;
        let sliding = cache::Window::Sliding(Self::WINDOW);
        Limits {
            window,
            rows: window,
            prompt_slots: None,
            cache: vec![
                spec::<<Self::Sliding as Attention>::Heads, <Self::Sliding as Attention>::Head>(
                    Self::ORDER,
                    Branch::First,
                    sliding,
                ),
                spec::<<Self::Full as Attention>::Heads, <Self::Full as Attention>::Head>(
                    Self::ORDER,
                    Branch::Second,
                    cache::Window::Full,
                ),
            ],
            adapters: None,
        }
    }
}

/// Runs the call `batch` plans on `model` and returns its kept rows' tokens.
async fn run<T: Grouped<S, F>, A, const S: usize, const F: usize>(
    model: &T,
    device: &mut Device,
    caches: &[&Cache],
    batch: Plan<'_, A>,
) -> Result<Rows<i32, m![1]>, Error>
where
    Own<T::Sliding>: Send,
    Own<T::Full>: Send,
{
    let &[sliding, full] = caches else {
        unreachable!("a planned call holds the two caches its limits list");
    };
    let mut sliding =
        sliding.lend(|buffers| -> Result<[Own<T::Sliding>; S], Error> { layers(buffers) })?;
    let mut full = full.lend(|buffers| -> Result<[Own<T::Full>; F], Error> { layers(buffers) })?;
    let (own, ids): (Vec<&Appended>, Vec<_>) = batch.requests(0).unzip();
    let other: Vec<&Appended> = batch.requests(1).map(|(request, _)| request).collect();
    let frequencies = T::frequencies()?;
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
        let rotations = (frequencies.iter()).flat_map(|pairs| {
            let rows = || first.iter().map(|&(position, _)| turns(pairs, position));
            // A row's `2 * pairs` BF16 values fill `pairs` words.
            [0, 1].map(|half| {
                let values: Vec<bf16> = rows().flat_map(|row| row[half].clone()).collect();
                (words(&values), Capacity::SIZE * pairs.len())
            })
        });
        let arrays: Vec<Array> = [(vec![runs.len() as i32], 1)]
            .into_iter()
            .chain(rotations)
            .chain(reads::<
                <T::Sliding as Attention>::Heads,
                <T::Sliding as Attention>::Head,
                <T::Sliding as Attention>::Windows,
            >(&borrow(&first), T::WINDOW))
            .chain(reads::<
                <T::Full as Attention>::Heads,
                <T::Full as Attention>::Head,
                <T::Full as Attention>::Windows,
            >(&borrow(&second), usize::MAX))
            .collect();
        let ids = tokens::<Chip>(device, &ids, &runs, Capacity::SIZE).await?;
        let mut views = place::<Chip>(device, &arrays).await?.into_iter();
        let live = (views.next()).unwrap_or_else(|| unreachable!("a view an array"));
        let input = rows::Input {
            tokens: alias(&ids, ..)?,
            live: alias(&live, ..)?,
            rotation: T::rotations(&mut views)?,
            sliding: bind(&mut views)?,
            full: bind(&mut views)?,
        };
        let chosen = model.submit(device, &input, (&mut *sliding, &mut *full))?;
        let call = (runs.iter()).map(|(at, range)| own[*at].rows.start + range.start);
        let (from, to) = selected(call, batch.kept());
        let pairs = from.into_iter().map(|at| at as usize).zip(to);
        keep(device, &chosen.into_buffer(), &output, pairs)?;
    }
    Rows::new(&output, 0..returned)
}

/// Muse Glimmer rotates its sliding layers alone.
impl Grouped<{ muse_glimmer::SLIDING }, { muse_glimmer::FULL }> for muse_glimmer::ForCausalLM {
    type Sliding = muse_glimmer::SlidingGroup;
    type Full = muse_glimmer::FullGroup;
    type Rotations = Rotation<muse_glimmer::Head, Chip, Capacity>;

    const ORDER: &'static [Branch] = muse_glimmer::ORDER;
    const WINDOW: usize = muse_glimmer::WINDOW;

    fn frequencies() -> Result<Vec<Vec<f32>>, Error> {
        let pairs = PairFrequencies::<muse_glimmer::Head>::unscaled::<muse_glimmer::Head>(
            muse_glimmer::THETA,
        )?;
        Ok(vec![pairs.pairs().to_vec()])
    }

    fn rotations(views: &mut impl Iterator<Item = HbmBuffer>) -> Result<Self::Rotations, Error> {
        rotation(views)
    }

    fn submit(
        &self,
        device: &mut Device,
        input: &muse_glimmer::Input,
        caches: muse_glimmer::Caches<'_>,
    ) -> Result<Tokens, Error> {
        let mut tokens = DeviceOutput::alloc(device).map_err(Error::device("decoder"))?;
        launch(forward, (&mut *device, &Optimized(self), (input, caches)))
            .output(&mut tokens)
            .submit()
            .accepted()
            .map(drop)
            .map_err(Error::device("decoder"))?;
        Ok(tokens)
    }
}

impl Root for muse_glimmer::ForCausalLM {
    type Size = Self;
    type Scalar = i32;
    type Row = m![1];
    type Selected = m![Capacity];
    type Adapting = Infallible;
    const OUTPUT: Output = Output::Tokens;
    const CHIPS: usize = 1;

    fn limits(_: Tiling) -> Limits {
        <Self as Grouped<{ muse_glimmer::SLIDING }, { muse_glimmer::FULL }>>::limits()
    }

    async fn call(
        &self,
        device: &mut Device,
        caches: &[&Cache],
        batch: Plan<'_, Tree<Self>>,
        _: Tiling,
    ) -> Result<Rows<i32, m![1]>, Error> {
        run::<Self, _, { muse_glimmer::SLIDING }, { muse_glimmer::FULL }>(
            self, device, caches, batch,
        )
        .await
    }
}

/// Gemma 4 31B rotates each group by its own base.
impl Grouped<{ large::SLIDING }, { large::FULL }> for large::ForCausalLM {
    type Sliding = large::sliding::Group;
    type Full = large::full::Group;
    type Rotations = large::Rotations;

    const ORDER: &'static [Branch] = large::ORDER;
    const WINDOW: usize = large::WINDOW;

    fn frequencies() -> Result<Vec<Vec<f32>>, Error> {
        let [own, global] = large::THETA;
        let own = PairFrequencies::<large::sliding::Head>::unscaled::<large::sliding::Head>(own)?;
        let global =
            PairFrequencies::<large::full::Rotated>::unscaled::<large::full::Head>(global)?;
        Ok(vec![own.pairs().to_vec(), global.pairs().to_vec()])
    }

    fn rotations(views: &mut impl Iterator<Item = HbmBuffer>) -> Result<Self::Rotations, Error> {
        Ok(large::Rotations {
            sliding: rotation(views)?,
            full: rotation(views)?,
        })
    }

    fn submit(
        &self,
        device: &mut Device,
        input: &large::Input,
        caches: large::Caches<'_>,
    ) -> Result<Tokens, Error> {
        let mut tokens = DeviceOutput::alloc(device).map_err(Error::device("decoder"))?;
        launch(forward, (&mut *device, &Optimized(self), (input, caches)))
            .output(&mut tokens)
            .submit()
            .accepted()
            .map(drop)
            .map_err(Error::device("decoder"))?;
        Ok(tokens)
    }
}

impl Root for large::ForCausalLM {
    type Size = Self;
    type Scalar = i32;
    type Row = m![1];
    type Selected = m![Capacity];
    type Adapting = Infallible;
    const OUTPUT: Output = Output::Tokens;
    const CHIPS: usize = 1;

    fn limits(_: Tiling) -> Limits {
        <Self as Grouped<{ large::SLIDING }, { large::FULL }>>::limits()
    }

    async fn call(
        &self,
        device: &mut Device,
        caches: &[&Cache],
        batch: Plan<'_, Tree<Self>>,
        _: Tiling,
    ) -> Result<Rows<i32, m![1]>, Error> {
        run::<Self, _, { large::SLIDING }, { large::FULL }>(self, device, caches, batch).await
    }
}

#[cfg(test)]
mod tests {
    use furiosa_opt_kernels::models::decoder::muse_glimmer::{
        Head, KvHeads, SlidingWindows, WINDOW,
    };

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

    /// A row's rotation is the one the kernels' own tables hold.
    #[test]
    fn turns_each_pair_by_its_angle() {
        let pairs = PairFrequencies::<Head>::unscaled::<Head>(1e4).unwrap();
        for position in [0, 1, 777, 131_071] {
            let (low, high) = Rotation::<Head>::coefficients(position, 1e4);
            let [cosines, sines] = turns(pairs.pairs(), position);
            for (ours, theirs) in cosines.iter().chain(&sines).zip(low.iter().chain(&high)) {
                let far = (ours.to_f32() - theirs.to_f32()).abs();
                assert!(
                    far < 0.05,
                    "position {position}: {ours:?} against {theirs:?}"
                );
            }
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
