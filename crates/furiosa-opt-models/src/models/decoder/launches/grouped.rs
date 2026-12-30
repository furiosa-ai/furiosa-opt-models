//! Decoders of a sliding and a full attention group, which cache apart, over launches of `R` rows.
//!
//! Each row brings its own cache slot and history: the blocks of the positions it attends.

use super::{Array, Cache, Call, Launches, Limits, Packed, Staged, run, words};
use crate::Error;
use crate::models::decoder::cache;
use crate::models::{forward, viewed};
use crate::tensor::{Tensor, alias};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::functional::attention::gqa;
use furiosa_opt_kernels::functional::attention::table::PADDING_BIAS;
use furiosa_opt_kernels::functional::rotary::{PairFrequencies, Rotation};
use furiosa_opt_kernels::models::decoder::gemma4::{self, Gemma4ForCausalLM, Layers};
use furiosa_opt_kernels::models::decoder::rows::{self, Reads};
use furiosa_opt_kernels::models::decoder::{BlockIndex, muse_glimmer};
use furiosa_opt_kernels::primitives::hardware::layout::Sixteen;
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_kernels::tensor::cache::{Block, Blocks};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::ops::Range;

/// Rows of a call. A row's mask of its whole context takes up to a MiB of the call's metadata, so
/// the rows and not the context bound what a call packs.
// ponytail: masks as words of the whole context; build them on the device to take longer calls.
const ROWS: usize = 256;

/// Rows that attend together at most; a launch reads the arrays of every pass its rows reach, whole.
const PASS: usize = 16;

/// The rows whose arrays a launch of `rows` out of `R` reads.
fn held<R: AxisName>(rows: usize) -> usize {
    rows.next_multiple_of(PASS).min(R::SIZE)
}

/// The arrays of [`Reads`] for `rows`, each a position and its request's blocks, whose layers cache
/// `K` heads of `H` features and attend `window` positions, the row's own among them.
fn reads<K: AxisName, H: AxisName, W: AxisName, R: AxisName>(
    rows: &[(usize, &[u32])],
    window: usize,
) -> [Array; 5] {
    let (blocks, keys) = (W::SIZE * BlockIndex::SIZE, W::SIZE * gqa::Cache::SIZE);
    let block = |id: u32| (id as usize * Blocks::<K, H>::BLOCK_BYTES) as i32;
    let count = held::<R>(rows.len());
    let mut slots = vec![0; count];
    let mut table = vec![0; count * blocks];
    let mut lengths = vec![0; count * W::SIZE];
    let mut bias = vec![PADDING_BIAS.to_bits() as i32; count * keys];
    let mut rest = vec![0; count];
    for (at, &(position, ids)) in rows.iter().enumerate() {
        let (own, offset) = (position / Block::SIZE, position % Block::SIZE);
        slots[at] = block(ids[own]) + (offset * Blocks::<K, H>::ROW_BYTES) as i32;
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
        let words = values.len() / count * R::SIZE;
        (values, words)
    })
}

/// The next five of `views` as one group's [`Reads`].
fn bind<W: AxisName, R: AxisName>(
    views: &mut dyn Iterator<Item = HbmBuffer>,
) -> Result<Reads<W, R>, Error> {
    let mut views = views;
    let mut next = || viewed(&mut views);
    Ok(Reads {
        slots: alias(&next()?, ..)?,
        blocks: alias(&next()?, ..)?,
        lengths: alias(&next()?, ..)?,
        bias: alias(&next()?, ..)?,
        rest: alias(&next()?, ..)?,
    })
}

/// The views of `cache`'s `N` layers, one each.
fn layers<K: AxisName, H: AxisName, const N: usize>(
    cache: &mut Cache,
) -> Result<&mut [Blocks<K, H>; N], Error>
where
    [Blocks<K, H>; N]: Send + Sync + 'static,
{
    cache.views_mut(|layers| {
        let blocks = (layers.iter())
            .map(|layer| Blocks::from_buffers([layer.clone().into_buffer()]).map_err(Error::from))
            .collect::<Result<Vec<_>, Error>>()?;
        Ok((blocks.try_into().ok()).unwrap_or_else(|| unreachable!("the limits list {N} layers")))
    })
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
fn rotation<Rotated: AxisName, R: AxisName>(
    views: &mut dyn Iterator<Item = HbmBuffer>,
) -> Result<Rotation<Rotated, Chip, R>, Error> {
    let mut views = views;
    Ok(Rotation {
        low: alias(&viewed(&mut views)?, ..)?,
        high: alias(&viewed(&mut views)?, ..)?,
    })
}

/// One attention group: its cached heads, its windows and the positions its rows attend.
trait Group {
    type Heads: AxisName;
    type Head: AxisName;
    type Windows: AxisName;
    const WINDOW: cache::Window;

    /// Its layers at `positions` as one cache.
    fn spec(positions: &[usize]) -> cache::Spec {
        cache::Spec::Paged {
            layers: positions.to_vec(),
            block_size: Block::SIZE,
            block_bytes: Blocks::<Self::Heads, Self::Head>::BLOCK_BYTES,
            window: Self::WINDOW,
        }
    }

    /// The arrays of its [`Reads`] for `runs` of the requests on cache `cache`.
    fn arrays<R: AxisName>(
        packed: &Packed<'_>,
        cache: usize,
        runs: &[(usize, Range<usize>)],
    ) -> [Array; 5] {
        let rows: Vec<_> = (runs.iter())
            .map(|(at, range)| {
                let request = &packed.requests(cache)[*at];
                (request.cached + range.start, request.blocks)
            })
            .collect();
        let window = match Self::WINDOW {
            cache::Window::Sliding(window) => window,
            _ => usize::MAX,
        };
        reads::<Self::Heads, Self::Head, Self::Windows, R>(&rows, window)
    }
}

macro_rules! group {
    ($Name:ident, $heads:ty, $head:ty, $windows:ty, $window:expr) => {
        struct $Name;

        impl Group for $Name {
            type Heads = $heads;
            type Head = $head;
            type Windows = $windows;
            const WINDOW: cache::Window = $window;
        }
    };
}

group!(
    MuseSliding,
    muse_glimmer::KvHeads,
    muse_glimmer::Head,
    muse_glimmer::SlidingWindows,
    cache::Window::Sliding(muse_glimmer::WINDOW)
);
group!(
    MuseFull,
    muse_glimmer::KvHeads,
    muse_glimmer::Head,
    muse_glimmer::FullWindows,
    cache::Window::Full
);
group!(
    GemmaSliding,
    gemma4::sliding::Heads,
    gemma4::sliding::Head,
    gemma4::sliding::Windows,
    cache::Window::Sliding(gemma4::WINDOW)
);
group!(
    GemmaFull,
    gemma4::full::Heads,
    gemma4::full::Head,
    gemma4::full::Windows,
    cache::Window::Full
);

fn limits<Sliding: Group, Full: Group, const S: usize, const F: usize>() -> Limits {
    let (sliding, full) = Layers::<[(); S], [(); F]>::POSITIONS;
    Limits {
        window: Full::Windows::SIZE * gqa::Cache::SIZE,
        rows: ROWS,
        prompt_slots: None,
        cache: vec![Sliding::spec(&sliding), Full::spec(&full)],
        adapters: None,
    }
}

/// The launches of a call whose rows rotate by each of `frequencies` in turn.
fn stage<Sliding: Group, Full: Group, R: AxisName>(
    packed: &Packed<'_>,
    frequencies: &[&[f32]],
) -> Vec<Staged> {
    let requests = packed.requests(0);
    let rows: Vec<_> = (requests.iter().enumerate())
        .flat_map(|(at, request)| (0..request.rows.len()).map(move |row| (at, row..row + 1)))
        .collect();
    (rows.chunks(R::SIZE))
        .map(|runs| {
            let rotations = frequencies.iter().flat_map(|pairs| {
                let rows: Vec<_> = (runs.iter())
                    .map(|(at, range)| turns(pairs, requests[*at].cached + range.start))
                    .collect();
                // A row's `2 * pairs` BF16 values fill `pairs` words.
                [0, 1].map(|half| {
                    let mut values: Vec<bf16> =
                        rows.iter().flat_map(|row| row[half].clone()).collect();
                    values.resize(held::<R>(rows.len()) * 2 * pairs.len(), bf16::from_f32(0.0));
                    (words(&values), R::SIZE * pairs.len())
                })
            });
            let arrays = [(vec![runs.len() as i32], 1)]
                .into_iter()
                .chain(rotations)
                .chain(Sliding::arrays::<R>(packed, 0, runs))
                .chain(Full::arrays::<R>(packed, 1, runs))
                .collect();
            let call = (runs.iter()).map(|(at, range)| requests[*at].rows.start + range.start);
            Staged {
                rows: runs.to_vec(),
                capacity: R::SIZE,
                arrays,
                kept: packed.kept(call),
            }
        })
        .collect()
}

/// The rows of a launch of `R` whose rotations are `Rotations`.
type Rows<Rotations, Sliding, Full, R> =
    rows::Input<Rotations, <Sliding as Group>::Windows, <Full as Group>::Windows, R>;

/// Runs `call` by launches of `kernel`, which bind their rotations by `rotations` and make their
/// input of the bound rows and the views left by `input`.
fn serve<'k, 'c, Kernel, I, Rotations, R, Sliding, Full, const S: usize, const F: usize>(
    kernel: &'k Kernel,
    device: &mut Device,
    mut call: Call<'c>,
    rotations: fn(&mut dyn Iterator<Item = HbmBuffer>) -> Result<Rotations, Error>,
    input: fn(
        Rows<Rotations, Sliding, Full, R>,
        &mut dyn Iterator<Item = HbmBuffer>,
    ) -> Result<I, Error>,
) -> Result<Tensor, Error>
where
    Kernel: DeviceSend,
    I: DeviceSend,
    R: AxisName,
    Sliding: Group,
    Full: Group,
    [Blocks<Sliding::Heads, Sliding::Head>; S]: Send + Sync + 'static,
    [Blocks<Full::Heads, Full::Head>; F]: Send + Sync + 'static,
    for<'i, 's> Kernel: Module<
            (
                &'i I,
                (
                    &'s mut [Blocks<Sliding::Heads, Sliding::Head>; S],
                    &'s mut [Blocks<Full::Heads, Full::Head>; F],
                ),
            ),
            Output = HbmTensor<i32, Chip, m![R]>,
        >,
{
    let caches = std::mem::take(&mut call.caches);
    let Ok([sliding, full]) = <[_; 2]>::try_from(caches) else {
        unreachable!("a packed call holds the two caches its limits list");
    };
    let sliding = layers::<Sliding::Heads, Sliding::Head, S>(sliding)?;
    let full = layers::<Full::Heads, Full::Head, F>(full)?;
    run(device, &call, |device, tokens, views| {
        let mut views = views;
        let rows = rows::Input {
            tokens: alias(tokens, ..)?,
            live: alias(&viewed(&mut views)?, ..)?,
            rotation: rotations(views)?,
            sliding: bind(views)?,
            full: bind(views)?,
        };
        let input = input(rows, views)?;
        let mut chosen: HbmTensor<i32, Chip, m![R]> = DeviceOutput::alloc(device)?;
        launch(
            forward,
            (&mut *device, kernel, (&input, (&mut *sliding, &mut *full))),
        )
        .output(&mut chosen)
        .submit()
        .accepted()
        .map(drop)?;
        Ok(chosen.into_buffer())
    })
}

/// The most windows after its first that a row of each pass attends, of `rest`, each row's own: a
/// launch of `R` rows in passes of `P`.
fn longest<R: AxisName, P: AxisName>(rest: &[i32]) -> Array {
    const { assert!(PASS.is_multiple_of(P::SIZE)) };
    let mut longest: Vec<_> = (rest.chunks(P::SIZE))
        .map(|pass| pass.iter().copied().max().unwrap_or(0))
        .collect();
    let passes = R::SIZE / P::SIZE;
    longest.resize(passes, 0);
    (longest, passes)
}

/// [`longest`] of both groups of a launch, whose passes are of `Own` rows and of `Global`.
fn passes<R: AxisName, Own: AxisName, Global: AxisName>(launch: &Staged) -> [Array; 2] {
    let [.., (own, _), _, _, _, _, (global, _)] = &launch.arrays[..] else {
        unreachable!("a launch reads the arrays of both groups");
    };
    [longest::<R, Own>(own), longest::<R, Global>(global)]
}

/// Muse Glimmer rotates its sliding layers alone.
impl<Kernel> Launches<Kernel> for muse_glimmer::ForCausalLM
where
    Kernel: DeviceSend
        + for<'i, 'c> Module<
            (&'i muse_glimmer::Input, muse_glimmer::Caches<'c>),
            Output = muse_glimmer::Tokens,
        >,
{
    fn limits() -> Limits {
        limits::<MuseSliding, MuseFull, { muse_glimmer::SLIDING }, { muse_glimmer::FULL }>()
    }

    fn stage(packed: &Packed<'_>, _: bool) -> Result<Vec<Staged>, Error> {
        type Head = muse_glimmer::Head;
        let pairs = PairFrequencies::<Head>::unscaled::<Head>(muse_glimmer::THETA)?;
        let mut launches =
            stage::<MuseSliding, MuseFull, muse_glimmer::Batch>(packed, &[pairs.pairs()]);
        for launch in &mut launches {
            launch
                .arrays
                .extend(passes::<muse_glimmer::Batch, Sixteen, Sixteen>(launch));
        }
        Ok(launches)
    }

    fn forward(kernel: &Kernel, device: &mut Device, call: Call<'_>) -> Result<Tensor, Error> {
        serve::<
            _,
            _,
            _,
            muse_glimmer::Batch,
            MuseSliding,
            MuseFull,
            { muse_glimmer::SLIDING },
            { muse_glimmer::FULL },
        >(
            kernel,
            device,
            call,
            |views| rotation(views),
            |rows, views| {
                let mut views = views;
                Ok(muse_glimmer::Input {
                    rows,
                    longest: [
                        alias(&viewed(&mut views)?, ..)?,
                        alias(&viewed(&mut views)?, ..)?,
                    ],
                })
            },
        )
    }
}

/// Gemma 4 rotates each group by its own base.
impl<Kernel> Launches<Kernel> for Gemma4ForCausalLM
where
    Kernel: DeviceSend
        + for<'i, 'c> Module<(&'i gemma4::Input, gemma4::Caches<'c>), Output = gemma4::Tokens>,
{
    fn limits() -> Limits {
        limits::<GemmaSliding, GemmaFull, { gemma4::SLIDING }, { gemma4::FULL }>()
    }

    fn stage(packed: &Packed<'_>, _: bool) -> Result<Vec<Staged>, Error> {
        use gemma4::{full, sliding};
        let [own, global] = gemma4::THETA;
        let own = PairFrequencies::<sliding::Head>::unscaled::<sliding::Head>(own)?;
        let global = PairFrequencies::<full::Rotated>::unscaled::<full::Head>(global)?;
        let frequencies = [own.pairs(), global.pairs()];
        let mut launches = stage::<GemmaSliding, GemmaFull, gemma4::Batch>(packed, &frequencies);
        for launch in &mut launches {
            let longest = passes::<gemma4::Batch, gemma4::SlidingPass, gemma4::FullPass>(launch);
            launch.arrays.extend(longest);
        }
        Ok(launches)
    }

    fn forward(kernel: &Kernel, device: &mut Device, call: Call<'_>) -> Result<Tensor, Error> {
        serve::<
            _,
            _,
            _,
            gemma4::Batch,
            GemmaSliding,
            GemmaFull,
            { gemma4::SLIDING },
            { gemma4::FULL },
        >(
            kernel,
            device,
            call,
            |views| {
                Ok(gemma4::Rotations {
                    sliding: rotation(views)?,
                    full: rotation(views)?,
                })
            },
            |rows, views| {
                let mut views = views;
                Ok(gemma4::Input {
                    rows,
                    longest: (
                        alias(&viewed(&mut views)?, ..)?,
                        alias(&viewed(&mut views)?, ..)?,
                    ),
                })
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use furiosa_opt_kernels::models::decoder::muse_glimmer::{
        Head, KvHeads, SlidingWindows, WINDOW,
    };

    use super::*;
    use furiosa_opt_kernels::models::decoder::rows::Capacity;

    /// A row reads exactly the positions of its window, through the blocks that hold them.
    #[test]
    fn reads_the_window_that_ends_at_each_row() {
        let ids: Vec<u32> = (0..200).map(|at| 1000 - at).collect();
        let stride = Blocks::<KvHeads, Head>::BLOCK_BYTES as i32;
        for position in [0, 15, 16, 511, 512, WINDOW - 1, WINDOW, WINDOW + 7, 3000] {
            let rows = [(0, &ids[..]), (position, &ids[..])];
            let [slots, table, lengths, bias, rest] =
                reads::<KvHeads, Head, SlidingWindows, Capacity>(&rows, WINDOW)
                    .map(|(values, _)| values);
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
            let offset = (position % Block::SIZE * Blocks::<KvHeads, Head>::ROW_BYTES) as i32;
            assert_eq!(slots[1], own + offset);
        }
    }

    /// A launch holds whole passes of its rows, and the longest history of each.
    #[test]
    fn packs_the_passes_its_rows_reach() {
        type Batch = muse_glimmer::Batch;
        let ids: Vec<u32> = (0..200).collect();
        for (rows, count) in [(1, 16), (16, 16), (17, 32), (64, 64)] {
            let mut rows = vec![(0, &ids[..]); rows];
            rows.last_mut().unwrap().0 = WINDOW - 1;
            let last = (rows.len() - 1) / PASS;
            let arrays = reads::<KvHeads, Head, SlidingWindows, Batch>(&rows, WINDOW);
            for (values, words) in &arrays {
                assert_eq!(values.len() * Batch::SIZE, words * count);
            }
            let mut expected = vec![0; Batch::SIZE / PASS];
            expected[last] = (WINDOW / gqa::Cache::SIZE) as i32 - 1;
            assert_eq!(longest::<Batch, Sixteen>(&arrays[4].0).0, expected);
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
}
