//! Decoders of a sliding and a full attention group, which cache apart, over launches of `R` rows.
//!
//! Each row brings its own cache slot and history: the blocks of the positions it attends.

use super::metadata::{Metadata, Packed, Plan};
use super::{Cache, Check, Entry, Kind, Limits, Program, cache};
use crate::Error;
use crate::checkpoint::{Load, Transfer};
use crate::models::packed::PackedArrays;
use crate::models::{parameters, submit, typed};
use crate::tensor::{Dtype, Tensor, alias, host};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::gemma4::{self, Layers};
use furiosa_opt_kernels::models::decoder::rows::{self, KEYS, Reads};
use furiosa_opt_kernels::models::decoder::{BlockIndex, Input, PADDING_BIAS, muse_glimmer};
use furiosa_opt_kernels::modules::rotary::{PairFrequencies, Rotation};
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_kernels::tensor::cache::{Block, Blocks};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::sync::Arc;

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
) -> [(Vec<i32>, usize); 5] {
    let (blocks, keys) = (W::SIZE * BlockIndex::SIZE, W::SIZE * KEYS);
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
    let mut next = || PackedArrays::next_view(&mut views);
    Ok(Reads {
        slots: alias(&next()?, ..)?,
        blocks: alias(&next()?, ..)?,
        lengths: alias(&next()?, ..)?,
        bias: alias(&next()?, ..)?,
        rest: alias(&next()?, ..)?,
    })
}

/// The blocks of `N` layers, each layer's apart.
fn layers<K: AxisName, H: AxisName, const N: usize>(
    layers: Vec<HbmBuffer>,
) -> Result<[Blocks<K, H>; N], Error> {
    let blocks = (layers.into_iter())
        .map(|layer| Blocks::from_buffers([layer]))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((blocks.try_into().ok()).unwrap_or_else(|| unreachable!("the limits list {N} layers")))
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
        low: alias(&PackedArrays::next_view(&mut views)?, ..)?,
        high: alias(&PackedArrays::next_view(&mut views)?, ..)?,
    })
}

/// What a call of a sliding group of `S` layers and a full one of `F` holds, whose blocks are of
/// `block_bytes` each and whose rows attend `window` positions and `FullWindows` windows.
fn limits<FullWindows: AxisName, const S: usize, const F: usize>(
    window: usize,
    block_bytes: [usize; 2],
) -> Limits {
    let (sliding, full) = Layers::<[(); S], [(); F]>::POSITIONS;
    let [own, global] = block_bytes;
    Limits {
        window: FullWindows::SIZE * KEYS,
        rows: ROWS,
        prompt_slots: None,
        cache: vec![
            cache::Spec::paged(sliding.to_vec(), own, cache::Window::Sliding(window)),
            cache::Spec::paged(full.to_vec(), global, cache::Window::Full),
        ],
        adapters: None,
    }
}

/// The launches of a call whose rows rotate by each of `frequencies` in turn and read the arrays that
/// `reads` makes of a launch's rows, one for each group.
fn stage<R: AxisName>(
    packed: &Packed<'_>,
    frequencies: &[&[f32]],
    reads: [fn(&[(usize, &[u32])]) -> [(Vec<i32>, usize); 5]; 2],
) -> Vec<Plan> {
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
                    (Metadata::bf16_words(&values), R::SIZE * pairs.len())
                })
            });
            let reads = reads.iter().enumerate().flat_map(|(cache, reads)| {
                let rows: Vec<_> = (runs.iter())
                    .map(|(at, range)| {
                        let request = &packed.requests(cache)[*at];
                        (request.cached + range.start, request.blocks)
                    })
                    .collect();
                reads(&rows)
            });
            let arrays = [(vec![runs.len() as i32], 1)]
                .into_iter()
                .chain(rotations)
                .chain(reads)
                .collect();
            let call = (runs.iter()).map(|(at, range)| requests[*at].rows.start + range.start);
            Plan {
                rows: runs.to_vec(),
                capacity: R::SIZE,
                arrays,
                kept: packed.kept(call),
            }
        })
        .collect()
}

/// Runs the call of `metadata` by launches of `kernel`, which bind their rotations by `rotations` and
/// make their operands of what the rows read and the views left by `operands`.
fn serve<Kernel, Attn, Rotations, R, SH, SD, SW, FH, FD, FW, const S: usize, const F: usize>(
    kernel: &Kernel,
    device: &mut Device,
    ids: &HbmBuffer,
    metadata: &Metadata,
    caches: &mut [&mut Cache],
    rotations: fn(&mut dyn Iterator<Item = HbmBuffer>) -> Result<Rotations, Error>,
    operands: fn(
        rows::Operands<Rotations, SW, FW, R>,
        &mut dyn Iterator<Item = HbmBuffer>,
    ) -> Result<Attn, Error>,
) -> Result<Tensor, Error>
where
    Kernel: DeviceSend
        + for<'i, 's> Module<
            (
                &'i Input<Attn, R>,
                (&'s mut [Blocks<SH, SD>; S], &'s mut [Blocks<FH, FD>; F]),
            ),
            Output = HbmTensor<i32, Chip, m![R]>,
        >,
    Attn: DeviceSend,
    R: AxisName,
    SH: AxisName,
    SD: AxisName,
    SW: AxisName,
    FH: AxisName,
    FD: AxisName,
    FW: AxisName,
    [Blocks<SH, SD>; S]: Send + Sync + 'static,
    [Blocks<FH, FD>; F]: Send + Sync + 'static,
{
    let [sliding, full] = caches else {
        unreachable!("a packed call holds the caches its limits list")
    };
    let sliding = sliding.blocks_mut(layers::<SH, SD, S>)?;
    let full = full.blocks_mut(layers::<FH, FD, F>)?;
    metadata.run::<i32, m![1]>(device, ids, |device, tokens, _, mut views| {
        let live = alias(&PackedArrays::next_view(&mut views)?, ..)?;
        let rows = rows::Operands {
            rotation: rotations(views)?,
            sliding: bind(views)?,
            full: bind(views)?,
        };
        let input = Input {
            tokens: alias(tokens, ..)?,
            live,
            attention: operands(rows, views)?,
        };
        let mut chosen: HbmTensor<i32, Chip, m![R]> = DeviceOutput::alloc(device)?;
        let args = (&input, (&mut *sliding, &mut *full));
        submit(device, kernel, args, &mut chosen)?;
        Ok(chosen.into_buffer())
    })
}

/// The most windows after its first that a row of each pass attends, of both groups of a launch of `R`
/// rows, whose passes are of `Own` rows and of `Global`.
fn passes<R: AxisName, Own: AxisName, Global: AxisName>(launch: &Plan) -> [(Vec<i32>, usize); 2] {
    const { assert!(PASS.is_multiple_of(Own::SIZE) && PASS.is_multiple_of(Global::SIZE)) };
    let [.., (own, _), _, _, _, _, (global, _)] = &launch.arrays[..] else {
        unreachable!("a launch reads the arrays of both groups");
    };
    [(own, Own::SIZE), (global, Global::SIZE)].map(|(rest, rows)| {
        let mut longest: Vec<_> = (rest.chunks(rows))
            .map(|pass| pass.iter().copied().max().unwrap_or(0))
            .collect();
        let passes = R::SIZE / rows;
        longest.resize(passes, 0);
        (longest, passes)
    })
}

impl Entry {
    /// Muse Glimmer, which rotates its sliding layers alone, launched by the kernel `K`.
    pub(crate) const fn windowed_muse<K>(
        architecture: &'static str,
        size: &'static str,
        check: Check,
    ) -> Self
    where
        K: Transfer<In<Dram> = K> + DeviceSend + Send + Sync + 'static,
        K::In<host::Storage>: Load + 'static,
        K::In<host::Dram>: Send + Sync + 'static,
        for<'i, 'c> K: Module<
                (
                    &'i Input<muse_glimmer::Operands, muse_glimmer::Batch>,
                    muse_glimmer::Caches<'c>,
                ),
                Output = muse_glimmer::Tokens,
            >,
    {
        use muse_glimmer::{
            Batch, FULL, FullWindows, Head, KvHeads, Operands, Pass, SLIDING, SlidingWindows,
            THETA, WINDOW,
        };
        Self {
            architecture,
            size,
            chips: Chip::SIZE,
            scope: "",
            check,
            program: Program {
                kind: Kind::Tokens,
                kv_cache: Dtype::Bf16,
                adapter: None,
                limits: |_| {
                    let bytes = Blocks::<KvHeads, Head>::BLOCK_BYTES;
                    limits::<FullWindows, SLIDING, FULL>(WINDOW, [bytes; 2])
                },
                pack: |packed, _| {
                    let pairs = PairFrequencies::<Head>::unscaled::<Head>(THETA)?;
                    let reads = [
                        |rows: &[(usize, &[u32])]| {
                            reads::<KvHeads, Head, SlidingWindows, Batch>(rows, WINDOW)
                        },
                        |rows: &[(usize, &[u32])]| {
                            reads::<KvHeads, Head, FullWindows, Batch>(rows, usize::MAX)
                        },
                    ];
                    let mut launches = stage::<Batch>(packed, &[pairs.pairs()], reads);
                    for launch in &mut launches {
                        launch.arrays.extend(passes::<Batch, Pass, Pass>(launch));
                    }
                    Ok(launches)
                },
                ops: const { &parameters::Ops::tree::<K, ()>() },
                forward: |parameters, device, ids, metadata, caches| {
                    let (kernel, _) = typed::<(K, Arc<()>)>(parameters);
                    serve(
                        kernel,
                        device,
                        ids,
                        metadata,
                        caches,
                        rotation,
                        |rows, mut views| {
                            let mut longest = || {
                                alias(&PackedArrays::next_view(&mut views)?, ..)
                                    .map_err(Error::from)
                            };
                            Ok(Operands {
                                rows,
                                longest: [longest()?, longest()?],
                            })
                        },
                    )
                },
            },
        }
    }

    /// Gemma 4, which rotates each group by its own base, launched by the kernel `K`.
    pub(crate) const fn windowed_gemma<K>(
        architecture: &'static str,
        size: &'static str,
        check: Check,
    ) -> Self
    where
        K: Transfer<In<Dram> = K> + DeviceSend + Send + Sync + 'static,
        K::In<host::Storage>: Load + 'static,
        K::In<host::Dram>: Send + Sync + 'static,
        for<'i, 'c> K: Module<
                (
                    &'i Input<gemma4::Operands, gemma4::Batch>,
                    gemma4::Caches<'c>,
                ),
                Output = gemma4::Tokens,
            >,
    {
        use gemma4::{
            Batch, FULL, FullPass, Operands, Rotations, SLIDING, SlidingPass, THETA, WINDOW, full,
            sliding,
        };
        Self {
            architecture,
            size,
            chips: Chip::SIZE,
            scope: "",
            check,
            program: Program {
                kind: Kind::Tokens,
                kv_cache: Dtype::Bf16,
                adapter: None,
                limits: |_| {
                    let bytes = [
                        Blocks::<sliding::Heads, sliding::Head>::BLOCK_BYTES,
                        Blocks::<full::Heads, full::Head>::BLOCK_BYTES,
                    ];
                    limits::<full::Windows, SLIDING, FULL>(WINDOW, bytes)
                },
                pack: |packed, _| {
                    let [own, global] = THETA;
                    let own = PairFrequencies::<sliding::Head>::unscaled::<sliding::Head>(own)?;
                    let global = PairFrequencies::<full::Rotated>::unscaled::<full::Head>(global)?;
                    let reads = [
                        |rows: &[(usize, &[u32])]| {
                            reads::<sliding::Heads, sliding::Head, sliding::Windows, Batch>(
                                rows, WINDOW,
                            )
                        },
                        |rows: &[(usize, &[u32])]| {
                            reads::<full::Heads, full::Head, full::Windows, Batch>(rows, usize::MAX)
                        },
                    ];
                    let mut launches =
                        stage::<Batch>(packed, &[own.pairs(), global.pairs()], reads);
                    for launch in &mut launches {
                        launch
                            .arrays
                            .extend(passes::<Batch, SlidingPass, FullPass>(launch));
                    }
                    Ok(launches)
                },
                ops: const { &parameters::Ops::tree::<K, ()>() },
                forward: |parameters, device, ids, metadata, caches| {
                    let (kernel, _) = typed::<(K, Arc<()>)>(parameters);
                    serve(
                        kernel,
                        device,
                        ids,
                        metadata,
                        caches,
                        |views| {
                            Ok(Rotations {
                                sliding: rotation(views)?,
                                full: rotation(views)?,
                            })
                        },
                        |rows, mut views| {
                            Ok(Operands {
                                rows,
                                longest: (
                                    alias(&PackedArrays::next_view(&mut views)?, ..)?,
                                    alias(&PackedArrays::next_view(&mut views)?, ..)?,
                                ),
                            })
                        },
                    )
                },
            },
        }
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
            let seen: Vec<usize> = (0..SlidingWindows::SIZE * KEYS)
                .filter(|&key| bias[key] == 0)
                .map(|key| {
                    let (window, block) = (key / KEYS, key / Block::SIZE);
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
            let launch = Plan {
                rows: Vec::new(),
                capacity: Batch::SIZE,
                arrays: [arrays.clone(), arrays].concat(),
                kept: Vec::new(),
            };
            let mut expected = vec![0; Batch::SIZE / PASS];
            expected[last] = (WINDOW / KEYS) as i32 - 1;
            type Pass = muse_glimmer::Pass;
            for (longest, _) in passes::<Batch, Pass, Pass>(&launch) {
                assert_eq!(longest, expected);
            }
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
