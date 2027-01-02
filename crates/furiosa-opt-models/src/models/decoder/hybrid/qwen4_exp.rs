//! The launches of Qwen4-Exp: a token of each of up to 128 requests, or a run of one prompt.
//!
//! - A prompt's launch starts at a multiple of [`ALIGNED`] positions. The rows of a cached prompt
//!   ahead of one decode, a launch each.
//! - Rows that pad a launch read and write the scratch entry, which no live row reads: a padding row
//!   may hold NaN, which a mask's zero does not hide.

use super::ngram::{CONTEXT, Lookup};
use super::{
    Array, Batch, Bind, Hybrid, Part, Row, float, on_every_chip, select, solves, states, whole,
};
use crate::Error;
use crate::checkpoint::config::decoder::hybrid::{ROTATED, THETA};
use crate::models::decoder::metadata::Metadata;
use crate::tensor::{Dtype, Tensor, accepted, alias, block_on, host};
use furiosa_opt_kernels::models::decoder::qwen3_5::{self, Dk};
use furiosa_opt_kernels::models::decoder::qwen3_5_moe::moe::{Eight, MaxRows};
use furiosa_opt_kernels::models::decoder::qwen4_exp::experts::{Choice, DEAD, KEYED, LOCAL, Own};
use furiosa_opt_kernels::models::decoder::qwen4_exp::{
    ATTN_LAYERS, Chips, Constants, DELTA_LAYERS, ForCausalLM, Head, Hidden, Input, IxDim, KHead,
    KeyedNumbers, KvPages, Owner, Pages, Picked, Places, Recurrent, Row as Rows, States, Stream,
    Token, TopK, Zeros, delta, few, indexed, lookup, ple::PastPool,
};
use furiosa_opt_kernels::tensor::cache::Pool;
use furiosa_opt_std::prelude::*;
use std::iter;
use std::ops::Range;
use std::sync::LazyLock;

const ROWS: usize = Rows::SIZE;
const LANES: usize = Eight::SIZE;
const PAGE: usize = Token::SIZE;
/// Requests that decode in one launch.
const REQUESTS: usize = 128;
/// The rows of a table of pages for few requests.
const FEW_PAGES: usize = 16;
/// Tokens whose gated values a request keeps, each at its position modulo their number.
const ALIGNED: usize = 16;
/// Rows a prompt looks up at once, and those the solve of its recurrence takes at once.
const TILE: usize = 256;
/// Rows ahead of a launch's first in the table of the recurrence.
const AHEAD: usize = 128;
const HALF: usize = size_of::<bf16>();
const KEY_BYTES: usize = Head::SIZE * HALF;
const INDEX_BYTES: usize = IxDim::SIZE * HALF;

/// Bytes of one token's gated values.
const VALUES: usize = Stream::SIZE * Hidden::SIZE * HALF;

/// `values` on every chip.
fn same<D: MaterializableScalar + Clone, X: M, E: M>(
    device: &mut Device,
    values: Vec<D>,
) -> Result<HbmTensor<D, X, E>, Error> {
    each(device, values.repeat(X::SIZE))
}

/// `values`, those of each chip in turn.
fn each<D: MaterializableScalar, X: M, E: M>(
    device: &mut Device,
    values: Vec<D>,
) -> Result<HbmTensor<D, X, E>, Error> {
    let values: HostTensor<D, m![{ X }, { E }]> = HostTensor::from_vec(values);
    Ok(block_on(values.to_hbm(&mut device.pdma).into_future())?)
}

/// `values`, each in every lane.
fn lanes(values: impl IntoIterator<Item = i32>) -> Vec<i32> {
    (values.into_iter())
        .flat_map(|value| [value; LANES])
        .collect()
}

fn count(most: usize) -> Vec<i32> {
    (0..most as i32).collect()
}

/// The first key of the expert of slice `at`, or one that no key reaches.
fn home(at: usize) -> i32 {
    match at {
        0..LOCAL => (at * KEYED) as i32,
        _ => -(1 << 30),
    }
}

/// Of each chip, what turns the expert of every choice into its key.
fn keys(chips: usize) -> Vec<i32> {
    (0..chips)
        .flat_map(|chip| {
            (0..ROWS * Choice::SIZE).map(move |place| {
                let none = if place % Choice::SIZE < TopK::SIZE {
                    0
                } else {
                    DEAD / 2
                };
                i32::MIN + (DEAD + none + place) as i32 - (chip * LOCAL * KEYED) as i32
            })
        })
        .collect()
}

/// One launch: the rows that decode, each of a sequence of its own, or those of one sequence's prompt.
#[derive(Debug, PartialEq, Eq)]
enum Launch {
    Decode(Vec<Row>),
    Prompt(usize, Range<usize>),
}

impl Launch {
    fn split(part: &Part<'_>) -> Vec<Self> {
        let (decode, prompts) = part.split();
        let mut launches: Vec<_> = (decode.chunks(REQUESTS))
            .map(|own| Self::Decode(own.iter().map(|&sequence| (sequence, 0)).collect()))
            .collect();
        for sequence in prompts {
            let Range { mut start, end } = 0..part.len(sequence);
            while start < end && !part.position((sequence, start)).is_multiple_of(ALIGNED) {
                launches.push(Self::Decode(vec![(sequence, start)]));
                start += 1;
            }
            if start < end {
                launches.push(Self::Prompt(sequence, start..end));
            }
        }
        launches
    }

    fn rows(&self) -> Vec<Row> {
        match self {
            Self::Decode(rows) => rows.clone(),
            Self::Prompt(sequence, rows) => rows.clone().map(|row| (*sequence, row)).collect(),
        }
    }

    /// The rows that some leaf of a launch of `rows` reads, live or not; `prompt` if they are a
    /// prompt's. Attention takes more than [`FEW_PAGES`] requests as it takes [`REQUESTS`], also in a
    /// launch whose other leaves run a pass of few rows.
    fn room(rows: usize, prompt: bool) -> usize {
        match rows {
            _ if prompt => rows.next_multiple_of(TILE),
            0..=FEW_PAGES => const { few() },
            _ => REQUESTS,
        }
    }

    fn pack(&self, part: &Part<'_>) -> (Vec<Array>, Batch) {
        let rows = self.rows();
        let live = rows.len();
        let prompt = matches!(self, Self::Prompt(..));
        let room = Self::room(live, prompt);

        // What only rows of different requests read, and what only those of one do.
        let (mut seat, mut tables) = ([0; 3], Tables::default());
        let mut prompt_pages = Vec::new();
        let (mut last_rows, mut last_values) = (Vec::new(), Vec::new());
        let begun = match self {
            Self::Decode(rows) => {
                tables = Tables::new(part, rows);
                (rows.iter())
                    .map(|&row| part.sees(row, PAGE).0.len())
                    .max()
                    .unwrap_or(1)
            }
            &Self::Prompt(sequence, Range { start, end }) => {
                let (read, entry) = part.states(sequence);
                let fresh = start == 0 && read.is_none();
                seat = [entry as i32, entry as i32, i32::from(fresh)];
                let (pages, _) = part.sees((sequence, end - 1), PAGE);
                prompt_pages = pages.iter().map(|&page| page as i32).collect();
                let bytes = qwen3_5::Part::SIZE * KHead::SIZE * Dk::SIZE * HALF;
                last_rows = (live..live + 3)
                    .map(|end| ((AHEAD + end - 3) * bytes) as i32)
                    .collect();
                last_values = (0..ROWS / TILE * ALIGNED)
                    .map(|at| latest(live, at / ALIGNED, at % ALIGNED) * VALUES)
                    .map(|offset| offset as i32)
                    .collect();
                prompt_pages.len()
            }
        };

        // A padding row sees one token, so that what it attends to has a weight.
        let seen =
            (rows.iter().map(|&row| part.position(row) + 1)).chain(iter::repeat_n(1, room - live));
        let own: Vec<usize> = (rows.iter().map(|&row| part.stored(row, PAGE)))
            .chain(iter::repeat_n(0, room - live))
            .collect();
        let at = |bytes: usize| -> Vec<i32> { own.iter().map(|at| (at * bytes) as i32).collect() };
        let mut turns = Vec::with_capacity(room * 2 * ROTATED);
        for &row in &rows {
            let own = &TURNS[part.position(row) * 2 * ROTATED..][..2 * ROTATED];
            turns.extend(own.iter().copied().map(float));
        }
        turns.resize(room * 2 * ROTATED, 0);
        let alive = (0..room).map(|row| if row < live { float(1.0) } else { 0 });

        let kept = part.kept(rows.iter().copied().map(Some));
        let (most, selected, kept) = select(&kept, Chips::SIZE, Picked::SIZE, None);

        let one = |value: usize| whole(vec![value as i32]);
        let table_pages = Pages::SIZE;
        let mut arrays: Vec<Array> = vec![
            one(live),
            whole(lanes([live as i32])),
            one(usize::from(prompt)),
            whole(vec![most]),
            whole(selected),
        ];
        arrays.extend(seat.map(|value| whole(vec![value])));
        arrays.extend(tables.states.map(|offsets| (offsets, REQUESTS)));
        arrays.extend([
            (lanes(alive), ROWS * LANES),
            (last_rows, 3),
            (at(KEY_BYTES), ROWS),
            (at(INDEX_BYTES), ROWS),
        ]);
        arrays.extend((tables.pages).map(|offsets| (offsets, table_pages * REQUESTS)));
        arrays.extend((tables.few_pages).map(|offsets| (offsets, table_pages * FEW_PAGES)));
        arrays.extend([
            (prompt_pages, table_pages),
            (lanes(seen.clone().map(|seen| seen as i32)), ROWS * LANES),
            (lanes(seen.map(|seen| (seen / 4) as i32)), ROWS * LANES),
            (turns, ROWS * 2 * ROTATED),
            one(begun),
        ]);
        arrays.extend(tables.values.map(|offsets| (offsets, REQUESTS)));
        arrays.push((last_values, ROWS / TILE * ALIGNED));

        let tokens = part.reads(rows.into_iter().map(Some));
        ForCausalLM::batch(arrays, on_every_chip(tokens, Chips::SIZE, ROWS), kept)
    }
}

/// Where the requests that decode keep what: byte offsets by row, those of rows without one zero.
#[derive(Default)]
struct Tables {
    /// The recurrence's last rows, read then written, and its states.
    states: [Vec<i32>; 4],
    /// Pages of keys and values, then of index keys.
    pages: [Vec<i32>; 2],
    few_pages: [Vec<i32>; 2],
    /// Gated values nine, six, three and no tokens back.
    values: [Vec<i32>; 4],
}

impl Tables {
    fn new(part: &Part<'_>, rows: &[Row]) -> Self {
        let entries: Vec<(usize, usize)> = (rows.iter())
            .map(|&row| (part.states(row.0).1 as usize, part.position(row)))
            .collect();
        let padded = |of: &dyn Fn(usize, usize) -> usize| -> Vec<i32> {
            let own = entries
                .iter()
                .map(|&(entry, position)| of(entry, position) as i32);
            own.chain(iter::repeat_n(0, REQUESTS - entries.len()))
                .collect()
        };
        let states = padded(&|entry, _| entry * Recurrent::STATE_BYTES);
        let past = padded(&|entry, _| entry * Recurrent::ROWS_BYTES);
        let held: Vec<&[u32]> = rows.iter().map(|&row| part.sees(row, PAGE).0).collect();
        // By page, then by row. Past its own pages a row reads its first again, which its mask
        // hides.
        let table = |rows: usize, bytes: usize| -> Vec<i32> {
            (0..Pages::SIZE * rows)
                .map(|at| {
                    let own =
                        (held.get(at % rows)).map(|own| own.get(at / rows).unwrap_or(&own[0]));
                    (own.map_or(0, |&page| page as usize * PAGE * bytes)) as i32
                })
                .collect()
        };
        let (mut many, mut few) = (Default::default(), Default::default());
        if rows.len() <= FEW_PAGES {
            few = [KEY_BYTES, INDEX_BYTES].map(|bytes| table(FEW_PAGES, bytes));
        } else {
            many = [KEY_BYTES, INDEX_BYTES].map(|bytes| table(REQUESTS, bytes));
        }
        Self {
            states: [past.clone(), past, states.clone(), states],
            pages: many,
            few_pages: few,
            values: [9, 6, 3, 0].map(|back| {
                padded(&|entry, position| {
                    (entry * ALIGNED + (position + ALIGNED - back) % ALIGNED) * VALUES
                })
            }),
        }
    }
}

/// In the sixteen rows ahead of tile `tile` and then the tile's, the latest live one that slot
/// `slot` keeps, of a prompt of `live` rows from a multiple of sixteen on.
fn latest(live: usize, tile: usize, slot: usize) -> usize {
    let most = (live + ALIGNED)
        .saturating_sub(tile * TILE)
        .min(ALIGNED + TILE);
    (0..most)
        .rev()
        .find(|at| at % ALIGNED == slot)
        .unwrap_or(slot)
}

/// `[cos | sin]`, then `[-sin | cos]`, of a row at every position a request attends.
static TURNS: LazyLock<Vec<f32>> = LazyLock::new(|| {
    let mut turns = Vec::new();
    for position in 0..Pages::SIZE * PAGE {
        let (sin, cos): (Vec<f32>, Vec<f32>) = (0..ROTATED / 2)
            .map(|pair| position as f64 / THETA.powf(2.0 * pair as f64 / ROTATED as f64))
            .map(|angle| (angle.sin() as f32, angle.cos() as f32))
            .unzip();
        turns.extend(cos.iter().chain(&sin));
        turns.extend(sin.iter().map(|sin| -sin));
        turns.extend(cos);
    }
    turns
});

/// Binds the embeddings of a launch's rows, then the arrays of [`Launch::pack`].
fn bind(tokens: &HbmBuffer, v: &mut impl Iterator<Item = HbmBuffer>) -> Result<Input, Error> {
    let embedded = Bind::bind(v)?;
    Ok(Input {
        tokens: alias(tokens, ..)?,
        live: Bind::bind(v)?,
        lanes: Bind::bind(v)?,
        prompt: Bind::bind(v)?,
        embedded,
        selected: (Bind::bind(v)?, Bind::bind(v)?),
        seat: Places {
            read: Bind::bind(v)?,
            write: Bind::bind(v)?,
            fresh: Bind::bind(v)?,
        },
        delta: delta::Input {
            places: delta::Places {
                rows: (Bind::bind(v)?, Bind::bind(v)?),
                states: (Bind::bind(v)?, Bind::bind(v)?),
            },
            live: Bind::bind(v)?,
            last: Bind::bind(v)?,
        },
        sight: indexed::Input {
            places: indexed::Places {
                token: [Bind::bind(v)?, Bind::bind(v)?],
                pages: [Bind::bind(v)?, Bind::bind(v)?],
                few_pages: [Bind::bind(v)?, Bind::bind(v)?],
                prompt: Bind::bind(v)?,
            },
            tokens: Bind::bind(v)?,
            blocks: Bind::bind(v)?,
            rope: Bind::bind(v)?,
            pages: Bind::bind(v)?,
        },
        past: lookup::Input {
            ninth: Bind::bind(v)?,
            sixth: Bind::bind(v)?,
            third: Bind::bind(v)?,
            own: Bind::bind(v)?,
            last: Bind::bind(v)?,
        },
    })
}

/// For each stream and each row of `E`, one in the stream's own lane.
fn own_lanes<E: M>(device: &mut Device) -> Result<HbmTensor<f32, Chips, E>, Error> {
    let stream = E::SIZE / Stream::SIZE;
    same(
        device,
        (0..E::SIZE)
            .map(|at| f32::from(at % LANES == at / stream))
            .collect(),
    )
}

/// Squares of 32 rows by 32: minus the strictly lower one, the lower one, the steps that
/// [`solves`] names, the unit, and zeros.
fn masks() -> Vec<bf16> {
    const SIDE: usize = 32;
    (0..10 * SIDE * SIDE)
        .map(|at| {
            let (t, u) = (at / SIDE % SIDE, at % SIDE);
            bf16::from_f32(match at / (SIDE * SIDE) {
                0 => -f32::from(u < t),
                1 => f32::from(u <= t),
                step @ 2..8 => f32::from(solves(step - 2, t, u)),
                8 => f32::from(t == u),
                _ => 0.0,
            })
        })
        .collect()
}

fn constants(device: &mut Device) -> Result<Constants, Error> {
    const BLOCKS: usize = PAGE / 4;
    let pages = Pages::SIZE;
    let block_rope = (0..pages * 2 * BLOCKS)
        .flat_map(|at| {
            let (page, half) = (at / (2 * BLOCKS), at / BLOCKS % 2);
            let position = (page * BLOCKS + at % BLOCKS) * 4;
            &TURNS[(2 * position + half) * ROTATED..][..ROTATED]
        })
        .copied()
        .collect();
    let share = (0..LANES)
        .map(|lane| {
            if lane < LANES / 2 {
                0.0
            } else {
                (IxDim::SIZE as f32).sqrt().recip()
            }
        })
        .collect();
    Ok(Constants {
        few_own: own_lanes(device)?,
        many_own: own_lanes(device)?,
        tile_own: own_lanes(device)?,
        masks: same(device, masks())?,
        sight: indexed::Constants {
            block_rope: same(device, block_rope)?,
            positions: same(device, count(pages * PAGE))?,
            block_ids: same(device, count(pages * BLOCKS))?,
            share: same(device, share)?,
        },
        numbers: KeyedNumbers {
            counts: same(device, count(MaxRows::SIZE))?,
            lanes: same(device, lanes(count(Own::SIZE)))?,
            homes: same(device, lanes((0..Own::SIZE).map(home)))?,
            keys: each(device, keys(Chips::SIZE))?,
        },
        zeros: same(device, vec![bf16::from_bits(0); Zeros::SIZE])?,
    })
}

/// Writes zeros to every page: a row's sums take the tokens that its mask hides times zero, which
/// needs them finite.
fn clear(device: &mut Device, pages: &HbmBuffer) -> Result<(), Error> {
    const BYTES: usize = 1 << 26;
    let size = pages.size();
    let bytes = size.min(BYTES);
    let zeros = Tensor::<host::Dram>::empty(vec![bytes], Dtype::U8)?;
    let zeros = block_on(zeros.to_device(device).into_future())?;
    let mut pairs = (0..size)
        .step_by(bytes)
        .map(|at| {
            let len = bytes.min(size - at);
            Ok((zeros.buffer().alias(..len)?, pages.alias(at..at + len)?))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    // The zeros stay until the copies have read them.
    block_on(
        (device
            .pdma
            .copy(pairs.iter_mut().map(|(from, to)| (&*from, to))))
        .submit(),
    )?;
    Ok(())
}

/// Bytes of a request's gated values, one entry for all layers.
const PAST_BYTES: usize = PastPool::TABLE_BYTES;

impl Hybrid for ForCausalLM {
    type Chips = Chips;
    type Blocks = KvPages;
    type States = States;
    type Constants = Constants;
    type Resident = ();
    type Host = Lookup;
    type Input = Input;
    type Returned = m![{ Symbol<Owner> }, Picked];

    const TOKENS: usize = Chips::SIZE * ROWS;
    const ROWS: usize = ROWS;
    const LAYERS: usize = DELTA_LAYERS + ATTN_LAYERS;
    const WINDOW: usize = Pages::SIZE * PAGE;
    const BLOCK: usize = PAGE;
    const BLOCK_BYTES: usize = KvPages::PAGE_BYTES;
    /// The recurrent layers share an entry's gated values.
    const STATE_BYTES: usize =
        Recurrent::ENTRY_BYTES + PAST_BYTES.div_ceil(DELTA_LAYERS).next_multiple_of(8);

    fn pack(part: &Part<'_>) -> Result<Vec<(Vec<Array>, Batch)>, Error> {
        let moves = |(read, write): (Option<u32>, u32)| read.is_some_and(|read| read != write);
        if (0..part.sequences.len()).any(|sequence| moves(part.states(sequence))) {
            return Err(Error::Unsupported {
                name: "cache".into(),
                reason: "a request writes the recurrent state that it reads".into(),
            });
        }
        let launches = Launch::split(part);
        Ok(launches.iter().map(|launch| launch.pack(part)).collect())
    }

    /// Embeds the run of tokens that ends at each row, waiting for the call's token IDs.
    fn embed(
        Lookup(table): &Lookup,
        device: &mut Device,
        ids: &HbmBuffer,
        metadata: &Metadata,
        recent: &mut [[u32; CONTEXT]],
    ) -> Result<Vec<HbmBuffer>, Error> {
        let Some(table) = table else {
            unreachable!("only an update holds no table")
        };
        let ids = block_on(ids.slice(0, ..)?.to_host(&mut device.pdma).into_future())?;
        let tokens: Vec<u32> = (ids.as_chunks().0.iter())
            .map(|&id| u32::from_le_bytes(id))
            .collect();
        let sequences = (metadata.sequences.iter().cloned())
            .zip(metadata.past.iter().copied())
            .zip(metadata.states.iter().map(|&entry| entry as usize))
            .map(|((rows, past), entry)| (rows, past, entry));
        let runs = table.runs(&tokens, sequences, recent);

        // Each launch's rows, and those it pads them with, follow those of the launch before it. It
        // reads no other, so the rest of its table may overlap the next one's.
        let (mut placed, mut starts) = (Vec::new(), Vec::new());
        for batch in metadata.batches.iter() {
            let first = placed.len();
            starts.push(first * table.bytes());
            // Every chip holds all of the rows, so those of the first are the launch's.
            let own = (batch.rows.iter()).filter(|(_, filled)| filled.end <= ROWS);
            let rows: Vec<usize> = own.flat_map(|(read, _)| read.clone()).collect();
            let (sequence, position) = metadata.position(rows[0]);
            let alone = metadata.sequences[sequence].contains(&rows[rows.len() - 1]);
            let prompt = alone && position.is_multiple_of(ALIGNED);
            placed.extend(rows.iter().map(|&row| Some(runs[row])));
            placed.resize(first + Launch::room(rows.len(), prompt), None);
        }
        let embedded = table.embed(&placed)?;
        let size = starts
            .last()
            .map_or(0, |start| start + ROWS * table.bytes());
        let held = HbmBuffer::alloc(&*device, size)?;
        let mut chips = (0..Chips::SIZE)
            .map(|_| held.alias(..embedded.len()))
            .collect::<Result<Vec<_>, _>>()?;
        let pairs = (chips.iter_mut().enumerate())
            .map(|(chip, held)| Ok((embedded.slice(..)?, held.slice_mut(chip, ..)?)))
            .collect::<Result<Vec<_>, Error>>()?;
        drop(accepted(Box::pin(device.pdma.to_hbm(pairs).submit()))?);
        (starts.into_iter())
            .map(|start| Ok(held.alias(start..start + ROWS * table.bytes())?))
            .collect()
    }

    fn bind(
        tokens: &HbmBuffer,
        views: &mut impl Iterator<Item = HbmBuffer>,
        _: usize,
        (): &(),
    ) -> Result<Input, Error> {
        bind(tokens, views)
    }

    fn place(device: &mut Device) -> Result<(Constants, ()), Error> {
        Ok((constants(device)?, ()))
    }

    /// All keys of every layer, then all values, then all index keys: a gather reaches a page by
    /// its offset in a pool, so nothing may part a pool.
    fn blocks(device: &mut Device, layers: &[Tensor]) -> Result<KvPages, Error> {
        let pages = Tensor::joined(layers)?;
        clear(device, &pages)?;
        let heads = pages.size() / KvPages::PAGE_BYTES * PAGE * KEY_BYTES;
        let (keys, rest) = pages.split_at(heads)?;
        let (values, index) = rest.split_at(heads)?;
        // SAFETY: the metadata of a call holds no page ID outside its cache.
        unsafe {
            Ok(KvPages {
                keys: Pool::from_buffer(keys)?,
                values: Pool::from_buffer(values)?,
                index: Pool::from_buffer(index)?,
            })
        }
    }

    fn states(layers: &[Tensor]) -> Result<States, Error> {
        let entries = layers[0].shape()[0];
        let recurrent = layers.len() * entries * Recurrent::ENTRY_BYTES;
        let (recurrent, past) = Tensor::joined(layers)?.split_at(recurrent)?;
        let (past, _) = past.split_at(entries * PAST_BYTES)?;
        Ok(States {
            recurrent: states(recurrent)?,
            // SAFETY: the metadata of a call holds no state ID outside its cache.
            past: unsafe { Pool::from_buffer(past) }?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::Table;
    use super::super::tests::{sequence, sequences};
    use super::*;

    fn split(singles: usize, prompts: &[(usize, usize)], fresh: usize) -> Vec<Launch> {
        let sequences = sequences(singles, prompts, fresh);
        Launch::split(&Part::new(&sequences, 0, 0).unwrap())
    }

    /// Requests that decode launch together, 128 at most; a prompt alone, from a multiple of
    /// sixteen on.
    #[test]
    fn splits_calls_into_launches() {
        let sizes = |singles, prompts: &[(usize, usize)]| -> Vec<(bool, usize)> {
            (split(singles, prompts, 0).iter())
                .map(|launch| (matches!(launch, Launch::Decode(_)), launch.rows().len()))
                .collect()
        };
        assert_eq!(sizes(130, &[]), [(true, 128), (true, 2)]);
        assert_eq!(
            sizes(2, &[(26, 0), (300, 32)]),
            [(true, 2), (false, 26), (false, 300)]
        );
        // A lone token without a cache has no state to decode from.
        assert_eq!(
            split(2, &[], 1),
            [Launch::Decode(vec![(1, 0)]), Launch::Prompt(0, 0..1)]
        );
        assert_eq!(
            split(0, &[(5, 14)], 0),
            [
                Launch::Decode(vec![(0, 0)]),
                Launch::Decode(vec![(0, 1)]),
                Launch::Prompt(0, 2..5)
            ]
        );
        assert_eq!(sizes(0, &[(3, 1)]), [(true, 1); 3]);
    }

    /// Every row that a leaf reads is written, whichever form each leaf takes for the launch.
    #[test]
    fn fills_the_rows_of_every_leaf() {
        let decode = |requests| Launch::room(requests, false);
        assert_eq!([1, 16, 17, 32, 33].map(decode), [32, 32, 128, 128, 128]);
        let prompt = |rows| Launch::room(rows, true);
        assert_eq!([1, 256, 257, 1024].map(prompt), [256, 256, 512, 1024]);
    }

    /// Offsets name each request's own entry, pages and past tokens; only rows without one take the
    /// scratch.
    #[test]
    fn places_requests_and_scratch() -> Result<(), Error> {
        let sequences = [sequence(1, 1024, &[7, 3], 1), sequence(1, 2, &[5], 2)];
        let part = Part::new(&sequences, 0, 0)?;
        let tables = Tables::new(&part, &[(0, 0), (1, 0)]);
        let states = &tables.states[3];
        let bytes = Recurrent::STATE_BYTES as i32;
        assert_eq!(
            (states.len(), &states[..3]),
            (REQUESTS, &[bytes, 2 * bytes, 0][..])
        );
        // By page, then by row: request 0 has begun two pages, request 1 one.
        let keys = &tables.few_pages[0];
        let at = |page: usize| (page * PAGE * KEY_BYTES) as i32;
        assert_eq!(keys.len(), 4 * FEW_PAGES);
        assert_eq!(keys[..3], [at(7), at(5), 0]);
        assert_eq!(keys[FEW_PAGES..FEW_PAGES + 3], [at(3), at(5), 0]);
        assert!(tables.pages[0].is_empty());
        let value = |entry: usize, slot: usize| ((entry * ALIGNED + slot) * VALUES) as i32;
        assert_eq!(tables.values[0][..2], [value(1, 7), value(2, 9)]);
        assert_eq!(tables.values[3][..3], [value(1, 0), value(2, 2), 0]);
        Ok(())
    }

    /// A slot keeps the last live token of its residue, or what it held before a short tile.
    #[test]
    fn keeps_the_latest_values() {
        for live in [1usize, 5, 16, 200, 256, 257, 300, 1024] {
            for tile in 0..live.div_ceil(TILE) {
                let window: Vec<usize> = (0..ALIGNED + TILE)
                    .take_while(|at| at + tile * TILE < live + ALIGNED)
                    .collect();
                for slot in 0..ALIGNED {
                    let want = window
                        .iter()
                        .rev()
                        .find(|&&at| at % ALIGNED == slot)
                        .unwrap();
                    assert_eq!(latest(live, tile, slot), *want, "{live} {tile} {slot}");
                }
            }
        }
    }

    /// On a chip, the keys of its own experts for a live row's ten choices alone lie in its range.
    #[test]
    fn keys_name_the_live_choices_of_a_chip() {
        let live = 3;
        for (chip, places) in keys(4).chunks_exact(ROWS * Choice::SIZE).enumerate() {
            for expert in [0, 127, 128, 255, 384, 511] {
                for (place, &offset) in places.iter().enumerate().take(5 * Choice::SIZE) {
                    let key = (expert as i32 * KEYED as i32).wrapping_add(offset);
                    let alive = place < live * Choice::SIZE;
                    let key = key.wrapping_sub(if alive { DEAD as i32 } else { 0 });
                    let own = key.wrapping_sub(i32::MIN) as u32 as usize;
                    let served = alive && place % Choice::SIZE < 10 && expert / LOCAL == chip;
                    let want = (expert % LOCAL) * KEYED + place;
                    assert_eq!(own < LOCAL * KEYED, served, "{chip} {expert} {place}");
                    assert!(!served || own == want, "{chip} {expert} {place}");
                }
            }
        }
    }

    /// A request goes on from the entry it reads, in place.
    #[test]
    fn refuses_to_move_a_state() -> Result<(), Error> {
        let mut sequences = [sequence(1, 4, &[1], 1)];
        ForCausalLM::pack(&Part::new(&sequences, 0, 0)?)?;
        sequences[0].cache[1] = Table::Recurrent {
            read: Some(3),
            write: vec![1],
        };
        let moved = ForCausalLM::pack(&Part::new(&sequences, 0, 0)?);
        assert!(matches!(moved, Err(Error::Unsupported { .. })));
        Ok(())
    }
}
