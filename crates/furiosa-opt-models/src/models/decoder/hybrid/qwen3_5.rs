//! The launches of the dense hybrid: requests that decode, by how many attend together, or a run of
//! one prompt.

use super::{
    Array, BLOCKS, Batch, Bind, Hybrid, Part, Reads, Row, SCRATCH, TURNS, WINDOW, WINDOWS, WORD,
    float, on_every_chip, placed, rotations, select, solves, states, whole,
};
use crate::Error;
use crate::checkpoint::config::decoder::hybrid::ROTATED;
use crate::models::arrays::Arrays;
use crate::tensor::{Tensor, alias};
use furiosa_opt_kernels::models::decoder::qwen3_5::{
    ATTN_LAYERS, Chips, Constants, DELTA_LAYERS, DeltaTables, DeviceContext, ForCausalLM, Hidden,
    Input, KvBlocks, KvTables, MaxRows, Offsets, Owner, ShardRows1k, States,
};
use furiosa_opt_kernels::tensor::cache::Block;
use furiosa_opt_std::prelude::*;
use std::iter;
use std::ops::Range;

/// Token rows of a chip.
const SHARD: usize = ShardRows1k::SIZE;
/// Positions of a prompt's key tile, and its rows.
const SPAN: usize = 512;
const TILE: usize = 256;
/// Tiles before a prompt's first that a wide launch's masks start at.
const HIDDEN: usize = 6 * TILE;
/// Spans that a prompt's rows read at most, those of rows past its end included.
const SPANS: usize = WINDOWS * WINDOW / SPAN + 8;
/// Parts of a lone row's positions, each read as a row of its own.
const PARTS: usize = 8;
const HIDES: f32 = f32::NEG_INFINITY;
/// Bytes of a row of queries or keys, and of values, of every chip's heads.
const KEY_BYTES: i32 = 2 * 2048;
const VALUE_BYTES: i32 = 2 * 3072;
/// Blocks that hold no request.
const NONE: &[u32] = &[SCRATCH];

/// The masks of rows by the positions they see, zero up to the last one, and the rotations.
pub(crate) struct Resident {
    /// Over [`WINDOW`] positions, a row for each count of visible ones from none.
    row: HbmBuffer,
    /// Over [`SPAN`] positions, a row for each count from [`HIDDEN`] below one.
    span: HbmBuffer,
    /// The rotations, low then high, of a row at each position a wide launch reaches.
    turns: (HbmBuffer, HbmBuffer),
}

impl Resident {
    /// The rotations of `rows` rows from position `first`.
    fn turns<E: M>(
        &self,
        first: usize,
        rows: usize,
    ) -> Result<(HbmTensor<bf16, Chips, E>, HbmTensor<bf16, Chips, E>), Error> {
        let bytes = |row: usize| row * ROTATED * size_of::<bf16>();
        let range = bytes(first)..bytes(first + rows);
        let (low, high) = &self.turns;
        Ok((alias(low, range.clone())?, alias(high, range)?))
    }
}

/// The bytes of [`Resident::row`]'s row that sees `count` positions.
fn row_bytes(count: usize) -> Range<usize> {
    count * WINDOW * WORD..(count + 1) * WINDOW * WORD
}

/// The bytes of [`Resident::span`] of `tiles` tiles from row `first`.
fn tile_bytes(first: usize, tiles: usize) -> Range<usize> {
    first * SPAN * WORD..(first + tiles * TILE) * SPAN * WORD
}

/// The spans of positions that a prompt's launch of `capacity` rows after `past` positions reads,
/// and how many of them its rows see whole: all but the last few, in which the rows themselves lie.
fn spans(past: usize, capacity: usize) -> (usize, usize) {
    let count = (past + capacity).div_ceil(SPAN);
    (count, count.saturating_sub(2 + capacity / SPAN))
}

/// One launch: the sequences that decode, or the rows of one sequence's prompt.
#[derive(Debug, PartialEq, Eq)]
enum Launch {
    One(usize),
    Few(Vec<usize>),
    Many(Vec<usize>),
    Short(usize, Range<usize>),
    Block(usize, Range<usize>),
    Wide(usize, Range<usize>),
}

impl Launch {
    fn split(part: &Part<'_>) -> Vec<Self> {
        let (decode, others) = part.split();
        let (first, prompts): (Vec<_>, Vec<_>) =
            (others.into_iter()).partition(|&at| part.len(at) == 1);
        let mut launches: Vec<_> = first.into_iter().map(Self::One).collect();
        launches.extend(
            (decode.chunks(Self::MANY)).map(|sequences| match *sequences {
                [sequence] => Self::One(sequence),
                _ if sequences.len() <= Self::FEW => Self::Few(sequences.to_vec()),
                _ => Self::Many(sequences.to_vec()),
            }),
        );
        for sequence in prompts {
            let (mut start, end) = (0, part.len(sequence));
            while start < end {
                let rest = end - start;
                let rows = |most: usize| start..start + rest.min(most);
                // Two blocks take less time than a wide launch, and three more.
                let launch = if rest > 2 * Self::BLOCK {
                    Self::Wide(sequence, rows(Self::WIDE))
                } else if rest > Self::SHORT {
                    Self::Block(sequence, rows(Self::BLOCK))
                } else {
                    Self::Short(sequence, rows(rest))
                };
                start += launch.rows().min(rest);
                launches.push(launch);
            }
        }
        launches
    }

    const FEW: usize = 16;
    const SHORT: usize = 32;
    const MANY: usize = 128;
    const BLOCK: usize = 256;
    const WIDE: usize = MaxRows::SIZE;

    /// Whether each row is a request's next token, or all are one request's prompt.
    fn decodes(&self) -> bool {
        match self {
            Self::One(_) | Self::Few(_) | Self::Many(_) => true,
            Self::Short(..) | Self::Block(..) | Self::Wide(..) => false,
        }
    }

    /// Rows that its tables hold.
    fn rows(&self) -> usize {
        match self {
            Self::One(_) => 1,
            Self::Few(_) => Self::FEW,
            Self::Short(..) => Self::SHORT,
            Self::Many(_) => Self::MANY,
            Self::Block(..) => Self::BLOCK,
            Self::Wide(..) => Self::WIDE,
        }
    }

    /// The rows that a chip holds, in order, of a launch that splits them over the chips; none of one
    /// whose every chip holds all.
    fn held(&self) -> Option<usize> {
        match self {
            Self::One(_) | Self::Few(_) | Self::Short(..) => None,
            Self::Many(_) | Self::Block(..) | Self::Wide(..) => Some(self.rows() / Chips::SIZE),
        }
    }

    /// The token rows, on every chip, that hold the launch's `rows`.
    fn placed(&self, rows: Vec<(Range<usize>, Range<usize>)>) -> Vec<(Range<usize>, Range<usize>)> {
        let Some(held) = self.held() else {
            return on_every_chip(rows, Chips::SIZE, SHARD);
        };
        let mut placed = Vec::new();
        for (read, filled) in rows {
            let (mut from, mut row) = (read.start, filled.start);
            while from < read.end {
                let (chip, local) = (row / held, row % held);
                let taken = (read.end - from).min(held - local);
                let first = chip * SHARD + local;
                placed.push((from..from + taken, first..first + taken));
                (from, row) = (from + taken, row + taken);
            }
        }
        placed
    }

    fn pack(&self, part: &Part<'_>) -> (Vec<Array>, Batch) {
        let capacity = self.rows();
        let mut tables = Tables::default();
        // The spans a prompt's launch reads.
        let mut spanned = 0;
        // The row of each of the launch's, what each reads of the paged cache, and the live ones.
        let (rows, sees, live): (Vec<Option<Row>>, Vec<(&[u32], usize)>, usize);
        let slot = |row: Row| (part.stored(row, Block::SIZE) * KvBlocks::ROW_BYTES) as i32;
        let position = |row: &Option<Row>| row.map_or(0, |row| part.position(row));
        let of = |sequence: usize, rows: &Range<usize>| -> Vec<Option<Row>> {
            rows.clone().map(|row| Some((sequence, row))).collect()
        };
        match *self {
            Self::One(sequence) => {
                let row = (sequence, 0);
                tables.seat = seat(part, sequence, 0);
                tables.fresh = i32::from(part.states(sequence).0.is_none());
                tables.slots_8 = vec![slot(row)];
                tables.rot_8 =
                    rotations(iter::once(part.position(row)).chain(iter::repeat_n(0, 7)));
                let (blocks, count) = part.sees(row, Block::SIZE);
                (rows, sees, live) = (vec![Some(row)], parts(blocks, count), 1);
            }
            Self::Few(ref sequences) | Self::Many(ref sequences) => {
                // A place past the last request repeats its lot's first, and a lot without one takes
                // the scratch entry: the kernel moves lots whole.
                let lots = |places: usize, lot: usize| -> Vec<Option<Row>> {
                    (0..places)
                        .map(|at| sequences.get(at).or(sequences.get(at / lot * lot)))
                        .map(|sequence| sequence.map(|&sequence| (sequence, 0)))
                        .collect()
                };
                let slots =
                    |rows: &[Option<Row>]| rows.iter().map(|row| row.map_or(0, slot)).collect();
                if let Self::Few(_) = self {
                    let half = capacity / 2;
                    rows = lots(capacity, half);
                    tables.rows_16 = offsets(part, &rows, States::ROWS_BYTES, capacity);
                    let [read, write] = offsets(part, &rows, States::STATE_BYTES, capacity);
                    tables.states_16 = [0, half]
                        .map(|at| [&read, &write].map(|states| states[at..at + half].to_vec()));
                    tables.slots_16 = slots(&rows);
                    tables.rot_16 = rotations(rows.iter().map(position));
                } else {
                    // The recurrence takes lots of 16 in pairs, and moves the past rows of all lots.
                    rows = lots(sequences.len().next_multiple_of(32), 16);
                    tables.rows_128 = offsets(part, &rows, States::ROWS_BYTES, capacity);
                    tables.states_128 = offsets(part, &rows, States::STATE_BYTES, rows.len());
                    tables.slots_128 = slots(&rows);
                    tables.rot_128 = rotations(rows.iter().map(position));
                }
                sees = (rows.iter())
                    .map(|row| row.map_or((NONE, 1), |row| part.sees(row, Block::SIZE)))
                    .collect();
                live = match self {
                    Self::Few(_) => capacity,
                    _ => sequences.len(),
                };
            }
            Self::Short(sequence, ref own) => {
                live = own.len();
                rows = of(sequence, own);
                tables.seat = seat(part, sequence, own.start);
                tables.fresh = i32::from(own.start == 0 && part.states(sequence).0.is_none());
                tables.live = marks(live, capacity);
                // The rows it keeps follow the three before them.
                tables.tails = [KEY_BYTES, VALUE_BYTES].map(|bytes| tail(live, bytes));
                tables.slots_32 = rows.iter().flatten().copied().map(slot).collect();
                tables.slots_32.resize(capacity, 0);
                let padding = iter::repeat_n(0, capacity - live);
                tables.rot_32 = rotations(rows.iter().map(position).chain(padding));
                sees = (rows.iter().flatten())
                    .map(|&row| part.sees(row, Block::SIZE))
                    .collect();
            }
            Self::Block(sequence, ref own) | Self::Wide(sequence, ref own) => {
                live = own.len();
                rows = of(sequence, own);
                tables.seat = seat(part, sequence, own.start);
                tables.fresh = i32::from(own.start == 0 && part.states(sequence).0.is_none());
                tables.live = marks(live, capacity);
                let (count, whole) = spans(part.position((sequence, own.start)), capacity);
                let (slots, keys) = match self {
                    Self::Block(..) => (&mut tables.slots_256, KEY_BYTES),
                    // Its queries and its keys lie apart.
                    _ => (&mut tables.slots_1k, KEY_BYTES / 2),
                };
                *slots = padded(part, sequence, own, capacity);
                tables.tails = [keys, VALUE_BYTES].map(|bytes| tail(live - 3, bytes));
                // The masks of a block's last span but one, of its last, and of any other.
                let tiles = (0..count).map(|at| *[2, 0].get(at).unwrap_or(&3));
                tables.pf256_tiles = tiles
                    .flat_map(|tile| [tile_bytes(tile * TILE, 1).start as i32; 2])
                    .collect();
                spanned = count;
                let span = SPAN / Block::SIZE;
                let blocks = part.blocks(sequence).iter();
                tables.spans = blocks
                    .map(|&block| (block as usize * KvBlocks::BLOCK_BYTES) as i32)
                    .collect();
                // A wide launch past the first span reads four, whether its rows reach them or not.
                tables.spans.resize(count.max(4) * span, 0);
                tables.spans.rotate_left(whole * span);
                sees = Vec::new();
            }
        }

        let decoding = match self {
            Self::Few(sequences) | Self::Many(sequences) => sequences.len(),
            _ => live,
        };
        let kept = part.kept(rows.iter().take(decoding).copied());
        let (most, selected, kept) = select(&kept, Chips::SIZE, SHARD, self.held());
        let reads = Reads::new(&sees, capacity.max(PARTS), KvBlocks::BLOCK_BYTES);
        let head = [
            i32::from(self.decodes()),
            live as i32,
            reads.windows as i32,
            spanned as i32,
            self.held().unwrap_or(capacity) as i32,
            most,
        ];
        let mut arrays: Vec<Array> = head.map(|value| (vec![value], 1)).into();
        arrays.push((selected, Chips::SIZE * SHARD));
        match self {
            Self::Many(_) => tables.d128 = Some(reads),
            Self::One(_) | Self::Few(_) | Self::Short(..) => tables.b16 = Some(reads),
            Self::Block(..) | Self::Wide(..) => {}
        }
        arrays.extend(tables.arrays());
        ForCausalLM::batch(arrays, self.placed(part.reads(rows)), kept)
    }
}

/// The bytes that each of `rows` reads and writes of recurrent entries of `bytes`, and those of the
/// scratch entry up to `places`.
fn offsets(part: &Part<'_>, rows: &[Option<Row>], bytes: usize, places: usize) -> [Vec<i32>; 2] {
    [0, 1].map(|side| {
        let states = rows.iter().map(|row| {
            row.map_or(SCRATCH, |(sequence, _)| {
                let (read, write) = part.states(sequence);
                [read.unwrap_or(write), write][side]
            })
        });
        let padding = iter::repeat_n(SCRATCH, places - rows.len());
        (states.chain(padding))
            .map(|state| (state as usize * bytes) as i32)
            .collect()
    })
}

/// The arrays of a launch by the names its kernel gives them; one that it does not read is empty.
#[derive(Default)]
struct Tables {
    seat: [i32; 2],
    fresh: i32,
    rows_16: [Vec<i32>; 2],
    rows_128: [Vec<i32>; 2],
    states_16: [[Vec<i32>; 2]; 2],
    states_128: [Vec<i32>; 2],
    slots_8: Vec<i32>,
    slots_16: Vec<i32>,
    slots_32: Vec<i32>,
    slots_128: Vec<i32>,
    slots_256: Vec<i32>,
    slots_1k: Vec<i32>,
    b16: Option<Reads>,
    d128: Option<Reads>,
    spans: Vec<i32>,
    pf256_tiles: Vec<i32>,
    live: Vec<i32>,
    tails: [Vec<i32>; 2],
    rot_8: (Vec<i32>, Vec<i32>),
    rot_16: (Vec<i32>, Vec<i32>),
    rot_32: (Vec<i32>, Vec<i32>),
    rot_128: (Vec<i32>, Vec<i32>),
}

impl Tables {
    /// The arrays in the order [`Hybrid::bind`] takes them.
    fn arrays(self) -> impl Iterator<Item = Array> {
        let reads = |reads: Option<Reads>| {
            let Some(reads) = reads else {
                return Default::default();
            };
            let seen = reads.seen.iter();
            let seen = seen.map(|&count| row_bytes(count).start as i32);
            [reads.entries, reads.lengths, seen.collect()]
        };
        let pair = |[read, write]: [Vec<i32>; 2], words: usize| [(read, words), (write, words)];
        let turns =
            |(low, high): (Vec<i32>, Vec<i32>), rows: usize| pair([low, high], rows * ROTATED / 2);
        let [b16_entries, b16_lengths, b16_seen] = reads(self.b16);
        let [d128_entries, d128_lengths, d128_seen] = reads(self.d128);
        let [near, far] = self.states_16;
        let [seat_read, seat_write] = self.seat;
        let mut arrays = vec![
            (vec![seat_read], 1),
            (vec![seat_write], 1),
            (vec![self.fresh], 1),
        ];
        arrays.extend(pair(self.rows_16, 16));
        arrays.extend(pair(self.rows_128, 128));
        arrays.extend(pair(near, 8));
        arrays.extend(pair(far, 8));
        arrays.extend(pair(self.states_128, 128));
        arrays.extend([
            (self.slots_8, 8),
            (self.slots_16, 16),
            (self.slots_32, 32),
            (self.slots_128, 128),
            (self.slots_256, 256),
            (self.slots_1k, 1024),
            (b16_entries, 128 * 8 * BLOCKS),
            (d128_entries, 256 * 8 * BLOCKS),
            (self.spans, SPANS * SPAN / Block::SIZE),
            (self.live, 1024),
        ]);
        arrays.extend(self.tails.map(|tail| (tail, 3)));
        arrays.extend(turns(self.rot_8, 8));
        arrays.extend(turns(self.rot_16, 16));
        arrays.extend(turns(self.rot_32, 32));
        arrays.extend(turns(self.rot_128, 128));
        arrays.extend([
            (b16_lengths, 128 * 8),
            (b16_seen, 128 * 8),
            (d128_lengths, 256 * 8),
            (d128_seen, 256 * 8),
            (self.pf256_tiles, SPANS * 2),
        ]);
        arrays.into_iter()
    }
}

/// The blocks of a lone row that sees `count` positions in [`PARTS`] equal runs, and the positions
/// it sees of each. The last ones hold none if there are few.
fn parts(blocks: &[u32], count: usize) -> Vec<(&[u32], usize)> {
    let part = blocks.len().div_ceil(PARTS);
    (blocks.chunks(part).enumerate())
        .map(|(at, blocks)| {
            let first = at * part * Block::SIZE;
            (blocks, (count - first).min(part * Block::SIZE))
        })
        .collect()
}

/// One for each of the first `len` rows of a launch, and zero for the others.
fn marks(len: usize, capacity: usize) -> Vec<i32> {
    (0..capacity)
        .map(|row| float(f32::from(row < len)))
        .collect()
}

/// The bytes of three rows of `bytes` each from row `first`.
fn tail(first: usize, bytes: i32) -> Vec<i32> {
    [0, 1, 2].map(|row| (first as i32 + row) * bytes).to_vec()
}

/// The slots of a launch's `rows` of a sequence. One past the prompt's end fills what its last block
/// has left, which no one else reads, then the scratch block.
fn padded(part: &Part<'_>, sequence: usize, rows: &Range<usize>, capacity: usize) -> Vec<i32> {
    let mut stored: Vec<_> = (rows.clone())
        .map(|row| part.stored((sequence, row), Block::SIZE))
        .collect();
    if rows.end == part.len(sequence) {
        let last = stored[stored.len() - 1];
        stored.extend(last + 1..(last + 1).next_multiple_of(Block::SIZE));
    }
    stored.extend((0..capacity).map(|at| at % Block::SIZE));
    stored.truncate(capacity);
    (stored.into_iter())
        .map(|row| (row * KvBlocks::ROW_BYTES) as i32)
        .collect()
}

/// The masks over `positions` of rows that see each of `counts` of them.
fn masks(counts: impl Iterator<Item = isize>, positions: usize) -> Vec<i32> {
    counts
        .flat_map(|count| {
            let visible = count.clamp(0, positions as isize) as usize;
            iter::repeat_n(float(0.0), visible)
                .chain(iter::repeat_n(float(HIDES), positions - visible))
        })
        .collect()
}

impl Hybrid for ForCausalLM {
    type Chips = Chips;
    type Blocks = KvBlocks;
    type States = States;
    type Constants = Constants;
    type Resident = Resident;
    type Host = ();
    type Input = Input;
    type Returned = m![Owner, ShardRows1k];

    const TOKENS: usize = Chips::SIZE * SHARD;
    const ROWS: usize = MaxRows::SIZE;
    const LAYERS: usize = DELTA_LAYERS + ATTN_LAYERS;
    const BLOCK_BYTES: usize = KvBlocks::BLOCK_BYTES;
    const STATE_BYTES: usize = States::ENTRY_BYTES;

    fn pack(part: &Part<'_>) -> Result<Vec<(Vec<Array>, Batch)>, Error> {
        let launches = Launch::split(part);
        Ok(launches.iter().map(|launch| launch.pack(part)).collect())
    }

    fn bind(
        tokens: &HbmBuffer,
        v: &mut impl Iterator<Item = HbmBuffer>,
        first: usize,
        resident: &Resident,
    ) -> Result<Input, Error> {
        // The positions cached in the spans that a launch's rows do not see whole. One that decodes
        // binds these windows too, and reads none.
        let hidden = |capacity| first - spans(first, capacity).1 * SPAN;
        Ok(Input {
            decode: Bind::bind(v)?,
            live: Bind::bind(v)?,
            windows: Bind::bind(v)?,
            spans: Bind::bind(v)?,
            held: Bind::bind(v)?,
            tokens: alias(tokens, ..)?,
            selected: (Bind::bind(v)?, Bind::bind(v)?),
            delta: DeltaTables {
                seat: (Bind::bind(v)?, Bind::bind(v)?),
                fresh: Bind::bind(v)?,
                rows_16: bound(v)?,
                rows_128: bound(v)?,
                states_16: [bound(v)?, bound(v)?],
                states_128: bound(v)?,
            },
            kv: KvTables {
                slots_8: Bind::bind(v)?,
                slots_16: Bind::bind(v)?,
                slots_32: Bind::bind(v)?,
                slots_128: Bind::bind(v)?,
                slots_256: Bind::bind(v)?,
                slots_1k: Bind::bind(v)?,
                b16_entries: Bind::bind(v)?,
                d128_entries: Bind::bind(v)?,
                spans: Bind::bind(v)?,
            },
            context: DeviceContext {
                live: Bind::bind(v)?,
                tail_qk: Bind::bind(v)?,
                tail_v: Bind::bind(v)?,
                rot_8: (Bind::bind(v)?, Bind::bind(v)?),
                rot_16: (Bind::bind(v)?, Bind::bind(v)?),
                rot_32: (Bind::bind(v)?, Bind::bind(v)?),
                rot_128: (Bind::bind(v)?, Bind::bind(v)?),
                rot_256: resident.turns(first, Launch::BLOCK)?,
                rot_1k: resident.turns(first, Launch::WIDE)?,
                b16_lengths: Bind::bind(v)?,
                b16_seen: Bind::bind(v)?,
                d128_lengths: Bind::bind(v)?,
                d128_seen: Bind::bind(v)?,
                // A row sees each span a span further than the one after it.
                pf256_bias: alias(
                    &resident.span,
                    tile_bytes(hidden(Launch::BLOCK) + HIDDEN - SPAN, 4),
                )?,
                pf256_tiles: Bind::bind(v)?,
                pf1k_bias: alias(&resident.span, tile_bytes(hidden(Launch::WIDE), 10))?,
            },
        })
    }

    fn place(device: &mut Device) -> Result<(Constants, Resident), Error> {
        placed(device, &tables(), hold)
    }

    fn blocks(_: &mut Device, layers: &[Tensor]) -> Result<KvBlocks, Error> {
        let layers = layers.iter().cloned().map(Tensor::into_buffer);
        // SAFETY: the metadata of a call holds no block ID outside its cache.
        Ok(unsafe { KvBlocks::from_buffers(layers) }?)
    }

    fn states(layers: &[Tensor]) -> Result<States, Error> {
        states(Tensor::joined(layers)?)
    }
}

/// The arrays of [`Constants`], then those of [`Resident`].
fn tables() -> Vec<Array> {
    const T: usize = 32;
    let square = |pick: &dyn Fn(usize, usize) -> bool| -> Vec<i32> {
        (0..T * T)
            .map(|at| float(f32::from(pick(at / T, at % T))))
            .collect()
    };
    let mut squares = vec![
        square(&|t, u| u < t),
        square(&|t, u| u <= t),
        square(&|t, u| t == u),
    ];
    squares.extend((0..3).map(|step| square(&|column, row| solves(step, row, column))));
    squares.extend((3..6).map(|step| square(&|row, column| solves(step, row, column))));
    let lanes = |value: f32| whole(vec![float(value); 8]);
    // Rows past a prompt's end turn as the first ones do; none is read.
    let padding = ..Launch::WIDE * ROTATED / 2;
    let turns = |turns: &[i32]| whole([turns, &turns[padding]].concat());
    let last = (4 * SPAN + Launch::WIDE) as isize;
    vec![
        lanes(1.0 / 128.0_f32.sqrt()),
        lanes(-1.0),
        lanes(1e-6),
        whole(squares.concat().repeat(32)),
        whole(vec![0; SHARD * Hidden::SIZE / 2 / 2]),
        whole(masks(0..=WINDOW as isize, WINDOW)),
        whole(masks(1 - HIDDEN as isize..=last, SPAN)),
        turns(&TURNS.0),
        turns(&TURNS.1),
    ]
}

fn hold(v: &mut std::vec::IntoIter<HbmBuffer>) -> Result<(Constants, Resident), Error> {
    let (inv_sqrt_dk, neg_one) = (Bind::bind(v)?, Bind::bind(v)?);
    let (epsilon, masks, zeros) = (Bind::bind(v)?, Bind::bind(v)?, Bind::bind(v)?);
    let resident = Resident {
        row: Arrays::next(v)?,
        span: Arrays::next(v)?,
        turns: (Arrays::next(v)?, Arrays::next(v)?),
    };
    let constants = Constants {
        inv_sqrt_dk,
        neg_one,
        epsilon,
        masks,
        biases: alias(&resident.row, ..)?,
        zeros,
    };
    Ok((constants, resident))
}

fn bound<W: M>(views: &mut impl Iterator<Item = HbmBuffer>) -> Result<Offsets<W>, Error> {
    Ok(Offsets {
        read: Bind::bind(views)?,
        write: Bind::bind(views)?,
    })
}

/// The recurrent entries that a launch of a sequence from its row `start` reads and writes. The rows
/// before `start` left their state in the entry the sequence writes.
fn seat(part: &Part<'_>, sequence: usize, start: usize) -> [i32; 2] {
    let (read, write) = part.states(sequence);
    let read = read.filter(|_| start == 0).unwrap_or(write);
    [read, write].map(|state| state as i32)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{sequence, sequences};
    use super::super::{POSITIONS, Table};
    use super::*;

    fn split(singles: usize, prompts: &[(usize, usize)], fresh: usize) -> Vec<Launch> {
        let sequences = sequences(singles, prompts, fresh);
        Launch::split(&Part::new(&sequences, 0, 0).unwrap())
    }

    /// Requests that decode launch by their number, prompts by the rows left and those cached.
    #[test]
    fn splits_calls_into_launches() {
        const ONE: (bool, usize) = (true, 1);
        const FEW: (bool, usize) = (true, 16);
        const MANY: (bool, usize) = (true, 128);
        const SHORT: (bool, usize) = (false, 32);
        const BLOCK: (bool, usize) = (false, 256);
        const WIDE: (bool, usize) = (false, 1024);
        let sizes = |singles, prompts: &[(usize, usize)], fresh| -> Vec<_> {
            (split(singles, prompts, fresh).iter())
                .map(|launch| (launch.decodes(), launch.rows()))
                .collect()
        };
        assert_eq!(sizes(1, &[], 0), [ONE]);
        assert_eq!(sizes(2, &[], 2), [ONE, ONE]);
        assert_eq!(sizes(16, &[], 0), [FEW]);
        assert_eq!(sizes(17, &[], 0), [MANY]);
        assert_eq!(sizes(130, &[], 0), [MANY, FEW]);
        assert_eq!(sizes(0, &[(1024, 0)], 0), [WIDE]);
        assert_eq!(sizes(16, &[(256, 0)], 0), [FEW, BLOCK]);
        assert_eq!(split(0, &[(26, 0)], 0), [Launch::Short(0, 0..26)]);
        // The mapping does not depend on the positions cached.
        for past in [0, 100, WINDOW - 1023, 30_000] {
            let sizes = |rows| sizes(0, &[(rows, past)], 0);
            assert_eq!(sizes(32), [SHORT]);
            assert_eq!(sizes(33), [BLOCK]);
            assert_eq!(sizes(300), [BLOCK, BLOCK]);
            assert_eq!(sizes(530), [WIDE]);
            assert_eq!(sizes(973), [WIDE]);
            assert_eq!(sizes(1024), [WIDE]);
        }
    }

    /// Only spans that lie before a prompt's rows are read without a mask, wherever the rows start.
    #[test]
    fn masks_the_spans_its_rows_lie_in() {
        assert_eq!(spans(0, 256), (1, 0));
        assert_eq!(spans(256, 256), (1, 0));
        assert_eq!(spans(257, 256), (2, 0));
        assert_eq!(spans(7168, 1024), (16, 12));
        assert_eq!(spans(7169, 1024), (17, 13));
        for past in 0..POSITIONS {
            let (count, whole) = spans(past, Launch::WIDE);
            assert!(count <= SPANS && whole * SPAN <= past);
            // The first half of the rows reads all but the last of them.
            assert!(past + Launch::WIDE / 2 <= (whole + 3) * SPAN);
            assert!(spans(past, Launch::BLOCK).1 * SPAN <= past);
        }
    }

    /// A row past a prompt's end fills the rest of its last block, then the scratch block.
    #[test]
    fn stores_rows_past_the_end_where_none_reads() -> Result<(), Error> {
        const ROW: i32 = KvBlocks::ROW_BYTES as i32;
        let sequences = [sequence(35, 0, &[10, 11, 12], 1)];
        let slots = padded(&Part::new(&sequences, 0, 0)?, 0, &(0..35), 256);
        assert_eq!(
            slots[34..49],
            std::array::from_fn::<_, 15, _>(|at| match at {
                0..14 => (194 + at as i32) * ROW,
                _ => 0,
            })
        );
        assert_eq!((slots.len(), slots[49]), (256, ROW));
        Ok(())
    }

    /// A prompt's first launch reads the entry the request names, later ones what the first wrote.
    #[test]
    fn continues_a_prompt_from_the_entry_it_writes() -> Result<(), Error> {
        let mut sequences = [sequence(40, 16, &[1; 4], 5)];
        sequences[0].cache[1] = Table::Recurrent {
            read: Some(3),
            write: vec![5],
        };
        let part = Part::new(&sequences, 0, 0)?;
        assert_eq!(seat(&part, 0, 0), [3, 5]);
        assert_eq!(seat(&part, 0, 32), [5, 5]);
        Ok(())
    }

    /// A lone row's parts are equal but the last, and hold every position it sees once.
    #[test]
    fn splits_a_lone_row_into_parts() {
        let blocks: Vec<u32> = (0..1024).collect();
        for count in [1_usize, 16, 17, 129, 1500, 2049, 16_384] {
            let held = &blocks[..count.div_ceil(Block::SIZE)];
            let parts = parts(held, count);
            assert!(parts.len() <= PARTS);
            assert_eq!(parts.iter().map(|part| part.1).sum::<usize>(), count);
            assert!(
                (parts.iter()).all(|(blocks, seen)| seen.div_ceil(Block::SIZE) == blocks.len())
            );
            assert_eq!(parts.iter().flat_map(|part| part.0).count(), held.len());
        }
    }

    /// Places past a launch's last request take the scratch entry.
    #[test]
    fn pads_offsets_with_the_scratch_entry() -> Result<(), Error> {
        let sequences = sequences(3, &[], 0);
        let part = Part::new(&sequences, 0, 0)?;
        let rows = [Some((0, 0)), Some((2, 0)), None];
        assert_eq!(offsets(&part, &rows, 10, 5)[1], [10, 30, 0, 0, 0]);
        Ok(())
    }

    /// A launch that splits its rows splits a run of tokens where a chip's rows end; others fill both
    /// chips.
    #[test]
    fn places_tokens_on_the_chips_that_hold_them() {
        let many = Launch::Many(vec![0; 17]);
        let split = [(5..69, 0..64), (69..75, SHARD..SHARD + 6)];
        assert_eq!(many.placed(vec![(5..75, 0..70)]), split);
        let few = Launch::Few(vec![0]);
        let both = [(5..7, 1..3), (5..7, SHARD + 1..SHARD + 3)];
        assert_eq!(few.placed(vec![(5..7, 1..3)]), both);
    }
}
