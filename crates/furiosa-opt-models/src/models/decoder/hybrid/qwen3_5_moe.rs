//! The launches of the mixture-of-experts hybrid: a token of every request that decodes, then a run
//! of one prompt. A part launches once, and once more for every prompt past its first.

use super::{
    Array, Batch, Bind, Hybrid, POSITIONS, Part, Reads, Row, float, on_every_chip, placed,
    rotations, select, solves, whole,
};
use crate::Error;
use crate::checkpoint::config::decoder::hybrid::ROTATED;
use crate::tensor::{Tensor, alias};
use furiosa_opt_kernels::models::decoder::qwen3_5_moe::Numbers;
use furiosa_opt_kernels::models::decoder::qwen3_5_moe::moe::{Group, Pe};
use furiosa_opt_kernels::models::decoder::qwen3_5_moe::pooled::Entries;
use furiosa_opt_kernels::models::decoder::qwen3_5_moe::{
    ATTN_LAYERS, Block16, Chips, Constants, DELTA_LAYERS, Eight, ForCausalLM, HalfRows, Input,
    KvBlocks, Lots, Mask9, Offsets, Owner, Places, PromptTiles, Rows, Seat, Slots, States, T,
    Tokens, U, W16, Window, Windows, Zeros,
};
use furiosa_opt_kernels::tensor::cache::{Block, Pool};
use furiosa_opt_std::prelude::*;

const ROWS: usize = Rows::SIZE;
const LANES: usize = Eight::SIZE;
/// Blocks that a prompt's rows read at once of the history before them.
const FAR: usize = 64;

/// `values`, each in every lane.
fn lanes(values: impl IntoIterator<Item = i32>) -> Vec<i32> {
    (values.into_iter())
        .flat_map(|value| [value; LANES])
        .collect()
}

/// A launch's sequences: those that decode one token each, then the one whose prompt runs on.
#[derive(Debug, PartialEq, Eq)]
struct Launch {
    decode: Vec<usize>,
    prompt: Option<usize>,
}

impl Launch {
    fn split(part: &Part<'_>) -> Vec<Self> {
        let (decode, prompts) = part.split();
        let mut launches: Vec<_> = (prompts.into_iter())
            .map(|sequence| Self {
                decode: Vec::new(),
                prompt: Some(sequence),
            })
            .collect();
        match launches.first_mut() {
            Some(first) => first.decode = decode,
            None => launches.push(Self {
                decode,
                prompt: None,
            }),
        }
        launches
    }

    fn pack(&self, part: &Part<'_>) -> (Vec<Array>, Batch) {
        let rows: Vec<Row> = (self.decode.iter().chain(&self.prompt))
            .flat_map(|&sequence| (0..part.len(sequence)).map(move |row| (sequence, row)))
            .collect();
        let (live, decode) = (rows.len(), self.decode.len());
        let state = |sequence: usize| {
            let (read, write) = part.states(sequence);
            [read.unwrap_or(write), write].map(|state| state as i32)
        };

        // A lot reads all of its places; one past the last request repeats the lot's first.
        let places = decode.next_multiple_of(W16::SIZE);
        let offsets = |bytes: usize| {
            [0, 1].map(|side| -> Vec<i32> {
                (0..places)
                    .map(|at| {
                        let own = self.decode.get(at);
                        *own.unwrap_or_else(|| &self.decode[at / W16::SIZE * W16::SIZE])
                    })
                    .map(|sequence| state(sequence)[side] * bytes as i32)
                    .collect()
            })
        };
        let [matrix_read, matrix_write] = offsets(States::MATRIX_BYTES);
        let [past_read, past_write] = offsets(States::PAST_BYTES);

        // The entries of the prompt, or of the only request of a launch.
        let seated = self.prompt.or(self.decode.first().copied());
        let [seat_read, seat_write] = seated.map_or([0; 2], state);
        let fresh = seated.is_some_and(|sequence| part.states(sequence).0.is_none());

        let sees: Vec<_> = (self.decode.iter())
            .map(|&sequence| part.sees((sequence, 0), Block::SIZE))
            .collect();
        let reads = Reads::new(&sees, Places::rows_of(live, decode), KvBlocks::BLOCK_BYTES);

        let (mut history, mut prompt_blocks) = (0, Vec::new());
        if let Some(sequence) = self.prompt {
            history = part.position((sequence, 0));
            prompt_blocks = (part.blocks(sequence).iter())
                .map(|&block| (block as usize * KvBlocks::BLOCK_BYTES) as i32)
                .collect();
            // What a tile reads past them lies past every row's own position.
            let tiles = prompt_blocks.len().next_multiple_of(FAR);
            prompt_blocks.resize(tiles, prompt_blocks[0]);
        }

        let mut positions: Vec<_> = rows.iter().map(|&row| part.position(row)).collect();
        if self.prompt.is_some() {
            // Whole tiles of a prompt's rows turn, so those past its end go on from it.
            let next = positions[live - 1] + 1;
            positions.extend((next..).take(ROWS - live).map(|at| at.min(POSITIONS - 1)));
        }
        let counts = lanes(positions.iter().map(|&position| position as i32 + 1));
        let (low, high) = rotations(positions.iter().copied());
        // The rows of the prompt, which follow each other.
        let prompt = (0..ROWS).map(|row| float(f32::from(row < live - decode)));
        let stored = |&row| (part.stored(row, Block::SIZE) * KvBlocks::ROW_BYTES) as i32;
        let kept = part.kept(rows.iter().copied().map(Some));
        let (most, selected, kept) = select(&kept, Chips::SIZE, HalfRows::SIZE, None);

        const LISTED: usize = Windows::SIZE * ROWS;
        const SLOTS: usize = Lots::SIZE * W16::SIZE;
        let one = |value: i32| (vec![value], 1);
        let arrays: Vec<Array> = vec![
            one(live as i32),
            one(decode as i32),
            one(history as i32),
            one(reads.windows as i32),
            whole(lanes([live as i32])),
            one(most),
            whole(selected),
            (matrix_read, SLOTS),
            (matrix_write, SLOTS),
            (past_read, SLOTS),
            (past_write, SLOTS),
            one(seat_read),
            one(seat_write),
            one(i32::from(fresh)),
            (rows.iter().map(stored).collect(), ROWS),
            (reads.entries, LISTED * Window::SIZE),
            (reads.lengths, LISTED),
            (counts, ROWS * LANES),
            (prompt_blocks, PromptTiles::SIZE * Block16::SIZE),
            whole(lanes(prompt)),
            (low, ROWS * ROTATED / 2),
            (high, ROWS * ROTATED / 2),
        ];
        let tokens = part.reads(rows.into_iter().map(Some));
        ForCausalLM::batch(arrays, on_every_chip(tokens, Chips::SIZE, ROWS), kept)
    }
}

impl Hybrid for ForCausalLM {
    type Chips = Chips;
    type Blocks = KvBlocks;
    type States = States;
    type Constants = Constants;
    type Resident = ();
    type Host = ();
    type Input = Input;
    type Returned = m![Owner, HalfRows];

    const TOKENS: usize = Chips::SIZE * ROWS;
    const ROWS: usize = ROWS;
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
        _: usize,
        (): &(),
    ) -> Result<Input, Error> {
        Ok(Input {
            live: Bind::bind(v)?,
            decode: Bind::bind(v)?,
            history: Bind::bind(v)?,
            windows: Bind::bind(v)?,
            lanes: Bind::bind(v)?,
            tokens: alias(tokens, ..)?,
            selected: (Bind::bind(v)?, Bind::bind(v)?),
            slots: Slots {
                matrix: offsets(v)?,
                past: offsets(v)?,
            },
            seat: Seat {
                read: Bind::bind(v)?,
                write: Bind::bind(v)?,
                fresh: Bind::bind(v)?,
            },
            places: Places {
                rows: Bind::bind(v)?,
                blocks: Bind::bind(v)?,
                lengths: Bind::bind(v)?,
                tokens: Bind::bind(v)?,
                prompt_blocks: Bind::bind(v)?,
            },
            prompt: Bind::bind(v)?,
            turns: (Bind::bind(v)?, Bind::bind(v)?),
        })
    }

    fn place(device: &mut Device) -> Result<(Constants, ()), Error> {
        Ok((placed(device, &tables(), hold)?, ()))
    }

    fn blocks(_: &mut Device, layers: &[Tensor]) -> Result<KvBlocks, Error> {
        let layers = layers.iter().cloned().map(Tensor::into_buffer);
        // SAFETY: the metadata of a call holds no block ID outside its cache.
        Ok(unsafe { KvBlocks::from_buffers(layers) }?)
    }

    fn states(layers: &[Tensor]) -> Result<States, Error> {
        let entries = layers[0].shape()[0];
        if entries > Entries::SIZE {
            return Err(Error::invalid(format!(
                "a recurrent cache of this decoder holds {} entries at most",
                Entries::SIZE
            )));
        }
        let held = layers.len() * entries;
        let (matrix, past) = Tensor::joined(layers)?.split_at(held * States::MATRIX_BYTES)?;
        let (keys, values) = past.split_at(held * States::PAST_BYTES)?;
        // SAFETY: the metadata of a call holds no state ID outside its cache.
        unsafe {
            Ok(States {
                matrix: Pool::from_buffer(matrix)?,
                keys: Pool::from_buffer(keys)?,
                values: Pool::from_buffer(values)?,
            })
        }
    }
}

/// The arrays of [`Constants`].
fn tables() -> Vec<Array> {
    let masks: Vec<bf16> = (0..Mask9::SIZE * T::SIZE * U::SIZE)
        .map(|at| {
            let (t, u) = (at / U::SIZE % T::SIZE, at % U::SIZE);
            bf16::from_f32(f32::from(match at / (T::SIZE * U::SIZE) {
                0 => t >= u,
                1 => t > u,
                2 => t == u,
                step => solves(step - 3, t, u),
            }))
        })
        .collect();
    let count = |most: usize| 0..most as i32;
    vec![
        whole(super::words(&masks)),
        whole(count(ROWS).collect()),
        whole(lanes(count(ROWS))),
        whole(
            count(Group::SIZE * Pe::SIZE)
                .map(|at| at * LANES as i32)
                .collect(),
        ),
        whole(count(Tokens::SIZE).collect()),
        whole(lanes([float(1e-6)])),
        whole(vec![0; Zeros::SIZE / 2]),
    ]
}

fn hold(v: &mut std::vec::IntoIter<HbmBuffer>) -> Result<Constants, Error> {
    Ok(Constants {
        masks: Bind::bind(v)?,
        numbers: Numbers {
            counts: Bind::bind(v)?,
            lanes: Bind::bind(v)?,
            starts: Bind::bind(v)?,
        },
        tokens: Bind::bind(v)?,
        epsilon: Bind::bind(v)?,
        zeros: Bind::bind(v)?,
    })
}

fn offsets<W: M>(views: &mut impl Iterator<Item = HbmBuffer>) -> Result<Offsets<W>, Error> {
    Ok(Offsets {
        read: Bind::bind(views)?,
        write: Bind::bind(views)?,
    })
}

#[cfg(test)]
mod tests {
    use super::super::tests::sequences;
    use super::*;

    /// A part launches its decoding requests with its first prompt, and every other prompt alone.
    #[test]
    fn launches_every_decode_beside_the_first_prompt() {
        let split = |singles, prompts: &[(usize, usize)], fresh| {
            let sequences = sequences(singles, prompts, fresh);
            (Launch::split(&Part::new(&sequences, 0, 0).unwrap()).into_iter())
                .map(|launch| (launch.decode, launch.prompt))
                .collect::<Vec<_>>()
        };
        assert_eq!(split(3, &[], 0), [(vec![0, 1, 2], None)]);
        assert_eq!(
            split(2, &[(26, 0), (5, 16)], 0),
            [(vec![0, 1], Some(2)), (vec![], Some(3))]
        );
        assert_eq!(split(3, &[], 2), [(vec![2], Some(0)), (vec![], Some(1))]);
    }
}
