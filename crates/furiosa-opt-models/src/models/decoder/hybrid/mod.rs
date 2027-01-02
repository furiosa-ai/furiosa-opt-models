//! The calls of decoders that alternate gated-delta recurrence and attention.
//!
//! - A part of a call may take several launches, each a batch of the call.
//! - Entry 0 of either cache holds no request: rows that pad a launch read and write it, so they
//!   never touch a request the call does not name.

mod ngram;
mod qwen3_5;
mod qwen3_5_moe;
mod qwen4_exp;

use super::cache::{Spec, Table, Window};
use super::metadata::paged::Bind;
use super::metadata::{Batch, Metadata, kept_range, merge_runs, paged_table};
use super::{Cache, Check, Entry, Kind, Limits, Ops, Sequence};
use crate::Error;
use crate::checkpoint::config::decoder::hybrid::{ROTATED, THETA};
use crate::checkpoint::{Load, Transfer};
use crate::models::arrays::{Array, Arrays, Place};
use crate::models::parameters::{self, Constants};
use crate::models::{submit, typed};
use crate::tensor::{Dtype, Tensor, block_on, host};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::qwen3_5::recurrent::memory;
use furiosa_opt_kernels::tensor::cache::{Block, Pool};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use ngram::CONTEXT;
use std::any::Any;
use std::iter;
use std::ops::Range;
use std::sync::{Arc, LazyLock};

const WORD: usize = size_of::<i32>();
/// The entry of either cache that holds no request.
const SCRATCH: u32 = 0;
/// Blocks of a window of the paged cache, which a row's attention reads at a time.
const BLOCKS: usize = 128;
const WINDOW: usize = BLOCKS * Block::SIZE;
/// Windows, and positions, that a request attends at most.
const WINDOWS: usize = 16;
const POSITIONS: usize = WINDOWS * WINDOW;
/// Every fourth layer attends.
const PERIOD: usize = 4;

/// Constants and resident tables placed beside a hybrid decoder's weights.
struct Placed<H: Hybrid> {
    constants: H::Constants,
    resident: H::Resident,
}

impl<H: Hybrid> Constants for Placed<H> {
    fn place(device: &mut Device) -> Result<Self, Error> {
        let (constants, resident) = H::place(device)?;
        Ok(Self {
            constants,
            resident,
        })
    }
}

/// A recurrent cache as calls borrow it: the states of its entries, and the last tokens of the
/// request each holds, the nearest first, which the host alone reads.
struct Recurrent<States> {
    states: States,
    recent: Vec<[u32; CONTEXT]>,
}

/// A row of a part: its sequence, and its place among those the sequence appends.
type Row = (usize, usize);

/// A part of a call as its launches read it.
pub(crate) struct Part<'a> {
    sequences: &'a [Sequence],
    /// The first row of each sequence in the flat input.
    input: Vec<usize>,
    /// The place of the first row each sequence keeps among those the call returns.
    returned: Vec<usize>,
}

impl<'a> Part<'a> {
    /// The part of `sequences` whose rows follow `input` ones of the call and whose kept rows follow
    /// `returned`; refuses a request in the entry that none may hold.
    fn new(sequences: &'a [Sequence], input: usize, returned: usize) -> Result<Self, Error> {
        let scratch = |table: &Table| match table {
            Table::Paged(ids) => ids.contains(&SCRATCH),
            Table::Recurrent { read, write } => read.iter().chain(write).any(|&id| id == SCRATCH),
        };
        if (sequences.iter().flat_map(|sequence| &sequence.cache)).any(scratch) {
            return Err(Error::invalid(
                "entry 0 of a hybrid decoder's cache holds no request",
            ));
        }
        let starts = |first: usize, rows: fn(&Sequence) -> usize| {
            (sequences.iter())
                .scan(first, |next, sequence| {
                    let start = *next;
                    *next += rows(sequence);
                    Some(start)
                })
                .collect()
        };
        Ok(Self {
            sequences,
            input: starts(input, |sequence| sequence.len.get()),
            returned: starts(returned, |sequence| {
                kept_range(&sequence.keep, sequence.len.get()).len()
            }),
        })
    }

    fn len(&self, sequence: usize) -> usize {
        self.sequences[sequence].len.get()
    }

    /// The sequences that append one row to a state they have, in order, then the others. A request of
    /// one token that caches nothing yet has no state to decode from, so it is a prompt.
    fn split(&self) -> (Vec<usize>, Vec<usize>) {
        (0..self.sequences.len()).partition(|&at| self.len(at) == 1 && self.states(at).0.is_some())
    }

    fn position(&self, (sequence, row): Row) -> usize {
        self.sequences[sequence].past + row
    }

    /// The recurrent entries a sequence reads, unless it caches nothing yet, and writes.
    fn states(&self, sequence: usize) -> (Option<u32>, u32) {
        match &self.sequences[sequence].cache[1] {
            &Table::Recurrent { read, ref write } => (read, write[0]),
            Table::Paged(_) => unreachable!("split validates the kind of each table"),
        }
    }

    /// The blocks that hold the positions a sequence caches and appends.
    fn blocks(&self, sequence: usize) -> &'a [u32] {
        paged_table(&self.sequences[sequence], 0)
    }

    /// The blocks of `block` positions that hold those a row sees, and the count of these.
    fn sees(&self, row: Row, block: usize) -> (&'a [u32], usize) {
        let count = self.position(row) + 1;
        (&self.blocks(row.0)[..count.div_ceil(block)], count)
    }

    /// The row of a layer of the paged cache, in blocks of `block`, that `row` fills.
    fn stored(&self, row: Row, block: usize) -> usize {
        let position = self.position(row);
        self.blocks(row.0)[position / block] as usize * block + position % block
    }

    /// The runs of the flat input that the rows of a launch take, and the launch's rows they fill.
    fn reads(
        &self,
        rows: impl IntoIterator<Item = Option<Row>>,
    ) -> Vec<(Range<usize>, Range<usize>)> {
        merge_runs((rows.into_iter().enumerate()).filter_map(|(at, row)| {
            let (sequence, row) = row?;
            let read = self.input[sequence] + row;
            Some((read..read + 1, at..at + 1))
        }))
    }

    /// The rows of a launch the call keeps, each beside its place among those it returns.
    fn kept(&self, rows: impl IntoIterator<Item = Option<Row>>) -> Vec<(usize, usize)> {
        (rows.into_iter().enumerate())
            .filter_map(|(at, row)| {
                let (sequence, row) = row?;
                let kept = kept_range(&self.sequences[sequence].keep, self.len(sequence));
                let place = || self.returned[sequence] + row - kept.start;
                kept.contains(&row).then(|| (at, place()))
            })
            .collect()
    }
}

/// A decoder of both caches.
pub(crate) trait Hybrid: Sized + 'static {
    type Chips: M + 'static;
    type Blocks: DeviceSend + Send + Sync + 'static;
    type States: DeviceSend + Send + Sync + 'static;
    /// What every launch reads alike.
    type Constants: DeviceSend + Send + Sync + 'static;
    /// The tables whose windows a launch reads.
    type Resident: Send + Sync + 'static;
    /// What the host keeps of the parameters.
    type Host: Transfer<In<Dram> = Self::Host> + Send + Sync + 'static;
    type Input: DeviceSend;
    /// The tokens a launch returns, chip by chip.
    type Returned: M + 'static;

    const CHIPS: usize = <Self::Chips as M>::SIZE;
    /// Token rows of a launch, those of every chip.
    const TOKENS: usize;
    /// Rows of a call.
    const ROWS: usize;
    const LAYERS: usize;
    /// Positions that a request attends at most.
    const WINDOW: usize = POSITIONS;
    /// Positions of a block of the paged cache.
    const BLOCK: usize = Block::SIZE;
    const BLOCK_BYTES: usize;
    const STATE_BYTES: usize;

    /// The launches of a part, each after the arrays it reads.
    fn pack(part: &Part<'_>) -> Result<Vec<(Vec<Array>, Batch)>, Error>;

    /// An array for each launch of a call, beside those its metadata packs, that the host makes of the
    /// call's token `ids`, if the decoder reads one. `recent` is [`Recurrent::recent`].
    fn embed(
        _: &Self::Host,
        _: &mut Device,
        _ids: &HbmBuffer,
        _: &Metadata,
        _recent: &mut [[u32; CONTEXT]],
    ) -> Result<Vec<HbmBuffer>, Error> {
        Ok(Vec::new())
    }

    /// Binds a launch's arrays, the next of `views`: that of [`Self::embed`], then those of
    /// [`Self::pack`] in its order. `first` is the position of the launch's first row.
    fn bind(
        tokens: &HbmBuffer,
        views: &mut impl Iterator<Item = HbmBuffer>,
        first: usize,
        resident: &Self::Resident,
    ) -> Result<Self::Input, Error>;

    /// Places the constants and the resident tables, waiting on this thread for the copy.
    fn place(device: &mut Device) -> Result<(Self::Constants, Self::Resident), Error>;

    /// The paged cache of `layers`, at its first use.
    fn blocks(device: &mut Device, layers: &[Tensor]) -> Result<Self::Blocks, Error>;

    /// The states of `layers`.
    fn states(layers: &[Tensor]) -> Result<Self::States, Error>;

    fn limits() -> Limits {
        let (attention, recurrent) =
            (0..Self::LAYERS).partition(|layer| layer % PERIOD == PERIOD - 1);
        Limits {
            window: Self::WINDOW,
            rows: Self::ROWS,
            prompt_slots: None,
            waves: None,
            cache: vec![
                Spec::Paged {
                    layers: attention,
                    block_size: Self::BLOCK,
                    block_bytes: Self::BLOCK_BYTES,
                    window: Window::Full,
                },
                Spec::Recurrent {
                    layers: recurrent,
                    state_bytes: Self::STATE_BYTES,
                },
            ],
            adapters: None,
        }
    }

    /// A launch of `operands`, whose token rows `rows` fills and which returns `kept`.
    fn batch(
        operands: Vec<Array>,
        rows: Vec<(Range<usize>, Range<usize>)>,
        kept: Vec<(usize, usize)>,
    ) -> (Vec<Array>, Batch) {
        let tokens = (vec![0; Self::TOKENS], Self::TOKENS);
        let arrays: Vec<Array> = iter::once(tokens).chain(operands).collect();
        let batch = Batch {
            arrays: arrays.len(),
            rows,
            kept,
            adapters: Vec::new(),
        };
        (arrays, batch)
    }

    /// Runs the launches of a call by the kernel `D`; returns once the device accepted them all.
    fn forward<D>(
        parameters: &dyn Any,
        device: &mut Device,
        ids: &HbmBuffer,
        metadata: &Metadata,
        caches: &mut [&mut Cache],
    ) -> Result<Tensor, Error>
    where
        D: DeviceSend + 'static,
        for<'a> D: Module<
                (
                    &'a Self::Input,
                    &'a Self::Constants,
                    &'a mut Self::Blocks,
                    &'a mut Self::States,
                ),
                Output = HbmTensor<i32, Self::Chips, Self::Returned>,
            >,
    {
        let ((model, host), placed) = typed::<((D, Self::Host), Arc<Placed<Self>>)>(parameters);
        let [paged, recurrent] = caches else {
            unreachable!("a packed call holds the caches its limits list")
        };
        let blocks = paged.blocks_mut(|layers| Self::blocks(&mut *device, layers))?;
        let entries = recurrent.count();
        let Recurrent { states, recent } = recurrent.blocks_mut(|layers| {
            Ok::<_, Error>(Recurrent {
                states: Self::states(layers)?,
                recent: vec![[0; CONTEXT]; entries],
            })
        })?;
        // A call that fails leaves the tokens of the calls before it.
        let mut next = recent.clone();
        let mut embedded = Self::embed(host, device, ids, metadata, &mut next)?.into_iter();
        let mut batches = metadata.batches.iter();
        let output = metadata.run::<i32, m![1]>(device, ids, |device, tokens, _, views| {
            let Some(Batch { rows, .. }) = batches.next() else {
                unreachable!("a call runs each of its batches once")
            };
            let (_, first) = metadata.position(rows[0].0.start);
            let mut views = embedded.next().into_iter().chain(views);
            let input = Self::bind(tokens, &mut views, first, &placed.resident)?;
            let mut returned: HbmTensor<i32, Self::Chips, Self::Returned> =
                DeviceOutput::alloc(device)?;
            let args = (&input, &placed.constants, &mut *blocks, &mut *states);
            submit(&mut *device, model, args, &mut returned)?;
            Ok(returned.into_buffer())
        })?;
        *recent = next;
        Ok(output)
    }
}

impl Entry {
    /// A causal decoder that alternates gated-delta recurrence and attention, launched by `D`.
    pub(crate) const fn hybrid<H, D>(
        architecture: &'static str,
        size: &'static str,
        check: Check,
    ) -> Self
    where
        H: Hybrid,
        <H::Host as Transfer>::In<host::Storage>: Load + 'static,
        <H::Host as Transfer>::In<host::Dram>: Send + Sync + 'static,
        D: Transfer<In<Dram> = D> + DeviceSend + Send + Sync + 'static,
        D::In<host::Storage>: Load + 'static,
        D::In<host::Dram>: Send + Sync + 'static,
        for<'a> D: Module<
                (
                    &'a H::Input,
                    &'a H::Constants,
                    &'a mut H::Blocks,
                    &'a mut H::States,
                ),
                Output = HbmTensor<i32, H::Chips, H::Returned>,
            >,
    {
        Self {
            architecture,
            size,
            chips: H::CHIPS,
            scope: "",
            check,
            quantizes: false,
            ops: Ops {
                kind: Kind::Tokens,
                kv_cache: Dtype::Bf16,
                limits: |_| H::limits(),
                adapter: None,
                pack: |part, input, returned, _| H::pack(&Part::new(part, input, returned)?),
                parameters: const { &parameters::Ops::tree::<(D, H::Host), Placed<H>>() },
                forward: H::forward::<D>,
            },
        }
    }
}

/// The pools of `layers`: every state, then every convolution history.
fn states<X: M, K: AxisName, R: AxisName>(
    layers: HbmBuffer,
) -> Result<memory::Memory<X, K, R>, Error> {
    let entries = layers.size() / memory::Memory::<X, K, R>::ENTRY_BYTES;
    let (states, rows) = layers.split_at(entries * memory::Memory::<X, K, R>::STATE_BYTES)?;
    // SAFETY: the metadata of a call holds no state ID outside its cache.
    unsafe {
        Ok(memory::Memory {
            states: Pool::from_buffer(states)?,
            rows: Pool::from_buffer(rows)?,
        })
    }
}

/// What `hold` makes of `arrays` on `device`, the same on every chip.
fn placed<T>(
    device: &mut Device,
    arrays: &[Array],
    hold: impl FnOnce(&mut std::vec::IntoIter<HbmBuffer>) -> Result<T, Error>,
) -> Result<T, Error> {
    let host = Arrays::<host::Dram>::pack(arrays)?;
    let placed = block_on(host.to_device(device).into_future())?;
    hold(&mut placed.unpack()?.into_iter())
}

/// `rows` of a launch whose every chip holds all of them, where each of `chips` chips' `held` token
/// rows lie.
fn on_every_chip(
    rows: Vec<(Range<usize>, Range<usize>)>,
    chips: usize,
    held: usize,
) -> Vec<(Range<usize>, Range<usize>)> {
    (0..chips)
        .flat_map(|chip| {
            (rows.iter()).map(move |(read, filled)| {
                let filled = chip * held + filled.start..chip * held + filled.end;
                (read.clone(), filled)
            })
        })
        .collect()
}

/// The rows of a launch that each of `chips` chips looks up for the `kept` ones: the most of a chip,
/// every chip's in turn with room for `width`, and where each kept row lies among those beside its
/// place in the call. `held` is the rows a chip holds of a launch that splits its rows; every chip
/// holds all of any other, so they share the kept ones evenly.
fn select(
    kept: &[(usize, usize)],
    chips: usize,
    width: usize,
    held: Option<usize>,
) -> (i32, Vec<i32>, Vec<(usize, usize)>) {
    let share = kept.len().div_ceil(chips);
    let mut selected = vec![Vec::new(); chips];
    let places = (kept.iter().enumerate())
        .map(|(at, &(row, place))| {
            let (chip, row) = match held {
                Some(held) => (row / held, row % held),
                None => (at / share, row),
            };
            selected[chip].push(row as i32);
            (chip * width + selected[chip].len() - 1, place)
        })
        .collect();
    let most = selected.iter().map(Vec::len).max().unwrap_or(0);
    let selected = (selected.into_iter())
        .flat_map(|mut rows| {
            rows.resize(width, 0);
            rows
        })
        .collect();
    (most as i32, selected, places)
}

/// What rows read of each window they see, a window's tables `rows` rows after those of the one
/// before it.
struct Reads {
    entries: Vec<i32>,
    lengths: Vec<i32>,
    /// The positions seen.
    seen: Vec<usize>,
    windows: usize,
}

impl Reads {
    /// Those of rows that each see some blocks, of `bytes` bytes, and a count of positions there.
    fn new(sees: &[(&[u32], usize)], rows: usize, bytes: usize) -> Self {
        let most = sees.iter().map(|&(_, count)| count).max().unwrap_or(0);
        let windows = most.div_ceil(WINDOW).max(1);
        let mut reads = Self {
            entries: vec![0; windows * rows * BLOCKS],
            // A gather takes at least one block; the mask hides one that a row does not see.
            lengths: vec![1; windows * rows],
            seen: vec![0; windows * rows],
            windows,
        };
        for (row, &(blocks, count)) in sees.iter().enumerate() {
            for (window, blocks) in blocks.chunks(BLOCKS).enumerate() {
                let at = window * rows + row;
                for (entry, &block) in reads.entries[at * BLOCKS..].iter_mut().zip(blocks) {
                    *entry = (block as usize * bytes) as i32;
                }
                reads.lengths[at] = blocks.len() as i32;
                reads.seen[at] = (count - window * WINDOW).min(WINDOW);
            }
        }
        reads
    }
}

/// The rotations, low then high, of a row at every position a request attends, two BF16 a word.
static TURNS: LazyLock<(Vec<i32>, Vec<i32>)> = LazyLock::new(|| {
    let turns: Vec<f32> = (0..ROTATED / 2)
        .map(|pair| THETA.powf(-2.0 * pair as f64 / ROTATED as f64) as f32)
        .collect();
    let (mut low, mut high) = (Vec::new(), Vec::new());
    for position in 0..POSITIONS {
        let (sin, cos): (Vec<f32>, Vec<f32>) = (turns.iter())
            .map(|turn| (position as f32 * turn).sin_cos())
            .unzip();
        low.extend(cos.iter().chain(&sin).map(|&value| bf16::from_f32(value)));
        high.extend(sin.iter().map(|&value| bf16::from_f32(-value)));
        high.extend(cos.iter().map(|&value| bf16::from_f32(value)));
    }
    (words(&low), words(&high))
});

/// [`TURNS`] of a row at each of `positions`.
fn rotations(positions: impl Iterator<Item = usize> + Clone) -> (Vec<i32>, Vec<i32>) {
    let pick = |turns: &[i32]| {
        (positions.clone())
            .flat_map(|position| &turns[position * ROTATED / 2..][..ROTATED / 2])
            .copied()
            .collect()
    };
    (pick(&TURNS.0), pick(&TURNS.1))
}

/// Two values a word, the first in its low half.
fn words(values: &[bf16]) -> Vec<i32> {
    (values.as_chunks::<2>().0.iter())
        .map(|&pair| word(pair))
        .collect()
}

fn word([low, high]: [bf16; 2]) -> i32 {
    (u32::from(low.to_bits()) | u32::from(high.to_bits()) << 16).cast_signed()
}

fn float(value: f32) -> i32 {
    value.to_bits().cast_signed()
}

/// Whether step `step` of the solve of a block of 32 rows takes row `u` from row `t`.
fn solves(step: usize, t: usize, u: usize) -> bool {
    if step < 3 {
        t % 4 == step + 1 && u / 4 == t / 4 && u < t
    } else {
        let block = 4 << (step - 3);
        t % (2 * block) >= block && u / (2 * block) == t / (2 * block) && u % (2 * block) < block
    }
}

/// An array as many words as its values.
fn whole(values: Vec<i32>) -> Array {
    let words = values.len();
    (values, words)
}

#[cfg(test)]
mod tests {
    use super::super::{Keep, Mask, Position};
    use super::*;
    use std::num::NonZeroUsize;

    /// A sequence that appends `len` tokens to `past` ones, in blocks `blocks` and state `state`.
    pub(super) fn sequence(len: usize, past: usize, blocks: &[u32], state: u32) -> Sequence {
        let states = Table::Recurrent {
            read: (past > 0).then_some(state),
            write: vec![state],
        };
        Sequence {
            len: NonZeroUsize::new(len).unwrap(),
            past,
            cache: vec![Table::Paged(blocks.to_vec()), states],
            mask: Mask::Causal,
            position: Position::Sequential,
            keep: Keep::Last,
            adapter: None,
        }
    }

    /// `singles` sequences of one row, the first `fresh` of them on no cache, then `prompts`, each its
    /// rows and the positions cached before them.
    pub(super) fn sequences(
        singles: usize,
        prompts: &[(usize, usize)],
        fresh: usize,
    ) -> Vec<Sequence> {
        let single = |at| (1, if at < fresh { 0 } else { 1024 });
        ((0..singles)
            .map(single)
            .chain(prompts.iter().copied())
            .enumerate())
        .map(|(at, (len, past))| {
            let state = at as u32 + 1;
            sequence(
                len,
                past,
                &vec![state; (past + len).div_ceil(Block::SIZE)],
                state,
            )
        })
        .collect()
    }

    /// Each row reads and fills what its sequence and its place there say, and its token and its
    /// result lie behind those of the sequences before it.
    #[test]
    fn places_the_rows_of_a_part() -> Result<(), Error> {
        let sequences = [
            sequence(20, 30, &[5, 6, 7, 8], 7),
            sequence(1, 16, &[1, 2], 3),
        ];
        let part = Part::new(&sequences, 100, 10)?;
        assert_eq!(part.split(), (vec![1], vec![0]));
        assert_eq!(part.states(0), (Some(7), 7));
        assert_eq!(part.stored((0, 0), Block::SIZE), 6 * Block::SIZE + 14);
        assert_eq!(part.sees((0, 2), Block::SIZE), (&[5, 6, 7][..], 33));
        let rows = [Some((1, 0)), None, Some((0, 18)), Some((0, 19))];
        assert_eq!(part.reads(rows), [(120..121, 0..1), (118..120, 2..4)]);
        assert_eq!(part.kept(rows), [(0, 11), (3, 10)]);
        Ok(())
    }

    /// Entry 0 of either cache is refused.
    #[test]
    fn refuses_a_request_in_the_scratch_entry() {
        for (block, state) in [(0, 1), (1, 0)] {
            let sequences = [sequence(1, 0, &[block], state)];
            assert!(matches!(
                Part::new(&sequences, 0, 0),
                Err(Error::InvalidInput(_))
            ));
        }
    }

    /// The chips share the kept rows evenly, or look up those they hold, and each lands at its place
    /// in the call.
    #[test]
    fn shares_the_kept_rows_between_the_chips() {
        let kept = [(0, 1), (1, 2), (2, 3), (6, 0)];
        let even = (
            2,
            vec![0, 1, 0, 2, 6, 0],
            vec![(0, 1), (1, 2), (3, 3), (4, 0)],
        );
        assert_eq!(select(&kept, 2, 3, None), even);
        let split = (
            3,
            vec![0, 1, 2, 2, 0, 0],
            vec![(0, 1), (1, 2), (2, 3), (3, 0)],
        );
        assert_eq!(select(&kept, 2, 3, Some(4)), split);
    }
}
