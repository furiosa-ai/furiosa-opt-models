//! DeepSeek-V4 on eight chips, each of which runs whole sequences of its own.
//!
//! - The cache is one pool of pages a chip, in a lane for each layer, that records of every
//!   [`Role`] share. A sequence's blocks all lie on the chip that runs it.
//! - A decode and a prefill decoder differ in the rows of a call and the pages of a chip, so a
//!   block that one wrote moves to the other as it is.

#![expect(
    clippy::single_range_in_vec_init,
    reason = "an array's live words are a list of ranges, often of one"
)]

use super::cache::{self, Cache, Copies, Layout, Packed, Part, Spec, Table, Window};
use super::{Batch, Limits, Metadata, Sampling, Sequence, metadata::kept_range};
use crate::Error;
use crate::models::arrays::Array as Packing;
use crate::models::parameters::Constants;
use crate::models::submit;
use crate::tensor::{Dtype, Tensor, accepted, alias, block_on, device};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::deepseek_v4::{
    self as kernel, BLANK_PAGES, Chips, Decode, FLASH, PAGE, Phase, Prefill, RESERVED_PAGES,
    blank_entry,
};
use furiosa_opt_std::prelude::*;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

/// Pages that start a lane and hold no block: what an entry without history reads.
const HEAD_PAGES: usize = 4;
/// Blocks of a shared page, in the two lanes of a fine pool.
const SLOTS: usize = 2;
/// Where the index keys and the coarse entries of a shared page start.
const SHARED_KEYS: usize = 16_384;
const SHARED_COARSE: usize = 18_432;
/// Positions a sequence reaches: the coarse entries of 128 tokens each that a row attends.
const CONTEXT: usize = COARSE_BLOCKS * WAVE * Role::Coarse.block();
/// The layers that attend the window alone.
const WINDOW_LAYERS: usize = 2;
/// Pieces that one batch of copies moves on the chips together. The runtime checks the pieces of a
/// batch against each other, which takes the square of their number.
const PIECES: usize = 256;
/// Calls of a phase whose tables stay for later ones: one that runs, one that is prepared and one
/// that is planned.
const SPARES: usize = 3;

/// The tables of calls that ended: a new call writes over memory that is mapped already.
static SPARE: Mutex<Vec<Vec<Tables>>> = Mutex::new(Vec::new());

/// What a block holds of the tokens it covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    /// The key and value of each token.
    Window,
    /// Entries of 4 tokens, and the index keys that find them.
    Fine,
    Key,
    /// Entries of 128 tokens.
    Coarse,
    /// What a token leaves for the fine entries it may still join.
    Source,
    /// Two records of the running sums of an open coarse entry: a call reads one, writes the other.
    Accumulator,
}

impl Role {
    const ALL: [Self; 6] = [
        Self::Window,
        Self::Fine,
        Self::Key,
        Self::Coarse,
        Self::Source,
        Self::Accumulator,
    ];

    /// Tokens a block covers.
    const fn block(self) -> usize {
        match self {
            Self::Window => 32,
            Self::Source => 4,
            Self::Fine | Self::Key | Self::Coarse | Self::Accumulator => 128,
        }
    }

    /// Bytes of a block in one layer.
    const fn bytes(self) -> usize {
        match self {
            Self::Window | Self::Fine => 32 * FLASH.head_dim,
            Self::Key => 32 * FLASH.index_head_dim / 2,
            Self::Coarse => FLASH.head_dim,
            Self::Source => 4 * 4 * 4 * (FLASH.head_dim + FLASH.index_head_dim),
            Self::Accumulator => 2 * ACCUMULATOR,
        }
    }

    const fn window(self) -> Window {
        match self {
            Self::Window => Window::Sliding(FLASH.sliding_window),
            Self::Fine | Self::Key | Self::Coarse => Window::Full,
            Self::Source => Window::Sliding(8),
            Self::Accumulator => Window::Chunked(128),
        }
    }

    /// The blocks that the positions `rows` of a sequence write or attend.
    fn reached(self, rows: &Range<usize>) -> Range<usize> {
        let block = |position: usize| position / self.block();
        let last = block(rows.end - 1) + 1;
        match self {
            Self::Window => block(rows.start.saturating_sub(FLASH.sliding_window - 1))..last,
            Self::Fine | Self::Key => 0..(rows.end / 4).div_ceil(PAGE_ENTRIES),
            Self::Coarse => 0..rows.end / Self::Coarse.block(),
            // A closing fine entry also reads the sources of the four tokens before its own.
            Self::Source => block(rows.start).saturating_sub(1)..last,
            Self::Accumulator => block(rows.start)..last,
        }
    }

    /// Whether two of its blocks may share a page.
    const fn halves(self) -> bool {
        matches!(self, Self::Fine | Self::Key | Self::Coarse)
    }

    /// The lane, the offset in a page and the bytes of each piece of a block: in a page of its own,
    /// or at `slot` of a shared one.
    fn pieces(self, slot: Option<usize>) -> Vec<(usize, usize, usize)> {
        let bytes = self.bytes();
        let layers = match self {
            Self::Window => (0..FLASH.layers).step_by(1),
            Self::Fine | Self::Key | Self::Source => (WINDOW_LAYERS..FLASH.layers).step_by(2),
            Self::Coarse | Self::Accumulator => (WINDOW_LAYERS + 1..FLASH.layers).step_by(2),
        };
        layers
            .flat_map(|layer| match (self, slot) {
                (Self::Source, _) => vec![(layer, 0, bytes / 2), (layer - 1, 0, bytes / 2)],
                (Self::Key, None) => vec![(layer - 1, Self::Coarse.bytes(), bytes)],
                (Self::Fine, Some(slot)) => vec![(layer - slot, 0, bytes)],
                (Self::Key, Some(slot)) => vec![(layer - slot, SHARED_KEYS, bytes)],
                (Self::Coarse, Some(slot)) => vec![(layer, SHARED_COARSE + slot * bytes, bytes)],
                _ => vec![(layer, 0, bytes)],
            })
            .collect()
    }
}

impl Role {
    /// The parities of the lanes that hold a block, in a page of its own or at `slot` of a shared
    /// one.
    fn lanes(self, slot: Option<usize>) -> Vec<usize> {
        let mut lanes: Vec<usize> = (self.pieces(slot).into_iter())
            .map(|(lane, ..)| lane % Holds::LANES)
            .collect();
        lanes.sort_unstable();
        lanes.dedup();
        lanes
    }
}

/// Bytes between the two records of an accumulator block.
const ACCUMULATOR: usize = 3 * 4 * FLASH.head_dim + 256;

/// The pages of a chip that hold blocks.
const fn held<P: Phase<{ FLASH }>>() -> usize {
    P::PAGES - RESERVED_PAGES - HEAD_PAGES
}

/// The first page that spare rows write.
const fn spare_pages<P: Phase<{ FLASH }>>() -> usize {
    P::PAGES - RESERVED_PAGES + BLANK_PAGES + 3
}

/// Rows whose tokens the four chips of a switch pick together.
const fn picked_rows<P: Phase<{ FLASH }>>() -> usize {
    SWITCH * P::HEAD_ROWS
}

/// The cache of phase `P`.
fn spec<P: Phase<{ FLASH }>>() -> Spec {
    // The first page stays whole, since block 0 names none.
    let halves = SLOTS * (held::<P>() - 1);
    Spec::Partitioned {
        layers: (0..FLASH.layers).collect(),
        page_bytes: PAGE,
        pages: P::PAGES,
        blocks: held::<P>() + halves,
        halves,
        chips: Chips::SIZE,
        roles: (Role::ALL.iter())
            .map(|role| cache::Role {
                block_size: role.block(),
                window: role.window(),
                halves: role.halves(),
            })
            .collect(),
    }
}

/// Where the blocks of role `group` lie in a cache of `spec`.
pub(super) fn layout(spec: &Spec, group: usize) -> Result<Layout, Error> {
    let (Spec::Partitioned { blocks, halves, .. }, true) = (
        spec,
        [self::spec::<Decode>(), self::spec::<Prefill>()].contains(spec),
    ) else {
        return Err(Error::Unsupported {
            name: "cache".into(),
            reason: "no model lays out a partitioned cache of this spec".into(),
        });
    };
    let role = *Role::ALL
        .get(group)
        .ok_or_else(|| Error::invalid(format!("the cache has {} tables", Role::ALL.len())))?;
    let parts = |slot| {
        let mut row = 0;
        (Role::ALL.iter())
            .filter(|other| (other.block(), other.window()) == (role.block(), role.window()))
            .flat_map(|other| other.pieces(slot))
            .map(|(lane, offset, bytes)| {
                let part = Part {
                    lane,
                    page: PAGE,
                    offset,
                    bytes,
                    row,
                };
                row += bytes;
                part
            })
            .collect()
    };
    Ok(Layout {
        copies: Copies::One { run: *blocks },
        first: HEAD_PAGES,
        pages: blocks - halves,
        parts: parts(None),
        packed: role.halves().then(|| Packed {
            first: HEAD_PAGES + 1,
            slots: (0..SLOTS).map(|slot| parts(Some(slot))).collect(),
        }),
    })
}

/// Where a block lies in its lanes: in a page of its own, or in half of a shared one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Own(usize),
    Shared { page: usize, slot: usize },
}

impl Place {
    /// The chip of `block` and its place there.
    fn of<P: Phase<{ FLASH }>>(block: u32) -> (usize, Self) {
        let own = held::<P>();
        let run = own + SLOTS * (own - 1);
        let (chip, local) = (block as usize / run, block as usize % run);
        let place = match local.checked_sub(own) {
            None => Self::Own(HEAD_PAGES + local),
            Some(half) => Self::Shared {
                page: HEAD_PAGES + 1 + half / SLOTS,
                slot: half % SLOTS,
            },
        };
        (chip, place)
    }

    fn page(self) -> usize {
        match self {
            Self::Own(page) | Self::Shared { page, .. } => page,
        }
    }

    /// The byte of its first fine entry in the two lanes of a fine pool, `lane` bytes each.
    fn fine(self, lane: usize) -> usize {
        match self {
            Self::Own(page) => lane + page * PAGE,
            Self::Shared { page, slot } => (1 - slot) * lane + page * PAGE,
        }
    }

    /// The byte of its first index key in the same two lanes.
    fn key(self, lane: usize) -> usize {
        match self {
            Self::Own(page) => page * PAGE + Role::Coarse.bytes(),
            Self::Shared { page, slot } => (1 - slot) * lane + page * PAGE + SHARED_KEYS,
        }
    }

    /// The byte of its coarse entry in the lane of its layer.
    fn coarse(self) -> usize {
        match self {
            Self::Own(page) => page * PAGE,
            Self::Shared { page, slot } => {
                page * PAGE + SHARED_COARSE + slot * Role::Coarse.bytes()
            }
        }
    }
}

/// One sequence of a call, on the chip that holds its blocks.
#[derive(Debug)]
struct Request<'a> {
    chip: usize,
    /// Its first row among those of the call's sequences in turn.
    start: usize,
    past: usize,
    rows: usize,
    /// Those of its rows whose next token the call returns.
    keep: Range<usize>,
    /// How those are drawn; without one each is the best.
    draw: Option<Drawn>,
    /// Its blocks of each [`Role`].
    tables: &'a [Vec<u32>],
}

impl<'a> Request<'a> {
    /// Refuses a sequence whose tables lack a block that its rows write or attend, and a choice of
    /// tokens that names no distribution.
    fn new<P: Phase<{ FLASH }>>(sequence: &'a Sequence, start: usize) -> Result<Self, Error> {
        let [Table::Partitioned(tables)] = sequence.cache.as_slice() else {
            return Err(Error::invalid(
                "request holds one table of a partitioned cache",
            ));
        };
        let (past, rows) = (sequence.past, sequence.len.get());
        Ok(Self {
            chip: chip_of::<P>(tables, past..past + rows)?,
            start,
            past,
            rows,
            keep: kept_range(&sequence.keep, rows),
            draw: sequence.sampling.map(Drawn::new).transpose()?.flatten(),
            tables,
        })
    }
}

/// How the kernel draws a token.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Drawn {
    inverse_temperature: f32,
    top_k: usize,
    top_p: f32,
    uniform: f32,
}

impl Drawn {
    /// Refuses a choice that names no distribution. One whose draw is always the best token has no
    /// draw.
    fn new(sampling: Sampling) -> Result<Option<Self>, Error> {
        let Sampling {
            temperature,
            top_k,
            top_p,
            uniform,
        } = sampling;
        if !(temperature >= 0.0 && temperature.is_finite()) {
            return Err(Error::invalid(
                "temperature is a finite number from zero on",
            ));
        }
        if !(top_p > 0.0 && top_p <= 1.0) {
            return Err(Error::invalid("top_p is above zero and at most one"));
        }
        if !(0.0..1.0).contains(&uniform) {
            return Err(Error::invalid("uniform is from zero to below one"));
        }
        let inverse_temperature = temperature.recip();
        // A temperature whose inverse overflows leaves the best token alone.
        if top_k == 1 || !inverse_temperature.is_finite() {
            return Ok(None);
        }
        Ok(Some(Self {
            inverse_temperature,
            top_k: match top_k {
                0 => OFFERS,
                _ => top_k.min(OFFERS),
            },
            top_p,
            uniform,
        }))
    }
}

/// The one chip that holds every block of `tables` which the positions `rows` write or attend.
fn chip_of<P: Phase<{ FLASH }>>(tables: &[Vec<u32>], rows: Range<usize>) -> Result<usize, Error> {
    if tables.len() != Role::ALL.len() {
        return Err(Error::invalid(
            "request holds a table for each role of the cache",
        ));
    }
    let mut own = None;
    for (role, blocks) in Role::ALL.into_iter().zip(tables) {
        let held = (blocks.get(role.reached(&rows)))
            .map(|held| {
                held.iter().fold((u32::MAX, 0), |(low, high), &block| {
                    (low.min(block), high.max(block))
                })
            })
            .filter(|&(low, _)| low != 0);
        let (low, high) = held.ok_or_else(|| {
            Error::InvalidInput(format!("request lacks a {role:?} block its rows reach"))
        })?;
        // No block is reached.
        if low > high {
            continue;
        }
        // The blocks of a chip follow one another, those of half a page last.
        let [(first, _), (last, place)] = [low, high].map(Place::of::<P>);
        if last >= Chips::SIZE {
            return Err(Error::invalid("block ID is outside the cache"));
        }
        if matches!(place, Place::Shared { .. }) && !role.halves() {
            return Err(Error::invalid("block of whole pages names half of one"));
        }
        if first != last || *own.get_or_insert(last) != last {
            return Err(Error::invalid("a sequence's blocks lie on one chip"));
        }
    }
    own.ok_or_else(|| Error::invalid("request reaches no block"))
}

/// The pages of a chip that a launch may write, and those that it only reads. A layer keeps its
/// pages in the lane of its number, and layers of one parity reach the same ones, so the pages of
/// lane 0 and then of lane 1 stand for all.
#[derive(Clone, Debug)]
struct Holds {
    /// The runs of pages written, and of those only read, in a view from either lane on.
    runs: [[Vec<Range<usize>>; 2]; Self::LANES],
}

impl Holds {
    /// Lanes that a pattern spans.
    const LANES: usize = 2;

    /// What the launches of a chip reach that runs `requests`: the pages of their blocks, which they
    /// may write from their first rows on, and those that no block takes, which stand for absent
    /// history or take the writes of spare rows.
    fn new<'a, P: Phase<{ FLASH }>>(requests: impl Iterator<Item = &'a Request<'a>>) -> Self {
        let mut written = vec![false; Self::LANES * P::PAGES];
        let mut read = written.clone();
        let blank = P::PAGES - RESERVED_PAGES;
        for start in [0, P::PAGES] {
            read[start..start + HEAD_PAGES].fill(true);
            read[start + blank..start + blank + BLANK_PAGES].fill(true);
            written[start + blank + BLANK_PAGES..start + P::PAGES].fill(true);
        }
        let lanes = Role::ALL.map(|role| (role.lanes(None), [0, 1].map(|at| role.lanes(Some(at)))));
        for request in requests {
            let rows = request.past..request.past + request.rows;
            for ((role, blocks), (whole, halves)) in
                (Role::ALL.into_iter().zip(request.tables)).zip(&lanes)
            {
                let reached = role.reached(&rows);
                let own = (rows.start / role.block()).clamp(reached.start, reached.end);
                for (held, blocks) in [
                    (&mut read, &blocks[reached.start..own]),
                    (&mut written, &blocks[own..reached.end]),
                ] {
                    for &block in blocks {
                        let place = Place::of::<P>(block).1;
                        let lanes = match place {
                            Place::Own(_) => whole,
                            Place::Shared { slot, .. } => &halves[slot],
                        };
                        for lane in lanes {
                            held[lane * P::PAGES + place.page()] = true;
                        }
                    }
                }
            }
        }
        let only: Vec<bool> = (read.iter().zip(&written))
            .map(|(&read, &written)| read && !written)
            .collect();
        let runs = [0, 1].map(|first| {
            [&written, &only].map(|held| {
                let (lead, rest) = held.split_at(first * P::PAGES);
                Self::joined([rest, lead])
            })
        });
        Self { runs }
    }

    /// The runs of pages held in `parts`, one after another.
    fn joined(parts: [&[bool]; 2]) -> Vec<Range<usize>> {
        let mut runs: Vec<Range<usize>> = Vec::new();
        let mut start = 0;
        for part in parts {
            for own in part.chunk_by(|left, right| left == right) {
                let run = start..start + own.len();
                start = run.end;
                if !own[0] {
                    continue;
                }
                match runs.last_mut() {
                    Some(last) if last.end == run.start => last.end = run.end,
                    _ => runs.push(run),
                }
            }
        }
        runs
    }

    /// The runs of pages written, and of those only read, in a view whose first lane is `first`.
    fn runs(&self, first: usize) -> &[Vec<Range<usize>>; 2] {
        &self.runs[first]
    }
}

/// The page of a lane whose sources weigh nothing, for an entry without a block before it.
const NO_SOURCE: usize = PAGE;
/// Bytes of what one token leaves for later fine entries, and of its part for one of them.
const SOURCE: usize = 2 * SOURCE_HALF;
const SOURCE_HALF: usize = 2 * SOURCE_SIDE;
/// Bytes of the gates of a part, which its values follow.
const SOURCE_SIDE: usize = 4 * (FLASH.head_dim + FLASH.index_head_dim);
/// Rows that attention takes at once, and those of a wave that one cluster takes.
const WAVE: usize = 128;
const CLUSTER: usize = WAVE / 2;
/// Entries of a page of fine history.
const PAGE_ENTRIES: usize = 32;
const QUADS: usize = 4;
const KEY_PAGES: usize = 8;
const INDEX_CHUNKS: usize = 32;
/// Pages of a chunk of index keys.
const CHUNK: usize = QUADS * KEY_PAGES;
/// Blocks of 128 coarse entries that a row may attend, and with them the window.
const COARSE_BLOCKS: usize = kernel::CoarseBlocks::SIZE;
const REACH_BLOCKS: usize = kernel::ReachBlocks::SIZE;
/// Waves of a chip that has most rows.
const WAVES: usize = 8;
/// Chunks whose pages [`Tables::entries`] names.
const NEAR_CHUNKS: usize = 2;
const CANDIDATE_PAGES: usize = 24;
const SPANS: usize = 512;
const TERMS: usize = 8;
const LANES: usize = 8;
const WORD: usize = size_of::<f32>();
/// Chips that score one half of the rows together.
const SWITCH: usize = 4;
/// Candidates that a draw picks from.
const OFFERS: usize = SWITCH * kernel::Candidates::SIZE;
/// What the score of an absent row takes.
const LOWEST: f32 = -1e30;
/// Rows of the coarse biases past those of the positions: the lowest gates, and none.
const LOWEST_BIAS: usize = 128;
const NO_BIAS: usize = 129;

/// Lays the arrays of a chip one after another in the memory of a slot.
#[derive(Debug, Default)]
struct Arena {
    words: usize,
}

impl Arena {
    /// Words that every array starts at a multiple of: a transfer from mid-burst runs slower.
    const ALIGNMENT: usize = 64;

    fn array(&mut self, words: usize) -> Array {
        let start = self.words;
        self.words += words.next_multiple_of(Self::ALIGNMENT);
        Array {
            start,
            words: vec![0; words],
            live: Vec::new(),
        }
    }

    fn turns(&mut self, rows: usize, width: usize) -> Turns {
        Turns {
            width,
            set: 0,
            cos: self.array(rows * width / 2),
            sin: self.array(rows * width / 2),
        }
    }
}

/// The words of one array on one chip, and the runs of them that a launch may read.
#[derive(Clone, Debug)]
struct Array {
    /// Its first word in the memory of a slot.
    start: usize,
    words: Vec<u32>,
    live: Vec<Range<usize>>,
}

impl Array {
    fn put(&mut self, at: usize, value: usize) {
        self.words[at] = word(value);
    }

    fn floats(&mut self, at: Range<usize>, value: f32) {
        self.words[at].fill(value.to_bits());
    }

    /// Puts where the index keys `blocks` of a chunk of pages lie, quarter by quarter from `at` on.
    /// Places past them, whose scores count for nothing, repeat them: one page for all of these
    /// would keep a single channel of HBM busy.
    fn chunk<P: Phase<{ FLASH }>>(&mut self, at: usize, blocks: &[u32]) {
        for (page, &block) in blocks.iter().cycle().take(CHUNK).enumerate() {
            let byte = Place::of::<P>(block).1.key(P::PAGES * PAGE);
            self.put(at + page % QUADS * KEY_PAGES + page / QUADS, byte);
        }
    }

    /// Lets a row see the first `seen` of the [`WAVE`] places whose weights start at `at`.
    fn sees(&mut self, at: usize, seen: usize) {
        self.floats(at..at + seen, 0.0);
        self.floats(at + seen..at + WAVE, LOWEST);
    }

    /// The words of `live` are live, and zero until something is put there.
    fn clear(&mut self, live: Vec<Range<usize>>) {
        for run in &live {
            self.words[run.clone()].fill(0);
        }
        self.live = live;
    }

    /// The first `words` are live, each of them past `from` what `spare` makes of its place.
    fn close(&mut self, from: usize, words: usize, spare: impl Fn(usize) -> usize) {
        for at in from..words {
            self.put(at, spare(at));
        }
        self.live = vec![0..words];
    }
}

/// The cosines and sines of rotary planes, in rows of `width` features of which the last 64 turn.
#[derive(Clone, Debug)]
struct Turns {
    width: usize,
    /// Rows whose leading halves hold their weights.
    set: usize,
    cos: Array,
    sin: Array,
}

impl Turns {
    const PLANES: usize = 32;

    /// Turns the row `at` by `angles`, or back by them.
    fn put(&mut self, at: usize, [cosines, sines]: &Angles, back: bool) {
        const HALF: usize = 2 * Turns::PLANES;
        // Each half of a row turns 32 planes, and holds the weights of their first side, then of
        // their second. A kernel turns 64 of 128 features, so the leading halves keep theirs.
        let row = self.width / 2;
        // Those are the same in every row of every call, so a row gets them once.
        for at in self.set..=at {
            for (array, ones) in [(&mut self.cos, 0), (&mut self.sin, Self::PLANES)] {
                let kept = &mut array.words[at * row..][..row - HALF];
                for half in kept.chunks_exact_mut(HALF) {
                    half[ones..][..Self::PLANES].fill(1f32.to_bits());
                }
            }
        }
        self.set = self.set.max(at + 1);
        let last = (at + 1) * row - HALF..(at + 1) * row;
        let cos = &mut self.cos.words[last.clone()];
        let sin = &mut self.sin.words[last];
        for plane in 0..Self::PLANES {
            let (c, s) = (cosines[plane], sines[plane]);
            let s = if back { -s } else { s };
            cos[plane] = c.to_bits();
            cos[plane + Self::PLANES] = s.to_bits();
            sin[plane] = (-s).to_bits();
            sin[plane + Self::PLANES] = c.to_bits();
        }
    }

    fn close(&mut self, rows: usize) {
        for array in [&mut self.cos, &mut self.sin] {
            array.live = vec![0..rows * self.width / 2];
        }
    }
}

/// The cosines, then the sines, of what one position turns each plane by.
type Angles = [[f32; Turns::PLANES]; 2];

/// The angles of every position of the context: in layers that attend the window alone, and in those
/// with a pool, whose longer periods are stretched past the trained length.
#[derive(Debug)]
struct Rope {
    window: Vec<Angles>,
    pooled: Vec<Angles>,
}

impl Rope {
    /// The one that every call reads.
    fn shared() -> &'static Self {
        static ROPE: OnceLock<Rope> = OnceLock::new();
        ROPE.get_or_init(Self::new)
    }

    fn new() -> Self {
        /// Positions of a thread of its own: one of a shared pool could come back here as it waits.
        const SHARE: usize = CONTEXT / 16;
        const THETA: f32 = 160_000.0;
        const TRAINED: f64 = 65_536.0;
        const FACTOR: f32 = 16.0;
        let plain =
            |theta: f32| std::array::from_fn(|plane| 1.0 / theta.powf(2.0 * plane as f32 / 64.0));
        // The plane that makes `turns` over the trained length.
        let plane = |turns: f64| {
            let period = TRAINED / (turns * 2.0 * std::f64::consts::PI);
            64.0 * period.ln() / (2.0 * f64::from(THETA).ln())
        };
        let (low, high) = (plane(32.0).floor() as f32, plane(1.0).ceil() as f32);
        let mut pooled: [f32; Turns::PLANES] = plain(THETA);
        for (at, frequency) in pooled.iter_mut().enumerate() {
            let kept = 1.0 - ((at as f32 - low) / (high - low)).clamp(0.0, 1.0);
            *frequency = *frequency / FACTOR * (1.0 - kept) + *frequency * kept;
        }
        let angles = |frequencies: [f32; Turns::PLANES]| {
            let mut angles = vec![Angles::default(); CONTEXT];
            std::thread::scope(|scope| {
                for (share, angles) in angles.chunks_mut(SHARE).enumerate() {
                    scope.spawn(move || {
                        for (position, [cosines, sines]) in (share * SHARE..).zip(angles) {
                            for (plane, frequency) in frequencies.iter().enumerate() {
                                (sines[plane], cosines[plane]) =
                                    (position as f32 * frequency).sin_cos();
                            }
                        }
                    });
                }
            });
            angles
        };
        Self {
            window: angles(plain(10_000.0)),
            pooled: angles(pooled),
        }
    }
}

/// A row of a chip: which request of the call it is of, and its position there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Row {
    request: usize,
    position: usize,
}

impl Row {
    /// Whether `next` follows in the same run of `block` tokens.
    fn joins(&self, next: &Self, block: usize) -> bool {
        (self.request, self.position / block) == (next.request, next.position / block)
    }
}

/// A step of a coarse entry whose sums a record keeps. Which of the block's two records a launch
/// reads is known only once the launch before it is submitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sum {
    step: usize,
    block: u32,
    /// Whether it reads the sums of earlier rows, and whether it leaves some for later ones.
    reads: bool,
    writes: bool,
}

/// What one chip reads beside the weights and the pool.
#[derive(Clone, Debug)]
pub(crate) struct Tables {
    window_write: Array,
    window: Array,
    coarse: Array,
    coarse_shared: Array,
    coarse_mask: Array,
    fine_mask: Array,
    step_rows: Array,
    step_bias: Array,
    step_read: Array,
    step_write: Array,
    step_entry: Array,
    step_turn: Turns,
    span_rows: Array,
    span_bias: Array,
    span_write: Array,
    entry_bias: Array,
    key_bias: Array,
    source_write: Array,
    terms: Terms,
    entry_write: Array,
    key_write: Array,
    entry_turn: Turns,
    key_turn: Turns,
    keys: Array,
    keys_shared: Array,
    entries: Array,
    entry_chunks: Array,
    turns: [Turns; 5],
    head_rows: Array,
    tokens: Array,
    /// The call's leading tokens, of which `feed_offsets` and `feed_mask` pick those of the rows.
    fed: Array,
    feed_offsets: Array,
    feed_mask: Array,
    feed_enabled: Array,
    /// Whether any row draws, and how each row that this chip draws for does.
    draw_enabled: Array,
    inverse_temperature: Array,
    top_p: Array,
    top_k: Array,
    uniform: Array,
    /// The rows, head rows, index chunks, wave bits, coarse blocks, steps, closing steps, spans,
    /// closing entries, kept rows and previous sources that a launch runs.
    lengths: [Array; 11],
    sums: Vec<Sum>,
    counts: Counts,
}

impl Tables {
    /// The tables of every chip for a call of phase `P`, which writes each word that it makes live:
    /// those of a call that ended, or new ones.
    fn take<P: Phase<{ FLASH }>>() -> Vec<Self> {
        let mut spare = SPARE.lock().unwrap_or_else(PoisonError::into_inner);
        match (spare.iter()).rposition(|tables| tables[0].rows() == P::ROWS) {
            Some(at) => spare.remove(at),
            None => (0..Chips::SIZE).map(|_| Self::new::<P>()).collect(),
        }
    }

    /// Rows of a chip of their phase.
    fn rows(&self) -> usize {
        self.window_write.words.len()
    }

    /// Tables of zeros for a chip of phase `P`. Arrays that are live in full, or as far as rows
    /// reach, lie together, so few transfers take them.
    fn new<P: Phase<{ FLASH }>>() -> Self {
        let waves = P::ROWS / WAVE;
        let mut arena = Arena::default();
        let terms = match P::SHARE {
            4 => Terms::Pooled {
                entry_gates: arena.array(P::ROWS * 4 * TERMS),
                entry_values: arena.array(P::ROWS * 4 * TERMS),
                key_gates: arena.array(P::ROWS * TERMS),
                key_values: arena.array(P::ROWS * TERMS),
            },
            _ => Terms::Staged {
                kept_entries: arena.array(P::ROWS),
                kept_keys: arena.array(P::ROWS),
                previous: arena.array(P::ROWS),
                entries: arena.array(P::ROWS * TERMS),
                keys: arena.array(P::ROWS * TERMS),
                fresh: arena.array(P::ROWS * TERMS * LANES),
            },
        };
        Self {
            terms,
            window_write: arena.array(P::ROWS),
            coarse_shared: arena.array(waves * COARSE_BLOCKS * 2 * WAVE),
            step_rows: arena.array(P::ROWS),
            step_bias: arena.array(P::ROWS),
            step_read: arena.array(P::ROWS),
            step_write: arena.array(P::ROWS),
            step_entry: arena.array(P::ROWS),
            span_rows: arena.array(SPANS * WAVE),
            span_bias: arena.array(SPANS * WAVE),
            span_write: arena.array(SPANS),
            entry_bias: arena.array(P::ROWS),
            key_bias: arena.array(P::ROWS),
            source_write: arena.array(P::ROWS),
            entry_write: arena.array(P::ROWS),
            key_write: arena.array(P::ROWS),
            keys_shared: arena.array(waves * INDEX_CHUNKS * 2 * QUADS * KEY_PAGES),
            head_rows: arena.array(P::PICKED_ROWS),
            tokens: arena.array(P::ROWS),
            fed: arena.array(picked_rows::<P>()),
            feed_offsets: arena.array(P::ROWS),
            feed_mask: arena.array(P::ROWS * LANES),
            feed_enabled: arena.array(1),
            draw_enabled: arena.array(1),
            inverse_temperature: arena.array(P::HEAD_ROWS),
            top_p: arena.array(P::HEAD_ROWS),
            top_k: arena.array(P::HEAD_ROWS),
            uniform: arena.array(P::HEAD_ROWS),
            lengths: std::array::from_fn(|_| arena.array(1)),
            entry_turn: arena.turns(P::ROWS, FLASH.head_dim),
            key_turn: arena.turns(P::ROWS, FLASH.index_head_dim),
            step_turn: arena.turns(P::ROWS, FLASH.head_dim),
            coarse: arena.array(P::ROWS * COARSE_BLOCKS * WAVE),
            coarse_mask: arena.array(P::ROWS * REACH_BLOCKS * WAVE),
            keys: arena.array(P::ROWS * INDEX_CHUNKS * QUADS * KEY_PAGES),
            entry_chunks: arena.array(P::ROWS * INDEX_CHUNKS * QUADS * KEY_PAGES),
            window: arena.array(P::ROWS * WAVE),
            fine_mask: arena.array(P::ROWS * 5 * WAVE),
            entries: arena.array(P::ROWS * QUADS * CANDIDATE_PAGES),
            turns: [
                arena.turns(P::ROWS, FLASH.head_dim),
                arena.turns(P::ROWS, FLASH.head_dim),
                arena.turns(P::ROWS, FLASH.head_dim),
                arena.turns(P::ROWS, FLASH.head_dim),
                arena.turns(P::ROWS, FLASH.index_head_dim),
            ],
            sums: Vec::new(),
            counts: Counts::default(),
        }
    }

    /// Every array but the records of the running sums, in one order for every chip.
    fn arrays(&self) -> Vec<&Array> {
        let Self {
            window_write,
            window,
            coarse,
            coarse_shared,
            coarse_mask,
            fine_mask,
            step_rows,
            step_bias,
            step_read: _,
            step_write: _,
            step_entry,
            step_turn,
            span_rows,
            span_bias,
            span_write,
            entry_bias,
            key_bias,
            source_write,
            terms,
            entry_write,
            key_write,
            entry_turn,
            key_turn,
            keys,
            keys_shared,
            entries,
            entry_chunks,
            turns,
            head_rows,
            tokens,
            fed,
            feed_offsets,
            feed_mask,
            feed_enabled,
            draw_enabled,
            inverse_temperature,
            top_p,
            top_k,
            uniform,
            lengths,
            sums: _,
            counts: _,
        } = self;
        let mut arrays = vec![
            window_write,
            window,
            coarse,
            coarse_shared,
            coarse_mask,
            fine_mask,
            step_rows,
            step_bias,
            step_entry,
            span_rows,
            span_bias,
            span_write,
            entry_bias,
            key_bias,
            source_write,
            entry_write,
            key_write,
            keys,
            keys_shared,
            entries,
            entry_chunks,
            head_rows,
            tokens,
            fed,
            feed_offsets,
            feed_mask,
            feed_enabled,
            draw_enabled,
            inverse_temperature,
            top_p,
            top_k,
            uniform,
        ];
        arrays.extend(lengths);
        for turns in [step_turn, entry_turn, key_turn].into_iter().chain(turns) {
            arrays.extend([&turns.cos, &turns.sin]);
        }
        match terms {
            Terms::Pooled {
                entry_gates,
                entry_values,
                key_gates,
                key_values,
            } => arrays.extend([entry_gates, entry_values, key_gates, key_values]),
            Terms::Staged {
                kept_entries,
                kept_keys,
                previous,
                entries,
                keys,
                fresh,
            } => arrays.extend([kept_entries, kept_keys, previous, entries, keys, fresh]),
        }
        arrays
    }
}

/// Where the closing fine entries of a phase read their terms.
#[derive(Clone, Debug)]
enum Terms {
    /// In the pool, which holds what every earlier token and this launch's own left.
    Pooled {
        entry_gates: Array,
        entry_values: Array,
        key_gates: Array,
        key_values: Array,
    },
    /// Among the launch's rows, or those staged after them out of the pool.
    Staged {
        kept_entries: Array,
        kept_keys: Array,
        previous: Array,
        entries: Array,
        keys: Array,
        fresh: Array,
    },
}

/// What a chip's launch loops over; a launch takes the most of any chip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counts {
    rows: usize,
    chunks: usize,
    steps: usize,
    closing_steps: usize,
    spans: usize,
    closes: usize,
    kept: usize,
    previous: usize,
    heads: usize,
    /// The kernel's bits of each wave, the same on every chip, and its coarse blocks past the first.
    waves: usize,
    coarse_blocks: usize,
}

impl Counts {
    /// The most of either.
    fn max(self, other: Self) -> Self {
        Self {
            rows: self.rows.max(other.rows),
            chunks: self.chunks.max(other.chunks),
            steps: self.steps.max(other.steps),
            closing_steps: self.closing_steps.max(other.closing_steps),
            spans: self.spans.max(other.spans),
            closes: self.closes.max(other.closes),
            kept: self.kept.max(other.kept),
            previous: self.previous.max(other.previous),
            heads: self.heads.max(other.heads),
            waves: self.waves.max(other.waves),
            coarse_blocks: self.coarse_blocks.max(other.coarse_blocks),
        }
    }

    /// In the order of [`Tables::lengths`].
    fn lengths(self) -> [usize; 11] {
        [
            self.rows,
            self.heads,
            self.chunks,
            self.waves,
            self.coarse_blocks,
            self.steps,
            self.closing_steps,
            self.spans,
            self.closes,
            self.kept,
            self.previous,
        ]
    }
}

/// `value` as a table holds it.
fn word(value: usize) -> u32 {
    u32::try_from(value).expect("a lane pair spans less than 2^31 bytes")
}

/// The pages of fine history that a row at `position` sees.
fn history(position: usize) -> usize {
    ((position + 1) / 4).div_ceil(PAGE_ENTRIES)
}

/// The coarse entries that a row at `position` sees.
fn coarse_history(position: usize) -> usize {
    (position + 1) / Role::Coarse.block()
}

/// Where one chip's rows read and write. `shared` has a bit for each wave whose clusters read one
/// sequence each on every chip.
struct Stage<'a, P: Phase<{ FLASH }>> {
    requests: &'a [Request<'a>],
    rows: &'a [Row],
    shared: usize,
    /// Rows of the chip that has most, which every chip runs.
    most: usize,
    rope: &'a Rope,
    tables: Tables,
    phase: PhantomData<fn() -> P>,
}

impl<'a, P: Phase<{ FLASH }>> Stage<'a, P> {
    const LANE: usize = P::PAGES * PAGE;
    const SPARE: usize = spare_pages::<P>();

    /// Fills `tables` with those of `rows`, which [`Self::finish`] closes; `counts` are the rows and
    /// the chunks of index keys of the chip that has most.
    fn new(
        requests: &'a [Request<'a>],
        rows: &'a [Row],
        shared: usize,
        counts: Counts,
        rope: &'a Rope,
        mut tables: Tables,
    ) -> Result<Self, Error> {
        tables.sums.clear();
        tables.counts = counts;
        let mut stage = Self {
            requests,
            rows,
            shared,
            most: counts.rows,
            rope,
            tables,
            phase: PhantomData,
        };
        stage.window();
        stage.coarse();
        stage.index();
        stage.turns();
        stage.steps();
        stage.closes()?;
        Ok(stage)
    }

    /// Fills what the chip that loops most reaches past this one's rows with spare places, as every
    /// chip loops `most` times.
    fn finish(mut self, most: Counts) -> Tables {
        const ROW: usize = WORD * FLASH.head_dim;
        let wave = |live: usize| live.next_multiple_of(WAVE);
        let own = self.tables.counts;
        let still = &self.rope.pooled[0];
        let tables = &mut self.tables;
        for at in own.closing_steps..wave(most.closing_steps) {
            tables.step_turn.put(at, still, false);
        }
        tables.step_turn.close(wave(most.closing_steps));
        let steps = wave(most.steps);
        tables.step_rows.close(own.steps, steps, |_| 0);
        (tables.step_bias).close(own.steps, steps, |_| LOWEST_BIAS * ROW);
        // The first page holds the sums of no row.
        tables.step_read.close(0, steps, |_| 0);
        (tables.step_write).close(0, steps, |at| (Self::SPARE + 34 + at % 16) * PAGE);
        (tables.step_entry).close(own.steps, steps, Self::spare_entry);

        // Spans run in pairs; one of no tokens writes a row past the launch's.
        let spans = most.spans.next_multiple_of(2);
        (tables.span_rows).close(own.spans * WAVE, spans * WAVE, |_| 0);
        (tables.span_bias).close(own.spans * WAVE, spans * WAVE, |_| LOWEST_BIAS * ROW);
        (tables.span_write).close(own.spans, spans, |_| P::ROWS * ROW);

        let kept = wave(most.kept);
        tables.entry_bias.close(own.kept, kept, |_| 0);
        tables.key_bias.close(own.kept, kept, |_| 0);
        (tables.source_write).close(own.kept, kept, |at| (Self::SPARE + 1 + at % 32) * PAGE);

        let closes = wave(most.closes);
        (tables.entry_write).close(own.closes, closes, Self::spare_entry);
        (tables.key_write).close(own.closes, closes, Self::spare_entry);
        for turns in [&mut tables.entry_turn, &mut tables.key_turn] {
            for at in own.closes..closes {
                turns.put(at, still, false);
            }
            turns.close(closes);
        }
        match &mut tables.terms {
            Terms::Pooled {
                entry_gates,
                entry_values,
                key_gates,
                key_values,
            } => {
                for (array, parts) in [
                    (entry_gates, 4),
                    (entry_values, 4),
                    (key_gates, 1),
                    (key_values, 1),
                ] {
                    let terms = parts * TERMS;
                    array.close(own.closes * terms, closes * terms, |_| NO_SOURCE);
                }
            }
            Terms::Staged {
                kept_entries,
                kept_keys,
                previous,
                entries,
                keys,
                fresh,
            } => {
                kept_entries.close(own.kept, kept, |_| 0);
                kept_keys.close(own.kept, kept, |_| 0);
                previous.close(own.previous, wave(most.previous), |_| NO_SOURCE);
                entries.close(own.closes * TERMS, closes * TERMS, |_| 0);
                keys.close(own.closes * TERMS, closes * TERMS, |_| 0);
                let lanes = TERMS * LANES;
                fresh.close(own.closes * lanes, closes * lanes, |_| 0);
            }
        }
        for (array, length) in tables.lengths.iter_mut().zip(most.lengths()) {
            array.close(0, 1, |_| length);
        }
        self.tables
    }

    /// Rows of the waves that hold a row.
    fn padded(&self) -> usize {
        self.most.next_multiple_of(WAVE)
    }

    fn blocks(&self, request: usize, role: Role) -> &'a [u32] {
        &self.requests[request].tables[role as usize]
    }

    /// The place of the block of `role` that holds `position` of `request`.
    fn place(&self, request: usize, role: Role, position: usize) -> Place {
        let blocks = self.blocks(request, role);
        Place::of::<P>(blocks[position / role.block()]).1
    }

    /// The rows each row attends in the window, and where its own goes.
    fn window(&mut self) {
        let size = Role::Window.bytes() / Role::Window.block();
        let blank = blank_entry::<{ FLASH }, P>;
        for (at, &Row { request, position }) in self.rows.iter().enumerate() {
            let first = (position + 1).saturating_sub(WAVE);
            let block = Role::Window.block();
            for start in (first / block * block..=position).step_by(block) {
                let page = self.place(request, Role::Window, start).page();
                for seen in first.max(start)..(start + block).min(position + 1) {
                    let byte = page * PAGE + (seen - start) * size;
                    (self.tables.window).put(at * WAVE + seen - first, byte);
                }
            }
            for cell in position + 1 - first..WAVE {
                let cell = at * WAVE + cell;
                self.tables.window.put(cell, blank(cell));
            }
            let page = self.place(request, Role::Window, position).page();
            let byte = page * PAGE + position % Role::Window.block() * size;
            self.tables.window_write.put(at, byte);
            self.mask(at, position + 1 - first);
        }
        let (rows, padded) = (self.rows.len(), self.padded());
        for at in rows..padded {
            self.mask(at, 0);
        }
        let tables = &mut self.tables;
        (tables.window).close(rows * WAVE, padded * WAVE, blank);
        (tables.window_write).close(rows, padded, |at| Self::SPARE * PAGE + at % 32 * size);
        tables.fine_mask.live = vec![0..padded * 5 * WAVE];
    }

    /// Lets row `at` see the first `seen` rows of its window, in either mask.
    fn mask(&mut self, at: usize, seen: usize) {
        let tables = &mut self.tables;
        for (mask, blocks) in [
            (&mut tables.coarse_mask, REACH_BLOCKS),
            (&mut tables.fine_mask, 5),
        ] {
            let start = (at / WAVE * blocks * WAVE + at % WAVE) * WAVE;
            mask.sees(start, seen);
        }
    }

    /// Lets row `at` see as many of its chosen entries as it has.
    fn chosen(&mut self, at: usize, entries: usize) {
        for block in 1..5 {
            let seen = entries.saturating_sub((block - 1) * WAVE).min(WAVE);
            let start = ((at / WAVE * 5 + block) * WAVE + at % WAVE) * WAVE;
            self.tables.fine_mask.sees(start, seen);
        }
    }

    fn is_shared(&self, wave: usize) -> bool {
        self.shared >> wave & 1 == 1
    }

    /// The blocks of coarse entries that the rows of `wave` attend.
    fn coarse_blocks(&self, wave: usize) -> usize {
        (self.tables.counts.coarse_blocks >> (3 * wave)) % COARSE_BLOCKS + 1
    }

    /// The coarse entries that each row, or each cluster of a shared wave, attends.
    fn coarse(&mut self) {
        let padded = self.padded();
        let blank = blank_entry::<{ FLASH }, P>;
        let requests = self.requests;
        // Fills `cells` with where `row` finds the entries of `block`, and with blank ones past those
        // it sees; `at` counts the places before.
        let fill = |cells: &mut [u32], row: Option<Row>, block: usize, at: usize| {
            let held = row.map_or(&[][..], |row| {
                let blocks = &requests[row.request].tables[Role::Coarse as usize];
                &blocks[..coarse_history(row.position)]
            });
            let held = held.iter().skip(block * WAVE);
            let seen = held.len().min(WAVE);
            for (cell, &block) in cells.iter_mut().zip(held) {
                *cell = word(Place::of::<P>(block).1.coarse());
            }
            for (cell, at) in cells[seen..].iter_mut().zip(at + seen..) {
                *cell = word(blank(at));
            }
        };
        for at in 0..padded {
            let (wave, own) = (at / WAVE, at % WAVE);
            let row = self.rows.get(at).copied();
            let seen = row.map_or(0, |row| coarse_history(row.position));
            for block in 0..self.coarse_blocks(wave) {
                let seen = seen.saturating_sub(block * WAVE).min(WAVE);
                let start = ((wave * REACH_BLOCKS + block + 1) * WAVE + own) * WAVE;
                self.tables.coarse_mask.sees(start, seen);
                if self.is_shared(wave) {
                    continue;
                }
                let start = ((wave * COARSE_BLOCKS + block) * WAVE + own) * WAVE;
                let cells = &mut self.tables.coarse.words[start..][..WAVE];
                fill(cells, row, block, at * WAVE);
            }
        }
        for cluster in 0..padded / CLUSTER {
            let (wave, own) = (cluster / 2, cluster % 2);
            if !self.is_shared(wave) {
                continue;
            }
            let last = self.longest(cluster);
            for block in 0..self.coarse_blocks(wave) {
                let start = ((wave * COARSE_BLOCKS + block) * 2 + own) * WAVE;
                let cells = &mut self.tables.coarse_shared.words[start..][..WAVE];
                fill(cells, last, block, cluster * WAVE);
            }
        }
        // The blocks of a wave that its rows attend, of `blocks` with `words` each. A wave reads one
        // of the two tables of entries.
        let of_waves = |own: Option<bool>, blocks: usize, extra: usize, words: usize| {
            (0..padded / WAVE)
                .filter(|&wave| own.is_none_or(|shared| self.is_shared(wave) == shared))
                .map(|wave| {
                    let live = self.coarse_blocks(wave) + extra;
                    wave * blocks * words..(wave * blocks + live) * words
                })
                .collect::<Vec<_>>()
        };
        let live = [
            of_waves(Some(false), COARSE_BLOCKS, 0, WAVE * WAVE),
            of_waves(Some(true), COARSE_BLOCKS, 0, 2 * WAVE),
            of_waves(None, REACH_BLOCKS, 1, WAVE * WAVE),
        ];
        let tables = &mut self.tables;
        [
            tables.coarse.live,
            tables.coarse_shared.live,
            tables.coarse_mask.live,
        ] = live;
    }

    /// The row of `cluster` with the longest history.
    fn longest(&self, cluster: usize) -> Option<Row> {
        let end = self.rows.len().min((cluster + 1) * CLUSTER);
        let own = self.rows.get(cluster * CLUSTER..end)?;
        own.iter().max_by_key(|row| row.position).copied()
    }

    /// The pages of index keys that each row scores, and of the entries behind them.
    fn index(&mut self) {
        let (rows, padded) = (self.rows.len(), self.padded());
        let live = self.tables.counts.chunks;
        // The chunks from `first` on that waves read, of `words` each.
        let of_waves = |own: Option<bool>, first: usize, words: usize| {
            (0..padded / WAVE)
                .filter(|&wave| own.is_none_or(|shared| self.is_shared(wave) == shared))
                .map(|wave| wave * INDEX_CHUNKS)
                .map(|start| (start + first.min(live)) * words..(start + live) * words)
                .collect::<Vec<_>>()
        };
        let keys = of_waves(Some(false), 0, WAVE * CHUNK);
        let keys_shared = of_waves(Some(true), 0, 2 * CHUNK);
        let entry_chunks = of_waves(None, NEAR_CHUNKS, WAVE * CHUNK);
        let tables = &mut self.tables;
        tables.keys.clear(keys);
        tables.keys_shared.clear(keys_shared);
        tables.entry_chunks.clear(entry_chunks);
        (tables.entries).clear(vec![0..padded * QUADS * CANDIDATE_PAGES]);

        for at in 0..rows {
            let Row { request, position } = self.rows[at];
            let (wave, own) = (at / WAVE, at % WAVE);
            let entries = (position + 1) / 4;
            let shared = self.is_shared(wave);
            let [fine, keys] = [Role::Fine, Role::Key]
                .map(|role| self.blocks(request, role)[..history(position)].chunks(CHUNK));
            let tables = &mut self.tables;
            for (chunk, (fine, keys)) in fine.zip(keys).enumerate() {
                let far = ((wave * INDEX_CHUNKS + chunk) * WAVE + own) * CHUNK;
                // The pages of a chunk beside those of others, quarter by quarter.
                let (into, width) = match chunk < NEAR_CHUNKS {
                    true => {
                        let near = at * QUADS * CANDIDATE_PAGES + chunk * KEY_PAGES;
                        (&mut tables.entries.words[near..], CANDIDATE_PAGES)
                    }
                    false => (&mut tables.entry_chunks.words[far..], KEY_PAGES),
                };
                for (page, &block) in fine.iter().enumerate() {
                    let live = (entries - (chunk * CHUNK + page) * PAGE_ENTRIES).min(PAGE_ENTRIES);
                    let byte = Place::of::<P>(block).1.fine(Self::LANE) | live;
                    into[page % QUADS * width + page / QUADS] = word(byte);
                }
                if !shared {
                    tables.keys.chunk::<P>(far, keys);
                }
            }
            if !shared {
                let keys = &self.blocks(request, Role::Key)[..history(position)];
                for chunk in keys.len().div_ceil(CHUNK)..live {
                    let far = ((wave * INDEX_CHUNKS + chunk) * WAVE + own) * CHUNK;
                    self.tables.keys.chunk::<P>(far, keys);
                }
            }
            self.chosen(at, entries);
        }
        for at in rows..padded {
            self.chosen(at, 0);
        }
        for cluster in 0..padded / CLUSTER {
            if !self.is_shared(cluster / 2) {
                continue;
            }
            let Some(row) = self.longest(cluster) else {
                continue;
            };
            let keys = &self.blocks(row.request, Role::Key)[..history(row.position)];
            for (chunk, keys) in keys.chunks(CHUNK).enumerate() {
                let lead = (cluster / 2 * INDEX_CHUNKS + chunk) * 2 + cluster % 2;
                self.tables.keys_shared.chunk::<P>(lead * CHUNK, keys);
            }
        }
    }

    /// Every row's angles, and those of none for the rest of a wave.
    fn turns(&mut self) {
        let padded = self.padded();
        let Rope { window, pooled } = self.rope;
        let kinds = [
            (window, false),
            (window, true),
            (pooled, false),
            (pooled, true),
            (pooled, false),
        ];
        let rows = self.rows;
        (self.tables.turns.par_iter_mut().zip(kinds)).for_each(|(turns, (angles, back))| {
            for at in 0..padded {
                let position = rows.get(at).map_or(0, |row| row.position);
                turns.put(at, &angles[position], back);
            }
            turns.close(padded);
        });
    }

    /// Joins the rows of each open coarse entry, which form a span where they are several, to its
    /// running sums. The entries that close lead.
    fn steps(&mut self) {
        const ROW: usize = WORD * FLASH.head_dim;
        let mut groups: Vec<Range<usize>> = Vec::new();
        for (at, row) in self.rows.iter().enumerate() {
            match groups.last_mut() {
                Some(group) if self.rows[group.start].joins(row, 128) => group.end = at + 1,
                _ => groups.push(at..at + 1),
            }
        }
        let closes = |group: &Range<usize>| self.rows[group.end - 1].position % 128 == 127;
        groups.sort_by_key(|group| !closes(group));
        for (step, group) in groups.iter().enumerate() {
            let Row { request, position } = self.rows[group.start];
            let (reads, writes) = (position % 128 != 0, !closes(group));
            self.tables.step_rows.put(step, group.start * ROW);
            let bias = match group.len() {
                1 => position % 128,
                _ => self.span(group),
            };
            self.tables.step_bias.put(step, bias * ROW);
            let block = self.requests[request].tables[Role::Accumulator as usize][position / 128];
            if reads || writes {
                self.tables.sums.push(Sum {
                    step,
                    block,
                    reads,
                    writes,
                });
            }
            let entry = match writes {
                true => Self::spare_entry(step),
                false => {
                    let first = position / 128 * 128;
                    let turn = &mut self.tables.step_turn;
                    turn.put(step, &self.rope.pooled[first], false);
                    self.place(request, Role::Coarse, first).coarse()
                }
            };
            self.tables.step_entry.put(step, entry);
        }
        let counts = &mut self.tables.counts;
        counts.steps = groups.len();
        counts.closing_steps = groups.iter().filter(|group| closes(group)).count();
    }

    /// Joins the rows `group` in the place of their first, whose bias is then none.
    fn span(&mut self, group: &Range<usize>) -> usize {
        const ROW: usize = WORD * FLASH.head_dim;
        let tables = &mut self.tables;
        let span = tables.counts.spans;
        tables.counts.spans += 1;
        for token in 0..WAVE {
            let (row, bias) = match group.clone().nth(token) {
                Some(at) => (at, self.rows[at].position % 128),
                None => (0, LOWEST_BIAS),
            };
            tables.span_rows.put(span * WAVE + token, row * ROW);
            tables.span_bias.put(span * WAVE + token, bias * ROW);
        }
        tables.span_write.put(span, group.start * ROW);
        NO_BIAS
    }

    fn spare_entry(at: usize) -> usize {
        (Self::SPARE + 50 + at % 16) * PAGE
    }

    /// The byte of what the token at `position` of a request leaves, in the two lanes of its pool.
    fn source(place: Place, position: usize) -> usize {
        let at = position % 4;
        (1 - at / 2) * Self::LANE + place.page() * PAGE + at % 2 * SOURCE
    }

    /// The fine entries that rows close, and what rows leave for later ones.
    fn closes(&mut self) -> Result<(), Error> {
        let mut kept = 0;
        for (at, &row) in self.rows.iter().enumerate() {
            let Row { request, position } = row;
            let part = position % 4 * 2;
            if self.keeps(row) {
                let byte = Self::source(self.place(request, Role::Source, position), position);
                let tables = &mut self.tables;
                (tables.entry_bias).put(kept, part * WORD * FLASH.head_dim);
                (tables.key_bias).put(kept, part * WORD * FLASH.index_head_dim);
                tables.source_write.put(kept, byte);
                if let Terms::Staged {
                    kept_entries,
                    kept_keys,
                    ..
                } = &mut tables.terms
                {
                    kept_entries.put(kept, at * 2 * WORD * FLASH.head_dim);
                    kept_keys.put(kept, at * 2 * WORD * FLASH.index_head_dim);
                }
                kept += 1;
            }
            if position % 4 == 3 {
                self.close(at, row)?;
            }
        }
        self.tables.counts.kept = kept;
        Ok(())
    }

    /// Whether a later call may read what `row` leaves: a pooled launch reads its own from there
    /// too, and a staged one keeps the last blocks of a sequence and of each 128 tokens, up to which
    /// another sequence may share them.
    fn keeps(&self, row: Row) -> bool {
        let Request { past, rows, .. } = self.requests[row.request];
        matches!(self.tables.terms, Terms::Pooled { .. })
            || row.position / 4 + 1 >= (past + rows - 1) / 4
            || row.position % 128 >= 124
    }

    /// Closes the fine entry of the block that ends with `row`, the row `at` of the launch.
    fn close(&mut self, at: usize, row: Row) -> Result<(), Error> {
        let Row { request, position } = row;
        let close = self.tables.counts.closes;
        self.tables.counts.closes += 1;
        for term in 0..TERMS {
            // The block before, whose tokens left a part for this entry, then its own.
            let own = term / 4;
            let token = (position + 1 + term).checked_sub(TERMS);
            let back = TERMS - 1 - term;
            let fresh = token.is_some() && self.requests[request].past + back <= position;
            if let Terms::Staged {
                entries,
                keys,
                fresh: weights,
                ..
            } = &mut self.tables.terms
            {
                let lanes = (close * TERMS + term) * LANES;
                weights.floats(lanes..lanes + LANES, if fresh { 1.0 } else { 0.0 });
                if fresh {
                    let half = (at - back) * 2 + own;
                    entries.put(close * TERMS + term, half * WORD * FLASH.head_dim);
                    keys.put(close * TERMS + term, half * WORD * FLASH.index_head_dim);
                    continue;
                }
            }
            let source = match token {
                Some(token) => Self::source(self.place(request, Role::Source, token), token),
                None => NO_SOURCE,
            };
            let tables = &mut self.tables;
            match &mut tables.terms {
                Terms::Pooled {
                    entry_gates,
                    entry_values,
                    key_gates,
                    key_values,
                } => {
                    let gates = source + own * SOURCE_HALF;
                    let values = gates + SOURCE_SIDE;
                    for part in 0..4 {
                        let cell = (close * 4 + part) * TERMS + term;
                        entry_gates.put(cell, gates + part * 128 * WORD);
                        entry_values.put(cell, values + part * 128 * WORD);
                    }
                    let key = FLASH.head_dim * WORD;
                    key_gates.put(close * TERMS + term, gates + key);
                    key_values.put(close * TERMS + term, values + key);
                }
                Terms::Staged {
                    previous,
                    entries,
                    keys,
                    ..
                } => {
                    let staged = tables.counts.previous;
                    if staged == P::ROWS {
                        return Err(Error::invalid(
                            "a chip's rows close too many entries of earlier calls",
                        ));
                    }
                    tables.counts.previous += 1;
                    previous.put(staged, source);
                    let half = (P::ROWS + staged) * 2 + own;
                    entries.put(close * TERMS + term, half * WORD * FLASH.head_dim);
                    keys.put(close * TERMS + term, half * WORD * FLASH.index_head_dim);
                }
            }
        }
        let first = position - 3;
        let entry = position / 4 % PAGE_ENTRIES;
        let into = self.place(request, Role::Fine, first).fine(Self::LANE);
        let tables = &mut self.tables;
        (tables.entry_write).put(close, into + entry * Role::Fine.bytes() / PAGE_ENTRIES);
        let into = self.place(request, Role::Key, first).key(Self::LANE);
        let tables = &mut self.tables;
        (tables.key_write).put(close, into + entry * Role::Key.bytes() / PAGE_ENTRIES);
        for turn in [&mut tables.entry_turn, &mut tables.key_turn] {
            turn.put(close, &self.rope.pooled[first], false);
        }
        Ok(())
    }
}

/// A call laid out over the chips: what each reads, where its tokens come from and go.
#[derive(Debug)]
pub(super) struct Plan {
    chips: Vec<Tables>,
    /// Runs of the call's tokens that no feed picks, and the first row each fills on its chip.
    copies: Vec<(usize, Range<usize>, usize)>,
    /// The place of each returned token among the published ones.
    kept: Vec<usize>,
    /// What the launches of each chip reach of the cache.
    holds: Vec<Holds>,
}

impl Plan {
    /// Lays out `requests`, the longest histories of a chip first, as waves run as long as the
    /// longest of theirs.
    fn new<P: Served>(requests: &[Request<'_>]) -> Result<Self, Error> {
        let mut order: Vec<usize> = (0..requests.len()).collect();
        order.sort_by_key(|&at| Reverse(requests[at].past + requests[at].rows));
        let mut rows = vec![Vec::new(); Chips::SIZE];
        let mut firsts = vec![0; requests.len()];
        for at in order {
            let request = &requests[at];
            let own: &mut Vec<Row> = &mut rows[request.chip];
            firsts[at] = own.len();
            if own.len() + request.rows > P::ROWS {
                return Err(Error::invalid("a chip gets more rows than it runs"));
            }
            own.extend((0..request.rows).map(|row| Row {
                request: at,
                position: request.past + row,
            }));
        }
        let (picks, kept) = picks::<P>(requests, &firsts)?;
        let pages = (rows.iter().flatten().map(|row| history(row.position))).max();
        let counts = Counts {
            rows: rows.iter().map(Vec::len).max().unwrap_or(0),
            chunks: pages.unwrap_or(0).div_ceil(QUADS * KEY_PAGES),
            heads: picks.iter().map(Vec::len).max().unwrap_or(0),
            waves: wave_bits(rows.iter().map(Vec::as_slice)),
            coarse_blocks: coarse_bits(rows.iter().map(Vec::as_slice)),
            ..Counts::default()
        };
        let rope = Rope::shared();
        let (stages, holds) = rayon::join(
            || {
                (rows.par_iter().zip(Tables::take::<P>()))
                    .map(|(rows, tables)| {
                        Stage::<P>::new(requests, rows, counts.waves, counts, rope, tables)
                    })
                    .collect::<Result<Vec<_>, _>>()
            },
            || {
                (0..Chips::SIZE)
                    .into_par_iter()
                    .map(|chip| {
                        Holds::new::<P>(requests.iter().filter(|request| request.chip == chip))
                    })
                    .collect()
            },
        );
        let stages = stages?;
        let most = (stages.iter()).fold(counts, |most, stage| most.max(stage.tables.counts));
        let mut chips: Vec<Tables> = (stages.into_par_iter())
            .map(|stage| stage.finish(most))
            .collect();
        for (tables, picks) in chips.iter_mut().zip(&picks) {
            tables.feed(P::FEEDS, picks);
        }
        if requests.iter().any(|request| request.draw.is_some()) {
            let draws =
                (requests.iter()).flat_map(|request| request.keep.clone().map(|_| request.draw));
            for (&place, draw) in kept.iter().zip(draws) {
                // A chip draws its share of the rows that its switch publishes.
                let (switch, row) = (place / picked_rows::<P>(), place % picked_rows::<P>());
                let tables = &mut chips[switch + row / P::HEAD_ROWS];
                tables.draw(row % P::HEAD_ROWS, draw);
            }
            for tables in &mut chips {
                tables.close_draws();
            }
        }
        let mut copies = Vec::new();
        for (request, first) in requests.iter().zip(firsts) {
            let tokens = request.start..request.start + request.rows;
            let fed = match P::FEEDS {
                true => tokens.end.min(picked_rows::<P>()).max(tokens.start),
                false => tokens.start,
            };
            for token in tokens.start..fed {
                chips[request.chip].pick(first + token - tokens.start, token);
            }
            if fed < tokens.end {
                copies.push((request.chip, fed..tokens.end, first + fed - tokens.start));
            }
        }
        Ok(Self {
            chips,
            copies,
            kept,
            holds,
        })
    }

    /// The records of each chip's open entries that a launch reads and writes after the calls
    /// `cache` has seen.
    fn records(&self, cache: &Cache) -> Result<Vec<Vec<Record>>, Error> {
        (self.chips.iter())
            .map(|tables| {
                let blocks: Vec<u32> = tables.sums.iter().map(|sum| sum.block).collect();
                let latest = cache.committed(&blocks)?;
                Ok((tables.sums.iter().zip(latest))
                    .map(|(sum, latest)| {
                        let latest = latest.unwrap_or(0);
                        Record {
                            read: latest,
                            written: if sum.reads { 1 - latest } else { 0 },
                        }
                    })
                    .collect())
            })
            .collect()
    }

    /// Writes what the launches read, among it the places of `records`, into `staging`, which holds the
    /// memory of a slot for each chip in turn. Returns the runs of bytes to copy, each with its chip.
    fn write<P: Phase<{ FLASH }>>(
        &self,
        staging: &mut [u8],
        records: &[Vec<Record>],
    ) -> Vec<(usize, Range<usize>)> {
        let bytes = staging.len() / Chips::SIZE;
        let spans: Vec<Vec<Range<usize>>> = (staging.par_chunks_mut(bytes))
            .zip(&self.chips)
            .zip(records)
            .map(|((staging, tables), records)| {
                let steps = tables.steps_of::<P>(records);
                let spans = (tables.arrays().into_iter().chain(&steps))
                    .flat_map(|array| array.live.iter().map(move |live| (array, live)))
                    .filter(|(_, live)| !live.is_empty())
                    .map(|(array, live)| {
                        let words = &array.words[live.clone()];
                        let span =
                            (array.start + live.start) * WORD..(array.start + live.end) * WORD;
                        staging[span.clone()].copy_from_slice(bytemuck::cast_slice(words));
                        span
                    });
                slabs(spans.collect())
            })
            .collect();
        (spans.into_iter().enumerate())
            .flat_map(|(chip, spans)| spans.into_iter().map(move |span| (chip, span)))
            .collect()
    }

    /// Makes the records that a submitted launch wrote the latest ones.
    fn commit(&self, records: &[Vec<Record>], cache: &Cache) -> Result<(), Error> {
        let (blocks, versions): (Vec<u32>, Vec<u8>) = (self.chips.iter().zip(records))
            .flat_map(|(tables, records)| tables.sums.iter().zip(records))
            .filter(|(sum, _)| sum.writes)
            .map(|(sum, record)| (sum.block, record.written))
            .unzip();
        cache.commit(&blocks, &versions)
    }
}

impl Drop for Plan {
    /// Leaves the tables to a later call.
    fn drop(&mut self) {
        let mut spare = SPARE.lock().unwrap_or_else(PoisonError::into_inner);
        let alike = (spare.iter()).filter(|tables| tables[0].rows() == self.chips[0].rows());
        if alike.count() < SPARES {
            spare.push(std::mem::take(&mut self.chips));
        }
    }
}

/// Which of the two records of a block a launch reads, and which it writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Record {
    read: u8,
    written: u8,
}

/// The rows that each chip's head loads, as byte offsets, and the place among the published tokens
/// of each one that the call returns. `firsts` are the requests' first rows on their chips.
fn picks<P: Served>(
    requests: &[Request<'_>],
    firsts: &[usize],
) -> Result<(Vec<Vec<usize>>, Vec<usize>), Error> {
    const HIDDEN: usize = FLASH.hidden;
    // A decode head picks among the gathered FP8 rows of its switch, a prefill one among the
    // chip's own BF16 streams.
    let gathered = P::PICKED_ROWS > P::HEAD_ROWS;
    let mut picks = vec![Vec::new(); Chips::SIZE];
    let mut kept = Vec::new();
    for (request, first) in requests.iter().zip(firsts) {
        let switch = request.chip / SWITCH * SWITCH;
        for row in request.keep.clone() {
            let slot = picks[request.chip].len();
            if slot == P::PICKED_ROWS {
                return Err(Error::invalid(
                    "a chip returns more rows than its head picks",
                ));
            }
            let (row, own) = (first + row, request.chip - switch);
            let place = match gathered {
                true => {
                    let offset = (own * P::ROWS + row) * HIDDEN;
                    for picks in &mut picks[switch..switch + SWITCH] {
                        picks.push(offset);
                    }
                    slot
                }
                false => {
                    picks[request.chip].push(row * FLASH.streams * HIDDEN * size_of::<bf16>());
                    own * P::HEAD_ROWS + slot
                }
            };
            kept.push(switch * picked_rows::<P>() + place);
        }
    }
    Ok((picks, kept))
}

impl Tables {
    /// Names the rows `picks` that the head loads, and leaves every token to a copy unless
    /// [`Self::pick`] takes it.
    fn feed(&mut self, enabled: bool, picks: &[usize]) {
        for array in [
            &mut self.head_rows,
            &mut self.tokens,
            &mut self.feed_offsets,
            &mut self.feed_mask,
            &mut self.feed_enabled,
            &mut self.draw_enabled,
        ] {
            array.clear(vec![0..array.words.len()]);
        }
        for (at, &offset) in picks.iter().enumerate() {
            self.head_rows.put(at, offset);
        }
        self.feed_enabled.put(0, enabled.into());
        // A call that draws nothing copies none of these.
        for array in [
            &mut self.inverse_temperature,
            &mut self.top_p,
            &mut self.top_k,
            &mut self.uniform,
        ] {
            array.words.fill(0);
            array.live.clear();
        }
    }

    /// Row `row` of those that the chip draws for draws by `draw`, or takes its best token.
    fn draw(&mut self, row: usize, draw: Option<Drawn>) {
        let Some(draw) = draw else { return };
        (self.inverse_temperature).floats(row..row + 1, draw.inverse_temperature);
        self.top_p.floats(row..row + 1, draw.top_p);
        self.top_k.put(row, draw.top_k);
        self.uniform.floats(row..row + 1, draw.uniform);
    }

    /// Enables the draws, and gives every row without one the parameters of a sound one that its
    /// inverse temperature of zero ignores.
    fn close_draws(&mut self) {
        self.draw_enabled.put(0, 1);
        for row in 0..self.top_k.words.len() {
            if self.top_k.words[row] == 0 {
                self.top_k.put(row, 1);
            }
        }
        for array in [
            &mut self.inverse_temperature,
            &mut self.top_p,
            &mut self.top_k,
            &mut self.uniform,
        ] {
            array.live = vec![0..array.words.len()];
        }
    }

    /// Row `row` takes token `token` of the call out of those fed.
    fn pick(&mut self, row: usize, token: usize) {
        self.feed_offsets.put(row, token / LANES * LANES * WORD);
        self.feed_mask.words[row * LANES + token % LANES] = u32::MAX;
    }
}

/// A phase whose calls the decoder serves.
pub(crate) trait Served: Phase<{ FLASH }> {
    /// Whether a launch picks its leading tokens out of the call's itself.
    const FEEDS: bool;

    fn starts(memory: &mut Zeroed<'_>) -> Result<Self::Starts, Error>;

    fn partials<Held: M + 'static, Peer: M + 'static>(
        memory: &mut Zeroed<'_>,
    ) -> Result<Self::Partials<Held, Peer>, Error>;

    /// The views of `tables` in `memory`.
    fn terms(tables: &Tables, memory: &HbmBuffer) -> Result<Self::Terms, Error>;

    /// What the first launch takes as its rows' tokens.
    type Fed<'a>: DeviceSend;

    fn fed(tokens: &mut Tokens<Self>) -> Self::Fed<'_>
    where
        Self: Sized;
}

impl Served for Decode {
    const FEEDS: bool = true;

    fn starts(memory: &mut Zeroed<'_>) -> Result<Self::Starts, Error> {
        Ok([memory.own()?, memory.own()?])
    }

    fn partials<Held: M + 'static, Peer: M + 'static>(
        memory: &mut Zeroed<'_>,
    ) -> Result<Self::Partials<Held, Peer>, Error> {
        memory.shared()
    }

    fn terms(tables: &Tables, memory: &HbmBuffer) -> Result<Self::Terms, Error> {
        let Terms::Pooled {
            entry_gates,
            entry_values,
            key_gates,
            key_values,
        } = &tables.terms
        else {
            unreachable!("a decode launch pools its terms")
        };
        Ok(kernel::PooledTerms {
            entry_gates: entry_gates.of(memory)?,
            entry_values: entry_values.of(memory)?,
            key_gates: key_gates.of(memory)?,
            key_values: key_values.of(memory)?,
        })
    }

    type Fed<'a> = kernel::Fed<'a, { FLASH }, Self>;

    fn fed(tokens: &mut Tokens<Self>) -> Self::Fed<'_> {
        kernel::Fed {
            tokens: &mut tokens.rows,
            picked: &tokens.fed,
            feed: &tokens.feed,
        }
    }
}

impl Served for Prefill {
    const FEEDS: bool = false;

    fn starts(memory: &mut Zeroed<'_>) -> Result<Self::Starts, Error> {
        memory.own()
    }

    fn partials<Held: M + 'static, Peer: M + 'static>(
        memory: &mut Zeroed<'_>,
    ) -> Result<Self::Partials<Held, Peer>, Error> {
        Ok((memory.shared()?, memory.shared()?))
    }

    fn terms(tables: &Tables, memory: &HbmBuffer) -> Result<Self::Terms, Error> {
        let Terms::Staged {
            kept_entries,
            kept_keys,
            previous,
            entries,
            keys,
            fresh,
        } = &tables.terms
        else {
            unreachable!("a prefill launch stages its terms")
        };
        let [.., live_kept, live_previous] = &tables.lengths;
        Ok(kernel::StagedTerms {
            kept_entries: kept_entries.of(memory)?,
            kept_keys: kept_keys.of(memory)?,
            previous: previous.of(memory)?,
            entries: entries.of(memory)?,
            keys: keys.of(memory)?,
            fresh: fresh.of(memory)?,
            live_kept: live_kept.of(memory)?,
            live_previous: live_previous.of(memory)?,
        })
    }

    type Fed<'a> = &'a kernel::Ids<kernel::Rows<{ FLASH }, Self>>;

    fn fed(tokens: &mut Tokens<Self>) -> Self::Fed<'_> {
        &tokens.rows
    }
}

impl Array {
    /// Its words in `memory`, where a slot lies, as a launch reads them.
    fn of<D: Scalar, E: M>(&self, memory: &HbmBuffer) -> Result<HbmTensor<D, Chips, E>, Error> {
        let end = self.start + self.words.len();
        Ok(alias(memory, self.start * WORD..end * WORD)?)
    }
}

impl Turns {
    fn of<R: AxisName, W: AxisName>(
        &self,
        memory: &HbmBuffer,
    ) -> Result<kernel::Rotation<R, W>, Error> {
        Ok(kernel::Rotation {
            cos: self.cos.of(memory)?,
            sin: self.sin.of(memory)?,
        })
    }
}

/// Allocates zeroed memory: a launch computes on places that no row filled, where stray bytes may
/// be NaN.
pub(crate) struct Zeroed<'a> {
    device: &'a mut Device,
    zeros: HostBuffer,
}

impl<'a> Zeroed<'a> {
    /// Bytes of a chip that one transfer clears.
    const CHUNK: usize = 64 << 20;

    fn new(device: &'a mut Device) -> Result<Self, Error> {
        Ok(Self {
            device,
            zeros: HostBuffer::zero(Chips::SIZE * Self::CHUNK)?,
        })
    }

    fn own<D: Scalar, C: M, E: M>(&mut self) -> Result<HbmTensor<D, C, E>, Error> {
        self.typed(HbmBuffer::alloc(
            self.device,
            D::size_in_bytes_from_length(E::SIZE),
        )?)
    }

    /// Memory that the other chips write too.
    fn shared<D: Scalar, C: M, E: M>(&mut self) -> Result<HbmTensor<D, C, E>, Error> {
        self.typed(HbmBuffer::alloc_shared(
            self.device,
            D::size_in_bytes_from_length(E::SIZE),
        )?)
    }

    fn typed<D: Scalar, C: M, E: M>(
        &mut self,
        buffer: HbmBuffer,
    ) -> Result<HbmTensor<D, C, E>, Error> {
        self.clear(&buffer)?;
        Ok(HbmTensor::try_from(buffer)?)
    }

    fn clear(&mut self, buffer: &HbmBuffer) -> Result<(), Error> {
        let mut chunks = (0..buffer.size())
            .step_by(Self::CHUNK)
            .map(|at| buffer.alias(at..buffer.size().min(at + Self::CHUNK)))
            .collect::<Result<Vec<_>, _>>()?;
        let pairs = (chunks.iter_mut())
            .map(|chunk| Ok((self.zeros.slice(..Chips::SIZE * chunk.size())?, chunk)))
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(block_on(self.device.pdma.to_hbm(pairs).submit())?)
    }

    fn mix<P: Served>(&mut self) -> Result<kernel::SiteMix<{ FLASH }, P>, Error> {
        Ok(kernel::SiteMix {
            logits: self.own()?,
            gather: self.own()?,
            spread: self.own()?,
        })
    }

    fn gated<R: AxisName, W: AxisName>(&mut self) -> Result<kernel::Gated<R, W>, Error> {
        Ok(kernel::Gated {
            gates: self.own()?,
            values: self.own()?,
        })
    }

    fn groups<P: Served>(&mut self) -> Result<kernel::ExpertGroups<{ FLASH }, P>, Error> {
        Ok(kernel::ExpertGroups {
            active: self.own()?,
            starts: P::starts(self)?,
            gather: self.own()?,
            scatter: self.own()?,
            rows: self.own()?,
            tiles: self.own()?,
            blocks: self.own()?,
        })
    }

    fn routes<P: Served>(&mut self) -> Result<kernel::Routes<{ FLASH }, P>, Error> {
        Ok(kernel::Routes {
            keys: self.shared()?,
            weights: self.shared()?,
            global_keys: self.shared()?,
            scatter: self.own()?,
            words: self.own()?,
        })
    }

    fn exchange<P: Served>(&mut self) -> Result<kernel::Exchange<{ FLASH }, P>, Error> {
        Ok(kernel::Exchange {
            local_x8: self.shared()?,
            global_x8: self.shared()?,
            weights: self.shared()?,
            received: P::partials(self)?,
        })
    }

    fn best<R: M + 'static>(&mut self) -> Result<kernel::Best<R>, Error> {
        Ok(kernel::Best {
            scores: self.shared()?,
            tokens: self.shared()?,
        })
    }

    fn tail<P: Served>(&mut self) -> Result<kernel::TailState<{ FLASH }, P>, Error> {
        Ok(kernel::TailState {
            gates: self.own()?,
            rows_bf16: self.own()?,
            rows_fp8: self.shared()?,
            half_fp8: self.shared()?,
            local: self.best()?,
            gathered: self.best()?,
            global: self.best()?,
            published: self.shared()?,
        })
    }

    /// The tables of every draw: the number of each candidate, and the bits of a word.
    fn draws(&mut self) -> Result<kernel::DrawTables, Error> {
        let numbers = (0..OFFERS).flat_map(|offer| [offer as u32; LANES]);
        let bits = (0..u32::BITS).rev().flat_map(|bit| [1u32 << bit; LANES]);
        Ok(kernel::DrawTables {
            numbers: self.filled(numbers.collect())?,
            bits: self.filled(bits.collect())?,
        })
    }

    /// Memory that holds `words` on every chip.
    fn filled<E: M>(&mut self, words: Vec<u32>) -> Result<HbmTensor<i32, Chips, E>, Error> {
        let mut buffer = HbmBuffer::alloc(self.device, words.len() * WORD)?;
        let host = HostBuffer::copy(bytemuck::cast_slice::<u32, u8>(&words.repeat(Chips::SIZE)))?;
        block_on(self.device.pdma.to_hbm([(&host, &mut buffer)]).submit())?;
        Ok(HbmTensor::try_from(buffer)?)
    }

    fn workspace<P: Served>(&mut self) -> Result<kernel::DrawWorkspace<{ FLASH }, P>, Error> {
        Ok(kernel::DrawWorkspace {
            offered_scores: self.shared()?,
            offered_tokens: self.shared()?,
            received_scores: self.shared()?,
            received_tokens: self.shared()?,
            own: self.shared()?,
            drawn: self.shared()?,
        })
    }

    fn state<P: Served>(&mut self) -> Result<kernel::State<{ FLASH }, P>, Error> {
        Ok(kernel::State {
            streams: self.own()?,
            streams_mid: self.own()?,
            attn_mix: self.mix()?,
            ffn_mix: self.mix()?,
            attn_act_bf16: self.own()?,
            act_bf16: self.own()?,
            act_fp8: self.own()?,
            q_lora_bf16: self.own()?,
            q_lora_fp8: self.own()?,
            kv_bf16: self.own()?,
            queries_fp8: self.own()?,
            attended_fp8: self.own()?,
            o_lora_fp8: self.own()?,
            attn_out_bf16: self.own()?,
            pooling: kernel::Pooling {
                coarse: self.gated()?,
                entry: self.gated()?,
                key: self.gated()?,
                index_query_fp8: self.own()?,
                index_weight: self.own()?,
                chosen: self.own()?,
            },
            gate_logits: self.own()?,
            groups: [self.groups()?, self.groups()?],
            routes: self.routes()?,
            shared_mid_fp8: self.own()?,
            shared_out_bf16: self.own()?,
            slots_fp8: self.own()?,
            ffn_out_bf16: self.own()?,
        })
    }
}

/// Clears the memory `whole` of a new cache, and gives the pages that stand for absent history gates
/// that weigh nothing. A `spec` that no phase lays out is left as it is.
pub(super) fn initialize(device: &mut Device, spec: &Spec, whole: &HbmBuffer) -> Result<(), Error> {
    if layout(spec, 0).is_err() {
        return Ok(());
    }
    Zeroed::new(device)?.clear(whole)?;
    let lane = whole.size() / FLASH.layers;
    let mut words = vec![0f32; (NO_SOURCE + PAGE) / WORD];
    words[..FLASH.head_dim].fill(LOWEST);
    for half in (NO_SOURCE..NO_SOURCE + 2 * SOURCE).step_by(SOURCE_HALF) {
        words[half / WORD..][..SOURCE_SIDE / WORD].fill(LOWEST);
    }
    let host = HostBuffer::copy(bytemuck::cast_slice::<f32, u8>(&words.repeat(Chips::SIZE)))?;
    let mut heads = (0..FLASH.layers)
        .map(|layer| whole.alias(layer * lane..layer * lane + NO_SOURCE + PAGE))
        .collect::<Result<Vec<_>, _>>()?;
    let pairs = heads.iter_mut().map(|head| (&host, head));
    Ok(block_on(device.pdma.to_hbm(pairs).submit())?)
}

/// The tokens of a launch's rows, and how it picks them out of the call's.
pub(crate) struct Tokens<P: Phase<{ FLASH }>> {
    rows: kernel::Ids<kernel::Rows<{ FLASH }, P>>,
    fed: kernel::Ids<kernel::HalfHeadRows<{ FLASH }, P>>,
    feed: kernel::Feed<{ FLASH }, P>,
}

/// The memory of one call's tables on the host and on the chips, and the views a launch takes.
struct Slot<P: Served> {
    staging: HostBuffer,
    memory: HbmBuffer,
    plan: kernel::Plan<{ FLASH }, P>,
    rope: kernel::Rope<{ FLASH }, P>,
    tokens: Tokens<P>,
    draws: Draws<P>,
}

/// Whether a launch draws, and how each row does.
struct Draws<P: Served> {
    enabled: kernel::Count,
    params: kernel::DrawParams<{ FLASH }, P>,
}

impl<P: Served> Slot<P> {
    fn new(zeroed: &mut Zeroed<'_>) -> Result<Self, Error> {
        let tables = &Tables::new::<P>();
        let arrays = tables.arrays().into_iter();
        let end = arrays
            .chain([&tables.step_read, &tables.step_write])
            .map(|array| (array.start + array.words.len()) * WORD)
            .max()
            .unwrap_or(0)
            .next_multiple_of(Arena::ALIGNMENT * WORD);
        let memory = HbmBuffer::alloc(zeroed.device, end)?;
        zeroed.clear(&memory)?;
        let of = &memory;
        let [
            rows,
            heads,
            chunks,
            waves,
            coarse_blocks,
            steps,
            closing,
            spans,
            closes,
            ..,
        ] = &tables.lengths;
        let plan = kernel::Plan {
            counts: kernel::Counts {
                rows: rows.of(of)?,
                head_rows: heads.of(of)?,
                index_chunks: chunks.of(of)?,
                waves: waves.of(of)?,
                coarse_blocks: coarse_blocks.of(of)?,
            },
            window_write: tables.window_write.of(of)?,
            window: tables.window.of(of)?,
            coarse: tables.coarse.of(of)?,
            coarse_shared: tables.coarse_shared.of(of)?,
            coarse_mask: tables.coarse_mask.of(of)?,
            fine_mask: tables.fine_mask.of(of)?,
            coarse_steps: kernel::CoarseSteps {
                rows: tables.step_rows.of(of)?,
                bias: tables.step_bias.of(of)?,
                accum_read: tables.step_read.of(of)?,
                accum_write: tables.step_write.of(of)?,
                entry_write: tables.step_entry.of(of)?,
                turn: tables.step_turn.of(of)?,
                live: steps.of(of)?,
                closing: closing.of(of)?,
            },
            coarse_spans: kernel::CoarseSpans {
                rows: tables.span_rows.of(of)?,
                bias: tables.span_bias.of(of)?,
                write: tables.span_write.of(of)?,
                live: spans.of(of)?,
            },
            fine_closes: kernel::FineCloses {
                entry_bias: tables.entry_bias.of(of)?,
                key_bias: tables.key_bias.of(of)?,
                source_write: tables.source_write.of(of)?,
                terms: P::terms(tables, of)?,
                entry_write: tables.entry_write.of(of)?,
                key_write: tables.key_write.of(of)?,
                entry_turn: tables.entry_turn.of(of)?,
                key_turn: tables.key_turn.of(of)?,
                live: closes.of(of)?,
            },
            index: kernel::IndexPages {
                keys: tables.keys.of(of)?,
                keys_shared: tables.keys_shared.of(of)?,
                entries: tables.entries.of(of)?,
                entry_chunks: tables.entry_chunks.of(of)?,
            },
            head_rows: tables.head_rows.of(of)?,
        };
        let [window, window_back, pooled, pooled_back, index] = &tables.turns;
        let rope = kernel::Rope {
            window: window.of(of)?,
            window_back: window_back.of(of)?,
            pooled: pooled.of(of)?,
            pooled_back: pooled_back.of(of)?,
            index: index.of(of)?,
        };
        let tokens = Tokens {
            rows: tables.tokens.of(of)?,
            fed: tables.fed.of(of)?,
            feed: kernel::Feed {
                enabled: tables.feed_enabled.of(of)?,
                offsets: tables.feed_offsets.of(of)?,
                mask: tables.feed_mask.of(of)?,
            },
        };
        let draws = Draws {
            enabled: tables.draw_enabled.of(of)?,
            params: kernel::DrawParams {
                inverse_temperature: tables.inverse_temperature.of(of)?,
                top_p: tables.top_p.of(of)?,
                top_k: tables.top_k.of(of)?,
                uniform: tables.uniform.of(of)?,
            },
        };
        Ok(Self {
            staging: HostBuffer::zero(Chips::SIZE * end)?,
            memory,
            plan,
            rope,
            tokens,
            draws,
        })
    }

    /// Starts the copies of what a launch of `plan` reads: the tables, which name `records`, then
    /// the call's tokens `ids`.
    fn fill(
        &mut self,
        device: &mut Device,
        plan: &Plan,
        records: &[Vec<Record>],
        ids: &HbmBuffer,
    ) -> Result<(), Error> {
        let bytes = self.memory.size();
        // The staging memory waits here for the copy of an earlier call.
        let spans = plan.write::<P>(&mut self.staging, records);
        let mut targets = (spans.iter())
            .map(|(_, span)| self.memory.alias(span.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        let pairs = (spans.iter().zip(&mut targets))
            .map(|((chip, span), target)| {
                let start = chip * bytes;
                let host = self.staging.slice(start + span.start..start + span.end)?;
                Ok((host, target.slice_mut(*chip, ..)?))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        // A copy that fails after its submission also fails the launch that waits for it.
        accepted(Box::pin(device.pdma.to_hbm(pairs).submit())).map(drop)?;

        // ponytail: a copy for each request past the fed tokens, about 2 us of the caller's time; a
        // gather on the chips would take them at once.
        let tables = &plan.chips[0];
        let row = |array: &Array, rows: Range<usize>| {
            (self.memory).alias((array.start + rows.start) * WORD..(array.start + rows.end) * WORD)
        };
        let fed = match P::FEEDS {
            true => picked_rows::<P>().min(ids.size() / WORD),
            false => 0,
        };
        let mut targets = (plan.copies.iter())
            .map(|(_, tokens, first)| row(&tables.tokens, *first..first + tokens.len()))
            .collect::<Result<Vec<_>, _>>()?;
        let copies = (plan.copies.iter().zip(&mut targets))
            .map(|((chip, tokens, _), target)| {
                let source = ids.slice(*chip, tokens.start * WORD..tokens.end * WORD)?;
                Ok((source, target.slice_mut(*chip, ..)?))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let mut leading = row(&tables.fed, 0..fed)?;
        if fed > 0 {
            let pair = (ids.slice(.., ..fed * WORD)?, leading.slice_mut(.., ..)?);
            accepted(Box::pin(device.pdma.copy([pair]).submit())).map(drop)?;
        }
        copy_batches(device, copies, PIECES)
    }
}

impl Tables {
    /// The offsets of the running sums that each step reads and writes.
    fn steps_of<P: Phase<{ FLASH }>>(&self, records: &[Record]) -> [Array; 2] {
        let (mut read, mut write) = (self.step_read.clone(), self.step_write.clone());
        for (sum, record) in self.sums.iter().zip(records) {
            let page = Place::of::<P>(sum.block).1.page() * PAGE;
            if sum.reads {
                read.put(sum.step, page + usize::from(record.read) * ACCUMULATOR);
            }
            if sum.writes {
                write.put(sum.step, page + usize::from(record.written) * ACCUMULATOR);
            }
        }
        [read, write]
    }
}

/// The runs of bytes that transfers of `spans` take, those less than [`GAP`] bytes apart together.
fn slabs(mut spans: Vec<Range<usize>>) -> Vec<Range<usize>> {
    /// Bytes that move in the time that one more transfer takes to submit.
    const GAP: usize = 64 << 10;
    spans.sort_unstable_by_key(|span| span.start);
    let mut slabs: Vec<Range<usize>> = Vec::new();
    for span in spans {
        match slabs.last_mut() {
            Some(slab) if span.start < slab.end + GAP => slab.end = slab.end.max(span.end),
            _ => slabs.push(span),
        }
    }
    slabs
}

/// Submits the copies `pairs`, which are apart from each other, `batch` at a time.
fn copy_batches(
    device: &mut Device,
    pairs: Vec<(HbmBufferSlice<'_>, HbmBufferSliceMut<'_>)>,
    batch: usize,
) -> Result<(), Error> {
    let mut pairs = pairs.into_iter().peekable();
    while pairs.peek().is_some() {
        let batch: Vec<_> = pairs.by_ref().take(batch).collect();
        accepted(Box::pin(device.pdma.copy(batch).submit())).map(drop)?;
    }
    Ok(())
}

/// A call whose copies into a slot are under way.
struct Prepared {
    slot: usize,
    plan: Arc<Plan>,
    records: Vec<Vec<Record>>,
    /// Its tokens, owned so that no other tensor takes their address meanwhile.
    ids: HbmBuffer,
}

/// What the launches of a decoder write beside the cache.
pub(crate) struct Runtime<P: Served> {
    /// Two, so that one call is prepared while another runs.
    slots: [Slot<P>; 2],
    /// The slot that the next call takes.
    next: usize,
    prepared: Option<Prepared>,
    state: kernel::State<{ FLASH }, P>,
    /// Of the routed launch. Launches that run at once share no memory that peers write.
    routes: kernel::Routes<{ FLASH }, P>,
    exchanges: [kernel::Exchange<{ FLASH }, P>; 2],
    tail: kernel::TailState<{ FLASH }, P>,
    draws: kernel::DrawTables,
    workspace: kernel::DrawWorkspace<{ FLASH }, P>,
    /// The memory of the tail's published tokens.
    published: HbmBuffer,
}

impl<P: Served> Runtime<P> {
    fn new(device: &mut Device) -> Result<Self, Error> {
        let zeroed = &mut Zeroed::new(device)?;
        let mut tail = zeroed.tail()?;
        let published = tail.published.into_buffer();
        tail.published = alias(&published, ..)?;
        Ok(Self {
            slots: [Slot::new(zeroed)?, Slot::new(zeroed)?],
            next: 0,
            prepared: None,
            state: zeroed.state()?,
            routes: zeroed.routes()?,
            exchanges: [zeroed.exchange()?, zeroed.exchange()?],
            tail,
            draws: zeroed.draws()?,
            workspace: zeroed.workspace()?,
            published,
        })
    }

    fn prepare(
        &mut self,
        device: &mut Device,
        ids: &HbmBuffer,
        plan: &Arc<Plan>,
        cache: &Cache,
    ) -> Result<(), Error> {
        let records = plan.records(cache)?;
        self.prepared = None;
        self.slots[self.next].fill(device, plan, &records, ids)?;
        self.prepared = Some(Prepared {
            slot: self.next,
            plan: Arc::clone(plan),
            records,
            ids: ids.alias(..)?,
        });
        Ok(())
    }

    /// Resolves once the launches and copies ended that a launch submitted next would conflict
    /// with or block on.
    fn settled(&self) -> impl Future<Output = Result<(), Error>> + Send + use<P> {
        let [hash, routed] = &self.exchanges;
        let launches = [hash.global_x8.ready(), routed.global_x8.ready()];
        let tail = self.published.ready();
        let copies = self.slots.each_ref().map(|slot| slot.memory.ready());
        async move {
            for launch in launches {
                launch.await?;
            }
            tail.await?;
            for copy in copies {
                copy.await?;
            }
            Ok(())
        }
    }

    /// Runs the part of a call that `plan` lays out, and writes the tokens it returns to `output`.
    fn forward<K: Steps<P>>(
        &mut self,
        device: &mut Device,
        model: &K,
        ids: &HbmBuffer,
        plan: &Arc<Plan>,
        cache: &Cache,
        output: &HbmBuffer,
    ) -> Result<(), Error> {
        let records = plan.records(cache)?;
        let ready = self.prepared.as_ref().is_some_and(|prepared| {
            Arc::ptr_eq(&prepared.plan, plan)
                && prepared.records == records
                && (prepared.ids.addr(), prepared.ids.size()) == (ids.addr(), ids.size())
        });
        if !ready {
            self.prepare(device, ids, plan, cache)?;
        }
        block_on(self.settled())?;
        let Some(Prepared { slot, .. }) = self.prepared.take() else {
            unreachable!("the call was prepared above")
        };
        self.next = 1 - slot;
        let Slot {
            plan: tables,
            rope,
            tokens,
            draws,
            ..
        } = &mut self.slots[slot];
        let mut pool = pool::<P>(cache, &plan.holds)?;
        let [first, second] = &mut self.exchanges;
        let launch = kernel::Launch {
            pool: &mut pool,
            state: &mut self.state,
            exchange: first,
            rope,
            plan: tables,
        };
        let tokens = P::fed(tokens);
        submit(device, model, kernel::HashStep { launch, tokens }, &mut ())?;
        std::mem::swap(&mut self.state.routes, &mut self.routes);
        let launch = kernel::Launch {
            pool: &mut pool,
            state: &mut self.state,
            exchange: second,
            rope,
            plan: tables,
        };
        let routed = submit(device, model, kernel::RoutedStep { launch }, &mut ());
        std::mem::swap(&mut self.state.routes, &mut self.routes);
        routed?;
        plan.commit(&records, cache)?;

        if plan.kept.is_empty() {
            return Ok(());
        }
        let step = kernel::TailStep {
            streams: &self.state.streams,
            state: &mut self.tail,
            plan: tables,
            draw: kernel::Draw {
                enabled: &draws.enabled,
                params: &draws.params,
                tables: &self.draws,
                workspace: &mut self.workspace,
            },
        };
        submit(device, model, step, &mut ())?;
        // ponytail: a copy for each run of neighbors on every chip, so calls that alternate between
        // the halves take many; gather them on the chips, or order the calls' sequences by half.
        let mut at = 0;
        let mut runs = (plan.kept.chunk_by(|left, right| left + 1 == *right))
            .map(|run| {
                let into = at * WORD..(at + run.len()) * WORD;
                at += run.len();
                let from = run[0] * WORD..(run[0] + run.len()) * WORD;
                Ok((self.published.alias(from)?, output.alias(into)?))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let runs = (runs.iter_mut()).map(|(from, into)| ((&*from).into(), into.into()));
        copy_batches(device, runs.collect(), PIECES / Chips::SIZE)
    }
}

impl<P: Served> Constants for Mutex<Runtime<P>>
where
    Runtime<P>: Send,
{
    fn place(device: &mut Device) -> Result<Self, Error> {
        Runtime::new(device).map(Self::new)
    }
}

/// A model that runs the three steps of phase `P`.
pub(crate) trait Steps<P: Served>:
    DeviceSend
    + for<'a> Module<kernel::HashStep<'a, { FLASH }, P, P::Fed<'a>>, Output = ()>
    + for<'a> Module<kernel::RoutedStep<'a, { FLASH }, P>, Output = ()>
    + for<'a> Module<kernel::TailStep<'a, { FLASH }, P>, Output = ()>
{
}

impl<P: Served, K> Steps<P> for K where
    K: DeviceSend
        + for<'a> Module<kernel::HashStep<'a, { FLASH }, P, P::Fed<'a>>, Output = ()>
        + for<'a> Module<kernel::RoutedStep<'a, { FLASH }, P>, Output = ()>
        + for<'a> Module<kernel::TailStep<'a, { FLASH }, P>, Output = ()>
{
}

/// How the parts of a call are laid out, in the order they run.
fn plans(metadata: &Metadata) -> impl Iterator<Item = &Arc<Plan>> {
    (metadata.batches.iter()).map(|batch| {
        (batch.plan.as_ref()).unwrap_or_else(|| unreachable!("a root reads the metadata it packed"))
    })
}

fn held_cache<'a>(caches: &'a [&mut Cache]) -> &'a Cache {
    let [cache] = caches else {
        unreachable!("a packed call holds the one cache its limits list");
    };
    cache
}

/// The views of the memory of `cache`: from the first layer on, and by the pairs of layers that
/// share a fine pool, which start at the second. A launch on them holds the pages of `holds` alone,
/// so a copy of others runs beside it.
fn pool<P: Served>(cache: &Cache, holds: &[Holds]) -> Result<kernel::Pool<{ FLASH }, P>, Error> {
    let whole = (cache.whole()).unwrap_or_else(|| unreachable!("a partitioned cache is one"));
    // SAFETY: each block is of one role, which a launch reaches through one view. What views share
    // are the head and blank pages, which are only read, and the spare ones, which nothing reads.
    unsafe { whole.partition() };
    let [layers, pairs] =
        [0, 1].map(|first| -> Vec<_> { holds.iter().map(|holds| holds.runs(first)).collect() });
    Ok(kernel::Pool {
        lanes: held_view::<P, _, _>(whole, 0, &layers)?,
        pairs: held_view::<P, _, _>(whole, 1, &pairs)?,
        pair_keys: held_view::<P, _, _>(whole, 1, &pairs)?,
        sources: held_view::<P, _, _>(whole, 1, &pairs)?,
        accums: held_view::<P, _, _>(whole, 0, &layers)?,
    })
}

/// The memory `whole` from lane `first` on, of which a launch holds on each chip the runs of pages
/// that it may write, then those that it only reads.
fn held_view<P: Served, D: Scalar, E: M>(
    whole: &HbmBuffer,
    first: usize,
    chips: &[&[Vec<Range<usize>>; 2]],
) -> Result<HbmTensor<D, Chips, E>, Error> {
    let mut view = whole.alias(first * P::PAGES * PAGE..)?;
    let chips: Vec<_> = (chips.iter())
        .map(|[written, read]| ((written.as_slice(), &[][..]), (read.as_slice(), &[][..])))
        .collect();
    // SAFETY: `Holds` has the page of every offset that a launch's tables name, and no launch
    // writes a page that it has as read.
    unsafe { view.limit_launch_chips(PAGE, Holds::LANES * P::PAGES, &chips) }?;
    Ok(HbmTensor::try_from(view)?)
}

fn lock<P: Served>(runtime: &Mutex<Runtime<P>>) -> MutexGuard<'_, Runtime<P>> {
    runtime.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Starts the copies of the first part of a call: the call before it holds the other slot.
pub(crate) fn prepare<P: Served>(
    runtime: &Mutex<Runtime<P>>,
    device: &mut Device,
    ids: &HbmBuffer,
    metadata: &Metadata,
    caches: &[&mut Cache],
) -> Result<(), Error> {
    plans(metadata).next().map_or(Ok(()), |plan| {
        lock(runtime).prepare(device, ids, plan, held_cache(caches))
    })
}

/// Resolves once the launches ended that the next call would wait for.
pub(crate) fn settle<P: Served>(
    runtime: &Mutex<Runtime<P>>,
) -> impl Future<Output = Result<(), Error>> + Send + use<P> {
    lock(runtime).settled()
}

/// Runs the parts of a call in turn and returns the tokens of its kept rows.
pub(crate) fn forward<K: Steps<P>, P: Served>(
    model: &K,
    runtime: &Mutex<Runtime<P>>,
    device: &mut Device,
    ids: &HbmBuffer,
    metadata: &Metadata,
    caches: &[&mut Cache],
) -> Result<Tensor, Error> {
    let kept = plans(metadata).map(|plan| plan.kept.len()).sum();
    let output = Tensor::<device::Dram>::empty(device, vec![kept], Dtype::I32)?;
    let mut at = 0;
    for plan in plans(metadata) {
        let own = at * WORD..(at + plan.kept.len()) * WORD;
        at += plan.kept.len();
        let own = output.buffer().alias(own)?;
        lock(runtime).forward(device, model, ids, plan, held_cache(caches), &own)?;
    }
    Ok(output)
}

pub(crate) fn limits<P: Served>(_: bool) -> Limits {
    Limits {
        window: CONTEXT,
        rows: Chips::SIZE * P::ROWS,
        prompt_slots: None,
        waves: None,
        cache: vec![spec::<P>()],
        adapters: None,
        samples: true,
    }
}

/// Lays out one part of a call, whose rows start at row `input` of the call's.
pub(crate) fn pack<P: Served>(
    part: &[Sequence],
    input: usize,
    _returned: usize,
    _batch_invariant: bool,
) -> Result<Vec<(Vec<Packing>, Batch)>, Error> {
    let batch = Batch {
        arrays: 0,
        rows: Vec::new(),
        kept: Vec::new(),
        adapters: Vec::new(),
        plan: Some(Arc::new(plan::<P>(part, input)?)),
    };
    Ok(vec![(Vec::new(), batch)])
}

/// The plan of `sequences`, whose rows follow one another from row `first` of the call's; refuses
/// those that a chip has no room for, and that write one place of the cache.
fn plan<P: Served>(sequences: &[Sequence], first: usize) -> Result<Plan, Error> {
    /// Sequences that one task reads: with fewer, it ends before another thread wakes.
    const SHARE: usize = 256;
    let starts: Vec<usize> = (sequences.iter())
        .scan(first, |end, sequence| {
            let start = *end;
            *end += sequence.len.get();
            Some(start)
        })
        .collect();
    let requests = (sequences.par_iter().zip(&starts))
        .with_min_len(SHARE)
        .map(|(sequence, &start)| Request::new::<P>(sequence, start))
        .collect::<Result<Vec<_>, Error>>()?;
    let written = requests.iter().flat_map(|request| {
        let blocks = &request.tables[Role::Window as usize];
        let size = Role::Window.block();
        (request.past..request.past + request.rows).map(move |at| (blocks[at / size], at % size))
    });
    if !distinct(written.collect()) {
        return Err(Error::invalid("two appended positions share a cache slot"));
    }
    let plan = Plan::new::<P>(&requests)?;
    let sums = plan.chips.iter().flat_map(|tables| &tables.sums);
    let summed = sums.filter(|sum| sum.writes).map(|sum| sum.block);
    if !distinct(summed.collect()) {
        return Err(Error::invalid("two sequences sum into one block"));
    }
    Ok(plan)
}

fn distinct<T: Ord>(mut items: Vec<T>) -> bool {
    items.sort_unstable();
    items.is_sorted_by(|left, right| left < right)
}

/// The rows of wave `wave` on each of `chips`.
fn wave_rows<'a>(
    chips: impl Iterator<Item = &'a [Row]> + Clone,
    wave: usize,
) -> impl Iterator<Item = &'a [Row]> + Clone {
    chips.map(move |rows| {
        let end = rows.len().min((wave + 1) * WAVE);
        &rows[end.min(wave * WAVE)..end]
    })
}

/// The kernel's `waves` count for the rows of each chip.
fn wave_bits<'a>(chips: impl Iterator<Item = &'a [Row]> + Clone) -> usize {
    (0..WAVES)
        .map(|wave| {
            let own = wave_rows(chips.clone(), wave);
            let shared = own.clone().all(|rows| {
                (rows.chunks(CLUSTER))
                    .all(|rows| rows.iter().all(|row| row.request == rows[0].request))
            });
            let reach = own.flatten().map(|row| history(row.position)).max();
            let past = |chunks| reach.unwrap_or(0) > chunks * QUADS * KEY_PAGES;
            usize::from(shared) << wave
                | usize::from(past(1)) << (WAVES + wave)
                | usize::from(past(2)) << (2 * WAVES + wave)
        })
        .sum()
}

/// The kernel's `coarse_blocks` count for the rows of each chip.
fn coarse_bits<'a>(chips: impl Iterator<Item = &'a [Row]> + Clone) -> usize {
    (0..WAVES)
        .map(|wave| {
            let entries = (wave_rows(chips.clone(), wave).flatten())
                .map(|row| coarse_history(row.position))
                .max();
            entries.unwrap_or(0).div_ceil(WAVE).saturating_sub(1) << (3 * wave)
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::decoder::metadata::partition;
    use crate::models::decoder::{Keep, Mask, Position};
    use std::collections::HashSet;
    use std::time::Instant;

    /// A decode chip has 22,530 pages, of which a table reaches those that hold blocks alone, and
    /// no two blocks of a page overlap.
    #[test]
    fn sizes_the_pool_of_a_chip() {
        let spec = spec::<Decode>();
        let Spec::Partitioned {
            pages,
            blocks,
            halves,
            chips,
            ..
        } = spec
        else {
            panic!("the cache is partitioned");
        };
        assert_eq!((pages, chips), (22_530, 8));
        assert_eq!((blocks, halves), (22_404 + 44_806, 44_806));
        for group in 0..Role::ALL.len() {
            let layout = layout(&spec, group).unwrap();
            let end = |block| {
                let parts = layout.locate(block).unwrap();
                parts.map(|(part, start)| start + part.bytes).max().unwrap()
            };
            assert!(end(blocks - halves - 1) <= (pages - RESERVED_PAGES) * PAGE);
            if let Some(packed) = &layout.packed {
                assert!(end(blocks - 1) <= (pages - RESERVED_PAGES) * PAGE);
                let mut taken: Vec<_> = (packed.slots.iter().flatten())
                    .map(|part| (part.lane, part.offset, part.offset + part.bytes))
                    .collect();
                taken.sort_unstable();
                let apart = |pair: &[(usize, usize, usize)]| {
                    pair[0].0 != pair[1].0 || pair[0].2 <= pair[1].1
                };
                assert!(taken.windows(2).all(apart));
            }
        }
    }

    /// A step reads each history block where a framework that moves blocks puts it.
    #[test]
    fn places_blocks_as_the_layout_does() {
        const LANE: usize = 22_530 * PAGE;
        let spec = spec::<Decode>();
        let own = held::<Decode>() as u32;
        for block in [1, 77, own, own + 1, own + 40] {
            let (chip, place) = Place::of::<Decode>(block);
            assert_eq!(chip, 0);
            let starts = |role: Role| -> Vec<(usize, usize)> {
                let layout = layout(&spec, role as usize).unwrap();
                let parts = layout.locate(block as usize).unwrap();
                parts.map(|(part, start)| (part.lane, start)).collect()
            };
            // The first fine pool is lanes 1 and 2, and the first coarse one lane 3.
            let fine = starts(Role::Fine);
            for byte in [place.fine(LANE), place.key(LANE)] {
                assert!(fine.contains(&(1 + byte / LANE, byte % LANE)), "{place:?}");
            }
            assert!(
                starts(Role::Coarse).contains(&(3, place.coarse())),
                "{place:?}"
            );
        }
    }

    /// Tables are refused unless they hold every block the rows reach, each where its role may lie,
    /// all on one chip.
    #[test]
    fn refuses_tables_that_lack_a_block() {
        let table = || -> Vec<Vec<u32>> {
            let blocks = |held: Range<u32>, base: u32| {
                (0..held.end)
                    .map(|at| if held.contains(&at) { base + at } else { 0 })
                    .collect()
            };
            // Row 260 attends from position 133 on, and the sources of block 64.
            vec![
                blocks(4..9, 1),
                blocks(0..3, 20),
                blocks(0..3, 30),
                blocks(0..2, 40),
                blocks(64..66, 100),
                blocks(2..3, 200),
            ]
        };
        let own = held::<Decode>() as u32;
        let run = own + 2 * (own - 1);
        assert_eq!(chip_of::<Decode>(&table(), 260..261).unwrap(), 0);
        for (role, at, block, served) in [
            (Role::Window, 4, 0, false),
            (Role::Fine, 0, 0, false),
            (Role::Coarse, 1, 0, false),
            (Role::Source, 64, 0, false),
            (Role::Accumulator, 2, 0, false),
            (Role::Fine, 0, own, true),
            (Role::Window, 4, own, false),
            (Role::Window, 4, run + 5, false),
            (Role::Window, 4, 8 * run, false),
        ] {
            let mut table = table();
            table[role as usize][at] = block;
            let served_now = chip_of::<Decode>(&table, 260..261).is_ok();
            assert_eq!(served_now, served, "{role:?} {at} {block}");
        }
    }

    /// A wave shares its pools where each cluster of every chip runs one sequence, and reads as far
    /// as the longest history of any chip.
    #[test]
    fn marks_what_the_waves_of_any_chip_read() {
        let rows = |request: usize, positions: Range<usize>| -> Vec<Row> {
            positions
                .map(|position| Row { request, position })
                .collect()
        };
        // 32 pages of 32 entries of 4 tokens fill the first chunk.
        let long = [rows(0, 0..128), rows(1, 4096..4097)].concat();
        let mixed = [rows(2, 5..6), rows(3, 5..6)].concat();
        let bits = |chips: &[&[Row]]| wave_bits(chips.iter().copied());
        assert_eq!(bits(&[&long]), 0xff);
        assert_eq!(bits(&[&rows(1, 4099..4100)]), 0x01ff);
        assert_eq!(bits(&[&long, &mixed]), 0xfe);
        assert_eq!(bits(&[&mixed, &rows(4, 8195..8196)]), 0x01_01fe);
    }

    /// Tables that hold the blocks which `rows` of a sequence reach, and no others, from block
    /// `first` of chip 0 on.
    fn reached(rows: Range<usize>, first: u32) -> Vec<Vec<u32>> {
        let mut next = first..;
        (Role::ALL.into_iter())
            .map(|role| {
                let (reached, end) = match role.window() {
                    Window::Sliding(width) => (rows.start.saturating_sub(width - 1), rows.end),
                    Window::Chunked(width) => (rows.start / width * width, rows.end),
                    _ => (0, rows.end),
                };
                let mut table = vec![0; reached / role.block()];
                table.extend(next.by_ref().take(end.div_ceil(role.block()) - table.len()));
                table
            })
            .collect()
    }

    /// A root that leaves the device gives back all that its launches wrote, so one that returns
    /// finds the same room.
    #[test]
    fn returns_the_memory_of_its_launches() {
        fn check<P: Served>() {
            let mut device = furiosa_opt_kernels::tests::open(Topology {
                chips: Chips::SIZE as u8,
                pes: 8,
            });
            let free = |device: &Device| device.memory().usage();
            let before = free(&device);
            let runtime = Runtime::<P>::new(&mut device).unwrap();
            let held = free(&device);
            assert_ne!(held, before);
            drop(runtime);
            assert_eq!(free(&device), before);
            let runtime = Runtime::<P>::new(&mut device).unwrap();
            assert_eq!(free(&device), held);
            drop(runtime);
        }
        check::<Decode>();
        check::<Prefill>();
    }

    /// A launch holds the page of every offset that its tables name, as written where it writes
    /// there, and the pages of no other block.
    #[test]
    fn holds_the_pages_that_a_launch_reaches_alone() {
        fn check<P: Served>() {
            let lane = P::PAGES * PAGE;
            let own = held::<P>() as u32;
            // A long history whose full blocks take halves of pages, a short one in whole pages,
            // and one on another chip.
            let mut long = reached(5_000..5_200, 1);
            for role in [Role::Fine, Role::Key, Role::Coarse] {
                for (at, block) in long[role as usize].iter_mut().enumerate() {
                    *block = own + 40 + at as u32;
                }
            }
            let short = reached(130..131, 9_000);
            let request = |chip, past, rows, start, tables| Request {
                chip,
                start,
                past,
                rows,
                keep: rows - 1..rows,
                draw: None,
                tables,
            };
            let requests = [
                request(0, 5_000, 200, 0, long.as_slice()),
                request(0, 130, 1, 200, short.as_slice()),
                request(3, 130, 1, 201, short.as_slice()),
            ];
            let plan = Plan::new::<P>(&requests).unwrap_or_else(|error| panic!("{error}"));
            let masks = |holds: &Holds| {
                holds.runs(0).each_ref().map(|runs| {
                    let mut held = vec![false; 2 * P::PAGES];
                    for run in runs {
                        held[run.clone()].fill(true);
                    }
                    held
                })
            };
            for (chip, (tables, holds)) in plan.chips.iter().zip(&plan.holds).enumerate() {
                let [holds_written, holds_read] = masks(holds);
                let staged = tables.steps_of::<P>(&vec![
                    Record {
                        read: 1,
                        written: 0
                    };
                    tables.sums.len()
                ]);
                let live = |array: &Array| -> Vec<usize> {
                    (array.live.iter().cloned().flatten())
                        .map(|at| array.words[at] as usize)
                        .collect()
                };
                let page = |byte: usize| byte / PAGE;
                // Offsets in the lane of a layer: of every one, or of those with a coarse pool.
                for (array, parities, written) in [
                    (&tables.window, &[0, 1][..], false),
                    (&tables.window_write, &[0, 1], true),
                    (&tables.coarse, &[1], false),
                    (&tables.coarse_shared, &[1], false),
                    (&tables.step_entry, &[1], true),
                    (&staged[0], &[1], false),
                    (&staged[1], &[1], true),
                ] {
                    for byte in live(array) {
                        for parity in parities {
                            let at = parity * P::PAGES + page(byte);
                            assert!(holds_written[at] || !written && holds_read[at], "{byte}");
                        }
                    }
                }
                // Offsets in two lanes, the first of an odd layer.
                let terms = match &tables.terms {
                    Terms::Pooled {
                        entry_gates,
                        entry_values,
                        key_gates,
                        key_values,
                    } => vec![entry_gates, entry_values, key_gates, key_values],
                    Terms::Staged { previous, .. } => vec![previous],
                };
                let reads = [
                    &tables.keys,
                    &tables.keys_shared,
                    &tables.entries,
                    &tables.entry_chunks,
                ];
                let writes = [&tables.source_write, &tables.entry_write, &tables.key_write];
                for (array, written) in (reads.into_iter().chain(terms))
                    .map(|array| (array, false))
                    .chain(writes.map(|array| (array, true)))
                {
                    for byte in live(array) {
                        let at = (1 - byte / lane) * P::PAGES + page(byte % lane);
                        assert!(holds_written[at] || !written && holds_read[at], "{byte}");
                    }
                }

                // What is written and what is only read lie apart, alike from either lane on.
                for first in [0, 1] {
                    let [written, read] = holds.runs(first);
                    let mut runs = [written.clone(), read.clone()].concat();
                    runs.sort_by_key(|run| run.start);
                    assert!(runs.windows(2).all(|pair| pair[0].end <= pair[1].start));
                    let turned = |at: usize| (at + first * P::PAGES) % (2 * P::PAGES);
                    let pages = written.iter().cloned().flatten().map(turned);
                    assert_eq!(
                        pages.count(),
                        holds_written.iter().filter(|&&held| held).count()
                    );
                }

                // Pages past those of the requests of this chip stay free.
                let mut named = HashSet::new();
                for request in requests.iter().filter(|request| request.chip == chip) {
                    let blocks = request.tables.iter().flatten().filter(|&&block| block != 0);
                    named.extend(blocks.map(|&block| Place::of::<P>(block).1.page()));
                }
                for block_page in HEAD_PAGES..P::PAGES - RESERVED_PAGES {
                    let held = (0..2).any(|lane| {
                        let at = lane * P::PAGES + block_page;
                        holds_written[at] || holds_read[at]
                    });
                    assert!(
                        !held || named.contains(&block_page),
                        "page {block_page} is idle"
                    );
                }
                let idle = (HEAD_PAGES..P::PAGES - RESERVED_PAGES).len() - named.len();
                assert!(idle > held::<P>() - 600);
            }
            // A full block of the history is read, and the one that the rows extend written.
            let [holds_written, holds_read] = masks(&plan.holds[0]);
            let full = Place::of::<P>(long[Role::Coarse as usize][0]).1.page();
            assert!(holds_read[P::PAGES + full] && !holds_written[P::PAGES + full]);
            let open = Place::of::<P>(long[Role::Window as usize][5_199 / 32])
                .1
                .page();
            assert!(holds_written[open] && holds_written[P::PAGES + open]);
        }
        check::<Decode>();
        check::<Prefill>();
    }

    /// A sampled sequence is served as a greedy one is, unless its choice names no distribution;
    /// one whose draw can only be the best token draws none.
    #[test]
    fn admits_greedy_and_sampled_sequences() {
        let sampling = Sampling {
            temperature: 0.5,
            top_k: 40,
            top_p: 0.9,
            uniform: 0.25,
        };
        let request = |sampling: Option<Sampling>| {
            let sequence = Sequence {
                len: 3.try_into().unwrap(),
                past: 0,
                cache: vec![Table::Partitioned(reached(0..3, 1).into())],
                position: Position::Sequential,
                mask: Mask::Causal,
                keep: Keep::Last,
                adapter: None,
                sampling,
            };
            Request::new::<Decode>(&sequence, 0).map(|request| request.draw)
        };
        assert_eq!(request(None).unwrap(), None);
        let drawn = Drawn {
            inverse_temperature: 2.0,
            top_k: 40,
            top_p: 0.9,
            uniform: 0.25,
        };
        assert_eq!(request(Some(sampling)).unwrap(), Some(drawn));
        for (top_k, kept) in [(0, 4096), (4096, 4096), (100_000, 4096)] {
            let drawn = request(Some(Sampling { top_k, ..sampling })).unwrap();
            assert_eq!(drawn.map(|drawn| drawn.top_k), Some(kept));
        }
        for best in [
            Sampling {
                temperature: 0.0,
                ..sampling
            },
            Sampling {
                top_k: 1,
                ..sampling
            },
        ] {
            assert_eq!(request(Some(best)).unwrap(), None);
        }
        for (temperature, top_p, uniform) in [
            (-1.0, 0.9, 0.0),
            (f32::NAN, 0.9, 0.0),
            (f32::INFINITY, 0.9, 0.0),
            (0.5, 0.0, 0.0),
            (0.5, 1.5, 0.0),
            (0.5, f32::NAN, 0.0),
            (0.5, 0.9, 1.0),
            (0.5, 0.9, -0.1),
        ] {
            let refused = request(Some(Sampling {
                temperature,
                top_p,
                uniform,
                ..sampling
            }));
            assert!(matches!(refused, Err(Error::InvalidInput(_))));
        }
    }

    /// The chip that draws a returned row holds its parameters, and a call that draws nothing
    /// copies none.
    #[test]
    fn packs_the_draw_of_each_returned_row() {
        fn check<P: Served>() {
            let draw = |uniform: f32| {
                Some(Drawn {
                    inverse_temperature: 2.0,
                    top_k: 40,
                    top_p: 0.9,
                    uniform,
                })
            };
            let tables = reached(0..100, 1);
            let plan = |draws: [Option<Drawn>; 3]| {
                let requests: Vec<Request<'_>> = ([(1, 0), (6, 100), (1, 200)].into_iter())
                    .zip(draws)
                    .map(|((chip, start), draw)| Request {
                        chip,
                        start,
                        past: 0,
                        rows: 100,
                        keep: 98..100,
                        draw,
                        tables: &tables,
                    })
                    .collect();
                Plan::new::<P>(&requests).unwrap_or_else(|error| panic!("{error}"))
            };
            let draws = [draw(0.25), None, draw(0.75)];
            let drawn = plan(draws);
            let float = |array: &Array, at: usize| f32::from_bits(array.words[at]);
            for (at, &place) in drawn.kept.iter().enumerate() {
                let (switch, row) = (place / picked_rows::<P>(), place % picked_rows::<P>());
                let tables = &drawn.chips[switch + row / P::HEAD_ROWS];
                let row = row % P::HEAD_ROWS;
                let temperature = float(&tables.inverse_temperature, row);
                match draws[at / 2] {
                    None => assert_eq!(temperature, 0.0),
                    Some(draw) => {
                        assert_eq!(temperature, 2.0);
                        assert_eq!(float(&tables.top_p, row), 0.9);
                        assert_eq!(tables.top_k.words[row], 40);
                        assert_eq!(float(&tables.uniform, row), draw.uniform);
                    }
                }
            }
            for tables in &drawn.chips {
                assert_eq!(tables.draw_enabled.words, [1]);
                assert!(tables.top_k.words.iter().all(|&top_k| top_k > 0));
                assert_eq!(tables.uniform.live, [0..P::HEAD_ROWS]);
            }
            let greedy = plan([None; 3]);
            for tables in &greedy.chips {
                assert_eq!(tables.draw_enabled.words, [0]);
                assert_eq!(tables.draw_enabled.live, [0..1]);
                assert!(tables.uniform.live.is_empty());
            }
        }
        check::<Decode>();
        check::<Prefill>();
    }

    /// A row reads every coarse entry and every page of index keys up to the end of the context,
    /// each where its block lies, and a launch loops over as many blocks and chunks as hold them.
    #[test]
    #[expect(
        clippy::needless_range_loop,
        reason = "the index also names the block, the chunk and the lane"
    )]
    fn plans_rows_up_to_the_end_of_the_context() {
        fn check<P: Served>(end: usize, rows: usize, paired: bool, blocks: usize, chunks: usize) {
            let long = reached(end - rows..end, 1);
            let short = reached(5..6, 20_000);
            let request = |past, rows, start, tables| Request {
                chip: 0,
                start,
                past,
                rows,
                keep: rows..rows,
                draw: None,
                tables,
            };
            let mut requests = vec![request(end - rows, rows, 0, long.as_slice())];
            // A second sequence in its cluster makes every row of the wave read by itself.
            if paired {
                requests.push(request(5, 1, rows, short.as_slice()));
            }
            let plan = Plan::new::<P>(&requests).unwrap_or_else(|error| panic!("{error}"));
            let tables = &plan.chips[0];
            let last = (rows - 1) / WAVE;
            assert_eq!(tables.counts.chunks, chunks);
            assert_eq!(tables.counts.coarse_blocks >> (3 * last), blocks - 1);
            assert_eq!(tables.counts.waves >> last & 1 == 0, paired);
            for kind in 1..=2 {
                let past = tables.counts.waves >> (kind * WAVES + last) & 1 == 1;
                assert_eq!(past, chunks > kind);
            }
            let (row, own) = (rows - 1, (rows - 1) % WAVE);
            for cell in 0..blocks * WAVE {
                let (block, at) = (cell / WAVE, cell % WAVE);
                let mask = ((last * REACH_BLOCKS + block + 1) * WAVE + own) * WAVE + at;
                let seen = cell < end / 128;
                assert_eq!(f32::from_bits(tables.coarse_mask.words[mask]) == 0.0, seen);
                let (array, place) = match paired {
                    true => (
                        &tables.coarse,
                        ((last * COARSE_BLOCKS + block) * WAVE + own) * WAVE,
                    ),
                    false => (
                        &tables.coarse_shared,
                        ((last * COARSE_BLOCKS + block) * 2 + own / CLUSTER) * WAVE,
                    ),
                };
                assert!(array.live.iter().any(|live| live.contains(&(place + at))));
                if seen {
                    let block = long[Role::Coarse as usize][cell];
                    let entry = Place::of::<P>(block).1.coarse();
                    assert_eq!(array.words[place + at] as usize, entry, "entry {cell}");
                }
            }
            for page in 0..end / 4 / PAGE_ENTRIES {
                let (chunk, quad, key) = (page / 32, page % QUADS, page / QUADS % KEY_PAGES);
                let block = long[Role::Key as usize][page];
                let byte = Place::of::<P>(block).1.key(P::PAGES * PAGE);
                let words = match paired {
                    true => {
                        let row = (last * INDEX_CHUNKS + chunk) * WAVE + row % WAVE;
                        &tables.keys.words[(row * QUADS + quad) * KEY_PAGES..]
                    }
                    false => {
                        let cluster = (last * INDEX_CHUNKS + chunk) * 2 + own / CLUSTER;
                        &tables.keys_shared.words[(cluster * QUADS + quad) * KEY_PAGES..]
                    }
                };
                assert_eq!(words[key] as usize, byte, "page {page}");
            }
        }
        for paired in [false, true] {
            check::<Decode>(16_384, 1, paired, 1, 4);
            check::<Decode>(16_512, 1, paired, 2, 5);
            check::<Decode>(32_768, 1, paired, 2, 8);
            check::<Decode>(131_072, 1, paired, 8, 32);
        }
        check::<Prefill>(32_768, 1024, false, 2, 8);
        check::<Prefill>(131_072, 1024, false, 8, 32);
        assert_eq!(limits::<Decode>(false).window, 131_072);
    }

    /// Every chip loops as often as the one with most rows, so a chip with fewer must write what
    /// it lacks to spare pages alone.
    #[test]
    fn spares_the_pool_where_a_chip_has_fewer_rows() {
        fn check<P: Phase<{ FLASH }>>() {
            let tables: Vec<Vec<u32>> = (Role::ALL.into_iter().enumerate())
                .map(|(role, kind)| {
                    let first = 1 + role as u32 * 100;
                    (first..).take(400usize.div_ceil(kind.block())).collect()
                })
                .collect();
            let request = |past, rows| Request {
                chip: 0,
                start: 0,
                past,
                rows,
                keep: rows..rows,
                draw: None,
                tables: &tables,
            };
            let requests = [request(0, 300), request(6, 1)];
            let rows = |of: usize| -> Vec<Row> {
                let Request { past, rows, .. } = requests[of];
                (past..past + rows)
                    .map(|position| Row {
                        request: of,
                        position,
                    })
                    .collect()
            };
            let (long, short) = (rows(0), rows(1));
            let counts = Counts {
                rows: long.len(),
                chunks: 1,
                ..Counts::default()
            };
            let stage = |rows| {
                let tables = Tables::new::<P>();
                Stage::<P>::new(&requests, rows, 0, counts, Rope::shared(), tables)
                    .unwrap_or_else(|error| panic!("{error}"))
            };
            let (long, short) = (stage(&long), stage(&short));
            let most = long.tables.counts.max(short.tables.counts);
            let own = short.tables.counts;
            let (long, short) = (long.finish(most), short.finish(most));
            for (array, other, live) in [
                (&short.window_write, &long.window_write, own.rows),
                (&short.step_entry, &long.step_entry, own.closing_steps),
                (&short.step_write, &long.step_write, 0),
                (&short.source_write, &long.source_write, own.kept),
                (&short.entry_write, &long.entry_write, own.closes),
                (&short.key_write, &long.key_write, own.closes),
            ] {
                assert_eq!(array.live, other.live);
                let spare = Stage::<P>::SPARE * PAGE..P::PAGES * PAGE;
                let written = &array.words[live..array.live[0].end];
                assert!(written.iter().all(|&byte| spare.contains(&(byte as usize))));
            }
        }
        check::<Decode>();
        check::<Prefill>();
    }

    /// A call reads the same words whether the tables it writes are new or hold those of another
    /// call, and the copies to the chips take every one.
    #[test]
    fn writes_every_word_over_those_of_other_calls() {
        /// Those of the other call hold rows from `other` on.
        fn check<P: Served>(other: usize) {
            let lone = reached(131_000..131_001, 1);
            let long = reached(other..other + P::ROWS - 1, 1);
            let short = reached(6..209, 1);
            let request = |chip, past, rows, tables, draw| Request {
                chip,
                start: 0,
                past,
                rows,
                keep: rows - 1..rows,
                draw,
                tables,
            };
            let plan = |requests: &[Request<'_>]| {
                Plan::new::<P>(requests).unwrap_or_else(|error| panic!("{error}"))
            };
            let draw = Some(Drawn {
                inverse_temperature: 2.0,
                top_k: 40,
                top_p: 0.9,
                uniform: 0.25,
            });
            // Waves of one sequence and of two, and chips of no row.
            let few = || {
                plan(&[
                    request(0, 6, 203, &short, None),
                    request(2, 131_000, 1, &lone, None),
                    request(2, 6, 203, &short, draw),
                ])
            };
            let full = |_| {
                let requests = (0..Chips::SIZE).flat_map(|chip| {
                    [
                        request(chip, other, P::ROWS - 1, &long, draw),
                        request(chip, 131_000, 1, &lone, None),
                    ]
                });
                plan(&requests.collect::<Vec<_>>())
            };
            SPARE.lock().unwrap().clear();
            let first = few();
            drop((0..SPARES).map(full).collect::<Vec<_>>());
            let again = few();
            let records: Vec<Vec<Record>> = (again.chips.iter())
                .map(|tables| {
                    let record = Record {
                        read: 1,
                        written: 0,
                    };
                    vec![record; tables.sums.len()]
                })
                .collect();
            let arrays = again.chips[0].arrays().into_iter();
            let end = arrays.map(|array| array.start + array.words.len()).max();
            let bytes = end.unwrap() * WORD;
            let mut staging = vec![0; Chips::SIZE * bytes];
            let spans = again.write::<P>(&mut staging, &records);
            for (chip, (first, again)) in first.chips.iter().zip(&again.chips).enumerate() {
                assert_eq!(first.counts, again.counts);
                for (at, (first, again)) in
                    first.arrays().into_iter().zip(again.arrays()).enumerate()
                {
                    assert_eq!(first.live, again.live, "array {at}");
                    for live in again.live.iter().filter(|live| !live.is_empty()) {
                        let words = &again.words[live.clone()];
                        assert!(first.words[live.clone()] == *words, "array {at} {live:?}");
                        let (start, end) = (again.start + live.start, again.start + live.end);
                        let copied = &staging[chip * bytes..][start * WORD..end * WORD];
                        assert!(copied == bytemuck::cast_slice::<u32, u8>(words));
                        assert!(spans.iter().any(|(on, span)| {
                            *on == chip && span.start <= start * WORD && end * WORD <= span.end
                        }));
                    }
                }
            }
        }
        for other in [0, 20_000] {
            check::<Decode>(other);
            check::<Prefill>(other);
        }
    }

    /// Prints how long the host takes to part and plan a full call, and to write what its launches
    /// read.
    #[test]
    #[ignore = "a benchmark"]
    fn times_the_host_work_of_a_full_call() {
        fn time<P: Served>(count: usize, past: usize, rows: usize) {
            const CALLS: usize = 21;
            let own = held::<P>() as u32;
            let run = own + 2 * (own - 1);
            // Three histories a chip, each row of which writes blocks of its own.
            let sequences: Vec<Sequence> = (0..count as u32)
                .map(|at| {
                    let (chip, nth) = (at % 8, at / 8);
                    let mut tables = reached(past..past + rows, 1 + nth % 3 * 1_500);
                    for ((role, kind), table) in (0..).zip(Role::ALL).zip(&mut tables) {
                        let last = table.len() - 1;
                        for (at, block) in table.iter_mut().enumerate() {
                            if *block == 0 {
                                continue;
                            }
                            let base = chip * run + if kind.halves() { own } else { 0 };
                            *block = match at == last {
                                true => chip * run + 5_000 + 6 * nth + role,
                                false => base + *block,
                            };
                        }
                    }
                    // A framework gives the three records of a history one block.
                    for role in [Role::Key, Role::Coarse] {
                        tables[role as usize] = tables[Role::Fine as usize].clone();
                    }
                    Sequence {
                        len: rows.try_into().unwrap(),
                        past,
                        cache: vec![Table::Partitioned(tables.into())],
                        position: Position::Sequential,
                        mask: Mask::Causal,
                        keep: Keep::Last,
                        adapter: None,
                        sampling: None,
                    }
                })
                .collect();
            let tables = Tables::new::<P>();
            let ends = (tables.arrays().into_iter()).map(|array| array.start + array.words.len());
            let mut staging = vec![0; Chips::SIZE * ends.max().unwrap() * WORD];
            let Spec::Partitioned {
                blocks,
                chips,
                roles,
                ..
            } = spec::<P>()
            else {
                unreachable!("the cache is partitioned");
            };
            let (mut times, mut runs) = (Vec::new(), 0);
            for _ in 0..CALLS {
                let start = Instant::now();
                let parts = partition(&sequences, P::ROWS, (blocks, chips), &roles).unwrap();
                let parted = start.elapsed();
                assert_eq!(parts.len(), 1);
                let plan = plan::<P>(&parts[0], 0).unwrap_or_else(|error| panic!("{error}"));
                let planned = start.elapsed();
                let record = Record {
                    read: 1,
                    written: 0,
                };
                let records: Vec<_> = (plan.chips.iter())
                    .map(|tables| vec![record; tables.sums.len()])
                    .collect();
                let start = Instant::now();
                let spans = plan.write::<P>(&mut staging, &records).len();
                times.push([parted, planned, start.elapsed()]);
                runs = spans;
            }
            let first = times[0][1];
            let [parted, planned, written] = [0, 1, 2].map(|stage| {
                times.sort_unstable_by_key(|time| time[stage]);
                times[CALLS / 2][stage]
            });
            println!(
                "{count} x {rows} after {past}: part {parted:?}, part and plan {planned:?} (first \
                 {first:?}), write {written:?} in {runs} runs"
            );
        }
        time::<Decode>(4_096, 4_096, 1);
        time::<Decode>(4_096, 14_336, 1);
        time::<Decode>(1, 128, 1);
        time::<Prefill>(8, 5_120, 1_024);
        time::<Prefill>(8, 15_360, 1_024);
    }

    /// A returned token lies where the half of the chips that ran its row publishes it, in the order
    /// of the calls' sequences, and every row takes the token of its place in the input.
    #[test]
    fn follows_the_tokens_of_each_row() {
        fn plan<P: Served>(rows: [usize; 3]) -> Plan {
            let tables: Vec<Vec<u32>> = (Role::ALL.into_iter().enumerate())
                .map(|(role, kind)| {
                    let first = 1 + role as u32 * 100;
                    (first..).take(600usize.div_ceil(kind.block())).collect()
                })
                .collect();
            let mut start = 0;
            let requests: Vec<Request<'_>> = ([0, 5, 1].into_iter().zip(rows))
                .map(|(chip, rows)| {
                    start += rows;
                    Request {
                        chip,
                        start: start - rows,
                        past: 0,
                        rows,
                        keep: rows - 1..rows,
                        draw: None,
                        tables: &tables,
                    }
                })
                .collect();
            Plan::new::<P>(&requests).unwrap_or_else(|error| panic!("{error}"))
        }
        let decode = plan::<Decode>([3, 2, 1]);
        assert_eq!(decode.kept, [0, 4 * 2048, 1]);
        assert!(decode.copies.is_empty());
        let taken = |chip: usize, row: usize| {
            let tables = &decode.chips[chip];
            let lanes = &tables.feed_mask.words[row * LANES..][..LANES];
            let lane = lanes.iter().position(|&lane| lane == u32::MAX)?;
            Some(tables.feed_offsets.words[row] as usize / WORD + lane)
        };
        assert_eq!(
            [0, 1, 2].map(|row| taken(0, row)),
            [Some(0), Some(1), Some(2)]
        );
        assert_eq!(
            [taken(5, 0), taken(5, 1), taken(5, 2)],
            [Some(3), Some(4), None]
        );
        assert_eq!(taken(1, 0), Some(5));
        // Chip 1 gathers its rows behind those of chip 0.
        assert_eq!(decode.chips[3].head_rows.words[..2], [2 * 4096, 512 * 4096]);

        let prefill = plan::<Prefill>([600, 2, 1]);
        assert_eq!(prefill.kept, [0, 4 * 512 + 128, 128]);
        let copies = [(0, 0..600, 0), (5, 600..602, 0), (1, 602..603, 0)];
        assert_eq!(prefill.copies, copies);
        assert_eq!(prefill.chips[0].head_rows.words[0], 599 * 4 * 4096 * 2);
    }
}
