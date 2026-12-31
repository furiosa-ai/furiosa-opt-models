use std::marker::{ConstParamTy, PhantomData};

use super::Scoring;
use super::append;
use crate::tensor::cache::{Block, Blocks, Layer};
use crate::tensor::{Chip, prelude::*, scalar::Index, view};
pub use append::{Causal, Keys512, Keys1024, Keys2048, Row, SingleTile, TileGroup, TilePair};

axes![Query = 1024];
// A chunk attends in tiles of `Cache` rows.
axes![Cache = 128];

/// The tiles of history a chunk attends at most: those of `W` 512-key windows.
#[derive(Clone, Debug)]
pub struct Chunks<W>(PhantomData<fn() -> W>);

impl<W: AxisName> AxisName for Chunks<W> {
    const NAME: Ident = Ident::new("Chunks");
    const SIZE: usize = W::SIZE * Keys512::SIZE / Cache::SIZE;
}

/// The identity slot table of chunks over `W` windows: every key's position in a full history.
pub type SlotTable<W> = HbmTensor<i32, Chip, m![{ Symbol<Chunks<W>> }, Cache]>;

impl<W: AxisName> Chunks<W> {
    /// Block table entries of one chunk: every block of a full history.
    pub const TABLE: usize = Self::SIZE * Cache::SIZE / Block::SIZE;
    pub const KEYS: usize = Self::SIZE * Cache::SIZE;
    /// A chunk's shape word: each query domain's record count (pairs, four-tile groups, single
    /// tiles), then each history run's block count (double, wide, early, rest, half, narrow,
    /// partial).
    pub const SHAPE: [usize; 10] = [
        DOMAINS[0],
        DOMAINS[1],
        DOMAINS[2],
        Self::KEYS / Keys2048::SIZE + 1,
        2,
        2,
        Self::KEYS / Keys1024::SIZE + 1,
        2,
        4,
        2,
    ];
    /// A chunk's begins words: the first block of each run that does not start at block 0 (wide,
    /// rest, half, narrow, partial).
    pub const BEGINS: [usize; 5] = [
        Self::KEYS / Keys1024::SIZE + 1,
        2,
        Self::KEYS / Keys512::SIZE + 1,
        Self::SIZE + 1,
        Self::SIZE + 1,
    ];
    /// Words of a chunk's work-table row: shape, begins, then one a record slot, small counts
    /// packed low to high under their radix so the table fits the scalar tables a kernel stages
    /// once.
    pub const ROW: usize = 1 + Field::words(&Self::BEGINS) + SLOTS;
}

/// The records a chunk holds at most: one pair, two four-tile groups, two single tiles.
pub const SLOTS: usize = 5;
/// A record's word: its first tile, its preceding whole fresh blocks, the first and the count of
/// its fresh panels before it within its own block, its guest count, a bit for each of its tiles
/// set where the tile holds rows past the chunk's last, and that last row within the tile.
pub const RECORD: [usize; 7] = [8, 2, 5, 4, 2, 1 << TilePair::SIZE, Cache::SIZE];
const _: () = assert!(Field::words(&RECORD) == 1);

/// A field of words packing fields below their radices in turn, a field in the next word where
/// the current one would pass I32: its word, divisor and radix.
#[derive(Clone, Copy)]
pub struct Field {
    pub word: usize,
    pub divisor: usize,
    pub radix: usize,
}

impl Field {
    /// Field `k` of the words packing fields below `radices`.
    pub const fn new(radices: &[usize], k: usize) -> Self {
        let mut field = Self {
            word: 0,
            divisor: 1,
            radix: radices[0],
        };
        let mut at = 0;
        while at < k {
            at += 1;
            let divisor = field.divisor * field.radix;
            field = match divisor * radices[at] <= i32::MAX as usize + 1 {
                true => Self {
                    word: field.word,
                    divisor,
                    radix: radices[at],
                },
                false => Self {
                    word: field.word + 1,
                    divisor: 1,
                    radix: radices[at],
                },
            };
        }
        field
    }

    /// The words packing fields below `radices`.
    pub const fn words(radices: &[usize]) -> usize {
        Self::new(radices, radices.len() - 1).word + 1
    }

    /// The largest word `word` of the words packing fields below `radices`.
    pub const fn largest(radices: &[usize], word: usize) -> usize {
        let (mut at, mut product) = (0, 1);
        while at < radices.len() {
            if Self::new(radices, at).word == word {
                product *= radices[at];
            }
            at += 1;
        }
        product - 1
    }

    /// The field of `word`.
    fn unpack(self, word: usize) -> usize {
        word / self.divisor % self.radix
    }
}

/// The largest shape word of a chunk over `W` windows: the bound the epoch reads it under.
#[derive(Clone, Debug)]
struct Axis<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Axis<W> {
    const NAME: Ident = Ident::new("Shape");
    const SIZE: usize = Field::largest(&Chunks::<W>::SHAPE, 0);
}

/// The largest begins word `N` of a chunk over `W` windows.
#[derive(Clone, Debug)]
struct Begins<W, const N: usize>(PhantomData<W>);

impl<W: AxisName, const N: usize> AxisName for Begins<W, N> {
    const NAME: Ident = Ident::new("Begins");
    const SIZE: usize = Field::largest(&Chunks::<W>::BEGINS, N);
}

/// The records of a chunk whose tiles one body attends together: their count is the field of the
/// chunk's shape word that the domain numbers.
#[derive(Clone, Copy, PartialEq, Eq, ConstParamTy)]
pub enum Domain {
    Pair = 0,
    Group = 1,
    Single = 2,
}

impl Domain {
    /// The slot of the domain's first record in the chunk's row.
    pub const fn slot(self) -> usize {
        match self {
            Self::Pair => 0,
            Self::Group => Self::Pair.slot() + DOMAINS[Self::Pair as usize] - 1,
            Self::Single => Self::Group.slot() + DOMAINS[Self::Group as usize] - 1,
        }
    }
}
/// The radices of the shape word's record counts, the same for every history.
pub const DOMAINS: [usize; 3] = [2, 3, 3];
const _: () = assert!(Domain::Single.slot() + DOMAINS[Domain::Single as usize] - 1 == SLOTS);

/// The words of the work table of `S` chunks over `W` windows, one row each.
#[derive(Clone, Debug)]
pub struct Words<S, W>(PhantomData<(S, W)>);

impl<S: AxisName, W: AxisName> AxisName for Words<S, W> {
    const NAME: Ident = Ident::new("Words");
    const SIZE: usize = S::SIZE * Chunks::<W>::ROW;
}

/// The metadata of the prompt chunks of one launch, one entry per slot of `Sequences`, each over
/// at most `W` windows of history.
#[derive(DeviceSend)]
pub struct Invocation<Sequences: AxisName, W: AxisName> {
    /// The number of live sequences, which come first.
    pub live: Index,
    pub h: HbmTensor<i32, Chip, m![Sequences]>,
    pub lanes: HbmTensor<i32, Chip, m![Sequences, Cache]>,
    pub start: HbmTensor<i32, Chip, m![Sequences]>,
    pub tables: HbmTensor<i32, Chip, m![Sequences, { Symbol<Chunks<W>> }, Cache / Block]>,
    /// Each chunk's row: its shape word, its begins words, then its query records.
    pub work: HbmTensor<i32, Chip, m![{ Symbol<Words<Sequences, W>> }]>,
    pub slots: SlotTable<W>,
    pub causal: append::Causal,
}

/// A chunk's work as its epoch reads it from the launch's work table, each word a staged scalar:
/// its shape and its runs' first blocks once, a record's word where the record is attended.
pub(crate) struct Epoch<'a, Sequences: AxisName, W: AxisName> {
    work: &'a HbmTensor<i32, Chip, m![{ Symbol<Words<Sequences, W>> }]>,
    row: usize,
    runs: Runs<W>,
}

impl<'a, Sequences: AxisName, W: AxisName> Epoch<'a, Sequences, W> {
    /// Chunk `chunk`'s row of `work`.
    pub(crate) fn new(
        work: &'a HbmTensor<i32, Chip, m![{ Symbol<Words<Sequences, W>> }]>,
        chunk: usize,
    ) -> Self {
        const { assert!(Field::words(&Chunks::<W>::SHAPE) == 1) };
        let row = chunk * Chunks::<W>::ROW;
        let first = Self::word::<m![{ Symbol<Begins<W, 0>> }]>(work, row + 1);
        // A history whose begins pass one word reads its second word too.
        let second = match const { Field::words(&Chunks::<W>::BEGINS) } {
            1 => first,
            _ => Self::word::<m![{ Symbol<Begins<W, 1>> }]>(work, row + 2),
        };
        let runs = Runs {
            shape: Self::word::<m![{ Symbol<Axis<W>> }]>(work, row),
            begins: [first, second],
            history: PhantomData,
        };
        Self { work, row, runs }
    }

    /// The chunk's record `index` of query domain `D`.
    pub(crate) fn record<const D: Domain>(&self, index: usize) -> Record {
        let at = self.row + 1 + const { Field::words(&Chunks::<W>::BEGINS) + D.slot() } + index;
        Record(Self::word::<Broadcast<{ Field::largest(&RECORD, 0) }>>(
            self.work, at,
        ))
    }

    /// The runs of the chunk's history.
    pub(crate) fn runs(&self) -> Runs<W> {
        self.runs
    }

    /// Word `at` of `work`, which the host bounds by `Max::SIZE`.
    fn word<Max: M>(
        work: &HbmTensor<i32, Chip, m![{ Symbol<Words<Sequences, W>> }]>,
        at: usize,
    ) -> usize {
        let word = view::alias_tile::<m![{ Symbol<Words<Sequences, W>> }], 1, m![1], m![1], _, _, _>(
            work, at,
        );
        word.extent::<Max>()
    }
}

/// A chunk's history over at most `W` windows as runs of whole blocks of each width, in the order
/// a query attends them, and its partial last 128-key panel: its shape and begins words.
pub struct Runs<W> {
    pub shape: usize,
    pub begins: [usize; 2],
    pub history: PhantomData<W>,
}

impl<W> Clone for Runs<W> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<W> Copy for Runs<W> {}

impl<W: AxisName> Runs<W> {
    /// The chunk's records in query domain `D`.
    pub fn records<const D: Domain>(&self) -> usize {
        const { Field::new(&Chunks::<W>::SHAPE, D as usize) }.unpack(self.shape)
    }

    /// A four-tile group's or single tile's 2048-key blocks.
    pub fn double(&self) -> Run {
        Run::first(const { Field::new(&Chunks::<W>::SHAPE, 3) }.unpack(self.shape))
    }

    /// A four-tile group's or single tile's 1024-key block after its 2048-key blocks.
    pub fn wide(&self) -> Run {
        self.after(
            const { Field::new(&Chunks::<W>::SHAPE, 4) }.unpack(self.shape),
            const { Field::new(&Chunks::<W>::BEGINS, 0) },
        )
    }

    /// A pair's first 1024-key block, which its early gather writes.
    pub fn early(&self) -> Run {
        Run::first(const { Field::new(&Chunks::<W>::SHAPE, 5) }.unpack(self.shape))
    }

    /// A pair's 1024-key blocks after its first.
    pub fn rest(&self) -> Run {
        self.after(
            const { Field::new(&Chunks::<W>::SHAPE, 6) }.unpack(self.shape),
            const { Field::new(&Chunks::<W>::BEGINS, 1) },
        )
    }

    /// The 512-key block below the last 1024-key block.
    pub fn half(&self) -> Run {
        self.after(
            const { Field::new(&Chunks::<W>::SHAPE, 7) }.unpack(self.shape),
            const { Field::new(&Chunks::<W>::BEGINS, 2) },
        )
    }

    /// The whole 128-key panels below the last 512-key block.
    pub fn single(&self) -> Run {
        self.after(
            const { Field::new(&Chunks::<W>::SHAPE, 8) }.unpack(self.shape),
            const { Field::new(&Chunks::<W>::BEGINS, 3) },
        )
    }

    /// The partial last 128-key panel, when the history ends inside one.
    pub fn partial(&self) -> Run {
        self.after(
            const { Field::new(&Chunks::<W>::SHAPE, 9) }.unpack(self.shape),
            const { Field::new(&Chunks::<W>::BEGINS, 4) },
        )
    }

    /// The `count` blocks from the begins words' field at `begin`.
    fn after(&self, count: usize, begin: Field) -> Run {
        Run {
            count,
            word: self.begins[begin.word],
            begin,
        }
    }
}

/// A query record of a chunk: its word.
#[derive(Clone, Copy)]
pub struct Record(pub usize);

impl Record {
    /// The first tile the record attends; a chunk's pair `r` attends from tile `r` times eight.
    pub fn first(&self) -> usize {
        const { Field::new(&RECORD, 0) }.unpack(self.0)
    }

    /// The whole fresh blocks before its tiles: at most one, the previous group's own panels.
    pub fn preceding(&self) -> usize {
        const { Field::new(&RECORD, 1) }.unpack(self.0)
    }

    /// The fresh panels before its tile within its own block.
    pub fn within(&self) -> Run {
        Run {
            count: const { Field::new(&RECORD, 3) }.unpack(self.0),
            word: self.0,
            begin: const { Field::new(&RECORD, 2) },
        }
    }

    /// The times it writes the guest: once for the first record of the first chunk.
    pub fn guest(&self) -> usize {
        const { Field::new(&RECORD, 4) }.unpack(self.0)
    }

    /// 1 when its tile `t` holds rows past the chunk's last row, else 0.
    pub fn cut(&self, t: usize) -> usize {
        let bits = const { Field::new(&RECORD, 5) };
        Field {
            word: 0,
            divisor: bits.divisor << t,
            radix: 2,
        }
        .unpack(self.0)
    }

    /// The chunk's last row within its cut tile.
    pub fn last(&self) -> usize {
        const { Field::new(&RECORD, 6) }.unpack(self.0)
    }
}

/// A run of a chunk's blocks or panels: how many, and the first, unpacked where it is used.
#[derive(Clone, Copy)]
pub struct Run {
    count: usize,
    word: usize,
    begin: Field,
}

impl Run {
    /// The `count` blocks from block 0.
    fn first(count: usize) -> Self {
        Self {
            count,
            word: 0,
            begin: Field {
                word: 0,
                divisor: 1,
                radix: 1,
            },
        }
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn start(&self) -> usize {
        self.begin.unpack(self.word)
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Scoring<KvHeads, Groups, Head> {
    /// Attends the `live` sequences of `invocation`, each from its start row of the batch `All`; with
    /// `keeps` 1 the first record of the first runs `boundary` under its causal block.
    pub(crate) fn chunks<All: AxisName, Sequences: AxisName, W: AxisName, H>(
        &self,
        context: &mut Device,
        ((query, key, value), (invocation, live), pool, attended, (boundary, keeps)): (
            (
                &HbmTensor<bf16, Chip, m![All, KvHeads, Groups, Head]>,
                &HbmTensor<bf16, Chip, m![All, KvHeads, Head]>,
                &HbmTensor<bf16, Chip, m![All, KvHeads, Head]>,
            ),
            (&Invocation<Sequences, W>, usize),
            Layer<&Blocks<KvHeads, Head>>,
            &mut append::Output<KvHeads, Groups, Head, All>,
            (&mut H, usize),
        ),
    ) where
        H: FnMut(&mut Device),
    {
        for sequence in 0..live {
            let of = |table| {
                view::alias_tile::<m![Sequences], 1, m![1], m![1], _, _, _>(table, sequence)
            };
            let (h, start) = (of(&invocation.h), of(&invocation.start));
            type Entries<W> = m![{ Symbol<Chunks<W>> }, Cache / Block];
            let table = view::alias_tile::<m![Sequences], 1, Entries<W>, Entries<W>, _, _, _>(
                &invocation.tables,
                sequence,
            );
            let lanes = view::alias_tile::<m![Sequences], 1, m![Cache], m![Cache], _, _, _>(
                &invocation.lanes,
                sequence,
            );

            let query = view::alias::<m![All, KvHeads, Groups, Head], _, _, _>(query);
            append::Input {
                attention: self,
                query: &query,
                key,
                value,
                start: start.extent::<m![All]>(),
                causal: &invocation.causal,
                table: &table,
                history: &h,
                slots: &invocation.slots,
                lanes: &lanes,
            }
            .attend(
                context,
                &Epoch::new(&invocation.work, sequence),
                pool,
                &mut *attended,
                (&mut *boundary, keeps),
            );
        }
    }
}
