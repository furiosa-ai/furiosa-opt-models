//! A launch's prompt chunks: what the host packs of them, and the masks every launch's chunks read.
//!
//! - [`Plan::reads`] lists a launch's own arrays, whose work table says how each chunk's query tiles
//!   and history split into the runs the chunk body attends.
//! - [`Masks`] are placed once and lent to every launch.

use super::Bind;
use crate::Error;
use crate::models::Constants;
use crate::models::arrays::Array;
use crate::tensor::{alias, block_on};
use furiosa_opt_kernels::models::decoder::paged::Work;
use furiosa_opt_kernels::models::decoder::paged::chunks::{
    Cache, Causal, Chunks, Domain, Field, Invocation, Keys512, Keys1024, Keys2048, Query, RECORD,
    Row, SingleTile, SlotTable, TileGroup, TilePair,
};
use furiosa_opt_std::prelude::*;
use std::fmt;
use std::marker::PhantomData;

/// A launch's prompt chunks as the arrays the chunk body reads, at the capacities of `Sequences`
/// chunks over `W` windows; the masks and the slot table are every launch's, placed once.
#[derive(Clone, Debug)]
pub(crate) struct Plan<W> {
    /// Chunks of the launch.
    pub(crate) count: usize,
    /// Per chunk: its rows, the history before them and its first row.
    pub(crate) q: Vec<i32>,
    pub(crate) h: Vec<i32>,
    pub(crate) start: Vec<i32>,
    /// Per chunk: its history length repeated across a tile.
    pub(crate) lanes: Vec<i32>,
    /// Per chunk: the pool byte offset of each block of its history and rows.
    pub(crate) tables: Vec<i32>,
    history: PhantomData<W>,
}

impl<W: AxisName> Plan<W> {
    /// No chunk yet, at the capacities of `Sequences` chunks.
    pub(crate) fn new<Sequences: AxisName>() -> Self {
        Self {
            count: 0,
            q: vec![0; Sequences::SIZE],
            h: vec![0; Sequences::SIZE],
            start: vec![0; Sequences::SIZE],
            lanes: vec![0; Sequences::SIZE * Cache::SIZE],
            tables: vec![0; Sequences::SIZE * Chunks::<W>::TABLE],
            history: PhantomData,
        }
    }

    /// Each array in [`Invocation`] order: the leading words a launch uses, and all its
    /// words. A launch uses its chunks' rows of the tables only.
    pub(crate) fn reads(&self) -> Result<[Array; 6], Error> {
        let all = |values: &[i32]| (values.to_vec(), values.len());
        let used = |values: &[i32], row: usize| (values[..self.count * row].to_vec(), values.len());
        // The work table: a row per chunk of its shape, its runs' first blocks and its records. It
        // fails before anything is staged when a chunk holds more rows or history than a chunk can.
        let work = || -> Result<Vec<i32>, Error> {
            let pack = |radices: &[usize], values: &[usize]| {
                let mut words = vec![0; Field::words(radices)];
                for (k, &value) in values.iter().enumerate() {
                    let field = Field::new(radices, k);
                    assert!(value < field.radix, "a field fits its radix");
                    words[field.word] += value * field.divisor;
                }
                (words.into_iter())
                    .map(|word| i32::try_from(word).expect("a packed word fits I32"))
                    .collect::<Vec<_>>()
            };
            let (row_words, begins) = (Chunks::<W>::ROW, Field::words(&Chunks::<W>::BEGINS));
            let mut table = vec![0; self.q.len() * row_words];
            for (chunk, row) in table
                .chunks_exact_mut(row_words)
                .enumerate()
                .take(self.count)
            {
                let fact = |values: &[i32]| {
                    usize::try_from(values[chunk])
                        .map_err(|_| Error::invalid("a chunk has a negative operand"))
                };
                let (q, h) = (fact(&self.q)?, fact(&self.h)?);
                if q > Query::SIZE || h + q > Chunks::<W>::KEYS {
                    return Err(Error::invalid(format!(
                        "a chunk of {q} rows over {h} keys exceeds a chunk's capacity"
                    )));
                }
                let tiles = q.div_ceil(Cache::SIZE);
                let paired = tiles / TilePair::SIZE * TilePair::SIZE;
                let left = tiles - paired;
                // Three remainder tiles run as a group with a dead fourth, since single tiles read
                // each history block thrice; the fourth's rows are the next chunk's or a sink's.
                let domains: [Vec<usize>; 3] = [
                    (0..paired).step_by(TilePair::SIZE).collect(),
                    (0..(left + 1) / TileGroup::SIZE)
                        .map(|g| paired + g * TileGroup::SIZE)
                        .collect(),
                    (0..tiles % TileGroup::SIZE % 3)
                        .map(|r| tiles / TileGroup::SIZE * TileGroup::SIZE + r)
                        .collect(),
                ];
                // A record attends after the whole fresh blocks and the panels of its own block
                // before its first tile; the first record of the first chunk writes the guest.
                let sizes = [TilePair::SIZE, TileGroup::SIZE, SingleTile::SIZE];
                let records = domains.iter().zip(sizes).flat_map(|(firsts, size)| {
                    firsts.iter().map(move |&first| {
                        let block = first / TileGroup::SIZE;
                        let within = block * TileGroup::SIZE;
                        let guest = usize::from(chunk == 0 && first == 0);
                        let (tile, rows) = (q / Cache::SIZE, q % Cache::SIZE);
                        let (cut, last) = match rows != 0 && (first..first + size).contains(&tile) {
                            true => (1 << (tile - first), rows - 1),
                            false => (0, 0),
                        };
                        pack(
                            &RECORD,
                            &[first, block, within, first - within, guest, cut, last],
                        )[0]
                    })
                });
                let slots = [Domain::Pair, Domain::Group, Domain::Single].map(Domain::slot);
                let slots = domains
                    .iter()
                    .zip(slots)
                    .flat_map(|(firsts, slot)| slot..slot + firsts.len());
                for (slot, record) in slots.zip(records) {
                    row[1 + begins + slot] = record;
                }
                // A width's blocks lie between the next wider width's whole blocks and `h`; a
                // pair's are 1024 keys wide, as its owners hold no 2048-key block.
                let below = |keys: usize, wider: usize| {
                    let begin = h / wider * wider / keys;
                    (begin, h / keys - begin)
                };
                let first = (h / Keys1024::SIZE).min(1);
                let panels = h / Cache::SIZE;
                let (wide, rest) = (
                    below(Keys1024::SIZE, Keys2048::SIZE),
                    (first, h / Keys1024::SIZE - first),
                );
                let (half, narrow) = (
                    below(Keys512::SIZE, Keys1024::SIZE),
                    below(Cache::SIZE, Keys512::SIZE),
                );
                let partial = (panels, h.div_ceil(Cache::SIZE) - panels);
                let runs = [
                    h / Keys2048::SIZE,
                    wide.1,
                    first,
                    rest.1,
                    half.1,
                    narrow.1,
                    partial.1,
                ];
                let counts = domains.iter().map(Vec::len).chain(runs).collect::<Vec<_>>();
                row[0] = pack(&Chunks::<W>::SHAPE, &counts)[0];
                let starts = [wide.0, rest.0, half.0, narrow.0, partial.0];
                row[1..1 + begins].copy_from_slice(&pack(&Chunks::<W>::BEGINS, &starts));
            }
            Ok(table)
        };
        Ok([
            (
                vec![i32::try_from(self.count).expect("the chunks fit I32")],
                1,
            ),
            all(&self.h),
            used(&self.lanes, Cache::SIZE),
            all(&self.start),
            used(&self.tables, Chunks::<W>::TABLE),
            all(&work()?),
        ])
    }
}

/// The causal masks and the identity slot table every launch's chunks over `W` windows read.
pub(crate) struct Masks<W> {
    causal: HbmBuffer,
    slots: HbmBuffer,
    history: PhantomData<fn() -> W>,
}

impl<W> fmt::Debug for Masks<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Masks")
            .field("causal", &self.causal)
            .field("slots", &self.slots)
            .finish_non_exhaustive()
    }
}

/// Waits on this thread for the copy of the masks.
impl<W: AxisName + 'static> Constants for Masks<W> {
    fn place(device: &mut Device) -> Result<Self, Error> {
        let tile = Cache::SIZE;
        let causal = HostTensor::<i8, m![Row, Cache]>::from_vec(
            (0..tile * tile).map(|at| i8::from(at % tile > at / tile)),
        );
        let slots = HostTensor::<i32, m![{ Symbol<Chunks<W>> }, Cache]>::from_vec(
            (0..Chunks::<W>::KEYS).map(|at| i32::try_from(at).expect("a position fits I32")),
        );
        block_on(async {
            let causal: Causal = causal.to_hbm(&mut device.pdma).await?;
            let slots: SlotTable<W> = slots.to_hbm(&mut device.pdma).await?;
            Ok(Self {
                causal: causal.into_buffer(),
                slots: slots.into_buffer(),
                history: PhantomData,
            })
        })
    }
}

impl<W: AxisName> Masks<W> {
    /// The work of a launch whose arrays [`Packing::reads`](super::Packing::reads), then
    /// [`Plan::reads`], list, as `views` hold each in turn.
    pub(crate) fn bind<Sequences, KvHeads, G, Head, Waves>(
        &self,
        views: &mut impl Iterator<Item = HbmBuffer>,
    ) -> Result<Work<Sequences, KvHeads, G, Head, Waves, W>, Error>
    where
        Sequences: AxisName,
        KvHeads: AxisName,
        G: AxisName,
        Head: AxisName,
        Waves: AxisName,
    {
        Ok(Work {
            items: Bind::bind(views)?,
            chunks: Invocation {
                live: Bind::bind(views)?,
                h: Bind::bind(views)?,
                lanes: Bind::bind(views)?,
                start: Bind::bind(views)?,
                tables: Bind::bind(views)?,
                work: Bind::bind(views)?,
                slots: alias(&self.slots, ..)?,
                causal: alias(&self.causal, ..)?,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{
        Fresh, Groups, Head, KvHeads, Pairs, Pool, Reach, SCALE, Sequences, Windows, cache, device,
        digest, step, stride,
    };
    use super::super::{Packing, Tiling};
    use super::*;
    use furiosa_opt_kernels::models::decoder::paged::chunks::{Record, Runs};
    use furiosa_opt_kernels::models::decoder::paged::{Waves, WideTime64};
    use furiosa_opt_kernels::tensor::cache::Block;
    use furiosa_opt_kernels::tensor::live::Rows;

    // The history of a 131072-position context; that of `Windows` is a 40960-position one.
    axes![Long = 256];

    /// A query record of the work table: its domain's tiles, and its fields.
    type Decoded = (usize, [usize; RECORD.len()]);

    /// Each chunk's records in the order the domains' bodies attend them, and its history runs, as
    /// the bodies unpack them from `packing`'s work table.
    fn decode<W: AxisName>(packing: &Plan<W>) -> Vec<(Vec<Decoded>, [[usize; 2]; 7])> {
        let [.., (work, words)] = packing.reads().unwrap();
        let row = Chunks::<W>::ROW;
        assert_eq!(
            (work.len(), words),
            (packing.q.len() * row, packing.q.len() * row)
        );
        let word = |chunk: usize, at: usize| usize::try_from(work[chunk * row + at]).unwrap();
        let begins = Field::words(&Chunks::<W>::BEGINS);
        let mut chunks = Vec::new();
        for chunk in 0..packing.count {
            let shape = word(chunk, 0);
            let starts: Vec<usize> = (0..begins).map(|at| word(chunk, 1 + at)).collect();
            assert!(shape <= Field::largest(&Chunks::<W>::SHAPE, 0));
            for (at, &start) in starts.iter().enumerate() {
                assert!(start <= Field::largest(&Chunks::<W>::BEGINS, at));
            }
            let runs = Runs::<W> {
                shape,
                begins: [starts[0], starts[begins - 1]],
                history: PhantomData,
            };
            let domains = [
                (
                    runs.records::<{ Domain::Pair }>(),
                    TilePair::SIZE,
                    Domain::Pair.slot(),
                ),
                (
                    runs.records::<{ Domain::Group }>(),
                    TileGroup::SIZE,
                    Domain::Group.slot(),
                ),
                (
                    runs.records::<{ Domain::Single }>(),
                    SingleTile::SIZE,
                    Domain::Single.slot(),
                ),
            ];
            let mut records = Vec::new();
            for (count, tiles, slot) in domains {
                for r in 0..count {
                    let record = Record(word(chunk, 1 + begins + slot + r));
                    let within = record.within();
                    let fields = [record.first(), record.preceding(), within.start()];
                    let [first, preceding, begin] = fields;
                    let cut = (0..TilePair::SIZE).map(|t| record.cut(t) << t).sum();
                    records.push((
                        tiles,
                        [
                            first,
                            preceding,
                            begin,
                            within.count(),
                            record.guest(),
                            cut,
                            record.last(),
                        ],
                    ));
                }
            }
            let runs = [
                runs.double(),
                runs.wide(),
                runs.early(),
                runs.rest(),
                runs.half(),
                runs.single(),
                runs.partial(),
            ];
            chunks.push((records, runs.map(|run| [run.start(), run.count()])));
        }
        chunks
    }

    /// A launch of chunks of `(rows, history)` packed from row `start`.
    fn launch<W: AxisName>(chunks: &[(usize, usize)], start: usize) -> Plan<W> {
        let mut packing = Plan::new::<Rows<8>>();
        let mut row = start;
        for (index, &(q, h)) in chunks.iter().enumerate() {
            (packing.q[index], packing.h[index], packing.start[index]) =
                (q as i32, h as i32, row as i32);
            row += q;
        }
        packing.count = chunks.len();
        packing
    }

    /// The keys, as half-open intervals of a chunk's history keys then its rows' keys, that live
    /// row `j` of record `record` attends over a history of `h` keys with `runs`.
    fn keys(
        (tiles, words): Decoded,
        runs: [[usize; 2]; 7],
        (h, j): (usize, usize),
    ) -> Vec<(usize, usize)> {
        let [first, preceding, within, panels, ..] = words;
        let [double, wide, early, rest, half, narrow, partial] = runs;
        let blocks =
            |[begin, count]: [usize; 2], keys: usize| (begin * keys, (begin + count) * keys);
        let tail = (
            partial[0] * Cache::SIZE,
            ((partial[0] + partial[1]) * Cache::SIZE).min(h),
        );
        let mut keys = match tiles {
            8 => vec![(0, early[1] * Keys1024::SIZE), blocks(rest, Keys1024::SIZE)],
            _ => vec![blocks(double, Keys2048::SIZE), blocks(wide, Keys1024::SIZE)],
        };
        keys.extend([
            blocks(half, Keys512::SIZE),
            blocks(narrow, Cache::SIZE),
            tail,
        ]);
        let tile = j / Cache::SIZE;
        // A pair attends as two four-tile causal blocks, its second after its first.
        let block = first + (tile - first) / TileGroup::SIZE * TileGroup::SIZE;
        let fresh = |from: usize, to: usize| (h + from, h + to);
        keys.extend([
            fresh(block * Cache::SIZE, j + 1),
            fresh(first * Cache::SIZE, block * Cache::SIZE),
            fresh(0, preceding * Keys512::SIZE),
            fresh(within * Cache::SIZE, (within + panels) * Cache::SIZE),
        ]);
        keys.retain(|(from, to)| from < to);
        keys.sort_unstable();
        keys
    }

    /// Every live row of every chunk of `packing` attends each key of its history and of its chunk's
    /// rows up to its own exactly once, through one record; a record reads no word its body
    /// skips, and the run counts and starts fit the bounds its body reads them with.
    fn check_keys<W: AxisName>(packing: &Plan<W>) {
        let keys_of = |width: usize| Chunks::<W>::KEYS / width;
        for (chunk, (records, runs)) in decode(packing).into_iter().enumerate() {
            let (q, h) = (packing.q[chunk] as usize, packing.h[chunk] as usize);
            // Each run's blocks of its width in a full history, and the count its body reads.
            let (doubles, wides) = (keys_of(Keys2048::SIZE), keys_of(Keys1024::SIZE));
            let (halves, panels) = (keys_of(Keys512::SIZE), Chunks::<W>::SIZE);
            let bounds = [
                (doubles, doubles),
                (wides, 1),
                (wides, 1),
                (wides, wides),
                (halves, 1),
                (panels, 3),
                (panels, 1),
            ];
            for ([begin, count], (blocks, most)) in runs.iter().zip(bounds) {
                assert!(
                    begin + count <= blocks && *count <= most,
                    "chunk {chunk}: {runs:?}"
                );
            }
            let mut covered = vec![0; q];
            for (at, &(tiles, words @ [first, preceding, _, panels, ..])) in
                records.iter().enumerate()
            {
                match tiles {
                    8 => assert_eq!(words[..4], [8 * at, 0, 0, 0], "pair `at` from tile 8 at"),
                    4 => assert_eq!(panels, 0, "a group skips panels within its block"),
                    _ => {}
                }
                // The preceding block is the previous group's own panels.
                assert!(preceding == 0 || records[..at].iter().any(|&(t, w)| t == 4 && w[0] == 0));
                for j in (first * Cache::SIZE..(first + tiles) * Cache::SIZE).filter(|&j| j < q) {
                    covered[j] += 1;
                    let end =
                        keys((tiles, words), runs, (h, j))
                            .into_iter()
                            .fold(0, |at, (from, to)| {
                                assert_eq!(from, at, "chunk {chunk} ({q} rows over {h}): row {j}");
                                to
                            });
                    assert_eq!(end, h + j + 1, "chunk {chunk} ({q} rows over {h}): row {j}");
                }
            }
            assert!(
                covered.iter().all(|&rows| rows == 1),
                "chunk {chunk}: {q} rows over {h}"
            );
            // Only the tile holding the chunk's last row and rows past it is cut, at that row.
            let cuts = records.iter().flat_map(|&(_, [first, .., cut, last])| {
                (0..TilePair::SIZE)
                    .filter(move |t| cut >> t & 1 == 1)
                    .map(move |t| (first + t, last))
            });
            let tail = (q % Cache::SIZE != 0).then(|| (q / Cache::SIZE, q % Cache::SIZE - 1));
            assert!(cuts.eq(tail), "chunk {chunk}: {q} rows");
        }
    }

    /// A chunk of any row count over a history at, below and above every block width's edge, and
    /// up to its whole history, of a 40960-position context and a 131072-position one.
    #[test]
    fn attends_each_key_once() {
        fn attends<W: AxisName>() {
            let edges = [
                0, 1, 127, 128, 129, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 3000,
            ];
            let rows = [
                1, 2, 127, 128, 129, 255, 256, 257, 383, 384, 385, 511, 512, 513, 639, 640,
            ];
            let rows = rows
                .into_iter()
                .chain([641, 767, 768, 769, 895, 896, 897, 1023, 1024]);
            for q in rows {
                for h in edges.into_iter().chain([Chunks::<W>::KEYS - q]) {
                    check_keys(&launch::<W>(&[(q, h)], 0));
                }
            }
            for q in 0..=Query::SIZE {
                check_keys(&launch::<W>(&[(q, 0), (q, 1000)], 0));
            }
        }
        attends::<Windows>();
        attends::<Long>();
    }

    /// Adjacent chunks with unaligned starts, after item rows or none: every live row's output is
    /// last written by its own record, so a chunk's padding tiles may hold the next chunk's rows,
    /// and only the first record of the first chunk writes the guest.
    #[test]
    fn writes_each_live_row_last() {
        let launches = [
            vec![(2, 0), (384, 100)],
            vec![(384, 0), (128, 40)],
            vec![(640, 0), (128, 3000)],
            vec![(768, 0), (128, 0)],
            vec![(128, 0); 8],
            vec![(28, 1000)],
            vec![(992, 0)],
        ];
        for chunks in launches.iter().flat_map(|chunks| {
            let reversed = chunks.iter().rev().copied().collect::<Vec<_>>();
            [chunks.clone(), reversed]
        }) {
            for start in [0, 30] {
                let packing = launch::<Windows>(&chunks, start);
                check_keys(&packing);
                let mut writer = vec![None; 2 * Query::SIZE];
                let mut guests = Vec::new();
                for (chunk, (records, _)) in decode(&packing).into_iter().enumerate() {
                    let row = packing.start[chunk] as usize;
                    for (tiles, [first, _, _, _, guest, ..]) in records {
                        guests.extend((0..guest).map(|_| (chunk, first)));
                        for j in first * Cache::SIZE..(first + tiles) * Cache::SIZE {
                            writer[row + j] = Some((chunk, j));
                        }
                    }
                }
                for (chunk, &(q, _)) in chunks.iter().enumerate() {
                    let row = packing.start[chunk] as usize;
                    assert!(
                        (0..q).all(|j| writer[row + j] == Some((chunk, j))),
                        "{chunks:?}"
                    );
                }
                assert_eq!(guests, [(0, 0)], "{chunks:?} from row {start}");
            }
        }
    }

    /// A chunk of more rows or history than a chunk holds is refused before any word is staged.
    #[test]
    fn refuses_a_chunk_past_its_capacity() {
        fn refuses<W: AxisName>() {
            let keys = Chunks::<W>::KEYS;
            assert!(launch::<W>(&[(Query::SIZE + 1, 0)], 0).reads().is_err());
            assert!(launch::<W>(&[(1, keys)], 0).reads().is_err());
            let whole = launch::<W>(&[(Query::SIZE, keys - Query::SIZE)], 0);
            assert!(whole.reads().is_ok());
        }
        refuses::<Windows>();
        refuses::<Long>();
    }

    /// The compiled chunk body reads these words: every array of launches of one to eight chunks of
    /// each tile count over histories at every block width's edge, for each context a model
    /// compiles.
    #[test]
    fn packs_the_words_the_kernels_read() {
        fn packs<W: AxisName>() -> u64 {
            let edges = [0, 1, 127, 128, 129, 511, 512, 1000, 1024, 2047, 2048, 3000];
            let whole = Chunks::<W>::KEYS - Query::SIZE;
            let digests = edges.into_iter().chain([whole]).flat_map(|h| {
                [1, 2, 127, 128, 129, 300, 384, 640, 897, 1024].map(|q| {
                    let chunks: Vec<_> = (0..1 + q % 8).map(|at| (q >> at, h >> at)).collect();
                    let mut plan = launch::<W>(&chunks, 3);
                    let entries = Chunks::<W>::TABLE;
                    for (at, &(_, h)) in chunks.iter().enumerate() {
                        plan.lanes[at * Cache::SIZE..][..Cache::SIZE].fill(h as i32);
                        let tables = plan.tables[at * entries..][..entries].iter_mut();
                        for (entry, b) in tables.zip(0..) {
                            *entry = b * 31 + at as i32;
                        }
                    }
                    let reads = plan.reads().unwrap();
                    digest(reads.iter().map(|(values, words)| (&values[..], *words)))
                })
            });
            let digests: Vec<_> = digests
                .flat_map(|digest| [digest as i32, (digest >> 32) as i32])
                .collect();
            digest([(&digests[..], 0)])
        }
        let digests = [packs::<Windows>(), packs::<Long>()];
        let frozen = [0x88ee_af5a_e4a0_7484, 0xd1bb_ddd7_8c25_47ba];
        assert_eq!(digests, frozen, "{digests:#x?}");
    }

    fn kv(k: usize, head: usize) -> f32 {
        ((k * 3 + head * 5) % 29) as f32 / 32.0 - 0.4375
    }

    fn value(k: usize, head: usize) -> f32 {
        ((k * 7 + head * 3) % 31) as f32 / 16.0 - 0.9375
    }

    /// Exact in bf16, and distinct for every 16-channel run of a head.
    fn scale(channel: usize) -> f32 {
        (1 + channel / 16) as f32 / (8 << (channel % 4)) as f32
    }

    fn query_value(j: usize, head: usize, group: usize) -> f32 {
        ((j + head * 3 + group * 5) % 15) as f32 / 32.0 - 0.21875
    }

    /// The attended rows of a chunk of `q` rows of `G` query groups a KV head, each query `gain`
    /// times `query_value`, over `h` keys of a poisoned, shuffled pool; scratch rows past the
    /// chunk's hold `past`, or else a NaN query and the next key's key and value, and live row
    /// `nan` holds a NaN value.
    async fn attend<G: AxisName>(
        (device, masks): (&mut Device, &Masks<Windows>),
        (q, h, gain): (usize, usize, f32),
        (past, nan): (Option<f32>, Option<usize>),
    ) -> Vec<bf16> {
        const BLOCKS: usize = 256;
        let (heads, width) = (KvHeads::SIZE, Head::SIZE);
        let scratch = |row: usize, own: f32, next: f32| {
            bf16::from_f32(if row < q { own } else { past.unwrap_or(next) })
        };
        let physical = |logical: usize| (logical * 17 + 7) % BLOCKS;
        let mut records: Vec<bf16> = (0..BLOCKS * Block::SIZE * 2 * heads * width)
            .map(|at| bf16::from_f32([f32::NAN, f32::INFINITY, f32::NEG_INFINITY][at % 3]))
            .collect();
        for k in 0..q + h {
            let token = physical(k / Block::SIZE) * Block::SIZE + k % Block::SIZE;
            for (head, channel) in (0..heads).flat_map(|head| (0..width).map(move |c| (head, c))) {
                let at = (token * 2 * heads + head) * width + channel;
                records[at] = bf16::from_f32(kv(k, head));
                records[at + heads * width] = bf16::from_f32(value(k, head) * scale(channel));
            }
        }
        let mut pool: Pool = cache(device, &records).await;
        let mut plan = Plan::<Windows>::new::<Sequences>();
        (plan.count, plan.q[0], plan.h[0]) = (1, q as i32, h as i32);
        plan.lanes.fill(h as i32);
        for (b, entry) in plan.tables.iter_mut().enumerate() {
            *entry = (physical(b % BLOCKS) * Pool::<KvHeads>::BLOCK_BYTES) as i32;
        }
        let items = Packing::new::<KvHeads, G, Head, Waves<128>, Reach, WideTime64, bf16>(
            &[],
            &[],
            Tiling::Adaptive,
        );
        let arrays: Vec<_> = (items.reads())
            .map(|(values, words)| (values.to_vec(), words))
            .chain(plan.reads().unwrap())
            .collect();
        let row = stride::<KvHeads, G>();
        let queries = (0..Reach::SIZE * row).map(|at| {
            let (j, lane) = (at / row, at % row / width);
            let own = gain * query_value(j, lane / G::SIZE, lane % G::SIZE);
            scratch(j, own, f32::NAN)
        });
        let own = |at: usize| (at / (heads * width), at / width % heads, at % width);
        let keys = (0..Reach::SIZE * heads * width).map(|at| {
            let (row, head, _) = own(at);
            scratch(row, kv(h + row, head), kv(h + row, head))
        });
        let values = (0..Reach::SIZE * heads * width).map(|at| {
            let (row, head, channel) = own(at);
            let own = match nan == Some(row) {
                true => f32::NAN,
                false => value(h + row, head) * scale(channel),
            };
            scratch(row, own, own)
        });
        let keys = HostTensor::<bf16, m![Reach, KvHeads, Head]>::from_vec(keys);
        let keys: Fresh = keys.to_hbm(&mut device.pdma).await.unwrap();
        let values = HostTensor::<bf16, m![Reach, KvHeads, Head]>::from_vec(values);
        let values: Fresh = values.to_hbm(&mut device.pdma).await.unwrap();
        let shared = (&mut pool, masks);
        step::<G, 128>(device, shared, &arrays, queries.collect(), [&keys, &values]).await
    }

    /// Scratch rows of NaN or infinities past live rows that end inside a 128-key panel give the
    /// finite outputs zeroed rows give, and a NaN value in the last live row reaches its output.
    #[tokio::test(flavor = "current_thread")]
    async fn ignores_scratch_rows_past_the_live_ones() {
        async fn ignores<G: AxisName>(device: &mut Device, masks: &Masks<Windows>) {
            let cases = [
                (1, 0),
                (127, 130),
                (129, 0),
                (300, 1100),
                (384, 0),
                (613, 2049),
                (1000, 0),
            ];
            let row = stride::<KvHeads, G>();
            for (q, h) in cases {
                let zeroed = attend::<G>((device, masks), (q, h, 1.0), (Some(0.0), None)).await;
                let runs = [
                    (f32::NAN, None),
                    (f32::INFINITY, None),
                    (f32::NAN, Some(q - 1)),
                ];
                for (past, nan) in runs {
                    let got = attend::<G>((device, masks), (q, h, 1.0), (Some(past), nan)).await;
                    let clean = nan.unwrap_or(q) * row;
                    for (at, (got, zeroed)) in got[..clean].iter().zip(&zeroed).enumerate() {
                        let (got, zeroed) = (got.to_f32(), zeroed.to_f32());
                        assert!(
                            got.is_finite() && got == zeroed,
                            "{} groups q={q} h={h} past={past} row={}: {got} != {zeroed}",
                            G::SIZE,
                            at / row
                        );
                    }
                    assert!(
                        got[clean..q * row].iter().all(|got| got.to_f32().is_nan()),
                        "{} groups q={q} h={h}: the last row's NaN value does not reach its output",
                        G::SIZE
                    );
                }
            }
        }
        let device = &mut device();
        let masks = Masks::place(device).unwrap();
        ignores::<Groups>(device, &masks).await;
        ignores::<Pairs>(device, &masks).await;
    }

    /// A chunk of any tile count attends causally over its own rows and every history block
    /// width (2048, 1024, 512 and 128 keys, a partial panel), below, at and above each width's
    /// edge, the pool holding NaN or infinities past the history and its blocks out of order: at
    /// four query groups a KV head, and at two, whose slices are half empty.
    #[tokio::test(flavor = "current_thread")]
    async fn attends_causally_with_poisoned_padding() {
        let device = &mut device();
        let masks = Masks::place(device).unwrap();
        attends_causally::<Groups>((device, &masks), 1.0).await;
        attends_causally::<Pairs>((device, &masks), 1.0).await;
    }

    /// The same chunks attend as precisely at the scores a trained model's heads reach, tens
    /// rather than the fixture's fractions: queries 32 times larger, scores up to 35.
    #[tokio::test(flavor = "current_thread")]
    async fn attends_causally_at_trained_scores() {
        let device = &mut device();
        let masks = Masks::place(device).unwrap();
        attends_causally::<Groups>((device, &masks), 32.0).await;
        attends_causally::<Pairs>((device, &masks), 32.0).await;
    }

    /// Row `j`'s attended value of `head` and `group` before its channel's scale, its query
    /// `gain` times `query_value`, over `keys` keys, with a stable F32 softmax.
    fn reference(gain: f32, (j, head, group): (usize, usize, usize), keys: usize) -> f32 {
        let score = |k| gain * query_value(j, head, group) * kv(k, head) * 128.0 * SCALE;
        let scores: Vec<_> = (0..keys).map(score).collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let (sum, weighted) =
            scores
                .iter()
                .enumerate()
                .fold((0.0f32, 0.0f32), |(sum, weighted), (k, score)| {
                    let weight = (*score - max).exp();
                    (sum + weight, weighted + weight * value(k, head))
                });
        weighted / sum
    }

    /// The causal check at `G` query groups a KV head, each query `gain` times `query_value`,
    /// against the stable softmax of those F32 scores.
    async fn attends_causally<G: AxisName>(
        (device, masks): (&mut Device, &Masks<Windows>),
        gain: f32,
    ) {
        let cases = [
            (128, 0),
            (256, 0),
            (896, 0),
            (1024, 0),
            (1024, 1024),
            (128, 3000),
            (384, 1100),
            (1024, 2100),
            (2, 2048),
            (129, 127),
            (257, 513),
            (513, 1023),
            (641, 1024),
            (769, 2047),
            (897, 128),
            (1023, 2049),
        ];
        for (q, h) in cases {
            let got = attend::<G>((device, masks), (q, h, gain), (None, None)).await;
            for (at, got) in got.chunks_exact(Head::SIZE).enumerate() {
                let lanes = KvHeads::SIZE * G::SIZE;
                let (j, head, group) = (at / lanes, at % lanes / G::SIZE, at % G::SIZE);
                if j == q {
                    break;
                }
                let attended = reference(gain, (j, head, group), h + j + 1);
                for (channel, got) in got.iter().enumerate() {
                    let (got, want) = (got.to_f32(), attended * scale(channel));
                    assert!(
                        (got - want).abs() <= 0.004,
                        "{} groups gain={gain} q={q} h={h} row={j} head={head} group={group} \
                         channel={channel}: {got} != {want}",
                        G::SIZE
                    );
                }
            }
        }
    }
}
