//! Decode attention of rows that share a launch's waves, against a host softmax.

#![feature(register_tool, proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::functional::attention::full::paged::{
    Items, Packing, ReachRows, Tiling, Waves, WideTime64,
};
use furiosa_opt_kernels::modules::attention::dot_product::DotProduct;
use furiosa_opt_kernels::tensor::cache::{Block, Blocks, KeyValue};
use furiosa_opt_kernels::tensor::scalar::F32;
use furiosa_opt_kernels::tests::open;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBufferSlice, launch};
use std::f32::consts::FRAC_1_SQRT_2;
use std::marker::PhantomData;

axes![Row = 64, KvHeads = 8, Groups = 2, Head = 128];

type Cache = Blocks<KvHeads, Head, Block, f8e4m3>;
type Record = m![Block, KeyValue, KvHeads, Head];
type Queries = m![Row, { Symbol<Channels> }];
type Work = Items<KvHeads, Groups, Head, Waves<32>, m![1], WideTime64, f8e4m3>;

/// Every (KV head, group)'s channels of a row.
#[derive(Clone, Debug)]
struct Channels;

impl AxisName for Channels {
    const NAME: Ident = Ident::new("Channels");
    const SIZE: usize = <m![KvHeads, Groups, Head]>::SIZE;
}

/// `1 / sqrt(Head)`.
const SCALE: f32 = FRAC_1_SQRT_2 / 8.0;
/// Keys of the rows that fill every wave, and of the rows whose one block is in the last.
const LONG: usize = 2048;
const SHORT: usize = 16;
/// The histories the long rows read in turn; every short row has its own after them.
const HISTORIES: usize = 4;

#[device(chip = 1)]
fn attend(
    device: &mut Device,
    query: &HbmTensor<bf16, m![1], Queries>,
    cache: &Cache,
    items: &Work,
) -> HbmTensor<bf16, m![1], Queries> {
    DotProduct::<PhantomData<(KvHeads, Groups, Head)>, F32<{ SCALE.to_bits() as usize }>>::default()
        .forward(device, (query, cache, items))
}

/// The history row `row` reads, its first block and its keys: long rows alternate with short ones.
fn history(row: usize) -> (usize, usize, usize) {
    const BLOCKS: usize = LONG / Block::SIZE;
    match row % 2 {
        0 => (row / 2 % HISTORIES, row / 2 % HISTORIES * BLOCKS, LONG),
        _ => (HISTORIES + row / 2, HISTORIES * BLOCKS + row / 2, SHORT),
    }
}

/// Exact in BF16.
fn query(row: usize, head: usize, group: usize) -> f32 {
    0.5 + (row % 8) as f32 / 8.0 + group as f32 / 4.0 - head as f32 / 8.0
}

/// Token `token`'s key or value on every channel, exact in FP8 E4M3; the highest keys of a history
/// lie in different waves.
fn record(history: usize, token: usize, kind: usize, head: usize) -> f32 {
    match kind {
        0 => ((token * 3 + token / 256 + head + history) % 15) as f32 / 16.0 - 0.4375,
        _ => ((token * 5 + token / 256 * 3 + head * 7 + history) % 15) as f32 / 8.0 - 0.875,
    }
}

/// The f64 softmax of a row over its keys.
fn attended(row: usize, head: usize, group: usize) -> f64 {
    let (history, _, keys) = history(row);
    let score = |token| {
        let product = query(row, head, group) * record(history, token, 0, head);
        f64::from(product) * Head::SIZE as f64 * f64::from(SCALE)
    };
    let top = (0..keys).map(score).fold(f64::NEG_INFINITY, f64::max);
    let (sum, mass) = (0..keys).fold((0.0, 0.0), |(sum, mass), token| {
        let weight = (score(token) - top).exp();
        let value = f64::from(record(history, token, 1, head));
        (sum + weight * value, mass + weight)
    });
    sum / mass
}

/// A row whose keys start in a later wave than another's attends as if it were alone: the waves
/// before its first key carry nothing.
#[tokio::test(flavor = "current_thread")]
async fn attends_rows_whose_first_waves_are_empty() {
    let (mut segments, mut ids) = (Vec::new(), Vec::new());
    for row in 0..Row::SIZE {
        let (_, first, keys) = history(row);
        let blocks = keys.div_ceil(Block::SIZE);
        segments.push([row, 1, keys - 1, ids.len(), blocks].map(|word| word as i32));
        ids.extend((0..blocks.next_multiple_of(16)).map(|b| (first + b.min(blocks - 1)) as i32));
    }
    let packing = Packing::<f8e4m3>::new_records::<
        KvHeads,
        Groups,
        Head,
        Waves<32>,
        ReachRows<Row>,
        WideTime64,
    >(&segments, &ids, Tiling::Adaptive);
    let reads: Vec<_> = packing.reads().collect();
    let [(groups, _), (waves, _), ..] = reads.last_chunk::<9>().unwrap();
    assert_eq!(
        (*groups, *waves),
        (&[1][..], &[8][..]),
        "one group of slots over eight waves"
    );

    let mut device = open(attend.topology());
    let mut buffers = Vec::new();
    for (words, capacity) in reads {
        let mut buffer = HbmBuffer::alloc(&device, capacity * size_of::<i32>()).unwrap();
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let to = buffer.slice_mut(.., ..bytes.len()).unwrap();
        let copy = [(HostBufferSlice::from(&bytes[..]), to)];
        device.pdma.to_hbm(copy).await.unwrap();
        buffers.push(buffer);
    }
    let mut buffers = buffers.into_iter();
    let items = Work::bind(|| Ok(buffers.next().unwrap())).unwrap();

    let blocks = (0..HISTORIES)
        .flat_map(|history| (0..LONG / Block::SIZE).map(move |block| (history, block)))
        .chain((HISTORIES..HISTORIES + Row::SIZE / 2).map(|history| (history, 0)));
    let records: Vec<_> = blocks
        .flat_map(|(history, block)| {
            (0..Record::SIZE).map(move |at| {
                let (head, kind) = (at / Head::SIZE % 8, at / (8 * Head::SIZE) % 2);
                let token = block * Block::SIZE + at / (16 * Head::SIZE);
                f8e4m3::from_f32(record(history, token, kind, head))
            })
        })
        .collect();
    let storage = HostBufferSlice::from(&f8e4m3::to_buf(&records))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    // SAFETY: every history lies in the blocks written above.
    let cache = unsafe { Cache::from_buffers([storage]) }.unwrap();
    let queries = (0..Queries::SIZE).map(|at| {
        let (row, lane) = (at / Channels::SIZE, at % Channels::SIZE / Head::SIZE);
        bf16::from_f32(query(row, lane / 2, lane % 2))
    });
    let queries = HostTensor::<bf16, Queries>::from_vec(queries);
    let queries = queries.to_hbm(&mut device.pdma).await.unwrap();

    let output = launch(attend, (&mut device, &queries, &cache, &items))
        .await
        .unwrap()
        .to_host::<Queries>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    for (at, found) in output.chunks_exact(Head::SIZE).enumerate() {
        let (row, head, group) = (at / 16, at / 2 % 8, at % 2);
        let want = attended(row, head, group);
        for found in found.iter().map(|value| f64::from(value.to_f32())) {
            assert!(
                (found - want).abs() <= 1.0 / 128.0,
                "row {row} ({} keys) head {head} group {group}: {found} != {want}",
                history(row).2
            );
        }
    }
}
