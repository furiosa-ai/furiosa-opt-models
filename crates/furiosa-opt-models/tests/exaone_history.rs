//! Four-chip GQA histories that cross the 512-token partition boundary.
//! Query group zero takes the mean. The remaining groups use unequal scores
//! to check that a partition's contribution accounts for its softmax mass.
#![cfg(feature = "test-support")]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]
use std::marker::PhantomData;

use furiosa_opt_models::Op;
use furiosa_opt_models::models::decoder::attention::exaone_moe::{
    Chips, Groups, Head, LocalKvHeads as Kv, Windows,
};
use furiosa_opt_models::ops::{
    attention::{
        Attention, geometry,
        gqa::{Cache, DIRECT_ROWS, Stream},
    },
    index::table::BlockIndex,
};
use furiosa_opt_models::specialize::attention::Strategy;
use furiosa_opt_models::tensor::{
    axis::Rows,
    cache::{Block, Blocks, KeyValue},
    scalar::F32,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;

type Pool = Blocks<Kv, Head, bf16, Chips>;
type Query<R> = HbmTensor<bf16, Chips, m![R, Kv, Groups, Head]>;
type Gqa = Attention<
    PhantomData<(Kv, Groups, Head)>,
    F32<{ geometry::scale(Head::SIZE) }>,
    { Strategy::Windows },
>;
#[device(chip = 4)]
fn history<R: AxisName>(
    device: &mut Device,
    query: &Query<R>,
    pool: &Pool,
    pages: &Stream<R, Windows, Chips>,
) -> Query<R> {
    let rest = pages.rest.extent::<m![Windows]>();
    if const { R::SIZE == 128 } {
        Gqa::default().global_prefill(device, query, pool, pages, rest, true)
    } else {
        Gqa::default().forward(device, (query, pool, pages, rest))
    }
}

async fn upload<D: MaterializableScalar, S: M>(
    device: &mut Device,
    values: Vec<D>,
) -> HbmTensor<D, Chips, S> {
    HostTensor::<D, m![{ Chips }, { S }]>::from_vec(values.repeat(4))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn masked_history_over_mixed_lengths() {
    check::<Rows<1>>(&[4097]).await;
    check::<Rows<1>>(&[262144]).await;
    check::<Rows<4>>(&[128, 4097, 262143, 262144]).await;
    check::<Rows<2>>(&[1, 513]).await;
    check::<Rows<4>>(&[511, 512, 2560, 2561]).await;
    check::<Rows<8>>(&[1, 16, 127, 128, 129, 511, 512, 2049]).await;
    check::<Rows<16>>(&[
        1, 16, 17, 127, 128, 129, 496, 511, 512, 513, 640, 1023, 1024, 1200, 2000, 2175,
    ])
    .await;
    // A whole 128-row prefill tile shares physical page lists within
    // each lane, but every row has a different final visible token.
    let prompt: Vec<_> = (2049..=2176).collect();
    check::<Rows<128>>(&prompt).await;
    // Adjacent lanes, groups and both prefill tiles have independent page lists.
    let ragged: Vec<_> = (0..256).map(|i| (i * 1031) % 1600 + 1).collect();
    check::<Rows<32>>(&ragged[..32]).await;
    check::<Rows<64>>(&ragged[..64]).await;
    check::<Rows<256>>(&ragged).await;
    let mut wide: Vec<_> = (0..64).map(|i| (i * 1049 + 511) % 8192 + 1).collect();
    wide[..8].copy_from_slice(&[1, 511, 512, 513, 2560, 2561, 4097, 8192]);
    check::<Rows<32>>(&wide[..32]).await;
    check::<Rows<64>>(&wide).await;
    wide[14] = 262143;
    wide[17] = 262144;
    check::<Rows<32>>(&wide[..32]).await;
    check::<Rows<64>>(&wide).await;
}

async fn check<R: AxisName>(lengths: &[usize]) {
    assert_eq!(R::SIZE, lengths.len());
    let mut device = furiosa_opt_models::tests::open(history.topology());
    let mut entries = Vec::new();
    let longest = *lengths.iter().max().unwrap();
    // Test all 512 partitions without allocating a whole decoder cache.
    // The first 511 partitions reuse one pattern. The last partition is
    // distinct and has one prominent final key, visible only at 262144.
    let long = longest == 262144;
    // Only shared prefill reuses a lane's physical history across rows.
    let lane = |row: usize| if R::SIZE == 128 { row % 16 } else { row };
    let physical = |row: usize, position: usize| {
        if long {
            position % 512 + usize::from(position >= 262144 - 512) * 512
        } else {
            (position + lane(row) * Block::SIZE) % longest.next_multiple_of(Block::SIZE)
        }
    };
    let value = |position: usize, head: usize| {
        if long && position == 1023 {
            return 24.;
        }
        (position / 512 + head * 5) as f32 + (position % 16) as f32 / 16.
    };
    // Exactly representable BF16 scalars, repeated across a 128-element head.
    // The host can compute the dot product from one element. Larger partitions
    // get higher logits in alternating groups, lower logits in their neighbors.
    let key = |position: usize, head: usize| {
        if long && position == 1023 {
            return 0.75;
        }
        let offset = (position / 16 + 5 * head) % 7;
        (position / 512 * 8 + offset) as f32 / 128. - 0.125
    };
    let query_value = |row: usize, group: usize| {
        let sign = if (row + group) % 2 == 0 { 1. } else { -1. };
        sign * group as f32 / 4.
    };
    let blocks = (physical(0, longest - 1) + 1).div_ceil(Block::SIZE);
    for block in (0..blocks).rev() {
        let values = (0..Block::SIZE * KeyValue::SIZE * Kv::SIZE * Head::SIZE)
            .map(|i| {
                let row = i / Head::SIZE / Kv::SIZE;
                let position = block * Block::SIZE + row / 2;
                let head = i / Head::SIZE % Kv::SIZE;
                bf16::from_f32(if row % 2 == 0 {
                    key(position, head)
                } else {
                    value(position, head)
                })
            })
            .collect();
        entries.push(upload(&mut device, values).await);
    }
    let pool = Pool {
        tokens: entries.into_iter().collect(),
    };
    let query: Query<R> = upload(
        &mut device,
        (0..R::SIZE * Kv::SIZE * Groups::SIZE * Head::SIZE)
            .map(|i| {
                let group = i / Head::SIZE;
                bf16::from_f32(query_value(
                    group / Groups::SIZE / Kv::SIZE,
                    group % Groups::SIZE,
                ))
            })
            .collect(),
    )
    .await;
    // Tile reads rotate physical block order independently of mask selection.
    let mut table = vec![0; Windows::SIZE * R::SIZE * BlockIndex::SIZE];
    let stride = longest.div_ceil(Cache::SIZE) * BlockIndex::SIZE;
    for row in 0..R::SIZE {
        for block in 0..longest.div_ceil(Block::SIZE) {
            let at = if R::SIZE <= DIRECT_ROWS {
                (block / BlockIndex::SIZE * R::SIZE + row) * BlockIndex::SIZE
                    + block % BlockIndex::SIZE
            } else {
                lane(row) * stride + block
            };
            let page = physical(row, block * Block::SIZE) / Block::SIZE;
            table[at] = (blocks - 1 - page) as i32 * Pool::BLOCK_STRIDE;
        }
    }
    let start = |i: usize, len: usize| {
        if long || i % 2 == 0 || len % Cache::SIZE < 128 {
            0
        } else {
            len.saturating_sub(128)
        }
    };
    let mut lists = vec![0; Windows::SIZE * R::SIZE];
    let mut counts = lists.clone();
    let mut masks = lists.clone();
    let mut bias = vec![f32::NEG_INFINITY; (2 + R::SIZE) * Cache::SIZE];
    bias[..Cache::SIZE].fill(0.);
    let rest = (longest - 1) / Cache::SIZE;
    for window in 0..=rest {
        for (row, &len) in lengths.iter().enumerate() {
            let first = window * Cache::SIZE;
            let end = len.saturating_sub(first).min(Cache::SIZE);
            let from = start(row, len).saturating_sub(first).min(Cache::SIZE);
            let index = window * R::SIZE + row;
            lists[index] =
                ((lane(row) * stride + window * BlockIndex::SIZE) * size_of::<i32>()) as i32;
            counts[index] = end.div_ceil(Block::SIZE) as i32;
            let offset = if end == from {
                Cache::SIZE
            } else if end - from == Cache::SIZE {
                0
            } else {
                let at = (row + 2) * Cache::SIZE;
                bias[at + from..at + end].fill(0.);
                at
            };
            masks[index] = (offset * size_of::<f32>()) as i32;
        }
    }
    let pages = Stream {
        table: upload(&mut device, table).await,
        lists: upload(&mut device, lists).await,
        lengths: upload(&mut device, counts).await,
        bias: upload(&mut device, bias).await,
        masks: upload(&mut device, masks).await,
        rest: upload(&mut device, vec![rest as i32]).await,
    };
    let actual = launch(history, (&mut device, &query, &pool, &pages))
        .await
        .unwrap()
        .to_host::<m![{ Chips }, R, Kv, Groups, Head]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    for (idx, y) in actual.chunks_exact(Head::SIZE).enumerate() {
        let row = idx / Groups::SIZE / Kv::SIZE % R::SIZE;
        let head = idx / Groups::SIZE % Kv::SIZE;
        let group = idx % Groups::SIZE;
        let len = lengths[row];
        let from = start(row, len);
        // Evaluate a single softmax over
        // the complete visible interval, independently of page boundaries.
        let q = query_value(row, group) * (Head::SIZE as f32).sqrt();
        let (sum, mass) = (from..len).fold((0., 0.), |(sum, mass), i| {
            let weight = f64::from(q * key(physical(row, i), head)).exp();
            (
                sum + weight * f64::from(value(physical(row, i), head)),
                mass + weight,
            )
        });
        let mean = (sum / mass) as f32;
        let rounded = bf16::from_f32(mean).to_f32();
        // Each log-sum-exp merge is FP32. Allow one BF16 ulp at the final conversion.
        for v in y {
            assert!(
                (v.to_f32() - rounded).abs() <= rounded.abs() / 128.,
                "row {row} head {head} group {group} got {v:?}, mean {mean}"
            );
        }
    }
}
