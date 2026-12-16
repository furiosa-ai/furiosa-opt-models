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
        gqa::{Cache, Pages},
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
    pages: &Pages<R, Windows, Chips>,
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
    check::<Rows<16>>(&[
        1, 16, 17, 127, 128, 129, 496, 511, 512, 513, 640, 1023, 1024, 1200, 2000, 2175,
    ])
    .await;
    // A whole 128-row prefill tile shares physical page lists within
    // each lane, but every row has a different final visible token.
    let prompt: Vec<_> = (2049..=2176).collect();
    check::<Rows<128>>(&prompt).await;
}

async fn check<R: AxisName>(lengths: &[usize]) {
    assert_eq!(R::SIZE, lengths.len());
    let mut device = furiosa_opt_models::tests::open(history.topology());
    let mut entries = Vec::new();
    let value = |position: usize, head: usize| {
        (position / 512 + head * 5) as f32 + (position % 16) as f32 / 16.
    };
    // Exactly representable BF16 scalars, repeated across a 128-element head.
    // The host can compute the dot product from one element. Larger partitions
    // get higher logits in alternating groups, lower logits in their neighbors.
    let key = |position: usize, head: usize| {
        let offset = (position / 16 + 5 * head) % 7;
        (position / 512 * 8 + offset) as f32 / 128. - 0.125
    };
    let query_value = |row: usize, group: usize| {
        let sign = if (row + group) % 2 == 0 { 1. } else { -1. };
        sign * group as f32 / 4.
    };
    let blocks = 2176 / Block::SIZE;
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
    let table = (0..R::SIZE)
        .flat_map(|_| {
            (0..Windows::SIZE * BlockIndex::SIZE)
                .map(|block| blocks.saturating_sub(block + 1) as i32 * Pool::BLOCK_STRIDE)
        })
        .collect();
    let counts = (0..Windows::SIZE)
        .flat_map(|w| {
            lengths.iter().copied().map(move |len: usize| {
                len.saturating_sub(w * Cache::SIZE)
                    .min(Cache::SIZE)
                    .div_ceil(Block::SIZE) as i32
            })
        })
        .collect();
    // Interleave full and sliding intervals so adjacent lanes cannot share a mask.
    let start = |i: usize, len: usize| {
        if i % 2 == 0 {
            0
        } else {
            len.saturating_sub(128)
        }
    };
    let bias = lengths
        .iter()
        .copied()
        .enumerate()
        .flat_map(|(row, len)| {
            (0..Windows::SIZE * Cache::SIZE).map(move |i| {
                if (start(row, len)..len).contains(&i) {
                    0.
                } else {
                    f32::NEG_INFINITY
                }
            })
        })
        .collect();
    let pages = Pages {
        table: upload(&mut device, table).await,
        lengths: upload(&mut device, counts).await,
        bias: upload(&mut device, bias).await,
        rest: upload(&mut device, vec![4]).await,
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
        // The logits lie between -4 and 4. Evaluate a single softmax over
        // the complete visible interval, independently of page boundaries.
        let q = query_value(row, group) * (Head::SIZE as f32).sqrt();
        let (sum, mass) = (from..len).fold((0., 0.), |(sum, mass), i| {
            let weight = (q * key(i, head)).exp();
            (sum + weight * value(i, head), mass + weight)
        });
        let mean = sum / mass;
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
