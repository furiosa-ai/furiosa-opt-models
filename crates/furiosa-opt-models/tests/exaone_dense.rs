//! The first K-EXAONE decoder layer on the pinned checkpoint, compared against
//! the PyTorch calculation from scripts/exaone_dense_reference.py.
#![cfg(feature = "test-support")]
#![feature(register_tool, adt_const_params, unsized_const_params)]
#![register_tool(furiosa_opt)]

use furiosa_opt_models::load::{Checkpoint, Named};
use furiosa_opt_models::models::Family;
use furiosa_opt_models::models::decoder::attention::exaone_moe::{Chips, *};
use furiosa_opt_models::ops::{
    attention::gqa::{self, Pages, Stream},
    index::table::BlockIndex,
    rotary::Rotation,
};
use furiosa_opt_models::tensor::{
    axis::{Rows, Single},
    cache::{Block, Blocks},
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use std::{env, fs, path::Path};

type Pool = Blocks<LocalKvHeads, Head, bf16, Chips>;
type Block0 = Layer<Mlp<Dense, DenseLocal>>;
type HiddenRows<R> = HbmTensor<bf16, Chips, m![R, Hidden]>;

#[device(chip = 4)]
fn dense<R: AxisName>(
    device: &mut Device,
    first: &Block0,
    context: &Input<R, Single>,
    cache: &mut Pool,
    rows: HiddenRows<R>,
) -> HiddenRows<R> {
    first.forward(device, context, cache, rows, true, 0)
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

async fn pages<R: AxisName, W: AxisName>(
    device: &mut Device,
    cached: usize,
    span: usize,
) -> Pages<R, W, Chips> {
    let mut blocks = vec![0; R::SIZE * W::SIZE * BlockIndex::SIZE];
    let mut lengths = vec![0; W::SIZE * R::SIZE];
    let mut mask = vec![f32::NEG_INFINITY; R::SIZE * W::SIZE * gqa::Cache::SIZE];
    for row in 0..R::SIZE {
        // Both chunks fit in the first 512-token partition. The local window
        // can begin inside a block, in which case its masked prefix is gathered.
        let end = cached + row + 1;
        let start = end.saturating_sub(span);
        let base = start / Block::SIZE;
        let count = end.div_ceil(Block::SIZE) - base;
        lengths[row] = count as i32;
        for b in 0..count {
            blocks[row * W::SIZE * BlockIndex::SIZE + b] = (base + b) as i32 * Pool::BLOCK_STRIDE;
        }
        let at = row * W::SIZE * gqa::Cache::SIZE;
        mask[at + start % Block::SIZE..at + end - base * Block::SIZE].fill(0.);
    }
    Pages {
        table: upload(device, blocks).await,
        lengths: upload(device, lengths).await,
        bias: upload(device, mask).await,
        rest: upload(device, vec![0]).await,
    }
}

async fn compare<R: AxisName>(
    device: &mut Device,
    first: &Block0,
    oracle: &Path,
    pool: &mut Pool,
    cached: usize,
) {
    let (low, high): (Vec<_>, Vec<_>) = (0..R::SIZE)
        .map(|i| Rotation::<Head>::coefficients(cached + i, THETA))
        .unzip();
    let context = Input::<R, Single> {
        ids: upload(device, vec![0; R::SIZE]).await,
        rotation: Rotation {
            low: upload(device, low.concat()).await,
            high: upload(device, high.concat()).await,
        },
        slots: upload(
            device,
            (0..R::SIZE)
                .map(|r| (cached + r) as i32 * Pool::ROW_STRIDE)
                .collect(),
        )
        .await,
        sliding: pages(device, cached, 128).await,
        // Only the sliding path runs on the first layer.
        full: Stream {
            table: upload(device, vec![0; Windows::SIZE * R::SIZE * BlockIndex::SIZE]).await,
            lists: upload(device, vec![0; Windows::SIZE * R::SIZE]).await,
            lengths: upload(device, vec![0; Windows::SIZE * R::SIZE]).await,
            bias: upload(device, vec![0.; (R::SIZE + 2) * gqa::Cache::SIZE]).await,
            masks: upload(device, vec![0; Windows::SIZE * R::SIZE]).await,
            rest: upload(device, vec![0]).await,
        },
        shared_local_prefix: upload(device, vec![i32::from(matches!(R::SIZE, 128 | 256))]).await,
        shared_prefix: upload(device, vec![0]).await,
        keep: upload(device, vec![0]).await,
        live: upload(device, vec![R::SIZE as i32]).await,
    };
    let read = |name: &str| {
        fs::read(oracle.join(name))
            .unwrap()
            .chunks_exact(2)
            .skip(cached * Hidden::SIZE)
            .take(R::SIZE * Hidden::SIZE)
            .map(bf16::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let rows: HiddenRows<R> = upload(device, read("inputs.bf16")).await;
    let expected = read("hidden.bf16");
    let output = launch(dense, (&mut *device, first, &context, pool, rows))
        .await
        .unwrap()
        .to_host::<m![{ Chips }, R, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let mut worst = 1.0_f64;
    for (r, values) in output.chunks_exact(Hidden::SIZE).enumerate() {
        let reference = &expected[r % R::SIZE * Hidden::SIZE..][..Hidden::SIZE];
        let dot = |x: &[bf16], y: &[bf16]| {
            x.iter()
                .zip(y)
                .map(|(a, b)| f64::from(a.to_f32()) * f64::from(b.to_f32()))
                .sum::<f64>()
        };
        let cosine =
            dot(reference, values) / (dot(reference, reference) * dot(values, values)).sqrt();
        // The oracle rounds at the whole projection. The device rounds four
        // partials first. Allow a relative RMS error of roughly 4.5 percent.
        assert!(
            cosine > 0.999,
            "{cached} cached, row {r} of {}: cosine {cosine}",
            R::SIZE
        );
        worst = worst.min(cosine);
    }
    println!(
        "{cached} cached, {} rows: minimum hidden cosine = {worst:.8}",
        R::SIZE
    );
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires the pinned checkpoint and EXAONE_DENSE_ORACLE"]
async fn dense_matches_torch() {
    let oracle = env::var("EXAONE_DENSE_ORACLE").unwrap();
    let oracle = Path::new(&oracle);
    let mut source = Checkpoint::new(env::var("EXAONE_CHECKPOINT").unwrap(), None).unwrap();
    Size::parse(source.config()).unwrap();
    for name in source.names() {
        if !name.starts_with("model.layers.0.") {
            source.remove(&name);
        }
    }
    let mut device = furiosa_opt_models::tests::open(dense.topology());
    let first = source
        .load::<Named<"model.layers.0", Block0>>(&mut device)
        .unwrap();
    let mut pool =
        Pool::from_buffers([
            HbmBuffer::alloc(&mut device, 16 * Pool::BLOCK_STRIDE as usize).unwrap(),
        ])
        .unwrap();
    // Re-evaluating a prefix writes the same slots. The final 256-row call
    // at offset zero leaves the complete prefix available to the second pass.
    for cached in [0, 128] {
        compare::<Rows<1>>(&mut device, &first.0, oracle, &mut pool, cached).await;
        compare::<Rows<4>>(&mut device, &first.0, oracle, &mut pool, cached).await;
        compare::<Rows<16>>(&mut device, &first.0, oracle, &mut pool, cached).await;
        compare::<Rows<128>>(&mut device, &first.0, oracle, &mut pool, cached).await;
        if cached == 0 {
            compare::<Rows<256>>(&mut device, &first.0, oracle, &mut pool, cached).await;
        }
    }
}
