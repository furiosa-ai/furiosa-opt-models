//! Strictly loaded two-layer H3 refiner, with synthetic sparse weights and an analytic oracle.
//!
//! The tree runs on one chip with reduced feature widths and the production 2048-row text
//! envelope. The expected output comes from the sparse checkpoint and input formulas below.

#![feature(register_tool, adt_const_params, unsized_const_params)]
#![allow(incomplete_features)]
#![register_tool(furiosa_opt)]

use furiosa_opt_models::Module;
use furiosa_opt_models::load::{Checkpoint, Context, Load, Named};
use furiosa_opt_models::models::diffusion::minimax_h3::transformer;
use furiosa_opt_models::modules::attention;
use furiosa_opt_models::ops::attention::flash::{KeyCount, Span as KeySpan, Visible};
use furiosa_opt_models::ops::index::packed::Span;
use furiosa_opt_models::tensor::{
    memory::Hbm,
    parallel::{Parallel, Parallelism},
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use safetensors::Dtype;
use std::collections::BTreeMap;

axes![Width = 256, Attended = 512, Expanded = 512, Spans = 3];
type Envelope = Span<2048, 2048>;
type Placement = Parallel<1>;
type Chips = <Placement as Parallelism>::Chip;
type Hidden = HbmTensor<bf16, Chips, m![Envelope, Width]>;
type Mask = Visible<Spans, Chips>;
type Model<X = Hbm> = Named<
    "transformer.token_refiner",
    transformer::Refiner<Width, Attended, Expanded, X, Placement>,
>;
type QkvState = ((), ((), (), ()));
type LayerState = ((QkvState, ()), ((), ((), ())));
type State = ([LayerState; 2], ());
const LIMIT: f64 = 1e-2;
const KEY_ROWS: usize = Spans::SIZE * KeySpan::SIZE;

#[device(chip = 1)]
fn refine(
    device: &mut Device,
    model: &Model<&Hbm>,
    input: Hidden,
    mask: &Mask,
    bound: &KeyCount<Spans, Chips>,
) -> Hidden {
    let mut state: State = Default::default();
    model.forward(
        device,
        &attention::Context {
            positions: (),
            write: (),
            read: (mask, bound),
        },
        &mut state,
        input,
    )
}

fn rounded(value: f64) -> f64 {
    f64::from(bf16::from_f32(value as f32).to_f32())
}

fn gain(column: usize, stage: usize) -> f64 {
    0.75 + ((column + 3 * stage) % 7) as f64 / 32.
}

fn source(channel: usize, stage: usize) -> usize {
    (channel * 7 + stage * 19 + 3) % Width::SIZE
}

fn score_feature(layer: usize, head: usize, term: usize) -> usize {
    (layer * 7 + head * 17 + term * 11) % Width::SIZE
}

fn score_value(value: f64) -> f64 {
    rounded(value / (value * value / 128. + f64::from(1e-5f32)).sqrt())
}

const ROW_PERIOD: usize = 29;

fn input(row: usize, column: usize, valid: usize) -> f64 {
    let base = ((row * 3 + column * 7) % ROW_PERIOD) as f64 / 32. - 7. / 16.;
    rounded(base + if row < valid { 0. } else { 8. })
}

fn put(cp: &mut Checkpoint, name: &str, shape: &[usize], values: Vec<bf16>) {
    cp.insert(name, Dtype::BF16, shape, bf16::to_buf(&values))
        .unwrap();
}

fn checkpoint() -> Checkpoint {
    let mut cp = Checkpoint::default();
    let zero = bf16::from_f32(0.);
    for layer in 0..2 {
        let prefix = format!("transformer.token_refiner.blocks.{layer}");
        // Checkpoint order is [head, term, channel, input]. One signed feature
        // in each Q and K head makes scores depend on both the query and key.
        let mut qkv = vec![zero; 3 * Attended::SIZE * Width::SIZE];
        for head in 0..Attended::SIZE / 128 {
            for term in 0..2 {
                qkv[(head * 3 + term) * 128 * Width::SIZE + score_feature(layer, head, term)] =
                    bf16::from_f32(1.);
            }
        }
        for channel in 0..Attended::SIZE {
            let out = (channel / 128 * 3 + 2) * 128 + channel % 128;
            qkv[out * Width::SIZE + source(channel, layer)] = bf16::from_f32(0.5);
        }
        put(
            &mut cp,
            &format!("{prefix}.attn.qkv_proj.weight"),
            &[3 * Attended::SIZE, Width::SIZE],
            qkv,
        );
        let mut output = vec![zero; Width::SIZE * Attended::SIZE];
        for column in 0..Width::SIZE {
            output[column * Attended::SIZE + column] = bf16::from_f32(0.25);
            output[column * Attended::SIZE + column + Width::SIZE] = bf16::from_f32(-0.125);
        }
        put(
            &mut cp,
            &format!("{prefix}.attn.out_proj.weight"),
            &[Width::SIZE, Attended::SIZE],
            output,
        );
        for name in ["q_norm", "k_norm"] {
            cp.insert(
                &format!("{prefix}.attn.{name}.weight"),
                Dtype::F32,
                &[128],
                f32::to_buf(&vec![1.; 128]),
            )
            .unwrap();
        }
        for (name, stage) in [("norm1", 2 * layer), ("norm2", 2 * layer + 1)] {
            put(
                &mut cp,
                &format!("{prefix}.{name}.weight"),
                &[Width::SIZE],
                (0..Width::SIZE)
                    .map(|column| bf16::from_f32(gain(column, stage) as f32))
                    .collect(),
            );
        }
        let mut up = vec![zero; 2 * Expanded::SIZE * Width::SIZE];
        for channel in 0..Expanded::SIZE {
            up[channel * Width::SIZE + source(channel, layer + 2)] = bf16::from_f32(0.5);
            up[(Expanded::SIZE + channel) * Width::SIZE + source(channel, layer + 4)] =
                bf16::from_f32(-0.25);
        }
        put(
            &mut cp,
            &format!("{prefix}.mlp.fc1.weight"),
            &[2 * Expanded::SIZE, Width::SIZE],
            up,
        );
        let mut down = vec![zero; Width::SIZE * Expanded::SIZE];
        for column in 0..Width::SIZE {
            down[column * Expanded::SIZE + column] = bf16::from_f32(0.5);
            down[column * Expanded::SIZE + column + Width::SIZE] = bf16::from_f32(-0.25);
        }
        put(
            &mut cp,
            &format!("{prefix}.mlp.fc2.weight"),
            &[Width::SIZE, Expanded::SIZE],
            down,
        );
    }
    put(
        &mut cp,
        "transformer.token_refiner.final_norm.weight",
        &[Width::SIZE],
        (0..Width::SIZE)
            .map(|column| bf16::from_f32(gain(column, 4) as f32))
            .collect(),
    );
    cp
}

fn normalize(values: &[f64], stage: usize) -> Vec<f64> {
    let mut result = Vec::with_capacity(values.len());
    for row in values.chunks_exact(Width::SIZE) {
        let inverse = (row.iter().map(|x| x * x).sum::<f64>() / Width::SIZE as f64
            + f64::from(1e-5f32))
        .sqrt()
        .recip();
        result.extend(
            row.iter()
                .enumerate()
                .map(|(column, value)| rounded(value * inverse * gain(column, stage))),
        );
    }
    result
}

// Analytic sparse projections and softmax over the visible rows. Periodic inputs
// let us count identical keys and share expected attention between identical queries.
fn oracle(valid: usize) -> Vec<f64> {
    let mut hidden: Vec<_> = (0..Envelope::SIZE)
        .flat_map(|row| (0..Width::SIZE).map(move |column| input(row, column, valid)))
        .collect();
    for layer in 0..2 {
        let normalized = normalize(&hidden, 2 * layer);
        let keys = valid.min(ROW_PERIOD);
        let repetitions: Vec<_> = (0..keys)
            .map(|row| (valid - 1 - row) / ROW_PERIOD + 1)
            .collect();
        let heads = Attended::SIZE / 128;
        let class_rows = (0..keys).chain(valid..(valid + ROW_PERIOD).min(Envelope::SIZE));
        let values: Vec<Vec<_>> = (0..keys)
            .map(|key| {
                (0..Attended::SIZE)
                    .map(|channel| {
                        rounded(0.5 * normalized[key * Width::SIZE + source(channel, layer)])
                    })
                    .collect()
            })
            .collect();
        let attention: BTreeMap<_, _> = class_rows
            .map(|query| {
                let mean: Vec<_> = (0..heads)
                    .flat_map(|head| {
                        let q = score_value(
                            normalized[query * Width::SIZE + score_feature(layer, head, 0)],
                        );
                        let weights: Vec<_> = (0..keys)
                            .map(|key| {
                                let k = score_value(
                                    normalized[key * Width::SIZE + score_feature(layer, head, 1)],
                                );
                                repetitions[key] as f64 * (q * k / 128_f64.sqrt()).exp()
                            })
                            .collect();
                        let total = weights.iter().sum::<f64>();
                        let values = &values;
                        (0..128).map(move |lane| {
                            rounded(
                                weights
                                    .iter()
                                    .zip(values)
                                    .map(|(weight, row)| weight * row[head * 128 + lane])
                                    .sum::<f64>()
                                    / total,
                            )
                        })
                    })
                    .collect();
                let output: Vec<_> = (0..Width::SIZE)
                    .map(|column| rounded(0.25 * mean[column] - 0.125 * mean[column + Width::SIZE]))
                    .collect();
                (query, output)
            })
            .collect();
        for (query, row) in hidden.chunks_exact_mut(Width::SIZE).enumerate() {
            let class = if query < valid {
                query % ROW_PERIOD
            } else {
                valid + (query - valid) % ROW_PERIOD
            };
            for (value, output) in row.iter_mut().zip(&attention[&class]) {
                *value = rounded(*value + output);
            }
        }
        let normalized = normalize(&hidden, 2 * layer + 1);
        for (row, n) in hidden
            .chunks_exact_mut(Width::SIZE)
            .zip(normalized.chunks_exact(Width::SIZE))
        {
            let products: Vec<_> = (0..Expanded::SIZE)
                .map(|channel| {
                    let gate = rounded(0.5 * n[source(channel, layer + 2)]);
                    let up = rounded(-0.25 * n[source(channel, layer + 4)]);
                    rounded(rounded(gate / (1. + (-gate).exp())) * up)
                })
                .collect();
            for (column, value) in row.iter_mut().enumerate() {
                *value = rounded(
                    *value
                        + rounded(0.5 * products[column] - 0.25 * products[column + Width::SIZE]),
                );
            }
        }
    }
    normalize(&hidden, 4)
}

#[tokio::test(flavor = "current_thread")]
async fn loaded_two_layer_refiner_matches_analytic_values() {
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).unwrap();
    let model: Model = checkpoint().load(&mut device).unwrap();
    let view = Model::<&Hbm>::load(&mut Context::new(None), &model).unwrap();
    let mut mask = Mask::alloc(&device).unwrap();
    let bound = KeyCount::upload(&mut device, KEY_ROWS).await.unwrap();
    for valid in [128, 2048, 129, 1, 128] {
        let hidden: Hidden = HostTensor::<bf16, m![{ Chips }, Envelope, Width]>::from_vec(
            (0..Envelope::SIZE).flat_map(|row| {
                (0..Width::SIZE).map(move |column| bf16::from_f32(input(row, column, valid) as f32))
            }),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        HostTensor::<bf16, m![{ Chips }, Spans, KeySpan]>::from_vec(
            (0..KEY_ROWS).map(|at| bf16::from_f32(if at < valid { 1. } else { 0. })),
        )
        .to_hbm(&mut device.pdma)
        .output(&mut mask)
        .await
        .unwrap();
        let result = launch(refine, (&mut device, &view, hidden, &mask, &bound))
            .await
            .unwrap()
            .to_host::<m![{ Chips }, Envelope, Width]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let expected = oracle(valid);
        assert_eq!(result.len(), expected.len());
        let mut worst = 0_f64;
        for (row, reference) in result
            .chunks_exact(Width::SIZE)
            .zip(expected.chunks_exact(Width::SIZE))
        {
            let error = row
                .iter()
                .zip(reference)
                .map(|(got, want)| (f64::from(got.to_f32()) - want).powi(2))
                .sum::<f64>();
            let norm = reference.iter().map(|x| x * x).sum::<f64>();
            assert!(row.iter().all(|value| value.to_f32().is_finite()));
            let relative = (error / norm).sqrt();
            worst = worst.max(relative);
            assert!(
                relative < LIMIT,
                "valid={valid} row-relative RMS={relative}, first values {:?}, expected {:?}",
                &row[..16],
                &reference[..16]
            );
        }
        eprintln!(
            "two_layer_refiner valid={valid} worst_row_relative_rms={worst:.9} limit={LIMIT}"
        );
    }
}
