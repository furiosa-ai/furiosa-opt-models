//! Numerical contracts across the four chips of the K-EXAONE decoder.
#![cfg(feature = "test-support")]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]
use furiosa_opt_models::Op;
use furiosa_opt_models::modules::feedforward::moe::TopK;
use furiosa_opt_models::ops::linear::Linear;
use furiosa_opt_models::ops::linear::exaone::{Router, Routes, Tokens};
use furiosa_opt_models::tensor::axis::Eight;
use furiosa_opt_models::tensor::form::Weight;
use furiosa_opt_models::tensor::form::exaone::{Chips, Count as E};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;

use furiosa_opt_models::modules::feedforward::exaone::Routed;
use furiosa_opt_models::tensor::axis::Single;
use furiosa_opt_models::tensor::form::exaone::{Experts, Groups, Local, Projection, Stripe};
use furiosa_opt_std::runtime::HostBuffer;

axes![Hidden = 6144, Rows = 4];

type VerifyRows = furiosa_opt_models::tensor::axis::Rows<128>;

const ACTIVE: [usize; 8] = [0, 1, 7, 15, 24, 65, 122, 127];
type TestRows = furiosa_opt_models::tensor::axis::Rows<128>;

#[device(chip = 4)]
fn routed<R: AxisName>(
    device: &mut Device,
    router: &Router<Hidden>,
    input: &Tokens<R, Hidden>,
) -> Routes<R> {
    router.forward(device, input)
}

async fn replicated<D: MaterializableScalar, V: M>(
    device: &mut Device,
    values: &[D],
) -> HbmTensor<D, Chips, V> {
    HostTensor::<D, m![{ Chips }, { V }]>::from_vec(values.repeat(4))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

// Each row selects its own column from the gate. Columns exercise exact ties, all-negative
// biased scores and very close scores whose ordering BF16 would lose.
#[tokio::test(flavor = "current_thread")]
async fn biased_selection_uses_unbiased_weights() {
    let mut device = furiosa_opt_models::tests::open(routed.topology());
    // The short path splits the candidate axis. Exercise it with both
    // widths and retain the unsplit comparison at four rows.
    check_selection::<Single>(&mut device).await;
    check_selection::<furiosa_opt_models::tensor::axis::Rows<2>>(&mut device).await;
    check_selection::<Rows>(&mut device).await;
}

async fn check_selection<R: AxisName>(device: &mut Device) {
    let mut weight = vec![bf16::from_f32(0.); E::SIZE * Hidden::SIZE];
    let mut x = vec![bf16::from_f32(0.); R::SIZE * Hidden::SIZE];
    let mut bias = vec![-2f32; E::SIZE];
    let mut expected = Vec::new();
    bias[123] = -1.75;
    bias[25] = -1.875;
    bias[120] = -1.9999;
    for r in 0..R::SIZE {
        x[r * Hidden::SIZE + r] = bf16::from_f32(1.);
        let mut scores = Vec::new();
        for e in 0..E::SIZE {
            let logit = bf16::from_f32(match r {
                0 => 0.0,
                1 => ((e * 29) % 129) as f32 / 32. - 2.,
                2 => -4.,
                _ => {
                    if e > 115 {
                        (e as f32 - 120.) / 512.
                    } else {
                        -6.
                    }
                }
            });
            weight[e * Hidden::SIZE + r] = logit;
            let score = 1. / (1. + (-logit.to_f32()).exp());
            scores.push((
                score + bias[e],
                e as i32,
                f32::from_bits(score.to_bits() & 0xffff_0000),
            ));
        }
        scores.sort_by(|a, b| b.0.total_cmp(&a.0));
        let total = scores[..8].iter().map(|v| v.2).sum::<f32>() + 1e-20;
        expected.extend(
            scores[..8]
                .iter()
                .map(|v| (v.1, bf16::from_f32(v.2 / total * 2.5).to_f32())),
        );
    }
    let mut router = Router {
        gate: Linear::new(Weight::new(replicated(device, &weight).await)),
        e_score_correction_bias: replicated(device, &bias).await,
        order: TopK::new(replicated(device, &(0..E::SIZE as i32).rev().collect::<Vec<_>>()).await),
    };
    let input: Tokens<R, Hidden> = replicated(device, &x).await;
    let (ids, weights) = launch(routed, (&mut *device, &router, &input))
        .await
        .unwrap();
    let ids = ids
        .to_host::<m![{ Chips }, R, Eight]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let weights = weights
        .to_host::<m![{ Chips }, R, Eight]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    for (i, (&id, &weight)) in ids.iter().zip(&weights).enumerate() {
        let (want, probability) = expected[i % expected.len()];
        assert_eq!(id, want, "slot {i}: {ids:?}");
        assert_eq!(weight, probability, "slot {i}");
    }

    // With zero logits the sigmoid is 0.5. The adjacent FP32 biases on
    // either side of -0.5 put three scores above zero, three at zero
    // and five tied below zero for the final two slots.
    let mut correction = vec![-1.; E::SIZE];
    for (indices, value) in [
        (&[100, 32, 5][..], (-0.5f32).next_up()),
        (&[9, 3, 7][..], -0.5),
        (&[127, 31, 8, 123, 2][..], (-0.5f32).next_down()),
    ] {
        for &id in indices {
            correction[id] = value;
        }
    }
    router.e_score_correction_bias = replicated(device, &correction).await;
    x.fill(bf16::from_f32(0.));
    let input: Tokens<R, Hidden> = replicated(device, &x).await;
    let (ids, _) = launch(routed, (&mut *device, &router, &input))
        .await
        .unwrap();
    let ids = ids
        .to_host::<m![{ Chips }, R, Eight]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    for row in ids.chunks_exact(Eight::SIZE) {
        assert_eq!(row, [5, 32, 100, 3, 7, 9, 2, 8]);
    }
}

#[device(chip = 4)]
fn mixed<R: AxisName>(
    device: &mut Device,
    block: &Routed<Hidden>,
    input: &Tokens<R, Hidden>,
) -> Tokens<R, Hidden> {
    if const { R::SIZE == 1024 } {
        block.long(device, input)
    } else {
        block.forward(device, input)
    }
}
#[device(chip = 4)]
fn verify<R: AxisName>(
    device: &mut Device,
    block: &Routed<Hidden>,
    input: &Tokens<R, Hidden>,
) -> Tokens<R, Hidden> {
    block.verify(device, input)
}

/// Sparse matrices across all four tensor-parallel shards. Every neuron reads exactly
/// one input. The chosen column exercises the first and last 16-element blocks, both
/// positions in the packed byte, and all eight selected experts.
async fn projection<I: AxisName, O: AxisName>(
    device: &mut Device,
    code: f32,
    down: bool,
) -> Projection<I, O> {
    let cells = 4 * E::SIZE * O::SIZE * I::SIZE;
    let mut codes = vec![0u8; cells / 2];
    let mut scales = vec![f8e4m3::from_f32(0.0); cells / 16];
    for chip in 0..4 {
        for &expert in &ACTIVE {
            let index = chip * E::SIZE + expert;
            for output in 0..O::SIZE {
                let column = if down {
                    output % I::SIZE
                } else if output % 2 == 0 {
                    0
                } else {
                    I::SIZE - 1
                };
                let offset = (index * O::SIZE + output) * I::SIZE + column;
                // Down codes alternate three-row strips from four bands.
                // Its scales still follow logical row order.
                let addr = if down {
                    let at = output / 768 * 768
                        + output % 192 / 3 * 12
                        + output % 768 / 192 * 3
                        + output % 3;
                    (index * O::SIZE + at) * I::SIZE + column
                } else {
                    offset
                };
                codes[addr / 2] = f4e2m1::from_f32(code).to_bits() << (4 * (addr % 2));
                let block = if down { (chip + 1) as f32 } else { 2.0 };
                let scale = if down {
                    offset / 16
                } else {
                    let slice = output / 8 * 4 + column / 1536;
                    (index * Stripe::SIZE + slice) * Groups::SIZE
                        + output % 8 * 96
                        + column % 1536 / 16
                };
                scales[scale] = f8e4m3::from_f32(block);
            }
        }
    }
    Projection {
        codes: HostTensor::<f4e2m1, m![{ Chips }, E, O, I]>::try_from(HostBuffer::from_vec(codes))
            .unwrap()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        scales: HostTensor::<f8e4m3, m![{ Chips }, E, Stripe, Groups]>::from_vec(scales)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
    }
}

async fn check_mixed<R: AxisName>(
    device: &mut Device,
    block: &Routed<Hidden>,
    select: impl Fn(usize) -> Option<usize>,
) {
    let mut x = vec![bf16::from_f32(0.); R::SIZE * Hidden::SIZE];
    for (r, row) in x.chunks_exact_mut(Hidden::SIZE).enumerate() {
        if let Some(group) = select(r) {
            row[1 + group] = bf16::from_f32(1.);
        }
        row[0] = bf16::from_f32(1. + (r % 4) as f32);
        row[Hidden::SIZE - 1] = bf16::from_f32(-1. - (r % 3) as f32);
    }
    let input: Tokens<R, Hidden> = replicated(device, &x).await;
    let start = std::time::Instant::now();
    let output = if const { matches!(R::SIZE, 32 | 64) } {
        launch(verify, (&mut *device, block, &input)).await.unwrap()
    } else {
        launch(mixed, (&mut *device, block, &input)).await.unwrap()
    };
    eprintln!("{} local MoE rows {:?}", R::SIZE, start.elapsed());
    let output = output
        .to_host::<m![{ Chips }, R, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let bf = |v| bf16::from_f32(v).to_f32();
    for (i, y) in output.iter().enumerate() {
        let chip = i / (R::SIZE * Hidden::SIZE);
        let r = (i / Hidden::SIZE) % R::SIZE;
        let x = x[r * Hidden::SIZE + if i % 2 == 0 { 0 } else { Hidden::SIZE - 1 }].to_f32();
        // gate = x, up = -x/2, down = (chip+1) * (slot+1) / 8, route = 2.5 / 8.
        let value = bf(bf(x / (1. + (-x).exp())) * (-0.5 * x));
        let expected = bf(ACTIVE
            .iter()
            .enumerate()
            .filter(|&(_, e)| select(r).is_none_or(|group| *e / 8 == group))
            .map(|(slot, _)| bf(value * (chip + 1) as f32 * (slot + 1) as f32 / 8.) * (2.5 / 8.))
            .sum());
        assert_eq!(
            y.to_f32(),
            expected,
            "chip {chip} row {r} output {}",
            i % Hidden::SIZE
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn routes_restored_experts_and_combines_local_partials() {
    let mut device = furiosa_opt_models::tests::open(mixed.topology());
    let mut bias = vec![0.0; E::SIZE];
    let mut inverse = vec![0f32; E::SIZE * 8];
    for (slot, &e) in ACTIVE.iter().enumerate() {
        bias[e] = 1.;
        inverse[e * 8] = 0.25;
        inverse[e * 8 + 2] = 0.25;
        inverse[e * 8 + 4] = (slot + 1) as f32 / 8.0;
    }
    let mut block = Routed {
        router: Router {
            gate: Linear::new(Weight::new(
                replicated(
                    &mut device,
                    &vec![bf16::from_f32(0.); E::SIZE * Hidden::SIZE],
                )
                .await,
            )),
            e_score_correction_bias: replicated(&mut device, &bias).await,
            order: TopK::new(
                replicated(&mut device, &(0..E::SIZE as i32).rev().collect::<Vec<_>>()).await,
            ),
        },
        experts: Experts::<Hidden> {
            // The synthetic scale products are exactly representable with zero residual.
            decode_factors: replicated(&mut device, &inverse).await,
            reciprocal: replicated(&mut device, &inverse).await,
            gate_proj: projection::<Hidden, Local>(&mut device, 2., false).await,
            up_proj: projection::<Hidden, Local>(&mut device, -1., false).await,
            down_proj: projection::<Local, Hidden>(&mut device, 1., true).await,
        },
    };
    check_mixed::<Single>(&mut device, &block, |_| None).await;
    check_mixed::<furiosa_opt_models::tensor::axis::Rows<2>>(&mut device, &block, |_| None).await;
    check_mixed::<Rows>(&mut device, &block, |_| None).await;
    // All eight rows choose the same experts, filling only one octet.
    check_mixed::<furiosa_opt_models::tensor::axis::Rows<8>>(&mut device, &block, |_| None).await;
    check_mixed::<furiosa_opt_models::tensor::axis::Rows<32>>(&mut device, &block, |_| None).await;
    check_mixed::<furiosa_opt_models::tensor::axis::Rows<64>>(&mut device, &block, |_| None).await;
    check_mixed::<furiosa_opt_models::tensor::axis::Rows<128>>(&mut device, &block, |_| None).await;

    // Send each row r to its own eight consecutive experts. These
    // force one to eight full projection steps. Experts 24 and 127
    // produce nonzero outputs in the respective final steps. All
    // weights stay zero outside ACTIVE.
    let mut gate = vec![bf16::from_f32(0.); E::SIZE * Hidden::SIZE];
    for e in 0..E::SIZE {
        gate[e * Hidden::SIZE + 1 + e / 8] = bf16::from_f32(2.);
    }
    block.router.gate = Linear::new(Weight::new(replicated(&mut device, &gate).await));
    block.router.e_score_correction_bias = replicated(&mut device, &[0.; E::SIZE]).await;
    check_mixed::<furiosa_opt_models::tensor::axis::Rows<2>>(&mut device, &block, Some).await;
    check_mixed::<Rows>(&mut device, &block, Some).await;
    check_mixed::<furiosa_opt_models::tensor::axis::Rows<8>>(&mut device, &block, Some).await;
    check_mixed::<furiosa_opt_models::tensor::axis::Rows<16>>(&mut device, &block, Some).await;
    // Hit every expert, then send all remaining rows to the first
    // eight. The maximum group counts are 144 and 176 respectively.
    let skewed = |r| Some(if r < 16 { r } else { 0 });
    check_mixed::<furiosa_opt_models::tensor::axis::Rows<32>>(&mut device, &block, skewed).await;
    check_mixed::<furiosa_opt_models::tensor::axis::Rows<64>>(&mut device, &block, skewed).await;
    // Leave 120 groups. Experts 122 and 127 must use the short step.
    // Select group 15 twice to check distinct rows in the same expert.
    check_mixed::<furiosa_opt_models::tensor::axis::Rows<16>>(&mut device, &block, |r| {
        Some(15 - r % 15)
    })
    .await;
}

/// First sparse layer of the pinned checkpoint on the independent CPU one-token oracle.
/// The reference stores TP4 intermediate outputs separately, before the shared expert.
#[test]
#[ignore = "requires EXAONE_CHECKPOINT, EXAONE_MOE_REFERENCE and four RNGDs"]
fn first_sparse_layer_matches_cpu() -> Result<(), Box<dyn std::error::Error>> {
    first_sparse_layer::<Single>("EXAONE_MOE_REFERENCE", "mlp-in.bf16", "local-routed.bf16")
}

#[test]
#[ignore = "requires EXAONE_CHECKPOINT, EXAONE_GROUP_REFERENCE and four RNGDs"]
fn grouped_sparse_layer_matches_cpu() -> Result<(), Box<dyn std::error::Error>> {
    first_sparse_layer::<furiosa_opt_models::tensor::axis::Rows<128>>(
        "EXAONE_GROUP_REFERENCE",
        "group-in.bf16",
        "group-out.bf16",
    )
}

// Router and expert outputs are row-local. Send different permutations
// across each 128-row boundary and compare to the CPU-checked rows.
async fn assert_prefill_rows<Wide: AxisName>(
    device: &mut Device,
    block: &Routed<Hidden>,
    x: &[bf16],
    actual: &[bf16],
) -> Result<(), Box<dyn std::error::Error>> {
    let source = |r: usize| (r * 37 + (r / 128) * 11) % 128;
    assert_routed_rows::<Wide>(device, block, x, actual, source).await?;
    if Wide::SIZE == 1024 {
        // Every token picks the same eight experts. Each expert fills
        // sixteen complete 64-row groups, leaving no 32-row tail.
        assert_routed_rows::<Wide>(device, block, x, actual, |_| 0).await?;
    }
    Ok(())
}

async fn assert_routed_rows<Wide: AxisName>(
    device: &mut Device,
    block: &Routed<Hidden>,
    x: &[bf16],
    actual: &[bf16],
    source: impl Fn(usize) -> usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let joined: Vec<_> = (0..Wide::SIZE)
        .flat_map(|r| {
            x[source(r) * Hidden::SIZE..][..Hidden::SIZE]
                .iter()
                .copied()
        })
        .collect();
    let input: Tokens<Wide, Hidden> = replicated(device, &joined).await;
    let wide = launch(mixed, (&mut *device, block, &input))
        .await?
        .to_host::<m![{ Chips }, Wide, Hidden]>(&mut device.pdma)
        .await?
        .into_vec();
    for (i, row) in wide.chunks_exact(Hidden::SIZE).enumerate() {
        let original = (i / Wide::SIZE * 128 + source(i % Wide::SIZE)) * Hidden::SIZE;
        assert!(
            row.iter()
                .zip(&actual[original..])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "wide output row {i}"
        );
    }
    Ok(())
}

fn first_sparse_layer<R: AxisName>(
    env: &str,
    input_name: &str,
    output_name: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    use furiosa_opt_models::load::{Checkpoint, Context, Load};
    let mut source = Checkpoint::new(std::env::var("EXAONE_CHECKPOINT")?, None)?;
    let root = std::path::PathBuf::from(std::env::var(env)?);
    let values = |path: &str| -> std::io::Result<Vec<bf16>> {
        Ok(std::fs::read(root.join(path))?
            .chunks_exact(2)
            .map(|b| {
                bf16::from_f32(f32::from_bits(
                    (u16::from_le_bytes([b[0], b[1]]) as u32) << 16,
                ))
            })
            .collect())
    };
    let x = values(input_name)?;
    let expected = values(output_name)?;
    let expected_ids: Vec<i32> = if R::SIZE == 1 {
        vec![8, 16, 58, 96, 99, 112, 116, 123]
    } else {
        std::fs::read(root.join("group-ids.i32"))?
            .chunks_exact(4)
            .map(|v| i32::from_le_bytes(v.try_into().unwrap()))
            .collect()
    };
    assert_eq!(expected_ids.len(), R::SIZE * 8);
    let cells = Hidden::SIZE * R::SIZE;
    assert_eq!(x.len(), cells);
    assert_eq!(expected.len(), 4 * cells);
    let mut device = furiosa_opt_models::tests::open(mixed.topology());
    let scope = "model.layers.1.mlp";
    // This component test runs only the routed projections in the MLP scope.
    for projection in ["gate_proj", "up_proj", "down_proj"] {
        assert!(source.remove(&format!("{scope}.shared_experts.{projection}.weight")));
    }
    let block =
        Context::new(&mut device).field(scope, scope, |cx| Routed::<Hidden>::load(cx, &source))?;
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(async {
            let input: Tokens<R, Hidden> = replicated(&mut device, &x).await;
            let (ids, weights) = launch(routed, (&mut device, &block.router, &input)).await?;
            let ids = ids
                .to_host::<m![{ Chips }, R, Eight]>(&mut device.pdma)
                .await?
                .into_vec();
            let weights = weights
                .to_host::<m![{ Chips }, R, Eight]>(&mut device.pdma)
                .await?
                .into_vec();
            eprintln!(
                "selected IDs {:?}, route weights {:?}",
                &ids[..8],
                &weights[..8]
            );
            let start = std::time::Instant::now();
            let output = launch(mixed, (&mut device, &block, &input)).await?;
            eprintln!("{} checkpoint rows {:?}", R::SIZE, start.elapsed());
            let actual = output
                .to_host::<m![{ Chips }, R, Hidden]>(&mut device.pdma)
                .await?
                .into_vec();
            // Compare L2 error against four BF16 unit roundoffs, allowing for different FP32
            // accumulation trees in each dot and one rounding each on gate, up, down and sum.
            for chip in 0..4 {
                for row in 0..R::SIZE {
                    let start = (chip * R::SIZE + row) * 8;
                    let mut selected = ids[start..start + 8].to_vec();
                    selected.sort_unstable();
                    assert_eq!(
                        selected,
                        expected_ids[row * 8..row * 8 + 8],
                        "chip {chip} row {row}"
                    );
                }
                let (mut sq_error, mut sq_expected, mut dot, mut sq_actual) =
                    (0f64, 0f64, 0f64, 0f64);
                let mut same = 0;
                for i in chip * cells..(chip + 1) * cells {
                    let a = actual[i].to_f32() as f64;
                    let b = expected[i].to_f32() as f64;
                    same += usize::from(a == b);
                    sq_error += (a - b) * (a - b);
                    sq_expected += b * b;
                    sq_actual += a * a;
                    dot += a * b;
                }
                let relative = (sq_error / sq_expected).sqrt();
                eprintln!(
                    "chip {chip} relative L2 {relative:.8}, cosine {:.9}, exact {same}/{cells}",
                    dot / (sq_actual * sq_expected).sqrt()
                );
                assert!(relative <= 4. / 256., "chip {chip}: {relative}");
            }

            if R::SIZE == 128 {
                // A draft verification must match the per-request decode
                // math. Compare every coefficient of eight independent
                // 16-token steps in the same order on all four chips.
                type Batch = furiosa_opt_models::tensor::axis::Rows<16>;
                let input: Tokens<VerifyRows, Hidden> = replicated(&mut device, &x).await;
                let speculation = launch(verify, (&mut device, &block, &input))
                    .await?
                    .to_host::<m![{ Chips }, VerifyRows, Hidden]>(&mut device.pdma)
                    .await?
                    .into_vec();
                let span = Batch::SIZE * Hidden::SIZE;
                for (step, rows) in x.chunks_exact(span).enumerate() {
                    let input: Tokens<Batch, Hidden> = replicated(&mut device, rows).await;
                    let ordinary = launch(mixed, (&mut device, &block, &input))
                        .await?
                        .to_host::<m![{ Chips }, Batch, Hidden]>(&mut device.pdma)
                        .await?
                        .into_vec();
                    for (chip, expected) in ordinary.chunks_exact(span).enumerate() {
                        let at = chip * cells + step * span;
                        assert!(
                            speculation[at..at + span]
                                .iter()
                                .zip(expected)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "chip {chip} verification step {step}"
                        );
                    }
                }

                // All prefill widths must retain the same coefficient rounding.
                use furiosa_opt_models::tensor::axis::Rows as Width;
                assert_prefill_rows::<Width<64>>(&mut device, &block, &x, &actual).await?;
                assert_prefill_rows::<Width<256>>(&mut device, &block, &x, &actual).await?;
                assert_prefill_rows::<Width<512>>(&mut device, &block, &x, &actual).await?;
                assert_prefill_rows::<Width<1024>>(&mut device, &block, &x, &actual).await?;
            }
            Ok(())
        })
}

#[device(chip = 4)]
fn place(
    device: &mut Device,
    ids: &HbmTensor<i32, Chips, m![TestRows,Eight,1 # 2]>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (
    HbmTensor<i32, Chips, m![TestRows, Eight]>,
    HbmTensor<i32, Chips, m![E,1 # 2]>,
) {
    furiosa_opt_models::ops::linear::exaone::dispatch::<TestRows, Hidden>(device, ids, ranks)
}

#[device(chip = 4)]
fn place_compact<R: AxisName>(
    device: &mut Device,
    ids: &HbmTensor<i32, Chips, m![R,Eight,1 # 2]>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (
    HbmTensor<i32, Chips, m![R, Eight]>,
    HbmTensor<i32, Chips, m![1]>,
    HbmTensor<i32, Chips, m![E, Eight % 2]>,
) {
    furiosa_opt_models::ops::linear::exaone::check_compact::<R, Hidden>(device, ids, ranks)
}

/// Check every DMA offset against a serial prefix sum, including the first and last slots.
/// Expert zero receives all rows. Other experts cross the 16-row boundary and some are unused.
#[tokio::test(flavor = "current_thread")]
async fn grouped_dispatch_matches_serial_prefix() {
    let mut device = furiosa_opt_models::tests::open(place.topology());
    let ranks = replicated(&mut device, &(0..E::SIZE as i32).rev().collect::<Vec<_>>()).await;
    let mut seen = [0; E::SIZE];
    let mut input = Vec::new();
    let mut expected = Vec::new();
    for r in 0..TestRows::SIZE {
        for (k, expert) in ACTIVE.iter().copied().enumerate() {
            let e = if k == 0 || r % 3 == 0 {
                expert
            } else {
                (k + r * 19) % 31 + 1
            };
            input.extend([e as i32, 0]); // HBM route slots are padded to two words.
            expected.push(((e * TestRows::SIZE + seen[e]) * Hidden::SIZE * 2) as i32);
            seen[e] += 1;
        }
    }
    let ids = replicated(&mut device, &input).await;
    let (offsets, counts) = launch(place, (&mut device, &ids, &ranks)).await.unwrap();
    let offsets = offsets
        .to_host::<m![{ Chips }, TestRows, Eight]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let counts = counts
        .to_host::<m![{ Chips }, E]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let groups = seen.map(|n| n.div_ceil(16) as i32);
    for chip in 0..4 {
        assert_eq!(
            &counts[chip * E::SIZE..(chip + 1) * E::SIZE],
            &groups,
            "chip {chip}"
        );
        for (slot, &offset) in expected.iter().enumerate() {
            assert_eq!(
                offsets[chip * expected.len() + slot],
                offset,
                "chip {chip} slot {slot}"
            );
        }
    }
    check_offsets::<TestRows>(&mut device, &ids, &ranks, &expected, &groups, 16).await;
}

/// Pin one expert to cover every row. Cycle through every possible
/// occupancy of the last step, including a full transfer table.
#[tokio::test(flavor = "current_thread")]
async fn decode_dispatch_matches_serial_prefix() {
    use furiosa_opt_models::tensor::axis::Rows;
    let mut device = furiosa_opt_models::tests::open(place_compact.topology());
    let ranks = replicated(&mut device, &(0..E::SIZE as i32).rev().collect::<Vec<_>>()).await;
    decode_offsets::<Rows<4>>(&mut device, &ranks, 4).await;
    decode_offsets::<Rows<8>>(&mut device, &ranks, 8).await;
    decode_offsets::<Rows<16>>(&mut device, &ranks, 8).await;
    wide_offsets::<Rows<32>>(&mut device, &ranks).await;
    wide_offsets::<Rows<64>>(&mut device, &ranks).await;
}

/// Exercise the fewest groups, all experts evenly occupied, and the
/// largest possible number of groups with only eight experts repeated.
async fn wide_offsets<R: AxisName>(device: &mut Device, ranks: &HbmTensor<i32, Chips, m![E]>) {
    for distinct in [1, R::SIZE, 16] {
        let mut seen = [0; E::SIZE];
        let mut input = Vec::new();
        let mut expected = Vec::new();
        for r in 0..R::SIZE {
            let bank = if r < distinct { r % 16 } else { 0 };
            for k in 0..Eight::SIZE {
                let e = bank * Eight::SIZE + k;
                input.extend([e as i32, 0]);
                expected.push(((e * R::SIZE + seen[e]) * Hidden::SIZE * 2) as i32);
                seen[e] += 1;
            }
        }
        let groups = seen.map(|n| n.div_ceil(8) as i32);
        let ids = replicated(device, &input).await;
        check_offsets::<R>(device, &ids, ranks, &expected, &groups, 8).await;
    }
}

async fn decode_offsets<R: AxisName>(
    device: &mut Device,
    ranks: &HbmTensor<i32, Chips, m![E]>,
    width: usize,
) {
    let slots = R::SIZE * Eight::SIZE;
    let step = if width == 8 { 16 } else { 8 };
    for (spread, pin) in [7, 13, 25, 127]
        .into_iter()
        .map(|n| (n, true))
        .chain((slots + 1 - step..=slots).map(|n| (n, false)))
    {
        let mut seen = [0; E::SIZE];
        let mut input = Vec::new();
        let mut expected = Vec::new();
        for r in 0..R::SIZE {
            for k in 0..Eight::SIZE {
                let e = if !pin {
                    (r * Eight::SIZE + k) % spread
                } else if k == 0 {
                    0
                } else {
                    1 + (r * 9 + k - 1) % spread
                };
                input.extend([e as i32, 0]);
                // At width four every expert evaluates all rows in place.
                let lane = if width == 4 { r } else { seen[e] };
                expected.push(((e * R::SIZE + lane) * Hidden::SIZE * 2) as i32);
                seen[e] += 1;
            }
        }
        let groups = seen.map(|n| n.div_ceil(width) as i32);
        if !pin {
            assert_eq!(groups.iter().sum::<i32>() as usize, spread);
        }
        let ids = replicated(device, &input).await;
        check_offsets::<R>(device, &ids, ranks, &expected, &groups, width).await;
    }
}

/// Occupied slabs are packed by expert with one reciprocal offset per
/// group. Unused tail slots must not index outside the expert bank.
async fn check_offsets<R: AxisName>(
    device: &mut Device,
    ids: &HbmTensor<i32, Chips, m![R,Eight,1#2]>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
    expected: &[i32],
    groups: &[i32; E::SIZE],
    width: usize,
) {
    let (compact, iterations, factors) = launch(place_compact, (&mut *device, ids, ranks))
        .await
        .unwrap();
    let compact = compact
        .to_host::<m![{ Chips }, R, Eight]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let iterations = iterations
        .to_host::<m![{ Chips }, 1]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let factors = factors
        .to_host::<m![{ Chips }, E, Eight % 2]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let mut starts = [0; E::SIZE];
    let mut ordered = Vec::new();
    for (e, n) in groups.iter().enumerate() {
        starts[e] = ordered.len() * width;
        ordered.extend(std::iter::repeat_n((e * 32) as i32, *n as usize));
    }
    for chip in 0..4 {
        let step = if width == 16 { 16 } else { 8 };
        assert_eq!(iterations[chip], ordered.len().div_ceil(step) as i32);
        assert!(
            factors[chip * 256 + ordered.len()..(chip + 1) * 256]
                .iter()
                .all(|offset| *offset == 0)
        );
        assert_eq!(&factors[chip * 256..chip * 256 + ordered.len()], &ordered);
        for (slot, &offset) in expected.iter().enumerate() {
            let row = offset as usize / (Hidden::SIZE * 2);
            let packed = starts[row / R::SIZE] + row % R::SIZE;
            assert_eq!(
                compact[chip * expected.len() + slot],
                (packed * Hidden::SIZE * 2) as i32,
                "chip {chip} slot {slot}"
            );
        }
    }
}

#[device(chip = 4)]
fn place_split<R: AxisName>(
    device: &mut Device,
    ids: &HbmTensor<i32, Chips, m![R,Eight,1#2]>,
    ranks: &HbmTensor<i32, Chips, m![E]>,
) -> (
    HbmTensor<i32, Chips, m![R, Eight]>,
    HbmTensor<i32, Chips, m![1]>,
    HbmTensor<i32, Chips, m![1]>,
    HbmTensor<i32, Chips, m![E, Eight % 2]>,
    HbmTensor<i32, Chips, m![E, Eight % 2]>,
) {
    furiosa_opt_models::ops::linear::exaone::check_split::<R, Hidden>(device, ids, ranks)
}
#[tokio::test(flavor = "current_thread")]
async fn split_dispatch_matches_serial_prefix() {
    let mut device = furiosa_opt_models::tests::open(place_split.topology());
    check_split::<TestRows>(&mut device).await;
    check_split::<furiosa_opt_models::tensor::axis::Rows<256>>(&mut device).await;
    check_split::<furiosa_opt_models::tensor::axis::Rows<512>>(&mut device).await;
    check_split::<furiosa_opt_models::tensor::axis::Rows<1024>>(&mut device).await;
}

async fn check_split<R: AxisName>(device: &mut Device) {
    let ranks = replicated(device, &(0..128).rev().collect::<Vec<i32>>()).await;
    // Seed 5 reaches the unpadded 248-group limit at 256 rows.
    // Seeds 6 and 8 leave odd tail counts. Seed 7 has 127 tails
    // at 128 rows. At 256 rows seed 5 fills all 128 paired slots
    // after moving eight tails. Seed 9 starts with 97 pairs and 49
    // tails. Moving 15 tails leaves 34, saving one 16-group step.
    // With 512 rows seed 10 reaches 188 original pairs. Seed 11
    // needs all 400 padded units, including 12 steps of pairs.
    // At 1024 rows seed 12 reaches 190 long groups and seed 13
    // leaves a nonempty tail in every one of the 128 experts. Seed 14
    // saves one large packet by splitting a pair. Seed 15 needs 144
    // short groups. Seed 16 splits 15 pairs owned by the last expert.
    let width = if R::SIZE == 1024 { 64 } else { 32 };
    let max_pairs = match R::SIZE {
        512 | 1024 => 192,
        _ => 128,
    };
    let half = width / 2;
    let blocks = |len: usize| (len + half - 1) / width;

    let cases = match R::SIZE {
        1024 => 17,
        512 => 12,
        _ => 10,
    };
    for seed in 0..cases {
        let mut seen = [0usize; 128];
        let mut input = Vec::new();
        let mut expected = Vec::new();
        for r in 0..R::SIZE {
            for k in 0..8 {
                let slot = r * 8 + k;
                let e = match seed {
                    // Eight choices per row, separated by 1,024 assignments.
                    16 => match k * 1024 + r {
                        x @ 0..3056 => x % 61,
                        x @ 3056..6932 => 61 + (x - 3056) % 51,
                        x @ 6932..7232 => 112 + (x - 6932) % 15,
                        _ => 127,
                    },
                    15 if slot < 88 * 84 => slot % 88,
                    15 => 88 + (slot - 88 * 84) % 40,
                    14 if slot < 128 => slot,
                    14 if slot < 128 + 102 * 32 => (slot - 128) % 102,
                    14 => (slot - 128 - 102 * 32) % 75,
                    12 if slot < 128 * 33 => slot % 128,
                    12 => (slot - 128 * 33) % 62,
                    13 if slot < 128 * 16 => slot % 128,
                    13 => (slot - 128 * 16) % 96,
                    10 if slot < 128 * 17 => slot % 128,
                    10 => (slot - 128 * 17) % 60,
                    11 if slot < 128 => slot,
                    11 if slot < 128 + 106 * 16 => (slot - 128) % 106,
                    11 => (slot - 128 - 106 * 16) % 71,
                    9 if 8 * r + k < 97 * 17 => (8 * r + k) % 97,
                    9 if 8 * r + k < 97 * 17 + 18 * 16 => (8 * r + k - 97 * 17) % 18,
                    9 => 97 + (8 * r + k - 97 * 17 - 18 * 16) % 31,
                    8 if 8 * r + k < 113 * 17 => (8 * r + k) % 113,
                    8 if k >= 4 => k - 4,
                    8 => 113 + (4 * r + k) % 15,
                    7 => (8 * r + k) % 127,
                    6 if 8 * r + k < 119 * 17 => (8 * r + k) % 119,
                    6 => 119 + (8 * r + k - 119 * 17) % 9,
                    5 if r < 255 => (8 * r + k) % 120,
                    5 => 120 + k,
                    0 => k,
                    1 => (r * 37 + k * 3) % 128,
                    2 if r <= R::SIZE / 2 => (r * 17 + k * 29) % 128,
                    2 => k * 16,
                    3 => (r * 19 + k * 17) % 113,
                    _ if k == 0 => 127,
                    _ => (r * 17 + k * 29) % 127,
                };
                input.extend([e as i32, 0]);
                expected.push((e, seen[e]));
                seen[e] += 1;
            }
        }
        let ids: HbmTensor<i32, Chips, m![R,Eight,1#2]> = replicated(device, &input).await;
        let (a, n, m, f, h) = launch(place_split, (&mut *device, &ids, &ranks))
            .await
            .unwrap();
        let a = a
            .to_host::<m![{ Chips }, R, Eight]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let n = n
            .to_host::<m![{ Chips }, 1]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let m = m
            .to_host::<m![{ Chips }, 1]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let f = f
            .to_host::<m![{ Chips }, E, Eight % 2]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let h = h
            .to_host::<m![{ Chips }, E, Eight % 2]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let mut start = [0; 128];
        let mut tail = [0; 128];
        let mut large = Vec::new();
        let mut small = Vec::new();

        let total: usize = seen.iter().map(|&len| blocks(len)).sum();
        let tails = seen.iter().filter(|&&n| n > blocks(n) * width).count();
        let groups = total + tails;
        // Splitting the final partial packet of pairs saves one large
        // step when every extra group fits in a vacant slot.
        let capacity = if R::SIZE == 1024 && total % 16 <= groups.next_multiple_of(16) - groups {
            total / 16 * 16
        } else {
            total.next_multiple_of(16)
        };
        let mut spare = capacity.saturating_sub(total);
        let mut limits = [0; 128];
        for (e, len) in seen.iter().enumerate() {
            start[e] = large.len() * width;
            tail[e] = small.len() * half;
            let orphan = usize::from(*len > blocks(*len) * width);
            let extra = spare.min(orphan);
            spare -= extra;
            let wanted = blocks(*len) + extra;
            let paired = wanted.min(capacity - large.len());
            let split = wanted - paired;
            limits[e] = width * paired;
            large.extend(std::iter::repeat_n(e as i32 * 32, paired));
            small.extend(std::iter::repeat_n(
                e as i32 * 32,
                orphan - extra + 2 * split,
            ));
        }
        assert_eq!(large.len().div_ceil(16), capacity / 16);
        assert_eq!(
            large.len().div_ceil(16) + small.len().div_ceil(16),
            groups.div_ceil(16)
        );
        if R::SIZE == 1024 {
            assert_eq!(
                2 * large.len().div_ceil(16) + small.len().div_ceil(16),
                (2 * total + tails).div_ceil(16)
            );
        }
        assert!(large.len() <= max_pairs);
        if seed == 12 {
            assert_eq!((total, large.len(), small.len()), (190, 190, 0));
        }
        if seed == 14 {
            assert_eq!((total, large.len(), small.len()), (177, 176, 28));
        }
        if seed == 15 {
            assert_eq!((total, large.len(), small.len()), (88, 80, 144));
        }
        if seed == 16 {
            assert_eq!((total, large.len(), small.len()), (127, 112, 96));
        }
        if seed == 13 {
            assert_eq!((total, large.len(), small.len()), (96, 96, 128));
        }
        if R::SIZE == 512 && seed == 10 {
            assert_eq!((total, large.len(), small.len()), (188, 188, 0));
        }
        if R::SIZE == 512 && seed == 11 {
            assert_eq!((total, large.len(), small.len()), (177, 192, 7));
        }
        if R::SIZE == 256 && seed == 5 {
            assert_eq!((large.len(), small.len()), (128, 0));
        }
        if R::SIZE == 256 && seed == 9 {
            assert_eq!((large.len(), small.len()), (112, 34));
        }
        for chip in 0..4 {
            assert_eq!(n[chip], large.len().div_ceil(16) as i32);
            assert_eq!(m[chip], small.len().div_ceil(16) as i32);
            assert_eq!(&f[chip * 256..chip * 256 + large.len()], &large);
            assert_eq!(&h[chip * 256..chip * 256 + small.len()], &small);
            assert!(
                (2 * n[chip] + m[chip]) * 16
                    <= match R::SIZE {
                        512 | 1024 => 400,
                        _ => 288,
                    }
            );
            // Inactive groups and the final speculative transfer must
            // reference the start of a valid expert record.
            assert!(
                f[chip * 256 + large.len()..(chip + 1) * 256]
                    .iter()
                    .all(|&x| x == 0)
            );
            assert!(
                h[chip * 256 + small.len()..(chip + 1) * 256]
                    .iter()
                    .all(|&x| x == 0)
            );
            for (i, &(e, x)) in expected.iter().enumerate() {
                let limit = limits[e];
                let packed = if x < limit {
                    let r = start[e] + x;
                    let step = width * 16;
                    (max_pairs / 16 - r / step) * step + r % step
                } else {
                    tail[e] + x - limit
                };
                assert_eq!(
                    a[chip * expected.len() + i],
                    (packed * 12288) as i32,
                    "seed {seed} index {i} chip {chip} e {e} rank {x}"
                );
            }
        }
    }
}
