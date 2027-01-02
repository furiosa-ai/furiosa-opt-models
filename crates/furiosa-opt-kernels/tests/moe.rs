//! What the sparse mixture computes, against the same sums on the host.

#![feature(register_tool, proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use furiosa_opt_kernels::models::decoder::qwen3_5_moe::moe::blocks::{
    DownCodes, DownScales, Weights, WideCodes, WideScales,
};
use furiosa_opt_kernels::models::decoder::qwen3_5_moe::moe::route::{
    ByBlocks, Live, Numbers, Routing, Whole,
};
use furiosa_opt_kernels::models::decoder::qwen3_5_moe::moe::shared::{
    DownBlocks, SharedExpert, WideBlocks,
};
use furiosa_opt_kernels::models::decoder::qwen3_5_moe::moe::waves::Mixture;
use furiosa_opt_kernels::models::decoder::qwen3_5_moe::moe::{
    Eight, Expert, Group, Hidden, MaxRows, Pe, Slot, TopK,
};
use furiosa_opt_kernels::tests::open;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;

axes![TwoChips = 2, R16 = 16, R256 = 256];

type OnChip<D, E> = HbmTensor<D, m![1], E>;

macro_rules! route {
    ($name:ident, $rows:ident, $block:literal, $ranks:ty) => {
        #[device(chip = 1)]
        fn $name(
            device: &mut Device,
            rows: &OnChip<bf16, m![$rows, Hidden]>,
            router: &OnChip<bf16, m![Expert, Hidden]>,
            (counts, lanes, starts): (
                &OnChip<i32, m![MaxRows]>,
                &OnChip<i32, m![MaxRows, Eight]>,
                &OnChip<i32, m![Group, Pe]>,
            ),
        ) -> (
            OnChip<i32, m![$rows, TopK]>,
            OnChip<f32, m![$rows, TopK]>,
            OnChip<i32, m![Group, Pe, Slot]>,
            OnChip<i32, m![Group, Pe]>,
            OnChip<i32, m![1]>,
            OnChip<i32, m![$rows, TopK]>,
        ) {
            let numbers = Numbers::<m![1]> {
                counts,
                lanes,
                starts,
            };
            let logits = Routing::score::<m![1], $rows, _>(device, rows.view(), router);
            let (ids, weights) =
                Routing::pick::<m![1], $rows, Expert, TopK, TopK>(device, &logits, counts);
            let ids: OnChip<i32, m![$rows, TopK]> = ids.to_hbm(&mut device.tdma);
            let (plan, places) =
                Routing::plan::<$block, m![1], $rows, $ranks>(device, &ids, &numbers);
            (
                ids,
                weights.to_hbm(&mut device.tdma),
                plan.owners.to_hbm(&mut device.tdma),
                plan.lives,
                plan.total,
                places.to_hbm(&mut device.tdma),
            )
        }
    };
}

route!(route_16, R16, 8, Whole);
route!(route_256, R256, 32, ByBlocks);

async fn store<D: MaterializableScalar, E: M + 'static>(
    device: &mut Device,
    values: Vec<D>,
) -> OnChip<D, E> {
    HostTensor::<D, E>::from_vec(values)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn load<D: MaterializableScalar, E: M + 'static>(
    device: &mut Device,
    tensor: OnChip<D, E>,
) -> Vec<D> {
    tensor
        .to_host::<E>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec()
}

/// `count` BF16 values spread evenly over `[-scale, scale)`.
fn values(count: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = (state >> 40) as f32 / (1u32 << 24) as f32;
            bf16::from_f32((2.0 * unit - 1.0) * scale).to_f32()
        })
        .collect()
}

fn rounded(values: &[f32]) -> Vec<bf16> {
    values.iter().map(|&x| bf16::from_f32(x)).collect()
}

macro_rules! check_route {
    ($test:ident, $name:ident, $rows:ident, $block:literal) => {
        #[tokio::test(flavor = "current_thread")]
        async fn $test() {
            let mut device = open($name.topology());
            let hidden = Hidden::SIZE;
            let rows = values($rows::SIZE * hidden, 1.0, 31);
            let router = values(Expert::SIZE * hidden, 0.05, 32);
            let r = store(&mut device, rounded(&rows)).await;
            let w = store(&mut device, rounded(&router)).await;
            let counts = store(&mut device, (0..1024).collect()).await;
            let lanes = (0..1024).flat_map(|at| [at; 8]).collect();
            let lanes = store(&mut device, lanes).await;
            let starts = store(&mut device, (0..64).map(|at| at * 8).collect()).await;
            let out = launch($name, (&mut device, &r, &w, (&counts, &lanes, &starts)))
                .await
                .unwrap();
            let ids = load(&mut device, out.0).await;
            let weights = load(&mut device, out.1).await;
            let owners = load(&mut device, out.2).await;
            let lives = load(&mut device, out.3).await;
            let total = load(&mut device, out.4).await[0] as usize;
            let places = load(&mut device, out.5).await;

            let mut members = vec![Vec::new(); Expert::SIZE];
            for (row, x) in rows.chunks(hidden).enumerate() {
                let dot = |w: &[f32]| x.iter().zip(w).map(|(x, y)| (x * y) as f64).sum::<f64>();
                let logits: Vec<f64> = router.chunks(hidden).map(dot).collect();
                let ids = &ids[row * 8..][..8];
                let bound = {
                    let mut sorted = logits.clone();
                    sorted.sort_by(|x, y| y.total_cmp(x));
                    sorted[7]
                };
                let mut picked: Vec<i32> = ids.to_vec();
                picked.sort();
                picked.dedup();
                assert_eq!(picked.len(), 8, "row {row} picks {ids:?}");
                let sum: f64 = ids.iter().map(|&id| logits[id as usize].exp()).sum();
                for (at, &id) in ids.iter().enumerate() {
                    let logit = logits[id as usize];
                    assert!(logit > bound - 2e-3, "row {row}: {logit} under {bound}");
                    let gap = weights[row * 8 + at] as f64 - logit.exp() / sum;
                    assert!(gap.abs() < 1e-3, "row {row} weight {at}: {gap}");
                    members[id as usize].push((row, row * 8 + at));
                }
            }
            let mut block = 0;
            for (expert, members) in members.iter().enumerate() {
                for (rank, &(row, choice)) in members.iter().enumerate() {
                    let want = block * $block + rank;
                    assert_eq!(places[choice] as usize, want, "expert {expert} row {row}");
                }
                for _ in 0..members.len().div_ceil($block) {
                    assert_eq!(owners[block] as usize, expert, "block {block}");
                    block += 1;
                }
            }
            assert_eq!(total, block);
            for pe in 0..4 {
                let live = |group: usize| block.saturating_sub((group * 4 + pe) * 8).min(8) as i32;
                for group in 0..16 {
                    assert_eq!(lives[group * 4 + pe], live(group), "group {group} PE {pe}");
                }
            }
        }
    };
}

check_route!(plans_the_blocks_of_16_rows, route_16, R16, 8);
check_route!(plans_the_blocks_of_256_rows, route_256, R256, 32);

/// On two chips, each with half of every expert's width.
type Pair2<D, E> = HbmTensor<D, m![TwoChips], E>;
type Codes<E> = Pair2<f8e4m3, Pair<m![Expert], E>>;
type Scales<E> = Pair2<f32, Pair<m![Expert], E>>;

macro_rules! mixture {
    ($name:ident, |$mixture:ident, $device:ident, $count:ident| $run:expr) => {
        #[device(chip = 2)]
        fn $name(
            device: &mut Device,
            rows: &Pair2<bf16, m![MaxRows, Hidden]>,
            router: &Pair2<bf16, m![Expert, Hidden]>,
            (gate, gate_scales): (&Codes<WideCodes>, &Scales<WideScales>),
            (up, up_scales): (&Codes<WideCodes>, &Scales<WideScales>),
            (down, down_scales): (&Codes<DownCodes>, &Scales<DownScales>),
            mix: &Pair2<bf16, m![Hidden]>,
            own_gate: (&Pair2<f8e4m3, WideBlocks>, &Pair2<f32, WideScales>),
            own_up: (&Pair2<f8e4m3, WideBlocks>, &Pair2<f32, WideScales>),
            (own_down, own_down_scales): (&Pair2<f8e4m3, DownBlocks>, &Pair2<f32, DownScales>),
            (counts, lanes, starts): (
                &Pair2<i32, m![MaxRows]>,
                &Pair2<i32, m![MaxRows, Eight]>,
                &Pair2<i32, m![Group, Pe]>,
            ),
            (live, lanes_live): (&Pair2<i32, m![1]>, &Pair2<i32, m![Eight]>),
        ) -> Pair2<bf16, m![MaxRows, Hidden]> {
            let numbers = Numbers::<m![TwoChips]> {
                counts,
                lanes,
                starts,
            };
            let weights = Weights::<m![TwoChips], m![Expert]> {
                gate: (gate, gate_scales),
                up: (up, up_scales),
                down: (down, down_scales),
            };
            let shared = SharedExpert::<m![TwoChips]> {
                mix,
                gate: own_gate,
                up: own_up,
                down: (own_down, own_down_scales),
            };
            let $mixture = Mixture::<m![TwoChips]> {
                live: Live {
                    count: live,
                    lanes: lanes_live,
                },
                rows,
                router,
                weights,
                shared,
                numbers,
            };
            let $count = live.extent::<m![MaxRows]>();
            let _ = $count;
            let $device = device;
            $run
        }
    };
}

mixture!(mix_1, |mixture, device, count| mixture.lone(device));
mixture!(mix_16, |mixture, device, count| mixture.sixteen(device));
mixture!(mix_64, |mixture, device, count| mixture.few(device));
mixture!(mix_live, |mixture, device, count| mixture
    .first(device, count));

/// The values of both chips, one after the other.
async fn store_two<D: MaterializableScalar, E: M + 'static>(
    device: &mut Device,
    values: Vec<D>,
) -> Pair2<D, E> {
    HostTensor::<D, m![TwoChips, { E }]>::from_vec(values)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

/// A projection of every expert on both chips: codes that repeat with a long period, and a scale a
/// block. An expert's `[chip, expert]` codes start at its own place of the period.
struct Table {
    period: Vec<f8e4m3>,
    seed: usize,
}

impl Table {
    const WIDTH: usize = 256 * 2048;

    fn new(seed: usize) -> Self {
        let period = values(1_000_003, 440.0, seed as u64);
        Self {
            period: period.iter().map(|&x| f8e4m3::from_f32(x)).collect(),
            seed,
        }
    }

    fn start(&self, chip: usize, expert: usize) -> usize {
        (chip * 256 + expert) * 7919 * 13 % self.period.len()
    }

    /// The codes of the first `count` experts of each chip.
    fn codes(&self, count: usize) -> Vec<f8e4m3> {
        let mut codes = Vec::with_capacity(2 * count * Self::WIDTH);
        for at in 0..2 * count {
            let start = self.start(at / count, at % count);
            codes.extend(self.period.iter().cycle().skip(start).take(Self::WIDTH));
        }
        codes
    }

    fn scale(&self, chip: usize, expert: usize, block: usize) -> f32 {
        1e-4 * (1.0 + ((chip * 256 + expert) * 32 + block + self.seed) as f32 % 7.0 / 7.0)
    }

    fn scales(&self, count: usize) -> Vec<f32> {
        (0..2 * count * 32)
            .flat_map(|at| [self.scale(at / (count * 32), at / 32 % count, at % 32); 8])
            .collect()
    }

    /// `x` times an expert's matrix, whose entry of an output and an input is code `place` under
    /// scale `block`. Each block of 128 inputs is rounded to codes of its own scale.
    fn project(
        &self,
        (chip, expert): (usize, usize),
        x: &[f32],
        outs: usize,
        place: impl Fn(usize, usize) -> usize,
        block: impl Fn(usize, usize) -> usize,
    ) -> Vec<f32> {
        let mut rounded = Vec::with_capacity(x.len());
        for x in x.chunks(128) {
            let most = x.iter().fold(0f32, |most, x| most.max(x.abs()));
            // By reciprocals, as the device divides: half of a step may round either way.
            let scale = (most * (1.0 / 448.0)).max(1e-10 / 448.0);
            let inverse = 1.0 / scale;
            rounded.extend(
                x.iter()
                    .map(|x| f8e4m3::from_f32(x * inverse).to_f32() * scale),
            );
        }
        let start = self.start(chip, expert);
        let row = |out: usize| {
            let term = |(at, x): (usize, &f32)| {
                let code = self.period[(start + place(out, at)) % self.period.len()].to_f32();
                let scale = self.scale(chip, expert, block(out, at));
                (code * x) as f64 * scale as f64
            };
            bf16::from_f32(rounded.iter().enumerate().map(term).sum::<f64>() as f32).to_f32()
        };
        (0..outs).map(row).collect()
    }
}

/// The part of an expert's output that one chip's half of its width gives.
fn expert(tables: &[Table; 3], at: (usize, usize), x: &[f32]) -> Vec<f32> {
    let wide = |table: &Table| {
        let block = |out: usize, at: usize| out / 128 * 16 + at / 128;
        table.project(at, x, 256, |out, at| out * 2048 + at, block)
    };
    let act: Vec<f32> = (wide(&tables[0]).iter().zip(wide(&tables[1])))
        .map(|(&gate, up)| bf16::from_f32(gate / (1.0 + (-gate).exp()) * up).to_f32())
        .collect();
    tables[2].project(at, &act, 2048, down_place, |out, at| {
        out / 128 * 2 + at / 128
    })
}

/// The place of a down projection's code in the order of the experts.
fn down_place(out: usize, at: usize) -> usize {
    let line = (out / 1024 * 128 + out % 256 / 2) * 4 + out % 1024 / 256;
    ((line * 2 + at / 128) * 2 + out % 2) * 128 + at % 128
}

/// Both chips' codes of `outs` by `ins`, whose code of an output and an input lies at `place`, in
/// blocks of 128 by 128.
fn by_blocks(
    codes: &[f8e4m3],
    (outs, ins): (usize, usize),
    place: impl Fn(usize, usize) -> usize,
) -> Vec<f8e4m3> {
    let of_block = |at: usize| {
        let (block, out, input) = (at / (128 * 128), at / 128 % 128, at % 128);
        let (row, column) = (block / (ins / 128), block % (ins / 128));
        place(row * 128 + out, column * 128 + input)
    };
    codes
        .chunks(outs * ins)
        .flat_map(|chip| {
            (0..outs * ins)
                .map(|at| chip[of_block(at)])
                .collect::<Vec<_>>()
        })
        .collect()
}

macro_rules! check_mixture {
    ($test:ident, $name:ident, $live:literal, $every:literal) => {
        #[tokio::test(flavor = "current_thread")]
        async fn $test() {
            let mut device = open($name.topology());
            let device = &mut device;
            let count = MaxRows::SIZE;
            // The rows past the live ones may hold anything.
            let mut rows = values(count * 2048, 1.0, 41);
            rows[$live * 2048..].fill(f32::NAN);
            let router = values(256 * 2048, 0.05, 42);
            let mix = values(2048, 0.05, 43);
            let tables = [Table::new(51), Table::new(52), Table::new(53)];
            let x = store_two(device, rounded(&rows.repeat(2))).await;
            let m = store_two(device, rounded(&mix.repeat(2))).await;
            let own = [Table::new(61), Table::new(62), Table::new(63)];
            let wide =
                |table: &Table| by_blocks(&table.codes(1), (256, 2048), |out, at| out * 2048 + at);
            let own_gate = store_two(device, wide(&own[0])).await;
            let own_gate_scales = store_two(device, own[0].scales(1)).await;
            let own_up = store_two(device, wide(&own[1])).await;
            let own_up_scales = store_two(device, own[1].scales(1)).await;
            let own_down = by_blocks(&own[2].codes(1), (2048, 256), down_place);
            let own_down = store_two(device, own_down).await;
            let own_down_scales = store_two(device, own[2].scales(1)).await;
            let r = store_two(device, rounded(&router.repeat(2))).await;
            let gate = store_two(device, tables[0].codes(256)).await;
            let gate_scales = store_two(device, tables[0].scales(256)).await;
            let up = store_two(device, tables[1].codes(256)).await;
            let up_scales = store_two(device, tables[1].scales(256)).await;
            let down = store_two(device, tables[2].codes(256)).await;
            let down_scales = store_two(device, tables[2].scales(256)).await;
            let counts: Vec<i32> = (0..1024).collect();
            let counts = store_two(device, counts.repeat(2)).await;
            let lanes: Vec<i32> = (0..1024).flat_map(|at| [at; 8]).collect();
            let lanes = store_two(device, lanes.repeat(2)).await;
            let starts: Vec<i32> = (0..64).map(|at| at * 8).collect();
            let starts = store_two(device, starts.repeat(2)).await;
            let live = store_two(device, vec![$live; 2]).await;
            let lanes_live = store_two(device, vec![$live; 16]).await;
            let out = launch(
                $name,
                (
                    &mut *device,
                    &x,
                    &r,
                    (&gate, &gate_scales),
                    (&up, &up_scales),
                    (&down, &down_scales),
                    &m,
                    (&own_gate, &own_gate_scales),
                    (&own_up, &own_up_scales),
                    (&own_down, &own_down_scales),
                    (&counts, &lanes, &starts),
                    (&live, &lanes_live),
                ),
            )
            .await
            .unwrap();
            let out = out
                .to_host::<m![TwoChips, MaxRows, Hidden]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let out: Vec<f32> = out.into_iter().map(|x| x.to_f32()).collect();
            let (first, second) = out.split_at(count * 2048);
            // The rows past the live ones are undefined.
            let live = $live;
            let same = first[..live * 2048] == second[..live * 2048];
            assert!(same, "the chips differ");

            for row in (0..live).step_by($every) {
                let x = &rows[row * 2048..][..2048];
                let dot = |w: &[f32]| x.iter().zip(w).map(|(x, y)| (x * y) as f64).sum::<f64>();
                let logits: Vec<f64> = router.chunks(2048).map(dot).collect();
                let mut order: Vec<usize> = (0..256).collect();
                order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
                let sum: f64 = order[..8].iter().map(|&id| logits[id].exp()).sum();
                let mut want = vec![0f64; 2048];
                for chip in 0..2 {
                    let share = 1.0 / (1.0 + (-dot(&mix)).exp());
                    let part = expert(&own, (chip, 0), x);
                    want.iter_mut()
                        .zip(part)
                        .for_each(|(sum, x)| *sum += share * x as f64);
                    for &id in &order[..8] {
                        let weight = logits[id].exp() / sum;
                        let part = expert(&tables, (chip, id), x);
                        want.iter_mut()
                            .zip(part)
                            .for_each(|(sum, x)| *sum += weight * x as f64);
                    }
                }
                let rms = (want.iter().map(|x| x * x).sum::<f64>() / 2048.0).sqrt();
                let gaps = first[row * 2048..].iter().zip(&want);
                let gaps = gaps.map(|(&x, y)| (x as f64 - y).abs());
                let gap = gaps.fold(0.0, |most: f64, x| {
                    if x.is_nan() {
                        f64::INFINITY
                    } else {
                        most.max(x)
                    }
                });
                println!("row {row}: rms {rms:.4} largest gap {:.4}", gap / rms);
                assert!(gap / rms < 0.05, "row {row}: {}", gap / rms);
                let gaps = first[row * 2048..].iter().zip(&want);
                let power = gaps.map(|(&x, y)| (x as f64 - y).powi(2)).sum::<f64>();
                let error = (power / 2048.0).sqrt() / rms;
                // One more rounding to BF16 on the way doubles it.
                assert!(error < 0.005, "row {row}: {error}");
            }
        }
    };
}

check_mixture!(mixes_one_row_on_two_chips, mix_1, 1, 1);
check_mixture!(mixes_5_live_rows_on_two_chips, mix_16, 5, 1);
check_mixture!(mixes_16_rows_on_two_chips, mix_16, 16, 3);
check_mixture!(mixes_37_live_rows_on_two_chips, mix_64, 37, 4);
check_mixture!(mixes_64_rows_on_two_chips, mix_64, 64, 9);
check_mixture!(mixes_100_live_rows_on_two_chips, mix_live, 100, 9);
check_mixture!(mixes_256_rows_on_two_chips, mix_live, 256, 37);
check_mixture!(mixes_411_live_rows_on_two_chips, mix_live, 411, 41);
check_mixture!(mixes_1024_rows_on_two_chips, mix_live, 1024, 73);
