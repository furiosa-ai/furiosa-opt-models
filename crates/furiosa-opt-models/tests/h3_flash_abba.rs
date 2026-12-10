//! Single-kernel 1-chip RNGD screen for MiniMax H3 Loop #3 `Flash::FixedBase` attention.

#![feature(register_tool)]
#![feature(proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use std::f32::consts::FRAC_1_SQRT_2;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use furiosa_opt_models::Op;
use furiosa_opt_models::ops::attention::Attention;
use furiosa_opt_models::ops::attention::flash::{
    Duo, Head, KeyCount, Queries, Rows, Span, Tokens, Visible,
};
use furiosa_opt_models::specialize::attention::{Flash, Strategy};
use furiosa_opt_models::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use tracing::field::{Field, Visit};

axes![Twenty = 20, Seven = 7, Fourteen = 14];

const INVERSE_ROOT: usize = (FRAC_1_SQRT_2 / 8.0).to_bits() as usize;
const LIVE_KEYS: usize = 37_787;
const ROW_STRIDE: usize = 1365;

#[derive(Clone, Default)]
struct NpuSpan {
    name: String,
    begin: u64,
    end: u64,
}

impl Visit for NpuSpan {
    fn record_debug(&mut self, f: &Field, v: &dyn std::fmt::Debug) {
        if f.name() == "name" && self.name.is_empty() {
            self.name = format!("{v:?}");
        }
    }

    fn record_str(&mut self, f: &Field, v: &str) {
        if f.name() == "name" {
            self.name = v.to_owned();
        }
    }

    fn record_u64(&mut self, f: &Field, v: u64) {
        match f.name() {
            "begin_cycle" => self.begin = v,
            "end_cycle" => self.end = v,
            _ => {}
        }
    }

    fn record_i64(&mut self, f: &Field, v: i64) {
        self.record_u64(f, v as u64);
    }
}

struct NpuSubscriber {
    spans: Arc<Mutex<Vec<NpuSpan>>>,
    next_id: AtomicU64,
}

impl tracing::Subscriber for NpuSubscriber {
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        meta.target() == "span::npu"
    }

    fn new_span(&self, attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        if attrs.metadata().target() == "span::npu" {
            let mut sp = NpuSpan::default();
            attrs.record(&mut sp);
            if let Ok(mut g) = self.spans.lock() {
                g.push(sp);
            }
        }
        tracing::span::Id::from_u64(self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

#[device(chip = 1)]
fn run_h3_flash_fixed_base(
    device: &mut Device,
    query: &Queries<Rows, Seven>,
    key: &Tokens<Twenty, Seven>,
    value: &Tokens<Twenty, Seven>,
    visible: &Visible<Twenty>,
    keys: &KeyCount<Twenty>,
    output: &mut Queries<Rows, Seven>,
) {
    let result = Attention::<
        PhantomData<Fourteen>,
        F32<INVERSE_ROOT>,
        { Strategy::Items },
        { Flash::FixedBase },
    >::default()
    .forward(device, (query, key, value, (visible, keys)));
    result
        .view()
        .to_hbm_view(&mut device.tdma, output.view_mut());
}

fn random_bf16(len: usize, seed: u64) -> Vec<bf16> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            bf16::from_f32((((state & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.25)
        })
        .collect()
}

fn head_major(tokens: &[bf16], heads: usize) -> Vec<bf16> {
    let keys = tokens.len() / (heads * Head::SIZE);
    (0..heads)
        .flat_map(|head| {
            (0..keys).flat_map(move |key| {
                let at = (key * heads + head) * Head::SIZE;
                tokens[at..at + Head::SIZE].iter().copied()
            })
        })
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn h3_flash_fixed_base_1chip_screen() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _guard = tracing::subscriber::set_default(NpuSubscriber {
        spans: Arc::clone(&spans),
        next_id: AtomicU64::new(1),
    });
    let heads = Seven::SIZE * Duo::SIZE;
    let total_keys = Twenty::SIZE * Span::SIZE;
    let q: Vec<bf16> = random_bf16(Rows::SIZE * heads * Head::SIZE, 0x9e37_79b9_7f4a_7c15)
        .into_iter()
        .map(|x| bf16::from_f32(x.to_f32() * 8.0))
        .collect();
    let k: Vec<bf16> = random_bf16(total_keys * heads * Head::SIZE, 0x2545_f491_4f6c_dd1d)
        .into_iter()
        .enumerate()
        .map(|(at, x)| {
            let absent = at / (heads * Head::SIZE) >= LIVE_KEYS;
            bf16::from_f32(x.to_f32() * if absent { 4.0 } else { 1.0 })
        })
        .collect();
    let v: Vec<bf16> = random_bf16(total_keys * heads * Head::SIZE, 0x1405_7b7e_f767_814f)
        .into_iter()
        .enumerate()
        .map(|(at, x)| {
            let absent = at / (heads * Head::SIZE) >= LIVE_KEYS;
            bf16::from_f32(x.to_f32() * if absent { 4.0 } else { 1.0 })
        })
        .collect();

    let mut device = Device::new(Topology { chips: 1, pes: 8 }).expect("open 1-chip RNGD");
    let query: Queries<Rows, Seven> =
        HostTensor::<bf16, m![Rows, Seven, Duo, Head]>::from_vec(q.clone())
            .to_hbm(&mut device.pdma)
            .await
            .expect("upload q");
    let key: Tokens<Twenty, Seven> =
        HostTensor::<bf16, m![Seven, Duo, Twenty, Span, Head]>::from_vec(head_major(&k, heads))
            .to_hbm(&mut device.pdma)
            .await
            .expect("upload k");
    let value: Tokens<Twenty, Seven> =
        HostTensor::<bf16, m![Seven, Duo, Twenty, Span, Head]>::from_vec(head_major(&v, heads))
            .to_hbm(&mut device.pdma)
            .await
            .expect("upload v");
    let visible: Visible<Twenty> = HostTensor::<bf16, m![Twenty, Span]>::from_vec(
        (0..total_keys)
            .map(|at| bf16::from_f32(if at < LIVE_KEYS { 1.0 } else { 0.0 }))
            .collect::<Vec<_>>(),
    )
    .to_hbm(&mut device.pdma)
    .await
    .expect("upload vis");
    let count = KeyCount::<Twenty>::upload(&mut device, LIVE_KEYS)
        .await
        .expect("upload count");
    let mut output: Queries<Rows, Seven> = HostTensor::<bf16, m![Rows, Seven, Duo, Head]>::zero()
        .to_hbm(&mut device.pdma)
        .await
        .expect("alloc out");

    let env_u = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (warmup, iters) = (env_u("H3_FLASH_WARMUP", 2), env_u("H3_FLASH_ITERS", 5));
    let (mut host_us, mut task_us) = (Vec::with_capacity(iters), Vec::with_capacity(iters));
    for step in 0..warmup + iters {
        spans.lock().expect("lock").clear();
        let t0 = Instant::now();
        launch(
            run_h3_flash_fixed_base,
            (
                &mut device,
                &query,
                &key,
                &value,
                &visible,
                &count,
                &mut output,
            ),
        )
        .await
        .expect("launch flash");
        if step >= warmup {
            host_us.push(t0.elapsed().as_secs_f64() * 1e6);
            let cap = spans.lock().expect("lock").clone();
            let cyc = cap
                .iter()
                .filter(|s| s.name == "Task")
                .map(|s| s.end.saturating_sub(s.begin))
                .max()
                .unwrap_or(0);
            task_us.push(cyc as f64 / 2e3);
        }
    }
    let got = output
        .to_host::<m![Rows, Seven, Duo, Head]>(&mut device.pdma)
        .await
        .expect("read out")
        .into_vec();

    let scale = f32::from_bits(INVERSE_ROOT as u32) as f64;
    let (mut error, mut norm, mut worst) = (0.0f64, 0.0f64, 0.0f64);
    for row in (0..Rows::SIZE).step_by(ROW_STRIDE) {
        for head in 0..heads {
            let at = |t: &[bf16], r: usize, d: usize| {
                t[(r * heads + head) * Head::SIZE + d].to_f32() as f64
            };
            let scores: Vec<f64> = (0..LIVE_KEYS)
                .map(|key| {
                    let dot: f64 = (0..Head::SIZE)
                        .map(|d| at(&q, row, d) * at(&k, key, d))
                        .sum();
                    scale * bf16::from_f32(dot as f32).to_f32() as f64
                })
                .collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let mass: f64 = weights.iter().sum();
            for d in 0..Head::SIZE {
                let want = weights
                    .iter()
                    .enumerate()
                    .map(|(key, w)| w * at(&v, key, d))
                    .sum::<f64>()
                    / mass;
                let found = at(&got, row, d);
                assert!(found.is_finite(), "row {row} head {head} d {d}: {found}");
                error += (found - want).powi(2);
                norm += want.powi(2);
                worst = worst.max((found - want).abs());
            }
        }
    }
    let rel_l2 = (error / norm).sqrt();
    eprintln!(
        "H3_FLASH_SCREEN rel_l2={rel_l2:.3e} worst={worst:.3e} host_us={host_us:?} task_us={task_us:?}"
    );
    assert!(rel_l2 <= 1e-2, "relative L2 {rel_l2} > 1e-2");
}
