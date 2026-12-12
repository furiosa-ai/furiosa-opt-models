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
fn run_h3_flash_single_pass(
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
        { Flash::SinglePass },
    >::default()
    .forward(device, (query, key, value, (visible, keys)));
    result
        .view()
        .to_hbm_view(&mut device.tdma, output.view_mut());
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
    let (warmup, iters) = (env_u("H3_FLASH_WARMUP", 3), env_u("H3_FLASH_ITERS", 10));
    let (mut before_us, mut ours_us) = (Vec::new(), Vec::new());
    let (mut before_got, mut ours_got) = (Vec::new(), Vec::new());
    for &is_ours in &[false, true, true, false] {
        for step in 0..warmup + iters {
            spans.lock().expect("lock").clear();
            let t0 = Instant::now();
            if is_ours {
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
                .expect("launch flash fixed_base");
            } else {
                launch(
                    run_h3_flash_single_pass,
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
                .expect("launch flash single_pass");
            }
            if step >= warmup {
                let _ = t0.elapsed();
                let cyc = spans
                    .lock()
                    .expect("lock")
                    .iter()
                    .filter(|s| s.name == "Task")
                    .map(|s| s.end.saturating_sub(s.begin))
                    .max()
                    .unwrap_or(0);
                if is_ours {
                    ours_us.push(cyc as f64 / 2e3);
                } else {
                    before_us.push(cyc as f64 / 2e3);
                }
            }
        }
        let readback = output
            .to_host::<m![Rows, Seven, Duo, Head]>(&mut device.pdma)
            .await
            .expect("read out")
            .into_vec();
        if is_ours {
            ours_got = readback;
        } else {
            before_got = readback;
        }
    }

    assert!(
        ours_got.iter().all(|v| v.to_f32().is_finite()),
        "ours non-finite"
    );
    assert!(
        before_got.iter().all(|v| v.to_f32().is_finite()),
        "before non-finite"
    );

    let median = |vals: &[f64]| {
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        0.5 * (s[(s.len() - 1) / 2] + s[s.len() / 2])
    };
    let (b_med, o_med) = (median(&before_us), median(&ours_us));
    let ab_rel_l2 = {
        let (mut e, mut n) = (0.0f64, 0.0f64);
        for (a, b) in ours_got.iter().zip(&before_got) {
            let (af, bf) = (f64::from(a.to_f32()), f64::from(b.to_f32()));
            e += (af - bf).powi(2);
            n += bf.powi(2);
        }
        (e / n.max(1e-30)).sqrt()
    };

    let scale = f32::from_bits(INVERSE_ROOT as u32) as f64;
    let sample_rows: Vec<usize> = (0..Rows::SIZE).step_by(ROW_STRIDE).collect();
    let partials: Vec<(f64, f64, f64, f64)> = std::thread::scope(|scope| {
        let handles: Vec<_> = sample_rows
            .iter()
            .flat_map(|&row| {
                let (q, k, v, ours, before) = (&q, &k, &v, &ours_got, &before_got);
                (0..heads).map(move |head| {
                    scope.spawn(move || {
                        let at = |t: &[bf16], r: usize, d: usize| {
                            t[(r * heads + head) * Head::SIZE + d].to_f32() as f64
                        };
                        let scores: Vec<f64> = (0..LIVE_KEYS)
                            .map(|key| {
                                let dot: f64 =
                                    (0..Head::SIZE).map(|d| at(q, row, d) * at(k, key, d)).sum();
                                scale * bf16::from_f32(dot as f32).to_f32() as f64
                            })
                            .collect();
                        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                        let mass: f64 = weights.iter().sum();
                        let (mut e_o, mut e_b, mut norm, mut worst) = (0.0, 0.0, 0.0, 0.0f64);
                        for d in 0..Head::SIZE {
                            let want = weights
                                .iter()
                                .enumerate()
                                .map(|(key, w)| w * at(v, key, d))
                                .sum::<f64>()
                                / mass;
                            let fo = at(ours, row, d);
                            let fb = at(before, row, d);
                            e_o += (fo - want).powi(2);
                            e_b += (fb - want).powi(2);
                            norm += want.powi(2);
                            worst = worst.max((fo - want).abs());
                        }
                        (e_o, e_b, norm, worst)
                    })
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("join"))
            .collect()
    });
    let (e_o, e_b, norm, worst) = partials.into_iter().fold(
        (0.0f64, 0.0f64, 0.0f64, 0.0f64),
        |(ao, ab, an, aw), (eo, eb, n, w)| (ao + eo, ab + eb, an + n, aw.max(w)),
    );
    let ours_rel_l2 = (e_o / norm).sqrt();
    let before_rel_l2 = (e_b / norm).sqrt();
    eprintln!(
        "H3_FLASH_ABBA before_us={b_med:.2} ours_us={o_med:.2} speedup={:.3}x ours_cpu_rel_l2={ours_rel_l2:.4e} before_cpu_rel_l2={before_rel_l2:.4e} ab_rel_l2={ab_rel_l2:.4e} worst={worst:.3e}",
        b_med / o_med,
    );
    assert!(o_med < b_med, "ours {o_med}us >= before {b_med}us");
    assert!(ours_rel_l2 <= 5e-3, "ours relative L2 {ours_rel_l2} > 5e-3");
    assert!(
        before_rel_l2 <= 5e-3,
        "before relative L2 {before_rel_l2} > 5e-3"
    );
}
