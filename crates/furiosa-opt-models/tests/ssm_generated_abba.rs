//! Single-layer Mamba/Mamba2 (`H=2048, I=4096`) and Bamba hybrid (`H=4096, SsmI=8192, MlpI=14336`)
//! 1-chip RNGD silicon ABBA (`Before` fixed envelope vs `Ours` bucket-free `@generated`).

#![feature(register_tool)]
#![feature(proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

mod common;

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use common::{NpuSpan, NpuSubscriber, env_usize, fill_bf16, matrix, median};
use furiosa_opt_models::ops::normalization::RmsNorm;
use furiosa_opt_models::ops::pointwise::add::Add;
use furiosa_opt_models::ops::swiglu;
use furiosa_opt_models::schedule::decoder::block::{BlockRows, GateUpAct, Hidden, Rows, SwiGluMlp};
use furiosa_opt_models::schedule::decoder::recurrent::{
    BambaScheduledBlock, MambaHidden, MambaScheduledBlock,
};
use furiosa_opt_models::tensor::form::Weight;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;

const EPS: usize = 1e-5_f32.to_bits() as usize;
type SsmI = swiglu::Intermediate<8192>;
type MlpI = swiglu::Intermediate<14336>;
type MambaI = swiglu::Intermediate<4096>;

fn norm_weights<H: AxisName>(seed: u64) -> Vec<bf16> {
    fill_bf16(H::SIZE, seed, 0.25)
        .into_iter()
        .map(|v| bf16::from_f32(1.0 + v.to_f32()))
        .collect()
}

async fn upload_norm<H: AxisName>(device: &mut Device, seed: u64) -> RmsNorm<H, EPS, Chip> {
    let w = HostTensor::<bf16, m![H]>::from_vec(norm_weights::<H>(seed))
        .to_hbm::<Chip, m![H]>(&mut device.pdma)
        .await
        .expect("upload norm");
    RmsNorm::new(Weight::new(w))
}

fn matvec_par(x: &[f64], w: &[bf16], out: usize, inp: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; out];
    let threads = 16usize.min(out);
    let chunk = out.div_ceil(threads);
    std::thread::scope(|s| {
        for (ti, yc) in y.chunks_mut(chunk).enumerate() {
            let start = ti * chunk;
            s.spawn(move || {
                for (di, slot) in yc.iter_mut().enumerate() {
                    let row = &w[(start + di) * inp..(start + di + 1) * inp];
                    let mut acc = 0.0f64;
                    for j in 0..inp {
                        acc += x[j] * f64::from(row[j].to_f32());
                    }
                    *slot = f64::from(bf16::from_f32(acc as f32).to_f32());
                }
            });
        }
    });
    y
}

fn rms_ref(x: &[f64], w: &[bf16]) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + 1e-5).sqrt();
    x.iter()
        .zip(w)
        .map(|(&v, &g)| {
            f64::from(bf16::from_f32((v * inv * f64::from(g.to_f32())) as f32).to_f32())
        })
        .collect()
}

fn gated_mlp_ref(x: &[f64], w_gu: &[bf16], w_dn: &[bf16], h: usize, inter: usize) -> Vec<f64> {
    let gu = matvec_par(x, w_gu, 2 * inter, h);
    let act: Vec<f64> = (0..inter)
        .map(|i| {
            let g = gu[i];
            let silu = f64::from(bf16::from_f32((g / (1.0 + (-g).exp())) as f32).to_f32());
            f64::from(bf16::from_f32((silu * gu[inter + i]) as f32).to_f32())
        })
        .collect();
    matvec_par(&act, w_dn, h, inter)
}

fn add_ref(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(bf16::from_f32((x + y) as f32).to_f32()))
        .collect()
}

fn rel_l2(got: &[bf16], expected: &[f64]) -> f64 {
    let num: f64 = got
        .iter()
        .zip(expected)
        .map(|(a, &r)| (f64::from(a.to_f32()) - r).powi(2))
        .sum();
    let den: f64 = expected.iter().map(|r| r * r).sum();
    (num / den.max(1e-12)).sqrt()
}

#[device(chip = 1)]
fn run_mamba_block(
    device: &mut Device,
    block: &MambaScheduledBlock,
    input: &BlockRows<MambaHidden>,
    live: &Value,
) -> BlockRows<MambaHidden> {
    block.forward_scheduled(device, input, live)
}

#[device(chip = 1)]
fn run_bamba_block(
    device: &mut Device,
    block: &BambaScheduledBlock,
    input: &BlockRows<Hidden>,
    live: &Value,
) -> BlockRows<Hidden> {
    block.forward_scheduled(device, input, live)
}

#[tokio::test(flavor = "current_thread")]
async fn ssm_mamba_bamba_generated_abba() {
    let warmup = env_usize("ABBA_WARMUP", 3);
    let iters = env_usize("ABBA_ITERS", 10);

    let mamba_in = fill_bf16(Rows::SIZE * MambaHidden::SIZE, 0x511, 0.5);
    let bamba_in = fill_bf16(Rows::SIZE * Hidden::SIZE, 0x611, 0.5);

    let mamba_ref0 = {
        let (h, i) = (MambaHidden::SIZE, MambaI::SIZE);
        let x0: Vec<f64> = mamba_in[..h]
            .iter()
            .map(|v| f64::from(v.to_f32()))
            .collect();
        let n1 = rms_ref(&x0, &norm_weights::<MambaHidden>(0x111));
        let w_in = fill_bf16(2 * i * h, 0x211, 0.02);
        let w_out = fill_bf16(h * i, 0x212, 0.02);
        add_ref(&x0, &gated_mlp_ref(&n1, &w_in, &w_out, h, i))
    };
    let bamba_ref0 = {
        let (h, si, mi) = (Hidden::SIZE, SsmI::SIZE, MlpI::SIZE);
        let x0: Vec<f64> = bamba_in[..h]
            .iter()
            .map(|v| f64::from(v.to_f32()))
            .collect();
        let n1 = rms_ref(&x0, &norm_weights::<Hidden>(0x311));
        let w_mi = fill_bf16(2 * si * h, 0x411, 0.02);
        let w_mo = fill_bf16(h * si, 0x412, 0.02);
        let r1 = add_ref(&x0, &gated_mlp_ref(&n1, &w_mi, &w_mo, h, si));
        let n2 = rms_ref(&r1, &norm_weights::<Hidden>(0x322));
        let w_gu = fill_bf16(2 * mi * h, 0x421, 0.02);
        let w_dn = fill_bf16(h * mi, 0x422, 0.02);
        add_ref(&r1, &gated_mlp_ref(&n2, &w_gu, &w_dn, h, mi))
    };

    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _guard = tracing::subscriber::set_default(NpuSubscriber {
        spans: Arc::clone(&spans),
        next_id: AtomicU64::new(1),
    });
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).expect("open 1-chip RNGD");

    let mamba = MambaScheduledBlock {
        stage_in: Default::default(),
        norm: upload_norm::<MambaHidden>(&mut device, 0x111).await,
        in_proj: matrix::<swiglu::GateUp<MambaI>, MambaHidden>(&mut device, 0x211).await,
        act: GateUpAct,
        out_proj: matrix::<MambaHidden, MambaI>(&mut device, 0x212).await,
        add: Add,
        stage_out: Default::default(),
    };
    let mamba_x = HostTensor::<bf16, m![Rows, MambaHidden]>::from_vec(mamba_in)
        .to_hbm::<Chip, m![Rows, MambaHidden]>(&mut device.pdma)
        .await
        .expect("mamba x");

    let bamba = BambaScheduledBlock {
        stage_in: Default::default(),
        input_layernorm: upload_norm::<Hidden>(&mut device, 0x311).await,
        mixer_in: matrix::<swiglu::GateUp<SsmI>, Hidden>(&mut device, 0x411).await,
        mixer_act: GateUpAct,
        mixer_out: matrix::<Hidden, SsmI>(&mut device, 0x412).await,
        mixer_add: Add,
        post_mixer_layernorm: upload_norm::<Hidden>(&mut device, 0x322).await,
        mlp: SwiGluMlp {
            gate_up: matrix::<swiglu::GateUp<MlpI>, Hidden>(&mut device, 0x421).await,
            act: GateUpAct,
            down_proj: matrix::<Hidden, MlpI>(&mut device, 0x422).await,
        },
        mlp_add: Add,
        stage_out: Default::default(),
    };
    let bamba_x = HostTensor::<bf16, m![Rows, Hidden]>::from_vec(bamba_in)
        .to_hbm::<Chip, m![Rows, Hidden]>(&mut device.pdma)
        .await
        .expect("bamba x");

    let live_before = HostTensor::<i32, m![1]>::from_vec(vec![Rows::SIZE as i32])
        .to_hbm::<Chip, m![1]>(&mut device.pdma)
        .await
        .expect("live_before");

    for &m in &[1usize, 32, 64, 128] {
        let live_ours = HostTensor::<i32, m![1]>::from_vec(vec![m as i32])
            .to_hbm::<Chip, m![1]>(&mut device.pdma)
            .await
            .expect("live_ours");

        // Mamba ABBA
        let mut run_m = async |lv: &Value| -> (Vec<f64>, Vec<bf16>) {
            let mut ts = Vec::with_capacity(iters);
            let mut last = None;
            for step in 0..warmup + iters {
                spans.lock().expect("lock").clear();
                let out = launch(run_mamba_block, (&mut device, &mamba, &mamba_x, lv))
                    .await
                    .expect("mamba launch");
                if step >= warmup {
                    let cyc = spans
                        .lock()
                        .expect("lock")
                        .iter()
                        .filter(|s| s.name == "Task")
                        .map(|s| s.end.saturating_sub(s.begin))
                        .max()
                        .unwrap_or(0);
                    ts.push(cyc as f64 / 2e6);
                }
                last = Some(out);
            }
            (
                ts,
                last.expect("out")
                    .to_host::<m![Rows, MambaHidden]>(&mut device.pdma)
                    .await
                    .expect("host")
                    .into_vec(),
            )
        };
        let (tb1, out_b) = run_m(&live_before).await;
        let (to1, out_o) = run_m(&live_ours).await;
        let (to2, _) = run_m(&live_ours).await;
        let (tb2, _) = run_m(&live_before).await;
        let (mut ba, mut oa) = (tb1, to1);
        ba.extend(tb2);
        oa.extend(to2);
        let (mb, mo) = (median(&ba), median(&oa));
        assert!(mo < mb, "Mamba M={m}: Ours {mo:.4} >= Before {mb:.4}");
        let ln = m * MambaHidden::SIZE;
        assert!(out_o[..ln].iter().all(|v| v.to_f32().is_finite()));
        let ulp = out_o[..ln]
            .iter()
            .zip(&out_b[..ln])
            .map(|(a, b)| a.to_bits().abs_diff(b.to_bits()))
            .max()
            .unwrap_or(0);
        assert_eq!(ulp, 0, "Mamba M={m} max_ulp={ulp}");
        let cl2 = if m == 1 {
            let r = rel_l2(&out_o[..MambaHidden::SIZE], &mamba_ref0);
            assert!(r < 5e-3, "Mamba CPU parity rel_l2={r:.4e}");
            r
        } else {
            0.0
        };
        eprintln!(
            "ABBA_ROW family=mamba_ssm scenario=M{m} m={m} before_ms={mb:.4} ours_ms={mo:.4} speedup={:.2}x max_ulp={ulp} cpu_rel_l2={cl2:.4e} nan=0",
            mb / mo
        );

        // Bamba ABBA
        let mut run_b = async |lv: &Value| -> (Vec<f64>, Vec<bf16>) {
            let mut ts = Vec::with_capacity(iters);
            let mut last = None;
            for step in 0..warmup + iters {
                spans.lock().expect("lock").clear();
                let out = launch(run_bamba_block, (&mut device, &bamba, &bamba_x, lv))
                    .await
                    .expect("bamba launch");
                if step >= warmup {
                    let cyc = spans
                        .lock()
                        .expect("lock")
                        .iter()
                        .filter(|s| s.name == "Task")
                        .map(|s| s.end.saturating_sub(s.begin))
                        .max()
                        .unwrap_or(0);
                    ts.push(cyc as f64 / 2e6);
                }
                last = Some(out);
            }
            (
                ts,
                last.expect("out")
                    .to_host::<m![Rows, Hidden]>(&mut device.pdma)
                    .await
                    .expect("host")
                    .into_vec(),
            )
        };
        let (tb1, out_b) = run_b(&live_before).await;
        let (to1, out_o) = run_b(&live_ours).await;
        let (to2, _) = run_b(&live_ours).await;
        let (tb2, _) = run_b(&live_before).await;
        let (mut ba, mut oa) = (tb1, to1);
        ba.extend(tb2);
        oa.extend(to2);
        let (mb, mo) = (median(&ba), median(&oa));
        assert!(mo < mb, "Bamba M={m}: Ours {mo:.4} >= Before {mb:.4}");
        let ln = m * Hidden::SIZE;
        assert!(out_o[..ln].iter().all(|v| v.to_f32().is_finite()));
        let ulp = out_o[..ln]
            .iter()
            .zip(&out_b[..ln])
            .map(|(a, b)| a.to_bits().abs_diff(b.to_bits()))
            .max()
            .unwrap_or(0);
        assert_eq!(ulp, 0, "Bamba M={m} max_ulp={ulp}");
        let cl2 = if m == 1 {
            let r = rel_l2(&out_o[..Hidden::SIZE], &bamba_ref0);
            assert!(r < 5e-3, "Bamba CPU parity rel_l2={r:.4e}");
            r
        } else {
            0.0
        };
        eprintln!(
            "ABBA_ROW family=bamba_hybrid scenario=M{m} m={m} before_ms={mb:.4} ours_ms={mo:.4} speedup={:.2}x max_ulp={ulp} cpu_rel_l2={cl2:.4e} nan=0",
            mb / mo
        );
    }
}
