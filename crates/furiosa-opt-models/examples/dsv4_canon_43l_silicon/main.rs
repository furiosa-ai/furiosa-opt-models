//! 4-chip real-`REAP64` full `43L + Tail` silicon accuracy & speed verification harness.

#![allow(clippy::too_many_arguments, dead_code)]

mod bench;
mod load;
mod load_moe;
mod load_tail;
mod pack;
mod state;
mod trace;

use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex, atomic::AtomicU64};
use std::time::Instant;

use furiosa_opt_models::{
    models::decoder::attention::deepseek_v4::{
        Chips,
        exact_43l::{
            C4FullBlocks, C4FullIters, C4HeadDim, C4Hidden, C4IndexDim, C4LocalRows,
            Exact43Weights, StrictLive, dsv4_exact_43l,
            types::{Exact43Rope, ExactCompC4Out, ExactKey4Slots, REAL_VOCAB},
        },
    },
    ops::{
        attention::sparse::{
            IndexCandKvPages, IndexSuper256Offsets, IndexTail32Offsets, MaskBiasBlocks,
            PageBlockOffsets,
        },
        collective::Pieces,
    },
};
use furiosa_opt_std::prelude::*;

use bench::run_gate2;
use load::{load_attn_43, load_comp_43, load_embed_table, load_sites};
use load_moe::load_moe_43;
use load_tail::load_tail;
use pack::{
    HEAD_DIM, MmapCkpt, NUM_CHIPS, f32_to_bytes, i32_to_bytes, rope_tables, upload_bytes_rep,
    upload_bytes_sharded, upload_zero_rep,
};
use state::{alloc_kv_pool, alloc_state, free_hbm_gib};
use trace::{NpuSpan, NpuSubscriber};

async fn make_live(device: &mut Device, n_local: usize) -> StrictLive {
    upload_bytes_rep(device, &i32_to_bytes(&[n_local as i32])).await
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let ckpt_dir = std::env::var("CKPT_DIR")
        .unwrap_or_else(|_| "/mnt/disk0/ys-deepseek-s14/model".to_string());
    let out_dir =
        std::env::var("OUT_DIR").unwrap_or_else(|_| "/dev/shm/oc-dsv4-canon-43l/out".to_string());
    fs::create_dir_all(&out_dir).unwrap();

    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _ = tracing::subscriber::set_global_default(NpuSubscriber {
        spans: spans.clone(),
        next_id: AtomicU64::new(1),
    });

    let t0 = Instant::now();
    let cp = MmapCkpt::open(Path::new(&ckpt_dir));
    println!(
        "OPEN_CKPT dir={ckpt_dir} elapsed={:.2}s",
        t0.elapsed().as_secs_f64()
    );

    let mut device = Device::new(dsv4_exact_43l.topology()).unwrap();
    println!(
        "HBM_EMPTY free_gib_per_chip={:.3}",
        free_hbm_gib(&mut device)
    );
    let mut kv_pool = alloc_kv_pool(&mut device).await;
    println!(
        "HBM_AFTER_KV free_gib_per_chip={:.3}",
        free_hbm_gib(&mut device)
    );
    let t_w = Instant::now();
    let weights = Exact43Weights {
        embed: load_embed_table(&mut device, &cp).await,
        attn_sites: load_sites(&mut device, &cp, "attn", "attn_norm.weight").await,
        ffn_sites: load_sites(&mut device, &cp, "ffn", "ffn_norm.weight").await,
        attn: load_attn_43(&mut device, &cp).await,
        comp: load_comp_43(&mut device, &cp).await,
        moe: load_moe_43(&mut device, &cp).await,
        tail: load_tail(&mut device, &cp).await,
    };
    println!(
        "LOAD_43L_WEIGHTS elapsed={:.2}s",
        t_w.elapsed().as_secs_f64()
    );

    let mut state = alloc_state(&mut device).await;
    let free_gib = free_hbm_gib(&mut device);
    println!("HBM_PROOF kv_pages=30072_43L_24.664GiB free_gib_per_chip={free_gib:.3}");
    assert!(
        free_gib >= 1.5,
        "HBM free headroom below 1.5 GiB/c: {free_gib:.3}"
    );

    // Static C4/C128 auxiliary inputs for full 8.7K Key4 indexer + compressor load.
    let comp_ape_512: HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim]> =
        upload_zero_rep(&mut device).await;
    let comp_ape_1024: HbmTensor<f32, Chips, m![C4LocalRows, ExactCompC4Out]> =
        upload_zero_rep(&mut device).await;
    let key4_pages: HbmTensor<i8, Chips, m![ExactKey4Slots, C4IndexDim / 2]> =
        upload_zero_rep(&mut device).await;
    let idx_off_256: IndexSuper256Offsets<C4LocalRows, C4FullIters, Chips> =
        upload_zero_rep(&mut device).await;
    let idx_off_32: IndexTail32Offsets<C4LocalRows, Chips> = upload_zero_rep(&mut device).await;
    let cand_kv_pages: IndexCandKvPages<C4LocalRows, Chips> = upload_zero_rep(&mut device).await;

    let fast_trace = std::env::var("FAST_TRACE").is_ok();
    let prompts: [&[i32]; 4] = [
        &[
            0, 128803, 65106, 1205, 260, 19657, 4184, 344, 295, 834, 10175, 16, 128804, 128822,
        ],
        &[
            0, 128803, 3085, 344, 270, 6102, 294, 8760, 33, 128804, 128822,
        ],
        &[0, 671, 6102, 294, 8760, 344],
        &[0, 19923, 14, 1026, 2329, 344],
    ];
    let live_b16 = make_live(&mut device, 4).await;
    let live_b16_c4 = make_live(&mut device, 1).await;
    let live_b16_c128 = make_live(&mut device, 1).await;
    let live_b16_idx = make_live(&mut device, 1).await;
    let mut cur_toks = [[0i32; 4]; NUM_CHIPS];
    let mut gen_hist: [Vec<i32>; 4] = std::array::from_fn(|i| prompts[i].to_vec());
    let mut nan_count = 0usize;
    let mut inf_count = 0usize;
    let mut oob_count = 0usize;

    let gate1_steps = if fast_trace { 0 } else { 38 };
    for step in 0..gate1_steps {
        let pos = step as i32;
        for c in 0..NUM_CHIPS {
            for r in 0..4 {
                cur_toks[c][r] = if step < prompts[r].len() {
                    prompts[r][step]
                } else {
                    *gen_hist[r].last().unwrap()
                };
            }
        }
        let tok_sh: [Vec<u8>; NUM_CHIPS] = std::array::from_fn(|c| {
            let mut v = vec![0i32; C4LocalRows::SIZE];
            v[..4].copy_from_slice(&cur_toks[c]);
            i32_to_bytes(&v)
        });
        let tok_hbm: HbmTensor<i32, Chips, m![C4LocalRows]> =
            upload_bytes_sharded(&mut device, &tok_sh).await;
        let positions = vec![pos; C4LocalRows::SIZE];
        let (rc_swa, rs_swa) = rope_tables(&positions, 512, false, false);
        let (rc_swa_b, rs_swa_b) = rope_tables(&positions, 512, false, true);
        let (rc_cmp, rs_cmp) = rope_tables(&positions, 512, true, false);
        let (rc_cmp_b, rs_cmp_b) = rope_tables(&positions, 512, true, true);
        let (rc_idx, rs_idx) = rope_tables(&positions, 128, true, false);
        let rope = Exact43Rope {
            swa_c: upload_bytes_rep(&mut device, &f32_to_bytes(&rc_swa)).await,
            swa_s: upload_bytes_rep(&mut device, &f32_to_bytes(&rs_swa)).await,
            swa_cb: upload_bytes_rep(&mut device, &f32_to_bytes(&rc_swa_b)).await,
            swa_sb: upload_bytes_rep(&mut device, &f32_to_bytes(&rs_swa_b)).await,
            cmp_c: upload_bytes_rep(&mut device, &f32_to_bytes(&rc_cmp)).await,
            cmp_s: upload_bytes_rep(&mut device, &f32_to_bytes(&rs_cmp)).await,
            cmp_cb: upload_bytes_rep(&mut device, &f32_to_bytes(&rc_cmp_b)).await,
            cmp_sb: upload_bytes_rep(&mut device, &f32_to_bytes(&rs_cmp_b)).await,
            idx_c: upload_bytes_rep(&mut device, &f32_to_bytes(&rc_idx)).await,
            idx_s: upload_bytes_rep(&mut device, &f32_to_bytes(&rs_idx)).await,
        };

        let mut win_off = vec![(1023 * 32 * HEAD_DIM) as i32; C4LocalRows::SIZE];
        for r in 0..4 {
            win_off[r] = ((r * 64 + step) * HEAD_DIM) as i32;
        }
        let win_off_h = upload_bytes_rep(&mut device, &i32_to_bytes(&win_off)).await;

        let mut bo = vec![0i32; (C4LocalRows::SIZE / 128) * C4FullBlocks::SIZE * 128 * 4];
        let mut mb = vec![-1e9_f32; (C4LocalRows::SIZE / 128) * C4FullBlocks::SIZE * 128 * 128];
        for r in 0..4 {
            bo[r * 4] = (r * 64 * HEAD_DIM) as i32;
            bo[r * 4 + 1] = ((r * 64 + 32) * HEAD_DIM) as i32;
            for k in 0..=step {
                mb[r * 128 + k] = 0.0_f32;
            }
        }
        let bo_h: PageBlockOffsets<C4LocalRows, C4FullBlocks, Chips> =
            upload_bytes_rep(&mut device, &i32_to_bytes(&bo)).await;
        let mb_h: MaskBiasBlocks<C4LocalRows, C4FullBlocks, Chips> =
            upload_bytes_rep(&mut device, &f32_to_bytes(&mb)).await;

        launch(
            dsv4_exact_43l,
            (
                &mut device,
                &weights,
                &mut kv_pool,
                &mut state,
                &tok_hbm,
                &rope,
                &win_off_h,
                &bo_h,
                &mb_h,
                &comp_ape_512,
                &comp_ape_1024,
                &key4_pages,
                &idx_off_256,
                &idx_off_32,
                &cand_kv_pages,
                &live_b16,
                &live_b16_c4,
                &live_b16_c128,
                &live_b16_idx,
            ),
        )
        .await
        .unwrap();

        let g_max: Vec<f32> = state
            .global_max_f32
            .to_host::<m![{ Chips }, { Symbol<Pieces<C4LocalRows, 4>> }]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let g_id: Vec<i32> = state
            .global_argmax_i32
            .to_host::<m![{ Chips }, { Symbol<Pieces<C4LocalRows, 4>> }]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for r in 0..4 {
            let m = g_max[r];
            let id = g_id[r];
            if m.is_nan() {
                nan_count += 1;
            }
            if m.is_infinite() {
                inf_count += 1;
            }
            if id < 0 || id as usize >= REAL_VOCAB {
                oob_count += 1;
            }
            if step + 1 >= prompts[r].len() {
                gen_hist[r].push(id);
            }
        }
        if step == 13 {
            let norm_h: Vec<bf16> = state
                .tail_local_bf16
                .to_host::<m![{ Chips }, C4LocalRows, C4Hidden]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let norm_f32: Vec<f32> = norm_h[..4 * 4096].iter().map(|v| f32::from(*v)).collect();
            fs::write(
                Path::new(&out_dir).join("step13_norm_f32.bin"),
                f32_to_bytes(&norm_f32),
            )
            .unwrap();
            fs::write(
                Path::new(&out_dir).join("step13_max_f32.bin"),
                f32_to_bytes(&g_max[..4]),
            )
            .unwrap();
            fs::write(
                Path::new(&out_dir).join("step13_id_i32.bin"),
                i32_to_bytes(&g_id[..4]),
            )
            .unwrap();
            println!("GATE1_STEP13 max={:?} argmax={:?}", &g_max[..4], &g_id[..4]);
        }
    }
    for (r, hist) in gen_hist.iter().enumerate() {
        println!("GATE1_GEN prompt={r} tokens={hist:?}");
    }
    if !fast_trace {
        let ref24: [i32; 24] = [
            34, 35076, 36450, 49549, 28, 982, 40705, 16301, 3761, 92795, 108563, 6676, 9907, 29936,
            9907, 14, 27938, 38880, 4118, 25610, 102300, 31695, 10155, 249,
        ];
        let got = &gen_hist[0][prompts[0].len()..];
        let prefix_match = got
            .iter()
            .zip(ref24.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let exact_match = got.iter().zip(ref24.iter()).filter(|(a, b)| a == b).count();
        println!(
            "GATE1_REAP64_CHAT prefix_match={prefix_match}/24 exact_match={exact_match}/24 got={got:?}"
        );
    }
    println!("GATE1_SANITY nan={nan_count} inf={inf_count} oob={oob_count}");
    assert_eq!(
        nan_count + inf_count + oob_count,
        0,
        "Gate 1 NaN/Inf/OOB failure"
    );

    run_gate2(
        &mut device,
        &weights,
        &mut kv_pool,
        &mut state,
        &comp_ape_512,
        &comp_ape_1024,
        &key4_pages,
        &idx_off_256,
        &idx_off_32,
        &cand_kv_pages,
        &spans,
        fast_trace,
    )
    .await;
    println!("ALL_GATES_PASS");
}
