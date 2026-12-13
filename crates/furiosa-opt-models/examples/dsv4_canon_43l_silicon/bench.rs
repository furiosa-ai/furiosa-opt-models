//! Gate 2 4-chip silicon benchmark across `[B16, D1664, D1792, D1920, D2048]`.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use furiosa_opt_models::{
    models::decoder::attention::deepseek_v4::{
        Chips,
        exact_43l::{
            C4FullBlocks, C4FullIters, C4HeadDim, C4IndexDim, C4LocalRows, Exact43State,
            Exact43Weights, StrictLive, dsv4_exact_43l,
            types::{Exact43Rope, ExactCompC4Out, ExactKey4Slots, KvPool43, REAL_VOCAB},
        },
    },
    ops::attention::sparse::{
        IndexCandKvPages, IndexSuper256Offsets, IndexTail32Offsets, MaskBiasBlocks,
        PageBlockOffsets,
    },
};
use furiosa_opt_std::prelude::*;

use crate::pack::{
    HEAD_DIM, NUM_CHIPS, f32_to_bytes, i32_to_bytes, rope_tables, upload_bytes_rep,
    upload_bytes_sharded,
};
use crate::trace::{NpuSpan, summarize_trace, task_ms};

async fn make_live(device: &mut Device, n_local: usize) -> StrictLive {
    upload_bytes_rep(device, &i32_to_bytes(&[n_local as i32])).await
}

#[allow(clippy::too_many_arguments)]
pub async fn run_gate2(
    device: &mut Device,
    weights: &Exact43Weights,
    kv_pool: &mut KvPool43,
    state: &mut Exact43State,
    comp_ape_512: &HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim]>,
    comp_ape_1024: &HbmTensor<f32, Chips, m![C4LocalRows, ExactCompC4Out]>,
    key4_pages: &HbmTensor<i8, Chips, m![ExactKey4Slots, C4IndexDim / 2]>,
    idx_off_256: &IndexSuper256Offsets<C4LocalRows, C4FullIters, Chips>,
    idx_off_32: &IndexTail32Offsets<C4LocalRows, Chips>,
    cand_kv_pages: &IndexCandKvPages<C4LocalRows, Chips>,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    fast_trace: bool,
) {
    let sharded_rope = |dim: usize, cmp: bool, conj: bool, sin: bool| -> [Vec<u8>; NUM_CHIPS] {
        std::array::from_fn(|c| {
            let pos: Vec<i32> = (0..C4LocalRows::SIZE as i32)
                .map(|i| 64 + ((c as i32 * 131 + i * 3) % 1024))
                .collect();
            let (rc, rs) = rope_tables(&pos, dim, cmp, conj);
            f32_to_bytes(if sin { &rs } else { &rc })
        })
    };
    let rope = Exact43Rope {
        swa_c: upload_bytes_sharded(device, &sharded_rope(512, false, false, false)).await,
        swa_s: upload_bytes_sharded(device, &sharded_rope(512, false, false, true)).await,
        swa_cb: upload_bytes_sharded(device, &sharded_rope(512, false, true, false)).await,
        swa_sb: upload_bytes_sharded(device, &sharded_rope(512, false, true, true)).await,
        cmp_c: upload_bytes_sharded(device, &sharded_rope(512, true, false, false)).await,
        cmp_s: upload_bytes_sharded(device, &sharded_rope(512, true, false, true)).await,
        cmp_cb: upload_bytes_sharded(device, &sharded_rope(512, true, true, false)).await,
        cmp_sb: upload_bytes_sharded(device, &sharded_rope(512, true, true, true)).await,
        idx_c: upload_bytes_sharded(device, &sharded_rope(128, true, false, false)).await,
        idx_s: upload_bytes_sharded(device, &sharded_rope(128, true, false, true)).await,
    };

    let tok_t_sh: [Vec<u8>; NUM_CHIPS] = std::array::from_fn(|c| {
        let v: Vec<i32> = (0..C4LocalRows::SIZE)
            .map(|i| (((c * 1009 + i) * 97 + 13) % REAL_VOCAB) as i32)
            .collect();
        i32_to_bytes(&v)
    });
    let tok_h = upload_bytes_sharded(device, &tok_t_sh).await;
    let win_off_t: Vec<i32> = (0..C4LocalRows::SIZE)
        .map(|r| (((r % 1000) * 32 + 31) * HEAD_DIM) as i32)
        .collect();
    let win_off_h = upload_bytes_rep(device, &i32_to_bytes(&win_off_t)).await;

    let mut bo_t = vec![0i32; (C4LocalRows::SIZE / 128) * C4FullBlocks::SIZE * 128 * 4];
    for w in 0..(C4LocalRows::SIZE / 128) {
        for b in 0..C4FullBlocks::SIZE {
            for r in 0..128 {
                for p in 0..4 {
                    let page = ((w * 128 + r + b * 4 + p) % 1000) as i32;
                    bo_t[((w * C4FullBlocks::SIZE + b) * 128 + r) * 4 + p] =
                        page * (32 * HEAD_DIM) as i32;
                }
            }
        }
    }
    let bo_h: PageBlockOffsets<C4LocalRows, C4FullBlocks, Chips> =
        upload_bytes_rep(device, &i32_to_bytes(&bo_t)).await;
    let mb_h: MaskBiasBlocks<C4LocalRows, C4FullBlocks, Chips> = upload_bytes_rep(
        device,
        &f32_to_bytes(&vec![
            0.0_f32;
            (C4LocalRows::SIZE / 128)
                * C4FullBlocks::SIZE
                * 128
                * 128
        ]),
    )
    .await;

    let mut idx256 = vec![0i32; (C4LocalRows::SIZE / 128) * C4FullIters::SIZE * 128 * 4];
    for (i, slot) in idx256.iter_mut().enumerate() {
        *slot = ((i % 128) * 256 * 64) as i32;
    }
    let idx256_h: IndexSuper256Offsets<C4LocalRows, C4FullIters, Chips> =
        upload_bytes_rep(device, &i32_to_bytes(&idx256)).await;
    let mut idx32 = vec![0i32; (C4LocalRows::SIZE / 128) * 128 * 4];
    for (i, slot) in idx32.iter_mut().enumerate() {
        *slot = ((i % 1024) * 32 * 64) as i32;
    }
    let idx32_h: IndexTail32Offsets<C4LocalRows, Chips> =
        upload_bytes_rep(device, &i32_to_bytes(&idx32)).await;
    let _ = (idx_off_256, idx_off_32);

    let cells: &[(&str, usize)] = if fast_trace {
        &[("D1792", 448)]
    } else {
        &[
            ("B16", 4),
            ("D1664", 416),
            ("D1792", 448),
            ("D1920", 480),
            ("D2048", 512),
        ]
    };
    let iter_modes: &[usize] = &[1, 2];
    for &n_idx_iters in iter_modes {
        let live_idx = make_live(device, n_idx_iters).await;
        for &(name, n_local) in cells {
            let live = make_live(device, n_local).await;
            let live_c4 = make_live(device, n_local.div_ceil(4)).await;
            let live_c128 = make_live(device, n_local.div_ceil(128)).await;
            for _ in 0..2 {
                launch(
                    dsv4_exact_43l,
                    (
                        device,
                        weights,
                        kv_pool,
                        state,
                        &tok_h,
                        &rope,
                        &win_off_h,
                        &bo_h,
                        &mb_h,
                        comp_ape_512,
                        comp_ape_1024,
                        key4_pages,
                        &idx256_h,
                        &idx32_h,
                        cand_kv_pages,
                        &live,
                        &live_c4,
                        &live_c128,
                        &live_idx,
                    ),
                )
                .await
                .unwrap();
            }
            let mut tasks = Vec::new();
            let mut hosts = Vec::new();
            for it in 0..3 {
                spans.lock().unwrap().clear();
                let ti = Instant::now();
                launch(
                    dsv4_exact_43l,
                    (
                        device,
                        weights,
                        kv_pool,
                        state,
                        &tok_h,
                        &rope,
                        &win_off_h,
                        &bo_h,
                        &mb_h,
                        comp_ape_512,
                        comp_ape_1024,
                        key4_pages,
                        &idx256_h,
                        &idx32_h,
                        cand_kv_pages,
                        &live,
                        &live_c4,
                        &live_c128,
                        &live_idx,
                    ),
                )
                .await
                .unwrap();
                let host_ms = ti.elapsed().as_secs_f64() * 1e3;
                let sp = spans.lock().unwrap().clone();
                tasks.push(task_ms(&sp));
                hosts.push(host_ms);
                if it == 0 && name == "D1792" {
                    summarize_trace(&format!("43L_D1792_I{n_idx_iters}"), &sp);
                }
            }
            tasks.sort_by(f64::total_cmp);
            hosts.sort_by(f64::total_cmp);
            println!(
                "TIMING_43L idx_iters={n_idx_iters} cell={name} global={} local={n_local} task_ms={:.3} host_ms={:.3} all_task={tasks:.3?}",
                n_local * 4,
                tasks[1],
                hosts[1]
            );
        }
    }
}
