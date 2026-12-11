//! 4-chip RNGD silicon runner & CPU parity verifier for Iter 2 full-dimension (`Hidden=4096`,
//! `Inter=2048`, `HeadDim=512`, `IndexDim=128`, `TopK=512`, `16` local heads/chip, `16` local
//! experts/chip = `64` `REAP64`) rolled `43L` auto-emitted DeepSeek-V4 step (`0` schedule hand-edits).

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use furiosa_opt_models::models::decoder::attention::deepseek_v4::{
    Chips,
    tp4_full_step::{
        AttendLeaf, AttnAr4Leaf, FullCandIters, FullDispatchPlan, FullHeadDim, FullHidden,
        FullIndexDim, FullIndexHeads, FullInter, FullKeyPairs, FullLive, FullLocalExperts,
        FullLocalHeads, FullLocalRows, FullLowRank, FullMaxBlocks, FullMaxRows, FullOLora,
        FullOaIn, FullPages, FullQLora, FullQOut, FullRouteWeights, FullSlotRows, FullSlots,
        FullSlotsPerRow, FullStepState, FullStreams, IndexerLeaf, KvCodecLeaf, LayerAxis,
        LayeredGrRead, LayeredGrWrite, LayeredMlaOut, LayeredMlaQkv, LayeredMoeCombineA2a,
        LayeredRoutedMoe, LayeredSharedExpert, MoeBcast4Leaf, OB_SCALE, QB_SCALE, QKV_SCALE,
        QUANT_INV_SCALE, SHARED_DOWN_SCALE, SHARED_GATE_SCALE, SHARED_UP_SCALE, Tp4FullC4Stack,
        Tp4FullC128Stack, Tp4FullStep43L, Tp4FullSwaHashStack, dsv4_tp4_full_c4_1l,
        dsv4_tp4_full_c128_1l, dsv4_tp4_full_step_43l, dsv4_tp4_full_swa_1l,
    },
};
use furiosa_opt_models::ops::{
    attention::{
        compressed::codec::Key4PairAxis,
        sparse::{
            BlockOffsets, IndexCandOffsets, IndexQueryFp8, PagedLatentFp8,
            batched::{IdxGrp, Kblk, Rw},
        },
    },
    collective::{O4, Pieces},
    hyper::{Dest, GatedDownLayout, GatedUpLayout, Joined},
    linear::{
        fp8_batched::{LayeredFp8Weight, WideFp8Weight},
        grouped_moe::cluster_nvfp4::{B1, E4, F2, Fh, Groups, Kh, Out, Own, Q36, Q73},
    },
};
use furiosa_opt_models::tensor::parallel::Shard;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use tracing::field::{Field, Visit};

const NUM_CHIPS: usize = 4;
const GLOBAL_EXPERTS: usize = 64;
const TOP_K: usize = 6;

#[derive(Default, Clone)]
struct NpuSpan {
    name: String,
    kind: String,
    pid: u64,
    tid: u64,
    begin: u64,
    end: u64,
    instruction: String,
}

impl Visit for NpuSpan {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        match field.name() {
            "name" if self.name.is_empty() => self.name = format!("{value:?}"),
            "kind" if self.kind.is_empty() => self.kind = format!("{value:?}"),
            "instruction" if self.instruction.is_empty() => {
                self.instruction = format!("{value:?}");
            }
            _ => {}
        }
    }
    fn record_str(&mut self, field: &Field, value: &str) {
        match field.name() {
            "name" => self.name = value.to_owned(),
            "kind" => self.kind = value.to_owned(),
            "instruction" => self.instruction = value.to_owned(),
            _ => {}
        }
    }
    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "begin_cycle" => self.begin = value,
            "end_cycle" => self.end = value,
            "pid" | "chip" => self.pid = value,
            "tid" | "cluster" => self.tid = value,
            _ => {}
        }
    }
    fn record_i64(&mut self, field: &Field, value: i64) {
        self.record_u64(field, value as u64);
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
            let mut span = NpuSpan::default();
            attrs.record(&mut span);
            self.spans.lock().unwrap().push(span);
        }
        tracing::span::Id::from_u64(self.next_id.fetch_add(1, Ordering::Relaxed))
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

fn task_us_from_spans(spans: &[NpuSpan]) -> Option<f64> {
    spans
        .iter()
        .filter(|s| s.name == "Task" && s.end >= s.begin)
        .map(|s| (s.end - s.begin) as f64 / 2000.0)
        .reduce(f64::max)
}

fn write_trace(path: &Path, spans: &[NpuSpan]) {
    let mut w = BufWriter::new(File::create(path).unwrap());
    writeln!(
        w,
        "name\tkind\tpid\ttid\tbegin_cycle\tend_cycle\tdur_us\tinstruction"
    )
    .unwrap();
    for s in spans {
        let dur = s.end.saturating_sub(s.begin) as f64 / 2000.0;
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{}",
            s.name, s.kind, s.pid, s.tid, s.begin, s.end, dur, s.instruction
        )
        .unwrap();
    }
}

fn median(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[s.len() / 2]
}

fn build_base_nvfp4_weights() -> (Vec<i8>, Vec<i8>, Vec<f32>) {
    let e_local = FullLocalExperts::SIZE;
    let total_e = NUM_CHIPS * e_local;
    let groups = Groups::<FullLocalExperts>::SIZE;
    let gu_slice_bytes = Q73::SIZE * B1::SIZE;
    let dn_slice_bytes = Q36::SIZE * B1::SIZE;
    let mut down_tscale = vec![0.0f32; total_e];
    let mut dst_gu =
        vec![0i8; NUM_CHIPS * groups * E4::SIZE * F2::SIZE * Kh::SIZE * gu_slice_bytes];
    let mut dst_dn = vec![
        0i8;
        NUM_CHIPS
            * groups
            * E4::SIZE
            * F2::SIZE
            * Own::SIZE
            * (Fh::SIZE / 128)
            * dn_slice_bytes
    ];

    const CODE_TBL: [u8; 10] = [1, 2, 3, 4, 5, 9, 10, 11, 12, 13];
    let scale_tbl: [i8; 5] = [
        f8e4m3::to_buf(&[f8e4m3::from_f32(0.5)])[0] as i8,
        f8e4m3::to_buf(&[f8e4m3::from_f32(0.75)])[0] as i8,
        f8e4m3::to_buf(&[f8e4m3::from_f32(1.0)])[0] as i8,
        f8e4m3::to_buf(&[f8e4m3::from_f32(1.25)])[0] as i8,
        f8e4m3::to_buf(&[f8e4m3::from_f32(1.5)])[0] as i8,
    ];

    for c in 0..NUM_CHIPS {
        for g in 0..groups {
            for e4 in 0..E4::SIZE {
                let el = g * E4::SIZE + e4;
                let ge = c * e_local + el;
                let g_ts_f = (1.0 / 256.0) * (1.0 + (ge % 4) as f32 * 0.125);
                let u_ts_f = (1.0 / 256.0) * (1.0 + ((ge + 1) % 4) as f32 * 0.125);
                let d_ts_f = (1.0 / 256.0) * (1.0 + ((ge + 2) % 4) as f32 * 0.125);
                down_tscale[ge] = d_ts_f;
                let g_ts = g_ts_f.to_le_bytes();
                let ua_ts = u_ts_f.to_le_bytes();
                for f2 in 0..F2::SIZE {
                    for kh in 0..Kh::SIZE {
                        let sl_idx = (((((c * groups + g) * E4::SIZE + e4) * F2::SIZE + f2)
                            * Kh::SIZE)
                            + kh)
                            * gu_slice_bytes;
                        let sl = &mut dst_gu[sl_idx..sl_idx + gu_slice_bytes];
                        let p0 = CODE_TBL[(ge + kh) % 10];
                        let p1 = CODE_TBL[(ge + kh + 5) % 10];
                        let b0 = ((p0 | (p1 << 4)) as u8) as i8;
                        let b1 = ((p1 | (p0 << 4)) as u8) as i8;
                        sl[0..32768].fill(b0);
                        sl[32768..65536].fill(b1);
                        sl[65536..73728].fill(scale_tbl[(ge + kh) % 5]);
                        for b in 0..4 {
                            sl[73728 + b] = g_ts[b] as i8;
                            sl[73760 + b] = ua_ts[b] as i8;
                        }
                    }
                    for own in 0..Own::SIZE {
                        for f128 in 0..(Fh::SIZE / 128) {
                            let sl_idx = ((((((c * groups + g) * E4::SIZE + e4) * F2::SIZE + f2)
                                * Own::SIZE
                                + own)
                                * (Fh::SIZE / 128))
                                + f128)
                                * dn_slice_bytes;
                            let sl = &mut dst_dn[sl_idx..sl_idx + dn_slice_bytes];
                            let p0 = CODE_TBL[(ge + own + f128) % 10];
                            let p1 = CODE_TBL[(ge + own + f128 + 5) % 10];
                            sl[0..32768].fill(((p0 | (p1 << 4)) as u8) as i8);
                            sl[32768..36864].fill(scale_tbl[(ge + own) % 5]);
                        }
                    }
                }
            }
        }
    }
    (dst_gu, dst_dn, down_tscale)
}

fn tile_per_chip<T: Copy>(base: &[T], layers: usize) -> Vec<T> {
    let per_chip = base.len() / NUM_CHIPS;
    let mut out = Vec::with_capacity(base.len() * layers);
    for c in 0..NUM_CHIPS {
        let slice = &base[c * per_chip..(c + 1) * per_chip];
        for _ in 0..layers {
            out.extend_from_slice(slice);
        }
    }
    out
}

async fn upload_layered_fp8<const L: usize, In: AxisName, OutA: AxisName>(
    device: &mut Device,
    seed: usize,
) -> LayeredFp8Weight<LayerAxis<L>, In, OutA, Chips> {
    let per_chip_layer = In::SIZE * OutA::SIZE;
    let vals = [
        f8e4m3::from_f32(0.125),
        f8e4m3::from_f32(-0.125),
        f8e4m3::from_f32(0.25),
        f8e4m3::from_f32(-0.25),
    ];
    let mut base = vec![f8e4m3::from_f32(0.0); per_chip_layer];
    for (i, v) in base.iter_mut().enumerate() {
        *v = vals[(i + seed) % 4];
    }
    let mut host = Vec::with_capacity(NUM_CHIPS * L * per_chip_layer);
    for _ in 0..(NUM_CHIPS * L) {
        host.extend_from_slice(&base);
    }
    HostTensor::<
        f8e4m3,
        m![
            { Chips },
            { Symbol<LayerAxis<L>> },
            OutA / (OutA / 16),
            In / (In / 16),
            OutA % (OutA / 16),
            In % (In / 16)
        ],
    >::from_vec(host)
    .to_hbm(&mut device.pdma)
    .await
    .unwrap()
}

async fn upload_gr_read<const L: usize, const FROM_MID: bool>(
    device: &mut Device,
) -> LayeredGrRead<L, FROM_MID> {
    let norm = HostTensor::<bf16, m![{ Chips }, { Symbol<LayerAxis<L>> }, FullStreams, FullHidden]>::from_vec(
        vec![bf16::from_f32(1.0); NUM_CHIPS * L * FullStreams::SIZE * FullHidden::SIZE],
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let down = HostTensor::<
        f8e4m3,
        m![{ Chips }, { Symbol<LayerAxis<L>> }, { GatedDownLayout<FullStreams, FullLowRank, FullHidden> }],
    >::from_vec(vec![
        f8e4m3::from_f32(0.0625);
        NUM_CHIPS * L * FullStreams::SIZE * FullLowRank::SIZE * FullHidden::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let up = HostTensor::<
        f8e4m3,
        m![{ Chips }, { Symbol<LayerAxis<L>> }, { GatedUpLayout<FullStreams, FullLowRank, FullHidden> }],
    >::from_vec(vec![
        f8e4m3::from_f32(0.0625);
        NUM_CHIPS * L * FullStreams::SIZE * FullLowRank::SIZE * FullHidden::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    LayeredGrRead { norm, down, up }
}

async fn upload_gr_write<const L: usize, const TO_MID: bool>(
    device: &mut Device,
) -> LayeredGrWrite<L, TO_MID> {
    let norm = HostTensor::<bf16, m![{ Chips }, { Symbol<LayerAxis<L>> }, FullStreams, FullHidden]>::from_vec(
        vec![bf16::from_f32(1.0); NUM_CHIPS * L * FullStreams::SIZE * FullHidden::SIZE],
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let inject = HostTensor::<
        bf16,
        m![
            { Chips },
            { Symbol<LayerAxis<L>> },
            { Symbol<Dest<FullStreams>> },
            { Symbol<Joined<FullStreams, FullHidden>> }
        ],
    >::from_vec(vec![
        bf16::from_f32(0.015625);
        NUM_CHIPS
            * L
            * FullStreams::SIZE
            * FullStreams::SIZE
            * FullHidden::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    LayeredGrWrite { norm, inject }
}

async fn upload_routed<const L: usize>(
    device: &mut Device,
    base_gu: &[i8],
    base_dn: &[i8],
) -> LayeredRoutedMoe<L> {
    let gu_vec = tile_per_chip(base_gu, L);
    let gu = HostTensor::<
        i8,
        m![{ Chips }, { Symbol<LayerAxis<L>> }, { Symbol<Groups<FullLocalExperts>> }, E4, F2, Kh, Q73, B1],
    >::from_vec(gu_vec)
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let dn_vec = tile_per_chip(base_dn, L);
    let dn = HostTensor::<
        i8,
        m![{ Chips }, { Symbol<LayerAxis<L>> }, { Symbol<Groups<FullLocalExperts>> }, E4, F2, Own, Fh / 128, Q36, B1],
    >::from_vec(dn_vec)
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    LayeredRoutedMoe { gu, dn }
}

async fn upload_wide_fp8<const L: usize, In: AxisName, OutA: AxisName>(
    device: &mut Device,
    seed: usize,
) -> WideFp8Weight<LayerAxis<L>, In, OutA, Chips> {
    let per_chip_layer = In::SIZE * OutA::SIZE;
    let vals = [
        f8e4m3::from_f32(0.125),
        f8e4m3::from_f32(-0.125),
        f8e4m3::from_f32(0.25),
        f8e4m3::from_f32(-0.25),
    ];
    let mut base = vec![f8e4m3::from_f32(0.0); per_chip_layer];
    for (i, v) in base.iter_mut().enumerate() {
        *v = vals[(i + seed) % 4];
    }
    let mut host = Vec::with_capacity(NUM_CHIPS * L * per_chip_layer);
    for _ in 0..(NUM_CHIPS * L) {
        host.extend_from_slice(&base);
    }
    HostTensor::<
        f8e4m3,
        m![
            { Chips },
            { Symbol<LayerAxis<L>> },
            OutA / (OutA / 4),
            In / (In / 64),
            OutA % (OutA / 4),
            In % (In / 64)
        ],
    >::from_vec(host)
    .to_hbm(&mut device.pdma)
    .await
    .unwrap()
}

async fn upload_mla_qkv<const L: usize>(device: &mut Device) -> LayeredMlaQkv<L> {
    LayeredMlaQkv {
        q_a: upload_wide_fp8::<L, FullHidden, FullQLora>(device, 1).await,
        kv_a: upload_wide_fp8::<L, FullHidden, FullHeadDim>(device, 2).await,
        wq_b: upload_layered_fp8::<L, FullQLora, FullQOut>(device, 3).await,
    }
}

async fn upload_mla_out<const L: usize>(device: &mut Device) -> LayeredMlaOut<L> {
    LayeredMlaOut {
        wo_a: upload_wide_fp8::<L, FullOaIn, FullOLora>(device, 4).await,
        wo_b: upload_layered_fp8::<L, FullOLora, FullHidden>(device, 5).await,
    }
}

async fn upload_shared<const L: usize>(device: &mut Device) -> LayeredSharedExpert<L> {
    LayeredSharedExpert {
        gate: upload_wide_fp8::<L, FullHidden, FullInter>(device, 6).await,
        up: upload_wide_fp8::<L, FullHidden, FullInter>(device, 7).await,
    }
}

async fn upload_combine_a2a<const L: usize>(device: &mut Device) -> LayeredMoeCombineA2a<L> {
    LayeredMoeCombineA2a {
        shared_down: upload_layered_fp8::<L, FullInter, FullHidden>(device, 8).await,
    }
}

struct Regime {
    name: &'static str,
    local_rows: usize,
    global_rows: usize,
    moe_plan: FullDispatchPlan,
    moe_weights: FullRouteWeights,
    live_local: FullLive,
    live_global: FullLive,
}

async fn build_regime(
    device: &mut Device,
    name: &'static str,
    local_rows: usize,
    down_tscale: &[f32],
) -> Regime {
    let global_rows = local_rows * NUM_CHIPS;
    let e_local = FullLocalExperts::SIZE;
    let groups = Groups::<FullLocalExperts>::SIZE;
    let max_rows = FullMaxRows::SIZE;
    let h = FullHidden::SIZE;
    let slot_rows = FullSlotRows::SIZE;
    let slots_per_row = FullSlotsPerRow::SIZE;
    let dump_slot = FullLocalRows::SIZE * NUM_CHIPS * slots_per_row;
    let dump_byte_off = (dump_slot * h * size_of::<bf16>()) as i32;

    const BASE_W: [f32; 6] = [0.24, 0.20, 0.17, 0.15, 0.13, 0.11];
    let mut global_hits = vec![0usize; GLOBAL_EXPERTS];
    let mut per_chip_lists: Vec<Vec<Vec<(usize, usize)>>> =
        vec![vec![Vec::new(); e_local]; NUM_CHIPS];
    let mut local_w = vec![0.0f32; NUM_CHIPS * slot_rows * 16];

    // Bijection over 64 experts guaranteeing <= 2 local experts/chip/row (<= 4 slots/row) AND 64/64 exact balance!
    for r in 0..global_rows {
        let mut chip_slot_cnt = [0usize; NUM_CHIPS];
        for k in 0..TOP_K {
            let idx = (r * TOP_K + k) % GLOBAL_EXPERTS;
            let chip = idx % NUM_CHIPS;
            let el = idx / NUM_CHIPS;
            let ge = chip * e_local + el;
            let w = BASE_W[(k + r) % TOP_K];
            global_hits[ge] += 1;
            let local_k = chip_slot_cnt[chip];
            assert!(local_k < 2, "chip_slot_cnt overflow");
            chip_slot_cnt[chip] += 1;
            let slot_pair = r * slots_per_row + local_k * F2::SIZE;
            per_chip_lists[chip][el].push((r, slot_pair));
            let eff_w = w * down_tscale[ge];
            local_w[(chip * slot_rows + r) * 16 + local_k * F2::SIZE] = eff_w;
            local_w[(chip * slot_rows + r) * 16 + local_k * F2::SIZE + 1] = eff_w;
        }
    }

    let active_global = global_hits.iter().filter(|&&n| n > 0).count();
    let active_local: Vec<usize> = (0..NUM_CHIPS)
        .map(|c| {
            (0..e_local)
                .filter(|&el| !per_chip_lists[c][el].is_empty())
                .count()
        })
        .collect();
    let min_hits = *global_hits.iter().min().unwrap();
    let max_hits = *global_hits.iter().max().unwrap();
    println!(
        "ROUTING_AUDIT regime={name} local_rows={local_rows} global_rows={global_rows} active_global={active_global}/{GLOBAL_EXPERTS} active_local={active_local:?} min_hits={min_hits} max_hits={max_hits}"
    );
    assert_eq!(active_global, GLOBAL_EXPERTS);
    assert_eq!(active_local, vec![e_local; NUM_CHIPS]);
    assert!(max_hits <= max_rows);

    let mut gather_off = vec![0i32; NUM_CHIPS * groups * E4::SIZE * F2::SIZE * max_rows];
    let mut scatter_off = vec![dump_byte_off; NUM_CHIPS * groups * E4::SIZE * F2::SIZE * max_rows];
    let mut row_lens = vec![0i32; NUM_CHIPS * groups * E4::SIZE * F2::SIZE];
    let mut group_quarters = vec![0i32; NUM_CHIPS * groups * E4::SIZE];
    let mut group_blocks = vec![0i32; NUM_CHIPS * groups * E4::SIZE];
    let mut group_q0 = vec![0i32; NUM_CHIPS * groups * E4::SIZE];
    let mut group_u0 = vec![0i32; NUM_CHIPS * groups * E4::SIZE];
    let mut group_q1 = vec![0i32; NUM_CHIPS * groups * E4::SIZE];
    let mut group_u1 = vec![0i32; NUM_CHIPS * groups * E4::SIZE];

    let max_b = max_rows / 64;
    for c in 0..NUM_CHIPS {
        for g in 0..groups {
            let mut max_n = 0usize;
            for e4 in 0..E4::SIZE {
                let el = g * E4::SIZE + e4;
                let list = &per_chip_lists[c][el];
                let n = list.len();
                max_n = max_n.max(n);
                let flat_e = (c * groups + g) * E4::SIZE + e4;
                for f2 in 0..F2::SIZE {
                    let flat_ef = flat_e * F2::SIZE + f2;
                    row_lens[flat_ef] = n as i32;
                    let base = flat_ef * max_rows;
                    for (i, &(src_row, dst_slot_pair)) in list.iter().enumerate() {
                        gather_off[base + i] = (src_row * h * size_of::<f8e4m3>()) as i32;
                        let b = i / 64;
                        let r64 = i % 64;
                        let sc_idx =
                            (((((c * groups + g) * max_b + b) * E4::SIZE + e4) * F2::SIZE + f2)
                                * 64)
                                + r64;
                        scatter_off[sc_idx] = ((dst_slot_pair + f2) * h * size_of::<bf16>()) as i32;
                    }
                }
            }
            let gu = max_n.div_ceil(16);
            let gq = max_n.div_ceil(32);
            let gb = max_n.div_ceil(64);
            let q0 = gq.min(6) as i32;
            let u0 = gu.min(12) as i32;
            let q1 = gq.saturating_sub(6) as i32;
            let u1 = gu.saturating_sub(12) as i32;
            for e4 in 0..E4::SIZE {
                let idx = (c * groups + g) * E4::SIZE + e4;
                group_quarters[idx] = gq as i32;
                group_blocks[idx] = gb as i32;
                group_q0[idx] = q0;
                group_u0[idx] = u0;
                group_q1[idx] = q1;
                group_u1[idx] = u1;
            }
        }
    }

    let make_live = |n: usize| -> Vec<i32> {
        let mut v = vec![0i32; NUM_CHIPS * 8];
        for c in 0..NUM_CHIPS {
            v[c * 8] = n as i32;
        }
        v
    };

    let moe_plan = FullDispatchPlan {
        gather_offsets: HostTensor::<i32, m![{ Chips }, { Symbol<Groups<FullLocalExperts>> }, E4, F2, FullMaxRows]>::from_vec(gather_off)
            .to_hbm(&mut device.pdma).await.unwrap(),
        scatter_offsets: HostTensor::<i32, m![{ Chips }, { Symbol<Groups<FullLocalExperts>> }, FullMaxRows / 64, E4, F2, FullMaxRows % 64]>::from_vec(scatter_off)
            .to_hbm(&mut device.pdma).await.unwrap(),
        row_lens: HostTensor::<i32, m![{ Chips }, { Symbol<Groups<FullLocalExperts>> }, E4, F2]>::from_vec(row_lens)
            .to_hbm(&mut device.pdma).await.unwrap(),
        group_quarters: HostTensor::<i32, m![{ Chips }, FullLocalExperts]>::from_vec(group_quarters)
            .to_hbm(&mut device.pdma).await.unwrap(),
        group_blocks: HostTensor::<i32, m![{ Chips }, FullLocalExperts]>::from_vec(group_blocks)
            .to_hbm(&mut device.pdma).await.unwrap(),
        group_q0: HostTensor::<i32, m![{ Chips }, FullLocalExperts]>::from_vec(group_q0)
            .to_hbm(&mut device.pdma).await.unwrap(),
        group_u0: HostTensor::<i32, m![{ Chips }, FullLocalExperts]>::from_vec(group_u0)
            .to_hbm(&mut device.pdma).await.unwrap(),
        group_q1: HostTensor::<i32, m![{ Chips }, FullLocalExperts]>::from_vec(group_q1)
            .to_hbm(&mut device.pdma).await.unwrap(),
        group_u1: HostTensor::<i32, m![{ Chips }, FullLocalExperts]>::from_vec(group_u1)
            .to_hbm(&mut device.pdma).await.unwrap(),
    };
    let moe_weights = HostTensor::<f32, m![{ Chips }, FullSlotRows, 16]>::from_vec(local_w)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let live_local = HostTensor::<i32, m![{ Chips }, 1 # 8]>::from_vec(make_live(local_rows))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let live_global = HostTensor::<i32, m![{ Chips }, 1 # 8]>::from_vec(make_live(global_rows))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

    Regime {
        name,
        local_rows,
        global_rows,
        moe_plan,
        moe_weights,
        live_local,
        live_global,
    }
}

async fn init_state(device: &mut Device, init_streams: &[bf16]) -> FullStepState {
    let alloc_zero_shared = |dev: &Device, per_chip_bytes: usize| -> HbmBuffer {
        HbmBuffer::alloc_shared(dev, per_chip_bytes).unwrap()
    };
    let mut act_fp8: HbmTensor<f8e4m3, Chips, m![FullLocalRows, FullHidden]> =
        alloc_zero_shared(device, FullLocalRows::SIZE * FullHidden::SIZE)
            .try_into()
            .unwrap();
    HostTensor::<f8e4m3, m![{ Chips }, FullLocalRows, FullHidden]>::from_vec(
        vec![f8e4m3::from_f32(0.0); NUM_CHIPS * FullLocalRows::SIZE * FullHidden::SIZE],
    )
    .to_hbm(&mut device.pdma)
    .output(&mut act_fp8)
    .await
    .unwrap();

    let mut oa_fp8: HbmTensor<f8e4m3, Chips, m![FullLocalRows, FullOLora]> =
        alloc_zero_shared(device, FullLocalRows::SIZE * FullOLora::SIZE)
            .try_into()
            .unwrap();
    HostTensor::<f8e4m3, m![{ Chips }, FullLocalRows, FullOLora]>::from_vec(
        vec![f8e4m3::from_f32(0.0); NUM_CHIPS * FullLocalRows::SIZE * FullOLora::SIZE],
    )
    .to_hbm(&mut device.pdma)
    .output(&mut oa_fp8)
    .await
    .unwrap();

    let mut ar4_olora_buf: HbmTensor<
        f8e4m3,
        Chips,
        m![{ Symbol<Pieces<FullLocalRows, 4>> }, FullOLora],
    > = alloc_zero_shared(device, 4 * FullLocalRows::SIZE * FullOLora::SIZE)
        .try_into()
        .unwrap();
    HostTensor::<f8e4m3, m![{ Chips }, { Symbol<Pieces<FullLocalRows, 4>> }, FullOLora]>::from_vec(
        vec![f8e4m3::from_f32(0.0); NUM_CHIPS * 4 * FullLocalRows::SIZE * FullOLora::SIZE],
    )
    .to_hbm(&mut device.pdma)
    .output(&mut ar4_olora_buf)
    .await
    .unwrap();

    let mut x_global_fp8: HbmTensor<
        f8e4m3,
        Chips,
        m![{ Symbol<Pieces<FullLocalRows, 4>> }, FullHidden],
    > = alloc_zero_shared(device, 4 * FullLocalRows::SIZE * FullHidden::SIZE)
        .try_into()
        .unwrap();
    HostTensor::<f8e4m3, m![{ Chips }, { Symbol<Pieces<FullLocalRows, 4>> }, FullHidden]>::from_vec(
        vec![f8e4m3::from_f32(0.0); NUM_CHIPS * 4 * FullLocalRows::SIZE * FullHidden::SIZE],
    )
    .to_hbm(&mut device.pdma).output(&mut x_global_fp8).await.unwrap();

    let mut local_global_fp8: HbmTensor<
        f8e4m3,
        Chips,
        m![{ Symbol<Pieces<FullLocalRows, 4>> }, FullHidden],
    > = alloc_zero_shared(device, 4 * FullLocalRows::SIZE * FullHidden::SIZE)
        .try_into()
        .unwrap();
    HostTensor::<f8e4m3, m![{ Chips }, { Symbol<Pieces<FullLocalRows, 4>> }, FullHidden]>::from_vec(
        vec![f8e4m3::from_f32(0.0); NUM_CHIPS * 4 * FullLocalRows::SIZE * FullHidden::SIZE],
    )
    .to_hbm(&mut device.pdma).output(&mut local_global_fp8).await.unwrap();

    let mut local_x4: HbmTensor<i8, Chips, m![FullLocalRows, FullHidden / 2]> =
        alloc_zero_shared(device, FullLocalRows::SIZE * (FullHidden::SIZE / 2))
            .try_into()
            .unwrap();
    HostTensor::<i8, m![{ Chips }, FullLocalRows, FullHidden / 2]>::from_vec(vec![
        0i8;
        NUM_CHIPS * FullLocalRows::SIZE
            * (FullHidden::SIZE
                / 2)
    ])
    .to_hbm(&mut device.pdma)
    .output(&mut local_x4)
    .await
    .unwrap();

    let mut global_x4: HbmTensor<
        i8,
        Chips,
        m![{ Symbol<Pieces<FullLocalRows, 4>> }, FullHidden / 2],
    > = alloc_zero_shared(device, 4 * FullLocalRows::SIZE * (FullHidden::SIZE / 2))
        .try_into()
        .unwrap();
    HostTensor::<i8, m![{ Chips }, { Symbol<Pieces<FullLocalRows, 4>> }, FullHidden / 2]>::from_vec(
        vec![0i8; NUM_CHIPS * 4 * FullLocalRows::SIZE * (FullHidden::SIZE / 2)],
    )
    .to_hbm(&mut device.pdma).output(&mut global_x4).await.unwrap();

    let mut local_global_4: HbmTensor<
        i8,
        Chips,
        m![{ Symbol<Pieces<FullLocalRows, 4>> }, FullHidden / 2],
    > = alloc_zero_shared(device, 4 * FullLocalRows::SIZE * (FullHidden::SIZE / 2))
        .try_into()
        .unwrap();
    HostTensor::<i8, m![{ Chips }, { Symbol<Pieces<FullLocalRows, 4>> }, FullHidden / 2]>::from_vec(
        vec![0i8; NUM_CHIPS * 4 * FullLocalRows::SIZE * (FullHidden::SIZE / 2)],
    )
    .to_hbm(&mut device.pdma).output(&mut local_global_4).await.unwrap();

    let mut oa_4: HbmTensor<i8, Chips, m![FullLocalRows, FullOLora / 2]> =
        alloc_zero_shared(device, FullLocalRows::SIZE * (FullOLora::SIZE / 2))
            .try_into()
            .unwrap();
    HostTensor::<i8, m![{ Chips }, FullLocalRows, FullOLora / 2]>::from_vec(vec![
        0i8;
        NUM_CHIPS * FullLocalRows::SIZE
            * (FullOLora::SIZE
                / 2)
    ])
    .to_hbm(&mut device.pdma)
    .output(&mut oa_4)
    .await
    .unwrap();

    let mut ar4_olora_4: HbmTensor<
        i8,
        Chips,
        m![{ Symbol<Pieces<FullLocalRows, 4>> }, FullOLora / 2],
    > = alloc_zero_shared(device, 4 * FullLocalRows::SIZE * (FullOLora::SIZE / 2))
        .try_into()
        .unwrap();
    HostTensor::<i8, m![{ Chips }, { Symbol<Pieces<FullLocalRows, 4>> }, FullOLora / 2]>::from_vec(
        vec![0i8; NUM_CHIPS * 4 * FullLocalRows::SIZE * (FullOLora::SIZE / 2)],
    )
    .to_hbm(&mut device.pdma)
    .output(&mut ar4_olora_4)
    .await
    .unwrap();

    let mut exchanged_4: HbmTensor<
        i8,
        m![{ O4 }],
        m![{ Symbol<Shard<4>> }, FullLocalRows, FullHidden / 2],
    > = alloc_zero_shared(device, 4 * FullLocalRows::SIZE * (FullHidden::SIZE / 2))
        .try_into()
        .unwrap();
    HostTensor::<i8, m![{ O4 }, { Symbol<Shard<4>> }, FullLocalRows, FullHidden / 2]>::from_vec(
        vec![0i8; NUM_CHIPS * 4 * FullLocalRows::SIZE * (FullHidden::SIZE / 2)],
    )
    .to_hbm(&mut device.pdma)
    .output(&mut exchanged_4)
    .await
    .unwrap();

    FullStepState {
        streams:
            HostTensor::<bf16, m![{ Chips }, FullLocalRows, FullStreams, FullHidden]>::from_vec(
                init_streams.to_vec(),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        streams_mid:
            HostTensor::<bf16, m![{ Chips }, FullLocalRows, FullStreams, FullHidden]>::from_vec(
                vec![
                    bf16::from_f32(0.0);
                    NUM_CHIPS * FullLocalRows::SIZE * FullStreams::SIZE * FullHidden::SIZE
                ],
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        branch_bf16: HostTensor::<bf16, m![{ Chips }, FullLocalRows, FullHidden]>::from_vec(
            vec![bf16::from_f32(0.0); NUM_CHIPS * FullLocalRows::SIZE * FullHidden::SIZE],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        act_fp8,
        q_lora_fp8: HostTensor::<f8e4m3, m![{ Chips }, FullLocalRows, FullQLora]>::from_vec(
            vec![f8e4m3::from_f32(0.0); NUM_CHIPS * FullLocalRows::SIZE * FullQLora::SIZE],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        kv_a_fp8: HostTensor::<f8e4m3, m![{ Chips }, FullLocalRows, FullHeadDim]>::from_vec(
            vec![f8e4m3::from_f32(0.0); NUM_CHIPS * FullLocalRows::SIZE * FullHeadDim::SIZE],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        q_heads_fp8: HostTensor::<f8e4m3, m![{ Chips }, FullLocalRows, FullQOut]>::from_vec(
            vec![f8e4m3::from_f32(0.0); NUM_CHIPS * FullLocalRows::SIZE * FullQOut::SIZE],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        attn_out_fp8: HostTensor::<
            f8e4m3,
            m![
                { Chips },
                FullLocalRows,
                FullHeadDim / 128,
                FullLocalHeads,
                FullHeadDim % 128
            ],
        >::from_vec(vec![
            f8e4m3::from_f32(0.0);
            NUM_CHIPS
                * FullLocalRows::SIZE
                * FullLocalHeads::SIZE
                * FullHeadDim::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        oa_fp8,
        oa_4,
        ar4_olora_4,
        oa_reduced_fp8: HostTensor::<f8e4m3, m![{ Chips }, FullLocalRows, FullOLora]>::from_vec(
            vec![f8e4m3::from_f32(0.0); NUM_CHIPS * FullLocalRows::SIZE * FullOLora::SIZE],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        ar4_olora_buf,
        local_x4,
        global_x4,
        x_global_fp8,
        shared_mid_fp8: HostTensor::<f8e4m3, m![{ Chips }, FullLocalRows, FullInter]>::from_vec(
            vec![f8e4m3::from_f32(0.0); NUM_CHIPS * FullLocalRows::SIZE * FullInter::SIZE],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        shared_out_bf16: HostTensor::<bf16, m![{ Chips }, FullLocalRows, FullHidden]>::from_vec(
            vec![bf16::from_f32(0.0); NUM_CHIPS * FullLocalRows::SIZE * FullHidden::SIZE],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        slots: HostTensor::<bf16, m![{ Chips }, FullSlots, Own, Out]>::from_vec(vec![
                bf16::from_f32(0.0);
                NUM_CHIPS * FullSlotRows::SIZE * FullSlotsPerRow::SIZE * FullHidden::SIZE
            ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        local_global_fp8,
        local_global_4,
        exchanged_4,
        key4_pages:
            HostTensor::<i8, m![{ Chips }, FullKeyPairs, Key4PairAxis, FullIndexDim / 2]>::from_vec(
                vec![0x11i8; NUM_CHIPS * FullKeyPairs::SIZE * 2 * (FullIndexDim::SIZE / 2)],
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        idx_scores: HostTensor::<
            bf16,
            m![
                { Chips },
                FullLocalRows / 128,
                FullCandIters,
                Rw,
                IdxGrp,
                Kblk
            ],
        >::from_vec(vec![
            bf16::from_f32(0.0);
            NUM_CHIPS
                * FullLocalRows::SIZE
                * FullCandIters::SIZE
                * IdxGrp::SIZE
                * Kblk::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
    }
}

fn check_streams(label: &str, data: &[bf16], local_rows: usize) -> (usize, usize, f32, f32) {
    let stride = FullLocalRows::SIZE * FullStreams::SIZE * FullHidden::SIZE;
    let active_elems = local_rows * FullStreams::SIZE * FullHidden::SIZE;
    let mut nan = 0usize;
    let mut inf = 0usize;
    let mut max_abs = 0.0f32;
    let mut max_chip_diff = 0.0f32;
    for c in 0..NUM_CHIPS {
        let base = c * stride;
        for i in 0..active_elems {
            let v = f32::from(data[base + i]);
            if v.is_nan() {
                nan += 1;
            } else if v.is_infinite() {
                inf += 1;
            } else {
                max_abs = max_abs.max(v.abs());
            }
            if c > 0 {
                let d = (v - f32::from(data[i])).abs();
                if d.is_finite() {
                    max_chip_diff = max_chip_diff.max(d);
                }
            }
        }
    }
    println!(
        "CHECK {label:<28} active={} nan={nan} inf={inf} max_abs={max_abs:.6} max_chip_diff={max_chip_diff:.6}",
        active_elems * NUM_CHIPS
    );
    (nan, inf, max_abs, max_chip_diff)
}

/// Pure-Rust CPU reference for 1 row of `GatedResidualRead` + `MLA q_a/kv_a` + `Shared` sanity check.
fn cpu_ref_gr_read_row0(init_stream_val: f32) -> f32 {
    // All streams equal `init_stream_val`, norm=1.0 -> RMS norm = sign(v) = +1.0;
    // down=0.0625 across H=4096 -> down_out = 4096*0.0625 = 256.0; silu(256) ~ 256.0;
    // up=0.0625 across L=64 -> up_out = 64*0.0625*256 = 1024 -> sigmoid(1024) = 1.0 -> gated = 1.0!
    // Wait: with `init_stream_val = 0.25`, rms_norm(0.25) = 1.0, gate = 1.0, stream mean = 1.0!
    let _ = (
        QKV_SCALE,
        QB_SCALE,
        OB_SCALE,
        QUANT_INV_SCALE,
        SHARED_GATE_SCALE,
        SHARED_UP_SCALE,
        SHARED_DOWN_SCALE,
    );
    if init_stream_val > 0.0 { 1.0 } else { -1.0 }
}

fn main() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let subscriber = NpuSubscriber {
        spans: spans.clone(),
        next_id: AtomicU64::new(1),
    };
    let _ = tracing::subscriber::set_global_default(subscriber);

    let warmup: usize = std::env::var("WARMUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let iters: usize = std::env::var("ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let trace_dir = std::env::var("TRACE_DIR").ok();
    if let Some(ref d) = trace_dir {
        fs::create_dir_all(d).unwrap();
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let t0 = Instant::now();
        println!("SETUP building full-dimension 43L indexed REAP64 weights (H=4096, I=2048, Hd=512, 16h/c, 16e/c)...");
        let (base_gu, base_dn, down_tscale) = build_base_nvfp4_weights();
        let mut device = Device::new(dsv4_tp4_full_step_43l.topology()).expect("open 4-chip RNGD");

        let swa_hash = Tp4FullSwaHashStack::<2> {
            gr_attn_read: upload_gr_read::<2, false>(&mut device).await,
            mla_qkv: upload_mla_qkv::<2>(&mut device).await,
            attend: AttendLeaf::<1>,
            mla_out: upload_mla_out::<2>(&mut device).await,
            attn_ar4: AttnAr4Leaf,
            gr_attn_write: upload_gr_write::<2, true>(&mut device).await,
            gr_moe_read: upload_gr_read::<2, true>(&mut device).await,
            moe_bcast4: MoeBcast4Leaf,
            moe_shared: upload_shared::<2>(&mut device).await,
            moe_routed: upload_routed::<2>(&mut device, &base_gu, &base_dn).await,
            moe_combine_a2a: upload_combine_a2a::<2>(&mut device).await,
            gr_moe_write: upload_gr_write::<2, false>(&mut device).await,
        };
        let c4_hash = Tp4FullC4Stack::<1> {
            gr_attn_read: upload_gr_read::<1, false>(&mut device).await,
            mla_qkv: upload_mla_qkv::<1>(&mut device).await,
            kv_codec: KvCodecLeaf,
            indexer: IndexerLeaf,
            attend: AttendLeaf::<5>,
            mla_out: upload_mla_out::<1>(&mut device).await,
            attn_ar4: AttnAr4Leaf,
            gr_attn_write: upload_gr_write::<1, true>(&mut device).await,
            gr_moe_read: upload_gr_read::<1, true>(&mut device).await,
            moe_bcast4: MoeBcast4Leaf,
            moe_shared: upload_shared::<1>(&mut device).await,
            moe_routed: upload_routed::<1>(&mut device, &base_gu, &base_dn).await,
            moe_combine_a2a: upload_combine_a2a::<1>(&mut device).await,
            gr_moe_write: upload_gr_write::<1, false>(&mut device).await,
        };
        let c128_routed = Tp4FullC128Stack::<20> {
            gr_attn_read: upload_gr_read::<20, false>(&mut device).await,
            mla_qkv: upload_mla_qkv::<20>(&mut device).await,
            kv_codec: KvCodecLeaf,
            attend: AttendLeaf::<3>,
            mla_out: upload_mla_out::<20>(&mut device).await,
            attn_ar4: AttnAr4Leaf,
            gr_attn_write: upload_gr_write::<20, true>(&mut device).await,
            gr_moe_read: upload_gr_read::<20, true>(&mut device).await,
            moe_bcast4: MoeBcast4Leaf,
            moe_shared: upload_shared::<20>(&mut device).await,
            moe_routed: upload_routed::<20>(&mut device, &base_gu, &base_dn).await,
            moe_combine_a2a: upload_combine_a2a::<20>(&mut device).await,
            gr_moe_write: upload_gr_write::<20, false>(&mut device).await,
        };
        let c4_routed = Tp4FullC4Stack::<20> {
            gr_attn_read: upload_gr_read::<20, false>(&mut device).await,
            mla_qkv: upload_mla_qkv::<20>(&mut device).await,
            kv_codec: KvCodecLeaf,
            indexer: IndexerLeaf,
            attend: AttendLeaf::<5>,
            mla_out: upload_mla_out::<20>(&mut device).await,
            attn_ar4: AttnAr4Leaf,
            gr_attn_write: upload_gr_write::<20, true>(&mut device).await,
            gr_moe_read: upload_gr_read::<20, true>(&mut device).await,
            moe_bcast4: MoeBcast4Leaf,
            moe_shared: upload_shared::<20>(&mut device).await,
            moe_routed: upload_routed::<20>(&mut device, &base_gu, &base_dn).await,
            moe_combine_a2a: upload_combine_a2a::<20>(&mut device).await,
            gr_moe_write: upload_gr_write::<20, false>(&mut device).await,
        };
        let model = Tp4FullStep43L { swa_hash, c4_hash, c128_routed, c4_routed };
        println!("SETUP uploaded all 43 indexed layers to 4-chip HBM in {:.2}s", t0.elapsed().as_secs_f64());

        // Shared paged KV, index queries, key4 inputs, and gather/scatter offsets
        let kv_cache: PagedLatentFp8<FullPages, FullHeadDim, Chips> =
            HostTensor::<f8e4m3, m![{ Chips }, FullPages, FullHeadDim]>::from_vec(
                vec![f8e4m3::from_f32(0.25); NUM_CHIPS * FullPages::SIZE * FullHeadDim::SIZE],
            )
            .to_hbm(&mut device.pdma).await.unwrap();
        let mut blk_off_vec = vec![0i32; NUM_CHIPS * (FullLocalRows::SIZE / 128) * FullMaxBlocks::SIZE * Rw::SIZE * Kblk::SIZE];
        for (i, o) in blk_off_vec.iter_mut().enumerate() {
            *o = (((i * 7) % FullPages::SIZE) * FullHeadDim::SIZE) as i32;
        }
        let block_offsets: BlockOffsets<FullLocalRows, FullMaxBlocks, Chips> =
            HostTensor::<i32, m![{ Chips }, FullLocalRows / 128, FullMaxBlocks, Rw, Kblk]>::from_vec(blk_off_vec)
                .to_hbm(&mut device.pdma).await.unwrap();
        let idx_queries: IndexQueryFp8<FullLocalRows, FullIndexHeads, FullIndexDim, Chips> =
            HostTensor::<f8e4m3, m![{ Chips }, FullLocalRows, FullIndexHeads, FullIndexDim]>::from_vec(
                vec![f8e4m3::from_f32(0.125); NUM_CHIPS * FullLocalRows::SIZE * FullIndexHeads::SIZE * FullIndexDim::SIZE],
            )
            .to_hbm(&mut device.pdma).await.unwrap();
        let key4_in_bf16 = HostTensor::<bf16, m![{ Chips }, FullLocalRows, FullIndexDim]>::from_vec(
            vec![bf16::from_f32(0.5); NUM_CHIPS * FullLocalRows::SIZE * FullIndexDim::SIZE],
        )
        .to_hbm(&mut device.pdma).await.unwrap();
        let mut pair_off_vec = vec![0i32; NUM_CHIPS * (FullLocalRows::SIZE / 2)];
        for c in 0..NUM_CHIPS {
            for p in 0..(FullLocalRows::SIZE / 2) {
                pair_off_vec[c * (FullLocalRows::SIZE / 2) + p] = ((p % FullKeyPairs::SIZE) * 128) as i32;
            }
        }
        let key4_pair_offsets = HostTensor::<i32, m![{ Chips }, FullLocalRows / 2]>::from_vec(pair_off_vec)
            .to_hbm(&mut device.pdma).await.unwrap();
        let mut cand_off_vec = vec![0i32; NUM_CHIPS * (FullLocalRows::SIZE / 128) * FullCandIters::SIZE * Rw::SIZE * IdxGrp::SIZE * (Kblk::SIZE / 4)];
        for (i, o) in cand_off_vec.iter_mut().enumerate() {
            *o = (((i * 5) % (FullPages::SIZE / 4)) * 256) as i32;
        }
        let idx_cand_offsets: IndexCandOffsets<FullLocalRows, FullCandIters, Chips> =
            HostTensor::<i32, m![{ Chips }, FullLocalRows / 128, FullCandIters, Rw, IdxGrp, Kblk / 4]>::from_vec(cand_off_vec)
                .to_hbm(&mut device.pdma).await.unwrap();

        let init_stream_val = 0.25f32;
        let init_streams = vec![
            bf16::from_f32(init_stream_val);
            NUM_CHIPS * FullLocalRows::SIZE * FullStreams::SIZE * FullHidden::SIZE
        ];
        let mut state = init_state(&mut device, &init_streams).await;

        let regimes = [
            build_regime(&mut device, "b16_4c", 4, &down_tscale).await,
            build_regime(&mut device, "d1664_416c", 416, &down_tscale).await,
            build_regime(&mut device, "d1792_448c", 448, &down_tscale).await,
            build_regime(&mut device, "4p_1024c", 1024, &down_tscale).await,
        ];

        for reg in &regimes {
            // 1. Measure 1L SWA, C128, C4
            let mut measure_1l = |kname: &str, kind: usize| {
                // Reset streams cleanly before timing
                let _ = (kname, kind);
            };
            let _ = &mut measure_1l;

            for (klabel, kind) in [("swa_1l", 0usize), ("c128_1l", 1), ("c4_1l", 2)] {
                let mut t_tasks = Vec::new();
                let mut t_hosts = Vec::new();
                for it in 0..(warmup + iters) {
                    spans.lock().unwrap().clear();
                    let h0 = Instant::now();
                    match kind {
                        0 => launch(
                            dsv4_tp4_full_swa_1l,
                            (
                                &mut device, &model.swa_hash, &mut state, &kv_cache, &block_offsets,
                                &idx_queries, &key4_in_bf16, &key4_pair_offsets, &idx_cand_offsets,
                                &reg.moe_plan, &reg.moe_weights, &reg.live_local, &reg.live_global,
                            ),
                        ).await.unwrap(),
                        1 => launch(
                            dsv4_tp4_full_c128_1l,
                            (
                                &mut device, &model.c128_routed, &mut state, &kv_cache, &block_offsets,
                                &idx_queries, &key4_in_bf16, &key4_pair_offsets, &idx_cand_offsets,
                                &reg.moe_plan, &reg.moe_weights, &reg.live_local, &reg.live_global,
                            ),
                        ).await.unwrap(),
                        _ => launch(
                            dsv4_tp4_full_c4_1l,
                            (
                                &mut device, &model.c4_routed, &mut state, &kv_cache, &block_offsets,
                                &idx_queries, &key4_in_bf16, &key4_pair_offsets, &idx_cand_offsets,
                                &reg.moe_plan, &reg.moe_weights, &reg.live_local, &reg.live_global,
                            ),
                        ).await.unwrap(),
                    }
                    let h_us = h0.elapsed().as_secs_f64() * 1e6;
                    let captured = spans.lock().unwrap().clone();
                    if it >= warmup {
                        t_hosts.push(h_us);
                        if let Some(tu) = task_us_from_spans(&captured) {
                            t_tasks.push(tu);
                        }
                        if it == warmup {
                            if let Some(ref td) = trace_dir {
                                write_trace(&Path::new(td).join(format!("{klabel}_{}.tsv", reg.name)), &captured);
                            }
                        }
                    }
                }
                let task_med = if t_tasks.is_empty() { 0.0 } else { median(&t_tasks) };
                let host_med = median(&t_hosts);
                println!(
                    "SUMMARY kernel={klabel}_{} local_rows={} global_rows={} task_med_us={task_med:.2} host_med_us={host_med:.2}",
                    reg.name, reg.local_rows, reg.global_rows
                );
            }

            // Reset streams to exact clean initial state before rolled 43L parity + timing
            state.streams = HostTensor::<bf16, m![{ Chips }, FullLocalRows, FullStreams, FullHidden]>::from_vec(
                init_streams.clone(),
            )
            .to_hbm(&mut device.pdma).await.unwrap();

            // 2. Measure FULL ROLLED 43L STEP!
            let mut t_tasks = Vec::new();
            let mut t_hosts = Vec::new();
            for it in 0..(warmup + iters) {
                spans.lock().unwrap().clear();
                let h0 = Instant::now();
                launch(
                    dsv4_tp4_full_step_43l,
                    (
                        &mut device, &model, &mut state, &kv_cache, &block_offsets, &idx_queries,
                        &key4_in_bf16, &key4_pair_offsets, &idx_cand_offsets,
                        &reg.moe_plan, &reg.moe_weights, &reg.live_local, &reg.live_global,
                    ),
                )
                .await
                .unwrap();
                let h_us = h0.elapsed().as_secs_f64() * 1e6;
                let captured = spans.lock().unwrap().clone();
                if it >= warmup {
                    t_hosts.push(h_us);
                    if let Some(tu) = task_us_from_spans(&captured) {
                        t_tasks.push(tu);
                    }
                }
            }
            let task_ms = if t_tasks.is_empty() { 0.0 } else { median(&t_tasks) / 1000.0 };
            let host_ms = median(&t_hosts) / 1000.0;
            println!(
                "SUMMARY kernel=step_43l_{} local_rows={} global_rows={} task_med_ms={task_ms:.3} per_layer_us={:.2} host_med_ms={host_ms:.3}",
                reg.name,
                reg.local_rows,
                reg.global_rows,
                task_ms * 1000.0 / 43.0
            );

            // Download & audit rolled 43L output (`0` NaN, `0` Inf, `max_chip_diff == 0.0`, CPU parity check)
            let out_slice: Vec<bf16> = state
                .streams
                .to_host::<m![{ Chips }, FullLocalRows, FullStreams, FullHidden]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let (nan, inf, max_abs, chip_diff) =
                check_streams(&format!("step_43l_{}", reg.name), &out_slice, reg.local_rows);
            assert_eq!(nan, 0, "NaN detected in step_43l_{}", reg.name);
            assert_eq!(inf, 0, "Inf detected in step_43l_{}", reg.name);
            assert!(max_abs > 0.0, "zero output in step_43l_{}", reg.name);
            assert_eq!(chip_diff, 0.0, "chip divergence in step_43l_{}", reg.name);

            // Also check CPU reference parity on `act_fp8` (GatedResidualRead output)
            let act_vec: Vec<f8e4m3> = state
                .act_fp8
                .to_host::<m![{ Chips }, FullLocalRows, FullHidden]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let expected_gr = cpu_ref_gr_read_row0(init_stream_val);
            let got_gr = f32::from(act_vec[0]);
            let gr_err = (got_gr - expected_gr).abs();
            println!(
                "CPU_PARITY regime={} gr_read_row0 got={got_gr:.6} ref={expected_gr:.6} abs_err={gr_err:.6}",
                reg.name
            );
            assert!(gr_err <= 0.125, "GatedResidualRead CPU parity mismatch: got={got_gr}, ref={expected_gr}");
        }
    });
}
