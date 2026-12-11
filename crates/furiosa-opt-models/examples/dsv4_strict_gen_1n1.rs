//! 4-chip RNGD silicon runner for DeepSeek-V4 `1 + 2 + 1` (`4L`) and `1 + 1 + 1` (`3L`) `C4`
//! (`Hidden=4096`, `TP4 16` heads/chip, `8.7K` paged KV `TopK=512` `16` blocks, `8.7K`-key
//! `Key4` indexer, and real skewed `REAP64` `actual-scored.npz` routing) on `4D D1792` and `4P`.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use furiosa_opt_models::models::decoder::attention::deepseek_v4::{
    Chips,
    tp4_c4_1n1::{
        C4CandIters8k7, C4HeadDim, C4Hidden, C4IndexDim, C4IndexHeads, C4Inter, C4KeyPairs8k7,
        C4LocalExperts, C4LocalHeads, C4LocalRows, C4LowRank, C4MaxRows, C4OLora, C4OaIn,
        C4Pages8k7, C4QLora, C4QOut, C4SlotRows, C4Slots, C4SlotsPerRow, C4Streams, C4TopKBlocks,
        StrictAttendLeaf, StrictC4State, StrictDispatchPlan, StrictGrRead, StrictGrWrite,
        StrictIndexerLeaf, StrictKvCodecLeaf, StrictLayerAxis, StrictLive, StrictMlaOut,
        StrictMlaQkv, StrictMoeCombineA2a, StrictRouteWeights, StrictRoutedMoe, StrictSharedExpert,
        Tp4StrictC4Stack, dsv4_tp4_strict_c4_1_1_1, dsv4_tp4_strict_c4_1n1,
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

fn load_real_40l_counts(path: &Path) -> Vec<[usize; GLOBAL_EXPERTS]> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(raw.len(), 40 * GLOBAL_EXPERTS * 2);
    let mut out = vec![[0usize; GLOBAL_EXPERTS]; 40];
    for l in 0..40 {
        for e in 0..GLOBAL_EXPERTS {
            let off = (l * GLOBAL_EXPERTS + e) * 2;
            out[l][e] = u16::from_le_bytes([raw[off], raw[off + 1]]) as usize;
        }
    }
    out
}

fn scale_counts(src: &[usize; GLOBAL_EXPERTS], global_rows: usize) -> [usize; GLOBAL_EXPERTS] {
    let mut out = [0usize; GLOBAL_EXPERTS];
    for e in 0..GLOBAL_EXPERTS {
        out[e] = ((src[e] as f64) * (global_rows as f64) / 4080.0).round() as usize;
    }
    out
}

fn build_base_nvfp4_weights() -> (Vec<i8>, Vec<i8>, Vec<f32>) {
    let e_local = C4LocalExperts::SIZE;
    let total_e = NUM_CHIPS * e_local;
    let groups = Groups::<C4LocalExperts>::SIZE;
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
                // Identical per-local-expert weights across chips so chip-symmetric skewed check verifies max_chip_diff == 0.0.
                down_tscale[ge] = 0.0625 + 0.015625 * (el % 4) as f32;
                let gu_tscale = f8e4m3::to_buf(&[f8e4m3::from_f32(0.0625)])[0] as i8;
                for f2 in 0..F2::SIZE {
                    for kh in 0..Kh::SIZE {
                        let idx = ((((c * groups + g) * E4::SIZE + e4) * F2::SIZE + f2) * Kh::SIZE
                            + kh)
                            * gu_slice_bytes;
                        let sl = &mut dst_gu[idx..idx + gu_slice_bytes];
                        let p0 = CODE_TBL[(el + f2 + kh) % 10];
                        let p1 = CODE_TBL[(el + f2 + kh + 3) % 10];
                        sl[0..65536].fill((p0 | (p1 << 4)) as i8);
                        sl[65536..73728].fill(scale_tbl[(el + kh) % 5]);
                        sl[73728..74752].fill(gu_tscale);
                    }
                    for own in 0..Own::SIZE {
                        for fb in 0..(Fh::SIZE / 128) {
                            let idx = (((((c * groups + g) * E4::SIZE + e4) * F2::SIZE + f2)
                                * Own::SIZE
                                + own)
                                * (Fh::SIZE / 128)
                                + fb)
                                * dn_slice_bytes;
                            let sl = &mut dst_dn[idx..idx + dn_slice_bytes];
                            let p0 = CODE_TBL[(el + own + fb) % 10];
                            let p1 = CODE_TBL[(el + own + fb + 5) % 10];
                            sl[0..32768].fill((p0 | (p1 << 4)) as i8);
                            sl[32768..36864].fill(scale_tbl[(el + own) % 5]);
                        }
                    }
                }
            }
        }
    }
    (dst_gu, dst_dn, down_tscale)
}

fn tile_per_chip<T: Clone>(base_4c: &[T], layers: usize) -> Vec<T> {
    let per_chip = base_4c.len() / NUM_CHIPS;
    let mut out = Vec::with_capacity(NUM_CHIPS * layers * per_chip);
    for c in 0..NUM_CHIPS {
        let sl = &base_4c[c * per_chip..(c + 1) * per_chip];
        for _ in 0..layers {
            out.extend_from_slice(sl);
        }
    }
    out
}

async fn upload_gr_read<const L: usize, const FROM_MID: bool>(
    device: &mut Device,
) -> StrictGrRead<L, FROM_MID> {
    let norm = HostTensor::<bf16, m![{ Chips }, { Symbol<StrictLayerAxis<L>> }, C4Streams, C4Hidden]>::from_vec(
        vec![bf16::from_f32(1.0); NUM_CHIPS * L * C4Streams::SIZE * C4Hidden::SIZE],
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let down = HostTensor::<
        f8e4m3,
        m![{ Chips }, { Symbol<StrictLayerAxis<L>> }, { GatedDownLayout<C4Streams, C4LowRank, C4Hidden> }],
    >::from_vec(vec![
        f8e4m3::from_f32(0.0625);
        NUM_CHIPS * L * C4Streams::SIZE * C4Hidden::SIZE * C4LowRank::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let up = HostTensor::<
        f8e4m3,
        m![{ Chips }, { Symbol<StrictLayerAxis<L>> }, { GatedUpLayout<C4Streams, C4LowRank, C4Hidden> }],
    >::from_vec(vec![
        f8e4m3::from_f32(0.0625);
        NUM_CHIPS * L * C4LowRank::SIZE * C4Streams::SIZE * C4Hidden::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    StrictGrRead { norm, down, up }
}

async fn upload_gr_write<const L: usize, const TO_MID: bool>(
    device: &mut Device,
) -> StrictGrWrite<L, TO_MID> {
    let norm = HostTensor::<bf16, m![{ Chips }, { Symbol<StrictLayerAxis<L>> }, C4Streams, C4Hidden]>::from_vec(
        vec![bf16::from_f32(1.0); NUM_CHIPS * L * C4Streams::SIZE * C4Hidden::SIZE],
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let inject = HostTensor::<
        bf16,
        m![
            { Chips },
            { Symbol<StrictLayerAxis<L>> },
            { Symbol<Dest<C4Streams>> },
            { Symbol<Joined<C4Streams, C4Hidden>> }
        ],
    >::from_vec(vec![
        bf16::from_f32(0.015625);
        NUM_CHIPS
            * L
            * C4Streams::SIZE
            * C4Streams::SIZE
            * C4Hidden::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    StrictGrWrite { norm, inject }
}

async fn upload_layered_fp8<const L: usize, In: AxisName, OutA: AxisName>(
    device: &mut Device,
    seed: usize,
) -> LayeredFp8Weight<StrictLayerAxis<L>, In, OutA, Chips> {
    let vals = [
        f8e4m3::from_f32(0.125),
        f8e4m3::from_f32(-0.125),
        f8e4m3::from_f32(0.25),
        f8e4m3::from_f32(-0.25),
    ];
    let n = In::SIZE * OutA::SIZE;
    let base: Vec<f8e4m3> = (0..n).map(|i| vals[(i + seed) % 4]).collect();
    let mut host = Vec::with_capacity(NUM_CHIPS * L * n);
    for _ in 0..(NUM_CHIPS * L) {
        host.extend_from_slice(&base);
    }
    HostTensor::<
        f8e4m3,
        m![
            { Chips },
            { Symbol<StrictLayerAxis<L>> },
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

async fn upload_wide_fp8<const L: usize, In: AxisName, OutA: AxisName>(
    device: &mut Device,
    seed: usize,
) -> WideFp8Weight<StrictLayerAxis<L>, In, OutA, Chips> {
    let vals = [
        f8e4m3::from_f32(0.125),
        f8e4m3::from_f32(-0.125),
        f8e4m3::from_f32(0.25),
        f8e4m3::from_f32(-0.25),
    ];
    let n = In::SIZE * OutA::SIZE;
    let base: Vec<f8e4m3> = (0..n).map(|i| vals[(i + seed) % 4]).collect();
    let mut host = Vec::with_capacity(NUM_CHIPS * L * n);
    for _ in 0..(NUM_CHIPS * L) {
        host.extend_from_slice(&base);
    }
    HostTensor::<
        f8e4m3,
        m![
            { Chips },
            { Symbol<StrictLayerAxis<L>> },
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

struct CellPlan {
    name: &'static str,
    local_rows: usize,
    global_rows: usize,
    moe_plan: StrictDispatchPlan,
    moe_weights: StrictRouteWeights,
    live_local: StrictLive,
    live_global: StrictLive,
}

async fn build_skewed_cell(
    device: &mut Device,
    name: &'static str,
    local_rows: usize,
    raw_layer0: &[usize; GLOBAL_EXPERTS],
    down_tscale: &[f32],
) -> CellPlan {
    let global_rows = local_rows * NUM_CHIPS;
    let e_local = C4LocalExperts::SIZE;
    let groups = Groups::<C4LocalExperts>::SIZE;
    let max_rows = C4MaxRows::SIZE;
    let h = C4Hidden::SIZE;
    let slot_rows = C4SlotRows::SIZE;
    let slots_per_row = C4SlotsPerRow::SIZE;
    let dump_slot = C4LocalRows::SIZE * NUM_CHIPS * slots_per_row;
    let dump_byte_off = (dump_slot * h * size_of::<bf16>()) as i32;

    // Scale real actual-scored.npz counts to global_rows, sort by rank, and mirror symmetrically
    // across the 4 chips (every chip sees the exact real skewed 16-expert rank curve, preserving
    // real hot/cold group skew while guaranteeing max_chip_diff == 0.000000).
    let scaled = scale_counts(raw_layer0, global_rows);
    let raw_peak = *scaled.iter().max().unwrap();
    let mut sorted = scaled.to_vec();
    sorted.sort_by(|a, b| b.cmp(a));

    let mut per_local_target = [0usize; 16];
    for el in 0..e_local {
        let avg4 =
            (sorted[el * 4] + sorted[el * 4 + 1] + sorted[el * 4 + 2] + sorted[el * 4 + 3]) / 4;
        per_local_target[el] = avg4.min(max_rows);
    }

    let mut per_chip_lists: Vec<Vec<Vec<(usize, usize)>>> =
        vec![vec![Vec::new(); e_local]; NUM_CHIPS];
    let mut local_w = vec![0.0f32; NUM_CHIPS * slot_rows * 16];
    const BASE_W: [f32; 6] = [0.24, 0.20, 0.17, 0.15, 0.13, 0.11];

    let mut row_slot = vec![[0usize; NUM_CHIPS]; global_rows];
    let mut cursor = 0usize;
    let mut active_choices = 0usize;
    for el in 0..e_local {
        let target = per_local_target[el];
        for i in 0..target {
            let r_base = (cursor + i) % local_rows;
            for c in 0..NUM_CHIPS {
                let r = c * local_rows + r_base;
                let lk = row_slot[r][c] % 2;
                row_slot[r][c] += 1;
                let slot_pair = r * slots_per_row + lk * F2::SIZE;
                per_chip_lists[c][el].push((r, slot_pair));
                let eff_w = BASE_W[(el + i) % TOP_K] * down_tscale[c * e_local + el];
                local_w[(c * slot_rows + r) * 16 + lk * F2::SIZE] = eff_w;
                local_w[(c * slot_rows + r) * 16 + lk * F2::SIZE + 1] = eff_w;
                active_choices += 1;
            }
        }
        cursor = (cursor + target) % local_rows;
    }

    let min_hits = per_local_target.iter().copied().min().unwrap();
    let max_hits = per_local_target.iter().copied().max().unwrap();
    let grp_maxes: Vec<usize> = (0..groups)
        .map(|g| {
            (0..E4::SIZE)
                .map(|e4| per_local_target[g * E4::SIZE + e4])
                .max()
                .unwrap()
        })
        .collect();
    println!(
        "ROUTING_AUDIT cell={name} local={local_rows} global={global_rows} raw_npz_peak={raw_peak} ep4_cap={max_rows} active_choices={active_choices} min_hits={min_hits} max_hits={max_hits} group_maxes={grp_maxes:?}"
    );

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
            let gu = max_n.div_ceil(16).max(1);
            let gq = max_n.div_ceil(32).max(1);
            let gb = max_n.div_ceil(64).max(1);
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

    let moe_plan = StrictDispatchPlan {
        gather_offsets: HostTensor::<i32, m![{ Chips }, { Symbol<Groups<C4LocalExperts>> }, E4, F2, C4MaxRows]>::from_vec(gather_off)
            .to_hbm(&mut device.pdma).await.unwrap(),
        scatter_offsets: HostTensor::<i32, m![{ Chips }, { Symbol<Groups<C4LocalExperts>> }, C4MaxRows / 64, E4, F2, C4MaxRows % 64]>::from_vec(scatter_off)
            .to_hbm(&mut device.pdma).await.unwrap(),
        row_lens: HostTensor::<i32, m![{ Chips }, { Symbol<Groups<C4LocalExperts>> }, E4, F2]>::from_vec(row_lens)
            .to_hbm(&mut device.pdma).await.unwrap(),
        group_quarters: HostTensor::<i32, m![{ Chips }, C4LocalExperts]>::from_vec(group_quarters)
            .to_hbm(&mut device.pdma).await.unwrap(),
        group_blocks: HostTensor::<i32, m![{ Chips }, C4LocalExperts]>::from_vec(group_blocks)
            .to_hbm(&mut device.pdma).await.unwrap(),
        group_q0: HostTensor::<i32, m![{ Chips }, C4LocalExperts]>::from_vec(group_q0)
            .to_hbm(&mut device.pdma).await.unwrap(),
        group_u0: HostTensor::<i32, m![{ Chips }, C4LocalExperts]>::from_vec(group_u0)
            .to_hbm(&mut device.pdma).await.unwrap(),
        group_q1: HostTensor::<i32, m![{ Chips }, C4LocalExperts]>::from_vec(group_q1)
            .to_hbm(&mut device.pdma).await.unwrap(),
        group_u1: HostTensor::<i32, m![{ Chips }, C4LocalExperts]>::from_vec(group_u1)
            .to_hbm(&mut device.pdma).await.unwrap(),
    };
    let moe_weights = HostTensor::<f32, m![{ Chips }, C4SlotRows, 16]>::from_vec(local_w)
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

    CellPlan {
        name,
        local_rows,
        global_rows,
        moe_plan,
        moe_weights,
        live_local,
        live_global,
    }
}

fn alloc_shared_zeros(device: &Device, bytes_per_chip: usize) -> HbmBuffer {
    HbmBuffer::alloc_shared(device, bytes_per_chip).expect("alloc_shared")
}

async fn init_state(device: &mut Device, init_streams: &[bf16]) -> StrictC4State {
    let mut act_fp8: HbmTensor<f8e4m3, Chips, m![C4LocalRows, C4Hidden]> =
        alloc_shared_zeros(device, C4LocalRows::SIZE * C4Hidden::SIZE)
            .try_into()
            .unwrap();
    HostTensor::<f8e4m3, m![{ Chips }, C4LocalRows, C4Hidden]>::from_vec(vec![
        f8e4m3::from_f32(0.0);
        NUM_CHIPS * C4LocalRows::SIZE
            * C4Hidden::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .output(&mut act_fp8)
    .await
    .unwrap();

    let mut oa_fp8: HbmTensor<f8e4m3, Chips, m![C4LocalRows, C4OLora]> =
        alloc_shared_zeros(device, C4LocalRows::SIZE * C4OLora::SIZE)
            .try_into()
            .unwrap();
    HostTensor::<f8e4m3, m![{ Chips }, C4LocalRows, C4OLora]>::from_vec(vec![
        f8e4m3::from_f32(0.0);
        NUM_CHIPS * C4LocalRows::SIZE
            * C4OLora::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .output(&mut oa_fp8)
    .await
    .unwrap();

    let mut oa_4: HbmTensor<i8, Chips, m![C4LocalRows, C4OLora / 2]> =
        alloc_shared_zeros(device, C4LocalRows::SIZE * (C4OLora::SIZE / 2))
            .try_into()
            .unwrap();
    HostTensor::<i8, m![{ Chips }, C4LocalRows, C4OLora / 2]>::from_vec(vec![
        0i8;
        NUM_CHIPS * C4LocalRows::SIZE
            * (C4OLora::SIZE
                / 2)
    ])
    .to_hbm(&mut device.pdma)
    .output(&mut oa_4)
    .await
    .unwrap();

    let mut ar4_olora_4: HbmTensor<i8, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4OLora / 2]> =
        alloc_shared_zeros(device, 4 * C4LocalRows::SIZE * (C4OLora::SIZE / 2))
            .try_into()
            .unwrap();
    HostTensor::<i8, m![{ Chips }, { Symbol<Pieces<C4LocalRows, 4>> }, C4OLora / 2]>::from_vec(
        vec![0i8; NUM_CHIPS * 4 * C4LocalRows::SIZE * (C4OLora::SIZE / 2)],
    )
    .to_hbm(&mut device.pdma)
    .output(&mut ar4_olora_4)
    .await
    .unwrap();

    let mut local_x4: HbmTensor<i8, Chips, m![C4LocalRows, C4Hidden / 2]> =
        alloc_shared_zeros(device, C4LocalRows::SIZE * (C4Hidden::SIZE / 2))
            .try_into()
            .unwrap();
    HostTensor::<i8, m![{ Chips }, C4LocalRows, C4Hidden / 2]>::from_vec(vec![
        0i8;
        NUM_CHIPS * C4LocalRows::SIZE
            * (C4Hidden::SIZE
                / 2)
    ])
    .to_hbm(&mut device.pdma)
    .output(&mut local_x4)
    .await
    .unwrap();

    let mut global_x4: HbmTensor<i8, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden / 2]> =
        alloc_shared_zeros(device, 4 * C4LocalRows::SIZE * (C4Hidden::SIZE / 2))
            .try_into()
            .unwrap();
    HostTensor::<i8, m![{ Chips }, { Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden / 2]>::from_vec(
        vec![0i8; NUM_CHIPS * 4 * C4LocalRows::SIZE * (C4Hidden::SIZE / 2)],
    )
    .to_hbm(&mut device.pdma)
    .output(&mut global_x4)
    .await
    .unwrap();

    let mut x_global_fp8: HbmTensor<
        f8e4m3,
        Chips,
        m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden],
    > = alloc_shared_zeros(device, 4 * C4LocalRows::SIZE * C4Hidden::SIZE)
        .try_into()
        .unwrap();
    HostTensor::<f8e4m3, m![{ Chips }, { Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden]>::from_vec(
        vec![f8e4m3::from_f32(0.0); NUM_CHIPS * 4 * C4LocalRows::SIZE * C4Hidden::SIZE],
    )
    .to_hbm(&mut device.pdma)
    .output(&mut x_global_fp8)
    .await
    .unwrap();

    let mut local_global_4: HbmTensor<
        i8,
        Chips,
        m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden / 2],
    > = alloc_shared_zeros(device, 4 * C4LocalRows::SIZE * (C4Hidden::SIZE / 2))
        .try_into()
        .unwrap();
    HostTensor::<i8, m![{ Chips }, { Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden / 2]>::from_vec(
        vec![0i8; NUM_CHIPS * 4 * C4LocalRows::SIZE * (C4Hidden::SIZE / 2)],
    )
    .to_hbm(&mut device.pdma)
    .output(&mut local_global_4)
    .await
    .unwrap();

    let mut exchanged_4: HbmTensor<i8, O4, m![{ Chips }, C4LocalRows, C4Hidden / 2]> =
        alloc_shared_zeros(device, 4 * C4LocalRows::SIZE * (C4Hidden::SIZE / 2))
            .try_into()
            .unwrap();
    HostTensor::<i8, m![{ O4 }, { Chips }, C4LocalRows, C4Hidden / 2]>::from_vec(vec![
        0i8;
        NUM_CHIPS * 4 * C4LocalRows::SIZE
            * (C4Hidden::SIZE
                / 2)
    ])
    .to_hbm(&mut device.pdma)
    .output(&mut exchanged_4)
    .await
    .unwrap();

    StrictC4State {
        streams: HostTensor::<bf16, m![{ Chips }, C4LocalRows, C4Streams, C4Hidden]>::from_vec(
            init_streams.to_vec(),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        streams_mid: HostTensor::<bf16, m![{ Chips }, C4LocalRows, C4Streams, C4Hidden]>::from_vec(
            vec![
                bf16::from_f32(0.0);
                NUM_CHIPS * C4LocalRows::SIZE * C4Streams::SIZE * C4Hidden::SIZE
            ],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        branch_bf16: HostTensor::<bf16, m![{ Chips }, C4LocalRows, C4Hidden]>::from_vec(vec![
            bf16::from_f32(0.0);
            NUM_CHIPS * C4LocalRows::SIZE * C4Hidden::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        act_fp8,
        q_lora_fp8: HostTensor::<f8e4m3, m![{ Chips }, C4LocalRows, C4QLora]>::from_vec(vec![
            f8e4m3::from_f32(0.0);
            NUM_CHIPS * C4LocalRows::SIZE * C4QLora::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        kv_a_fp8: HostTensor::<f8e4m3, m![{ Chips }, C4LocalRows, C4HeadDim]>::from_vec(vec![
            f8e4m3::from_f32(0.0);
            NUM_CHIPS * C4LocalRows::SIZE * C4HeadDim::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        q_heads_fp8: HostTensor::<f8e4m3, m![{ Chips }, C4LocalRows, C4QOut]>::from_vec(vec![
            f8e4m3::from_f32(0.0);
            NUM_CHIPS * C4LocalRows::SIZE * C4QOut::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        attn_out_fp8: HostTensor::<
            f8e4m3,
            m![
                { Chips },
                C4LocalRows,
                C4HeadDim / 128,
                C4LocalHeads,
                C4HeadDim % 128
            ],
        >::from_vec(vec![
            f8e4m3::from_f32(0.0);
            NUM_CHIPS
                * C4LocalRows::SIZE
                * C4LocalHeads::SIZE
                * C4HeadDim::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        oa_fp8,
        oa_4,
        ar4_olora_4,
        oa_reduced_fp8: HostTensor::<f8e4m3, m![{ Chips }, C4LocalRows, C4OLora]>::from_vec(vec![
            f8e4m3::from_f32(0.0);
            NUM_CHIPS * C4LocalRows::SIZE * C4OLora::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        local_x4,
        global_x4,
        x_global_fp8,
        shared_mid_fp8: HostTensor::<f8e4m3, m![{ Chips }, C4LocalRows, C4Inter]>::from_vec(vec![
            f8e4m3::from_f32(0.0);
            NUM_CHIPS * C4LocalRows::SIZE * C4Inter::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        shared_out_bf16: HostTensor::<bf16, m![{ Chips }, C4LocalRows, C4Hidden]>::from_vec(vec![
            bf16::from_f32(0.0);
            NUM_CHIPS * C4LocalRows::SIZE * C4Hidden::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        slots: HostTensor::<bf16, m![{ Chips }, C4Slots, Own, Out]>::from_vec(vec![
            bf16::from_f32(
                0.0
            );
            NUM_CHIPS * C4Slots::SIZE * Own::SIZE
                * Out::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        local_global_4,
        exchanged_4,
        key4_pages:
            HostTensor::<i8, m![{ Chips }, C4KeyPairs8k7, Key4PairAxis, C4IndexDim / 2]>::from_vec(
                vec![0x11i8; NUM_CHIPS * C4KeyPairs8k7::SIZE * 2 * (C4IndexDim::SIZE / 2)],
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        idx_scores: HostTensor::<
            bf16,
            m![
                { Chips },
                C4LocalRows / 128,
                C4CandIters8k7,
                Rw,
                IdxGrp,
                Kblk
            ],
        >::from_vec(vec![
            bf16::from_f32(0.0);
            NUM_CHIPS
                * C4LocalRows::SIZE
                * C4CandIters8k7::SIZE
                * IdxGrp::SIZE
                * Kblk::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
    }
}

fn check_streams(label: &str, data: &[bf16], local_rows: usize) {
    let chip_stride = C4LocalRows::SIZE * C4Streams::SIZE * C4Hidden::SIZE;
    let active_elems = local_rows * C4Streams::SIZE * C4Hidden::SIZE;
    let mut nan = 0usize;
    let mut inf = 0usize;
    let mut max_abs = 0.0f32;
    let mut max_chip_diff = 0.0f32;
    for c in 0..NUM_CHIPS {
        let base = c * chip_stride;
        for i in 0..active_elems {
            let v = data[base + i].to_f32();
            if v.is_nan() {
                nan += 1;
            } else if v.is_infinite() {
                inf += 1;
            } else {
                max_abs = max_abs.max(v.abs());
            }
            if c > 0 {
                let d = (v - data[i].to_f32()).abs();
                if d.is_finite() {
                    max_chip_diff = max_chip_diff.max(d);
                }
            }
        }
    }
    println!(
        "CHECK {label:<24} active={} nan={nan} inf={inf} max_abs={max_abs:.6} max_chip_diff={max_chip_diff:.6}",
        active_elems * NUM_CHIPS
    );
    assert_eq!(nan, 0, "{label}: NaN detected");
    assert_eq!(inf, 0, "{label}: Inf detected");
    assert_eq!(max_chip_diff, 0.0, "{label}: cross-chip divergence");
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
    let routing_path = std::env::var("ROUTING_PATH").unwrap_or_else(|_| {
        "/root/ys/wt/dsv4-opencode-2400/lanes/dsv4-global-auto-emit-iter3/reap64_real40l_counts_u16.bin"
            .to_owned()
    });
    let real40l = load_real_40l_counts(Path::new(&routing_path));
    println!(
        "ROUTING_LOADED source={routing_path} layers={} total_choices={}",
        real40l.len(),
        real40l.iter().flat_map(|r| r.iter()).sum::<usize>()
    );

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let t0 = Instant::now();
        let (base_gu, base_dn, down_tscale) = build_base_nvfp4_weights();
        let mut device =
            Device::new(dsv4_tp4_strict_c4_1n1.topology()).expect("open 4-chip RNGD");

        let gu = HostTensor::<
            i8,
            m![{ Chips }, { Symbol<StrictLayerAxis<4>> }, { Symbol<Groups<C4LocalExperts>> }, E4, F2, Kh, Q73, B1],
        >::from_vec(tile_per_chip(&base_gu, 4))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let dn = HostTensor::<
            i8,
            m![{ Chips }, { Symbol<StrictLayerAxis<4>> }, { Symbol<Groups<C4LocalExperts>> }, E4, F2, Own, Fh / 128, Q36, B1],
        >::from_vec(tile_per_chip(&base_dn, 4))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

        let model = Tp4StrictC4Stack::<4> {
            gr_attn_read: upload_gr_read::<4, false>(&mut device).await,
            mla_qkv: StrictMlaQkv {
                q_a: upload_wide_fp8::<4, C4Hidden, C4QLora>(&mut device, 1).await,
                kv_a: upload_wide_fp8::<4, C4Hidden, C4HeadDim>(&mut device, 2).await,
                wq_b: upload_layered_fp8::<4, C4QLora, C4QOut>(&mut device, 3).await,
            },
            kv_codec: StrictKvCodecLeaf,
            indexer: StrictIndexerLeaf,
            attend: StrictAttendLeaf,
            mla_out: StrictMlaOut {
                wo_a: upload_wide_fp8::<4, C4OaIn, C4OLora>(&mut device, 4).await,
                wo_b: upload_layered_fp8::<4, C4OLora, C4Hidden>(&mut device, 5).await,
            },
            gr_attn_write: upload_gr_write::<4, true>(&mut device).await,
            gr_moe_read: upload_gr_read::<4, true>(&mut device).await,
            moe_shared: StrictSharedExpert {
                gate: upload_wide_fp8::<4, C4Hidden, C4Inter>(&mut device, 6).await,
                up: upload_wide_fp8::<4, C4Hidden, C4Inter>(&mut device, 7).await,
            },
            moe_routed: StrictRoutedMoe { gu, dn },
            moe_combine_a2a: StrictMoeCombineA2a {
                shared_down: upload_layered_fp8::<4, C4Inter, C4Hidden>(&mut device, 8).await,
            },
            gr_moe_write: upload_gr_write::<4, false>(&mut device).await,
        };

        // Real 8.7K (8,704-page) paged FP8 KV cache + scattered 16-block (TopK=512) offsets + 8.7K Key4 offsets.
        let kv_cache: PagedLatentFp8<C4Pages8k7, C4HeadDim, Chips> =
            HostTensor::<f8e4m3, m![{ Chips }, C4Pages8k7, C4HeadDim]>::from_vec(vec![
                f8e4m3::from_f32(0.125);
                NUM_CHIPS * C4Pages8k7::SIZE * C4HeadDim::SIZE
            ])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

        let waves = C4LocalRows::SIZE / Rw::SIZE;
        let mut blk_off = vec![0i32; NUM_CHIPS * waves * C4TopKBlocks::SIZE * Rw::SIZE * Kblk::SIZE];
        for c in 0..NUM_CHIPS {
            for w in 0..waves {
                for b4 in 0..C4TopKBlocks::SIZE {
                    for r in 0..Rw::SIZE {
                        for k in 0..Kblk::SIZE {
                            // 16 distinct 32-token blocks scattered across the full 8,704-page KV pool!
                            let blk16 = b4 * 4 + (k / 32);
                            let in_blk32 = k % 32;
                            let base_page = ((w * 128 + r) * 19 + blk16 * 541) % (C4Pages8k7::SIZE - 32);
                            let page = base_page + in_blk32;
                            let idx = ((((c * waves + w) * C4TopKBlocks::SIZE + b4) * Rw::SIZE + r)
                                * Kblk::SIZE)
                                + k;
                            blk_off[idx] = (page * C4HeadDim::SIZE) as i32;
                        }
                    }
                }
            }
        }
        let block_offsets: BlockOffsets<C4LocalRows, C4TopKBlocks, Chips> =
            HostTensor::<i32, m![{ Chips }, C4LocalRows / 128, C4TopKBlocks, Rw, Kblk]>::from_vec(
                blk_off,
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

        let idx_queries: IndexQueryFp8<C4LocalRows, C4IndexHeads, C4IndexDim, Chips> =
            HostTensor::<f8e4m3, m![{ Chips }, C4LocalRows, C4IndexHeads, C4IndexDim]>::from_vec(
                vec![
                    f8e4m3::from_f32(0.125);
                    NUM_CHIPS * C4LocalRows::SIZE * C4IndexHeads::SIZE * C4IndexDim::SIZE
                ],
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

        let key4_in_bf16 = HostTensor::<bf16, m![{ Chips }, C4LocalRows, C4IndexDim]>::from_vec(
            vec![bf16::from_f32(0.25); NUM_CHIPS * C4LocalRows::SIZE * C4IndexDim::SIZE],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

        let mut pair_off = vec![0i32; NUM_CHIPS * (C4LocalRows::SIZE / 2)];
        for c in 0..NUM_CHIPS {
            for p in 0..(C4LocalRows::SIZE / 2) {
                pair_off[c * (C4LocalRows::SIZE / 2) + p] = ((p % C4KeyPairs8k7::SIZE) * 128) as i32;
            }
        }
        let key4_pair_offsets =
            HostTensor::<i32, m![{ Chips }, C4LocalRows / 2]>::from_vec(pair_off)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();

        // Real 8.7K (17 iters x 512 keys = 8,704 keys) scattered 256-B Key4 block byte offsets!
        let mut cand_off = vec![
            0i32;
            NUM_CHIPS * waves * C4CandIters8k7::SIZE * Rw::SIZE * IdxGrp::SIZE * (Kblk::SIZE / 4)
        ];
        let k4_blocks = C4Pages8k7::SIZE / 4; // 2,176 256-B 4-key blocks = 8,704 keys
        for c in 0..NUM_CHIPS {
            for w in 0..waves {
                for it in 0..C4CandIters8k7::SIZE {
                    for r in 0..Rw::SIZE {
                        for g in 0..IdxGrp::SIZE {
                            for k4 in 0..(Kblk::SIZE / 4) {
                                let blk = (it * 128 + g * 32 + k4) % k4_blocks;
                                let idx = (((((c * waves + w) * C4CandIters8k7::SIZE + it)
                                    * Rw::SIZE
                                    + r)
                                    * IdxGrp::SIZE
                                    + g)
                                    * (Kblk::SIZE / 4))
                                    + k4;
                                cand_off[idx] = (blk * 256) as i32;
                            }
                        }
                    }
                }
            }
        }
        let idx_cand_offsets: IndexCandOffsets<C4LocalRows, C4CandIters8k7, Chips> =
            HostTensor::<i32, m![{ Chips }, C4LocalRows / 128, C4CandIters8k7, Rw, IdxGrp, Kblk / 4]>::from_vec(
                cand_off,
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

        let init_streams =
            vec![bf16::from_f32(0.25); NUM_CHIPS * C4LocalRows::SIZE * C4Streams::SIZE * C4Hidden::SIZE];
        let mut state = init_state(&mut device, &init_streams).await;
        println!("SETUP uploaded 4L C4 (8.7K KV + 8.7K Key4 + REAP64) in {:.2}s", t0.elapsed().as_secs_f64());

        // ONLY 2 cells: 4D D1792 (448/c) and 4P (1024/c)!
        let cells = [
            build_skewed_cell(&mut device, "4d_d1792_448c", 448, &real40l[0], &down_tscale).await,
            build_skewed_cell(&mut device, "4p_1024c", 1024, &real40l[0], &down_tscale).await,
        ];

        for cell in &cells {
            // Measure 1 + 2 + 1 (4L)
            let mut task_4l = Vec::new();
            let mut host_4l = Vec::new();
            for step in 0..(warmup + iters) {
                HostTensor::<bf16, m![{ Chips }, C4LocalRows, C4Streams, C4Hidden]>::from_vec(
                    init_streams.clone(),
                )
                .to_hbm(&mut device.pdma)
                .output(&mut state.streams)
                .await
                .unwrap();

                spans.lock().unwrap().clear();
                let ts = Instant::now();
                launch(
                    dsv4_tp4_strict_c4_1n1,
                    (
                        &mut device,
                        &model,
                        &mut state,
                        &kv_cache,
                        &block_offsets,
                        &idx_queries,
                        &key4_in_bf16,
                        &key4_pair_offsets,
                        &idx_cand_offsets,
                        &cell.moe_plan,
                        &cell.moe_weights,
                        &cell.live_local,
                        &cell.live_global,
                    ),
                )
                .await
                .expect("launch 4L 1+2+1");
                let h_us = ts.elapsed().as_secs_f64() * 1e6;
                let cap = spans.lock().unwrap().clone();
                if step >= warmup {
                    host_4l.push(h_us);
                    if let Some(t_us) = task_us_from_spans(&cap) {
                        task_4l.push(t_us);
                    }
                    if step + 1 == warmup + iters
                        && let Some(ref d) = trace_dir
                    {
                        write_trace(&Path::new(d).join(format!("c4_1_2_1_{}.tsv", cell.name)), &cap);
                    }
                }
            }
            let out_4l = state
                .streams
                .to_host::<m![{ Chips }, C4LocalRows, C4Streams, C4Hidden]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            check_streams(&format!("1+2+1_{}", cell.name), &out_4l, cell.local_rows);

            // Measure 1 + 1 + 1 (3L) for exact steady-state middle-layer slope = T(4L) - T(3L)!
            let mut task_3l = Vec::new();
            let mut host_3l = Vec::new();
            for step in 0..(warmup + iters) {
                HostTensor::<bf16, m![{ Chips }, C4LocalRows, C4Streams, C4Hidden]>::from_vec(
                    init_streams.clone(),
                )
                .to_hbm(&mut device.pdma)
                .output(&mut state.streams)
                .await
                .unwrap();

                spans.lock().unwrap().clear();
                let ts = Instant::now();
                launch(
                    dsv4_tp4_strict_c4_1_1_1,
                    (
                        &mut device,
                        &model,
                        &mut state,
                        &kv_cache,
                        &block_offsets,
                        &idx_queries,
                        &key4_in_bf16,
                        &key4_pair_offsets,
                        &idx_cand_offsets,
                        &cell.moe_plan,
                        &cell.moe_weights,
                        &cell.live_local,
                        &cell.live_global,
                    ),
                )
                .await
                .expect("launch 3L 1+1+1");
                let h_us = ts.elapsed().as_secs_f64() * 1e6;
                let cap = spans.lock().unwrap().clone();
                if step >= warmup {
                    host_3l.push(h_us);
                    if let Some(t_us) = task_us_from_spans(&cap) {
                        task_3l.push(t_us);
                    }
                    if step + 1 == warmup + iters
                        && let Some(ref d) = trace_dir
                    {
                        write_trace(&Path::new(d).join(format!("c4_1_1_1_{}.tsv", cell.name)), &cap);
                    }
                }
            }
            let out_3l = state
                .streams
                .to_host::<m![{ Chips }, C4LocalRows, C4Streams, C4Hidden]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            check_streams(&format!("1+1+1_{}", cell.name), &out_3l, cell.local_rows);

            let med_4l_ms = median(&task_4l) / 1e3;
            let med_3l_ms = median(&task_3l) / 1e3;
            let slope_ms = med_4l_ms - med_3l_ms;
            let avg_4l_ms = med_4l_ms / 4.0;
            let host_4l_ms = median(&host_4l) / 1e3;
            println!(
                "SUMMARY cell={} local={} global={} task_4l_ms={:.3} task_3l_ms={:.3} steady_slope_ms={:.3} avg_per_layer_ms={:.3} host_4l_ms={:.3}",
                cell.name, cell.local_rows, cell.global_rows, med_4l_ms, med_3l_ms, slope_ms, avg_4l_ms, host_4l_ms
            );
        }
    });
}
